"""/camera/image -> /camera/labels (one class number per pixel) and /camera/overlay."""
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image

from .segmenter import Segmenter, overlay


class SegmenterNode(Node):
    def __init__(self):
        super().__init__("segmenter")
        default = Path(get_package_share_directory("mars_perception")) / "models" / "terrain.onnx"
        self.run = Segmenter(self.declare_parameter("model", str(default)).value)
        self.noise = self.declare_parameter("image_noise", 0.02).value      # sigma, 1 = white
        self.rng = np.random.default_rng(0)
        self.conv = CvBridge()
        self.labels = self.create_publisher(Image, "camera/labels", 1)
        self.overlay = self.create_publisher(Image, "camera/overlay", 1)
        self.create_subscription(Image, "camera/image", self.on_image, 1)

    def on_image(self, msg):
        rgb = self.conv.imgmsg_to_cv2(msg, "rgb8")
        if self.noise > 0:              # the simulated camera is perfect; real ones are not
            noisy = rgb + self.rng.normal(0, 255 * self.noise, rgb.shape).astype(np.float32)
            rgb = np.clip(noisy, 0, 255).astype(np.uint8)
        labels, small = self.run(rgb)
        out = self.conv.cv2_to_imgmsg(labels, "mono8")
        out.header = msg.header          # same time stamp, so the mapper can pair it with depth
        self.labels.publish(out)
        if self.overlay.get_subscription_count():
            view = self.conv.cv2_to_imgmsg(overlay(small, labels), "rgb8")
            view.header = msg.header
            self.overlay.publish(view)


def main():
    rclpy.init()
    try:
        rclpy.spin(SegmenterNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
