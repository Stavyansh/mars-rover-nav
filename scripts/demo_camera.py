"""Record what the AI sees (/camera/overlay) as a 15 fps video for the demo: data/demo/ai.mp4

Run with ROS sourced; stop with SIGTERM or Ctrl-C. The wall-clock time of the first frame goes to
data/demo/ai_start so the video can be lined up with the window recordings.
"""
import signal
import sys
import time
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

OUT = Path(__file__).resolve().parent.parent / "data" / "demo"
FPS = 15


class Recorder(Node):
    def __init__(self):
        super().__init__("demo_camera")
        self.conv, self.latest, self.writer = CvBridge(), None, None
        self.create_subscription(Image, "camera/overlay", self.on_image, 1)
        self.create_timer(1 / FPS, self.tick)

    def on_image(self, msg):
        self.latest = self.conv.imgmsg_to_cv2(msg, "bgr8")

    def tick(self):
        if self.latest is None:
            return
        if self.writer is None:
            h, w = self.latest.shape[:2]
            self.writer = cv2.VideoWriter(str(OUT / "ai.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
            (OUT / "ai_start").write_text(f"{time.time():.3f}\n")
        self.writer.write(self.latest)

    def close(self):
        if self.writer is not None:
            self.writer.release()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = Recorder()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.close()
    sys.exit(0)


if __name__ == "__main__":
    main()
