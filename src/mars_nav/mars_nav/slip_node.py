"""Wheel turns + position -> /slip, one message per half metre rolled: [slip, climb, x, y, yaw].

The position change comes from `frame`. With SLAM that is "odom": the camera's own motion estimate,
which never jumps when a loop closes. Without SLAM it is the simulator's position, and
position_noise adds 1 cm of random error to it.
"""
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformException, TransformListener

from .slip import SlipMeter


class SlipNode(Node):
    def __init__(self):
        super().__init__("slip")
        self.noise = self.declare_parameter("position_noise", 0.01).value
        self.frame = self.declare_parameter("frame", "map").value
        self.rng, self.meter, self.last = np.random.default_rng(2), SlipMeter(), None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(Float32MultiArray, "slip", 10)
        self.create_subscription(Odometry, "odom/wheel", self.on_wheels, 50)

    def on_wheels(self, m):
        now = m.header.stamp.sec + m.header.stamp.nanosec / 1e9
        dt, self.last = now - (self.last if self.last is not None else now), now
        v, w = m.twist.twist.linear.x, m.twist.twist.angular.z
        if not 0 < dt < 0.5 or (abs(v) < 0.03 and abs(w) > 0.05):
            self.meter.reset()                   # a gap in the data, or turning on the spot
            return
        try:
            t = self.tf.lookup_transform(self.frame, "base_link", Time()).transform
            at = self.tf.lookup_transform("map", "base_link", Time()).transform
        except TransformException:
            return
        q, p = t.rotation, t.translation
        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        x, y, z = np.array([p.x, p.y, p.z]) + self.rng.normal(0, self.noise, 3)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        out = self.meter.add(x, y, z, yaw, float(R[2, 0]), v * dt)
        if out:
            q = at.rotation
            x_axis = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([1, 0, 0])
            heading = float(np.arctan2(x_axis[1], x_axis[0]))
            self.pub.publish(Float32MultiArray(data=[out[0], out[1], at.translation.x, at.translation.y, heading]))


def main():
    rclpy.init()
    try:
        rclpy.spin(SlipNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
