"""Part of the SIMULATOR: the battery. Drains by what really happens, not by what was predicted.

in : /odom/wheel (how far the wheels rolled), true pose, /science_use (J, when an instrument runs)
out: /battery (J left). The drive node stops the rover at zero.
"""
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32

from mars_world import terrain as T, world_dir

from . import energy


class Battery(Node):
    def __init__(self):
        super().__init__("battery")
        self.left = self.declare_parameter("energy", 15000.0).value
        self.label = np.load(world_dir() / "ground_truth.npz")["label"]
        self.pose, self.last = None, None
        self.pub = self.create_publisher(Float32, "battery", 10)
        self.create_subscription(Odometry, "ground_truth/odom", lambda m: setattr(self, "pose", m.pose.pose), 1)
        self.create_subscription(Odometry, "odom/wheel", self.on_wheels, 50)
        self.create_subscription(Float32, "science_use", lambda m: self.use(m.data), 10)
        self.create_timer(0.5, lambda: self.pub.publish(Float32(data=float(self.left))))

    def use(self, joules):
        self.left = max(0.0, self.left - float(joules))

    def on_wheels(self, m):
        now = m.header.stamp.sec + m.header.stamp.nanosec / 1e9
        dt, self.last = now - (self.last if self.last is not None else now), now
        if self.pose is None or not 0 < dt < 1.0:
            return
        p, q = self.pose.position, self.pose.orientation
        climb = 2 * (q.x * q.z - q.w * q.y)                 # sin(nose-up angle)
        r, c = np.clip([round((p.y - T.Y_MIN) / T.CELL), round((p.x - T.X_MIN) / T.CELL)], 0, T.N - 1)
        v, w = m.twist.twist.linear.x, m.twist.twist.angular.z
        # Turning on the spot rolls the wheels about 0.55 m per radian, on average over the six.
        rolled = max(abs(v), 0.55 * abs(w)) * dt
        self.use(energy.wheel_work(self.label[r, c], climb * np.sign(v), rolled) + energy.IDLE * dt)


def main():
    rclpy.init()
    try:
        rclpy.spin(Battery())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
