"""/cmd_vel -> six wheel speeds and four steering motors; wheel turns -> /odom/wheel."""
from math import cos, sin

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, Float64

from .drive import STEERED, WHEEL_R, WHEELS, Drive, body_motion

WATCHDOG = 1.0             # s without a command before stopping


class DriveNode(Node):
    def __init__(self):
        super().__init__("drive")
        self.core, self.want, self.heard = Drive(), (0.0, 0.0), None
        self.last = None
        self.x = self.y = self.yaw = 0.0
        self.spin = {n: self.create_publisher(Float64, f"joints/{n}_wheel", 1) for n in WHEELS}
        self.steer = {n: self.create_publisher(Float64, f"joints/{n}_steer", 1) for n in STEERED}
        self.odom = self.create_publisher(Odometry, "odom/wheel", 10)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 1)
        self.empty = False                       # only if a battery node is running (stage 9)
        self.create_subscription(Float32, "battery", lambda m: setattr(self, "empty", m.data <= 0), 1)
        self.create_subscription(JointState, "joint_states", self.on_joints, 1)

    def on_cmd(self, m):
        self.want = (m.linear.x, m.angular.z)
        self.heard = self.get_clock().now()

    def on_joints(self, m):
        """Runs at the joint sensor rate, 50 times a second of simulated time."""
        now = m.header.stamp.sec + m.header.stamp.nanosec / 1e9
        dt = now - self.last if self.last is not None else 0.0
        self.last = now
        if not 0 < dt < 0.5:
            return
        pos, vel = dict(zip(m.name, m.position)), dict(zip(m.name, m.velocity))
        if self.empty or self.heard is None or (self.get_clock().now() - self.heard).nanoseconds / 1e9 > WATCHDOG:
            self.want = (0.0, 0.0)
        angles = {n: pos[f"{n}_steer_joint"] for n in STEERED}
        spin, rate = self.core.step(*self.want, angles, dt)
        for n, pub in self.spin.items():
            pub.publish(Float64(data=spin[n]))
        for n, pub in self.steer.items():
            pub.publish(Float64(data=rate[n]))

        v, w = body_motion(angles, {n: vel[f"{n}_wheel_joint"] * WHEEL_R for n in WHEELS})
        self.yaw += w * dt
        self.x += v * cos(self.yaw) * dt
        self.y += v * sin(self.yaw) * dt
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = m.header.stamp, "wheel_odom", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = self.x, self.y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = sin(self.yaw / 2), cos(self.yaw / 2)
        o.twist.twist.linear.x, o.twist.twist.angular.z = float(v), float(w)
        self.odom.publish(o)


def main():
    rclpy.init()
    try:
        rclpy.spin(DriveNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
