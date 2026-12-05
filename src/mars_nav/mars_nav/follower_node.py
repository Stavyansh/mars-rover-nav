"""Drives the rover along /plan.

in : /plan, rover pose from TF
out: /cmd_vel, /nav_status (driving, arrived, stuck, tilted, lost,
     off_route, cancelled), /driven
"""
from math import acos, atan2, degrees, hypot

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from .follower import Follower, Limits, StuckDetector

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
OFF_ROUTE = 0.7            # metres; stop and ask for a new route
MAX_TILT = 35.0            # degrees; the planner keeps slopes under 25


class FollowerNode(Node):
    def __init__(self):
        super().__init__("follower")
        self.limits = Limits(speed=self.declare_parameter("speed", 0.5).value)
        self.job = self.stuck = None
        self.trail = Path()
        self.trail.header.frame_id = "map"
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.cmd = self.create_publisher(Twist, "cmd_vel", 1)
        self.status = self.create_publisher(String, "nav_status", LATCHED)
        self.driven = self.create_publisher(Path, "driven", LATCHED)
        # Deliberately not latched: after a restart, do not drive off on an old plan.
        self.create_subscription(Path, "plan", self.on_plan, 1)
        self.create_timer(0.05, self.tick)

    def send(self, v, w):
        msg = Twist()
        msg.linear.x, msg.angular.z = v, w
        self.cmd.publish(msg)

    def finish(self, status, detail=""):
        self.job = None
        self.send(0.0, 0.0)
        self.status.publish(String(data=status))
        # Two separate lines on purpose: ROS remembers the level used at each source line
        # and raises an error if the same line later logs at a different level.
        if status in ("arrived", "cancelled"):
            self.get_logger().info(f"{status} {detail}")
        else:
            self.get_logger().error(f"{status} {detail}")

    def on_plan(self, msg):
        if not msg.poses:
            self.finish("cancelled", "(no route)")
            return
        old = self.job
        self.job = Follower([(p.pose.position.x, p.pose.position.y) for p in msg.poses], self.limits)
        if old is not None and hypot(*(old.path[-1] - self.job.path[-1])) < 1.2:
            self.job.drift = old.drift
            return                          # same trip, better route: keep the stuck timer running
        self.stuck = StuckDetector()
        self.trail.poses.clear()
        self.status.publish(String(data="driving"))
        self.get_logger().info(f"driving {self.job.s[-1]:.1f} m")

    def tick(self):
        if self.job is None:
            return                          # silent when idle, so the keyboard still works
        try:
            t = self.tf.lookup_transform("map", "base_link", Time())
        except TransformException as e:
            self.finish("lost", str(e))
            return
        now = self.get_clock().now()
        age = (now - Time.from_msg(t.header.stamp)).nanoseconds / 1e9
        if age > 1.0:
            self.finish("lost", f"(position is {age:.1f} s old)")
            return
        p, q = t.transform.translation, t.transform.rotation
        tilt = degrees(acos(max(-1.0, min(1.0, 1 - 2 * (q.x * q.x + q.y * q.y)))))
        if tilt > MAX_TILT:
            self.finish("tilted", f"({tilt:.0f} deg)")
            return
        yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.stuck.update(now.nanoseconds / 1e9, p.x, p.y, yaw):
            self.finish("stuck", f"at ({p.x:.1f}, {p.y:.1f})")
            return
        v, w, arrived = self.job.step(p.x, p.y, yaw)
        if arrived:
            goal = self.job.path[-1]
            self.finish("arrived", f"({hypot(p.x - goal[0], p.y - goal[1]):.2f} m from the goal)")
            return
        if self.job.off_route > OFF_ROUTE:
            self.finish("off_route", f"({self.job.off_route:.1f} m)")
            return
        self.send(v, w)
        self.record(t)

    def record(self, t):
        p = t.transform.translation
        if self.trail.poses:
            last = self.trail.poses[-1].pose.position
            if hypot(p.x - last.x, p.y - last.y) < 0.2:
                return
        pose = PoseStamped(header=t.header)
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = p.x, p.y, p.z - 0.2
        pose.pose.orientation = t.transform.rotation
        self.trail.poses.append(pose)
        self.trail.header.stamp = t.header.stamp
        self.driven.publish(self.trail)


def main():
    rclpy.init()
    try:
        rclpy.spin(FollowerNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
