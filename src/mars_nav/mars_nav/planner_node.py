"""ROS wrapper around replanner.py.

in : /clicked_point or /goal_pose, the rover pose from TF, /nav_status,
     and /costmap when the parameter map is "camera"
out: /plan (an empty plan means: stop, no route)
     with map "truth" also /costmap and /terrain_cost, made from the simulator's true map
"""
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformException, TransformListener

from mars_world import terrain as T, world_dir

from . import costmap, ros_maps
from .replanner import Replanner

GIVE_UP = 15.0             # seconds without any route before dropping the goal


class Planner(Node):
    def __init__(self):
        super().__init__("planner")
        self.core, self.truth = Replanner(), None
        self.goal_xy = self.blocked_since = None
        self.ground = T.Terrain(np.load(world_dir() / "ground_truth.npz")["height"], None, [])
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.plan_pub = self.create_publisher(Path, "plan", ros_maps.LATCHED)
        if self.declare_parameter("map", "truth").value == "truth":
            self.use_truth()
        else:
            self.create_subscription(OccupancyGrid, "costmap", self.on_map, ros_maps.LATCHED)
        self.create_subscription(PointStamped, "clicked_point", lambda m: self.go(m.header, m.point), 1)
        self.create_subscription(PoseStamped, "goal_pose", lambda m: self.go(m.header, m.pose.position), 1)
        self.create_subscription(String, "nav_status", self.on_status, 1)
        self.get_logger().info("ready: click a goal in RViz with 'Publish Point'")

    def use_truth(self):
        w = np.load(world_dir() / "ground_truth.npz")
        self.truth = costmap.build(w["height"], w["label"], w["rocks"])
        self.core.set_map(self.truth.cost)
        self.grid_pub = self.create_publisher(OccupancyGrid, "costmap", ros_maps.LATCHED)
        self.cloud_pub = self.create_publisher(PointCloud2, "terrain_cost", ros_maps.LATCHED)
        stamp = self.get_clock().now().to_msg()
        self.grid_pub.publish(ros_maps.grid_msg(self.truth.cost, stamp))
        self.cloud_pub.publish(ros_maps.cloud_msg(self.truth.cost, w["height"], stamp))

    def on_map(self, m):
        self.core.set_map(ros_maps.grid_cost(m))
        if self.goal_xy is not None:
            self.replan()

    def on_status(self, m):
        if m.data in ("arrived", "stuck", "tilted", "lost"):
            self.goal_xy = None                  # the trip is over, one way or another
        elif m.data == "off_route" and self.goal_xy is not None:
            self.core.drop_route()
            self.replan()

    def go(self, header, p):
        if header.frame_id != "map":
            self.get_logger().error(f"goal must be in frame 'map', got '{header.frame_id}'")
            return
        if self.core.cost is None:
            self.get_logger().warning("no map yet")
            return
        goal = costmap.to_cell(p.x, p.y)
        if not self.core.safe(goal):
            inside = all(0 <= i < T.N for i in goal)
            why = ("off the map" if not inside else costmap.REASONS[int(self.truth.reason[goal])]
                   if self.truth else "on forbidden ground")
            self.get_logger().warning(f"no plan: goal is {why}")
            self.goal_xy = None
            self.publish([])
            return
        self.goal_xy, self.blocked_since = (p.x, p.y), None
        self.core.set_goal(goal)
        self.replan()

    def replan(self):
        try:
            here = self.tf.lookup_transform("map", "base_link", Time()).transform.translation
        except TransformException as e:
            self.get_logger().error(f"do not know where the rover is yet: {e}")
            return
        t0 = time.perf_counter()
        status, route = self.core.step(costmap.to_cell(here.x, here.y))
        ms = 1000 * (time.perf_counter() - t0)
        now = self.get_clock().now().nanoseconds / 1e9
        if status == "blocked":
            if self.blocked_since is None:
                self.blocked_since = now
                self.get_logger().warning("no route right now: stopping")
                self.publish([])
            if self.truth or now - self.blocked_since > GIVE_UP:
                self.get_logger().warning("no route: giving up on this goal")
                self.goal_xy = None
            return
        if status == "keep":
            return
        self.blocked_since = None
        xy = costmap.to_world(route)
        self.publish(xy)
        length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        self.get_logger().info(
            f"route to ({self.goal_xy[0]:.1f}, {self.goal_xy[1]:.1f}): {length:.1f} m, "
            f"cost {self.core.planned_cost:.1f}, {self.core.expanded} cells searched in {ms:.0f} ms")

    def draw_height(self, x, y):
        """Only so that RViz draws the line on the ground; nothing navigates by it."""
        return float(self.ground.height_at(x, y)[0]) + 0.15

    def publish(self, xy):
        msg = Path(header=Header(frame_id="map", stamp=self.get_clock().now().to_msg()))
        for x, y in xy:
            pose = PoseStamped(header=msg.header)
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            pose.pose.position.z = self.draw_height(x, y)
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        self.plan_pub.publish(msg)


def main():
    rclpy.init()
    try:
        rclpy.spin(Planner())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass                                # Ctrl+C: the process is ending anyway


if __name__ == "__main__":
    main()
