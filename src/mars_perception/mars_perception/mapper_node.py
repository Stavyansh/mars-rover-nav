"""Labels + depth + pose -> /costmap (for the planner) and /terrain_cost (for RViz).

Also listens to /slip: what the rover feels on one patch of sand changes the cost of all sand.
/ground_belief: slipperiness of soil, sand, bedrock, then the uncertainty of each.
"""
import time
from collections import OrderedDict

import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformException, TransformListener

from mars_nav import ros_maps
from mars_nav.slip import GroundBelief, TrapDetector
from mars_world import terrain as T

from . import camera as C
from .mapping import TerrainMap, stereo_noise


WHEEL_SPOTS = np.array([(x, y) for x in (-0.5, 0.0, 0.5) for y in (-0.42, 0.42)])


class MapperNode(Node):
    def __init__(self):
        super().__init__("mapper")
        self.noisy = self.declare_parameter("depth_noise", True).value
        self.learn = self.declare_parameter("learn_slip", True).value
        self.belief, self.trap = GroundBelief(), TrapDetector()
        self.rates = self.belief.mean.copy()         # what the map currently uses
        self.rng = np.random.default_rng(1)
        self.map, self.conv, self.dirs = TerrainMap(), CvBridge(), None
        self.depths, self.waiting = OrderedDict(), None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.grid_pub = self.create_publisher(OccupancyGrid, "costmap", ros_maps.LATCHED)
        self.cloud_pub = self.create_publisher(PointCloud2, "terrain_cost", ros_maps.LATCHED)
        self.create_subscription(CameraInfo, "camera/camera_info", self.on_info, 1)
        self.create_subscription(Image, "camera/depth", self.on_depth, 5)
        self.create_subscription(Image, "camera/labels", self.on_labels, 5)
        self.terrain_pub = self.create_publisher(Image, "terrain", ros_maps.LATCHED)
        self.belief_pub = self.create_publisher(Float32MultiArray, "ground_belief", ros_maps.LATCHED)
        self.create_subscription(Float32MultiArray, "slip", self.on_slip, 10)
        self.create_timer(0.05, self.tick)
        self.create_timer(1.0, self.publish)

    def on_info(self, m):
        if self.dirs is None:
            self.dirs = C.rays(m.width, m.height, 2 * np.arctan(m.width / 2 / m.k[0]))[::2, ::2]

    @staticmethod
    def key(m):
        return m.header.stamp.sec, m.header.stamp.nanosec

    def on_depth(self, m):
        self.depths[self.key(m)] = m
        while len(self.depths) > 15:
            self.depths.popitem(last=False)

    def on_labels(self, m):
        self.waiting = m

    def on_slip(self, m):
        slip, climb, x, y, yaw = m.data
        bad = self.trap.add(slip, x, y, yaw)
        if bad and self.learn:
            col, row = np.round((np.array(bad) - (T.X_MIN, T.Y_MIN)) / T.CELL).astype(int).clip(0, T.N - 1)
            self.map.traps[row, col] = True
            self.get_logger().warning(f"wheels spinning at ({x:.1f}, {y:.1f}): avoiding what is ahead")
        c, s = np.cos(yaw), np.sin(yaw)
        spots = WHEEL_SPOTS @ [[c, s], [-s, c]] + (x, y)
        col, row = np.round((spots - (T.X_MIN, T.Y_MIN)) / T.CELL).astype(int).clip(0, T.N - 1).T
        under = self.map.classes(row, col)
        if not self.learn or under[0] > T.BEDROCK or (under != under[0]).any():
            return                              # wheels on different ground: whose slip is it?
        kind = int(under[0])
        surprise = self.belief.update(kind, slip, climb)
        self.belief_pub.publish(Float32MultiArray(data=[*self.belief.mean, *self.belief.std]))
        # Redrawing the map for every tiny change would keep the planner busy for nothing.
        if abs(self.belief.cautious[kind] - self.rates[kind]) > 0.15:
            self.rates = self.belief.cautious
            self.get_logger().info(
                f"{T.CLASS_NAMES[kind]}: slip {slip:.0%} on a {np.degrees(np.arcsin(climb)):.0f} deg climb, "
                f"{surprise:+.0%} against expected. Slipperiness is now {self.rates[kind]:.1f}")

    def tick(self):
        """Use the newest label image once its depth image and pose have both arrived."""
        m = self.waiting
        if m is None or self.dirs is None or self.key(m) not in self.depths:
            return
        try:
            t = self.tf.lookup_transform("map", m.header.frame_id, Time.from_msg(m.header.stamp)).transform
        except TransformException:
            return                              # pose for that instant not here yet
        self.waiting = None
        depth = self.conv.imgmsg_to_cv2(self.depths[self.key(m)], "passthrough")[::2, ::2].astype(float)
        if self.noisy:
            depth = stereo_noise(depth, self.rng)
        q = t.rotation
        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        o = np.array([t.translation.x, t.translation.y, t.translation.z])
        self.map.add(self.conv.imgmsg_to_cv2(m, "mono8"), depth, C.to_map(depth, self.dirs, R, o))

    def publish(self):
        if not self.map.frames:
            return
        t0 = time.perf_counter()
        cm, known = self.map.costmap(self.rates)
        stamp = self.get_clock().now().to_msg()
        self.grid_pub.publish(ros_maps.grid_msg(cm.cost, stamp, known))
        if self.terrain_pub.get_subscription_count():       # for the mission planner's energy sums
            kind = self.map.classes().astype(np.float32)
            kind[kind > T.BEDROCK] = -1                      # rock or unseen
            m = self.conv.cv2_to_imgmsg(np.dstack([self.map.height().astype(np.float32), kind]), "32FC2")
            m.header.stamp, m.header.frame_id = stamp, "map"
            self.terrain_pub.publish(m)
        if self.cloud_pub.get_subscription_count():
            self.cloud_pub.publish(ros_maps.cloud_msg(cm.cost, np.nan_to_num(self.map.height()), stamp, known))
        self.get_logger().info(
            f"{self.map.frames} frames, {known.mean():.0%} of the map known, "
            f"update {1000*(time.perf_counter()-t0):.0f} ms", throttle_duration_sec=20.0)


def main():
    rclpy.init()
    try:
        rclpy.spin(MapperNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
