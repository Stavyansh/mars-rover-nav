"""Camera, IMU and wheels -> the rover's position, in place of the simulator's.

in : /camera/image, /camera/depth, /camera/camera_info, /imu, /odom/wheel
out: tf odom -> base_link (smooth, drifts) and map -> odom (the correction, jumps at a loop closure),
     /slam/pose (the same as one pose, for scoring), /slam/path (the keyframes, for RViz)
Given: the start position, which is where the map begins. Heading there too.
"""
import threading

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, Imu
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from mars_nav import ros_maps

from . import se3
from .inertial import NoisyImu
from .slam import Slam


def seconds(m):
    return m.header.stamp.sec + m.header.stamp.nanosec / 1e9


def fill(pose, T):
    """Write a 4x4 pose into a Pose or Transform message."""
    p = pose.position if hasattr(pose, "position") else pose.translation
    q = pose.orientation if hasattr(pose, "orientation") else pose.rotation
    p.x, p.y, p.z = map(float, T[:3, 3])
    q.x, q.y, q.z, q.w = map(float, Rotation.from_matrix(T[:3, :3]).as_quat())


class SlamNode(Node):
    def __init__(self):
        super().__init__("slam")
        x, y, z, yaw = self.declare_parameter("start", [0.0, 0.0, 0.0, 0.0]).value
        self.start = se3.make(se3.exp([0, 0, yaw]), [x, y, z])
        self.loops = self.declare_parameter("loops", True).value
        self.image_noise = self.declare_parameter("image_noise", 0.02).value       # sigma, 1 = white
        self.depth_noise = self.declare_parameter("depth_noise", True).value
        seed = self.declare_parameter("noise_seed", 5).value
        self.rng, self.imu_noise = np.random.default_rng(seed), NoisyImu(np.random.default_rng(seed + 1))
        self.conv, self.slam, self.K, self.waiting, self.last = CvBridge(), None, None, {}, -1.0
        self.reported = 0
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.cast = TransformBroadcaster(self)
        self.pose_pub = self.create_publisher(Odometry, "slam/pose", 10)
        self.path_pub = self.create_publisher(Path, "slam/path", ros_maps.LATCHED)
        self.create_subscription(Imu, "imu", self.on_imu, 200)
        self.create_subscription(Odometry, "odom/wheel", self.on_wheels, 50)
        self.create_subscription(CameraInfo, "camera/camera_info", self.on_info, 1)
        self.create_subscription(Image, "camera/image", lambda m: self.on_image("image", m), 5)
        self.create_subscription(Image, "camera/depth", lambda m: self.on_image("depth", m), 5)
        # The camera work takes 30 ms and a loop closure much more; the IMU must not wait for it.
        self.newest, self.there, self.count, self.now = None, threading.Event(), 0, 0.0
        threading.Thread(target=self.watch, daemon=True).start()

    def on_info(self, m):
        if self.slam is not None:
            return
        try:
            t = self.tf.lookup_transform("base_link", "camera_optical_frame", Time()).transform
        except TransformException:
            return
        q, p = t.rotation, t.translation
        X = se3.make(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [p.x, p.y, p.z])
        self.K = np.array(m.k).reshape(3, 3)
        self.slam = Slam(self.start, self.K, X, use_loops=self.loops)
        self.listener.unregister()                     # or it would read back all that we publish
        self.get_logger().info("standing still for 3 s to measure the gyro's error")

    def on_wheels(self, m):
        if self.slam:
            self.slam.on_wheels(m.twist.twist.linear.x)

    def on_imu(self, m):
        s = self.slam
        if s is None:
            return
        w, a = m.angular_velocity, m.linear_acceleration
        s.on_imu(seconds(m), *self.imu_noise(np.array([w.x, w.y, w.z]), np.array([a.x, a.y, a.z])))
        self.count, self.now = self.count + 1, seconds(m)
        if not s.keys or self.count % 2:
            return                                     # no position yet: everybody waits
        fix, dead = s.fix, s.dead
        T, smooth = fix[0] @ dead, fix[1] @ dead
        out = []
        for parent, child, x in (("odom", "base_link", smooth), ("map", "odom", T @ se3.inv(smooth))):
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = m.header.stamp, parent, child
            fill(t.transform, x)
            out.append(t)
        self.cast.sendTransform(out)
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = m.header.stamp, "map", "base_link"
        fill(o.pose.pose, T)
        self.pose_pub.publish(o)

    def on_image(self, kind, m):
        t = seconds(m)
        self.waiting.setdefault(t, {})[kind] = m
        if self.slam is None or len(self.waiting[t]) < 2:
            for old in sorted(self.waiting)[:-5]:
                del self.waiting[old]
            return
        pair = self.waiting.pop(t)
        for old in [k for k in self.waiting if k < t]:
            del self.waiting[old]
        if t - self.last < 0.15:                       # 5 a second is plenty at half a metre per second
            return
        self.last = t
        self.newest = pair                             # an older pair still waiting is dropped
        self.there.set()

    def watch(self):
        """Camera thread."""
        while rclpy.ok():
            if self.there.wait(0.5):
                self.there.clear()
                self.work(self.newest)

    def work(self, pair):
        m, t = pair["image"], seconds(pair["image"])
        grey = self.conv.imgmsg_to_cv2(pair["image"], "mono8").astype(np.float32)
        grey = np.clip(grey + self.rng.normal(0, 255 * self.image_noise, grey.shape), 0, 255).astype(np.uint8)
        depth = self.conv.imgmsg_to_cv2(pair["depth"], "passthrough").astype(float)
        if self.depth_noise:
            depth = depth + self.rng.standard_normal(depth.shape) * 0.0033 * depth**2
        s = self.slam
        before = len(s.loops)
        if s.on_frame(t, grey, depth):
            self.draw(m.header.stamp)
            if len(s.keys) == 1:
                self.get_logger().info("ready: position known from now on")
        if len(s.loops) > before and len(s.keys) - self.reported > 20:
            self.reported = len(s.keys)
            i, j, pairs, _, _ = s.loops[-1]
            self.get_logger().info(f"seen this place before: keyframe {j} = {i} ({pairs} points agree)")
        self.get_logger().info(f"{len(s.keys)} keyframes, {len(s.loops)} loops, {len(s.refused)} refused, "
                               f"{s.lost} frames without a match, "
                               f"{self.now - t:.2f} s from image to position", throttle_duration_sec=30.0)

    def draw(self, stamp):
        if not self.path_pub.get_subscription_count():
            return
        path = Path()
        path.header.stamp, path.header.frame_id = stamp, "map"
        for T in self.slam.graph.T:
            p = PoseStamped()
            p.header = path.header
            fill(p.pose, T)
            path.poses.append(p)
        self.path_pub.publish(path)


def main():
    rclpy.init()
    try:
        rclpy.spin(SlamNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
