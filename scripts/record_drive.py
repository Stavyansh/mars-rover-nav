"""Drive a loop in Gazebo and save what the sensors saw, to develop SLAM without the simulator.

record_drive.py [SEED ...] [--out data/drives]      about 5 minutes and 500 MB each
The rover drives start > A > B > start > A with the true map, so the last part is ground it has
seen before, in the same direction. The true pose is saved for scoring only.
"""
import argparse
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, str(Path(__file__).parent))
from verify_explore import pick_goals  # noqa: E402  (also picks a private ROS channel)

from mars_nav import costmap, ros_maps  # noqa: E402
from mars_world import generate as G, terrain as T  # noqa: E402
import os  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec / 1e9


def record(node, seed, out, tmp):
    t = T.generate(seed)
    rocks = np.array([[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])
    goals = [tuple(costmap.to_world([g])[0]) for g, _ in pick_goals(costmap.build(t.height, t.label, rocks), seed)]
    if len(goals) < 2:
        print(f"world {seed}: skipped, no goals")
        return False
    world = tmp / f"world{seed}"
    G.write(t, seed, world, look=T.random_look(np.random.default_rng(seed)))
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MARS_WORLD_DIR=str(world), GZ_PARTITION=f"record_{os.getpid()}_{seed}")
    proc = subprocess.Popen(["ros2", "launch", "mars_nav", "nav.launch.py", "gui:=false", "rviz:=false"],
                            stdout=open(tmp / f"{seed}.log", "w"), stderr=subprocess.STDOUT, env=env,
                            start_new_session=True, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    conv, got = CvBridge(), {}
    imu, wheels, true, frames, waiting = [], [], [], [], {}

    def on_true(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        true.append((stamp(m), p.x, p.y, p.z, q.x, q.y, q.z, q.w))

    def on_imu(m):
        w, a = m.angular_velocity, m.linear_acceleration
        imu.append((stamp(m), w.x, w.y, w.z, a.x, a.y, a.z))

    def on_frame(kind, m):
        s = stamp(m)
        waiting.setdefault(s, {})[kind] = m
        if len(waiting[s]) == 2:
            pair = waiting.pop(s)
            if not frames or s - frames[-1] > 0.15:              # 5 a second
                mm = np.nan_to_num(conv.imgmsg_to_cv2(pair["depth"], "passthrough") * 1000, nan=0, posinf=0, neginf=0)
                mm[mm > 60000] = 0
                fast = [cv2.IMWRITE_PNG_COMPRESSION, 1]
                cv2.imwrite(str(out / f"{len(frames):05d}_grey.png"), conv.imgmsg_to_cv2(pair["image"], "mono8"), fast)
                cv2.imwrite(str(out / f"{len(frames):05d}_depth.png"), mm.astype(np.uint16), fast)
                frames.append(s)
            for old in [k for k in waiting if k < s]:
                del waiting[old]
    subs = [node.create_subscription(Odometry, "ground_truth/odom", on_true, 50),
            node.create_subscription(Imu, "imu", on_imu, 200),
            node.create_subscription(Odometry, "odom/wheel", lambda m: wheels.append(
                (stamp(m), m.twist.twist.linear.x, m.twist.twist.angular.z)), 50),
            node.create_subscription(Image, "camera/image", lambda m: on_frame("image", m), 10),
            node.create_subscription(Image, "camera/depth", lambda m: on_frame("depth", m), 10),
            node.create_subscription(CameraInfo, "camera/camera_info", lambda m: got.__setitem__("info", m), 1),
            node.create_subscription(String, "nav_status", lambda m: got.__setitem__("status", m.data), ros_maps.LATCHED)]
    tf = Buffer()
    listener = TransformListener(tf, node)
    click = node.create_publisher(PointStamped, "clicked_point", 1)

    def spin(until, limit):
        end = time.time() + limit
        while time.time() < end and not until():
            rclpy.spin_once(node, timeout_sec=0.1)
        return until()
    legs = []
    try:
        if not spin(lambda: len(frames) > 3 and "info" in got and click.get_subscription_count()
                    and tf.can_transform("base_link", "camera_optical_frame", Time()), 60):
            print(f"world {seed}: the simulator did not start")
            return False
        spin(lambda: False, 6)                    # stand still: a real rover measures its gyro error here
        x = tf.lookup_transform("base_link", "camera_optical_frame", Time()).transform
        for gx, gy in (*goals, T.START, goals[0]):
            got.pop("status", None)
            m = PointStamped()
            m.header.frame_id = "map"
            m.point.x, m.point.y = float(gx), float(gy)
            click.publish(m)
            spin(lambda: got.get("status") not in (None, "driving"), 420)
            legs.append((true[-1][0], got.get("status")))
            if got.get("status") != "arrived":
                break
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(25)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        subprocess.run(["pkill", "-KILL", "-f", f"gz sim .*{world}/mars.sdf"])
        for s in subs:
            node.destroy_subscription(s)
        listener.unregister()
    true = np.array(true)
    k = got["info"].k
    np.savez(out / "log.npz", imu=np.array(imu), wheels=np.array(wheels), true=true, frames=np.array(frames),
             K=np.array(k).reshape(3, 3), legs=np.array([s for s, _ in legs]),
             cam=np.array([x.translation.x, x.translation.y, x.translation.z,
                           x.rotation.x, x.rotation.y, x.rotation.z, x.rotation.w]))
    dist = np.linalg.norm(np.diff(true[::10, 1:3], axis=0), axis=1).sum()
    gap = np.diff(frames).max()
    print(f"world {seed}: {' '.join(s for _, s in legs)}; {dist:.0f} m, {true[-1, 0]-true[0, 0]:.0f} s, "
          f"{len(frames)} frames, longest gap {gap:.2f} s, {len(imu)} IMU readings", flush=True)
    return len(legs) == 4 and legs[-1][1] == "arrived"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="*", default=[5001, 5002, 5003])
    ap.add_argument("--out", default=str(ROOT / "data/drives"))
    a = ap.parse_args()
    if len(a.seeds) > 1:          # a second world in the same process got no camera images
        sys.exit(max([subprocess.call([sys.executable, __file__, str(s), "--out", a.out]) for s in a.seeds]))
    tmp = Path(tempfile.mkdtemp(prefix="record_"))
    print("logs:", tmp, flush=True)
    rclpy.init()
    node = rclpy.create_node("record_drive")
    ok = [record(node, s, Path(a.out) / str(s), tmp) for s in a.seeds]
    sys.exit(not all(ok))
