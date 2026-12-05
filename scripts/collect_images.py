"""Render labelled camera images from random worlds.

collect_images.py OUT FIRST_SEED N_WORLDS [--cams 20]
Each world gets its own shape, colours and sun. Saves OUT/<seed>.npz.
"""
import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/mars_world"), str(ROOT / "src/mars_perception")]
from mars_perception import camera as C  # noqa: E402
from mars_world import generate as G, terrain as T  # noqa: E402

W, H, FOV = 640, 480, 1.4                         # same as the rover's camera
OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # optical -> link axes

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("first", type=int)
ap.add_argument("count", type=int)
ap.add_argument("--cams", type=int, default=20)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
os.environ["GZ_PARTITION"] = f"collect_{os.getpid()}"
os.environ["ROS_DOMAIN_ID"] = str(10 + os.getpid() % 90)
os.environ["GZ_IP"] = "127.0.0.1"          # stay inside this computer: a Wi-Fi drop once froze a run
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
import rclpy  # noqa: E402
from cv_bridge import CvBridge  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402


def random_pose(t, rng):
    """Where the mast camera would be with the rover standing at a random spot."""
    while True:
        x, y = rng.uniform(-27, 27, 2)
        if all(np.hypot(x - r.x, y - r.y) > max(r.rx, r.ry) + 0.9 for r in t.rocks):
            break
    e = 0.5
    n = np.array([t.height_at(x - e, y)[0] - t.height_at(x + e, y)[0],
                  t.height_at(x, y - e)[0] - t.height_at(x, y + e)[0], 2 * e])
    n /= np.linalg.norm(n)
    yaw = rng.uniform(-np.pi, np.pi)
    f = np.array([np.cos(yaw), np.sin(yaw), 0])
    f -= f @ n * n
    f /= np.linalg.norm(f)
    body = np.column_stack([f, np.cross(n, f), n])
    wobble = Rotation.from_euler("YX", rng.normal(0, np.radians(3), 2)).as_matrix()
    pos = np.array([x, y, t.height_at(x, y)[0]]) + body @ [0.30, 0, 1.04]
    return pos, body @ wobble @ Rotation.from_euler("Y", np.radians(20)).as_matrix()


def capture(seed):
    rng = np.random.default_rng(seed)
    t = T.generate(seed)
    look = T.random_look(rng)
    poses = [random_pose(t, rng) for _ in range(a.cams)]
    extra = '<model name="cams"><static>true</static>'
    for i, (p, R) in enumerate(poses):
        rpy = Rotation.from_matrix(R).as_euler("xyz")
        extra += (f'<link name="l{i}"><pose>{" ".join(f"{v:.6f}" for v in [*p, *rpy])}</pose>'
                  f'<sensor name="c{i}" type="rgbd_camera"><always_on>1</always_on><update_rate>1</update_rate>'
                  f'<topic>c{i}</topic><camera><horizontal_fov>{FOV}</horizontal_fov><image><width>{W}</width>'
                  f'<height>{H}</height></image><clip><near>0.1</near><far>90</far></clip></camera></sensor></link>')
    extra += "</model>"
    with tempfile.TemporaryDirectory(prefix="collect_") as tmp:
        G.write(t, seed, tmp, extra, look)
        log = open(Path(tmp) / "log", "w")
        topics = [f"/c{i}/{k}" for i in range(a.cams) for k in ("image", "depth_image")]
        procs = [subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True) for cmd in (
            ["gz", "sim", "-s", "-r", "--headless-rendering", f"{tmp}/mars.sdf"],
            ["ros2", "run", "ros_gz_bridge", "parameter_bridge",
             *[f"{n}@sensor_msgs/msg/Image[gz.msgs.Image" for n in topics]])]
        node, got, seen, conv = rclpy.create_node("collect"), {}, {}, CvBridge()

        def store(n, m):
            seen[n] = seen.get(n, 0) + 1
            if seen[n] == 3:                      # skip frames from before textures load
                got[n] = conv.imgmsg_to_cv2(m, "rgb8" if n.endswith("/image") else "passthrough").copy()
        for n in topics:
            node.create_subscription(Image, n, lambda m, n=n: store(n, m), 1)
        try:
            end = time.time() + 60
            while len(got) < len(topics) and time.time() < end:
                rclpy.spin_once(node, timeout_sec=0.2)
        finally:
            node.destroy_node()
            for p in procs:
                os.killpg(p.pid, signal.SIGINT)
            for p in procs:
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
        if len(got) < len(topics):
            print(f"seed {seed}: only {len(got)}/{len(topics)} images", flush=True)
            return False
    rocks = np.array([[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])
    dirs, images, labels, depths = C.rays(W, H, FOV), [], [], []
    for i, (p, R) in enumerate(poses):
        D = got[f"/c{i}/depth_image"].astype(float)
        pts = C.to_map(D, dirs, R @ OPTICAL, p)
        images.append(cv2.resize(got[f"/c{i}/image"], C.SIZE, interpolation=cv2.INTER_AREA))
        labels.append(C.true_labels(D, pts, t.label, rocks)[::2, ::2])
        depths.append(D[::2, ::2].astype(np.float32))
    np.savez_compressed(a.out / f"{seed}.npz", image=np.array(images), label=np.array(labels),
                        depth=np.array(depths))
    return True


rclpy.init()
for seed in range(a.first, a.first + a.count):
    if not (a.out / f"{seed}.npz").exists():
        t0 = time.time()
        if not any(capture(seed) for _ in range(2)):
            sys.exit(f"seed {seed}: no images; run `gz sim -s -v 4` on that world to see why")
        print(f"seed {seed}: {time.time() - t0:.0f} s", flush=True)
