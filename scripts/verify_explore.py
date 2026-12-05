"""Navigate by camera in worlds the AI has never seen, starting with an empty map.

verify_explore.py [SEED ...]      default 4001 4002 4003, about 4 minutes each
    --sand 4.0     how slippery the sand really is (the rover is not told; its first guess is 2)
    --no-learn     the rover keeps its first guess
    --json FILE    append one line of results per trip
The rover gets only images, depth (with stereo noise) and its own position.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float32MultiArray, String

from mars_nav import astar, costmap, ros_maps
from mars_world import generate as G, terrain as T

os.environ["ROS_DOMAIN_ID"] = str(10 + os.getpid() % 90)
os.environ["GZ_IP"] = "127.0.0.1"          # stay inside this computer: a Wi-Fi drop once froze a run
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
HALF_L, HALF_W = 0.65, 0.50
fails, summary = 0, []


def rock_gap(big, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = big[:, 0] - x, big[:, 1] - y
    u, v = np.abs(c * dx + s * dy) - HALF_L, np.abs(-s * dx + c * dy) - HALF_W
    d = np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0)
    return (d - big[:, 3:5].max(1)).min()


def pick_goals(true, seed, n=2):
    rng, here, goals = np.random.default_rng(seed), costmap.to_cell(*T.START), []
    free = np.argwhere(np.isfinite(true.cost))
    for _ in range(300):
        if len(goals) == n:
            break
        g = tuple(int(v) for v in free[rng.integers(len(free))])
        if 22 < np.hypot(g[0] - here[0], g[1] - here[1]) * T.CELL < 40:
            r = astar.plan(true.cost, here, g, T.CELL)
            if r.path:
                goals.append((g, r.cost))
                here = g
    return goals


def run(node, seed, tmp, a):
    global fails
    t = T.generate(seed)
    rocks = np.array([[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])
    true = costmap.build(t.height, t.label, rocks, (0, a.sand, 0))
    # Goals that can be reached even on sand of slipperiness 4, so that runs with different
    # sand drive the same trips.
    fair = costmap.build(t.height, t.label, rocks, (0, max(a.sand, 4.0), 0))
    if len(pick_goals(fair, seed)) < 2:
        print(f"world {seed}: skipped, slippery sand closes off the start")
        return True
    big = np.array([r for r in rocks if r[2] + r[5] - t.height_at(r[0], r[1])[0] > costmap.MAX_STEP])
    world = tmp / f"world{seed}"
    G.write(t, seed, world, look=T.random_look(np.random.default_rng(seed)))
    env = dict(os.environ, MARS_WORLD_DIR=str(world), GZ_PARTITION=f"explore_{os.getpid()}_{seed}")
    logfile = tmp / f"{seed}.log"
    proc = subprocess.Popen(["ros2", "launch", "mars_perception", "explore.launch.py", "gui:=false", "rviz:=false",
                             f"sand_slip:={a.sand}", f"learn_slip:={str(a.learn).lower()}"],
                            stdout=open(logfile, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    got, poses, subs, rolled, slips = {"plans": 0}, [], [], [], []

    def on_odom(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        poses.append((m.header.stamp.sec + m.header.stamp.nanosec / 1e9, p.x, p.y,
                      np.arctan2(R[1, 0], R[0, 0]), np.degrees(np.arccos(min(R[2, 2], 1)))))

    def on_plan(m):
        got["plans"] += 1

    def on_wheels(m):
        rolled.append((m.header.stamp.sec + m.header.stamp.nanosec / 1e9, abs(m.twist.twist.linear.x)))
    subs = [node.create_subscription(Odometry, "odom/wheel", on_wheels, 10),
            node.create_subscription(Float32MultiArray, "slip", lambda m: slips.append(list(m.data)), 10),
            node.create_subscription(Float32MultiArray, "ground_belief",
                                     lambda m: got.__setitem__("belief", list(m.data)), ros_maps.LATCHED),
            node.create_subscription(Odometry, "ground_truth/odom", on_odom, 10),
            node.create_subscription(PathMsg, "plan", on_plan, ros_maps.LATCHED),
            node.create_subscription(OccupancyGrid, "costmap", lambda m: got.__setitem__("map", m), ros_maps.LATCHED),
            node.create_subscription(String, "nav_status", lambda m: got.__setitem__("status", m.data), ros_maps.LATCHED)]
    click = node.create_publisher(PointStamped, "clicked_point", 1)

    def spin(until, limit):
        end = time.time() + limit
        while time.time() < end and not until():
            rclpy.spin_once(node, timeout_sec=0.1)
        return until()

    try:
        if not spin(lambda: "map" in got and len(poses) > 10, 60):
            return None
        spin(lambda: False, 4)
        drives = []
        for cell, best in pick_goals(fair, seed):
            gx, gy = costmap.to_world([cell])[0]
            got.pop("status", None)
            got["plans"] = 0
            poses.clear()
            rolled.clear()
            slips.clear()
            m = PointStamped()
            m.header.frame_id = "map"
            m.point.x, m.point.y = float(gx), float(gy)
            click.publish(m)
            # A pause while it looks for a way round is fine; "cancelled" may be followed by "driving".
            since = [time.time()]

            def over():
                if got.get("status") != "cancelled":
                    since[0] = time.time()
                return got.get("status") in ("arrived", "stuck", "tilted", "lost") or time.time() - since[0] > 30
            spin(over, 420)
            P = np.array(poses)
            dist = np.linalg.norm(np.diff(P[::10, 1:3], axis=0), axis=1).sum()
            gap = min(rock_gap(big, *p[1:4]) for p in P[::5])
            cells = [costmap.to_cell(*p[1:3]) for p in P[::5]]
            steep = max(true.slope[c] for c in cells)
            inside = np.mean([not np.isfinite(true.cost[c]) for c in cells])
            miss = np.hypot(P[-1, 1] - gx, P[-1, 2] - gy)
            ok = got.get("status") == "arrived" and miss < 1.5 and gap > 0 and P[:, 4].max() < 30
            fails += not ok
            W = np.array(rolled)
            wheel_m = float((W[1:, 1] * np.diff(W[:, 0])).sum())
            S = np.array(slips).reshape(-1, 5)
            belief = got.get("belief", [0.1, 2.0, 0.1, 0.3, 1.5, 0.3])
            # Compare each slip measurement with the truth: rate of the ground under it * climb.
            on = [t.label[costmap.to_cell(*q[2:4])] for q in S]
            row = dict(seed=seed, sand=a.sand, learn=a.learn, goal=[float(gx), float(gy)], status=got.get("status"),
                       arrived=bool(got.get("status") == "arrived"), time=float(P[-1, 0] - P[0, 0]), metres=float(dist),
                       wheel_metres=wheel_m, worst_slip=float(S[:, 0].max()) if len(S) else 0.0,
                       bad_metres=0.5 * int((S[:, 0] > 0.6).sum()), gap=float(gap), tilt=float(P[:, 4].max()),
                       sand_samples=int(sum(k == T.SAND for k in on)), belief=belief, plans=got["plans"],
                       slips=[[*map(float, q), int(k)] for q, k in zip(S, on)])
            if a.json:
                with open(a.json, "a") as f:
                    f.write(json.dumps(row) + "\n")
            print(f"[{'ok' if ok else 'FAIL'}] world {seed}, goal ({gx:.0f}, {gy:.0f}): {got.get('status')}, "
                  f"{miss:.2f} m from it; {dist:.0f} m in {P[-1,0]-P[0,0]:.0f} s, {got['plans']} routes; "
                  f"closest rock {gap:.2f} m, steepest {steep:.0f} deg, {inside:.0%} of the way on truly forbidden ground;\n"
                  f"     worst slip {row['worst_slip']:.0%}, {row['bad_metres']:.0f} m rolled above 60% slip, wheels rolled "
                  f"{wheel_m:.0f} m; believes sand is {belief[1]:.1f} +- {belief[4]:.1f}, truth {a.sand:.1f}", flush=True)
            drives.append(P)
            if got.get("status") != "arrived":
                break
        spin(lambda: False, 2)
        grid = np.array(got["map"].data, np.int8).reshape(T.N, T.N)
        known = grid != -1
        seen_bad, true_bad = grid == 100, ~np.isfinite(true.cost)
        inner = true.reason != costmap.MAP_EDGE
        hard = np.isin(true.reason, [costmap.ROCK]) & inner & known
        steep = np.isin(true.reason, [costmap.STEEP, costmap.STEEP_SAND]) & inner & known
        free = ~true_bad & known
        stats = (known[inner].mean(), seen_bad[hard].mean(), seen_bad[steep].mean(), seen_bad[free].mean())
        summary.append(stats)
        print(f"     map: {stats[0]:.0%} seen; of that, found {stats[1]:.0%} of rock zones and {stats[2]:.0%} of "
              f"steep zones; {stats[3]:.1%} of safe ground wrongly forbidden", flush=True)
        tag = "" if a.sand == 2 and a.learn else f"_sand{a.sand:g}_{'learn' if a.learn else 'fixed'}"
        np.savez_compressed(ROOT / f"data/explore_{seed}{tag}.npz", grid=grid, drives=np.array(drives, object))
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(25)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        # The simulator sometimes outlives its launcher. The folder name is unique to this run.
        subprocess.run(["pkill", "-KILL", "-f", f"gz sim .*{world}/mars.sdf"])
        for s in subs:
            node.destroy_subscription(s)
        node.destroy_publisher(click)
    text = logfile.read_text().split("user interrupted with ctrl-c")[0]
    if "Traceback" in text or "process has died" in text:
        fails += 1
        print(f"[FAIL] a node crashed, see {logfile}")
    cells = [(int(a), int(b)) for a, b in re.findall(r"(\d+) cells searched in (\d+) ms", text)]
    if cells:
        print(f"     planner: first search {cells[0][0]} cells, {cells[0][1]} ms; new routes after that "
              f"median {np.median([c[0] for c in cells[1:] or cells]):.0f} cells, "
              f"{np.median([c[1] for c in cells[1:] or cells]):.0f} ms")
    return True


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp(prefix="explore_"))
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="*", default=[4001, 4002, 4003])
    ap.add_argument("--sand", type=float, default=2.0)
    ap.add_argument("--no-learn", dest="learn", action="store_false")
    ap.add_argument("--json")
    a = ap.parse_args()
    print("logs:", tmp)
    rclpy.init()
    node = rclpy.create_node("verify_explore")
    for seed in a.seeds:
        if not (run(node, seed, tmp, a) or run(node, seed, tmp, a)):
            fails += 1
            print(f"[FAIL] world {seed}: the simulator never started properly")
    print("FAILED" if fails else "ALL PASS")
    sys.exit(bool(fails))
