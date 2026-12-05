"""Autonomous trips in Gazebo, scored against the true map. Takes about 9 minutes.

--short does one trip instead of three."""
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation
from std_msgs.msg import String

from mars_nav import costmap
from mars_world import terrain as T

os.environ["GZ_PARTITION"] = f"verify_{os.getpid()}"
os.environ["ROS_DOMAIN_ID"] = str(10 + os.getpid() % 90)
os.environ["GZ_IP"] = "127.0.0.1"          # stay inside this computer: a Wi-Fi drop once froze a run
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
t = T.generate(7)
rocks = np.array([[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])
cm = costmap.build(t.height, t.label, rocks)
big = np.array([r for r in rocks if r[2] + r[5] - t.height_at(r[0], r[1])[0] > costmap.MAX_STEP])
HALF_L, HALF_W = 0.65, 0.50            # rectangle around the wheels
GOALS = [(0, -20)] if "--short" in sys.argv else [(20, 22), (-20, 20), (0, -20)]
fails = 0


def check(ok, text):
    global fails
    fails += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {text}", flush=True)


def rock_gap(x, y, yaw):
    """Gap between the wheel rectangle and the nearest un-climbable rock (as a circle)."""
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = big[:, 0] - x, big[:, 1] - y
    u, v = np.abs(c * dx + s * dy) - HALF_L, np.abs(-s * dx + c * dy) - HALF_W
    d = np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0)
    return (d - big[:, 3:5].max(1)).min()


def off_path(xy, path):
    """Distance from each driven point to the nearest piece of the planned route."""
    a, b = path[:-1], path[1:]
    ab = b - a
    s = np.clip(((xy[:, None] - a) * ab).sum(-1) / (ab**2).sum(-1), 0, 1)
    return np.linalg.norm(xy[:, None] - (a + s[..., None] * ab), axis=-1).min(1)


log = tempfile.NamedTemporaryFile("w", prefix="verify_drive_", suffix=".log", delete=False)
print("log:", log.name)
proc = subprocess.Popen(["ros2", "launch", "mars_nav", "nav.launch.py", "gui:=false", "rviz:=false"],
                        stdout=log, stderr=log, start_new_session=True,
                        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
try:
    rclpy.init()
    node = rclpy.create_node("verify_drive")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    got, poses, commands = {}, [], []

    def on_odom(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        poses.append((m.header.stamp.sec + m.header.stamp.nanosec / 1e9, p.x, p.y,
                      np.arctan2(R[1, 0], R[0, 0]), np.degrees(np.arccos(min(R[2, 2], 1)))))

    node.create_subscription(Odometry, "ground_truth/odom", on_odom, 10)
    node.create_subscription(Path, "plan", lambda m: got.__setitem__("plan", m), latched)
    node.create_subscription(String, "nav_status", lambda m: got.__setitem__("status", m.data), latched)
    node.create_subscription(Twist, "cmd_vel", lambda m: commands.append((m.linear.x, m.angular.z)), 10)
    click = node.create_publisher(PointStamped, "clicked_point", 1)

    def spin(until, limit):
        end = time.time() + limit
        while time.time() < end and not until():
            rclpy.spin_once(node, timeout_sec=0.1)
        return until()

    def send(x, y):
        got.clear()
        poses.clear()
        commands.clear()
        m = PointStamped()
        m.header.frame_id = "map"
        m.point.x, m.point.y = float(x), float(y)
        click.publish(m)

    def ended():
        return got.get("status") not in (None, "driving")

    spin(lambda: len(poses) > 10 and click.get_subscription_count() > 0, 40)
    spin(lambda: False, 6)
    drives = []
    for goal in GOALS:
        send(*goal)
        spin(ended, 300)
        if not poses or not got.get("plan") or not got["plan"].poses:
            check(False, f"goal {goal}: status {got.get('status')}, no route")
            continue
        P = np.array(poses)
        plan = np.array([[p.pose.position.x, p.pose.position.y] for p in got["plan"].poses])
        drives.append((plan, P))
        dist = np.linalg.norm(np.diff(P[::10, 1:3], axis=0), axis=1).sum()
        off = off_path(P[::5, 1:3], plan)
        gap = min(rock_gap(*p[1:4]) for p in P[::5])
        steep = max(cm.slope[costmap.to_cell(*p[1:3])] for p in P[::5])
        miss = np.hypot(*(P[-1, 1:3] - goal))
        took = P[-1, 0] - P[0, 0]
        check(got.get("status") == "arrived" and miss < 0.5 and gap > 0 and off.max() < 0.35,
              f"goal {goal}: {got.get('status')}, {miss:.2f} m from it; {dist:.1f} m in {took:.0f} s; "
              f"off route mean {off.mean()*100:.0f} cm, max {off.max()*100:.0f} cm; closest rock {gap:.2f} m; "
              f"steepest {steep:.0f} deg, worst tilt {P[:, 4].max():.0f} deg")
    if len(drives) == 3:
        np.savez(os.path.join(tempfile.gettempdir(), "drive_log.npz"),
                 **{f"{k}{i}": v for i, d in enumerate(drives) for k, v in zip(("plan", "driven"), d)})

    # New goal, then cancel half-way by clicking somewhere impossible.
    send(0, -5)
    spin(lambda: False, 8)
    send(500, 500)
    spin(ended, 10)
    spin(lambda: False, 3)
    n = len(poses)
    spin(lambda: False, 2)
    check(got.get("status") == "cancelled" and np.hypot(*np.subtract(poses[-1][1:3], poses[n - 1][1:3])) < 0.02,
          "an impossible goal cancels the drive and the rover stands still")

    # Wall it in with something the map does not know about.
    _, x, y, yaw, _ = poses[-1]
    z = t.height_at(x, y)[0] + 0.5
    walls = ""
    for k in range(4):
        a, d = yaw + k * np.pi / 2, 1.1
        walls += (f"<collision name='c{k}'><pose>{x + d*np.cos(a):.3f} {y + d*np.sin(a):.3f} {z:.3f} 0 0 {a:.3f}</pose>"
                  f"<geometry><box><size>0.2 2.4 2.0</size></box></geometry></collision>")
    sdf = f"<sdf version='1.10'><model name='pen'><static>true</static><link name='l'>{walls}</link></model></sdf>"
    r = subprocess.run(["gz", "service", "-s", "/world/mars/create", "--reqtype", "gz.msgs.EntityFactory",
                        "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req", f'sdf: "{sdf}"'],
                       capture_output=True, text=True)
    assert "true" in r.stdout, r
    spin(lambda: False, 1)
    send(20, 22)
    spin(ended, 60)
    spin(lambda: False, 1)
    check(got.get("status") == "stuck" and commands[-1] == (0.0, 0.0),
          f"boxed in by unknown walls: status {got.get('status')}, last command {commands[-1]}")

    # It must still work afterwards: take the walls away and drive again.
    subprocess.run(["gz", "service", "-s", "/world/mars/remove", "--reqtype", "gz.msgs.Entity",
                    "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req",
                    'name: "pen", type: MODEL'], capture_output=True)
    spin(lambda: False, 1)
    send(0, -14)
    spin(ended, 90)
    check(got.get("status") == "arrived", f"walls removed, new goal: {got.get('status')}")
finally:
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
text = open(log.name).read().split("user interrupted with ctrl-c")[0]
check("Traceback" not in text and "process has died" not in text, "no node crashed during the run")
print("FAILED" if fails else "ALL PASS")
sys.exit(bool(fails))
