"""Start the whole system headless, send goals like an RViz click, check /plan."""
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2

from mars_nav import astar, costmap
from mars_world import terrain as T

os.environ["GZ_PARTITION"] = f"verify_{os.getpid()}"
os.environ["ROS_DOMAIN_ID"] = str(10 + os.getpid() % 90)
os.environ["GZ_IP"] = "127.0.0.1"          # stay inside this computer: a Wi-Fi drop once froze a run
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
RVIZ = "--rviz" in sys.argv
t = T.generate(7)
cm = costmap.build(t.height, t.label, np.array(
    [[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks]))
log = tempfile.NamedTemporaryFile("w", prefix="verify_planner_", suffix=".log", delete=False)
print("log:", log.name)
proc = subprocess.Popen(["ros2", "launch", "mars_nav", "nav.launch.py", "gui:=false", "drive:=false",
                         f"rviz:={'true' if RVIZ else 'false'}"], stdout=log, stderr=log,
                        start_new_session=True,
                        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
fails = 0


def check(ok, text):
    global fails
    fails += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {text}", flush=True)


try:
    rclpy.init()
    node, got = rclpy.create_node("verify_planner"), {}
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    for topic, kind in (("plan", Path), ("costmap", OccupancyGrid), ("terrain_cost", PointCloud2)):
        node.create_subscription(kind, topic, lambda m, k=topic: got.__setitem__(k, m), latched)
    click = node.create_publisher(PointStamped, "clicked_point", 1)

    def spin(until, limit):
        end = time.time() + limit
        while time.time() < end and not until():
            rclpy.spin_once(node, timeout_sec=0.1)
        return until()

    check(spin(lambda: {"costmap", "terrain_cost"} <= got.keys(), 40), "costmap and 3D cost received")
    spin(lambda: False, 10)                    # let the rover spawn and settle
    grid = np.array(got["costmap"].data).reshape(T.N, T.N)
    check(((grid == 100) == ~np.isfinite(cm.cost)).all(), "published grid has the right forbidden cells")

    def ask(x, y):
        got.pop("plan", None)
        m = PointStamped()
        m.header.frame_id = "map"
        m.point.x, m.point.y = float(x), float(y)
        click.publish(m)
        spin(lambda: "plan" in got, 10)
        return np.array([[p.pose.position.x, p.pose.position.y] for p in got["plan"].poses]) \
            if "plan" in got else None

    for goal in ((20, 22), (0, -20), (-20, 20)):
        xy = ask(*goal)
        if xy is None or not len(xy):
            check(False, f"goal {goal}: no plan")
            continue
        cells = [costmap.to_cell(*p) for p in xy]
        cost = sum(astar.line_cost(cm.cost, a, b, T.CELL) for a, b in zip(cells, cells[1:]))
        check(np.hypot(*(xy[0] - T.START)) < 0.3 and np.hypot(*(xy[-1] - goal)) < 0.2
              and np.isfinite(cost), f"goal {goal}: {len(xy)} waypoints, cost {cost:.1f}, all on safe ground")
    rock = max(t.rocks, key=lambda r: r.rx)
    xy = ask(rock.x, rock.y)
    check(xy is not None and len(xy) == 0, "goal on a rock is refused with an empty plan")
    xy = ask(500, 500)
    check(xy is not None and len(xy) == 0, "goal off the map is refused")
    if RVIZ:
        for topic in ("plan", "terrain_cost", "robot_description"):
            names = [i.node_name for i in node.get_subscriptions_info_by_topic("/" + topic)]
            check(any("rviz" in n for n in names), f"RViz listens to /{topic}")
        pubs = [i.node_name for i in node.get_publishers_info_by_topic("/clicked_point")]
        check(any("rviz" in n for n in pubs), "RViz has the Publish Point tool")
finally:
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
print("FAILED" if fails else "ALL PASS")
sys.exit(bool(fails))
