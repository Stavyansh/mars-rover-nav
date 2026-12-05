"""Drive the rover in a headless Gazebo and measure what it really does."""
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from PIL import Image as PilImage
from rclpy.parameter import Parameter
from rclpy.time import Time
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from tf2_ros import Buffer, TransformListener

from mars_world import terrain as T

ROOT = Path(__file__).resolve().parents[1]
t = T.generate(7)
PIVOT = 0.42
SAND_SLIP = 2.0             # the default of rover.launch.py
fails = []


def check(name, ok, text):
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {text}", flush=True)
    if not ok:
        fails.append(name)


def yaw_of(R):
    return np.arctan2(R[1, 0], R[0, 0])


class Rig:
    def __init__(self):
        self.node = rclpy.create_node("verify_rover", parameter_overrides=[
            Parameter("use_sim_time", value=True)])
        self.msg, self.count, self.conv = {}, {}, CvBridge()
        self.pub = self.node.create_publisher(Twist, "/cmd_vel", 1)
        for topic, kind in (("/odom/wheel", Odometry), ("/ground_truth/odom", Odometry),
                            ("/imu", Imu), ("/joint_states", JointState),
                            ("/camera/image", Image), ("/camera/depth", Image),
                            ("/camera/camera_info", CameraInfo)):
            self.node.create_subscription(kind, topic, lambda m, k=topic: self.store(k, m), 10)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self.node)

    def store(self, k, m):
        self.msg[k] = m
        self.count[k] = self.count.get(k, 0) + 1

    def now(self):
        return self.node.get_clock().now().nanoseconds / 1e9

    def run(self, seconds, v=0.0, w=0.0, each=None):
        """Hold a command for `seconds` of simulated time."""
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(v), float(w)
        end, wall = self.now() + seconds, time.time() + 10 * seconds + 20
        while self.now() < end:
            if time.time() > wall:
                raise RuntimeError("simulation stalled")
            self.pub.publish(cmd)
            for _ in range(10):
                rclpy.spin_once(self.node, timeout_sec=0.005)
            if each:
                each()

    def pose(self, topic="/ground_truth/odom"):
        p = self.msg[topic].pose.pose
        q = p.orientation
        return (np.array([p.position.x, p.position.y, p.position.z]),
                Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix())

    def teleport(self, x, y, yaw):
        """Place the rover on the local ground plane, facing `yaw`."""
        self.run(1.0)
        e = 0.5
        gx = (t.height_at(x + e, y)[0] - t.height_at(x - e, y)[0]) / (2 * e)
        gy = (t.height_at(x, y + e)[0] - t.height_at(x, y - e)[0]) / (2 * e)
        n = np.array([-gx, -gy, 1.0])
        n /= np.linalg.norm(n)
        f = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        f -= f @ n * n
        f /= np.linalg.norm(f)
        R = np.column_stack([f, np.cross(n, f), n])
        p = np.array([x, y, t.height_at(x, y)[0]]) + (PIVOT + 0.06) * n
        q = Rotation.from_matrix(R).as_quat()
        req = (f'name: "rover", position: {{x: {p[0]}, y: {p[1]}, z: {p[2]}}}, '
               f'orientation: {{x: {q[0]}, y: {q[1]}, z: {q[2]}, w: {q[3]}}}')
        gz_service("set_pose", "gz.msgs.Pose", req)
        self.run(3.0)


def gz_service(name, reqtype, req):
    for _ in range(3):
        r = subprocess.run(["gz", "service", "-s", f"/world/mars/{name}", "--reqtype", reqtype,
                            "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req", req],
                           capture_output=True, text=True)
        if "true" in r.stdout:
            return
        if "timed out" not in r.stdout + r.stderr:
            break
    raise RuntimeError(f"{name} failed: {r.stdout}{r.stderr}")


def hill_spot(target_deg):
    """Find open ground whose slope stays near target_deg along a 3 m uphill line."""
    X, Y = T.grid()
    gy, gx = np.gradient(t.height, T.CELL)
    best = None
    for r, c in np.argwhere((abs(X) < 26) & (abs(Y) < 26))[::7]:
        x, y, yaw = X[r, c], Y[r, c], np.arctan2(gy[r, c], gx[r, c])
        s = np.linspace(-0.6, 2.6, 17)
        lx, ly = x + s * np.cos(yaw), y + s * np.sin(yaw)
        if any(np.hypot(lx - k.x, ly - k.y).min() < max(k.rx, k.ry) + 0.7 for k in t.rocks):
            continue
        grade = np.degrees(np.arctan(np.gradient(t.height_at(lx, ly), s)))
        score = abs(grade - target_deg).max()
        if best is None or score < best[0]:
            best = (score, x, y, yaw, grade.mean())
    return best[1:]


def test_settle(rig):
    rig.run(4)
    p, R = rig.pose()
    ground = t.height_at(p[0], p[1])[0]
    tilt = np.degrees(np.arccos(R[2, 2]))
    check("settles on pad", abs(p[2] - ground - PIVOT) < 0.02 and tilt < 2,
          f"pivot {p[2]-ground:.3f} m above ground (design {PIVOT}), tilt {tilt:.2f} deg")
    js = rig.msg["/joint_states"]
    print("     suspension deg:", {n.replace("_joint", ""): round(float(np.degrees(a)), 1)
                                   for n, a in zip(js.name, js.position) if "wheel" not in n})
    check("true pose is in world coordinates", np.hypot(p[0] - T.START[0], p[1] - T.START[1]) < 0.1,
          f"spawned at {T.START}, reported ({p[0]:.2f}, {p[1]:.2f})")
    a = rig.msg["/imu"].linear_acceleration
    check("IMU feels Mars gravity", abs(a.z - 3.71) < 0.1, f"z acceleration {a.z:.2f} m/s2")


def test_rates(rig):
    start, t0 = dict(rig.count), rig.now()
    w0 = time.time()
    rig.run(5)
    dt = rig.now() - t0
    hz = {k: (rig.count[k] - start.get(k, 0)) / dt for k in rig.count}
    print("     rates Hz (sim time):", {k: round(v, 1) for k, v in hz.items()},
          f"| real-time factor {dt/(time.time()-w0):.2f}")
    check("camera keeps up", hz["/camera/image"] > 8, f"{hz['/camera/image']:.1f} Hz of 10")


def test_straight(rig):
    p0, R0 = rig.pose()
    o0, _ = rig.pose("/odom/wheel")
    rig.run(6, v=0.3)
    rig.run(1.5)
    p1, R1 = rig.pose()
    o1, _ = rig.pose("/odom/wheel")
    true, odom = np.linalg.norm((p1 - p0)[:2]), np.linalg.norm((o1 - o0)[:2])
    turn = np.degrees(np.arctan2(*(lambda M: (M[1, 0], M[0, 0]))(R0.T @ R1)))
    check("drives straight", true > 1.5 and abs(turn) < 3 and abs(odom / true - 1) < 0.05,
          f"true {true:.3f} m, wheels say {odom:.3f} m ({(odom/true-1)*100:+.1f}%), "
          f"heading change {turn:+.1f} deg")
    rig.run(6, v=-0.3)
    rig.run(1.5)


def test_spin(rig):
    for w in (0.3, 0.6):
        tot = {"/ground_truth/odom": 0.0, "/odom/wheel": 0.0}
        last = {k: yaw_of(rig.pose(k)[1]) for k in tot}

        def each():
            for k in tot:
                y = yaw_of(rig.pose(k)[1])
                tot[k] += (y - last[k] + np.pi) % (2 * np.pi) - np.pi
                last[k] = y
        p0, _ = rig.pose()
        rig.run(10, w=w, each=each)
        rig.run(1.5, each=each)
        p1, _ = rig.pose()
        a, b = tot["/ground_truth/odom"], tot["/odom/wheel"]
        # Wide wheels do not roll about one exact point, so up to 15% error is expected.
        check(f"spins at {w} rad/s", abs(b / a - 1) < 0.15 and abs(a / (10 * w) - 1) < 0.15,
              f"true {np.degrees(a):.0f} deg, wheels say {np.degrees(b):.0f} deg, "
              f"ratio {b/a:.3f}, centre moved {np.linalg.norm((p1-p0)[:2]):.2f} m")


def test_depth(rig):
    """Project each depth pixel through TF into the map, compare with true height."""
    rig.run(2)
    d, info = rig.msg["/camera/depth"], rig.msg["/camera/camera_info"]
    D = rig.conv.imgmsg_to_cv2(d, "passthrough").astype(float)
    tf = rig.tf.lookup_transform("map", d.header.frame_id, Time()).transform
    q, o = tf.rotation, tf.translation
    R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    v, u = np.mgrid[0:D.shape[0], 0:D.shape[1]]
    ok = np.isfinite(D) & (D < 12)
    cam = np.stack([(u + .5 - cx) / fx * D, (v + .5 - cy) / fy * D, D], -1)[ok]
    P = cam @ R.T + [o.x, o.y, o.z]
    keep = np.ones(len(P), bool)
    for r in t.rocks:
        keep &= np.hypot(P[:, 0] - r.x, P[:, 1] - r.y) > 1.2 * max(r.rx, r.ry) + 0.1
    e = P[keep, 2] - t.height_at(P[keep, 0], P[keep, 1])
    check("depth camera agrees with true map", np.sqrt((e**2).mean()) < 0.03,
          f"{keep.sum()} points under 12 m in {d.header.frame_id}, "
          f"height error RMS {np.sqrt((e**2).mean())*1000:.1f} mm")
    img = rig.conv.imgmsg_to_cv2(rig.msg["/camera/image"], "rgb8")
    PilImage.fromarray(img).save(ROOT / "docs/img/rover_camera.jpg", quality=88)


def test_steps(rig):
    """Drive at a box across the pad."""
    yaw = np.pi / 4
    c, s = np.cos(yaw), np.sin(yaw)
    for i, h in enumerate((0.08, 0.10, 0.12, 0.14, 0.15)):
        rig.teleport(T.START[0] - 1.2 * c, T.START[1] - 1.2 * s, yaw)
        x, y = T.START[0] + 0.1 * c, T.START[1] + 0.1 * s
        z = t.height_at(x, y)[0] + h / 2
        sdf = (f"<sdf version='1.10'><model name='step{i}'><static>true</static><link name='l'>"
               f"<collision name='c'><geometry><box><size>0.4 1.6 {h}</size></box></geometry></collision>"
               f"</link></model></sdf>")
        gz_service("create", "gz.msgs.EntityFactory",
                   f'sdf: "{sdf}", pose: {{position: {{x: {x}, y: {y}, z: {z}}}, '
                   f'orientation: {{z: {np.sin(yaw/2)}, w: {np.cos(yaw/2)}}}}}')
        p0, _ = rig.pose()
        worst = [0.0]
        rig.run(12, v=0.25, each=lambda: worst.__setitem__(
            0, max(worst[0], np.degrees(np.arccos(np.clip(rig.pose()[1][2, 2], -1, 1))))))
        p1, _ = rig.pose()
        went = (p1 - p0)[:2] @ [c, s]
        text = f"moved {went:.2f} of 3.0 m, worst body tilt {worst[0]:.0f} deg"
        if h <= 0.10:
            check(f"climbs {h*100:.0f} cm step", went > 2.0, text)
        else:
            print(f"     {h*100:.0f} cm step: {'over' if went > 2.0 else 'stuck'}, {text}")
        gz_service("remove", "gz.msgs.Entity", f'name: "step{i}", type: MODEL')


def test_hills(rig):
    for target in (10, 15, 20, 25, 30):
        x, y, yaw, grade = hill_spot(target)
        rig.teleport(x, y, yaw)
        p0, _ = rig.pose()
        rig.run(4)
        creep = np.linalg.norm((rig.pose()[0] - p0)[:2])
        p0, _ = rig.pose()
        o0, _ = rig.pose("/odom/wheel")
        rig.run(6, v=0.3)
        p1, R1 = rig.pose()
        went = np.linalg.norm(p1 - p0)
        rolled = np.linalg.norm(rig.pose("/odom/wheel")[0] - o0)
        up = R1[2, 2] > 0.5
        text = (f"moved {went:.2f} m, wheels rolled {rolled:.2f} m (slip {(1-went/rolled)*100:.0f}%), "
                f"parked creep {creep*100:.1f} cm in 4 s")
        name = f"{grade:.0f} deg hill"
        if target <= 20:
            check(name, up and went > 1.0 and creep < 0.05, text)
        else:
            print(f"     {name}: {text}, {'upright' if up else 'TIPPED'}")


def test_slope_turns(rig):
    """Skid steering has to drag wheels sideways. Does it still turn on a slope?"""
    print("     actual / commanded turn rate. Start heading relative to uphill, then command")
    for target in (0, 15, 20):
        if target:
            x, y, up, grade = hill_spot(target)
            x, y = x + np.cos(up), y + np.sin(up)
        else:
            (x, y), up, grade = T.START, 0.0, 0.0
        for v, w in ((0.24, 0.24), (0.0, 0.3)):
            row = []
            for rel in (0, 90, 180, 270):
                for sign in (1, -1):
                    rig.teleport(x, y, up + np.radians(rel))
                    rig.run(1.0, v=v, w=sign * w)                 # let it get up to speed
                    y0 = yaw_of(rig.pose()[1])
                    t0 = rig.now()
                    rig.run(2.0, v=v, w=sign * w)
                    d = (yaw_of(rig.pose()[1]) - y0 + np.pi) % (2 * np.pi) - np.pi
                    row.append(d / (rig.now() - t0) / (sign * w))
            print(f"     {grade:3.0f} deg  v {v:.2f} w {w:.2f}:  " + "  ".join(
                f"{n} {a:+.2f}/{b:+.2f}" for n, a, b in zip(("up", "left", "down", "right"), row[::2], row[1::2])),
                flush=True)
            check(f"can turn at {grade:.0f} deg", min(row) > 0.6, f"worst {min(row):+.2f} of commanded")


def sand_spot(target_deg):
    """(x, y, uphill yaw): the whole rover stays on sand for 3 m uphill, slope near the target."""
    X, Y = T.grid()
    gy, gx = np.gradient(gaussian_filter(t.height, 1.6), T.CELL)
    best = None
    for r, c in np.argwhere((t.label == T.SAND) & (abs(X) < 27) & (abs(Y) < 27))[::3]:
        x, y, yaw = X[r, c], Y[r, c], np.arctan2(gy[r, c], gx[r, c])
        s, o = np.meshgrid(np.linspace(-0.7, 2.6, 12), (-0.5, 0, 0.5))
        lx, ly = x + s * np.cos(yaw) - o * np.sin(yaw), y + s * np.sin(yaw) + o * np.cos(yaw)
        rows, cols = np.round((ly - T.Y_MIN) / T.CELL).astype(int), np.round((lx - T.X_MIN) / T.CELL).astype(int)
        if (t.label[rows, cols] != T.SAND).any() or any(
                np.hypot(lx - k.x, ly - k.y).min() < max(k.rx, k.ry) + 0.3 for k in t.rocks):
            continue
        score = abs(np.degrees(np.arctan(np.gradient(t.height_at(lx[1], ly[1]), s[1]))) - target_deg).mean()
        if best is None or score < best[0]:
            best = (score, x, y, yaw)
    return best[1:]


def test_sand(rig):
    """Climb sand straight up and compare the slip with the formula in sand_node.py."""
    for target in (0, 5, 10, 14):
        x, y, up = sand_spot(target)
        rig.teleport(x, y, up)
        rig.run(1.5, v=0.3)
        a, w0, rows = rig.pose()[0], rig.pose("/odom/wheel")[0], []
        rig.run(5.0, v=0.3, each=lambda: rows.append(rig.pose()[1][2, 0]))
        moved, rolled = np.linalg.norm(rig.pose()[0] - a), np.linalg.norm(rig.pose("/odom/wheel")[0] - w0)
        rig.run(1.0)
        b = rig.pose()[0]
        rig.run(4.0)
        creep = 100 * np.linalg.norm(rig.pose()[0] - b)
        slope, slip = np.degrees(np.arcsin(np.mean(rows))), 1 - moved / rolled
        want = SAND_SLIP * np.mean(rows)
        check(f"sand, {slope:.0f} deg climb", abs(slip - want) < 0.08 and creep < 2,
              f"slip {slip:.0%}, formula {want:.0%}, parked creep {creep:.1f} cm in 4 s")


def main():
    os.environ["GZ_PARTITION"] = f"verify_{os.getpid()}"     # isolate from any open sim
    os.environ["ROS_DOMAIN_ID"] = str(10 + os.getpid() % 90)      # two runs must not hear each other
    os.environ["GZ_IP"] = "127.0.0.1"          # stay inside this computer: a Wi-Fi drop once froze a run
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    log = tempfile.NamedTemporaryFile("w", prefix="verify_rover_", suffix=".log", delete=False)
    print("log:", log.name)
    proc = subprocess.Popen(["ros2", "launch", "mars_rover", "rover.launch.py", "gui:=false"],
                            stdout=log, stderr=log, start_new_session=True,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    try:
        rclpy.init()
        rig = Rig()
        end = time.time() + 40
        while time.time() < end and len(rig.msg) < 7:
            rclpy.spin_once(rig.node, timeout_sec=0.2)
        if len(rig.msg) < 7:
            sys.exit(f"FAIL: only received {sorted(rig.msg)}")
        only = sys.argv[1:]
        for test in (test_settle, test_rates, test_straight, test_depth, test_spin,
                     test_steps, test_hills, test_slope_turns, test_sand):
            if not only or test.__name__[5:] in only:
                test(rig)
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    print("FAILED: " + ", ".join(fails) if fails else "ALL PASS")
    sys.exit(bool(fails))


if __name__ == "__main__":
    main()
