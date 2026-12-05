"""Does Gazebo's world match our ground truth arrays?

Physics: balls on vertical rails fall onto the terrain. Where each one stops is
         the height Gazebo really uses; compare with height_at().
Camera:  a top-down photo is compared with colour.png in all 8 flips/rotations.
         Only the un-flipped one should match.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/mars_world"))
from mars_world import generate as G, terrain as T  # noqa: E402

SEED, R, CAM_Z = 7, 0.10, 120.0
t = T.generate(SEED)
rng = np.random.default_rng(0)
points = []
while len(points) < 40:
    x, y = rng.uniform(-29, 29, 2)
    if all(np.hypot(x - r.x, y - r.y) > 1.5 * max(r.rx, r.ry) + 0.2 for r in t.rocks):
        points.append((x, y))

probe = """<model name="probe_{i}"><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>
<link name="l"><inertial><mass>1</mass><inertia><ixx>.01</ixx><iyy>.01</iyy><izz>.01</izz></inertia></inertial>
<collision name="c"><geometry><sphere><radius>{r}</radius></sphere></geometry></collision></link>
<joint name="rail" type="prismatic"><parent>world</parent><child>l</child>
<axis><xyz>0 0 1</xyz></axis></joint></model>"""
start_z = [float(t.height_at(x, y)[0]) + 0.5 for x, y in points]
extra = "\n".join(probe.format(i=i, x=x, y=y, z=z, r=R)
                  for i, ((x, y), z) in enumerate(zip(points, start_z)))
fov = 2 * np.arctan(T.SIZE / 2 / CAM_Z)
tmp = Path(tempfile.mkdtemp(prefix="marsverify_"))


def camera(name, pose, fov, w, h, kind="camera"):
    return f"""<model name="{name}"><static>true</static><pose>{pose}</pose><link name="l">
<sensor name="{name}" type="{kind}"><always_on>1</always_on><update_rate>2</update_rate><topic>{name}</topic>
<camera><horizontal_fov>{fov}</horizontal_fov><image><width>{w}</width><height>{h}</height></image>
<clip><near>0.1</near><far>500</far></clip></camera></sensor></link></model>"""


# Pitch 90 deg looks straight down; yaw 90 deg puts north at the top of the photo.
extra += camera("top", f"0 0 {CAM_Z} 0 {np.pi/2} {np.pi/2}", fov, 800, 800)
extra += camera("depth", f"0 0 {CAM_Z} 0 {np.pi/2} {np.pi/2}", fov, 800, 800, "depth_camera")
extra += camera("view", "-27 -27 5.5 0 0.16 0.78", 1.2, 1280, 720)
G.write(t, SEED, tmp / "world", extra)



def grab_images(names, timeout):
    """Bridge Gazebo camera topics into ROS and keep the latest image of each."""
    import rclpy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image as RosImage
    rclpy.init()
    node, conv, got = rclpy.create_node("verify_world"), CvBridge(), {}
    for n in names:
        node.create_subscription(
            RosImage, f"/{n}", lambda m, n=n: got.__setitem__(
                n, conv.imgmsg_to_cv2(m, "passthrough" if n == "depth" else "rgb8").copy()), 1)
    end = time.time() + timeout
    while time.time() < end and len(got) < len(names):
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()
    return got


def start(cmd, name):
    log = open(tmp / name, "w")
    return subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)


CAMS = ("top", "depth", "view")
os.environ["GZ_PARTITION"] = tmp.name          # do not mix with another running sim
procs = [start(["gz", "sim", "-s", "-r", "--headless-rendering", "-v", "3",
                str(tmp / "world/mars.sdf")], "gz.log"),
         start(["ros2", "run", "ros_gz_bridge", "parameter_bridge"]
               + [f"/{n}@sensor_msgs/msg/Image[gz.msgs.Image" for n in CAMS], "bridge.log")]
try:
    time.sleep(15)
    images = grab_images(CAMS, 30)
    out = subprocess.run(["gz", "topic", "-e", "-n", "1", "--json-output",
                          "-t", "/world/mars/pose/info"],
                         capture_output=True, text=True, timeout=30).stdout
finally:
    for p in procs:
        os.killpg(p.pid, signal.SIGINT)
    for p in procs:
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
print("files:", tmp)

poses = {p["name"]: p["position"] for p in json.loads(out)["pose"] if "position" in p}
z = np.array([poses[f"probe_{i}"].get("z", 0.0) for i in range(len(points))])
P = np.array(points)
moved = np.array(start_z) - z
print(f"probes fell {moved.min():.2f} to {moved.max():.2f} m (expected about 0.4)")


def expected(x, y):
    """Resting centre of a ball: it touches the ground at its highest contact."""
    a = np.linspace(-R, R, 9)
    dx, dy = np.meshgrid(a, a)
    ok = dx**2 + dy**2 <= R**2
    dx, dy = dx[ok], dy[ok]
    return (t.height_at(x + dx, y + dy) + np.sqrt(R**2 - dx**2 - dy**2)).max()


def slope(x, y):
    return t.slope_deg()[int(round((y - T.Y_MIN) / T.CELL)), int(round((x - T.X_MIN) / T.CELL))]


err = z - np.array([expected(x, y) for x, y in points])
for i in np.argsort(-abs(err))[:5]:
    x, y = points[i]
    near = min(np.hypot(x - r.x, y - r.y) - max(r.rx, r.ry) for r in t.rocks)
    print(f"  probe {i:2d} at ({x:6.2f},{y:6.2f}) error {err[i]*1000:+6.1f} mm, nearest rock edge {near:.2f} m, "
          f"slope {slope(x, y):.0f} deg")
flipped = z - np.array([expected(x, -y) for x, y in points])
print(f"height error: mean {err.mean()*1000:+.1f} mm, RMS {np.sqrt((err**2).mean())*1000:.1f} mm, "
      f"worst {abs(err).max()*1000:.1f} mm")
print(f"  (if y were flipped, RMS would be {np.sqrt((flipped**2).mean())*1000:.0f} mm)")

missing = [n for n in CAMS if n not in images]
if missing:
    sys.exit(f"FAIL: no image from {missing}; see {tmp}/gz.log and bridge.log")

# Visual surface: turn every depth pixel into a 3D point, then find the sideways
# shift and the scale that best line it up with our height array.
D = images["depth"].astype(float)
n = D.shape[0]
f = n / 2 / np.tan(fov / 2)
v, u = np.mgrid[0:n, 0:n]
px, py = (u + 0.5 - n / 2) * D / f, -(v + 0.5 - n / 2) * D / f
pz = CAM_Z - D
keep = np.isfinite(D) & (abs(px) < 30) & (abs(py) < 30)
for r in t.rocks:
    keep &= np.hypot(px - r.x, py - r.y) > 1.3 * max(r.rx, r.ry) + 0.1
px, py, pz = px[keep], py[keep], pz[keep]


def residual(p):
    dx, dy, dz, scale = p
    return pz - dz - t.height_at((px - dx) / scale, (py - dy) / scale)


raw = residual([0, 0, 0, 1])
fit = least_squares(residual, [0, 0, 0, 1], x_scale=[.1, .1, .01, .01])
dx, dy, dz, sc = fit.x
print(f"visual surface vs truth: RMS {raw.std()*1000:.1f} mm, mean {raw.mean()*1000:+.1f} mm")
print(f"  best fit: shift x {dx*100:+.1f} cm, y {dy*100:+.1f} cm, z {dz*1000:+.1f} mm, scale {sc:.4f}"
      f" -> RMS {np.sqrt((fit.fun**2).mean())*1000:.1f} mm")

photo = np.asarray(Image.fromarray(images["top"]).convert("L").resize((200, 200)), float)
truth = np.asarray(Image.open(tmp / "world/colour.png").convert("L").resize((200, 200)), float)
scores = {}
for k in range(4):
    for flip in (False, True):
        im = np.rot90(truth[:, ::-1] if flip else truth, k)
        scores[f"rot{90*k}{'+mirror' if flip else ''}"] = np.corrcoef(im.ravel(), photo.ravel())[0, 1]
for name, s in sorted(scores.items(), key=lambda kv: -kv[1]):
    print(f"  photo vs colour map {name:14s} corr {s:+.2f}")
best = max(scores, key=scores.get)
for n in ("top", "view"):
    Image.fromarray(images[n]).save(ROOT / f"docs/img/{n}.jpg", quality=88)

ok = abs(err).max() < 0.03 and best == "rot0" and scores["rot0"] > 0.5
print("PASS" if ok else "FAIL")
sys.exit(not ok)
