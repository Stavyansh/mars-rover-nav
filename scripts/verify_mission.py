"""Whole missions in Gazebo: targets, battery, camera, slip, everything.

verify_mission.py [SEED ...] [--strategy best nearest ratio] [--energy 15000] [--sand 2.0]
                  [--position slam truth]
One mission takes about 5 to 8 minutes. The list of targets is the same for every strategy.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Float32, String

from mars_mission import energy, mission as M
from mars_nav import costmap, ros_maps
from mars_world import generate as G, terrain as T

sys.path.insert(0, str(Path(__file__).parent))
from verify_explore import rock_gap  # noqa: E402  (also picks a private ROS channel)

ROOT = Path(__file__).resolve().parents[1]


def fly(node, seed, how, position, a, tmp):
    t = T.generate(seed)
    rocks = np.array([[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])
    big = np.array([r for r in rocks if r[2] + r[5] - t.height_at(r[0], r[1])[0] > costmap.MAX_STEP])
    world = tmp / f"world{seed}"
    if not world.exists():
        G.write(t, seed, world, look=T.random_look(np.random.default_rng(seed)))
    targets = M.make_targets(t, np.isfinite(costmap.build(t.height, t.label, rocks).cost), seed=seed)
    log = tmp / f"{seed}_{how}_{position}.log"
    env = dict(os.environ, MARS_WORLD_DIR=str(world), GZ_PARTITION=f"mission_{os.getpid()}_{seed}_{how}_{position}")
    proc = subprocess.Popen(
        ["ros2", "launch", "mars_mission", "mission.launch.py", "gui:=false", "rviz:=false", f"strategy:={how}",
         f"energy:={a.energy}", f"sand_slip:={a.sand}", f"target_seed:={seed}", f"position:={position}"],
        stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    poses, battery, texts, maps, guess = [], [], [], [], []

    def on_odom(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q.x**2 + q.y**2), -1, 1)))
        poses.append((m.header.stamp.sec + m.header.stamp.nanosec / 1e9, p.x, p.y, yaw, tilt))

    def on_guess(m):
        p = m.pose.pose.position
        guess.append((m.header.stamp.sec + m.header.stamp.nanosec / 1e9, p.x, p.y, p.z))

    def on_text(m):
        texts.append((poses[-1][0] if poses else 0.0, battery[-1] if battery else a.energy, m.data))

    def on_map(m):
        if a.maps and poses and (not maps or poses[-1][0] - maps[-1][0] > 1.9):
            maps.append((*poses[-1][:4], np.array(m.data, np.int8).reshape(m.info.height, m.info.width)))
    subs = [node.create_subscription(OccupancyGrid, "costmap", on_map, ros_maps.LATCHED),
            node.create_subscription(Odometry, "ground_truth/odom", on_odom, 10),
            node.create_subscription(Odometry, "slam/pose", on_guess, 50),
            node.create_subscription(Float32, "battery", lambda m: battery.append(m.data), 10),
            node.create_subscription(String, "mission", on_text, ros_maps.LATCHED)]
    try:
        end = time.time() + 1500
        while time.time() < end and not (texts and "mission over" in texts[-1][2]):
            rclpy.spin_once(node, timeout_sec=0.1)
            if not texts and time.time() > end - 1410:
                return None                             # the simulator never started properly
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
    P = np.array(poses)
    off = np.zeros(1)                                   # how far the rover's idea of its position was off
    if position == "slam":
        g = np.array(guess)[::10]
        off = np.hypot(*[np.interp(g[:, 0], P[:, 0], P[:, i]) - g[:, i] for i in (1, 2)])
    by_name = {x.name: x for x in targets}
    # Judge from the true position, not from what the mission node says about itself.
    visited = []
    for when, _, text in texts:
        if text.startswith("studying "):
            x = by_name[text.split()[1]]
            p = P[np.searchsorted(P[:, 0], when, "right") - 1]
            visited.append((x.name, x.value, float(np.hypot(p[1] - x.x, p[2] - x.y))))
    if maps:
        np.savez_compressed(Path(a.maps) / f"maps_{seed}_{how}.npz", pose=np.array([m[:4] for m in maps]),
                            grid=np.array([m[4] for m in maps]))
    # Did it stop with something still worth doing? Judged on the true map, with the same 35%
    # surcharge the rover puts on ground it has not seen, so that caution is not called failure.
    rates = (costmap.SLIP_RATES[0], a.sand, costmap.SLIP_RATES[2])
    true = costmap.build(t.height, t.label, rocks, rates)
    here = true.nearest_safe(costmap.to_cell(*P[-1, 1:3]), 3.0)
    rest = [x for x in targets if x.name not in [n for n, *_ in visited]]
    missed = []
    if here and rest:
        J = M.EnergyMap(true.cost, t.height, t.label, rates).table([here], [costmap.to_cell(x.x, x.y) for x in rest])[0]
        missed = [x.name for x, j in zip(rest, J) if 1.35 * j + energy.SCIENCE < battery[-1] - 0.08 * a.energy]
    crash = log.read_text().split("user interrupted with ctrl-c")[0]
    over = bool(texts) and "mission over" in texts[-1][2]
    gap = float(min(rock_gap(big, *p[1:4]) for p in P[::5]))
    return dict(seed=seed, how=how, position=position, off_mean=float(off.mean()), off_worst=float(off.max()),
                off_end=float(off[-1]), sand=a.sand, budget=a.energy, over=over,
                value=float(sum(v for _, v, _ in visited)), total=float(sum(x.value for x in targets)),
                order=[n for n, *_ in visited], miss=max([d for *_, d in visited], default=0.0), gap=gap,
                tilt=float(P[:, 4].max()), missed=missed, left=float(battery[-1]), time=float(P[-1, 0] - P[0, 0]),
                metres=float(np.linalg.norm(np.diff(P[::10, 1:3], axis=0), axis=1).sum()),
                crash="Traceback" in crash or "process has died" in crash, texts=texts,
                targets=[vars(x) for x in targets], path=P[::25, 1:3].round(2).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="*", default=[4201, 4202])
    ap.add_argument("--strategy", nargs="+", default=["best"])
    ap.add_argument("--position", nargs="+", default=["slam"], choices=["slam", "truth"])
    ap.add_argument("--energy", type=float, default=15000.0)
    ap.add_argument("--sand", type=float, default=2.0)
    ap.add_argument("--json", default=str(ROOT / "data/missions.jsonl"))
    ap.add_argument("--maps", help="folder to save the map the rover had, every 2 s")
    a = ap.parse_args()
    tmp, fails = Path(tempfile.mkdtemp(prefix="mission_")), 0
    print("logs:", tmp, flush=True)
    rclpy.init()
    node = rclpy.create_node("verify_mission")
    for seed in a.seeds:
        for how, position in [(h, p) for h in a.strategy for p in a.position]:
            r = fly(node, seed, how, position, a, tmp) or fly(node, seed, how, position, a, tmp)
            if r is None:
                fails += 1
                print(f"[FAIL] world {seed}: the simulator never started properly")
                continue
            with open(a.json, "a") as f:
                f.write(json.dumps(r) + "\n")
            ok = r["over"] and r["gap"] > 0 and r["tilt"] < 30 and r["left"] > 0 and r["miss"] < 1.5 and not r["crash"] and not r["missed"]
            fails += not ok
            print(f"[{'ok' if ok else 'FAIL'}] world {seed}, {how}, {position}: value {r['value']:.0f} of {r['total']:.0f}, visited "
                  f"{' > '.join(r['order']) or 'nothing'}; {r['metres']:.0f} m in {r['time']:.0f} s, "
                  f"{r['left']/1000:.1f} of {a.energy/1000:.0f} kJ left; closest rock {r['gap']:.2f} m, "
                  f"worst tilt {r['tilt']:.0f} deg, farthest from a target {r['miss']:.2f} m, "
                  f"position off by {r['off_mean']:.2f} m on average, {r['off_worst']:.2f} m at worst"
                  + (f"; STOPPED EARLY, could still afford {' '.join(r['missed'])}" if r["missed"] else "")
                  + ("" if r["over"] else "; NOT FINISHED") + ("; A NODE CRASHED" if r["crash"] else ""), flush=True)
    print("FAILED" if fails else "ALL PASS")
    sys.exit(bool(fails))
