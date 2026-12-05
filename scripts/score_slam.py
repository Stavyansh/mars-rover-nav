"""Replay recorded drives through SLAM and compare with the true path.

score_slam.py [SEED ...] [--modes wheels vision fused slam] [--noise-seed 0]
  wheels  IMU and wheels only        fused  camera, IMU and wheels
  vision  camera only                slam   all of that plus loop closures
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np

import dev_vo as D
from mars_slam import inertial, se3, vision
from mars_slam.slam import Slam

MODES = {"wheels": (False, True, False), "vision": (True, False, False),
         "fused": (True, True, False), "slam": (True, True, True)}


def features(folder, L, s):
    """Corners of all frames. Slow, so kept on disk."""
    f = folder / f"corners_{s}.pkl"
    if not f.exists():
        rng = np.random.default_rng(s)
        pickle.dump([vision.look(*D.frame(folder, i, rng), L["K"]) for i in range(len(L["frames"]))], open(f, "wb"))
    return pickle.load(open(f, "rb"))


def replay(L, seen, mode, s):
    imu, first = inertial.NoisyImu(np.random.default_rng(1000 + s)), L["pose"][0]
    slam = Slam(first, L["K"], L["X"], *MODES[mode])
    events = sorted([(r[0], 0, r) for r in L["imu"]] + [(r[0], 1, r) for r in L["wheels"]]
                    + [(t, 2, i) for i, t in enumerate(L["frames"])], key=lambda e: e[:2])
    est, idx, slow = [], [], []
    for t, kind, x in events:
        if kind == 0:
            slam.on_imu(t, *imu(x[1:4], x[4:7]))
        elif kind == 1:
            slam.on_wheels(x[1])
        else:
            t0 = time.perf_counter()
            slam.on_seen(t, seen[x])
            slow.append(time.perf_counter() - t0)
            if slam.att.ready:
                est.append(slam.pose), idx.append(x)
    return slam, np.array(est), np.array(idx), np.array(slow)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", nargs="+")
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--noise-seed", type=int, default=0)
    a = ap.parse_args()
    for seed in a.seeds:
        folder = D.ROOT / "data/drives" / seed
        L = D.load(folder)
        seen = features(folder, L, a.noise_seed)
        length = np.linalg.norm(np.diff(L["pose"][::3, :2, 3], axis=0), axis=1).sum()
        print(f"world {seed}: {length:.0f} m, {len(seen)} frames")
        for mode in a.modes:
            slam, est, idx, slow = replay(L, seen, mode, a.noise_seed)
            true = L["pose"][idx]
            d = np.linalg.norm(est[:, :2, 3] - true[:, :2, 3], axis=1)
            dz = abs(est[:, 2, 3] - true[:, 2, 3])
            yaw = np.degrees([se3.log(p[:3, :3].T @ q[:3, :3])[2] for p, q in zip(true, est)])
            wrong = [np.linalg.norm((se3.inv(se3.inv(a) @ b) @ Z)[:3, 3]) for i, j, _, _, Z in slam.loops
                     for a, b in [(L["pose"][np.searchsorted(L["frames"], slam.keys[i].t)],
                                   L["pose"][np.searchsorted(L["frames"], slam.keys[j].t)])]]
            print(f"  {mode:6s} live error mean {d.mean():5.2f} m, worst {d.max():5.2f} m ({100*d.max()/length:4.1f}%), "
                  f"end {d[-1]:5.2f} m; height worst {dz.max():.2f} m; heading worst {abs(yaw).max():4.1f} deg; "
                  f"{len(slam.keys)} keyframes, lost {slam.lost}, loops {len(slam.loops)} ok {len(slam.refused)} refused"
                  + (f", worst loop {max(wrong):.2f} m" if wrong else "")
                  + f"; {1000*np.median(slow):.0f} ms, slowest {1000*slow.max():.0f}", flush=True)
