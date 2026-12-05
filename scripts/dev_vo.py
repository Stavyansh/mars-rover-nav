"""Camera-only odometry on recorded drives: drift against the true path."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/mars_slam"))
from mars_slam import se3, vision as V  # noqa: E402


def load(folder):
    L = dict(np.load(folder / "log.npz"))
    tr = L["true"]
    tr = tr[np.unique(tr[:, 0], return_index=True)[1]]
    s = L["frames"].clip(tr[0, 0], tr[-1, 0])
    R = Slerp(tr[:, 0], Rotation.from_quat(tr[:, 4:]))(s).as_matrix()
    p = np.column_stack([np.interp(s, tr[:, 0], tr[:, i]) for i in (1, 2, 3)])
    L["pose"] = np.array([se3.make(a, b) for a, b in zip(R, p)])
    c = L["cam"]
    L["X"] = se3.make(Rotation.from_quat(c[3:]).as_matrix(), c[:3])
    return L


def frame(folder, i, rng):
    g = cv2.imread(str(folder / f"{i:05d}_grey.png"), 0)
    d = cv2.imread(str(folder / f"{i:05d}_depth.png"), -1) / 1000.0
    g = np.clip(g + rng.normal(0, 5.1, g.shape), 0, 255).astype(np.uint8)
    d[d == 0] = np.nan
    return g, d + rng.standard_normal(d.shape) * 0.0033 * d**2


if __name__ == "__main__":
    for seed in sys.argv[1:]:
        f = ROOT / "data/drives" / seed
        L, rng = load(f), np.random.default_rng(0)
        K, X = L["K"], L["X"]
        T, key, rel, est, inl, ms, lost, keys = L["pose"][0], None, np.eye(4), [], [], [], 0, 0
        err_t, err_r, nees = [], [], []
        for i in range(len(L["frames"])):
            g, d = frame(f, i, rng)
            t0 = time.perf_counter()
            b = V.look(g, d, K)
            if key is None:
                key, ki = b, i
                est.append(T)
                continue
            m = V.motion(key, b, K, rel)
            if m is None:
                lost += 1
            else:
                rel = m.T
                inl.append(m.inliers)
                true = se3.inv(L["pose"][ki] @ X) @ L["pose"][i] @ X
                E = se3.inv(true) @ m.T
                e = np.r_[E[:3, 3], se3.log(E[:3, :3])]
                err_t.append(np.linalg.norm(e[:3])), err_r.append(np.degrees(np.linalg.norm(e[3:])))
                nees.append(e @ np.linalg.solve(m.cov, e) / 6)
            est.append(T @ X @ rel @ se3.inv(X))
            if m is None or m.inliers < 120 or np.linalg.norm(rel[:3, 3]) > 0.6 or se3.angle(rel[:3, :3]) > 0.25:
                T, key, ki, rel = est[-1], b, i, np.eye(4)
                keys += 1
            ms.append(1000 * (time.perf_counter() - t0))
        est = np.array(est)
        d = np.linalg.norm(est[:, :3, 3] - L["pose"][:, :3, 3], axis=1)
        length = np.linalg.norm(np.diff(L["pose"][::3, :2, 3], axis=0), axis=1).sum()
        yaw = np.degrees(np.unwrap([se3.log(a[:3, :3].T @ b[:3, :3])[2] for a, b in zip(L["pose"], est)]))
        print(f"{seed}: {length:.0f} m, {len(est)} frames, {keys} keyframes, lost {lost}; error end {d[-1]:.2f} m, "
              f"worst {d.max():.2f} m = {100*d.max()/length:.1f}% of distance; yaw end {yaw[-1]:+.1f} deg\n"
              f"   per match: {np.median(err_t)*1000:.0f} mm, {np.median(err_r):.2f} deg, inliers median {np.median(inl):.0f} "
              f"(5% below {np.percentile(inl, 5):.0f}), error^2/claimed median {np.median(nees):.1f} mean {np.mean(nees):.1f}, "
              f"{np.median(ms):.0f} ms", flush=True)
