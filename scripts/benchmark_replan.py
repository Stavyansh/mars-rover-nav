"""A* against D* Lite while discovering unknown terrain (no Gazebo, perfect sensing).

The rover starts with an empty map, sees 8 m ahead in an 80 degree view, and replans
every 0.5 m. Both planners get exactly the same map each time.
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/mars_world"), str(ROOT / "src/mars_nav")]
from mars_nav import astar, costmap  # noqa: E402
from mars_nav.dstar import DStarLite  # noqa: E402
from mars_world import terrain as T  # noqa: E402

X, Y = T.grid()


def trip(true, start, goal):
    known = np.zeros(true.shape, bool)
    cost = np.full(true.shape, costmap.UNKNOWN_COST)
    here, heading, d, rows, driven = start, None, None, [], 0.0
    while here != goal:
        x, y = costmap.to_world([here])[0]
        if heading is None:
            gx, gy = costmap.to_world([goal])[0]
            heading = np.arctan2(gy - y, gx - x)
        dist = np.hypot(X - x, Y - y)
        ang = abs((np.arctan2(Y - y, X - x) - heading + np.pi) % (2 * np.pi) - np.pi)
        known |= ((dist < 8) & (ang < np.radians(40))) | (dist < 1.5)
        cost = np.where(known, true, costmap.UNKNOWN_COST)
        t0 = time.perf_counter()
        a = astar.plan(cost, here, goal, T.CELL)
        t1 = time.perf_counter()
        if d is None:
            d = DStarLite(cost, here, goal, T.CELL)
        else:
            d.move_to(here)
            d.update(cost)
        b = d.plan()
        t2 = time.perf_counter()
        assert np.isclose(a.cost, b.cost) or a.cost == b.cost
        rows.append((a.expanded, b.expanded, 1e3 * (t1 - t0), 1e3 * (t2 - t1), len(rows) == 0))
        if not b.path or len(rows) > 600:
            return rows, None
        step = b.path[min(2, len(b.path) - 1)]
        nx, ny = costmap.to_world([step])[0]
        heading = np.arctan2(ny - y, nx - x)
        driven += np.hypot(nx - x, ny - y)
        here = step
    return rows, driven


def main():
    R, worst, reached, trips = [], [], 0, 0
    for seed in range(100, 106):
        t = T.generate(seed)
        true = costmap.build(t.height, t.label, np.array(
            [[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])).cost
        true = np.round(true, 1)
        rng = np.random.default_rng(seed)
        free = np.argwhere(np.isfinite(true))
        n = 0
        while n < 4:
            s, g = (tuple(int(v) for v in free[rng.integers(len(free))]) for _ in range(2))
            if np.hypot(s[0] - g[0], s[1] - g[1]) * T.CELL < 25 or not astar.plan(true, s, g).path:
                continue
            n += 1
            rows, driven = trip(true, s, g)
            trips += 1
            reached += driven is not None
            R += rows
            worst.append(np.max([r[:4] for r in rows], 0))
    R = np.array(R, float)
    first, later = R[R[:, 4] == 1], R[R[:, 4] == 0]
    print(f"{trips} trips on 6 worlds, {reached} reached the goal, {len(R)} plans; costs always identical\n")
    print(f"{'average':26s}{'A* cells':>10s}{'D* cells':>10s}{'A* ms':>8s}{'D* ms':>8s}")
    for name, q in (("first plan", first), ("each later replan", later)):
        m = q.mean(0)
        print(f"{name:26s}{m[0]:10.0f}{m[1]:10.0f}{m[2]:8.1f}{m[3]:8.1f}")
    s = R.sum(0) / trips
    print(f"{'whole trip':26s}{s[0]:10.0f}{s[1]:10.0f}{s[2]:8.0f}{s[3]:8.0f}")
    print(f"{'slowest later replan':26s}{later[:,0].max():10.0f}{later[:,1].max():10.0f}"
          f"{later[:,2].max():8.1f}{later[:,3].max():8.1f}")


if __name__ == "__main__":
    main()
