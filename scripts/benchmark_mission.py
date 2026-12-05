"""Does planning the whole mission beat simple rules? Fast, without Gazebo.

benchmark_mission.py [WORLDS]      default 40
The rover starts knowing nothing, sees the ground within 6 m, drives 3 m, looks again.
Energy is charged by the true ground. The truth about slip becomes known after 4 m on sand.
This skips wheels, cameras and mistakes of the AI; verify_mission.py tests those in Gazebo.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from mars_mission import energy, mission as M
from mars_nav import costmap
from mars_world import terrain as T

BUDGETS = (10000, 15000, 22000)


def mission(true, t, rate, targets, budget, how, informed):
    X, Y = T.grid()
    seen = np.full((T.N, T.N), bool(informed))
    here, left, sand_m = costmap.to_cell(*T.START), float(budget), 0.0
    job = M.Mission(targets, budget, how)
    truth = M.EnergyMap(true.cost, t.height, t.label.astype(int), (0, rate, 0))
    rocks = np.array([[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])
    guess = {}
    for _ in range(400):
        seen |= np.hypot(X - X[here], Y - Y[here]) < 6
        believed = rate if informed or sand_m > 4 else costmap.SLIP_RATES[1]
        if believed not in guess:
            guess[believed] = costmap.build(t.height, t.label, rocks, (0, believed, 0)).cost
        cost = np.where(seen, guess[believed], costmap.UNKNOWN_COST)
        emap = M.EnergyMap(cost, np.where(seen, t.height, np.nan), np.where(seen, t.label, -1), (0, believed, 0))
        goal = job.think(emap, here, left)
        if goal is None:
            break
        start, end = costmap.Costmap(cost, None, None).nearest_safe(here, 3.0), M.open_cell(cost, goal.x, goal.y)
        _, pred = M.dijkstra(emap.graph, directed=False, indices=start[0] * T.N + start[1], return_predecessors=True)
        at, cells = end[0] * T.N + end[1], []
        while at >= 0:
            cells.append((at // T.N, at % T.N))
            at = pred[at]
        cells = cells[::-1]
        leg = cells if informed else cells[:13]
        left -= truth.route_energy(leg)
        sand_m += sum(t.label[c] == T.SAND for c in leg) * T.CELL
        here = leg[-1]
        if left < 0:
            return job.value, 0.0, True
        if here == end:
            left -= energy.SCIENCE
            if left < 0:
                return job.value, 0.0, True
            job.finished(goal.name, True)
    return job.value, left, False


def world(seed):
    t = T.generate(seed)
    rng = np.random.default_rng(seed)
    rate = float(rng.choice([1.0, 2.0, 3.0]))
    rocks = np.array([[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])
    true = costmap.build(t.height, t.label, rocks, (0, rate, 0))
    targets = M.make_targets(t, np.isfinite(true.cost), seed=seed)
    total = sum(x.value for x in targets)
    return [dict(seed=seed, rate=rate, budget=b, how=how, informed=inf, total=total,
                 **dict(zip(("value", "left", "dead"), map(float, mission(true, t, rate, targets, b, how, inf)))))
            for b in BUDGETS for how in M.CHOOSERS for inf in (True, False)]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as pool:
        rows = [r for rs in pool.map(world, range(5001, 5001 + n)) for r in rs]
    out = Path(__file__).resolve().parents[1] / "data/mission_benchmark.json"
    out.write_text(json.dumps(rows))
    get = lambda **k: np.array([r["value"] for r in rows if all(r[a] == b for a, b in k.items())])
    for inf in (True, False):
        print(f"\n{'Knows the whole map' if inf else 'Starts with an empty map'}, {n} worlds, 8 targets each")
        for b in BUDGETS:
            best = get(budget=b, informed=inf, how="best")
            print(f"  {b/1000:.0f} kJ: " + "   ".join(
                f"{h} {get(budget=b, informed=inf, how=h).mean():.1f}" for h in M.CHOOSERS), end="")
            for h in ("nearest", "ratio"):
                o = get(budget=b, informed=inf, how=h)
                print(f" | against {h}: {(best > o).sum()} better, {(best == o).sum()} same, {(best < o).sum()} worse", end="")
            print()
        dead = [sum(r["dead"] for r in rows if r["informed"] == inf and r["how"] == h) for h in M.CHOOSERS]
        print("  ran out of battery:", dict(zip(M.CHOOSERS, map(int, dead))), "of", n * len(BUDGETS), "each")
