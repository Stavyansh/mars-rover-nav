"""docs/img/mission.png: one mission on the true map, and the points of all missions.
Uses data/missions.jsonl (made by verify_mission.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mars_nav import costmap
from mars_world import terrain as T

ROOT, SHOW = Path(__file__).resolve().parents[1], (4303, "best")
rows = [json.loads(line) for line in open(ROOT / "data/missions.jsonl")]
INK, SOFT, BLUE = "#1f1f1e", "#8a897f", "#2a78d6"

fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6), layout="constrained", width_ratios=(1.05, 1))
r = next(r for r in rows if (r["seed"], r["how"]) == SHOW)
t = T.generate(r["seed"])
rocks = np.array([[k.x, k.y, k.z, k.rx, k.ry, k.rz, k.yaw] for k in t.rocks])
cost = costmap.build(t.height, t.label, rocks).cost
ext = [T.X_MIN, -T.X_MIN, T.Y_MIN, -T.Y_MIN]
ax[0].imshow(np.where(np.isfinite(cost), np.nan, 1), origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=2.2)
P = np.array(r["path"])
ax[0].plot(*P.T, color=BLUE, lw=2)
ax[0].plot(*P[0], "o", color=INK, ms=7)
ax[0].annotate("start", P[0], (7, -12), textcoords="offset points", color=INK)
for k in r["targets"]:
    done = k["name"] in r["order"]
    ax[0].plot(k["x"], k["y"], "o", ms=13, mec=BLUE if done else SOFT, mfc=BLUE if done else "white", mew=1.8)
    label = f"{k['name']}: {k['value']:.0f} points" + (f" (stop {r['order'].index(k['name']) + 1})" if done else "")
    ax[0].annotate(label, (k["x"], k["y"]), (10, 6) if k["x"] < 15 else (-10, 10), textcoords="offset points",
                   ha="left" if k["x"] < 15 else "right", color=INK if done else SOFT,
                   bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
ax[0].set(title=f"World {r['seed']}: {r['value']:.0f} of {r['total']:.0f} points, {r['metres']:.0f} m, "
                f"{(r['budget'] - r['left']) / 1000:.1f} of {r['budget'] / 1000:.0f} kJ\n(grey: forbidden ground, filled: studied)",
          xlabel="x (m)", ylabel="y (m)", aspect="equal")

seeds = sorted({r["seed"] for r in rows})
for j, (how, name, colour) in enumerate((("best", "best tour (mine)", BLUE), ("nearest", "nearest first", "#1baf7a"),
                                         ("ratio", "most points per joule", "#eb6834"))):
    v = [next(r["value"] for r in rows if (r["seed"], r["how"]) == (s, how)) for s in seeds]
    bars = ax[1].bar(np.arange(len(seeds)) + (j - 1) * 0.28, v, 0.25, color=colour, label=f"{name}: {sum(v):.0f} in total")
    ax[1].bar_label(bars, fmt="%.0f", padding=2, color=INK, fontsize=8)
ax[1].set_xticks(range(len(seeds)), [f"world\n{s}" for s in seeds])
ax[1].set(title="Points per mission in Gazebo, 15 kJ each", ylabel="points", ylim=(0, 41))
ax[1].legend(frameon=False, loc="upper left")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(ROOT / "docs/img/mission.png", dpi=110)
