"""Summary and figure from data/slip_trips.jsonl (made by compare_slip.sh)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in open(ROOT / "data/slip_trips.jsonl")]
key = lambda r: (r["seed"], *r["goal"])

print("sand  learns  trips arrived | wheel m  seconds  m above 60% slip  worst slip | belief at the end (truth = sand)")
for sand in (4.0, 1.0, 2.0):
    for learn in (True, False):
        s = [r for r in rows if r["sand"] == sand and r["learn"] == learn]
        if not s:
            continue
        last = {r["seed"]: r["belief"][1] for r in s if r["sand_samples"] or r["belief"][4] < 1.4}
        print(f"{sand:4.0f}  {str(learn):6s}  {len(s):3d} {sum(r['arrived'] for r in s):7d} | "
              f"{sum(r['wheel_metres'] for r in s):7.0f} {sum(r['time'] for r in s):8.0f} "
              f"{sum(r['bad_metres'] for r in s):12.1f} {max(r['worst_slip'] for r in s):15.0%}  | "
              + (" ".join(f"{v:.1f}" for v in last.values()) if learn else "(stays 2.0)"))
for sand in (4.0, 1.0):
    a, b = ({key(r): r for r in rows if r["sand"] == sand and r["learn"] == w} for w in (True, False))
    both = [k for k in a if k in b and a[k]["arrived"] and b[k]["arrived"]]
    print(f"sand {sand:.0f}, {len(both)} trips where both arrived: learning changed wheel metres by "
          f"{sum(a[k]['wheel_metres'] for k in both) / sum(b[k]['wheel_metres'] for k in both) - 1:+.1%}, time by "
          f"{sum(a[k]['time'] for k in both) / sum(b[k]['time'] for k in both) - 1:+.1%}; metres above 60% slip "
          f"{sum(b[k]['bad_metres'] for k in both):.1f} -> {sum(a[k]['bad_metres'] for k in both):.1f}")

S = np.array([[q[0], q[1], q[5], r["sand"]] for r in rows for q in r["slips"]])
on = S[:, 2] == 1
err = S[on, 0] - np.clip(S[on, 3] * S[on, 1], -2, 1)
print(f"{on.sum()} slip measurements on sand: {err.mean():+.2f} mean, {err.std():.2f} std from the simulator's formula; "
      f"{(~on).sum()} elsewhere: mean {S[~on, 0].mean():+.2f}, std {S[~on, 0].std():.2f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
for sand, colour in ((1.0, "#2a78d6"), (2.0, "#1baf7a"), (4.0, "#eb6834")):
    m = on & (S[:, 3] == sand)
    deg = np.degrees(np.arcsin(S[m, 1]))
    ax[0].plot(deg, 100 * S[m, 0], ".", ms=4, alpha=0.5, color=colour, label=f"sand {sand:.0f}")
    x = np.linspace(-12, 15, 50)
    ax[0].plot(x, 100 * np.clip(sand * np.sin(np.radians(x)), -1, 1), color=colour, lw=2)
ax[0].set(xlabel="climb (degrees)", ylabel="slip (%)", xlim=(-12, 15), ylim=(-80, 120),
          title="What the rover felt on sand (lines: the simulator's rule)")
ax[0].legend(frameon=False)
names, w = ["learns", "keeps first guess"], 0.38
for i, sand in enumerate((1.0, 4.0)):
    for j, learn in enumerate((True, False)):
        # Only trips that both versions started: a rover that gets stuck skips its next trip.
        other = {key(r) for r in rows if r["sand"] == sand and r["learn"] != learn}
        v = sum(r["bad_metres"] for r in rows if r["sand"] == sand and r["learn"] == learn and key(r) in other)
        bar = ax[1].bar(i + (j - 0.5) * (w + 0.02), v, w, color=("#2a78d6", "#a5a49c")[j], label=names[j] if i == 0 else None)
        ax[1].bar_label(bar, fmt="%.0f", padding=2)
ax[1].set_xticks([0, 1], ["grippy sand (1)", "slippery sand (4)"])
ax[1].set(ylabel="metres", title="Metres rolled above 60% slip, same trips")
ax[1].legend(frameon=False)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(ROOT / "docs/img/slip.png", dpi=130)
