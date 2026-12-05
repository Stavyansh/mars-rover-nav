"""Draw the last verify_drive.py run: planned against driven."""
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/mars_world"), str(ROOT / "src/mars_nav")]
from mars_nav import costmap  # noqa: E402
from mars_world import terrain as T  # noqa: E402

log = np.load(Path(tempfile.gettempdir()) / "drive_log.npz")
t = T.generate(7)
cm = costmap.build(t.height, t.label, np.array(
    [[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks]))
ink, muted, paper = "#191919", "#666666", "#ffffff"
ramp = LinearSegmentedColormap.from_list("cost", [paper, "#8f8d86"])
ramp.set_bad("#33322f")
e = T.SIZE / 2 + T.CELL / 2
fig, ax = plt.subplots(figsize=(8, 8), facecolor=paper)
ax.imshow(np.ma.masked_invalid(cm.cost), origin="lower", extent=(-e, e, -e, e), cmap=ramp, vmin=1, vmax=8)
for i in range(len(log.files) // 2):
    plan, P = log[f"plan{i}"], log[f"driven{i}"]
    ax.plot(*P[:, 1:3].T, color="#257de0", lw=4.5, label="Driven" if i == 0 else None)
    ax.plot(*plan.T, color="#f2a600", lw=1.4, label="Planned" if i == 0 else None)
    ax.plot(*plan[-1], "o", ms=10, mfc=ink, mec=paper, mew=2)
    ax.annotate(f"Goal {i + 1}", plan[-1], (10, -14), textcoords="offset points", color=ink,
                weight="bold", bbox=dict(fc=paper, ec="none", pad=1.5))
ax.plot(*T.START, "s", ms=9, mfc=ink, mec=paper, mew=2)
ax.annotate("Start", T.START, (10, -14), textcoords="offset points", color=ink, weight="bold",
            bbox=dict(fc=paper, ec="none", pad=1.5))
h, _ = ax.get_legend_handles_labels()
ax.legend(handles=h + [Patch(fc="#33322f", label="Forbidden")], loc="upper center",
          bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False, labelcolor=ink)
ax.set(xlabel="x, east (m)", ylabel="y, north (m)")
ax.set_title("Autonomous drive in Gazebo (simulated, seed 7)", loc="left", color=ink, weight="bold")
ax.tick_params(colors=muted, length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.savefig(ROOT / "docs/img/drive.png", dpi=120, bbox_inches="tight")
