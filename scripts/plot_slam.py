"""docs/img/slam.png: how far each way of finding the position drifts.
Left: one recorded drive replayed. Right: worst error on all final drives (data/slam_drift.txt)."""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dev_vo as D  # noqa: E402
import score_slam as S  # noqa: E402

ROOT, SHOW = Path(__file__).resolve().parents[1], "5102"
INK, SOFT = "#1f1f1e", "#8a897f"
MODES = [("wheels", "wheels + IMU", "#eb6834"), ("vision", "camera only", "#1baf7a"),
         ("fused", "camera + IMU + wheels", "#2a78d6"), ("slam", "... + loop closure (SLAM)", "#7a3fc4")]

fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.0), layout="constrained")
folder = ROOT / "data/drives" / SHOW
L = D.load(folder)
seen = S.features(folder, L, 0)
for mode, name, colour in MODES:
    _, est, idx, _ = S.replay(L, seen, mode, 0)
    true = L["pose"][idx][:, :2, 3]
    gone = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(true, axis=0), axis=1))])
    ax[0].plot(gone, np.linalg.norm(est[:, :2, 3] - true, axis=1), color=colour, lw=1.6, label=name)
ax[0].set(title=f"World {SHOW}, recorded drive: how far off the rover thinks it is",
          xlabel="distance driven (m)", ylabel="position error (m)", ylim=(0, None))
ax[0].legend(frameon=False, loc="upper left")

text = (ROOT / "data/slam_drift.txt").read_text()
worlds = re.findall(r"world (\d+): (\d+) m", text)
worst = {m: [float(v) for v in re.findall(rf"  {m}\s+live error .*?worst\s+([\d.]+) m", text)] for m, _, _ in MODES}
x = np.arange(len(worlds))
for j, (mode, name, colour) in enumerate(MODES):
    bars = ax[1].bar(x + (j - 1.5) * 0.2, worst[mode], 0.18, color=colour, label=name)
    ax[1].bar_label(bars, fmt="%.2f", padding=2, color=INK, fontsize=7)
ax[1].set_xticks(x, [f"world {w}\n{m} m" for w, m in worlds])
ax[1].set(title="Worst position error, final drives (not used while building)", ylabel="worst error (m)")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.text(0.5, -0.02, "Simulated. Noise added to image, depth and IMU.", ha="center", color=SOFT)
fig.savefig(ROOT / "docs/img/slam.png", dpi=110, bbox_inches="tight")
