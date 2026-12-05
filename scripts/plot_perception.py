"""Two pictures: what the network sees on test worlds, and a map built while exploring.

plot_perception.py [SEED]   SEED must have been run with verify_explore.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"src/{p}") for p in ("mars_world", "mars_nav", "mars_perception")]
from mars_nav import costmap  # noqa: E402
from mars_perception import camera as C  # noqa: E402
from mars_world import terrain as T  # noqa: E402

ink, muted, paper = "#191919", "#666666", "#ffffff"


def samples():
    files = sorted((ROOT / "data/test").glob("*.npz"))
    pred = np.load(ROOT / "training/test_predictions.npz")["pred"]
    fig, axes = plt.subplots(3, 4, figsize=(11, 6.6), facecolor=paper)
    for col, w in enumerate((0, 3, 5, 8)):
        d = np.load(files[w])
        # the image in this world with the most rock, so every class has a chance to show
        i = int((d["label"] == C.ROCK).sum((1, 2)).argmax())
        lab = d["label"][i]
        true = np.where((lab == C.IGNORE)[..., None], 40, C.COLOURS[np.minimum(lab, 4)]).astype(np.uint8)
        offset = sum(len(np.load(f)["label"]) for f in files[:w])
        for row, im in enumerate((d["image"][i], true, C.COLOURS[pred[offset + i]])):
            axes[row, col].imshow(im)
            axes[row, col].set(xticks=[], yticks=[])
            for s in axes[row, col].spines.values():
                s.set_visible(False)
        axes[0, col].set_title(f"World {files[w].stem}", color=muted, fontsize=10)
    for row, name in enumerate(("Camera", "Correct answer", "Network")):
        axes[row, 0].set_ylabel(name, color=ink, weight="bold")
    fig.legend(handles=[Patch(fc=c / 255, label=n) for n, c in zip(C.NAMES, C.COLOURS)]
               + [Patch(fc="#282828", label="over 20 m, not scored")],
               loc="lower center", ncol=6, frameon=False, labelcolor=ink)
    fig.suptitle("Terrain labels on simulated worlds the network never saw", color=ink, weight="bold", x=0.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(ROOT / "docs/img/segmentation.png", dpi=110)


def explored(seed):
    log = np.load(ROOT / f"data/explore_{seed}.npz", allow_pickle=True)
    t = T.generate(seed)
    true = costmap.build(t.height, t.label, np.array(
        [[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])).cost
    grid = log["grid"]
    seen = costmap.decode(grid)
    ramp = LinearSegmentedColormap.from_list("cost", [paper, "#8f8d86"])
    ramp.set_bad("#33322f")
    e = T.SIZE / 2 + T.CELL / 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), facecolor=paper)
    for ax, cost, name in zip(axes, (true, seen), ("True map (the rover never gets this)", "Map the rover built by camera")):
        ax.imshow(np.ma.masked_invalid(cost), origin="lower", extent=(-e, e, -e, e), cmap=ramp, vmin=1, vmax=8)
        if cost is seen:
            hide = np.zeros((*grid.shape, 4))
            hide[grid == -1] = (0.80, 0.88, 0.97, 1)
            ax.imshow(hide, origin="lower", extent=(-e, e, -e, e))
        for i, P in enumerate(log["drives"]):
            P = np.array(P, float)
            ax.plot(*P[:, 1:3].T, color="#257de0", lw=3, label="Driven" if i == 0 else None)
            ax.plot(*P[-1, 1:3], "o", ms=9, mfc=ink, mec=paper, mew=2)
            ax.annotate(f"Goal {i+1}", P[-1, 1:3], (9, -13), textcoords="offset points", color=ink,
                        weight="bold", bbox=dict(fc=paper, ec="none", pad=1.5))
        ax.plot(*T.START, "s", ms=8, mfc=ink, mec=paper, mew=2)
        ax.set_title(name, loc="left", color=ink, weight="bold", fontsize=11)
        ax.set(xlabel="x, east (m)")
        ax.tick_params(colors=muted, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("y, north (m)")
    h, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles=h + [Patch(fc="#33322f", label="Forbidden"), Patch(fc="#8f8d86", label="Hard ground"),
                            Patch(fc=paper, ec="#cccccc", label="Easy ground"), Patch(fc=(0.80, 0.88, 0.97), label="Never seen")],
               loc="lower center", ncol=5, frameon=False, labelcolor=ink)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(ROOT / "docs/img/explored.png", dpi=110)


samples()
explored(int(sys.argv[1]) if len(sys.argv) > 1 else 4002)
