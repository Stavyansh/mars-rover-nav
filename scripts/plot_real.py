"""Figure for stage 11: real Curiosity photos, what the experts said, and what each network says.

    .venv/bin/python scripts/plot_real.py      ->  docs/img/real.png
Photos: AI4Mars (NASA JPL, CC-BY-4.0), expert test set.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "src/mars_perception"), str(ROOT / "src/mars_world")]
import real as R  # noqa: E402
from mars_perception.camera import COLOURS  # noqa: E402
from model import UNet  # noqa: E402

ROWS = 4
WEIGHTS = "real_scratch_1_s0.pt"


def show(photo, label):
    """Photo with class colours on top; unlabelled pixels stay plain grey."""
    grey = np.repeat(photo[..., None], 3, -1).astype(np.float32)
    out = grey.copy()
    known = label != R.IGNORE
    out[known] = 0.45 * grey[known] + 0.55 * COLOURS[label[known]]
    return out.astype(np.uint8)


def main():
    d = np.load(ROOT / "data/real/test_min1.npz")
    x, y = d["image"], d["label"]
    # the photos with the most even mix of labelled classes, so each panel shows several
    counts = np.stack([(y == k).sum((1, 2)) for k in range(4)], 1).astype(float)
    p = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    mix = -(p * np.log(np.where(p > 0, p, 1))).sum(1) * (counts.sum(1) > 0.3 * y[0].size)
    pick = np.argsort(-mix)[:ROWS]
    sim = R.sim_net()
    real = UNet().to(R.DEV)
    real.load_state_dict(torch.load(ROOT / "training" / WEIGHTS, map_location=R.DEV))
    xs = torch.from_numpy(x[pick])
    guesses = [R.predict(sim, xs), R.predict(real, xs)]
    titles = ["Curiosity photo", "Experts", "Trained on simulation only", "Trained on real photos"]
    fig, ax = plt.subplots(ROWS, 4, figsize=(13, 3.3 * ROWS))
    for r, k in enumerate(pick):
        sky_free = [np.where(g[r] == 4, R.IGNORE, g[r]) for g in guesses]   # 'sky' shown as uncoloured
        panels = [np.repeat(x[k][..., None], 3, -1), show(x[k], y[k])] + [show(x[k], g) for g in sky_free]
        for c, img in enumerate(panels):
            ax[r, c].imshow(img)
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(titles[c], fontsize=12)
    fig.legend(handles=[Patch(color=COLOURS[k] / 255, label=n) for k, n in enumerate(R.NAMES)],
               loc="lower center", ncol=4, fontsize=12, frameon=False)
    fig.suptitle("Real Mars photos, AI4Mars expert test set (NASA JPL, CC-BY-4.0). Plain grey: not labelled "
                 "(rover, >30 m, experts disagree) or, for the simulation network, 'sky'.\n"
                 "The rover's own body is masked out of the scores, so the networks' guesses there do not count.",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out = ROOT / "docs/img/real.png"
    fig.savefig(out, dpi=80)
    print(out.relative_to(ROOT), f"{out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
