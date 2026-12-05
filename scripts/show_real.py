"""Watch the simulation-trained terrain network learn real Mars, one Curiosity photo after another.

    .venv/bin/python scripts/show_real.py --live                 # window on screen
    .venv/bin/python scripts/show_real.py --save out.mp4         # video file
    .venv/bin/python scripts/show_real.py --gif docs/img/real.gif --photos 8 --seconds 3

Photos: AI4Mars expert test set (NASA JPL, CC-BY-4.0). Each frame: the photo, what the experts said,
then the same simulation-trained network three times: unchanged, after 144 real photos, and after
all 14,464. The networks run live, photo by photo; the time shown is for one photo on this computer.
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "src/mars_perception"), str(ROOT / "src/mars_world")]
import real as R  # noqa: E402
from mars_perception.camera import COLOURS  # noqa: E402
from model import UNet  # noqa: E402

PANEL = 320
NETS = [("Simulation only", "best.pt"),                        # stage 5, never saw a real photo
        ("+ 144 real photos", "real_sim_0.01_s0.pt"),           # same start, then 1 % of AI4Mars
        ("+ all 14,464 real photos", "real_sim_1_s0.pt")]       # same start, then all of it
TITLES = ["Curiosity photo", "Experts"] + [t for t, _ in NETS]


def paint(grey, label):
    out = np.repeat(grey[..., None], 3, -1).astype(np.float32)
    known = (label != R.IGNORE) & (label < 4)          # 'sky' from the sim network stays uncoloured
    out[known] = 0.45 * out[known] + 0.55 * COLOURS[label[known]]
    return out.astype(np.uint8)


def text(img, s, x, y, size=0.55, colour=(235, 235, 235)):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def frame(grey, truth, guesses, name, k, n, ms):
    panels = [np.repeat(grey[..., None], 3, -1), paint(grey, truth)] + [paint(grey, g) for g in guesses]
    panels = [cv2.resize(p, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST) for p in panels]
    w = PANEL * len(panels)
    top = np.full((56, w, 3), 25, np.uint8)
    for c, t in enumerate(TITLES):
        text(top, t, c * PANEL + 8, 22)
        if c >= 2:
            m = R.confusion(guesses[c - 2].ravel(), truth.ravel())
            seen = m.sum(1) > 0                          # classes the experts found in this photo
            if seen.any():
                text(top, f"agrees with experts: {R.iou(m)[seen].mean():.2f} IoU", c * PANEL + 8, 46, 0.5,
                     (170, 220, 170))
    bottom = np.full((40, w, 3), 25, np.uint8)
    x = 8
    for i, nm in enumerate(R.NAMES):
        cv2.rectangle(bottom, (x, 12), (x + 18, 30), tuple(int(v) for v in COLOURS[i]), -1)
        text(bottom, nm, x + 24, 27)
        x += 110
    text(bottom, f"grey: not labelled  |  photo {k + 1}/{n} {name}  |  {ms:.0f} ms per photo ({R.DEV})  |  "
         "AI4Mars, NASA JPL, CC-BY-4.0", x + 10, 27, 0.45, (180, 180, 180))
    return np.vstack([top, np.hstack(panels), bottom])


def pick(y, n, mixed):
    """Photos mostly labelled; with mixed, those with the most even mix of classes first."""
    labelled = (y != R.IGNORE).mean((1, 2)) > 0.3
    if not mixed:
        return np.random.default_rng(0).permutation(np.flatnonzero(labelled))[:n]
    counts = np.stack([(y == k).sum((1, 2)) for k in range(4)], 1).astype(float)
    p = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    mix = -(p * np.log(np.where(p > 0, p, 1))).sum(1) * labelled
    return np.argsort(-mix)[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--save", type=Path, help="mp4")
    ap.add_argument("--gif", type=Path)
    ap.add_argument("--photos", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=2.5, help="per photo")
    ap.add_argument("--mixed", action="store_true", help="photos with several classes first")
    ap.add_argument("--test", default="test_min1")
    a = ap.parse_args()
    if not (a.live or a.save or a.gif):
        ap.error("choose --live, --save or --gif")
    d = np.load(ROOT / "data/real" / f"{a.test}.npz")
    names, x, y = d["name"], d["image"], d["label"]
    order = pick(y, a.photos, a.mixed or bool(a.gif))
    nets = []
    for _, f in NETS:
        net = UNet().to(R.DEV)
        net.load_state_dict(torch.load(ROOT / "training" / f, map_location=R.DEV))
        nets.append(net)
    R.predict(nets[0], torch.from_numpy(x[:1]))                  # warm up the GPU before timing
    frames, show = [], None
    if a.live:
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        plt.ion()
        fig = plt.figure("Real Mars photos", figsize=(17, 4.4))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.axis("off")
    for k, i in enumerate(order):
        t0 = time.perf_counter()
        xs = torch.from_numpy(x[i:i + 1])
        guesses = [R.predict(net, xs)[0] for net in nets]
        if R.DEV == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / len(nets)
        img = frame(x[i], y[i], guesses, str(names[i])[:24], k, len(order), ms)
        frames.append(img)
        if a.live:
            if not plt.fignum_exists(fig.number):
                break
            if show is None:
                show = ax.imshow(img)
            else:
                show.set_data(img)
            plt.pause(a.seconds)
    if a.save or a.gif:
        with tempfile.TemporaryDirectory() as tmp:
            for k, img in enumerate(frames):
                cv2.imwrite(f"{tmp}/{k:04d}.png", img[..., ::-1])
            src = ["-framerate", f"1/{a.seconds}", "-i", f"{tmp}/%04d.png"]
            if a.save:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *src, "-vf", "fps=10,format=yuv420p",
                                "-c:v", "libx264", "-crf", "23", str(a.save)], check=True)
            if a.gif:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *src, "-filter_complex",
                                "scale=1200:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
                                "[b][p]paletteuse=dither=bayer:bayer_scale=4", "-loop", "0", str(a.gif)],
                               check=True)
        for f in (a.save, a.gif):
            if f:
                print(f, f"{f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
