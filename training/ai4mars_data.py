"""Turn AI4Mars (Curiosity NAVCAM) into arrays our training code can use: data/real/*.npz

AI4Mars: Swan, Ono, Atha et al., NASA JPL, CC-BY-4.0, https://doi.org/10.5281/zenodo.15995036
Fetch first:  python3 scripts/ai4mars_fetch.py msl/ncam/

Each 1024x1024 grey photo is shrunk to SIZE x SIZE. Labels are re-numbered to our class order
(soil, sand, bedrock, rock; sky does not occur in their labels). The rover's own body and
ground further than 30 m are set to IGNORE, as the dataset's authors do.

Validation is split by time, not at random: photos taken minutes apart show the same rocks, and a
random split would let the network be marked on places it has already seen.

    python3 training/ai4mars_data.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "ai4mars" / "ai4mars-dataset-merged-0.6" / "msl" / "ncam"
OUT = ROOT / "data" / "real"
SIZE = 256
IGNORE = 255
# AI4Mars: 0 soil, 1 bedrock, 2 sand, 3 big rock  ->  ours: 0 soil, 1 sand, 2 bedrock, 3 rock
RENUMBER = np.full(256, IGNORE, np.uint8)
RENUMBER[[0, 1, 2, 3]] = [0, 2, 1, 3]
VAL_EVERY, BLOCK = 10, 100           # every 10th run of 100 photos (in time order) is validation


def stem(label_path):
    return label_path.stem.removesuffix("_merged")


def mask(name, kind):
    """The rover (MXY) or beyond-30-m (RNG) mask for a photo, or None if the dataset lacks it."""
    folder = {"MXY": "mxy", "RNG": "rng-30m"}[kind]
    f = SRC / "images" / folder / (name.replace("EDR", kind) + ".png")
    return cv2.imread(str(f), cv2.IMREAD_UNCHANGED) if f.exists() else None


def one(label_path):
    name = stem(label_path)
    img = cv2.imread(str(SRC / "images" / "edr" / (name + ".JPG")), cv2.IMREAD_GRAYSCALE)
    lab = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
    if img is None or lab is None or img.shape != lab.shape:
        return None
    lab = RENUMBER[lab]
    for kind in ("MXY", "RNG"):
        m = mask(name, kind)
        if m is not None and m.shape == lab.shape:
            lab[m > 0] = IGNORE
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    lab = cv2.resize(lab, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    return name, img, lab


def build(label_files, out):
    with ProcessPoolExecutor() as pool:
        rows = [r for r in pool.map(one, label_files, chunksize=64) if r is not None]
    names, imgs, labs = zip(*rows)
    np.savez(out, name=np.array(names), image=np.stack(imgs), label=np.stack(labs))
    share = np.bincount(np.stack(labs).ravel(), minlength=256)[[0, 1, 2, 3, IGNORE]]
    print(f"{out.name}: {len(rows)} of {len(label_files)} photos; pixels soil/sand/bedrock/rock/none "
          + " ".join(f"{s / share.sum():.0%}" for s in share), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = sorted((SRC / "labels" / "train").glob("*.png"), key=lambda f: f.name[4:13])  # spacecraft clock
    is_val = [(k // BLOCK) % VAL_EVERY == VAL_EVERY - 1 for k in range(len(train))]
    build([f for f, v in zip(train, is_val) if not v], OUT / "train.npz")
    build([f for f, v in zip(train, is_val) if v], OUT / "val.npz")
    for k in (1, 2, 3):
        build(sorted((SRC / "labels" / "test" / f"masked-gold-min{k}-100agree").glob("*.png")),
              OUT / f"test_min{k}.npz")
    train_names = set(stem(f) for f in train)
    test_names = set(stem(f) for f in (SRC / "labels" / "test").rglob("*.png"))
    print(f"photos in both train and test: {len(train_names & test_names)}")


if __name__ == "__main__":
    sys.exit(main())
