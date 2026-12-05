"""Stage 11: the terrain network on real Curiosity photos (AI4Mars).

    .venv/bin/python training/real.py zeroshot                      # simulation network, unchanged
    .venv/bin/python training/real.py train --start scratch --share 0.1
    .venv/bin/python training/real.py train --start sim --share 1.0

Each run adds one line to data/real/results.jsonl: mean IoU on validation and on the three expert
test sets. Settings are chosen on validation only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training")]
from model import UNet  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATA = ROOT / "data" / "real"
NAMES = ["soil", "sand", "bedrock", "rock"]   # same order as the simulation network's first four
IGNORE = 255
TESTS = ("test_min1", "test_min2", "test_min3")


def load(split):
    d = np.load(DATA / f"{split}.npz")
    return torch.from_numpy(d["image"]), torch.from_numpy(d["label"])


def confusion(pred, y):
    """Rows: true class (4). Columns: predicted class (5: the simulation network can also say sky)."""
    ok = y != IGNORE
    return np.bincount(5 * y[ok].astype(int) + pred[ok], minlength=25).reshape(5, 5)[:4]


def iou(m):
    tp = np.diag(m[:, :4])
    return tp / np.maximum(m.sum(1) + m[:, :4].sum(0) - tp, 1)


@torch.no_grad()
def predict(net, x):
    net.eval()
    out = []
    for b in x.split(64):
        g = b.to(DEV).float()[:, None] / 255
        out.append(net(g.expand(-1, 3, -1, -1)).argmax(1).cpu())
    return torch.cat(out).numpy()


def augment(x, y):
    """Mirror, brightness, contrast, sensor noise, then grey to the three channels the network takes."""
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None], x.flip(-1), x)
    y = torch.where(flip[:, None, None], y.flip(-1), y)
    r = lambda lo, hi: torch.empty(len(x), 1, 1, device=x.device).uniform_(lo, hi)
    mean = x.mean((1, 2), keepdim=True)
    x = ((x - mean) * r(0.75, 1.3) + mean) * r(0.7, 1.35)
    x = (x + torch.randn_like(x) * r(0, 0.03)).clamp(0, 1)
    return x[:, None].expand(-1, 3, -1, -1), y


def score(net, sets):
    return {k: iou(confusion(predict(net, x), y.numpy())) for k, (x, y) in sets.items()}


def report(tag, scores, extra):
    line = {"run": tag, **extra, **{k: {"mean": round(float(v.mean()), 4),
                                         **{n: round(float(q), 4) for n, q in zip(NAMES, v)}}
                                     for k, v in scores.items()}}
    with open(DATA / "results.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")
    print(f"{tag:32s} " + "".join(f"{k}: {v.mean():.3f}  " for k, v in scores.items()), flush=True)
    for k, v in scores.items():
        print(f"    {k:10s}" + "  ".join(f"{n} {q:.3f}" for n, q in zip(NAMES, v)))


def sim_net():
    net = UNet().to(DEV)
    net.load_state_dict(torch.load(ROOT / "training/best.pt", map_location=DEV))
    return net


def train(a, sets):
    torch.manual_seed(a.seed)
    X, Y = load("train")
    keep = torch.randperm(len(X), generator=torch.Generator().manual_seed(a.seed))[:max(1, int(a.share * len(X)))]
    X, Y = X[keep], Y[keep]
    share = np.bincount(Y.numpy().ravel(), minlength=256)[:4] / Y.numel()
    X, Y = X.to(DEV), Y.to(DEV)                         # bytes; one batch at a time becomes long
    weight = torch.tensor((1 / np.sqrt(share)) / (1 / np.sqrt(share)).mean(), dtype=torch.float32, device=DEV)
    weight = torch.cat([weight, weight.new_ones(1)])                    # 5th output (sky) never a target
    net = sim_net() if a.start == "sim" else UNet().to(DEV)
    lossf = nn.CrossEntropyLoss(weight=weight, ignore_index=IGNORE)
    lr = a.lr if a.lr else (1e-3 if a.start == "sim" else 2e-3)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=a.steps)
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == "cuda")
    tag = f"{a.start}, {a.share:.0%} of labels"
    best, t0, path = -1.0, time.time(), ROOT / "training" / f"real_{a.start}_{a.share:g}_s{a.seed}.pt"
    for step in range(a.steps):
        net.train()
        i = torch.randint(len(X), (a.batch,), device=DEV)
        x, y = augment(X[i].float() / 255, Y[i].long())
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            loss = lossf(net(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if (step + 1) % a.check == 0 or step + 1 == a.steps:
            v = score(net, {"val": sets["val"]})["val"].mean()
            if v > best:
                best = v
                torch.save(net.state_dict(), path)
            print(f"  {tag}: step {step + 1}  loss {loss.item():.3f}  val {v:.3f}  {time.time() - t0:.0f} s",
                  flush=True)
    net.load_state_dict(torch.load(path, map_location=DEV))
    report(tag, score(net, sets), {"start": a.start, "share": a.share, "photos": len(X), "steps": a.steps,
                                   "seed": a.seed, "weights": path.name})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["zeroshot", "train"])
    ap.add_argument("--start", choices=["scratch", "sim"], default="scratch")
    ap.add_argument("--share", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--check", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test", action="store_true", help="also score the expert test sets")
    a = ap.parse_args()
    names = ["val"] + (list(TESTS) if a.test else [])
    sets = {k: load(k) for k in names}
    print(f"{DEV}: " + ", ".join(f"{k} {len(v[0])}" for k, v in sets.items()), flush=True)
    if a.what == "zeroshot":
        report("simulation network, unchanged", score(sim_net(), sets), {"start": "sim", "share": 0.0})
    else:
        train(a, sets)


if __name__ == "__main__":
    main()
