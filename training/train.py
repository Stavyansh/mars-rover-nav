"""Train the terrain network, score it on unseen worlds, export it for the rover.

.venv/bin/python training/train.py [--epochs 40]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/mars_world"), str(ROOT / "src/mars_perception"), str(ROOT / "training")]
from mars_perception import camera as C  # noqa: E402
from model import UNet  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = ROOT / "src/mars_perception/models"


def load(split):
    files = sorted((ROOT / "data" / split).glob("*.npz"))
    parts = [np.load(f) for f in files]
    get = lambda k: np.concatenate([p[k] for p in parts])
    return (torch.from_numpy(get("image")).permute(0, 3, 1, 2), torch.from_numpy(get("label")),
            get("depth"), len(files))


def augment(x, y):
    """Cheap variations: mirror, brightness, contrast, colour cast, sensor noise."""
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    y = torch.where(flip[:, None, None], y.flip(-1), y)
    r = lambda lo, hi, c: torch.empty(len(x), c, 1, 1, device=x.device).uniform_(lo, hi)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = ((x - mean) * r(0.75, 1.3, 1) + mean) * r(0.7, 1.35, 1) * r(0.88, 1.12, 3)
    x = x + torch.randn_like(x) * r(0, 0.04, 1)
    return x.clamp(0, 1), y


def confusion(pred, y):
    ok = y != C.IGNORE
    return np.bincount(5 * y[ok].astype(int) + pred[ok], minlength=25).reshape(5, 5)


def iou(m):
    """Overlap between predicted and true area: 1 = perfect, 0 = none."""
    return np.diag(m) / np.maximum(m.sum(0) + m.sum(1) - np.diag(m), 1)


@torch.no_grad()
def predict(net, x):
    net.eval()
    return torch.cat([net(b.to(DEV).float() / 255).argmax(1).cpu() for b in x.split(32)]).numpy()


def colour_rule(train, test):
    """Baseline without a network: label each pixel by the nearest class-mean colour."""
    px, py = train[0].permute(0, 2, 3, 1).numpy()[::4, ::4, ::4], train[1].numpy()[::4, ::4, ::4]
    means = np.array([px[py == k].mean(0) for k in range(5)])
    x = test[0].permute(0, 2, 3, 1).numpy().astype(np.float32)
    best, pred = np.full(x.shape[:3], np.inf, np.float32), np.zeros(x.shape[:3], int)
    for k, m in enumerate(means):
        d = ((x - m.astype(np.float32)) ** 2).sum(-1)
        pred[d < best] = k
        best = np.minimum(best, d)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    train, val, test = load("train"), load("val"), load("test")
    print(f"{DEV}: train {len(train[0])} images / {train[3]} worlds, val {len(val[0])} / {val[3]}, "
          f"test {len(test[0])} / {test[3]}", flush=True)

    # Rare classes count for more, or the network could ignore rocks and still score well.
    share = np.array([(train[1] == k).float().mean() for k in range(5)])
    weight = torch.tensor((1 / np.sqrt(share)) / (1 / np.sqrt(share)).mean(), dtype=torch.float32, device=DEV)
    net = UNet().to(DEV)
    print(f"{sum(p.numel() for p in net.parameters())/1e6:.2f} M parameters; pixel share "
          + ", ".join(f"{n} {s:.1%}" for n, s in zip(C.NAMES, share)), flush=True)
    lossf = nn.CrossEntropyLoss(weight=weight, ignore_index=C.IGNORE)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    batch = 16
    steps = a.epochs * (len(train[0]) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == "cuda")
    X, Y = train[0].to(DEV), train[1].to(DEV).long()
    best, t0, history = -1, time.time(), []
    for ep in range(a.epochs):
        net.train()
        order, total = torch.randperm(len(X), device=DEV), 0.0
        for k in range(len(X) // batch):
            i = order[k * batch:(k + 1) * batch]
            x, y = augment(X[i].float() / 255, Y[i])
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = lossf(net(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        score = iou(confusion(predict(net, val[0]), val[1].numpy())).mean()
        history.append((total / (len(X) // batch), score))
        if score > best:                      # keep the version that did best on val
            best = score
            torch.save(net.state_dict(), ROOT / "training/best.pt")
        if ep % 4 == 3 or ep == 0:
            print(f"epoch {ep+1:3d}  loss {history[-1][0]:.3f}  val mean IoU {score:.3f}  "
                  f"{time.time()-t0:.0f} s", flush=True)

    net.load_state_dict(torch.load(ROOT / "training/best.pt"))
    y, pred = test[1].numpy(), predict(net, test[0])
    near = np.where(test[2] < 12, y, C.IGNORE)
    rows = {"network": iou(confusion(pred, y)), "network, ground under 12 m": iou(confusion(pred, near)),
            "colour rule": iou(confusion(colour_rule(train, test), y))}
    print("\nIoU on test worlds".ljust(30) + "".join(f"{n:>9s}" for n in C.NAMES) + "     mean")
    for k, v in rows.items():
        shown = v[:4] if "12 m" in k else v
        print(f"{k:29s}" + "".join(f"{q:9.3f}" for q in shown) + ("        -" if len(shown) == 4 else "")
              + f"{shown.mean():9.3f}")

    OUT.mkdir(exist_ok=True)
    net = net.cpu().eval()
    ex = torch.zeros(1, 3, C.SIZE[1], C.SIZE[0])
    torch.onnx.export(net, (ex,), str(OUT / "terrain.onnx"), dynamo=False, opset_version=11,
                      input_names=["image"], output_names=["scores"])
    # The rover runs the exported file with OpenCV, so check it gives the same answers.
    cvnet = cv2.dnn.readNetFromONNX(str(OUT / "terrain.onnx"))
    same, ms = [], []
    for k in range(0, len(test[0]), 10):
        img = test[0][k].permute(1, 2, 0).numpy()
        t1 = time.perf_counter()
        cvnet.setInput(cv2.dnn.blobFromImage(img, 1 / 255))
        s = cvnet.forward()[0]
        ms.append(1000 * (time.perf_counter() - t1))
        same.append((s.argmax(0) == pred[k]).mean())
    print(f"\nexported {OUT/'terrain.onnx'}: OpenCV agrees with PyTorch on {np.mean(same):.2%} of pixels, "
          f"{np.median(ms):.0f} ms per image on the CPU")
    (OUT / "scores.json").write_text(json.dumps(
        {"test_iou": {k: [round(float(q), 4) for q in v] for k, v in rows.items()},
         "classes": C.NAMES, "val_history": [[round(float(q), 4) for q in h] for h in history]}, indent=1))
    np.savez_compressed(ROOT / "training/test_predictions.npz", pred=pred.astype(np.uint8))


if __name__ == "__main__":
    main()
