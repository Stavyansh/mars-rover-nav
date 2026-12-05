"""A small U-Net: the standard shape of network for labelling every pixel.

Going down, it shrinks the image and learns WHAT is there (wide view, little detail).
Going up, it enlarges again and recovers WHERE, using the skip connections that carry
fine detail straight across from the matching level on the way down.
"""
import torch
from torch import nn


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
        nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, classes=5, widths=(16, 32, 64, 96, 128)):
        super().__init__()
        self.down = nn.ModuleList(block(a, b) for a, b in zip((3,) + widths, widths))
        self.up = nn.ModuleList(block(a + b, b) for a, b in zip(widths[:0:-1], widths[-2::-1]))
        self.out = nn.Conv2d(widths[0], classes, 1)

    def forward(self, x):
        x = x * 2 - 1                                   # input is 0..1 RGB
        skips = []
        for i, d in enumerate(self.down):
            if i:
                x = nn.functional.max_pool2d(x, 2)
            x = d(x)
            skips.append(x)
        for u, s in zip(self.up, skips[-2::-1]):
            x = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
            x = u(torch.cat([x, s], 1))
        return self.out(x)
