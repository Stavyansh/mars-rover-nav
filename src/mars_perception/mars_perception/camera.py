"""Pixels <-> 3D points, and the true label of every pixel. No ROS in this file."""
import numpy as np

from mars_world import terrain as T

SOIL, SAND, BEDROCK, ROCK, SKY = range(5)
NAMES = ["soil", "sand", "bedrock", "rock", "sky"]
COLOURS = np.array([[165, 96, 60], [240, 190, 90], [110, 90, 160], [220, 50, 50], [120, 180, 235]], np.uint8)
IGNORE = 255
SIZE = (320, 240)                 # image size the network sees (width, height)
LABEL_RANGE = 20.0                # farther ground is a blur of mixed pixels: not scored


def rays(width, height, fov):
    """Optical-frame direction of each pixel centre, scaled so z = 1."""
    f = width / 2 / np.tan(fov / 2)
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    return np.stack([(u - width / 2) / f, (v - height / 2) / f, np.ones_like(u)], -1)


def to_map(depth, dirs, R, origin):
    """Depth image -> [h, w, 3] map coordinates. R, origin: optical frame in the map."""
    d = np.where(np.isfinite(depth), depth, np.nan)[..., None]
    return (dirs * d) @ R.T + origin


def true_labels(depth, points, label, rocks):
    out = np.full(depth.shape, IGNORE, np.uint8)
    out[~np.isfinite(depth)] = SKY
    ok = np.isfinite(depth) & (depth < LABEL_RANGE)
    p = points[ok]
    r = np.clip(np.round((p[:, 1] - T.Y_MIN) / T.CELL).astype(int), 0, T.N - 1)
    c = np.clip(np.round((p[:, 0] - T.X_MIN) / T.CELL).astype(int), 0, T.N - 1)
    lab = label[r, c].copy()
    for x, y, z, rx, ry, rz, yaw in rocks:
        near = np.hypot(p[:, 0] - x, p[:, 1] - y) < max(rx, ry) + 0.1
        if near.any():
            q = p[near] - (x, y, z)
            u = np.cos(yaw) * q[:, 0] + np.sin(yaw) * q[:, 1]
            v = -np.sin(yaw) * q[:, 0] + np.cos(yaw) * q[:, 1]
            g = 0.02                                        # 2 cm tolerance
            inside = (u / (rx + g))**2 + (v / (ry + g))**2 + (q[:, 2] / (rz + g))**2 <= 1
            lab[np.flatnonzero(near)[inside]] = ROCK
    out[ok] = lab
    return out
