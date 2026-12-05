"""Procedural Mars terrain. Pure numpy: no ROS and no Gazebo in this file.

Grid convention, used by the whole project:
    array[row, col]  ->  x = X_MIN + col * CELL,  y = Y_MIN + row * CELL
so row 0 is the SOUTH edge (smallest y). Image files have row 0 at the TOP,
so arrays are flipped only at the moment they are written to a PNG.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

N = 257            # grid points per side; Gazebo needs 2^k + 1
CELL = 0.25        # metres between grid points
SIZE = (N - 1) * CELL          # 64 m
X_MIN = Y_MIN = -SIZE / 2

SOIL, SAND, BEDROCK = 0, 1, 2
CLASS_NAMES = {SOIL: "soil", SAND: "sand", BEDROCK: "bedrock"}

START = (-24.0, -24.0)         # flat landing pad where the rover will spawn


@dataclass
class Rock:
    x: float
    y: float
    z: float                   # height of the ellipsoid centre
    rx: float
    ry: float
    rz: float
    yaw: float


@dataclass
class Terrain:
    height: np.ndarray         # metres, lowest point is 0
    label: np.ndarray          # SOIL / SAND / BEDROCK
    rocks: list

    def height_at(self, x, y):
        """Bilinear height lookup at world coordinates."""
        rc = [np.atleast_1d((np.asarray(y) - Y_MIN) / CELL),
              np.atleast_1d((np.asarray(x) - X_MIN) / CELL)]
        return map_coordinates(self.height, rc, order=1, mode="nearest")

    def slope_deg(self):
        dz_dy, dz_dx = np.gradient(self.height, CELL)
        return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))


def grid():
    axis = X_MIN + np.arange(N) * CELL
    return np.meshgrid(axis, axis)          # X[row, col], Y[row, col]


def smooth_noise(rng, wavelength_m):
    """Random bumps about `wavelength_m` wide, with mean 0 and std 1."""
    n = gaussian_filter(rng.standard_normal((N, N)), wavelength_m / CELL / 4, mode="reflect")
    return (n - n.mean()) / n.std()


def crater(X, Y, cx, cy, radius, depth):
    """Bowl inside the radius, raised rim that decays outside it."""
    r = np.hypot(X - cx, Y - cy) / radius
    rim = 0.25 * depth
    bowl = -depth + (depth + rim) * r**2
    ejecta = rim * np.exp(-((r - 1) / 0.35) ** 2)
    return np.where(r < 1, bowl, ejecta)


def generate(seed=7, n_rocks=70):
    rng = np.random.default_rng(seed)
    X, Y = grid()

    # 1. Shape: large hills + medium bumps + small roughness (fractal noise).
    h = (0.9 * smooth_noise(rng, 22) + 0.18 * smooth_noise(rng, 7)
         + 0.025 * smooth_noise(rng, 2))
    h += crater(X, Y, 6, 4, 9, 2.4)
    h += crater(X, Y, -14, 16, 5, 1.3)

    # 2. Material: wind drops sand in low places; bedrock shows on high ones.
    score = gaussian_filter(h, 3) / h.std() + 0.6 * smooth_noise(rng, 9)
    label = np.full((N, N), SOIL, np.uint8)
    label[score < np.quantile(score, 0.28)] = SAND
    label[score > np.quantile(score, 0.82)] = BEDROCK

    # 3. Sand carries small ripples. Fade them in so there is no step.
    sandiness = gaussian_filter((label == SAND).astype(float), 3)
    h += 0.04 * sandiness * np.sin(2 * np.pi * (X + 0.4 * Y) / 1.8)

    # 4. Flatten the landing pad, blending out to natural ground by 6 m.
    d = np.hypot(X - START[0], Y - START[1])
    w = np.clip((6 - d) / 3, 0, 1)
    w = w * w * (3 - 2 * w)                 # smoothstep
    h = (1 - w) * h + w * h[d < 3].mean()
    label[d < 4] = SOIL

    h -= h.min()
    terrain = Terrain(h, label, [])

    # 5. Rocks: many small, few large, and none on the landing pad.
    while len(terrain.rocks) < n_rocks:
        x, y = rng.uniform(-SIZE / 2 + 1, SIZE / 2 - 1, 2)
        if np.hypot(x - START[0], y - START[1]) < 5:
            continue
        r = min(0.12 * (1 + rng.pareto(2.0)), 0.9)
        rx, ry, rz = r * rng.uniform(0.8, 1.2, 3)
        ground = float(terrain.height_at(x, y)[0])
        terrain.rocks.append(Rock(x, y, ground + 0.3 * rz, rx, ry, rz,
                                  rng.uniform(0, np.pi)))
    return terrain


@dataclass
class Look:
    """How a world is coloured and lit. Shape and labels do not depend on this."""
    palette: np.ndarray        # RGB for soil, sand, bedrock
    rock: np.ndarray           # RGB
    sky: np.ndarray            # RGB
    sun_azimuth: float         # radians
    sun_height: float          # radians above the horizon
    sun_power: float
    ambient: float
    texture: float             # strength of the per-material patterns


DEFAULT_LOOK = Look(np.array([[158, 92, 58], [205, 146, 98], [112, 78, 66]], float),
                    np.array([69, 51, 46], float), np.array([199, 153, 115], float),
                    2.6, 0.94, 0.95, 0.40, 1.0)


def random_look(rng):
    """Different light, dust and minerals. Colours of different materials may overlap
    between worlds, so a fixed colour rule cannot work everywhere."""
    tint = rng.uniform(0.75, 1.25, 3) * rng.uniform(0.75, 1.2)
    palette = DEFAULT_LOOK.palette * tint * rng.uniform(0.75, 1.3, (3, 1)) * rng.uniform(0.93, 1.07, (3, 3))
    return Look(np.clip(palette, 25, 235),
                np.clip(DEFAULT_LOOK.palette[rng.integers(3)] * tint * rng.uniform(0.35, 1.0), 20, 200),
                np.clip(DEFAULT_LOOK.sky * rng.uniform(0.75, 1.25, 3), 60, 250),
                rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(25, 75)),
                rng.uniform(0.6, 1.1), rng.uniform(0.25, 0.5), rng.uniform(0.7, 1.3))


def unit_noise(rng, pixels, sigma):
    n = gaussian_filter(rng.standard_normal((pixels, pixels)).astype(np.float32), sigma, mode="wrap")
    return n / n.std()


def colour_map(terrain, seed=7, look=DEFAULT_LOOK, pixels=4096):
    """Ground texture image (RGB, row 0 = south) matching the label grid.

    Each material has its own pattern as well as its own colour:
    soil = pebbles, sand = fine wind streaks, bedrock = cracked plates.
    """
    rng = np.random.default_rng(seed + 1)
    # Sample the grid at the centre of each texture pixel.
    p = (np.arange(pixels) + 0.5) / pixels * (N - 1)
    rows, cols = np.meshgrid(p, p, indexing="ij")
    weights = np.stack([
        map_coordinates(gaussian_filter((terrain.label == k).astype(np.float32), 0.6),
                        [rows, cols], order=1) for k in CLASS_NAMES])
    weights /= weights.sum(0)
    px = SIZE / pixels                                  # metres per texture pixel
    x, y = cols * CELL, rows * CELL

    warp = unit_noise(rng, pixels, 0.5 / px)
    pebbles = np.where(unit_noise(rng, pixels, 0.03 / px) > 1.6, -38, 0) \
        + np.where(unit_noise(rng, pixels, 0.02 / px) > 1.8, 26, 0)
    streaks = 9 * np.sin(2 * np.pi * (x + 0.4 * y) / 0.28 + 1.5 * warp)
    cracks = -55 * np.exp(-(np.minimum(abs(unit_noise(rng, pixels, 0.30 / px)),
                                       abs(unit_noise(rng, pixels, 0.22 / px))) / 0.07) ** 2)
    pattern = np.stack([pebbles, streaks, cracks + 7 * unit_noise(rng, pixels, 0.25 / px)])

    rgb = np.einsum("krc,kn->rcn", weights, look.palette)
    grain = look.texture * (weights * pattern).sum(0) \
        + 5 * rng.standard_normal((pixels, pixels)) + 5 * unit_noise(rng, pixels, 1.5 / px)
    # Scale with brightness so dark worlds are not all pattern.
    rgb *= 1 + grain[..., None] / 130
    return np.clip(rgb, 0, 255).astype(np.uint8)
