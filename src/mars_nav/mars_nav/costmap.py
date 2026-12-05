"""Terrain -> "how bad is it to drive here?" No ROS in this file.

cost 1.0 = ideal ground. cost 3.0 = one metre here is as bad as three ideal metres.
cost inf = never drive here. The numbers are engineering choices, not measurements,
except where a comment says otherwise.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from mars_world import terrain as T

ROVER_RADIUS = 0.82      # circle around the wheels: hypot(0.65, 0.50)
MAX_STEP = 0.10          # measured in stage 2: clears 10 cm, stuck at 12 cm
MAX_SLOPE = 25.0         # climbed 30 deg on hard ground in stage 2; keep a margin
SLIP_RATES = (0.1, 2.0, 0.1)   # soil, sand, bedrock: slip = rate * sin(slope). First guess;
                         # the mapper replaces it with what the rover feels (slip.py)
MAX_SLIP = 0.7           # forbidden above this. Below it, slippery ground is only expensive:
                         # estimates are rough, and a hard ban can close the only way through
SAND_COST = 1.0          # soft ground is hard work even when flat
SLOPE_REF = 12.0         # slope that adds 1.0 to the cost
NEAR_STEEP_COST = 3.0    # the same beside ground that is too steep: on a side slope the rover
                         # slides, and half a metre was once enough to go over the edge
NEAR_ROCK_COST = 3.0     # added right at the safety circle, fading over ~0.4 m
EDGE = 1.5               # metres to stay away from the end of the map

FREE, ROCK, STEEP, STEEP_SAND, MAP_EDGE = range(5)
REASONS = {FREE: "safe", ROCK: "too close to a rock", STEEP: "too steep",
           STEEP_SAND: "too slippery for this slope", MAP_EDGE: "too close to the map edge"}


@dataclass
class Costmap:
    cost: np.ndarray       # [row, col], same grid as the terrain
    reason: np.ndarray     # why a cell is forbidden
    slope: np.ndarray      # degrees, averaged over about the rover's size

    def safe(self, cell):
        r, c = cell
        return (0 <= r < self.cost.shape[0] and 0 <= c < self.cost.shape[1]
                and np.isfinite(self.cost[r, c]))

    def nearest_safe(self, cell, reach=1.0):
        """The cell itself, or the closest safe one within `reach` metres, else None."""
        k = int(reach / T.CELL)
        options = [(dr * dr + dc * dc, (cell[0] + dr, cell[1] + dc))
                   for dr in range(-k, k + 1) for dc in range(-k, k + 1)
                   if dr * dr + dc * dc <= k * k and self.safe((cell[0] + dr, cell[1] + dc))]
        return min(options)[1] if options else None


def near(mask, radius):
    """Cells within `radius` metres of any True cell."""
    if not mask.any():
        return mask
    return distance_transform_edt(~mask) * T.CELL <= radius


def body_slope(height, known=None):
    """Slope the rover body feels: small bumps vanish under a 1.3 m long vehicle.

    With `known` (bool grid) only those cells are used, and unknown places become nan.
    """
    sigma = 0.4 / T.CELL
    if known is None:
        gy, gx = np.gradient(gaussian_filter(height, sigma), T.CELL)
        return np.degrees(np.arctan(np.hypot(gx, gy)))

    # Fit a plane z = a + b x + c y around every cell, nearby known cells counting most.
    # (Just averaging with gaps is wrong on a hill: the average leans to the known side.)
    X, Y = T.grid()
    k = known.astype(float)
    z = np.where(known, height, 0.0)

    def avg(v):
        return gaussian_filter(v, sigma, mode="constant")
    w = avg(k)
    ok = w > 0.3
    w = np.where(ok, w, 1.0)
    mx, my, mz = avg(k * X) / w, avg(k * Y) / w, avg(z) / w
    xx, yy = avg(k * X * X) / w - mx**2, avg(k * Y * Y) / w - my**2
    xy = avg(k * X * Y) / w - mx * my
    xz, yz = avg(z * X) / w - mx * mz, avg(z * Y) / w - my * mz
    det = xx * yy - xy**2
    ok &= det > 1e-4                       # points in a line do not define a plane
    det = np.where(ok, det, 1.0)
    b, c = (yy * xz - xy * yz) / det, (xx * yz - xy * xz) / det
    return np.where(ok, np.degrees(np.arctan(np.hypot(b, c))), np.nan)


def combine(slope, sand, gap, rates=SLIP_RATES):
    """The cost rules. slope in degrees (nan = unknown), sand bool, gap = metres to the
    nearest rock we cannot drive over, rates = slipperiness of (soil, sand, bedrock).
    Soil and bedrock share the larger of their two rates."""
    X, Y = T.grid()
    s = np.nan_to_num(slope)
    slip = np.where(sand, rates[1], max(rates[0], rates[2])) * np.sin(np.radians(s))
    # With 50% slip the wheels roll two metres for every metre gained: double the work.
    cost = (1.0 + (s / SLOPE_REF) ** 2 + SAND_COST * sand) / (1 - np.clip(slip, 0, MAX_SLIP))
    cost += NEAR_ROCK_COST * np.exp(-np.maximum(gap - ROVER_RADIUS, 0) / 0.4)

    # Steep ground is grown by half the rover's width so a wheel does not hang into it.
    if (s > MAX_SLOPE).any():
        edge = distance_transform_edt(s <= MAX_SLOPE) * T.CELL
        cost += NEAR_STEEP_COST * np.exp(-np.maximum(edge - 0.5, 0) / 0.4)

    reason = np.full(slope.shape, FREE, np.uint8)
    reason[near(slip > MAX_SLIP, 0.5)] = STEEP_SAND
    reason[near(s > MAX_SLOPE, 0.5)] = STEEP
    reason[gap < ROVER_RADIUS] = ROCK
    reason[np.maximum(abs(X), abs(Y)) > T.SIZE / 2 - EDGE] = MAP_EDGE
    cost[reason != FREE] = np.inf
    return Costmap(cost, reason, slope)


def build(height, label, rocks, rates=SLIP_RATES):
    """Costmap from the true map. rocks: rows [x, y, z, rx, ry, rz, yaw], z = centre."""
    X, Y = T.grid()
    gap = np.full(height.shape, np.inf)
    for x, y, z, rx, ry, rz, _ in rocks:
        r, c = to_cell(x, y)
        if z + rz - height[r, c] > MAX_STEP:
            gap = np.minimum(gap, np.hypot(X - x, Y - y) - max(rx, ry))
    return combine(body_slope(height), label == T.SAND, gap, rates)


# The costmap travels between nodes as a standard OccupancyGrid, one small integer per
# cell: -1 unknown, 0..90 = cost 1..COST_TOP, 100 = forbidden.
COST_TOP = 10.0
UNKNOWN_COST = 2.5         # unseen ground: worth crossing, but known good ground is better


def encode(cost, known=None):
    level = np.clip((np.where(np.isfinite(cost), cost, 1) - 1) / (COST_TOP - 1), 0, 1)
    grid = np.round(90 * level).astype(np.int8)
    if known is not None:
        grid[~known] = -1
    grid[~np.isfinite(cost)] = 100
    return grid


def decode(grid):
    cost = 1 + np.asarray(grid, float) / 90 * (COST_TOP - 1)
    cost[grid == -1] = UNKNOWN_COST
    cost[grid == 100] = np.inf
    return cost


def to_cell(x, y):
    return int(round((y - T.Y_MIN) / T.CELL)), int(round((x - T.X_MIN) / T.CELL))


def to_world(cells):
    """[(row, col), ...] -> array of [x, y]."""
    rc = np.asarray(cells, float).reshape(-1, 2)
    return np.column_stack([T.X_MIN + rc[:, 1] * T.CELL, T.Y_MIN + rc[:, 0] * T.CELL])
