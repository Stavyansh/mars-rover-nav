"""Builds a map from what the camera sees. No ROS in this file.

Every labelled pixel with a depth becomes a 3D point, falls into a 25 cm cell, and votes.
One frame is noisy; many votes from many frames are not.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

from mars_nav import costmap
from mars_world import terrain as T

from . import camera as C


def stereo_noise(depth, rng, k=0.0033):
    """Error of a real stereo camera grows with distance squared: 3 cm at 3 m, 21 cm at 8 m.
    k = quarter-pixel matching error / (focal length * 0.2 m between the lenses)."""
    return depth + rng.standard_normal(depth.shape) * k * depth**2


class TerrainMap:
    def __init__(self, max_range=8.0):
        self.max_range = max_range
        self.votes = np.zeros((4, T.N, T.N))        # soil, sand, bedrock, rock
        self.z_sum = np.zeros((T.N, T.N))           # ground height, weighted
        self.z_weight = np.zeros((T.N, T.N))
        self.traps = np.zeros((T.N, T.N), bool)     # felt by the wheels, invisible to the camera
        self.frames = 0

    def add(self, labels, depth, points):
        """labels, depth: [h, w]; points: [h, w, 3] in the map frame."""
        ok = np.isfinite(depth) & (depth > 0.3) & (depth < self.max_range) & (labels < C.SKY)
        # Pixels on the edge of something near belong half to the thing behind it.
        jump = np.zeros(depth.shape, bool)
        d = np.where(np.isfinite(depth), depth, 1e3)
        down, right = abs(np.diff(d, axis=0)) > 0.4, abs(np.diff(d, axis=1)) > 0.4
        jump[1:] |= down
        jump[:-1] |= down
        jump[:, 1:] |= right
        jump[:, :-1] |= right
        ok &= ~(jump & (labels == C.ROCK))
        p, lab, w = points[ok], labels[ok], 1 / depth[ok] ** 2
        col = np.round((p[:, 0] - T.X_MIN) / T.CELL).astype(int)
        row = np.round((p[:, 1] - T.Y_MIN) / T.CELL).astype(int)
        inside = (row >= 0) & (row < T.N) & (col >= 0) & (col < T.N)
        p, lab, w, cell = p[inside], lab[inside], w[inside], (row * T.N + col)[inside]
        n = T.N * T.N
        for k in range(4):
            m = lab == k
            self.votes[k] += np.bincount(cell[m], w[m], n).reshape(T.N, T.N)
        ground = lab != C.ROCK
        self.z_sum += np.bincount(cell[ground], w[ground] * p[ground, 2], n).reshape(T.N, T.N)
        self.z_weight += np.bincount(cell[ground], w[ground], n).reshape(T.N, T.N)
        self.frames += 1

    MIN_WEIGHT = 0.15          # about 10 pixels seen from 8 m
    ROCK_SHARE = 0.35          # below one half: missing a rock is worse than imagining one

    def known(self):
        return self.votes.sum(0) > self.MIN_WEIGHT

    def classes(self, rows=slice(None), cols=slice(None)):
        """Most voted ground type per cell; ROCK where enough votes say so."""
        votes = self.votes[:, rows, cols]
        total = votes.sum(0)
        out = votes[:3].argmax(0)
        out[votes[3] / np.maximum(total, 1e-9) > self.ROCK_SHARE] = C.ROCK
        return np.where(total > self.MIN_WEIGHT, out, C.IGNORE)

    def height(self):
        return np.where(self.z_weight > self.MIN_WEIGHT, self.z_sum / np.maximum(self.z_weight, 1e-9), np.nan)

    def costmap(self, rates=costmap.SLIP_RATES):
        """(Costmap, known). Same rules as for the true map, fed with estimates."""
        cls, z = self.classes(), self.height()
        slope = costmap.body_slope(np.nan_to_num(z), np.isfinite(z))
        rock = (cls == C.ROCK) | self.traps
        # Distance to the nearest rock cell, minus half a cell since the rock fills it.
        gap = distance_transform_edt(~rock) * T.CELL - T.CELL / 2 if rock.any() else np.full(rock.shape, np.inf)
        return costmap.combine(slope, cls == T.SAND, gap, rates), self.known() & np.isfinite(slope)
