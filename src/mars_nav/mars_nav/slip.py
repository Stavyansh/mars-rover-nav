"""Feeling how slippery the ground is. No ROS in this file.

slip = (distance the wheels rolled - distance really moved) / distance the wheels rolled
0 = perfect grip, 1 = wheels spin and the rover stays where it is, below 0 = sliding forward.
"""
from math import cos, sin

import numpy as np


class SlipMeter:
    """One slip measurement for every half metre the wheels roll."""
    ROLL = 0.5             # metres per measurement: long enough that position noise is small
    MAX_TURN = 0.35        # rad in that distance; sharper turns are not a fair test

    def __init__(self):
        self.reset()

    def reset(self):
        self.rolled, self.start, self.climbs = 0.0, None, []

    def add(self, x, y, z, yaw, climb, step):
        """Pose, climb = sin(nose-up angle), step = metres the wheels rolled since last time.
        Returns None, or (slip, mean climb) when half a metre is complete."""
        if self.start is None:
            self.start, self.rolled, self.climbs = (x, y, z, yaw), 0.0, []
            return None
        self.rolled += step
        self.climbs.append(climb)
        if abs(self.rolled) < self.ROLL:
            return None
        x0, y0, z0, yaw0 = self.start
        turned = (yaw - yaw0 + np.pi) % (2 * np.pi) - np.pi
        mid, c = yaw0 + turned / 2, float(np.mean(self.climbs))
        # Movement along the rover's own forward axis; sideways sliding is not counted here.
        flat = (x - x0) * cos(mid) + (y - y0) * sin(mid)
        forward = flat * np.sqrt(1 - c * c) + (z - z0) * c
        slip = 1 - forward / self.rolled
        self.start, self.rolled, self.climbs = (x, y, z, yaw), 0.0, []
        return (float(slip), c) if abs(turned) < self.MAX_TURN else None


class TrapDetector:
    """Wheels spinning, hardly moving, twice in a row: whatever is just ahead, do not push on.
    The tilt of the body cannot warn of it: one steep ridge in front of the wheels is enough."""
    SPIN, AHEAD = 0.8, 0.8

    def __init__(self):
        self.count = 0

    def add(self, slip, x, y, yaw):
        """Returns the (x, y) to stay away from, or None."""
        self.count = self.count + 1 if slip > self.SPIN else 0
        if self.count < 2:
            return None
        self.count = 0
        return x + self.AHEAD * cos(yaw), y + self.AHEAD * sin(yaw)


class GroundBelief:
    """What we believe about each ground type: slip = rate * climb, rate = mean +- std.

    Each measurement pulls the belief towards itself. How hard depends on who is more certain
    (a one-number Kalman filter). Flat driving teaches little, because there slip is near 0
    whatever the rate is: the formula gives those measurements almost no weight by itself.
    """
    NOISE = 0.10           # how far one measurement may be off (position noise, uneven ground)
    MIN_CLIMB = 0.05       # learn only when climbing 3 deg or more. Measured: on flat and downhill
                           # sand the wheels slip 0.2 to 0.4 more than the formula says, and going
                           # downhill that looks like "not slippery at all"
    DRIFT = 0.02           # the ground may change along the way, so never become fully certain

    def __init__(self, mean=(0.1, 2.0, 0.1), std=(0.3, 1.5, 0.3)):       # soil, sand, bedrock
        self.mean, self.var = np.array(mean, float), np.array(std, float) ** 2
        self.first = self.mean.copy()
        self.count = np.zeros(len(mean), int)

    def update(self, kind, slip, climb):
        """Returns how surprising it was: measured slip minus expected slip. A measurement that
        no believable rate explains has another cause (a ridge, a hidden stone), so it must not
        change what we believe about this ground everywhere."""
        surprise = slip - self.mean[kind] * climb
        if climb < self.MIN_CLIMB or abs(surprise) > 3 * np.sqrt(climb**2 * self.var[kind] + 0.15**2):
            return float(surprise)
        self.var[kind] += self.DRIFT**2
        gain = self.var[kind] * climb / (climb**2 * self.var[kind] + self.NOISE**2)
        self.mean[kind] = np.clip(self.mean[kind] + gain * surprise, 0.0, 10.0)
        self.var[kind] *= 1 - gain * climb
        self.count[kind] += 1
        return float(surprise)

    @property
    def cautious(self):
        """Rates for the map: feeling may close ground, never open it. Too careful costs a
        detour; too bold costs the rover."""
        return np.maximum(self.mean, self.first)

    @property
    def std(self):
        return np.sqrt(self.var)
