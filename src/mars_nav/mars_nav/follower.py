"""Path following by pure pursuit. No ROS in this file.

Look at a point a little way ahead on the route and steer along the circular arc
that passes through it. Repeat 20 times a second. Errors fix themselves, because each
new arc starts from where the rover really is.
"""
from dataclasses import dataclass
from math import atan2, hypot, pi, sin

import numpy as np

STEP = 0.1                 # spacing of route points after resampling, metres


def wrap(a):
    return (a + pi) % (2 * pi) - pi


@dataclass
class Limits:
    speed: float = 0.5         # m/s (DiffDrive allows 0.6)
    turn: float = 0.5          # rad/s
    lookahead: float = 0.8     # m. Short = accurate but twitchy; long = smooth but cuts corners
    arrive: float = 0.25       # m from the goal that counts as arrived


class Follower:
    def __init__(self, waypoints, limits=None):
        p = np.asarray(waypoints, float)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        p = p[np.concatenate([[True], seg > 1e-6])]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        self.s = np.linspace(0, s[-1], max(int(np.ceil(s[-1] / STEP)), 1) + 1)
        self.path = np.column_stack([np.interp(self.s, s, p[:, k]) for k in (0, 1)])
        self.lim = limits or Limits()
        self.i = 0                 # how far along the route we are
        self.turning = False
        self.off_route = 0.0       # sideways error, metres
        self.drift, self.mark = 0.0, None      # angle between where it points and where it goes

    def feel_drift(self, x, y, yaw):
        """On a side slope the rover slides downhill while driving. Compare the direction it
        moved with the direction it pointed, every 15 cm, and average."""
        if self.mark is None or self.turning:
            self.mark = (x, y, yaw)
            return
        x0, y0, yaw0 = self.mark
        if hypot(x - x0, y - y0) < 0.15:
            return
        new = wrap(atan2(y - y0, x - x0) - yaw0 - wrap(yaw - yaw0) / 2)
        self.drift += 0.4 * (float(np.clip(new, -0.7, 0.7)) - self.drift)
        self.mark = (x, y, yaw)

    def step(self, x, y, yaw):
        """Pose in, (forward speed, turn rate, arrived) out."""
        lim = self.lim
        self.feel_drift(x, y, yaw)
        # Progress only moves forward, and only nearby, so a route that passes close
        # to itself cannot make us jump to the wrong part of it.
        end = self.i + int(1.5 / STEP)
        d = np.hypot(*(self.path[self.i:end + 1] - (x, y)).T)
        self.i += int(d.argmin())
        self.off_route = float(d.min())

        left = self.s[-1] - self.s[self.i]
        to_goal = hypot(*(self.path[-1] - (x, y)))
        if to_goal < lim.arrive and left < 1.0:
            return 0.0, 0.0, True

        ahead = min(np.searchsorted(self.s, self.s[self.i] + lim.lookahead), len(self.s) - 1)
        tx, ty = self.path[ahead] - (x, y)
        angle = wrap(atan2(ty, tx) - yaw - self.drift)

        # Badly misaligned: stop and turn on the spot. The two thresholds differ so it
        # does not flicker between modes.
        self.turning = abs(angle) > (0.15 if self.turning else 0.8)
        if self.turning:
            w = float(np.clip(1.5 * angle, -lim.turn, lim.turn))
            return 0.0, w, False

        curvature = 2 * sin(angle) / max(hypot(tx, ty), 0.2)      # 1 / arc radius
        v = lim.speed / (1 + 1.0 * abs(curvature))                # slow down in bends
        v = min(v, 0.1 + 0.8 * to_goal)                           # and near the goal
        if abs(v * curvature) > lim.turn:
            v = lim.turn / abs(curvature)
        return float(v), float(v * curvature), False


class StuckDetector:
    """True when the rover has been told to move for `patience` seconds and has not."""

    def __init__(self, patience=8.0):
        self.patience, self.ref = patience, None

    def update(self, now, x, y, yaw):
        if (self.ref is None or hypot(x - self.ref[1], y - self.ref[2]) > 0.15
                or abs(wrap(yaw - self.ref[3])) > 0.15):
            self.ref = (now, x, y, yaw)
        return now - self.ref[0] > self.patience
