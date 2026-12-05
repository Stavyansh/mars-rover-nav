"""Where am I? Camera + IMU + wheels -> pose of the rover in the map. No ROS here.

Fast and always there:  DEAD RECKONING, wheel distance along the attitude from the IMU.
Slower and exact:       VISUAL ODOMETRY against the last keyframe, 5 times a second.
Now and then:           LOOP CLOSURE, seeing a place again that an old keyframe saw.
The pose graph holds the keyframes and is solved again after each loop closure.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from . import se3, vision
from .graph import Graph
from .inertial import Attitude


@dataclass
class Key:
    t: float
    frame: vision.Frame
    dead: np.ndarray                   # dead-reckoned pose at that moment
    travelled: float


def fuse(Za, Ca, Zb, Cb):
    """Two measurements of the same small motion -> one, each weighted by how sure it is."""
    E = se3.inv(Za) @ Zb
    Ia, Ib = np.linalg.inv(Ca), np.linalg.inv(Cb)
    C = np.linalg.inv(Ia + Ib)
    return se3.nudge(Za, C @ Ib @ np.r_[E[:3, 3], se3.log(E[:3, :3])]), C


class Slam:
    NEW_KEY_SHIFT, NEW_KEY_TURN, NEW_KEY_PAIRS = 0.6, 0.25, 100
    LOOP_GAP = 12.0                    # m driven since: anything closer is just the last few metres
    LOOP_NEED = 40                     # pairs that agree

    def __init__(self, start, K, X, use_vision=True, use_imu=True, use_loops=True):
        """start: first pose of the rover in the map. K: camera matrix. X: camera in the rover frame."""
        self.K, self.X, self.Xi = K, X, se3.inv(X)
        self.use_vision, self.use_imu, self.use_loops = use_vision, use_imu, use_loops
        self.att = Attitude(yaw=float(np.arctan2(start[1, 0], start[0, 0])))
        self.dead = start.copy()
        self.speed, self.travelled = 0.0, 0.0
        self.history = deque(maxlen=400)               # (t, dead, travelled), 4 s
        self.graph, self.keys = Graph(start), []
        self.rel, self.dead_at = np.eye(4), None       # newest frame: pose from the last keyframe
        self.lost, self.loops, self.refused = 0, [], []
        self.smooth_key = start.copy()                 # last keyframe, never corrected by a loop
        # Dead reckoning -> map, and -> a map that never jumps. Replaced in one go, so that a fast
        # thread can read them while the camera thread works on the next ones.
        self.fix = (np.eye(4), np.eye(4))

    # --- fast part

    def on_wheels(self, v):
        self.speed = v

    def on_imu(self, t, gyro, acc):
        before = self.att.t
        self.att.add(t, gyro, acc)
        if not self.att.ready:
            return
        dt = t - before
        if 0 < dt < 0.5:
            self.travelled += abs(self.speed) * dt
            self.dead = se3.make(self.att.R, self.dead[:3, 3] + self.att.R[:, 0] * self.speed * dt)
        self.history.append((t, self.dead, self.travelled))

    @property
    def pose(self):
        """Newest keyframe, then the camera's motion since, then dead reckoning since that image."""
        return self.fix[0] @ self.dead

    def settle(self):
        back = self.rel @ se3.inv(self.dead_at)
        self.fix = (self.graph.T[-1] @ back, self.smooth_key @ back)

    def dead_when(self, t):
        h = list(self.history)[::-1]
        for (t1, d1, s1), (t0, _, _) in zip(h, h[1:]):
            if t0 <= t <= t1 + 1e-9:
                return d1, s1
        return None

    # --- camera part

    def dead_motion(self, a, b, metres):
        """Relative motion from IMU and wheels, and how far it can be trusted."""
        slip = 0.02 + 0.5 * metres                      # wheels spin: the distance may be far too long
        turn = 0.0005 + 0.0005 * metres
        return se3.inv(a) @ b, np.diag([slip, 0.02 + 0.1 * metres, 0.02 + 0.1 * metres, turn, turn, turn])**2

    def on_frame(self, t, grey, depth):
        return self.on_seen(t, vision.look(grey, depth, self.K))

    def on_seen(self, t, seen):
        """Returns True when a new keyframe was made."""
        new = self.track(t, seen)
        if self.keys:
            self.settle()
        return new

    def track(self, t, seen):
        now = self.dead_when(t) if self.att.ready else None
        if now is None:
            return False
        dead, travelled = now
        if not self.keys:
            # The start pose is given, but its tilt on uneven ground is measured.
            self.graph.T[0] = self.smooth_key = se3.make(dead[:3, :3], self.graph.T[0][:3, 3])
            self.add_key(t, seen, dead, travelled)
            return True
        k = self.keys[-1]
        guess = self.rel @ se3.inv(self.dead_at) @ dead
        m = vision.motion(k.frame, seen, self.K, self.Xi @ guess @ self.X) if self.use_vision else None
        Zd, Cd = self.dead_motion(k.dead, dead, travelled - k.travelled)
        if m is None:
            self.lost += self.use_vision
            self.rel, cov = (guess if self.use_vision else Zd), Cd
        else:
            Z = self.X @ m.T @ self.Xi
            Ad = np.zeros((6, 6))                       # the same uncertainty, seen from the rover's middle
            R = self.X[:3, :3]
            Ad[:3, :3], Ad[3:, 3:], Ad[:3, 3:] = R, R, se3.skew(self.X[:3, 3]) @ R
            cov = 2 * Ad @ m.cov @ Ad.T + np.diag([1e-3] * 3 + [2e-4] * 3)**2
            if self.use_imu:
                Z, cov = fuse(Z, cov, Zd, Cd)
            self.rel = Z
        self.dead_at = dead
        few = m is None or m.inliers < self.NEW_KEY_PAIRS
        moved = np.linalg.norm(self.rel[:3, 3])
        turned = se3.angle(self.rel[:3, :3])
        if moved > self.NEW_KEY_SHIFT or turned > self.NEW_KEY_TURN or (few and (moved > 0.05 or turned > 0.02)):
            j = self.graph.add_pose(self.graph.T[-1] @ self.rel)
            self.smooth_key = self.smooth_key @ self.rel
            # Four times less sure: a leftover gyro error repeats in every step instead of averaging out.
            self.graph.add_between(j - 1, j, self.rel, 4 * cov)
            self.graph.add_up(j, dead[2, :3], 0.05)
            self.add_key(t, seen, dead, travelled)
            if self.use_loops:
                self.close_loop()
            return True
        return False

    def add_key(self, t, seen, dead, travelled):
        self.keys.append(Key(t, seen, dead, travelled))
        self.rel, self.dead_at = np.eye(4), dead

    def close_loop(self):
        j, now, T = len(self.keys) - 1, self.keys[-1], self.graph.T
        P = np.array([x[:3, 3] for x in T])
        look = np.array([x[:2, 0] for x in T])
        since = now.travelled - np.array([k.travelled for k in self.keys])
        gap = np.hypot(*(P[:, :2] - P[j, :2]).T)
        facing = (look @ look[j]) / np.linalg.norm(look, axis=1) / np.linalg.norm(look[j])
        near = (since > self.LOOP_GAP) & (gap < 1.0 + 0.02 * since) & (facing > 0.8)
        for i in np.flatnonzero(near)[np.argsort(gap[near])][:2]:
            m = vision.motion(self.keys[i].frame, now.frame, self.K, need=self.LOOP_NEED)
            if m is None:
                continue
            Z = self.X @ m.T @ self.Xi
            R, Ad = self.X[:3, :3], np.zeros((6, 6))
            Ad[:3, :3], Ad[3:, 3:], Ad[:3, 3:] = R, R, se3.skew(self.X[:3, 3]) @ R
            cov = 4 * Ad @ m.cov @ Ad.T + np.diag([0.01] * 3 + [0.002] * 3)**2
            ok, growth = self.graph.try_loop(int(i), j, Z, cov)
            (self.loops if ok else self.refused).append((int(i), j, m.inliers, growth, Z))
            if ok:
                return
