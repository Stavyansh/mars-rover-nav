"""Steering geometry of a six-wheel rover with four steered corners. No ROS here.

When a rigid body moves with forward speed v and turn rate w, the point (x, y) on it moves
with velocity (v - w*y, w*x). Each wheel must roll exactly that way, or it drags sideways.
So every corner wheel turns to face its own direction and spins at its own speed.
"""
from math import atan2, cos, hypot, pi, sin

import numpy as np

WHEEL_R = 0.15
Y = 0.42
WHEELS = {"left_front": (0.5, Y), "left_mid": (0.0, Y), "left_rear": (-0.5, Y),
          "right_front": (0.5, -Y), "right_mid": (0.0, -Y), "right_rear": (-0.5, -Y)}
STEERED = [n for n in WHEELS if "mid" not in n]
MAX_STEER = 1.4            # rad, the joint limit


def targets(v, w):
    """{wheel: (steering angle, rolling speed in m/s)}"""
    out = {}
    for n, (x, y) in WHEELS.items():
        vx, vy = v - w * y, w * x
        angle, speed = (0.0, vx) if n not in STEERED else (atan2(vy, vx), hypot(vx, vy))
        # Pointing backwards and rolling forwards is the same as the reverse: keep within 90 deg.
        if abs(angle) > pi / 2:
            angle, speed = angle - pi * np.sign(angle), -speed
        if abs(angle) > MAX_STEER:
            angle = MAX_STEER * np.sign(angle)
        out[n] = (float(angle), float(speed))
    return out


def body_motion(steer, speed):
    """Best guess of (v, w) from what the wheels are doing: least squares over six wheels.
    A wheel at angle s measures only motion along its own heading."""
    A, b = [], []
    for n, (x, y) in WHEELS.items():
        s = steer.get(n, 0.0)
        A.append((cos(s), x * sin(s) - y * cos(s)))
        b.append(speed[n])
    return np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]


class Drive:
    """Limits acceleration and waits for the wheels to point the right way before rolling."""
    ACC_V, ACC_W, MAX_V, MAX_W = 0.5, 1.0, 0.6, 0.8
    STEER_RATE = 1.5           # rad/s

    def __init__(self):
        self.v = self.w = 0.0
        self.hold = {n: 0.0 for n in STEERED}

    def step(self, v, w, steer, dt):
        """Wanted motion and measured steering angles in.
        ({wheel: spin rad/s}, {corner: steering rate rad/s}) out."""
        v, w = np.clip(v, -self.MAX_V, self.MAX_V), np.clip(w, -self.MAX_W, self.MAX_W)
        self.v += float(np.clip(v - self.v, -self.ACC_V * dt, self.ACC_V * dt))
        self.w += float(np.clip(w - self.w, -self.ACC_W * dt, self.ACC_W * dt))
        moving = abs(self.v) > 0.01 or abs(self.w) > 0.01
        want = targets(self.v, self.w)
        if moving:
            self.hold = {n: want[n][0] for n in STEERED}     # when stopped, keep the last angles
        error = {n: self.hold[n] - steer[n] for n in STEERED}
        # 1 when aligned, falling to 0 at 35 degrees off: rolling misaligned wheels drags them.
        worst = max(abs(e) for e in error.values())
        go = max(0.0, 1 - worst / 0.6) if moving else 0.0
        spin = {n: go * want[n][1] / WHEEL_R for n in WHEELS}
        rate = {n: float(np.clip(6 * e, -self.STEER_RATE, self.STEER_RATE)) for n, e in error.items()}
        return spin, rate
