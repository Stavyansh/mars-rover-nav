"""Gyro and accelerometer: which way am I turned? No ROS here.

The gyro measures turning. Adding it up gives the attitude, but small errors add up too.
The accelerometer feels which way is down: noisy at every instant, right on average. Together
they give a tilt that never drifts. Heading (yaw) still drifts: gravity says nothing about it.
"""
import numpy as np

from . import se3

GYRO_NOISE, GYRO_BIAS = np.radians(0.1), np.radians(0.05)     # rad/s per reading, rad/s constant
ACC_NOISE, ACC_BIAS = 0.02, 0.02                              # m/s^2


class NoisyImu:
    """Makes the simulator's perfect IMU behave like a cheap one."""
    def __init__(self, rng):
        self.rng = rng
        self.gyro_bias, self.acc_bias = rng.normal(0, GYRO_BIAS, 3), rng.normal(0, ACC_BIAS, 3)

    def __call__(self, gyro, acc):
        return (gyro + self.gyro_bias + self.rng.normal(0, GYRO_NOISE, 3),
                acc + self.acc_bias + self.rng.normal(0, ACC_NOISE, 3))


class Attitude:
    """Complementary filter. R turns body directions into map directions."""
    PULL = 0.05                        # 1/s, how fast the tilt leans towards the accelerometer
    REST = 3.0                         # s standing still before the start, to measure the gyro's bias

    def __init__(self, yaw=0.0):
        self.yaw0, self.R, self.bias, self.t = yaw, None, np.zeros(3), None
        self.start, self.gyros, self.accs = None, [], []

    @property
    def ready(self):
        return self.R is not None

    def add(self, t, gyro, acc):
        if not self.ready:
            self.start = t if self.start is None else self.start
            self.gyros.append(gyro), self.accs.append(acc)
            # Really still? Rocking on the springs would be mistaken for a gyro error.
            moving = len(self.gyros) >= 50 and (np.std(self.gyros[-50:], axis=0) > 2.5 * GYRO_NOISE).any()
            if moving:
                self.start, self.gyros, self.accs = t, [], []
            elif t - self.start >= self.REST:
                self.bias = np.mean(self.gyros, axis=0)
                up = np.mean(self.accs, axis=0)
                self.g = np.linalg.norm(up)
                up /= self.g
                c, s = np.cos(self.yaw0), np.sin(self.yaw0)
                x = np.array([1.0, 0, 0]) - up[0] * up             # body x, made level
                x /= np.linalg.norm(x)
                self.R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([x, np.cross(up, x), up])
                self.gyros = self.accs = None
            self.t = t
            return
        dt, self.t = t - self.t, t
        if not 0 < dt < 0.5:
            return
        w = gyro - self.bias
        size = np.linalg.norm(acc)
        if abs(size - self.g) < 0.15 * self.g:                     # not while bumping over something
            w = w + self.PULL * np.cross(acc / size, self.R[2])
        self.R = self.R @ se3.exp(w * dt)
