from math import cos, pi, sin

import numpy as np
import pytest

from mars_rover.drive import STEERED, WHEELS, Drive, body_motion, targets


def test_straight_and_spin():
    assert all(t == (0.0, 0.3) for t in targets(0.3, 0).values())
    t = targets(0, 0.5)                       # on the spot: left side back, right side forward
    assert t["left_mid"][1] < 0 < t["right_mid"][1]
    assert t["left_front"][0] == pytest.approx(-t["right_front"][0])


@pytest.mark.parametrize("v,w", [(0.5, 0.2), (0.3, -0.4), (0, 0.5), (-0.2, 0.1), (0.24, 0.24)])
def test_wheels_roll_without_dragging(v, w):
    """No wheel may be asked to move sideways relative to its own heading."""
    for n, (angle, speed) in targets(v, w).items():
        x, y = WHEELS[n]
        real = np.array([v - w * y, w * x])
        assert real @ [-sin(angle), cos(angle)] == pytest.approx(0, abs=1e-9)
        assert real @ [cos(angle), sin(angle)] == pytest.approx(speed)
        assert abs(angle) <= pi / 2
    t = targets(v, w)
    assert body_motion({n: t[n][0] for n in STEERED}, {n: t[n][1] for n in WHEELS}) == pytest.approx([v, w])


def test_steers_first_then_rolls():
    d, steer, rolled_at = Drive(), {n: 0.0 for n in STEERED}, None
    for k in range(200):
        spin, rate = d.step(0, 0.5, steer, 0.02)
        steer = {n: steer[n] + rate[n] * 0.02 for n in STEERED}
        if rolled_at is None and abs(spin["left_mid"]) > 0.01:
            rolled_at = steer["left_front"]
    assert abs(rolled_at) > 0.2                                   # not while still straight
    assert spin["right_mid"] * 0.15 == pytest.approx(0.5 * 0.42, rel=0.02)
    for _ in range(200):
        spin, rate = d.step(0, 0, steer, 0.02)
    assert all(s == 0 for s in spin.values())
