from math import cos, pi, sin

import numpy as np
import pytest

from mars_nav.follower import Follower, StuckDetector


def simulate(path, pose, seconds=300, dt=0.05, turn_gain=1.0, drift=0.0):
    """Ideal rover with DiffDrive's acceleration limits; optional model errors."""
    f, (x, y, yaw) = Follower(path), pose
    v = w = 0.0
    log = []
    for _ in range(int(seconds / dt)):
        cv, cw, done = f.step(x, y, yaw)
        if done:
            return np.array(log), True
        v += np.clip(cv - v, -0.5 * dt, 0.5 * dt)
        w += np.clip(cw - w, -1.0 * dt, 1.0 * dt)
        yaw += (w * turn_gain + drift) * dt
        x, y = x + v * cos(yaw) * dt, y + v * sin(yaw) * dt
        log.append((x, y, f.off_route, v))
    return np.array(log), False


ZIGZAG = [(0, 0), (6, 0), (9, 4), (9, 10), (4, 12)]


@pytest.mark.parametrize("yaw", [0, pi / 2, pi, -2])
def test_arrives_whatever_the_starting_direction(yaw):
    log, done = simulate(ZIGZAG, (0, 0, yaw))
    assert done and np.hypot(*(log[-1, :2] - ZIGZAG[-1])) < 0.3
    assert log[:, 2].max() < 0.3


def test_feedback_beats_a_wrong_model():
    """Turns 25% less than told, and pulls to one side: still follows the route."""
    log, done = simulate(ZIGZAG, (0, 0, 0), turn_gain=0.75, drift=0.03)
    assert done and log[:, 2].max() < 0.35


def test_hairpin_and_goal_near_route():
    path = [(0, 0), (8, 0), (8, 1.2), (0, 1.2)]
    log, done = simulate(path, (0, 0, 0))
    assert done and log[:, 0].max() > 7.5            # did not skip the far end


def test_single_point_and_tiny_route():
    assert Follower([(1, 1)]).step(1, 1, 0)[2]
    assert Follower([(0, 0), (0.1, 0)]).step(0, 0, 0)[2]


def test_stuck_detector():
    s = StuckDetector(patience=5)
    assert not any(s.update(t, 0.1 * t, 0, 0) for t in range(20))      # crawling is fine
    s = StuckDetector(patience=5)
    assert [s.update(t, 0, 0, 0) for t in range(8)] == [False] * 6 + [True] * 2
