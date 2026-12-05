import numpy as np
import pytest

from mars_nav import costmap
from mars_nav.follower import Follower
from mars_nav.replanner import Replanner
from mars_nav.slip import GroundBelief, SlipMeter, TrapDetector
from mars_world import terrain as T


def drive(meter, slip, climb, n=200, step=0.01, noise=0.0, turn=0.0):
    """Roll the wheels n * step metres up a slope and collect the measurements."""
    rng, out, pos, yaw = np.random.default_rng(0), [], np.zeros(3), 0.3
    for _ in range(n):
        yaw += turn * step
        f = np.array([np.cos(yaw) * np.sqrt(1 - climb**2), np.sin(yaw) * np.sqrt(1 - climb**2), climb])
        pos = pos + f * step * (1 - slip)
        m = meter.add(*(pos + rng.normal(0, noise, 3)), yaw, climb, step)
        out += [m] if m else []
    return out


@pytest.mark.parametrize("slip,climb", [(0, 0), (0.4, 0.2), (1, 0.25), (-0.3, -0.15)])
def test_meter_is_exact_without_noise(slip, climb):
    got = drive(SlipMeter(), slip, climb)
    assert len(got) >= 3
    assert np.allclose(got, [(slip, climb)] * len(got), atol=1e-6)


def test_meter_with_position_noise_and_sharp_turns():
    got = np.array(drive(SlipMeter(), 0.3, 0.1, n=5000, noise=0.01))
    assert got[:, 0].mean() == pytest.approx(0.3, abs=0.01) and got[:, 0].std() < 0.05
    assert not drive(SlipMeter(), 0.0, 0.0, turn=1.0)


@pytest.mark.parametrize("rate", [0.5, 2.0, 4.0])
def test_belief_finds_the_true_rate(rate):
    rng, b = np.random.default_rng(1), GroundBelief()
    for climb in rng.uniform(-0.15, 0.2, 40):
        b.update(T.SAND, rate * climb + rng.normal(0, 0.05), climb)
    assert b.mean[T.SAND] == pytest.approx(rate, abs=0.35)
    assert b.std[T.SAND] < 0.3
    assert b.mean[T.SOIL] == 0.1                      # sand teaches nothing about soil


def test_flat_ground_teaches_nothing():
    b = GroundBelief()
    for _ in range(50):
        b.update(T.SAND, 0.0, 0.0)
    assert b.mean[T.SAND] == 2.0 and b.std[T.SAND] >= 1.5


def test_more_slippery_sand_closes_steeper_sand_only():
    slope = np.full((T.N, T.N), 10.0)
    sand = np.zeros((T.N, T.N), bool)
    sand[:, 130:] = True
    far = np.full((T.N, T.N), np.inf)
    good = costmap.combine(slope, sand, far, (0, 1.0, 0)).cost
    bad = costmap.combine(slope, sand, far, (0, 4.5, 0)).cost
    assert np.isfinite(good[100, 200]) and np.isinf(bad[100, 200])
    assert good[100, 50] == bad[100, 50]


def test_backs_out_along_its_own_tracks():
    r = Replanner()
    r.set_map(np.ones((T.N, T.N)))
    r.set_goal((100, 60))
    for c in range(100, 121):                         # drove east...
        r.seen((100, c))
    cost = np.ones((T.N, T.N))
    cost[80:121, 108:140] = np.inf                    # ...and this turns out to be a trap
    r.set_map(cost)
    status, route = r.step((100, 120))
    assert status == "new" and route[0] == (100, 120) and route[-1] == (100, 60)
    assert all(abs(p[0] - 100) <= 1 for p in route if p[1] >= 108)
    assert r.step((100, 115))[0] == "keep"            # still backing out: same route
    assert r.step((100, 100))[0] in ("keep", "new")


def test_a_ridge_does_not_spoil_the_belief_but_marks_a_trap():
    b, trap = GroundBelief(), TrapDetector()
    for _ in range(20):
        b.update(T.SAND, 0.97, -0.03)
    assert b.mean[T.SAND] == 2.0
    assert trap.add(0.97, 0, 0, 0) is None
    assert trap.add(0.3, 0, 0, 0) is None                  # got moving again
    assert trap.add(0.97, 0, 0, 0) is None
    assert trap.add(0.95, 1.0, 2.0, np.pi / 2) == pytest.approx((1.0, 2.8))


def test_route_starts_at_the_rover_even_on_unsafe_ground():
    r = Replanner()
    cost = np.ones((T.N, T.N))
    cost[95:106, 98:104] = np.inf
    r.set_map(cost)
    r.set_goal((100, 160))
    status, route = r.step((100, 101))
    assert status == "new" and route[0] == (100, 101)
    assert r.step((100, 101))[0] == "keep"
    r.drop_route()
    assert r.step((100, 101))[0] == "new"                  # the follower let go of it


def test_finishes_when_the_goal_is_right_there():
    """Standing on a cell the map calls unsafe, 50 cm from the goal."""
    r = Replanner()
    cost = np.ones((T.N, T.N))
    cost[95:106, 95:100] = np.inf
    r.set_map(cost)
    r.set_goal((100, 101))
    assert r.step((100, 99)) == ("new", [(100, 99), (100, 101)])
    assert r.step((100, 99))[0] == "keep"


def test_follower_steers_against_sideways_sliding():
    """Driving east while the hill pushes the rover 20 degrees to the south."""
    f, x, y, yaw, far = Follower([(0, 0), (20, 0)]), 0.0, 0.0, 0.0, 0.0
    for k in range(1000):
        v, w, done = f.step(x, y, yaw)
        yaw += w * 0.05
        x, y = x + v * np.cos(yaw - 0.35) * 0.05, y + v * np.sin(yaw - 0.35) * 0.05
        far = max(far, abs(y)) if k > 200 else far
        if done:
            break
    assert done and far < 0.08


def test_downhill_readings_teach_nothing_and_the_map_never_gets_bolder():
    """World 4203: 13% slip on an 11 degree descent once turned sand into 'not slippery'."""
    b = GroundBelief()
    for _ in range(20):
        b.update(T.SAND, 0.13, -0.19)
    assert b.mean[T.SAND] == 2.0
    for _ in range(40):
        b.update(T.SAND, 0.05, 0.15)                       # really grippy sand
    assert b.mean[T.SAND] < 0.6 and b.cautious[T.SAND] == 2.0
    b = GroundBelief()
    for _ in range(40):
        b.update(T.SAND, 0.60, 0.15)                       # really slippery sand
    assert b.cautious[T.SAND] > 3.0


def test_routes_keep_a_distance_from_steep_edges():
    slope = np.zeros((T.N, T.N))
    slope[:, 130:140] = 40.0
    cm = costmap.combine(slope, np.zeros_like(slope, bool), np.full_like(slope, np.inf))
    row = cm.cost[100, 110:130]
    assert np.isinf(row[-2]) and np.isfinite(row[-3]) and row[-3] > 2.0 and row[0] < 1.01
    assert (np.diff(row[np.isfinite(row)]) >= 0).all()
