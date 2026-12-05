from itertools import permutations

import numpy as np
import pytest

from mars_mission import energy, mission as M
from mars_world import terrain as T


def brute(first, between, values, budget):
    best = (0, 0.0)
    for k in range(1, len(values) + 1):
        for p in permutations(range(len(values)), k):
            e = first[p[0]] + sum(between[a, b] for a, b in zip(p, p[1:]))
            if e <= budget:
                best = max(best, (sum(values[j] for j in p), -e))
    return best


@pytest.mark.parametrize("seed", range(25))
def test_best_tour_matches_trying_everything(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 7))
    p = rng.uniform(0, 10, (n + 1, 2))
    d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1)) * rng.uniform(0.8, 1.2, (n + 1, n + 1)) + 1
    if seed % 4 == 0:
        d[:, rng.integers(1, n + 1)] = np.inf              # one target cannot be reached
    first, between, values = d[0, 1:], d[1:, 1:], [int(v) for v in rng.integers(1, 10, n)]
    budget = rng.uniform(5, 40)
    order, value, e = M.best_tour(first, between, values, budget)
    want = brute(first, between, values, budget)
    assert (value, e) == pytest.approx((want[0], -want[1]))
    assert len(set(order)) == len(order) and value == sum(values[j] for j in order)
    for other in (M.nearest_first, M.best_ratio):
        o, v, spent = other(first, between, values, budget)
        assert v <= value and spent <= budget


def flat(kind=T.SOIL):
    return np.ones((T.N, T.N)), np.zeros((T.N, T.N)), np.full((T.N, T.N), kind)


def test_energy_by_hand():
    m = M.EnergyMap(*flat(), (0, 2, 0))
    ten_metres = m.table([(100, 100)], [(100, 140)])[0, 0]
    assert ten_metres == pytest.approx(10 * (0.10 * 46 * 3.71 / 0.5 + 20 / energy.SPEED) * 0.96)


def test_uphill_sand_and_slip_cost_more():
    cost, z, k = flat(T.SAND)
    z = np.tile(np.arange(T.N) * T.CELL * 0.15, (T.N, 1))             # rises to the east
    up, down = (M.EnergyMap(cost, z, k, (0, 2, 0)).table([a], [b])[0, 0]
                for a, b in (((100, 100), (100, 140)), ((100, 140), (100, 100))))
    slippery = M.EnergyMap(cost, z, k, (0, 4, 0)).table([(100, 100)], [(100, 140)])[0, 0]
    assert slippery > 1.4 * up > 1.4 * 2 * down


def test_walls_and_unseen_ground():
    cost, z, k = flat()
    cost[:, 120] = np.inf
    assert np.isinf(M.EnergyMap(cost, z, k, (0, 2, 0)).table([(100, 100)], [(100, 140)])[0, 0])
    cost, z, k = flat()
    seen = M.EnergyMap(cost, z, k, (0, 2, 0)).table([(100, 100)], [(100, 140)])[0, 0]
    z[:, 110:], k[:, 110:] = np.nan, -1
    assert M.EnergyMap(cost, z, k, (0, 2, 0)).table([(100, 100)], [(100, 140)])[0, 0] > 1.2 * seen


def test_decide_skips_what_it_cannot_afford():
    m = M.EnergyMap(*flat(), (0, 2, 0))
    targets = [((100, 120), 3), ((100, 250), 9)]
    assert M.decide(m, (100, 100), targets, 4000, 0)[0] == [0]
    assert sorted(M.decide(m, (100, 100), targets, 40000, 0)[0]) == [0, 1]
    assert M.decide(m, (100, 100), targets, 1000, 0)[0] == []


def test_targets_are_spread_and_safe():
    t = T.generate(7)
    safe = t.label != T.SAND
    out = M.make_targets(t, safe, seed=3)
    assert len(out) == 8 and len({o.name for o in out}) == 8
    assert all(safe[round((o.y - T.Y_MIN) / T.CELL), round((o.x - T.X_MIN) / T.CELL)] for o in out)


def test_parking_spot_keeps_away_from_the_edge_of_safety():
    from mars_mission.mission import parking_spot
    from mars_world import terrain as T
    cost = np.ones((T.N, T.N))
    r, c = 100, 100
    x, y = T.X_MIN + c * T.CELL, T.Y_MIN + r * T.CELL
    assert parking_spot(cost, x, y) == (r, c)                       # good ground: right at the target
    cost[:, c] = 4.0                                                 # the edge of a rock's safety circle
    cost[:, c + 1:] = np.inf
    spot = parking_spot(cost, x, y)
    assert spot[1] < c and np.isfinite(cost[spot])
    assert parking_spot(cost, x, y, old=(r, c - 2)) == (r, c - 2)    # nearly as good: do not dither
    assert parking_spot(cost, x, y, old=(r, c + 1)) == spot          # now forbidden: move
    assert parking_spot(np.full_like(cost, np.inf), x, y) is None


def test_mission_tells_blocked_from_too_expensive():
    from mars_mission.mission import EnergyMap, Mission, Target
    from mars_world import terrain as T
    cost, z, kind = np.ones((T.N, T.N)), np.zeros((T.N, T.N)), np.zeros((T.N, T.N), int)
    t = Target("A", T.X_MIN + 200 * T.CELL, T.Y_MIN + 100 * T.CELL, 5)
    m = Mission([t], 100.0)
    assert m.think(EnergyMap(cost, z, kind, (0.1, 2.0, 0.1)), (100, 50), 100.0) is None and not m.blocked
    wall = cost.copy()
    wall[:, 120] = np.inf
    m = Mission([t], 15000.0)
    assert m.think(EnergyMap(wall, z, kind, (0.1, 2.0, 0.1)), (100, 50), 15000.0) is None and m.blocked
    assert m.think(EnergyMap(cost, z, kind, (0.1, 2.0, 0.1)), (100, 50), 15000.0) is t
