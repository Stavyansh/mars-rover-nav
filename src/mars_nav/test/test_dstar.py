import numpy as np
import pytest

from mars_nav import astar
from mars_nav.dstar import DStarLite


def path_cost(cost, path):
    return sum(np.hypot(a[0] - b[0], a[1] - b[1]) * (cost[a] + cost[b]) / 2 for a, b in zip(path, path[1:]))


def same_as_astar(d, cost, start, goal):
    got, want = d.plan(), astar.plan(cost, start, goal)
    assert got.cost == pytest.approx(want.cost)
    if want.path:
        assert got.path[0] == start and got.path[-1] == goal
        assert path_cost(cost, got.path) == pytest.approx(want.cost)
    else:
        assert got.path == []
    return got, want


@pytest.mark.parametrize("seed", range(60))
def test_always_matches_astar_while_moving_and_changing(seed):
    rng = np.random.default_rng(seed)
    quantised = seed % 2
    cost = rng.uniform(1, 6, (24, 28))
    if quantised:
        cost = np.round(cost)                      # many exact ties
    cost[rng.random(cost.shape) < 0.2] = np.inf
    start, goal = (1, 1), (22, 26)
    cost[start] = cost[goal] = 1
    d = DStarLite(cost, start, goal)
    for _ in range(25):
        got, _ = same_as_astar(d, cost, start, goal)
        if len(got.path) > 3:                      # drive a little
            start = got.path[rng.integers(1, 3)]
        cost = cost.copy()                         # then change the map: better and worse
        for _ in range(rng.integers(0, 12)):
            r, c = rng.integers(24), rng.integers(28)
            cost[r, c] = np.inf if rng.random() < 0.4 else rng.integers(1, 7)
        cost[start] = cost[goal] = 1
        d.move_to(start)
        d.update(cost)


def test_small_change_costs_less_than_the_first_search():
    cost = np.random.default_rng(0).uniform(1, 4, (80, 80))
    cost[5, 5] = cost[70, 70] = 1
    d = DStarLite(cost, (5, 5), (70, 70))
    first = d.plan().expanded
    cost = cost.copy()
    cost[14, 10:18] = np.inf
    d.update(cost)
    assert same_as_astar(d, cost, (5, 5), (70, 70))[0].expanded < first / 3


def test_start_anywhere_after_goal_unreachable():
    cost = np.ones((20, 20))
    cost[10] = np.inf
    d = DStarLite(cost, (2, 2), (18, 18))
    assert d.plan().path == []
    cost = cost.copy()
    cost[10, 5] = 1
    d.update(cost)
    same_as_astar(d, cost, (2, 2), (18, 18))
