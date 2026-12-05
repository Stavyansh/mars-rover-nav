import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from mars_nav import astar, costmap
from mars_world import terrain as T


def world(seed=7):
    t = T.generate(seed)
    rocks = np.array([[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])
    return t, rocks, costmap.build(t.height, t.label, rocks)


def scipy_optimum(cost, start, goal):
    """Independent answer from a library, using the same movement rules."""
    n = cost.shape[1]
    I, J, W = [], [], []
    for r in range(cost.shape[0]):
        for c in range(n):
            for dr, dc, d in astar.MOVES:
                a, b = r + dr, c + dc
                if not (0 <= a < cost.shape[0] and 0 <= b < n):
                    continue
                if np.isfinite([cost[r, c], cost[a, b], cost[r, b], cost[a, c]]).all():
                    I.append(r * n + c)
                    J.append(a * n + b)
                    W.append(d * (cost[r, c] + cost[a, b]) / 2)
    g = coo_matrix((W, (I, J)), shape=(cost.size, cost.size)).tocsr()
    return dijkstra(g, indices=start[0] * n + start[1])[goal[0] * n + goal[1]]


@pytest.mark.parametrize("seed", range(12))
def test_astar_is_optimal(seed):
    rng = np.random.default_rng(seed)
    cost = rng.uniform(1, 6, (25, 30))
    cost[rng.random(cost.shape) < 0.25] = np.inf
    start, goal = (1, 1), (23, 28)
    cost[start] = cost[goal] = 1.0
    best = scipy_optimum(cost, start, goal)
    got = astar.plan(cost, start, goal)
    assert got.cost == pytest.approx(best)          # inf == inf when unreachable
    assert got.cost == pytest.approx(astar.plan(cost, start, goal, use_heuristic=False).cost)


def test_walled_off_goal_has_no_path():
    cost = np.ones((20, 20))
    cost[10, :] = np.inf
    assert astar.plan(cost, (2, 2), (18, 18)).path == []


def test_goes_round_expensive_ground():
    cost = np.ones((21, 41))
    cost[3:18, 15:25] = 10
    path = astar.plan(cost, (10, 2), (10, 38)).path
    assert all(cost[p] == 1 for p in path)


def test_costmap_forbids_what_it_should():
    t, rocks, cm = world()
    for x, y, z, rx, ry, rz, _ in rocks:
        if z + rz - t.height_at(x, y)[0] > 0.12:
            assert not cm.safe(costmap.to_cell(x, y))
    assert cm.safe(costmap.to_cell(*T.START))
    free = np.isfinite(cm.cost)
    assert cm.slope[free].max() <= costmap.MAX_SLOPE
    worst = np.sin(np.radians(cm.slope[free & (t.label == T.SAND)].max())) * costmap.SLIP_RATES[T.SAND]
    assert worst <= costmap.MAX_SLIP
    assert cm.cost.min() >= 1


def test_shortcut_stays_safe_and_no_worse():
    _, _, cm = world()
    start, goal = costmap.to_cell(*T.START), costmap.to_cell(20, 22)
    raw = astar.plan(cm.cost, start, goal).path
    short = astar.shortcut(cm.cost, raw)

    def total(p):
        return sum(astar.line_cost(cm.cost, a, b) for a, b in zip(p, p[1:]))
    assert raw and short[0] == start and short[-1] == goal and len(short) < len(raw)
    assert np.isfinite(total(short)) and total(short) <= 1.011 * total(raw)


def test_cell_world_round_trip():
    x, y = costmap.to_world([(40, 200)])[0]
    assert costmap.to_cell(x, y) == (40, 200)


def test_costmap_survives_the_trip_through_a_ros_grid():
    _, _, cm = world()
    back = costmap.decode(costmap.encode(cm.cost))
    free = np.isfinite(cm.cost)
    assert (np.isfinite(back) == free).all()
    assert abs(back[free] - np.minimum(cm.cost[free], costmap.COST_TOP)).max() < 0.06


def test_slope_from_partly_known_heights():
    t, _, cm = world()
    known = np.random.default_rng(0).random(t.height.shape) < 0.7
    s = costmap.body_slope(t.height, known)
    err = abs(s - cm.slope)[10:-10, 10:-10]
    assert np.nanmax(err) < 4 and np.nanpercentile(err, 99) < 1.5 and not np.isnan(err).any()
    known[:, :100] = False
    assert np.isnan(costmap.body_slope(t.height, known)[:, :80]).all()
