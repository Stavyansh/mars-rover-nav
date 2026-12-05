"""Which targets are worth the energy, and in what order? No ROS here.

This is the "orienteering problem": a travelling salesman who cannot afford to visit everyone.
With about ten targets it can be solved exactly.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from mars_nav import costmap
from mars_world import terrain as T

from . import energy


@dataclass
class Target:
    name: str
    x: float
    y: float
    value: float


class EnergyMap:
    """Energy to drive between places, along the routes the route planner would choose.

    Two different numbers: the ROUTE is the one with the lowest costmap cost (safety), then
    its ENERGY is added up metre by metre. Asking for the lowest-energy route instead would
    give a number for a route the rover is not going to drive.
    """
    def __init__(self, cost, height, kind, rates):
        """cost: inf = forbidden. height: nan = unseen. kind: 0..2, or -1 = unseen."""
        self.cost, self.height, self.kind, self.rates = cost, height, kind, rates
        ids = np.arange(T.N * T.N).reshape(T.N, T.N)
        rows, cols, w = [], [], []
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = (slice(0, T.N - dr), slice(max(0, -dc), T.N - max(0, dc)))
            b = (slice(dr, T.N), slice(max(0, dc), T.N + min(0, dc)))
            ok = np.isfinite(cost[a]) & np.isfinite(cost[b])
            rows.append(ids[a][ok])
            cols.append(ids[b][ok])
            w.append((cost[a][ok] + cost[b][ok]) / 2 * np.hypot(dr, dc) * T.CELL)
        self.graph = csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(T.N**2, T.N**2))

    def route_energy(self, cells):
        """J along a list of neighbouring cells. Unseen ground counts as average soil with a
        surcharge, because surprises there are rarely pleasant."""
        if len(cells) < 2:
            return 0.0
        rc = np.asarray(cells)
        step = np.hypot(*np.diff(rc, axis=0).T) * T.CELL
        z, k = self.height[tuple(rc.T)], self.kind[tuple(rc.T)]
        seen = np.isfinite(z) & (k >= 0)
        # Climb over about a body length, not between neighbouring cells: that is mostly bumps.
        dist = np.concatenate([[0], np.cumsum(step)])
        climb = np.zeros(len(step))
        if seen.sum() > 1:
            zi = np.interp(dist, dist[seen], z[seen])
            lo, hi = np.maximum(dist[:-1] - 0.5, 0), np.minimum(dist[1:] + 0.5, dist[-1])
            climb = np.sin(np.arctan((np.interp(hi, dist, zi) - np.interp(lo, dist, zi)) / (hi - lo)))
        both = seen[1:] & seen[:-1]
        kind, climb = np.where(both, k[1:], T.SOIL), np.where(both, climb, 0)
        j = energy.per_metre(kind, climb, self.rates) * np.where(both, 1.0, 1.35)
        # Grid routes zigzag; after the planner straightens them they are about 4% shorter.
        return float((j * step).sum() * 0.96)

    def table(self, sources, goals):
        """J from every source cell to every goal cell; inf = no way."""
        out = np.full((len(sources), len(goals)), np.inf)
        src = [r * T.N + c for r, c in sources]
        dist, pred = dijkstra(self.graph, directed=False, indices=src, return_predecessors=True)
        for i in range(len(src)):
            for j, (r, c) in enumerate(goals):
                at, cells = r * T.N + c, []
                if not np.isfinite(dist[i, at]):
                    continue
                while at >= 0:
                    cells.append((at // T.N, at % T.N))
                    at = pred[i, at]
                out[i, j] = self.route_energy(cells[::-1])
        return out


def best_tour(first, between, values, budget):
    """Exact answer. first[j]: J from here to j, between[i, j]: J from i to j, both including
    the study at the arrival. Returns (order, value, J): most value, then least energy.

    best[S][j] = least energy to visit exactly the set S and end at j. If the cheapest way
    is too expensive, every way is; so nothing else needs remembering. 10 targets: 1024 sets.
    """
    n = len(values)
    best = np.full((1 << n, n), np.inf)
    came = np.full((1 << n, n), -1)
    for j in range(n):
        if first[j] <= budget:
            best[1 << j, j] = first[j]
    answer = (0.0, 0.0, 0, -1)                         # value, -energy, set, last
    worth = [sum(values[j] for j in range(n) if s >> j & 1) for s in range(1 << n)]
    for s in range(1, 1 << n):
        for j in range(n):
            e = best[s, j]
            if not np.isfinite(e):
                continue
            answer = max(answer, (worth[s], -e, s, j))
            for k in range(n):
                if not s >> k & 1 and e + between[j, k] <= min(budget, best[s | 1 << k, k]):
                    best[s | 1 << k, k], came[s | 1 << k, k] = e + between[j, k], j
    value, e, s, j = answer
    order = []
    while j >= 0:
        order.append(j)
        s, j = s & ~(1 << j), came[s, j]
    return order[::-1], value, -e


def nearest_first(first, between, values, budget):
    """The obvious rule to beat: always go to the closest target you can still afford."""
    return greedy(first, between, values, budget, lambda e, v: -e)


def best_ratio(first, between, values, budget):
    """A smarter simple rule: most value per joule."""
    return greedy(first, between, values, budget, lambda e, v: v / max(e, 1e-9))


def greedy(first, between, values, budget, score):
    order, row, spent = [], first, 0.0
    while True:
        can = [j for j in range(len(values)) if j not in order and spent + row[j] <= budget]
        if not can:
            return order, float(sum(values[j] for j in order)), spent
        j = max(can, key=lambda j: score(row[j], values[j]))
        spent += row[j]
        order.append(j)
        row = between[j]


CHOOSERS = {"best": best_tour, "nearest": nearest_first, "ratio": best_ratio}


def decide(emap, here, targets, battery, reserve, how="best"):
    """targets: [(cell, value)]. Returns (order, value, J needed, J to each target from here)."""
    if not targets:
        return [], 0.0, 0.0, np.array([])
    cells, values = [c for c, _ in targets], [v for _, v in targets]
    J = emap.table([here] + cells, cells) + energy.SCIENCE
    order, value, need = CHOOSERS[how](J[0], J[1:], values, battery - reserve)
    return order, value, need, J[0]


def make_targets(terrain, safe, n=8, seed=0):
    """A made-up wish list. Bedrock is worth more: layered rock records old water."""
    rng, out = np.random.default_rng(seed + 500), []
    spots = np.argwhere(safe)
    while len(out) < n:
        r, c = spots[rng.integers(len(spots))]
        x, y = T.X_MIN + c * T.CELL, T.Y_MIN + r * T.CELL
        if np.hypot(x - T.START[0], y - T.START[1]) < 8 or any(np.hypot(x - t.x, y - t.y) < 6 for t in out):
            continue
        value = int(rng.integers(1, 7)) + (4 if terrain.label[r, c] == T.BEDROCK else 0)
        out.append(Target("ABCDEFGHIJ"[len(out)], float(x), float(y), value))
    return out


def open_cell(cost, x, y, reach=1.0):
    """The cell at x, y, or the nearest one that is not forbidden, or None."""
    cell = tuple(int(round((v - o) / T.CELL)) for v, o in ((y, T.Y_MIN), (x, T.X_MIN)))
    return costmap.Costmap(cost, None, None).nearest_safe(cell, reach)


def parking_spot(cost, x, y, old=None, reach=1.0):
    """Where to stop for a target at x, y: the best ground within arm's reach, not simply the
    target itself. Next to a rock or on a side slope there is no room to turn around again.
    old: the spot chosen before; kept unless the new one is clearly better. None = all forbidden."""
    r0, c0 = (int(round((v - o) / T.CELL)) for v, o in ((y, T.Y_MIN), (x, T.X_MIN)))
    k, score = int(reach / T.CELL), {}
    for r in range(max(r0 - k, 0), min(r0 + k + 1, cost.shape[0])):
        for c in range(max(c0 - k, 0), min(c0 + k + 1, cost.shape[1])):
            d = np.hypot(r - r0, c - c0) * T.CELL
            if d <= reach and np.isfinite(cost[r, c]):
                score[r, c] = cost[r, c] + d
    if not score:
        return None
    best = min(score, key=score.get)
    return old if old in score and score[old] < score[best] + 1.0 else best


class Mission:
    """Holds the plan and knows when to change its mind.

    A new decision is made when there is no current target, when the current one has become
    unreachable, or when it has become too expensive for what is left in the battery.
    """
    def __init__(self, targets, battery, how="best", reserve=0.08):
        self.todo = {t.name: t for t in targets}
        self.how, self.reserve = how, reserve * battery
        self.current, self.order, self.value, self.visited = None, [], 0.0, []
        self.why = ""
        self.blocked = False       # some target has no way to it on the map as it is now

    def finished(self, name, success):
        """The rover reached this target, or failed to."""
        t = self.todo.pop(name)
        if success:
            self.value += t.value
            self.visited.append(name)
        if self.current == name:
            self.current = None

    def think(self, emap, here, battery):
        """Returns the Target to drive to, or None when nothing more is worth or possible."""
        here = costmap.Costmap(emap.cost, None, None).nearest_safe(here, 3.0)
        if here is None:
            return self.todo.get(self.current)         # boxed in right now: let the route planner sort it out
        if self.current:
            t = self.todo[self.current]
            cell = open_cell(emap.cost, t.x, t.y)
            J = emap.table([here], [cell])[0, 0] + energy.SCIENCE if cell else np.inf
            if J <= battery - self.reserve / 2:
                return t
            self.why = f"{t.name} " + ("cannot be reached" if np.isinf(J) else f"now needs {J/1000:.1f} kJ")
        else:
            self.why = "next target"
        able = [(t, open_cell(emap.cost, t.x, t.y)) for t in self.todo.values()]
        able = [(t, c) for t, c in able if c]
        order, _, _, J = decide(emap, here, [(c, t.value) for t, c in able], battery, self.reserve, self.how)
        self.blocked = len(able) < len(self.todo) or bool(np.isinf(J).any())
        self.order = [able[i][0].name for i in order]
        self.current = self.order[0] if order else None
        return self.todo.get(self.current)
