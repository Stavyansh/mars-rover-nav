"""A* search on a cost grid. No ROS in this file.

A* keeps a to-do list of cells sorted by   f = g + h
    g = cost of the best route found so far from the start to this cell
    h = optimistic guess of the cost still to go
With h = 0 it becomes Dijkstra: same answer, but it searches in all directions.
The answer stays optimal as long as h never overestimates.
"""
import heapq
from dataclasses import dataclass
from math import hypot, inf, sqrt

import numpy as np

MOVES = [(dr, dc, hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]


@dataclass
class Result:
    path: list             # [(row, col), ...] or [] if no route exists
    cost: float            # in metres of ideal ground
    expanded: int          # cells taken off the to-do list: how hard it worked


def plan(cost, start, goal, cell=1.0, use_heuristic=True):
    rows, cols = cost.shape
    C = cost.tolist()                       # plain lists are faster than numpy here
    if C[start[0]][start[1]] == inf or C[goal[0]][goal[1]] == inf:
        return Result([], inf, 0)
    cheapest = float(cost.min()) * cell if use_heuristic else 0.0

    def h(r, c):
        """Shortest 8-direction distance, as if all ground were the cheapest ground."""
        a, b = abs(r - goal[0]), abs(c - goal[1])
        return cheapest * (max(a, b) + (sqrt(2) - 1) * min(a, b))

    g = {start: 0.0}
    parent = {start: None}
    done = set()
    todo = [(h(*start), start)]
    while todo:
        _, here = heapq.heappop(todo)
        if here in done:
            continue                        # an older, worse copy of this cell
        done.add(here)
        if here == goal:
            path = []
            while here is not None:
                path.append(here)
                here = parent[here]
            return Result(path[::-1], g[goal], len(done))
        r, c = here
        for dr, dc, dist in MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or C[nr][nc] == inf:
                continue
            if dr and dc and (C[r][nc] == inf or C[nr][c] == inf):
                continue                    # no squeezing diagonally past a corner
            new = g[here] + dist * cell * (C[r][c] + C[nr][nc]) / 2
            if new < g.get((nr, nc), inf):
                g[(nr, nc)] = new
                parent[(nr, nc)] = here
                heapq.heappush(todo, (new + h(nr, nc), (nr, nc)))
    return Result([], inf, len(done))


def line_cost(cost, a, b, cell=1.0):
    """Cost of driving straight from a to b; inf if it touches a forbidden cell."""
    length = hypot(b[0] - a[0], b[1] - a[1])
    n = max(int(length * 4), 1)             # 4 samples per cell
    s = (np.arange(n) + 0.5) / n
    r = np.rint(a[0] + s * (b[0] - a[0])).astype(int)
    c = np.rint(a[1] + s * (b[1] - a[1])).astype(int)
    return float(cost[r, c].mean() * length * cell)


def shortcut(cost, path, cell=1.0, reach=40, slack=1.01):
    """Grid paths only turn in 45 degree steps. Replace zigzags by straight lines
    wherever the line costs no more (within 1%) than the piece it replaces."""
    if len(path) < 3:
        return list(path)
    step = [line_cost(cost, p, q, cell) for p, q in zip(path, path[1:])]
    total = np.concatenate([[0], np.cumsum(step)])
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = min(i + reach, len(path) - 1)
        while j > i + 1 and line_cost(cost, path[i], path[j], cell) > slack * (total[j] - total[i]):
            j -= 1
        out.append(path[j])
        i = j
    return out
