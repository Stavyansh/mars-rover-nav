"""D* Lite: A* that remembers. No ROS in this file.  (Koenig and Likhachev, 2002)

It searches backwards, from the goal to the rover, so when the rover moves the stored
numbers stay valid. Every cell holds two of them:
    g    the cost to the goal it currently believes
    rhs  the cost its neighbours say it should have: min(step + neighbour's g)
A cell where they differ is "inconsistent" and goes on the to-do list. When the map
changes, only cells next to the change become inconsistent, and the repair spreads just
as far as it has to.
"""
import heapq
from math import inf, sqrt

import numpy as np

from .astar import Result

DIAG = sqrt(2) - 1


class DStarLite:
    def __init__(self, cost, start, goal, cell=1.0):
        """cost: 2D array, every value >= 1 (inf = forbidden)."""
        self.rows, self.cols = cost.shape
        self.W = self.cols + 2                      # a border of forbidden cells all round
        self.cell = cell
        self.cost = np.array(cost, float)
        self.C = np.pad(self.cost, 1, constant_values=inf).ravel().tolist()
        W = self.W
        # (offset, distance, the two cells a diagonal move squeezes between)
        self.moves = [(-1, 1.0, 0, 0), (1, 1.0, 0, 0), (-W, 1.0, 0, 0), (W, 1.0, 0, 0)] + [
            (r + c, sqrt(2), r, c) for r in (-W, W) for c in (-1, 1)]
        self.g = [inf] * len(self.C)
        self.rhs = [inf] * len(self.C)
        self.key = {}                               # cell -> its valid entry in the heap
        self.heap = []
        self.km = 0.0
        self.start, self.goal = self._id(start), self._id(goal)
        self.rhs[self.goal] = 0.0
        self._push(self.goal)

    def _id(self, rc):
        return (rc[0] + 1) * self.W + rc[1] + 1

    def _h(self, u):
        (a, b), (c, d) = divmod(u, self.W), divmod(self.start, self.W)
        a, b = abs(a - c), abs(b - d)
        return self.cell * (a + DIAG * b if a > b else b + DIAG * a)      # cheapest cost is 1

    def _key(self, u):
        m = min(self.g[u], self.rhs[u])
        return (m + self._h(u) + self.km, m)

    def _push(self, u):
        """Put u on the to-do list if inconsistent, otherwise take it off."""
        if self.g[u] != self.rhs[u]:
            k = self._key(u)
            if self.key.get(u) != k:
                self.key[u] = k
                heapq.heappush(self.heap, (k, u))
        else:
            self.key.pop(u, None)                   # its heap entry is now stale: skipped later

    def _edges(self, u):
        """(neighbour, cost of the step) for every allowed move."""
        C, cu = self.C, self.C[u]
        if cu == inf:
            return
        half = self.cell / 2
        for o, dist, a, b in self.moves:
            v = u + o
            if C[v] != inf and (a == 0 or (C[u + a] != inf and C[u + b] != inf)):
                yield v, dist * half * (cu + C[v])

    def _recompute(self, u):
        if u != self.goal:
            self.rhs[u] = min((w + self.g[v] for v, w in self._edges(u)), default=inf)
        self._push(u)

    def update(self, cost):
        """Tell it the new map. Returns how many cells changed."""
        changed = np.argwhere(cost != self.cost)
        self.cost = np.array(cost, float)
        touched = set()
        for r, c in changed.tolist():
            u = self._id((r, c))
            self.C[u] = float(cost[r, c])
            # Neighbours too: their steps use this cell's cost or squeeze past its corner.
            touched.update(u + dr + dc for dr in (-self.W, 0, self.W) for dc in (-1, 0, 1))
        for u in touched:
            r, c = divmod(u, self.W)
            if 0 < r <= self.rows and 0 < c <= self.cols:
                self._recompute(u)
        return len(changed)

    def move_to(self, start):
        old, self.start = self.start, self._id(start)
        # Keys already in the heap used the old position. Instead of rebuilding the heap,
        # raise all future keys by how far the rover moved.
        self.km += self._h(old)

    def plan(self):
        g, rhs, expanded = self.g, self.rhs, 0
        while self.heap:
            k, u = self.heap[0]
            if self.key.get(u) != k:
                heapq.heappop(self.heap)            # stale entry
                continue
            # Ties must be finished too (hence the small margin): a cell with an outdated,
            # too-low g can tie with the start and send the path round in circles.
            if rhs[self.start] == g[self.start] and k[0] > self._key(self.start)[0] + 1e-9:
                break
            heapq.heappop(self.heap)
            del self.key[u]
            now = self._key(u)
            if k < now:                             # the rover moved since: re-queue
                self.key[u] = now
                heapq.heappush(self.heap, (now, u))
                continue
            expanded += 1
            if g[u] > rhs[u]:                       # got better: settle it, tell the neighbours
                g[u] = rhs[u]
                for v, w in self._edges(u):
                    if v != self.goal and w + g[u] < rhs[v]:
                        rhs[v] = w + g[u]
                        self._push(v)
            else:                                   # got worse: forget it, neighbours rethink
                old, g[u] = g[u], inf
                for v, w in list(self._edges(u)):
                    if v != self.goal and rhs[v] == w + old:
                        self._recompute(v)
                self._recompute(u)
        return Result(self._path(), self.rhs[self.start], expanded)

    def _path(self):
        if self.rhs[self.start] == inf:
            return []
        u, out = self.start, [self.start]
        while u != self.goal:
            u = min(self._edges(u), key=lambda e: e[1] + self.g[e[0]])[0]
            out.append(u)
            if len(out) > len(self.C):
                raise RuntimeError("D* Lite path does not reach the goal")
        return [(r - 1, c - 1) for r, c in (divmod(v, self.W) for v in out)]
