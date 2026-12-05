"""Keeps one good route to the goal while the map keeps changing. No ROS in this file."""
import numpy as np

from mars_world import terrain as T

from . import astar, costmap
from .dstar import DStarLite


class Replanner:
    KEEP = 0.90            # only switch to a new route if it is at least 10% cheaper
    DRIFT = 0.45           # metres off the route before asking for a fresh one
    CLOSE = 0.8            # metres from the goal: stop planning and drive there
    JITTER = 0.3           # ignore smaller cost changes: they are measurement noise

    def __init__(self):
        self.cost = None
        self.goal = self.search = self.route = None
        self.backing = []      # the part of the route that retraces our tracks
        self.expanded = 0
        self.tracks = []       # cells driven over, newest last

    def set_map(self, cost):
        if self.cost is None:
            self.cost = np.array(cost)
            return
        a, b = np.isfinite(cost), np.isfinite(self.cost)
        both = a & b
        change = a != b
        change[both] = abs(cost[both] - self.cost[both]) > self.JITTER
        self.cost = np.where(change, cost, self.cost)

    def safe(self, cell):
        return all(0 <= i < T.N for i in cell) and np.isfinite(self.cost[cell])

    def nearest_safe(self, cell, reach=1.0):
        return costmap.Costmap(self.cost, None, None).nearest_safe(cell, reach)

    def seen(self, here):
        """Remember where the rover has been. It got there, so it can probably get back."""
        if not self.tracks or self.tracks[-1] != here:
            self.tracks = (self.tracks + [here])[-400:]

    def way_out(self, here):
        """[here, ..., a safe cell] along our own tracks, or None."""
        out = [here]
        for cell in reversed(self.tracks):
            if cell != out[-1]:
                out.append(cell)
            if self.safe(cell):
                return out
        return None

    def drop_route(self):
        """The rover is not following it any more: the next step() must give a new one."""
        self.route, self.backing = None, []

    def set_goal(self, cell):
        self.goal, self.search, self.route, self.backing = cell, None, None, []

    def left_on_route(self, here):
        """Cost still to pay on the current route; inf if something now blocks it."""
        r = self.route
        a, b = np.array(r[:-1], float), np.array(r[1:], float)
        ab = b - a
        s = np.clip(((np.array(here) - a) * ab).sum(1) / np.maximum((ab**2).sum(1), 1e-9), 0, 1)
        off = np.hypot(*(a + s[:, None] * ab - here).T) * T.CELL
        i = int(off.argmin())
        if off[i] > self.DRIFT:
            return np.inf                  # not really on this route any more
        first = a[i] + s[i] * ab[i]
        pts = [tuple(first)] + [tuple(p) for p in r[i + 1:]]
        return sum(astar.line_cost(self.cost, p, q, T.CELL) for p, q in zip(pts, pts[1:]) if p != q)

    def step(self, here):
        """Plan from cell `here`. Returns (status, route or None):
        'new' with a route to follow, 'keep' (carry on), or 'blocked'."""
        self.seen(here)
        goal = self.goal if self.safe(self.goal) else self.nearest_safe(self.goal)
        if self.backing and not self.safe(here) and np.hypot(
                *(np.array(self.backing) - here).T).min() * T.CELL < self.DRIFT:
            return "keep", None                # on the way out: do not change our mind half way
        was_backing, self.backing = bool(self.backing), []
        if goal is not None and np.hypot(goal[0] - here[0], goal[1] - here[1]) * T.CELL < self.CLOSE:
            # Almost there: just finish. Without this, a rover on a square it thinks is unsafe
            # would first be sent away to the nearest safe one, again and again.
            if self.route and len(self.route) == 2 and self.route[-1] == goal:
                return "keep", None
            self.route, self.expanded, self.planned_cost = [here, goal], 0, 0.0
            return "new", self.route
        start = self.nearest_safe(here)
        # A route must begin where the rover is, or the follower says "off route" at once.
        out = [here, start] if start not in (None, here) else []
        if start is None:
            out = self.way_out(here) or []
            start = out[-1] if out else None
        if start is None or goal is None:
            self.route = None
            return "blocked", None
        if self.search is None or goal != self.target:
            self.search, self.target = DStarLite(self.cost, start, goal, T.CELL), goal
        else:
            self.search.move_to(start)
            self.search.update(self.cost)
        r = self.search.plan()
        self.expanded, self.planned_cost = r.expanded, r.cost
        if not r.path:
            self.route = None
            return "blocked", None
        if not out and not was_backing and self.route and self.route[-1] == goal and r.cost > self.KEEP * self.left_on_route(here):
            return "keep", None
        self.route = astar.shortcut(self.cost, r.path, T.CELL)
        self.route, self.backing = out[:-1] + self.route, out
        if len(self.route) == 1:
            self.route = self.route * 2
        return "new", self.route
