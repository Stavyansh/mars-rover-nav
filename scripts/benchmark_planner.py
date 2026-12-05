"""How good are A* routes? 10 worlds not used while tuning, 20 random trips each.

Three drivers on the same trips:
  straight  drive directly at the goal
  shortest  avoid forbidden ground but treat all other ground as equal
  A*        avoid forbidden ground and prefer easy ground
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/mars_world"), str(ROOT / "src/mars_nav")]
from mars_nav import astar, costmap  # noqa: E402
from mars_world import terrain as T  # noqa: E402


def load(seed):
    t = T.generate(seed)
    rocks = np.array([[r.x, r.y, r.z, r.rx, r.ry, r.rz, r.yaw] for r in t.rocks])
    return t, costmap.build(t.height, t.label, rocks)


def stats(t, cm, path):
    """Cost, length, metres on sand, steepest slope along a list of cells."""
    pts = [np.linspace(a, b, max(int(np.hypot(*np.subtract(b, a)) * 4), 1), endpoint=False)
           for a, b in zip(path, path[1:])]
    rc = np.rint(np.vstack(pts)).astype(int)
    xy = costmap.to_world(path)
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    sand = (t.label[rc[:, 0], rc[:, 1]] == T.SAND).mean() * length
    cost = sum(astar.line_cost(cm.cost, a, b, T.CELL) for a, b in zip(path, path[1:]))
    return cost, length, sand, cm.slope[rc[:, 0], rc[:, 1]].max()


def routes(cm, a, b):
    star = astar.plan(cm.cost, a, b, T.CELL)
    if not star.path:
        return None
    flat = np.where(np.isfinite(cm.cost), 1.0, np.inf)
    return star, {"straight": [a, b],
                  "shortest": astar.shortcut(flat, astar.plan(flat, a, b, T.CELL).path),
                  "A*": astar.shortcut(cm.cost, star.path, T.CELL)}


def figure(seed, goal_xy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch
    t, cm = load(seed)
    _, rs = routes(cm, costmap.to_cell(*T.START), costmap.to_cell(*goal_xy))
    ink, muted = "#0b0b0b", "#52514e"
    ramp = LinearSegmentedColormap.from_list("cost", ["#fcfcfb", "#8f8d86"])
    fig, ax = plt.subplots(figsize=(8.6, 7.6), facecolor="#fcfcfb")
    e = T.SIZE / 2 + T.CELL / 2
    shown = np.ma.masked_invalid(cm.cost)
    ramp.set_bad("#33322f")
    im = ax.imshow(shown, origin="lower", extent=(-e, e, -e, e), cmap=ramp, vmin=1, vmax=8)
    style = {"straight": ("#ec4647", (0, (2, 2)), "Straight line"),
             "shortest": ("#f2a600", (0, (6, 2)), "Shortest safe route"),
             "A*": ("#257de0", "-", "A* with terrain cost")}
    for k, (colour, dash, name) in style.items():
        xy = costmap.to_world(rs[k])
        c, l, sand, slope = stats(t, cm, rs[k])
        text = "crosses forbidden ground" if np.isinf(c) else f"cost {c:.0f}"
        ax.plot(*xy.T, color="#fcfcfb", lw=5, solid_capstyle="round")
        ax.plot(*xy.T, color=colour, lw=2.4, ls=dash, label=f"{name}: {l:.0f} m, {text}")
    for (x, y), name in ((T.START, "Start"), (goal_xy, "Goal")):
        ax.plot(x, y, "o", ms=10, mfc=ink, mec="#fcfcfb", mew=2)
        ax.annotate(name, (x, y), (10, -14), textcoords="offset points", color=ink, weight="bold",
                    bbox=dict(fc="#fcfcfb", ec="none", pad=1.5))
    h, _ = ax.get_legend_handles_labels()
    ax.legend(handles=h + [Patch(fc="#33322f", label="Forbidden: rock, steep or map edge")],
              loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False, labelcolor=ink)
    bar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    bar.set_label("Cost per metre (1 = ideal ground)", color=muted)
    bar.outline.set_visible(False)
    ax.set(xlabel="x, east (m)", ylabel="y, north (m)")
    ax.set_title(f"Route choice on simulated terrain, seed {seed}", loc="left", color=ink, weight="bold")
    ax.tick_params(colors=muted, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(ROOT / "docs/img/routes.png", dpi=130, bbox_inches="tight")


def main():
    rows, work, blocked = [], [], 0
    for seed in range(100, 110):
        t, cm = load(seed)
        rng = np.random.default_rng(seed)
        free = np.argwhere(np.isfinite(cm.cost))
        n = 0
        while n < 20:
            a, b = (tuple(int(v) for v in free[rng.integers(len(free))]) for _ in range(2))
            if np.hypot(a[0] - b[0], a[1] - b[1]) * T.CELL < 20:
                continue
            n += 1
            got = routes(cm, a, b)
            if got is None:
                blocked += 1
                continue
            star, rs = got
            dij = astar.plan(cm.cost, a, b, T.CELL, use_heuristic=False)
            assert np.isclose(dij.cost, star.cost)
            work.append((star.expanded, dij.expanded))
            rows.append([stats(t, cm, rs[k]) for k in ("straight", "shortest", "A*")])
    R, W = np.array(rows), np.array(work)
    ok = np.isfinite(R[:, 0, 0])
    print(f"{len(R) + blocked} trips of 20 m or more; {blocked} had no safe route at all")
    print(f"straight line crosses forbidden ground on {(~ok).mean():.0%} of the {len(R)} possible trips")
    print(f"\n{'on all possible trips':24s}{'cost':>8s}{'length':>9s}{'on sand':>9s}{'max slope':>11s}")
    for i, k in ((1, "shortest"), (2, "A*")):
        m = R[:, i].mean(0)
        print(f"{k:24s}{m[0]:8.1f}{m[1]:8.1f}m{m[2]:8.1f}m{m[3]:9.1f}deg")
    print(f"\n{f'on the {ok.sum()} straight-safe':24s}{'cost':>8s}{'length':>9s}")
    for i, k in enumerate(("straight", "shortest", "A*")):
        m = R[ok, i].mean(0)
        print(f"{k:24s}{m[0]:8.1f}{m[1]:8.1f}m")
    print(f"\nA* never costs more than straight: {(R[ok, 2, 0] <= R[ok, 0, 0] * 1.011).all()}")
    print(f"cells searched: A* {W[:, 0].mean():.0f}, Dijkstra {W[:, 1].mean():.0f} "
          f"({1 - W[:, 0].sum() / W[:, 1].sum():.0%} fewer), same cost every time")
    figure(7, (20, 22))


if __name__ == "__main__":
    main()
