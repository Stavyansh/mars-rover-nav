# Lesson 7: changing your mind cheaply

Files: `src/mars_nav/mars_nav/dstar.py` (the search), `replanner.py` (when to switch route).

## 1. The problem
The map now changes every second as the camera sees more. Running A* from scratch each time
repeats almost all of the same work.

## 2. D* Lite
A* with a memory. Two changes:
- It searches **from the goal to the rover**. "Cost to the goal" stays true when the rover moves.
- Each cell stores two numbers: `g`, what it believes its cost is, and `rhs`, what its
  neighbours imply it should be. When the map changes, cells next to the change disagree
  with their neighbours. Only those go on the to-do list, and the repair spreads only as far
  as it must.

## 3. Results
24 trips on 6 worlds, starting with an empty map, seeing 8 m ahead, replanning every 0.5 m.
Perfect sensing, no Gazebo. Both planners found the same cost on all 2065 plans.

| Average per plan | A* cells | D* Lite cells | A* time | D* Lite time |
|---|---|---|---|---|
| First plan | 26640 | 25535 | 85 ms | 78 ms |
| Each later replan | 12607 | 556 | 41.6 ms | 4.3 ms |
| Slowest later replan | 45409 | 8619 | 158 ms | 170 ms |

Over a whole trip D* Lite is about 8 times faster, but its slowest single replan was no faster than
A*'s: a big change to the map means a big repair. The first plan costs the same, since there is nothing to remember yet. On perfectly flat open
ground A* can beat it; the gain comes from real, uneven terrain.

## 4. Not twitching
A planner that always takes the newest best route swerves at every tiny change. So:
- cost changes under 0.3 are treated as noise;
- a new route is used only if it is 10% cheaper, or the old one is blocked;
- if nothing works, the rover stops and waits up to 15 s for the map to improve.

## 5. A bug the tests caught
My first version stopped searching one step too early when several cells tied. A cell with an
outdated, too-low value could then lead the route round in a circle. It showed up in 1 of 25
random tests. After the fix, 600 more random runs with 25 map changes each matched A* every time.
Comparing with a simpler method that is known to be right is the best test there is.
