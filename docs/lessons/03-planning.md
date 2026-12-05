# Lesson 3: choosing a route

Files: `src/mars_nav/mars_nav/costmap.py` (how bad is each spot?), `astar.py` (cheapest
route), `planner_node.py` (connects them to ROS).

![Three routes](../img/routes.png)

## 1. The costmap turns judgement into numbers
Every 25 cm cell gets a cost per metre. 1 is ideal ground. 3 means "one metre here is as
bad as three ideal metres". Infinity means never.

    cost = (1 + (slope / 12)^2 + 1 if sand) / (1 - expected slip) + up to 3 near a rock or a steep edge

Forbidden: within 0.82 m of a rock taller than 10 cm, slope over 25 deg, sand where
more than 70% slip is expected (about 20 deg), map edge. Slope is squared because steep ground
gets worse quickly. Slip and the steep-edge margin were added in stage 8 (lesson 8).

Where the numbers come from:
- 10 cm: **measured** in stage 2 (clears 10, stuck at 12).
- 25 deg: climbed 30 deg on hard ground in stage 2, minus a margin.
- 0.82 m: geometry, the circle around the wheels.
- Sand cost, slip limit, rock and edge penalty, 12 deg: **my choices**. Since stage 8 the slip
  itself is measured while driving.

**Trick: grow the obstacles, shrink the robot.** Rocks are enlarged by the rover's radius.
Then the rover can be treated as a single point, which makes the search simple.

## 2. A*
Cells are dots, and neighbours are joined by roads whose price is distance x average cost.
A* keeps a to-do list sorted by

    f = g + h
    g = price paid so far         h = optimistic guess of what is left

It always explores the smallest f. `g` alone (h = 0) is Dijkstra's algorithm: correct, but
it spreads in every direction like spilled water. `h` pulls it toward the goal.

**The one rule:** h must never overestimate. Ours is the shortest 8-direction distance
priced at the cheapest ground on the map; no real route can be cheaper. Break the rule
and A* may throw away the best route because it looked expensive.

## 3. Straightening
Grid routes only turn in 45 degree steps. `shortcut` replaces zigzags by straight lines
when the line is safe and costs no more than 1% extra.

## 4. Results (simulated)
10 worlds that were not used while tuning, 20 random trips each, all 20 m or longer.
7 of 200 had no safe route. Measured again with the final cost rules of stage 8.

| Average over 193 trips | Cost | Length | On sand | Steepest |
|---|---|---|---|---|
| Shortest safe route | 104.9 | 40.6 m | 8.1 m | 18.1 deg |
| A* with terrain cost | 75.4 | 44.9 m | 3.3 m | 15.8 deg |

- Driving straight crosses forbidden ground on 88% of trips.
- On the other 23 trips, A* costs 49.1 against 58.1 for straight.
- A* searched 50% fewer cells than Dijkstra, with the same cost every time.

"Cost" is our own definition, so A* winning on cost is expected; that is what it
minimises. Less sand and gentler slopes for 11% more distance is the useful part. Whether
that saves energy was never measured separately.

## 5. Known limits
- The map is the true one. Stage 6 replaces it with what the camera sees.
- Going up, down and across a slope cost the same.
- Nothing drives the route yet. That is stage 4.

## Try it
1. Set `SAND_COST = 0` and rerun `scripts/benchmark_planner.py`. What happens to "on sand"?
2. In `plan`, multiply the value `h` returns by 3 and run the tests. Which one fails, and why?
3. In RViz, click a goal inside the big crater.
