# Lesson 4: driving the route

Files: `src/mars_nav/mars_nav/follower.py` (steering), `follower_node.py` (ROS and safety).

![Planned and driven](../img/drive.png)

## 1. Why not just replay the route as commands?
Wheels slip, slopes pull, turning is imperfect. Small errors add up and nothing corrects
them. **Feedback** means: measure where you are, compare with where you should be, correct,
repeat. A unit test makes the rover turn 25% less than told and pull to one side, and it
still follows the route.

## 2. Pure pursuit
20 times a second:
1. Find the nearest point of the route (searching forward only).
2. Pick the point 0.8 m further along: the **lookahead** point.
3. Drive the circular arc that passes through it: `curvature = 2 sin(angle) / distance`.
4. Turn rate = speed x curvature.

Lookahead is the main setting. Short follows tightly but wobbles; long is smooth but cuts
corners. If the target is far off to the side (over about 45 deg), stop and turn on the spot.
The rover also slows in bends and near the goal.

## 3. Safety stops

| Status | When |
|---|---|
| `stuck` | told to move for 8 s but has not |
| `tilted` | body over 35 deg |
| `lost` | position missing or over 1 s old |
| `off_route` | more than 0.7 m from its route; the planner makes a new one |
| `cancelled` | the planner says there is no route |

`tilted` and `lost` have not been triggered in a simulation test. If the follower itself
dies, the drive controller stops the rover after 1 s without commands.
`off_route` was added after stage 6, where the rover slid 4 m off its route and nothing noticed.

## 4. Results (simulated, seed 7, about 162 m in three trips, final code)

| Trip | Distance | Time | Off route, mean / max | Closest rock |
|---|---|---|---|---|
| 1 | 70.7 m | 162 s | 2 / 14 cm | 0.94 m |
| 2 | 43.3 m | 117 s | 5 / 30 cm | 0.85 m |
| 3 | 47.5 m | 109 s | 2 / 17 cm | 0.83 m |

It stopped within 0.25 m of every goal. "Closest rock" is the gap from the wheels to the
nearest rock it cannot climb. The map and the position are perfect here; stage 6
takes the map away. Sand is slippery (lesson 8).

## 5. A bug worth remembering
The first full run passed every check, but the log showed the follower had crashed right
after reporting "stuck". ROS refuses to log at two different levels from one source line.
The rover had stopped, so the test was happy, but it would have ignored every later goal.
The test now drives again afterwards and fails if any node dies. Passing tests only tell
you about what they check.
