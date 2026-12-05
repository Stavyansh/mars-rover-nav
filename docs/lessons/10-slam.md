# Lesson 10: SLAM, or "where am I?"

Files: `src/mars_slam/mars_slam/` (`inertial.py`, `vision.py`, `graph.py`, `slam.py`, `slam_node.py`)

Until now the simulator told the rover where it was. A real rover has no GPS. It must work out its
own position while it builds the map: Simultaneous Localisation And Mapping.

## The idea: three sources, each good where another is bad

| Source | Good at | Bad at |
|---|---|---|
| Wheels | always there | they spin on sand: 12 m wrong after 177 m in world 5002 |
| IMU (gyro, accelerometer) | turning, which way is down | heading drifts slowly, says nothing about distance |
| Camera | real motion, even when the wheels spin | dark or featureless ground |

## Step by step

1. **Stand still for 3 s** (`Attitude`). Whatever the gyro shows now is its own error. Subtract it later.
2. **Dead reckoning** (100 times a second). Wheel distance along the direction the IMU says we face.
   The accelerometer gently pulls the tilt back to level, because it feels gravity.
3. **Visual odometry** (5 times a second, `vision.py`).
   - Find about 1000 corners in the image. ORB describes each with 256 bits.
   - Pair them with corners of the last **keyframe**, an earlier image kept for comparison.
   - Some pairs are wrong. **RANSAC** guesses a motion from a few pairs and counts how many others
     agree; the motion with the most agreement wins.
   - Refine that motion with all pairs that agree. The result says how sure it is.
4. **Fuse** the two motions. Each counts as much as it can be trusted (`fuse`).
5. **Keyframes.** After 0.6 m, a turn, or too few pairs, the current image becomes the new keyframe.
   Comparing with a keyframe instead of the previous image means fewer steps, so less drift.
6. **Loop closure.** Drift can only be removed by recognising an old place. Each new keyframe is
   compared with old ones that are nearby and face the same way.
7. **Pose graph** (`graph.py`). Keyframes are points joined by springs, one per measurement. A loop
   closure is one spring between now and long ago. Solving for the least stretch spreads the drift
   over the whole loop. This is least squares with a sparse matrix.

## How it plugs in

Every node reads the position from the transform `map -> base_link`. `slam_node` publishes that now,
so planner, follower, mapper and mission did not need a single change. It has two parts:

    map  --(correction, jumps when a loop closes)-->  odom  --(smooth, drifts)-->  base_link

The slip estimate uses the smooth part. A jump there would look like wheels slipping.

## What went wrong on the way

- **The gyro's error was measured while the rover was still rocking** from its landing. That bent the
  tilt by up to 5 degrees. It now waits until it really stands still.
- **Dim sand had no corners.** One threshold was too strict, and world 5002 was lost in 779 of 2284 images.
- **The first protection against wrong loops also threw away right ones**, exactly when the drift was
  large. Now a loop is tried out, and kept only if everything still fits together.
- **It was too sure of itself** and refused 13 right loops. An error left in the gyro repeats in every
  step; it does not average out. The graph now trusts each step less.
- **Too slow for the IMU.** The position was always 2 s old, and the follower rightly refused to drive.
  The camera now has its own thread.
- **The rover's own shadow** moves with it, so to the camera it looks like standing still. I checked all
  three development drives: the shadow never won.

## What is still simplified

- The start position and heading are given. They define where the map begins.
- The map is not redrawn after a loop closure. Corrections were a few cells at most.
- Noise is added to image, depth and IMU with simple models: no lens distortion, motion blur,
  exposure changes or timing errors between sensors.
- The ground does not change. Real wheel tracks would.
- The gyro's error is constant. A real one wanders with temperature.

## Results

All simulated. The code was frozen before the final worlds were made.

![Position error](../img/slam.png)

**Recorded drives on four new worlds (135 to 212 m each, `data/slam_drift.txt`).** Worst error:

| World | Wheels + IMU | Camera only | Camera + IMU + wheels | + loop closure |
|---|---|---|---|---|
| 5101 | 2.07 m | 1.48 m | 0.49 m | 0.49 m |
| 5102 | 0.96 m | 2.91 m | 1.02 m | 1.02 m |
| 5103 | 0.29 m | 1.95 m | 0.56 m | 0.12 m |
| 5104 | 0.52 m | 1.21 m | 0.38 m | 0.23 m |

- Full SLAM was best or tied in every world. Average error 0.05 to 0.22 m; all 286 loop closures were
  right to within 1 cm, and none was refused.
- **Wheels alone beat the camera combination in 5102 and 5103.** These worlds had little slippery sand.
  In development world 5002, with a lot of sand, wheels alone were 12 m off and SLAM 0.3 m.
- In 5102 the only loop closure came at the very end, so the worst error before it stayed.

**Missions on six new worlds, each run with SLAM and with the simulator's position (`data/slam_missions.txt`).**

| | SLAM | simulator's position |
|---|---|---|
| Passed | 5 of 6 | 5 of 6 |
| Points | 117 of 215 | 119 of 215 |
| Metres driven | 452 | 409 |
| Position error, mean / worst | 0.11 / 0.42 m | - |

- **SLAM failure, world 5102:** it tilted to 34 degrees (limit 30) on steep sand near target H, just
  after the wheels started spinning. A rerun of the same world passed with 17 degrees, so it does not
  happen every time. The run with the simulator's position never went to H, so I cannot say whether
  SLAM caused it.
- **Simulator-position failure, world 5101:** the test reported a crashed node. The log was lost in a
  restart and a rerun passed. Cause unknown. Logs are now kept in `data/logs/`.
- In 5103 SLAM drove 25 m more, spent on a target (B) that it then gave up; same points in the end.
- No loop closures happened during the missions: the rover never came back to ground it had seen.

**Conclusion:** the rover can do whole missions without being told where it is, with about 0.1 m
error, and about as many points. Six worlds are too few to show it is as safe; one run in six failed
with each position source.
