# Plan

Goal: a simulated rover that is given science targets and an energy budget, and
drives to the ones worth visiting while avoiding and reacting to bad terrain.

Everything is simulation. Results are labelled "simulated".

## Architecture

    Gazebo (world + rover physics)
       | camera, depth, IMU, wheel speeds            ^ wheel commands
       v                                             |
    PERCEPTION  image -> soil / sand / bedrock / rock per pixel   (PyTorch)
       v
    MAPPING     classes + slope + roughness -> traversability costmap
       v
    PLANNING    costmap -> path (A*, then D* Lite to replan)
       v                                             |
    CONTROL     path -> velocity -> wheels  ---------+
       ^
    MISSION     which target next, given value and energy left
    SLIP        wheel speed vs real motion -> "this ground is worse than it looks"
                -> raises cost in MAPPING -> triggers a replan

Each block is a separate ROS 2 node, so each can be tested and replaced alone.
Algorithms live in plain Python files with no ROS imports; nodes are thin wrappers.

## Stages

| # | Build | You learn | Done when |
|---|-------|-----------|-----------|
| 1 | Mars world + ground truth | SDF, heightmaps, frames, ROS packages, launch | Gazebo matches arrays (verify_world.py) |
| 2 | Six-wheel rover, sensors, driving | URDF, joints, inertia, topics, TF, bridge | Drives by keyboard; stable on slopes |
| 3 | A* on a costmap from ground truth | Graph search, heuristics, cost design | Reaches goals; beats straight line on cost |
| 4 | Path follower: first autonomous drive | Pure pursuit, feedback control | Goal reached with no human input |
| 5 | Terrain segmentation | Datasets, U-Net, loss, IoU, generalisation | IoU on worlds with unseen seeds |
| 6 | Live costmap from camera + depth | Projection, map fusion, uncertainty | Map scored against ground truth |
| 7 | D* Lite replanning | Incremental search | Same cost as A*, fewer expansions |
| 8 | Sand slip + slip estimation | Terramechanics, estimation | Slip error measured; triggers replans |
| 9 | Science targets + energy budget | Orienteering problem, value vs risk | Beats nearest-first over many seeds |
| 10 | SLAM: the rover finds its own position | Visual odometry, sensor fusion, loop closure, pose graph | Missions work without the simulator's position |
| 11 | Real Mars images (AI4Mars) | Domain gap, transfer learning, label noise, fair test splits | Scored on NASA's expert-labelled Curiosity test set |

Planning comes before AI on purpose: with a perfect map, any failure in stages 3-4
is a planner or control bug. Later failures can then be blamed on perception.

## Stage 10 in steps

Today `map -> base_link` comes from the simulator. Every node reads the position from that one
transform, so a SLAM node that publishes it instead replaces it everywhere.

- 10a Record drives: image, depth, IMU, wheels. The true pose is stored only for scoring.
- 10b Visual odometry: match ORB features with a keyframe, 3D-2D pose with RANSAC.
- 10c Fusion: noisy gyro, accelerometer (which way is down) and wheels bridge bad frames.
- 10d Back end: recognise old places, check them geometrically, optimise the pose graph.
- 10e Live: `slam` node, true transform cut off, map corrected after a loop closure, missions.

Rules: noise on image, depth and IMU. Worlds 5001-5003 are for development; final numbers come
from 5101 and up, which are not looked at before the code is frozen.
Measured: drift in % of distance, heading error, error with and without loop closure,
then mission safety and points against the runs with the true position.
Still given: the start pose, which defines the map's origin. The battery and sand nodes keep the
true pose, because they play the part of nature.

## Stage 11 in steps

Until now the terrain network has only seen our own simulated pictures. AI4Mars (NASA JPL,
CC-BY-4.0) has Curiosity navigation-camera photos labelled by volunteers (train) and by rover
planners (test), with almost our classes: soil, bedrock, sand, big rock.

- 11a Fetch only Curiosity's NAVCAM part of the 16 GB zip; check labels, masks, image format.
- 11b Zero-shot: the simulation-trained network on real photos, unchanged. Expected to be poor
  (colour vs grey camera, rendered vs real texture); the point is to measure by how much.
- 11c Train on real labels. Validation split by time (sol), not at random, because neighbouring
  photos show the same place and would leak.
- 11d Does simulation help? Train with 1 %, 10 % and 100 % of the real labels, starting from
  scratch or from the simulation-trained weights.
- 11e Export the real-trained network; overlays on real photos for the README.

Rules: the expert test set (322 images) is scored once per final model, never used to choose
settings. All three test versions (min1/2/3: how many experts had to agree) are reported.

## Progress

- Stage 1 done: scripts/verify_world.py passes.
- Stage 2 done: scripts/verify_rover.py passes. Limits for the planner: steps up to 10 cm,
  hills tested to 30 deg on hard ground.
- Stage 3 done: 17 unit tests, scripts/benchmark_planner.py and scripts/verify_planner.py.
  The planner publishes /plan; an empty plan means "no route, stop".
- Stage 4 done: scripts/verify_drive.py, three trips (178 m) with no human input.
- Stage 5 done: mean IoU 0.92 on 10 unseen worlds (models/scores.json).
- Stage 6 done: scripts/verify_explore.py, 16 of 16 trips on 8 unseen worlds.
- Stage 7 done: D* Lite matches A* exactly; about 95% fewer cells per replan.
- Stage 8 done: slip measured while driving and fed into the map (scripts/compare_slip.sh). Learning it
  reduced wheel spin on very slippery sand but did not make the rover arrive more often.
- Stage 9 done: exact target choice beats nearest-first over 40 worlds without Gazebo
  (scripts/benchmark_mission.py). In Gazebo 18 of 18 missions were safe, with no clear winner in points.
- Stage 10 done: SLAM (camera, IMU, wheels, loop closure) replaces the simulator's position. Final
  drives: worst error 0.12 to 1.02 m over 135 to 212 m. Missions: 5 of 6 passed, the same as with the
  simulator's position, 117 against 119 points. One SLAM run tilted to 34 degrees; a rerun passed.
- Stage 11 done: on AI4Mars expert test photos, the simulation network scores 0.22 mean IoU and real training 0.64.
  Simulation weights help only with 1 % of labels (0.52 against 0.48, 3 seeds). Export to ONNX was not done.
- The rover was changed from skid steering to steered corner wheels during stage 6.

## Known simplifications

- SLAM is given the start position and heading. The map is not redrawn after a loop closure.
  position:=truth gives the old behaviour, the simulator's exact position.
- Springs replace the differential of a real rover. Suspension arms have no collision shape.
- Noise is added to image and depth by our own nodes (simple models). The IMU is perfect.
- Gazebo has one friction for the whole heightmap. Slippery sand is added per wheel from the true ground
  label, as slip = rate * sin(climb). Wheels do not dig in, and flat sand hardly slips.
- Energy constants are assumptions, and the battery uses the same formula as the mission planner.
- Science targets are made up from the true map.
- The rover does not drive up to a narrow gap to inspect it. In world 4205 this ended a mission with 0 points.
- The rover uses the simulation-trained network, which scores 0.22 on real Curiosity photos (lesson 11).
  A network trained on real photos exists but is not wired into the rover.
- Rocks are smooth ellipsoids.
- White pixels show in the top-down render on some steep ground. Cause not investigated.
