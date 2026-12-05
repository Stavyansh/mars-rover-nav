# Mars rover autonomous navigation (simulation)

## [Open the interactive explainer → stavyansh.github.io/mars-rover-nav](https://stavyansh.github.io/mars-rover-nav/)

The whole project on one page, with clickable diagrams of the rover's loop, its programs and their wiring, and its version history.

![Demo: one full mission, 6x speed](docs/img/demo.gif)

**Sped up 6x.** One full mission (simulated):

- **Left:** the simulated planet in Gazebo.
- **Right:** the camera, coloured by the AI's terrain classes, and the map the rover builds as it drives.
- **Top line:** the mission's own decisions.

[Full-quality video (68 s, 3x speed)](docs/demo.mp4).

## Contents

1. [Overview](#overview)
2. [Tools used](#tools-used)
3. [Results at a glance](#results-at-a-glance)
4. [Architecture](#architecture)
5. [Development history](#development-history)
6. [Real Mars photos](#real-mars-photos)
7. [Getting started](#getting-started)
8. [Testing](#testing)
9. [Repository layout](#repository-layout)
10. [Known limits](#known-limits)
11. [Credits](#credits)

## Overview

A six-wheeled rover on a simulated Mars. It is given science targets and a battery, and it decides by itself:

- which targets are worth the energy;
- where it is, without GPS;
- what the ground in front of it is;
- how slippery that ground is;
- how to get there safely.

It was built in 11 versions, one ability at a time, and every result was measured on worlds or photos it never trained on.

**Status:** all 11 versions done.

- Everything runs in simulation.
- Version 11 also tests the terrain network on real NASA Curiosity photos.

## Tools used

| Area | Tools |
|---|---|
| Robot software | ROS 2 Jazzy (`rclpy`, `tf2`, launch, `cv_bridge`), RViz 2 |
| Simulation | Gazebo Harmonic, `ros_gz` bridge, URDF / xacro, SDF heightmaps |
| Perception and AI | PyTorch (U-Net training, CUDA), ONNX, OpenCV (ONNX inference, ORB features, RANSAC) |
| Algorithms and maths | NumPy, SciPy (sparse least squares for the pose graph) |
| Testing and plots | pytest, Matplotlib |
| Data | AI4Mars (NASA JPL Curiosity photos and expert labels) |
| Demo and site | ffmpeg, Playwright, GitHub Pages (static HTML, no frameworks) |
| Platform | Ubuntu 24.04, Python 3.12, NVIDIA RTX 4050 laptop GPU (training only) |

## Results at a glance

All results are from simulation unless the row says "real photos".

| Version | Question | Result |
|---|---|---|
| v1 World | Does Gazebo's ground match our map? | Height error 0.9 mm RMS (was 25.8 mm before a scale bug was fixed) |
| v2 Rover | What can it climb? | Steps up to 10 cm, hills up to 30° on hard ground |
| v3 Planning | Is a terrain-aware route better than the shortest one? | 2.5 times less sand (3.3 against 8.1 m) for 11% more distance |
| v4 Driving | Can it follow a route alone? | 3 trips, 162 m, stopped within 0.25 m of every goal |
| v5 Seeing | Can a network label the ground? | Mean IoU 0.92 on 10 unseen worlds (a simple colour rule scores 0.35) |
| v6 Mapping | Can it find its way by camera only? | 16 of 16 trips on 8 unseen worlds, about 560 m |
| v7 Replanning | Can it replan faster? | D* Lite: 4.3 ms per replan against 41.6 ms for A*, same routes |
| v8 Slip | Can it feel slippery sand? | Yes; learning it cut wheel spin, but did not make it arrive more often |
| v9 Mission | Which targets are worth it? | 19.3 points against 15.4 for nearest-first (40 worlds); 18 of 18 Gazebo missions safe |
| v10 SLAM | Can it find its own position? | Worst error 0.12 to 1.02 m over 135 to 212 m; missions as good as with the true position |
| v11 Real Mars | Does the network work on real photos? | Real photos: 0.22 trained on simulation only; 0.64 after training on real photos |

## Architecture

### The loop in one picture

```mermaid
flowchart LR
    S["Sense<br/>camera, depth,<br/>IMU, wheels"] --> L["Where am I?<br/>SLAM"]
    S --> P["What is this ground?<br/>neural network"]
    P --> M["Map<br/>how costly is each 25 cm square"]
    L --> M
    M --> D["Decide<br/>which targets,<br/>which route"]
    D --> A["Act<br/>steer and drive<br/>the six wheels"]
    A -->|"wheels slip on sand"| F["Feel<br/>measure slip"]
    F --> M
    A --> S
```

The rover repeats this loop many times a second:

1. It looks at the ground.
2. It works out where it is.
3. It updates its map.
4. It replans if the map changed.
5. It drives.

When the wheels spin more than the rover moves, it learns that the sand is slippery. It then makes that kind of ground costlier everywhere on its map.

### The running system

Every box is a separate ROS 2 program (a **node**). Arrows are the messages (**topics**) between them.

```mermaid
flowchart TB
    subgraph SIM["Gazebo: the simulated planet (nature)"]
        GZ["terrain + rover physics<br/>camera, depth, IMU, wheels"]
        SAND["sand<br/>makes sand slippery"]
        BAT["battery<br/>counts energy used"]
    end

    subgraph SEE["Perception"]
        SEG["segmenter<br/>U-Net: soil, sand, bedrock, rock, sky"]
        MAP["mapper<br/>costmap from labels + depth"]
    end

    subgraph WHERE["Localisation"]
        SLAM["slam<br/>camera + IMU + wheels,<br/>loop closure, pose graph"]
    end

    subgraph THINK["Decisions"]
        MIS["mission<br/>which targets, in what order"]
        PLAN["planner<br/>D* Lite route"]
        SLIP["slip<br/>how slippery is each ground type"]
    end

    subgraph MOVE["Control"]
        FOL["follower<br/>pure pursuit + safety stops"]
        DRV["drive<br/>6 wheel speeds + 4 steering angles"]
    end

    GZ -- "camera/image" --> SEG
    SEG -- "camera/labels" --> MAP
    GZ -- "camera/depth" --> MAP
    GZ -- "image, depth, imu, odom/wheel" --> SLAM
    SLAM -- "TF map → base_link" --> MAP
    SLAM -- "TF" --> PLAN
    SLAM -- "TF" --> FOL
    MAP -- "costmap" --> PLAN
    MAP -- "terrain, ground_belief" --> MIS
    BAT -- "battery" --> MIS
    MIS -- "goal_pose" --> PLAN
    PLAN -- "plan" --> FOL
    FOL -- "nav_status" --> PLAN
    FOL -- "nav_status" --> MIS
    FOL -- "cmd_vel" --> DRV
    DRV -- "wheel commands" --> GZ
    DRV -- "odom/wheel" --> SLIP
    SLIP -- "slip" --> MAP
```

How to read it:

- **Perception and localisation** turn sensor data into a map and a position.
- **Decisions** choose the target and the route.
- **Control** turns the route into wheel commands.
- **Gazebo, sand and battery** play the part of nature. They are the only programs that see the true map and the true position.

### The terrain network pipeline

```mermaid
flowchart LR
    W["World generator<br/>56 random planets"] --> I["1,120 images<br/>labelled automatically<br/>from the true map"]
    I --> T["Train U-Net<br/>0.92 M parameters, PyTorch"]
    T --> O["terrain.onnx<br/>runs on the rover's CPU, 22 ms"]
    T --> Z["Test on real Curiosity photos<br/>0.22 IoU"]
    R["AI4Mars<br/>14,464 labelled<br/>Curiosity photos"] --> F["Train further<br/>on real photos"]
    T --> F
    F --> E["Expert test set<br/>0.64 IoU"]
```

### ROS 2 packages

| Package | What it contains | Main nodes |
|---|---|---|
| `mars_world` | Terrain generator: hills, craters, sand, rocks, ground truth | - |
| `mars_rover` | Rocker-bogie rover (URDF), sensors, wheel control, slippery sand | `drive`, `sand` |
| `mars_perception` | Terrain network (ONNX), camera-to-map projection | `segmenter`, `mapper` |
| `mars_nav` | Costmap, A*, D* Lite, route follower, slip learning | `planner`, `follower`, `slip` |
| `mars_slam` | Visual odometry, IMU and wheel fusion, loop closure, pose graph | `slam` |
| `mars_mission` | Energy model, target choice, battery | `mission`, `battery` |
| `training/` | Network training on simulated and real (AI4Mars) images | - |

### Design rules

- **Algorithms carry no ROS.** Each algorithm is a plain Python file (`astar.py`, `dstar.py`, `slam.py`, `mission.py`, ...), and each ROS node is a thin wrapper around one of them. So every algorithm can be unit-tested without the simulator.
- **One position for everyone.** Every node reads the rover's position from the single `map → base_link` transform. When SLAM replaced the simulator's position in version 10, no other node changed.
- **Ground truth is for scoring only.** The world generator saves the exact height and terrain type of every point. Tests compare the rover's own map and position against it; the rover itself never sees it.

## Development history

### Timeline

```mermaid
flowchart LR
    v1["v1<br/>World"] --> v2["v2<br/>Rover"] --> v3["v3<br/>Planning"] --> v4["v4<br/>Driving"]
    v4 --> v5["v5<br/>Seeing"] --> v6["v6<br/>Mapping"] --> v7["v7<br/>Replanning"]
    v7 --> v8["v8<br/>Slip"] --> v9["v9<br/>Mission"] --> v10["v10<br/>SLAM"] --> v11["v11<br/>Real Mars"]
```

Each version added one ability and passed its test before the next was started. Planning came before the AI on purpose. With a perfect map, any failure in versions 3 and 4 had to be a planning or control bug, so later failures could be blamed on perception.

### What each version added, and what went wrong

| Version | Added | What the rover could do afterwards | What went wrong and was changed |
|---|---|---|---|
| **v1** World | Random Mars terrain: hills, craters, sand, bedrock, rocks; a saved ground truth | A repeatable planet for any seed | Gazebo's ground was 12 cm off at the edges (a 257 vs 256 scale bug). Fixed: 25.8 → 0.9 mm error |
| **v2** Rover | Six-wheel rocker-bogie rover, camera, depth, IMU; `cmd_vel` → wheels | Drive by keyboard, climb 30° | A 15 cm step target was a guess and failed. The measured limit, 10 cm, became a planner rule |
| **v3** Planning | Costmap (slope, sand, rocks) and A* | Find safe, cheap routes on a known map | - |
| **v4** Driving | Pure-pursuit follower, safety stops (stuck, tilted, lost) | First drives with no human input | The follower crashed after reporting "stuck" and the test still passed. Tests now fail if any node dies |
| **v5** Seeing | U-Net terrain segmentation, auto-labelled images, domain randomisation, ONNX | Label every camera pixel (0.92 IoU) | Some worlds never gave images: their sun was brighter than Gazebo allows. Fixed the cause instead of retrying |
| **v6** Mapping | Live costmap from camera labels + depth, with realistic noise | Navigate with an empty starting map | The rover slid into a rock on a hillside: tank steering could not turn on slopes. **Redesigned with steered corner wheels**, plus an off-route replan |
| **v7** Replanning | D* Lite incremental search, anti-twitch rules | Replan about 10 times faster per replan, with the same routes | A tie-breaking bug made routes loop in 1 of 25 random tests. Found by comparing against A* |
| **v8** Slip | Slippery sand in the simulator; slip measuring, learning and trap detection | Feel and avoid slippery sand | Learning made the rover too bold (it learned "not slippery" from going downhill). Now it learns only when climbing, and can only get more careful |
| **v9** Mission | Energy model, exact target choice (orienteering), battery | Choose which targets to visit | It gave up at the first blocked map and parked next to rocks. Now it waits for a better map and parks on safe ground |
| **v10** SLAM | Visual odometry, IMU and wheel fusion, loop closure, pose graph | Drive without the simulator's position | The gyro was calibrated while the rover was still rocking, and correct loop closures were refused. Both fixed |
| **v11** Real Mars | AI4Mars Curiosity photos, training on real labels, fair test split | The network tested on real Mars | The simulation network scored only 0.22 on real photos. Real labels raised it to 0.64 |

The full plan is in [docs/PLAN.md](docs/PLAN.md).

### Figures from the versions

| | |
|---|---|
| ![Three routes](docs/img/routes.png) **v3:** shortest route against terrain-aware routes | ![Planned and driven](docs/img/drive.png) **v4:** planned route against driven route |
| ![What the network sees](docs/img/segmentation.png) **v5:** camera image, true labels, network labels | ![Map built by camera](docs/img/explored.png) **v6:** true map against the map the rover built |
| ![What the rover felt](docs/img/slip.png) **v8:** slip measured while driving | ![A mission](docs/img/mission.png) **v9:** a mission: targets, battery, route |
| ![SLAM position error](docs/img/slam.png) **v10:** SLAM position error along a drive | ![Real photos](docs/img/real.png) **v11:** real photos, expert labels, two networks |

## Real Mars photos

![My network on real Curiosity photos, compared with expert labels](docs/img/real.gif)

### What is compared

My terrain network was trained only on simulated pictures. Here it labels real photos from NASA's Curiosity rover. Its labels are compared with labels drawn by Curiosity's rover planners, the experts. The photos and labels come from AI4Mars (NASA JPL, CC-BY-4.0, [doi:10.5281/zenodo.15995036](https://doi.org/10.5281/zenodo.15995036)).

Each frame of the GIF shows:

1. the photo and the expert labels;
2. my network, trained on simulation only;
3. the same network, trained further on 144 real photos;
4. the same network, trained further on all 14,464 real photos.

None of the photos in the GIF were used in training.

- **The number over each panel** is how closely that network agrees with the experts on that photo (IoU: 1 = identical, 0 = no overlap).
- **Grey ground** was not labelled. It is the rover's own body, ground beyond 30 m, or places where the experts disagreed.

The GIF shows 3 s per photo; each network labels a photo in about 3 ms.

### Results on all 322 expert test photos

Mean IoU over soil, sand, bedrock and rock:

| My network | Score |
|---|---|
| Simulation only | 0.22 |
| + 144 real photos | 0.52 (mean of 3 random sets of 144) |
| + all 14,464 real photos | 0.64 |

### Takeaways

- **Simulation alone does not transfer.** My simulated rocks and sand look too different from Mars.
- **A little real data fixes most of the gap.** 10% of the real photos already scored 0.63.
- **Starting from simulation helps only when real photos are scarce.** With 144 real photos, starting from the simulation network beat starting from scratch, 0.52 against 0.48. With more photos it made no difference.
- **Rocks remain hard, at 0.08.** They are small, and few test photos contain any.

Watch it live with `.venv/bin/python scripts/show_real.py --live`.

## Getting started

### Requirements

Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic. A GPU is only needed for training.

### Build

    source /opt/ros/jazzy/setup.bash
    PYTHONPATH=src/mars_world:$PYTHONPATH python3 -m mars_world.generate --seed 7
    colcon build --symlink-install
    source install/setup.bash

### Run a whole mission

It starts by itself; the targets and the route show in RViz.

    ros2 launch mars_mission mission.launch.py        # energy:=15000 strategy:=best|nearest|ratio sand_slip:=2.0 position:=truth

### Choose goals yourself

In RViz, pick "Publish Point" and click ground that is already mapped.

    ros2 launch mars_perception explore.launch.py     # navigates by camera, starts with an empty map
    ros2 launch mars_nav nav.launch.py                # same, but given the true map

### Drive the rover by keyboard

Run teleop from a second terminal (source both setup files there too). Hold the key; the rover stops 1 s after the last command.

    ros2 launch mars_rover rover.launch.py            # add rviz:=true to see its sensors
    ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.3 -p turn:=0.4

### Another planet

`--seed` gives a new world, and `--random-look` gives new colours.

### Training environment

    uv venv --python /usr/bin/python3 --system-site-packages .venv
    uv pip install --python .venv/bin/python torch onnx numpy==1.26.4

### Re-record the demo

`scripts/record_demo.sh` (needs an X11 desktop), then `python3 scripts/make_demo.py`.

## Testing

### Unit tests

    (cd src/mars_world && python3 -m pytest -q)
    (cd src/mars_nav && python3 -m pytest -q)
    (cd src/mars_mission && python3 -m pytest -q)
    (cd src/mars_slam && python3 -m pytest -q)
    .venv/bin/python -m pytest -q training/test_real.py

### Checks in the simulator

    python3 scripts/verify_world.py     # runs Gazebo and compares it with ground truth
    python3 scripts/verify_rover.py     # drives the rover and measures it
    python3 scripts/verify_planner.py   # live planner, end to end
    python3 scripts/verify_drive.py     # autonomous trips, about 9 minutes; --short for one
    python3 scripts/verify_explore.py   # camera navigation on unseen worlds
    python3 scripts/verify_mission.py 4301 --strategy best nearest ratio    # whole missions; then scripts/plot_missions.py

### Benchmarks

    python3 scripts/benchmark_planner.py
    python3 scripts/benchmark_replan.py        # A* against D* Lite
    scripts/compare_slip.sh                    # learning slip against not learning, hours; then scripts/summarise_slip.py
    python3 scripts/benchmark_mission.py 40    # the three rules without Gazebo
    python3 scripts/record_drive.py 5001; python3 scripts/score_slam.py 5001   # SLAM on a recorded drive
    scripts/final_slam.sh                      # version 10 final numbers, about 2 hours
    scripts/real_grid.sh                       # version 11, real photos (fetch the data first: scripts/ai4mars_fetch.py)

The final numbers are kept in `data/*.txt`.

### Honest testing

Worlds and photos used for the final scores were never used to tune anything:

- the unseen-seed worlds;
- the frozen-code worlds 4121+, 4301+ and 5101+;
- the AI4Mars expert test set.

## Repository layout

    src/
      mars_world/        terrain generator and ground truth
      mars_rover/        rover model (URDF), Gazebo bridge, drive and sand nodes
      mars_perception/   segmenter and mapper nodes, terrain.onnx
      mars_nav/          costmap, A*, D* Lite, follower, slip
      mars_slam/         visual odometry, fusion, pose graph, slam node
      mars_mission/      energy, target choice, battery, mission launch
    training/            U-Net, training on simulated and real images
    scripts/             verification, benchmarks, plots, demo recording, data fetching
    docs/
      index.html         the interactive explainer (GitHub Pages)
      img/               figures and GIFs
      fonts/             the explainer's font (Archivo, SIL OFL)
      PLAN.md            plan and progress
    data/                generated data (only the *.txt result summaries are in git)

## Known limits

- **Simulation only.** No part has run on a real rover. The real-photo network is tested on photos only; it is not wired into the rover, because the simulated camera does not look like Curiosity's.
- **SLAM is given its start.** It is given the start position and heading, and the map is not redrawn after a loop closure.
- **Simple physics:**
  - Springs replace the differential of a real rover.
  - Wheels do not dig in.
  - Slippery sand follows a simple formula, the same one the rover assumes.
- **Simple sensor noise.** Noise is added to the image, depth and IMU with simple models.
- **Assumed numbers.** The energy constants are assumptions, and the science targets are taken from the true map.
- **It does not go and look.** The rover does not drive up to a narrow gap to inspect it. In one world this ended a mission with 0 points.
- **Rocks.** They are smooth ellipsoids in simulation, and the hardest class on real photos (0.08 IoU).

## Credits

- **AI4Mars** dataset: R. M. Swan, M. Ono, D. Atha et al., NASA JPL, CC-BY-4.0, [doi:10.5281/zenodo.15995036](https://doi.org/10.5281/zenodo.15995036). Used in version 11 and the figures and GIF built from it.
- **Archivo** typeface (Omnibus-Type), SIL Open Font License, used on the explainer page.
- **Software:** built on ROS 2 Jazzy, Gazebo Harmonic, PyTorch, ONNX, OpenCV, NumPy and SciPy.
