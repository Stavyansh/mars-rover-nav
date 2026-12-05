# Mars rover autonomous navigation (simulation)

Status: all 11 stages done. Given science targets and a battery, the rover chooses which are worth visiting, works out its own position (SLAM), labels terrain with a neural network (also tested on real Curiosity photos), builds its own map, feels how slippery sand is, and plans and replans its way there. Simulation only.

![Demo: one full mission, 6x speed](docs/img/demo.gif)

**Sped up 6x.** One full mission (simulated): Gazebo on the left; on the right, the camera with the AI's terrain classes, and the map the rover builds as it drives. The top line is the mission's own decisions. [Full-quality video (68 s, 3x speed)](docs/demo.mp4). Re-record it with `scripts/record_demo.sh` (needs an X11 desktop), then `python3 scripts/make_demo.py`.

Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic.

    source /opt/ros/jazzy/setup.bash
    PYTHONPATH=src/mars_world:$PYTHONPATH python3 -m mars_world.generate --seed 7
    colcon build --symlink-install
    source install/setup.bash
    ros2 launch mars_rover rover.launch.py            # add rviz:=true to see its sensors

Launch a whole mission (it starts by itself; targets and route show in RViz):

    ros2 launch mars_mission mission.launch.py        # energy:=15000 strategy:=best|nearest|ratio sand_slip:=2.0

![A mission](docs/img/mission.png)

In Gazebo, 18 of 18 missions on six new worlds ended safely. The exact planner collected 107 of 211 points, "nearest first" 103 and "most points per joule" 115, so no clear winner there. Without Gazebo, over 40 worlds and 15 kJ, it averaged 19.3 against 15.4 and 17.5 points. Details and limits: [lesson 9](docs/lessons/09-mission.md).

Or choose goals yourself: pick "Publish Point" in RViz and click ground that is already mapped:

    ros2 launch mars_perception explore.launch.py     # navigates by camera, starts with an empty map
    ros2 launch mars_nav nav.launch.py                # same, but given the true map

The rover finds its own position from camera, IMU and wheels (add `position:=truth` to use the simulator's instead). On four new recorded drives of 135 to 212 m the worst error was 0.12 to 1.02 m; in missions 0.11 m on average. 5 of 6 missions passed, the same as with the true position. Details and limits: [lesson 10](docs/lessons/10-slam.md).

![SLAM position error](docs/img/slam.png)

On real Curiosity photos (AI4Mars, NASA JPL, CC-BY-4.0, [doi:10.5281/zenodo.15995036](https://doi.org/10.5281/zenodo.15995036)), the simulation-trained network scores only 0.22 mean IoU on the expert test set. Trained on real labels, it scores 0.64. Starting from the simulation weights helped only when real labels were scarce: with 144 photos it scored 0.52 against 0.48, over 3 random subsets. Rocks stay hard, at 0.08. Details and limits: [lesson 11](docs/lessons/11-real-mars.md).

![Real Mars photos and the networks' labels](docs/img/real.png)

![Map built by camera](docs/img/explored.png)
![What the network sees](docs/img/segmentation.png)

Drive by keyboard, from a second terminal (source both setup files there too). Hold the key; the rover stops 1 s after the last command:

    ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.3 -p turn:=0.4

Checks:

    (cd src/mars_world && python3 -m pytest -q)
    (cd src/mars_nav && python3 -m pytest -q)
    (cd src/mars_mission && python3 -m pytest -q)
    (cd src/mars_slam && python3 -m pytest -q)
    python3 scripts/verify_world.py     # runs Gazebo and compares it with ground truth
    python3 scripts/verify_rover.py     # drives the rover and measures it
    python3 scripts/verify_planner.py   # live planner, end to end
    python3 scripts/benchmark_planner.py
    python3 scripts/verify_drive.py     # autonomous trips, about 9 minutes; --short for one
    python3 scripts/verify_explore.py   # camera navigation on unseen worlds
    python3 scripts/benchmark_replan.py # A* against D* Lite
    scripts/compare_slip.sh             # learning slip against not learning, hours; then scripts/summarise_slip.py
    python3 scripts/verify_mission.py 4301 --strategy best nearest ratio    # whole missions; then scripts/plot_missions.py
    python3 scripts/benchmark_mission.py 40    # the three rules without Gazebo
    python3 scripts/record_drive.py 5001; python3 scripts/score_slam.py 5001   # SLAM on a recorded drive
    scripts/final_slam.sh                      # stage 10 final numbers, about 2 hours
    .venv/bin/python -m pytest -q training/test_real.py; scripts/real_grid.sh   # stage 11, real photos (fetch first, see lesson 11)

Lessons: [1. The world](docs/lessons/01-world.md), [2. The rover](docs/lessons/02-rover.md), [3. Planning](docs/lessons/03-planning.md), [4. Driving](docs/lessons/04-driving.md), [5. Seeing](docs/lessons/05-seeing.md), [6. Mapping](docs/lessons/06-mapping.md), [7. Replanning](docs/lessons/07-replanning.md), [8. Slip](docs/lessons/08-slip.md), [9. Mission](docs/lessons/09-mission.md), [10. SLAM](docs/lessons/10-slam.md), [11. Real Mars photos](docs/lessons/11-real-mars.md)
