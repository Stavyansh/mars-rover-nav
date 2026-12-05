# Lesson 2: the rover

Files: `src/mars_rover/urdf/rover.urdf.xacro` (body), `config/bridge.yaml` (wiring),
`launch/rover.launch.py` (start everything).

## 1. A robot is links and joints
A **link** is a rigid part. A **joint** connects two links and says how they may move:
`fixed` (camera on mast), `revolute` (hinge with limits), `continuous` (wheel).
Together they form a tree starting at `base_link`. URDF is the file format; xacro adds
variables and macros to it, so we describe one wheel once and use it six times.

Each link can have three descriptions:
- **visual**: what you see. Physics ignores it.
- **collision**: what touches things. Kept simple for speed.
- **inertial**: mass, and how hard it is to spin. Wrong values make simulations explode.

## 2. Rocker-bogie suspension
Each side has a **rocker** (big arm: front wheel at one end, bogie at the other) and a
**bogie** (small arm: middle and rear wheels). No motors; they just follow the ground,
so all six wheels stay in contact.

Load sharing is a see-saw. The front wheel is 0.50 m ahead of the pivot; the bogie is
0.25 m behind it and carries two wheels. 1 x 0.50 = 2 x 0.25, so each wheel carries
about the same load.

Real rovers have a differential bar that holds the body at the average of both rockers.
I found no sign that our physics engine supports coupled joints, so we use equal springs
instead. Cost: the springs shift some load between wheels on uneven ground.

## 3. Driving: one message, ten motors
Everything that ever drives the rover (you, later the AI) sends one message, `/cmd_vel`:
forward speed `v` and turn rate `w`. `drive.py` turns it into six wheel speeds and four
steering angles. When the body moves with `v` and `w`, the point (x, y) on it moves with

    (v - w*y,  w*x)

so each corner wheel is turned to face exactly that direction. It waits for the wheels to
point the right way before rolling. If no command arrives for 1 s, the rover stops.

**Why steered corners?** The first version had fixed wheels and turned like a tank. That
passed every test on flat ground. In stage 6 the rover was told to turn left on a hillside,
did not, and drove into a rock. Measured turn rate / commanded turn rate, worst direction:

| Slope (simulated) | Tank steering | Steered corners |
|---|---|---|
| flat | 0.99 | 1.02 |
| 14 deg | 0.00 | 0.89 |
| 20 deg | 0.00 | 0.95 |

Tank steering drags wheels sideways, which uses grip. Holding still on a hill uses grip too, and
there was not enough for both. Real Mars rovers steer their corner wheels.

## 4. Topics and the bridge
Gazebo and ROS have separate message systems. `bridge.yaml` lists what crosses over.

| Topic | Meaning |
|---|---|
| `/cmd_vel` | command in |
| `/camera/image`, `/camera/depth` | colour; metres per pixel |
| `/imu` | rotation rate, acceleration |
| `/joint_states` | wheel and suspension angles |
| `/odom/wheel` | position guessed by counting wheel turns |
| `/ground_truth/odom` | true position, from the simulator |

## 5. Frames (TF)
"2 m ahead" needs "ahead of what?" Every part has its own axes, and TF stores how they
relate: `map -> base_link -> camera_link -> camera_optical_frame`. A camera pixel with
depth becomes a point in the camera frame, and TF carries it to the map.
Trap: robots use x forward, z up; cameras use z forward, y down.
That is why there are two camera frames at the same place.

## 6. What we measured (simulated, seed 7)

| Test | Result |
|---|---|
| Ride height | 0.420 m, design 0.42 |
| Straight 1.8 m | wheel odometry matches truth |
| Depth camera vs true map, under 12 m | 0.4 mm RMS (this camera has no noise) |
| Turning on the spot, flat pad | turns 6 to 13% more than the wheels report |
| Vertical step | clears 10 cm, stuck at 12 cm |
| Hills | climbs all tested, up to 30 deg, upright, at most 4% slip |

**Turning.** The wheels are 16 cm wide and do not roll about one exact point, which is the
likely reason for the extra rotation. The route follower measures the real heading, so it corrects for it.

**Steps.** My first target, 15 cm, was a guess and failed. 15 cm is the wheel radius,
so the wheel pushes flat against a wall. The planner must treat anything over 10 cm as
an obstacle, and that includes nearly every rock in our world.

**Hills are too easy.** Hard ground with steady grip, even on "sand". Do not trust the
30 degree result on sand until stage 8 adds slip.

## Try it
With the rover running, in another terminal (source both setup files first):

    ros2 topic list
    ros2 topic echo /ground_truth/odom --once
    ros2 topic hz /camera/image
    ros2 run tf2_ros tf2_echo map camera_link

Then spin for a while and compare `/odom/wheel` with `/ground_truth/odom`.
