# Lesson 1: the world

## Who does what
- **Gazebo** is the fake planet: gravity, contact, cameras. It knows nothing of AI.
- **ROS 2** is the nervous system: separate programs (nodes) sending messages on
  named channels (topics). On a real rover Gazebo disappears and the nodes stay.
- **Python files we write** are the brain.

## How the terrain is made (`terrain.py`, function `generate`)
1. *Shape.* Random numbers blurred by different amounts give bumps of different
   widths. Adding big hills + medium bumps + fine roughness is "fractal noise".
   Craters are a parabola inside a radius and a raised rim outside.
2. *Material.* Low places collect sand, high places expose bedrock, plus some noise.
3. *Landing pad.* Blended flat so the rover never spawns tilted.
4. *Rocks.* Sizes follow a Pareto distribution: many small, few large.

The same seed always gives the same planet. Different seeds give planets the neural
network has never seen, which is how we will test it honestly.

## One rule to memorise
`array[row, col]` means `x = X_MIN + col*CELL`, `y = Y_MIN + row*CELL`.
Row is **y**, and row 0 is **south**. Images put row 0 at the **top**, so we flip once,
only when saving a PNG. Mixed-up axes are among the commonest robotics mapping bugs.

## Why ground truth matters
We keep the exact height and type of every point (`ground_truth.npz`). The rover may
not look at it when driving for real; we use it to *score* the rover.

## The bug we caught
We asked Gazebo for 64 m. Its physics terrain was 63.75 m wide: 257 points have 256
gaps, and it divided by 257. Ground near the edges sat about 12 cm away from where our
map said. Asking for 64.25 m cancels it. The visual terrain never had the problem, so
by eye everything looked fine.

| Simulated, seed 7 | Before | After |
|---|---|---|
| Physics height error, RMS | 25.8 mm | 0.9 mm |
| Physics height error, worst of 40 | 142.1 mm | 2.4 mm |
| Visual surface error, RMS | not measured | 0.8 mm |

The probe balls also changed from 5 cm to 10 cm radius between those runs, so the
drop is not purely due to the scale fix. The terrain width is direct evidence of the
fix: Gazebo's log went from +/-31.8755 m to +/-32 m.

## Try it
1. Change `--seed`, regenerate, rebuild, relaunch.
2. In `generate`, change 0.9 (hill height) to 2.0. What happens to the slope numbers?
3. Make a third crater.
