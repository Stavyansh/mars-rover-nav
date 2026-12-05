# Lesson 8: feeling the ground

Files: `src/mars_nav/mars_nav/slip.py` (measure and learn), `slip_node.py`, `costmap.py` (what it
costs), `mars_rover/sand_node.py` (the simulator side: makes sand slippery).

![What the rover felt](../img/slip.png)

## 1. Why a camera is not enough
A camera says "sand, 10 degrees". It cannot say how slippery this sand is. The wheels can.

    slip = (distance the wheels rolled - distance really moved) / distance the wheels rolled

0 is perfect grip. 1 means the wheels spin and the rover stays where it is.

## 2. Slippery sand in the simulator
Gazebo has one friction for the whole ground. So `sand_node` looks up the true ground under each
wheel and tells Gazebo's WheelSlip plugin how much that wheel slips:

    slip = rate * sin(climb)        rate: 2.0 for normal sand, 0 for soil and bedrock

Measured with rate 2: 3 / 29 / 37 / 54% slip on climbs of 0 / 6 / 10 / 15 degrees. The formula
says 1 / 22 / 35 / 53%. Only `sand_node` knows the true rate. The rover starts by guessing 2.

## 3. Measure, then learn
- **SlipMeter** gives one reading for every 0.5 m the wheels roll. Shorter, and the 1 cm position
  noise dominates. Sharp turns are skipped.
- **GroundBelief** keeps one number and its uncertainty per ground type. Each reading pulls the
  number towards itself: hard when the rover is unsure, gently when it is sure. This is a Kalman
  filter with a single number in it.
- The new number changes the cost of **all** sand on the map, also sand not driven on yet. The
  planner then replans as in lesson 7.
- **TrapDetector**: two readings in a row above 80% mark a point 0.8 m ahead as if it were a rock.
- **Drift**: on a side slope the rover slides downhill. The follower compares where it points with
  where it goes, and steers against the difference.

With slip the wheels roll further for every metre gained, so the map uses

    cost = (1 + (slope / 12)^2 + 1 if sand) / (1 - slip)  + up to 3 near a rock or a steep edge

and forbids ground above 70% expected slip.

## 4. Four failures that taught the most
1. **A hidden ridge.** The rover measured about 100% slip on nearly flat sand. The simulator was
   right: a short ridge of up to 17 degrees stood just ahead of the wheels. One such reading must
   not change the belief about all sand, so surprises beyond 3 sigma are ignored. The trap detector
   handles the spot itself.
2. **5,057 routes in 418 seconds.** New routes started a little away from the rover, so the follower
   said "off route", which caused a new route, and so on. Routes now begin where the rover is.
3. **Learning made the rover bolder than it should be.** Going downhill the wheels slipped slightly
   forwards where the formula expects the opposite. The filter concluded "not slippery at all": the
   estimate fell to 0.1 when the truth was 2, and steep sand opened up on the map. In 580 recorded
   readings the old rule fell below half the truth in most runs on normal and slippery sand. Now it learns
   only when climbing 3 degrees or more, and the map may become more careful than the first guess,
   never less. When two kinds of mistake are not equally bad, build that into the rule.
4. **A 44 degree tilt.** Routes ran right along steep edges, because only rocks had a soft "keep
   away" cost. A small slide was enough to go over. Steep ground now has the same margin.

## 5. Does learning help? (simulated)
Five worlds with nothing tuned on them were used for a first comparison. It contained bug 3, so it
does not count; the final one ran on six new worlds (4121-4126), two trips each, with the code frozen.

| True sand | Rover | Arrived | Metres rolled above 60% slip |
|---|---|---|---|
| 1 (grippy) | learns | 12 of 12 | 0 |
| 1 | keeps its first guess | 12 of 12 | 0 |
| 2 (as guessed) | learns | 12 of 12 | 0 |
| 4 (very slippery) | learns | 9 of 11 | 10 |
| 4 | keeps its first guess | 11 of 12 | 42 |

(A rover that gets stuck does not start its second trip, hence 11. On the 11 trips both started:
9 arrived with learning, 10 without.)

- **It spun its wheels less** on very slippery sand. But 35 of the 42 metres come from one single trip
  that ended stuck, so this is thin evidence.
- **It did not arrive more often**, and distance and time changed by less than 2%. Closing more sand
  also closes ways through: one learning trip drove 107 m of detours and gave up.
- The learned value for truth 4 ended between 3.0 and 4.6, starting from 2.

So: the rover can measure how slippery sand is. That this makes it drive better is **not shown**.

## 6. Known limits
- The rule `slip = rate * sin(climb)` is in the simulator and in the rover. Real sand is not that tidy.
- Wheels do not dig in, and flat sand hardly slips.
- Position comes from the simulator with 1 cm noise. Measuring slip needs a position that does not
  depend on the wheels; a real rover gets it from its cameras.
