# Lesson 9: what is worth the energy?

Files: `src/mars_mission/mars_mission/energy.py` (what driving costs), `mission.py` (which targets),
`battery_node.py`, `mission_node.py`.

![A mission](../img/mission.png)

## 1. The problem
Eight science targets, each worth some points, and a battery that cannot reach them all. Which
ones, in what order? This is the **orienteering problem**: a travelling salesman who cannot
afford to visit everyone.

## 2. What a metre costs

    force      = weight on Mars * (rolling resistance + sin(climb))
    wheel work = force * distance the WHEELS roll / motor efficiency
    plus 20 W for computer and heaters, every second, and 1.5 kJ to study a target

Slip hurts twice: the wheels roll further, and it takes longer.

`EnergyMap` first asks which **route** the planner would choose (lowest cost, so safe), then adds up
the **energy** along it. The lowest-energy route would give a number for a drive that never happens.
Ground not seen yet counts as average soil plus 35%.

## 3. Choosing
With eight targets there are only 256 possible sets, so the exact answer is affordable:

    best[S][j] = least energy to visit exactly the targets in S and finish at j

Build it up from small sets to large ones. Only the cheapest way to each (S, j) matters, because if
the cheapest is too expensive, all are. Then take the set with the most points. 8% of the battery is
kept in reserve. Two simple rules serve as comparison: nearest first, and most points per joule.

After every target it chooses again, with the battery and the map as they are now. It also chooses
again when the current target turns out to be unreachable or too expensive.

## 4. Results, part 1: no Gazebo, 40 worlds
Average points per mission. The simple energy model is also the truth here.

| Map | Battery | Best tour | Nearest first | Points per joule |
|---|---|---|---|---|
| Fully known | 10 kJ | 13.3 | 9.9 | 12.4 |
| Fully known | 15 kJ | 20.4 | 16.5 | 18.6 |
| Fully known | 22 kJ | 28.4 | 24.1 | 26.1 |
| Empty at the start | 10 kJ | 12.2 | 9.5 | 11.9 |
| Empty at the start | 15 kJ | 19.3 | 15.4 | 17.5 |
| Empty at the start | 22 kJ | 25.9 | 22.4 | 25.0 |

With a known map the best tour is never worse than the others; it is exact. With an empty map it
plans on guesses, and was worse than nearest first in 2 to 5 of 40 worlds and worse than points per joule in
5 to 9. No mission ran out of battery.

## 5. Results, part 2: the whole system in Gazebo
Six new worlds (4301-4306), 15 kJ, three rules, 18 missions. Camera, neural network, own map,
slippery sand, everything running.

- **Safe: 18 of 18.** Closest rock 0.62 m, worst tilt 26 degrees, never out of battery, and none
  stopped while a target was clearly still affordable.
- **Points: no clear winner.** Best tour 107, nearest first 103, points per joule 115 of 211.

The best tour won or tied in four of six worlds. It lost badly in world 4306: it set out for target B, spent
6.4 kJ, found that B could not be reached, and finished with 6 points against 17 and 18. An exact plan
on a guessed map is still a guess. Planning for the chance that a target is unreachable would be
the next improvement. Six worlds are also too few to rank the rules; the 40-world table is the better
evidence for the method, and this one for the system.

## 6. Bugs the full missions found
None of these showed up in unit tests.
1. **Gave up at once.** If the map showed no way through for a moment, the mission ended with 14 of 15 kJ
   unused. My check called that "ok" because nothing had crashed. It now waits 25 s for a better
   map, and the check fails a mission that leaves an affordable target behind.
2. **Parked beside a rock**, then slid into it while turning round. It now parks on the best ground
   within 1 m of the target.
3. The two slope bugs in lesson 8.

## 7. Known limits
- **Energy numbers are assumptions** of a plausible size, not measurements. The battery node and the
  planner use the same formula, so the planner's energy model is better than any real one would be.
- **The target list comes from the true map** (as if picked from satellite images), so every target
  lies on safe ground. It may still be unreachable.
- **It does not go and look.** World 4205 starts in a crater with two very narrow exits. Small map errors
  closed both, and the rover stood still and gave up with 0 points. Driving up to a gap to inspect
  it is not built.
- The rover does not have to come back to the start.
