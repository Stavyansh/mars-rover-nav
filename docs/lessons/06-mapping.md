# Lesson 6: building the map while driving

Files: `src/mars_perception/mars_perception/mapping.py` (the map), `mapper_node.py`,
`segmenter_node.py`, `launch/explore.launch.py`.

![True map and the map the rover built](../img/explored.png)

## 1. From pixel to map square
1. The network says what each pixel is.
2. The depth image says how far away it is. Pixel + depth = a 3D point seen from the camera.
3. TF knows where the camera was **at the moment the photo was taken**, so the point can be
   placed on the map. Using the pose "now" instead would smear the map while turning.
4. The point lands in a 25 cm square and casts a vote. Near points count more.

One frame is noisy. Hundreds of votes are not. A square is called rock if 35% of votes say
so, not 50%: missing a rock is worse than imagining one.

## 2. Realistic errors
The simulated camera is perfect, so we add errors. Image: 2% noise. Depth: error growing with distance
squared, about 3 cm at 3 m and 21 cm at 8 m, as in a small stereo camera. We ignore points beyond 8 m.

## 3. Slopes from a map with holes
Slope needs neighbouring heights, and some are unknown. Averaging over gaps gave slopes
up to 13 deg wrong. Fitting a small plane to whatever is known, worst case 2.7 deg.

## 4. Unknown ground
It costs 2.5 per metre: passable, but worse than good known ground. Make it forbidden and the rover never
leaves; make it cheap and it ignores what it has learned.

## 5. Results (simulated)
8 worlds the network never saw, 2 goals each, starting with an empty map. All 16 trips
arrived, about 560 m in total. Closest gap between a wheel and a rock it cannot climb: 0.30 m.

Of the ground it had seen, the rover's map marked as forbidden:
- 83 to 99% of true rock zones (per world),
- 78 to 99% of true steep zones,
- 1.6 to 5.7% of ground that was really safe.

I did not break down the misses. The scoring counts every square it has seen, including the
edge of the seen area, where a rock may still be out of view.

## 6. The failure that changed the rover
In the first round, 11 of 12 trips worked. In world 4005 the rover slid off its route and
into a rock. The map was right and the planner was right. The rover simply could not turn on that slope,
and nothing noticed it had left its route. Fixes:
- steered corner wheels (lesson 2);
- stop and replan when more than 0.7 m off the route;
- the planner also makes a new route if the rover drifts 0.45 m.

All six worlds were then run again, plus two new ones.

## 7. Still unrealistic
- The rover knows its exact position. Real rovers drift, and the map smears with them.
- Anything that is not one of the five trained classes may be mislabelled.
- Sand gripped like soil when this was measured. Lesson 8 makes it slippery.

## Try it

    ros2 launch mars_perception explore.launch.py

On another planet:

    PYTHONPATH=src/mars_world:$PYTHONPATH python3 -m mars_world.generate --seed 4002 --random-look --out data/w4002
    MARS_WORLD_DIR=data/w4002 ros2 launch mars_perception explore.launch.py
