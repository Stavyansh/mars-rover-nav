"""What driving costs, in joules. No ROS here.

    force to move   = weight * (rolling resistance + sin(climb))
    wheel work      = force * distance the WHEELS roll / motor efficiency
    plus a constant draw from computer, cameras and heaters, paid for every second

Slip hurts twice: the wheels roll further, and it takes longer. All constants are
assumptions of a plausible size, not measurements of a real rover.
"""
import numpy as np

WEIGHT = 46 * 3.71                 # N on Mars
RESIST = np.array([0.10, 0.25, 0.05])      # soil, sand, bedrock
EFFICIENCY = 0.5
IDLE = 20.0                        # W
SPEED = 0.42                       # m/s of wheel rolling, average including bends (0.5 is the top)
SCIENCE = 1500.0                   # J to study one target


def wheel_work(kind, climb, rolled):
    """J used by the motors while the wheels roll `rolled` metres. Downhill can cost nothing,
    but gives nothing back."""
    return np.maximum(RESIST[kind] + climb, 0) * WEIGHT / EFFICIENCY * abs(rolled)


def per_metre(kind, climb, rates):
    """Predicted J for one metre of real progress, with slip = rate * climb."""
    slip = np.clip(np.asarray(rates)[kind] * climb, -0.5, 0.8)
    rolled = 1 / (1 - slip)
    return wheel_work(kind, climb, rolled) + IDLE * rolled / SPEED
