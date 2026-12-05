"""Costmap <-> ROS messages."""
import array

import numpy as np
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from mars_world import terrain as T

from . import costmap

# "Latched": a late subscriber (RViz opened afterwards) still gets the last message.
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def grid_msg(cost, stamp, known=None):
    m = OccupancyGrid(header=Header(frame_id="map", stamp=stamp))
    m.info.resolution = T.CELL
    m.info.width = m.info.height = T.N
    # A grid message gives the corner of the first cell; our x, y are cell centres.
    m.info.origin.position.x = T.X_MIN - T.CELL / 2
    m.info.origin.position.y = T.Y_MIN - T.CELL / 2
    m.info.origin.orientation.w = 1.0
    m.data = array.array("b", costmap.encode(cost, known).tobytes())
    return m


def grid_cost(m):
    return costmap.decode(np.array(m.data, np.int8).reshape(m.info.height, m.info.width))


def cloud_msg(cost, height, stamp, known=None):
    """Ground coloured by cost: pale = easy, dark blue = hard, red = forbidden."""
    bad = ~np.isfinite(cost)
    level = np.clip((np.where(bad, 1, cost) - 1) / 7, 0, 1)
    light, dark = np.array([205, 226, 251]), np.array([13, 54, 107])
    rgb = (light + level[..., None] * (dark - light)).astype(np.uint32)
    rgb[bad] = (227, 73, 72)
    X, Y = T.grid()
    use = np.ones(cost.shape, bool) if known is None else known
    pts = np.zeros(int(use.sum()), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("rgb", "u4")])
    pts["x"], pts["y"], pts["z"] = X[use], Y[use], height[use] + 0.02
    pts["rgb"] = (rgb[..., 0] << 16 | rgb[..., 1] << 8 | rgb[..., 2])[use]
    fields = [PointField(name=n, offset=4 * i, count=1,
                         datatype=PointField.UINT32 if n == "rgb" else PointField.FLOAT32)
              for i, n in enumerate(("x", "y", "z", "rgb"))]
    return point_cloud2.create_cloud(Header(frame_id="map", stamp=stamp), fields, pts)
