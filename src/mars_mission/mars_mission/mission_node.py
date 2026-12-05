"""Chooses the next science target and sends it to the route planner.

in : /costmap, /terrain (height and ground type as the camera saw them), /ground_belief,
     /battery, /nav_status, rover pose
out: /goal_pose, /science_use, /mission (text), /targets (markers for RViz)
"""
import json

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Float32MultiArray, String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from mars_nav import costmap, ros_maps
from mars_world import terrain as T, world_dir

from . import energy
from .mission import EnergyMap, Mission, Target, make_targets, parking_spot

STUDY = 5.0                # s standing at a target
NO_ROUTE = 25.0            # s without a route before giving a target up, or the whole mission


def wish_list(seed):
    """Stands in for scientists picking places on satellite images. This, and drawing the
    posts in RViz, is all that this node uses the true map for."""
    w = np.load(world_dir() / "ground_truth.npz")
    true = costmap.build(w["height"], w["label"], w["rocks"])
    return make_targets(T.Terrain(w["height"], w["label"], []), np.isfinite(true.cost), seed=seed)


class MissionNode(Node):
    def __init__(self):
        super().__init__("mission")
        path = self.declare_parameter("targets", "").value
        seed = self.declare_parameter("target_seed", 7).value
        self.targets = [Target(**t) for t in json.load(open(path))] if path else wish_list(seed)
        self.how = self.declare_parameter("strategy", "best").value
        self.mission = self.cost = self.terrain = self.battery = None
        self.rates, self.conv = costmap.SLIP_RATES, CvBridge()
        self.sent = self.sent_at = self.cancelled_at = self.study_until = self.start_energy = None
        self.over, self.failed, self.nothing_since, self.spot = False, set(), None, None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.goal = self.create_publisher(PoseStamped, "goal_pose", 1)
        self.use = self.create_publisher(Float32, "science_use", 10)
        self.text = self.create_publisher(String, "mission", ros_maps.LATCHED)
        self.marks = self.create_publisher(MarkerArray, "targets", ros_maps.LATCHED)
        self.create_subscription(OccupancyGrid, "costmap", lambda m: setattr(self, "cost", m), ros_maps.LATCHED)
        self.create_subscription(Image, "terrain", lambda m: setattr(self, "terrain", m), ros_maps.LATCHED)
        self.create_subscription(Float32MultiArray, "ground_belief",
                                 lambda m: setattr(self, "rates", list(m.data[:3])), ros_maps.LATCHED)
        self.create_subscription(Float32, "battery", lambda m: setattr(self, "battery", m.data), 1)
        self.create_subscription(String, "nav_status", self.on_status, 10)
        self.create_timer(2.0, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def say(self, text):
        self.text.publish(String(data=text))
        self.get_logger().info(text)

    def on_status(self, m):
        if self.sent is None or self.study_until is not None:
            return
        if m.data == "driving":
            self.cancelled_at = None
        elif m.data == "cancelled":
            self.cancelled_at = self.now()             # often only a pause to look for a way round
        elif m.data == "arrived":
            self.use.publish(Float32(data=energy.SCIENCE))
            self.study_until = self.now() + STUDY
            self.say(f"studying {self.sent}")
        elif m.data in ("stuck", "lost", "tilted"):
            self.give_up(m.data)

    def give_up(self, why):
        self.say(f"giving up on {self.sent}: {why}")
        self.failed.add(self.sent)
        self.mission.finished(self.sent, False)
        self.sent = self.cancelled_at = None

    def where(self):
        t = self.tf.lookup_transform("map", "base_link", Time()).transform.translation
        return costmap.to_cell(t.x, t.y)

    def tick(self):
        if None in (self.cost, self.terrain, self.battery) or self.over:
            return
        if self.mission is None:
            self.start_energy = self.battery
            self.mission = Mission(self.targets, self.battery, self.how)
        if self.battery <= 0:
            self.end("battery empty")
            return
        if self.study_until is not None:
            if self.now() < self.study_until:
                return
            self.mission.finished(self.sent, True)
            self.sent = self.study_until = None
        if self.cancelled_at is not None and self.now() - self.cancelled_at > NO_ROUTE:
            self.give_up("no route")
        try:
            here = self.where()
        except TransformException:
            return
        layers = self.conv.imgmsg_to_cv2(self.terrain, "passthrough")
        cost = ros_maps.grid_cost(self.cost)
        emap = EnergyMap(cost, layers[..., 0].astype(float), layers[..., 1].astype(int), self.rates)
        before = self.mission.current
        t = self.mission.think(emap, here, self.battery)
        if t is None:
            # Too expensive stays too expensive. "No way there" is often one wrongly mapped
            # cell that the next few camera images correct, so wait for those.
            if self.nothing_since is None:
                self.nothing_since = self.now()
            if not self.mission.blocked or self.now() - self.nothing_since > NO_ROUTE:
                self.end("nothing left that is affordable and reachable")
            elif self.sent:
                self.say(f"no way to any target right now (was {self.sent}): waiting for a better map")
                self.sent = self.cancelled_at = None         # so that the goal is sent again
            return
        self.nothing_since = None
        # Chosen again all the time: the ground around a target is only seen on the way there.
        new = t.name != self.sent
        spot = parking_spot(cost, t.x, t.y, None if new else self.spot)
        if new:
            self.say(f"{self.mission.why}{' (was ' + before + ')' if before else ''}: going to {t.name}, plan "
                     f"{' > '.join(self.mission.order)}, battery {self.battery/1000:.1f} kJ")
            self.sent, self.cancelled_at = t.name, None
        if spot and (new or spot != self.spot):
            self.spot = spot
            x, y = costmap.to_world([spot])[0]
            msg = PoseStamped()
            msg.header.frame_id = "map"
            msg.pose.position.x, msg.pose.position.y, msg.pose.orientation.w = float(x), float(y), 1.0
            self.goal.publish(msg)
        self.draw()

    def end(self, why):
        self.over, self.sent = True, None
        m = self.mission
        total = sum(t.value for t in self.targets)
        self.say(f"mission over ({why}): visited {' > '.join(m.visited) or 'nothing'}, "
                 f"value {m.value:.0f} of {total:.0f}, {self.battery/1000:.1f} kJ left")
        self.draw()

    def draw(self):
        out = MarkerArray()
        for i, t in enumerate(self.targets):
            done, plan = t.name in self.mission.visited, self.mission.order
            rgb = ((0.2, 0.9, 0.3) if done else (0.9, 0.2, 0.2) if t.name in self.failed else
                   (1.0, 0.8, 0.1) if t.name in plan else (0.6, 0.6, 0.6))
            z = float(self.ground(t.x, t.y))
            for kind, dz, size in ((Marker.CYLINDER, 0.75, (0.25, 0.25, 1.5)), (Marker.TEXT_VIEW_FACING, 2.1, (0, 0, 0.9))):
                k = Marker(type=kind, id=2 * i + (kind != Marker.CYLINDER), ns="targets")
                k.header.frame_id = "map"
                k.pose.position.x, k.pose.position.y, k.pose.position.z = t.x, t.y, z + dz
                k.pose.orientation.w = 1.0
                k.scale.x, k.scale.y, k.scale.z = map(float, size)
                k.color.r, k.color.g, k.color.b, k.color.a = *rgb, 0.9
                k.text = f"{t.name}: {t.value:.0f}" + (" done" if done else "")
                out.markers.append(k)
        self.marks.publish(out)

    def ground(self, x, y):
        """Only to draw the posts at the right height."""
        if not hasattr(self, "true"):
            self.true = T.Terrain(np.load(world_dir() / "ground_truth.npz")["height"], None, [])
        return self.true.height_at(x, y)[0]


def main():
    rclpy.init()
    try:
        rclpy.spin(MissionNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
