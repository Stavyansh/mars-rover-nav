"""Part of the SIMULATOR, not of the rover's brain: makes sand slippery.

Gazebo has one friction for the whole ground. This node looks up the true ground under each
wheel and tells Gazebo how much that wheel slips there. Nothing here is told to the rover.

Slip model: a wheel slips in proportion to how hard it must push compared to its load, so
    slip = (wheel speed - real speed) / wheel speed = SLIPPERINESS * sin(slope uphill)
Slipperiness 2 means 35% slip on a 10 degree climb. Real sand is more complicated.
"""
import numpy as np
import rclpy
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.wheel_slip_parameters_cmd_pb2 import WheelSlipParametersCmd
from gz.transport13 import Node as GzNode
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from scipy.spatial.transform import Rotation

from mars_world import terrain as T, world_dir

from .drive import WHEELS


class SandNode(Node):
    def __init__(self):
        super().__init__("sand")
        # Slipperiness of soil, sand, bedrock.
        self.slip = [self.declare_parameter(n, d).value for n, d in
                     (("soil_slip", 0.0), ("sand_slip", 2.0), ("bedrock_slip", 0.0))]
        self.label = np.load(world_dir() / "ground_truth.npz")["label"]
        self.gz, self.now = GzNode(), {n: 0.0 for n in WHEELS}
        self.create_subscription(Odometry, "ground_truth/odom", self.on_pose, 1)

    def on_pose(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        for n, (x, y) in WHEELS.items():
            wx, wy = (R @ [x, y, -0.4])[:2] + (p.x, p.y)
            r, c = np.clip([round((wy - T.Y_MIN) / T.CELL), round((wx - T.X_MIN) / T.CELL)], 0, T.N - 1)
            want = float(self.slip[self.label[r, c]])
            if want != self.now[n] and self.send(f"{n}_wheel", want):
                self.now[n] = want

    def send(self, link, value):
        cmd = WheelSlipParametersCmd()
        cmd.entity.name, cmd.entity.type = link, Entity.LINK
        cmd.slip_compliance_lateral = cmd.slip_compliance_longitudinal = value
        ok, reply = self.gz.request("/world/mars/wheel_slip", cmd, WheelSlipParametersCmd, Boolean, 1000)
        if not (ok and reply.data):
            self.get_logger().error("Gazebo did not accept the wheel slip", throttle_duration_sec=5.0)
        return ok and reply.data


def main():
    rclpy.init()
    try:
        rclpy.spin(SandNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
