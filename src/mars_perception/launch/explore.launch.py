"""Everything, navigating only by camera:  ros2 launch mars_perception explore.launch.py

Options: gui:=false  rviz:=false  speed:=0.3
sand_slip:=4.0  makes sand more slippery; the rover is not told and has to find out
learn_slip:=false  keeps its first guess for ever
position:=truth  takes the position from the simulator instead of from SLAM
Another world: generate one with --out FOLDER, then set MARS_WORLD_DIR=FOLDER.
"""
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from mars_world import terrain as T, world_dir


def generate_launch_description():
    nav = Path(get_package_share_directory("mars_nav")) / "launch" / "nav.launch.py"
    sim_time = {"use_sim_time": True}
    names = ("gui", "rviz", "speed")

    def if_slam(yes, no):
        return PythonExpression([f"'{yes}' if '", LaunchConfiguration("position"), f"' == 'slam' else '{no}'"])
    # The landing spot is known: it is where the map begins. Nothing else is taken from the true map.
    ground = T.Terrain(np.load(world_dir() / "ground_truth.npz")["height"], None, []).height_at(*T.START)[0]
    start = [float(T.START[0]), float(T.START[1]), float(ground) + 0.42, 0.785]
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("speed", default_value="0.5"),
        DeclareLaunchArgument("sand_slip", default_value="2.0"),      # the simulator's secret
        DeclareLaunchArgument("learn_slip", default_value="true"),
        DeclareLaunchArgument("position", default_value="slam"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(nav)),
            launch_arguments={**{n: LaunchConfiguration(n) for n in names}, "map": "camera",
                              "true_tf": if_slam("ground_truth/tf", "tf")}.items()),
        Node(package="mars_slam", executable="slam", output="screen", parameters=[sim_time, {"start": start}],
             condition=IfCondition(if_slam("true", "false"))),
        Node(package="mars_perception", executable="segmenter", output="screen", parameters=[sim_time]),
        Node(package="mars_perception", executable="mapper", output="screen", parameters=[
            sim_time, {"learn_slip": ParameterValue(LaunchConfiguration("learn_slip"), value_type=bool)}]),
        Node(package="mars_nav", executable="slip", output="screen", parameters=[
            sim_time, {"frame": if_slam("odom", "map"),
                       "position_noise": ParameterValue(if_slam("0.0", "0.01"), value_type=float)}]),
    ])
