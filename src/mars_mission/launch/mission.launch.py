"""The whole project:  ros2 launch mars_mission mission.launch.py

The rover gets a list of science targets and a battery, and decides by itself.
Options: target_seed:=3 (another list)  targets:=FILE.json (your own: [{"name","x","y","value"}, ...])
         energy:=15000 (J)  strategy:=best|nearest|ratio  sand_slip:=4.0  gui:=false  rviz:=false
         position:=truth (the simulator's position instead of SLAM)
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    explore = Path(get_package_share_directory("mars_perception")) / "launch" / "explore.launch.py"
    sim_time = {"use_sim_time": True}
    return LaunchDescription([
        DeclareLaunchArgument("energy", default_value="15000.0"),
        DeclareLaunchArgument("strategy", default_value="best"),
        DeclareLaunchArgument("target_seed", default_value="7"),
        DeclareLaunchArgument("targets", default_value=""),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(explore))),
        Node(package="mars_mission", executable="battery", output="screen", parameters=[
            sim_time, {"energy": ParameterValue(LaunchConfiguration("energy"), value_type=float)}]),
        Node(package="mars_mission", executable="mission", output="screen", parameters=[
            sim_time, {
                "strategy": LaunchConfiguration("strategy"),
                "targets": ParameterValue(LaunchConfiguration("targets"), value_type=str),
                "target_seed": ParameterValue(LaunchConfiguration("target_seed"), value_type=int)}]),
    ])
