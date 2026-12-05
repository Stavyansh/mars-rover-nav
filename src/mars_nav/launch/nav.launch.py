"""World + rover + planner + follower + RViz:  ros2 launch mars_nav nav.launch.py

This uses the simulator's true map. To navigate by camera, launch
mars_perception explore.launch.py instead.

Options: gui:=false  rviz:=false  drive:=false (plan only)  speed:=0.3"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    here = Path(get_package_share_directory("mars_nav"))
    rover = Path(get_package_share_directory("mars_rover")) / "launch" / "rover.launch.py"
    sim_time = {"use_sim_time": True}
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("drive", default_value="true"),
        DeclareLaunchArgument("map", default_value="truth"),
        DeclareLaunchArgument("speed", default_value="0.5"),
        DeclareLaunchArgument("rviz_config", default_value=str(here / "config" / "nav.rviz")),
        # Grouped so that turning off the rover's own RViz does not turn off ours.
        GroupAction([IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(rover)),
            launch_arguments={"gui": LaunchConfiguration("gui"), "rviz": "false"}.items())]),
        Node(package="mars_nav", executable="planner", output="screen",
             parameters=[sim_time, {"map": LaunchConfiguration("map")}]),
        Node(package="mars_nav", executable="follower", output="screen",
             condition=IfCondition(LaunchConfiguration("drive")),
             parameters=[sim_time, {"speed": ParameterValue(LaunchConfiguration("speed"), value_type=float)}]),
        Node(package="rviz2", executable="rviz2", condition=IfCondition(LaunchConfiguration("rviz")),
             arguments=["-d", LaunchConfiguration("rviz_config")], parameters=[sim_time]),
    ])
