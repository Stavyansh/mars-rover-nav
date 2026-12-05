"""World + rover + ROS bridge.

ros2 launch mars_rover rover.launch.py              Gazebo window
ros2 launch mars_rover rover.launch.py rviz:=true   also show what the robot senses
ros2 launch mars_rover rover.launch.py gui:=false   no window (tests)
sand_slip:=2.0 sets how slippery sand is (0 = grips like soil)
"""
from pathlib import Path

import numpy as np
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from mars_world import terrain as T, world_dir


def generate_launch_description():
    here = Path(get_package_share_directory("mars_rover"))
    world = Path(get_package_share_directory("mars_world"))
    urdf = xacro.process_file(str(here / "urdf" / "rover.urdf.xacro")).toxml()

    # Spawn on the landing pad, a few cm up so the wheels settle onto the ground.
    height = np.load(world_dir() / "ground_truth.npz")["height"]
    x, y = T.START
    ground = T.Terrain(height, None, []).height_at(x, y)[0]
    z = ground + 0.42 + 0.05
    sim_time = {"use_sim_time": True}

    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("sand_slip", default_value="2.0"),
        # Where the simulator's own map -> base_link goes. mars_slam sends it aside to use its own.
        DeclareLaunchArgument("true_tf", default_value="tf"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(world / "launch" / "world.launch.py")),
            launch_arguments={"gui": LaunchConfiguration("gui")}.items()),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}, sim_time]),
        Node(package="ros_gz_sim", executable="create", output="screen",
             arguments=["-world", "mars", "-name", "rover", "-topic", "robot_description",
                        "-x", str(x), "-y", str(y), "-z", f"{z:.3f}", "-Y", "0.785"]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             parameters=[{"config_file": str(here / "config" / "bridge.yaml")}, sim_time],
             remappings=[("tf", LaunchConfiguration("true_tf"))]),
        Node(package="mars_rover", executable="drive", output="screen", parameters=[sim_time]),
        Node(package="mars_rover", executable="sand", output="screen", parameters=[
            sim_time, {"sand_slip": ParameterValue(LaunchConfiguration("sand_slip"), value_type=float)}]),
        Node(package="rviz2", executable="rviz2", condition=IfCondition(LaunchConfiguration("rviz")),
             arguments=["-d", str(here / "config" / "rover.rviz")], parameters=[sim_time]),
    ])
