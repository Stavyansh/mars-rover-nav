"""Open the Mars world in Gazebo:  ros2 launch mars_world world.launch.py [gui:=false]"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression

from mars_world import world_dir


def generate_launch_description():
    world = world_dir() / "mars.sdf"
    gz = Path(get_package_share_directory("ros_gz_sim")) / "launch" / "gz_sim.launch.py"
    headless = PythonExpression(
        ["'' if '", LaunchConfiguration("gui"), "' == 'true' else '-s --headless-rendering '"])
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(gz)),
            launch_arguments={"gz_args": [headless, f"-r {world}"],
                              "on_exit_shutdown": "true"}.items()),
    ])
