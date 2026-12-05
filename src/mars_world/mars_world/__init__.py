import os
from pathlib import Path


def world_dir():
    """Folder of the world in use. Set MARS_WORLD_DIR to run on another generated one."""
    if os.environ.get("MARS_WORLD_DIR"):
        return Path(os.environ["MARS_WORLD_DIR"]).resolve()
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory("mars_world")) / "worlds"
