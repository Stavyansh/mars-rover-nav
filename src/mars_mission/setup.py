from glob import glob

from setuptools import setup

package = "mars_mission"
setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
        (f"share/{package}/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="anshu",
    maintainer_email="todo@example.com",
    description="Science targets and energy budget",
    license="MIT",
    entry_points={"console_scripts": ["battery = mars_mission.battery_node:main",
                                      "mission = mars_mission.mission_node:main"]},
)
