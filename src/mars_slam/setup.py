from setuptools import setup

package = "mars_slam"
setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="anshu",
    maintainer_email="todo@example.com",
    description="The rover finds its own position: visual odometry, IMU, wheels and loop closure",
    license="MIT",
    entry_points={"console_scripts": ["slam = mars_slam.slam_node:main"]},
)
