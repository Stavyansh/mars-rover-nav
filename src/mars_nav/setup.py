from glob import glob

from setuptools import setup

package = "mars_nav"
setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
        (f"share/{package}/launch", glob("launch/*.py")),
        (f"share/{package}/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="anshu",
    maintainer_email="todo@example.com",
    description="Traversability costmap and path planning",
    license="MIT",
    entry_points={"console_scripts": ["planner = mars_nav.planner_node:main",
                                      "slip = mars_nav.slip_node:main",
                                      "follower = mars_nav.follower_node:main"]},
)
