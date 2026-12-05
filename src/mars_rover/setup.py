from glob import glob

from setuptools import setup

package = "mars_rover"
setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
        (f"share/{package}/launch", glob("launch/*.py")),
        (f"share/{package}/urdf", glob("urdf/*")),
        (f"share/{package}/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="anshu",
    maintainer_email="todo@example.com",
    description="Six-wheel rocker-bogie rover",
    license="MIT",
    entry_points={"console_scripts": ["drive = mars_rover.drive_node:main",
                                      "sand = mars_rover.sand_node:main"]},
)
