from glob import glob

from setuptools import setup

package = "mars_perception"
setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
        (f"share/{package}/launch", glob("launch/*.py")),
        (f"share/{package}/models", glob("models/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="anshu",
    maintainer_email="todo@example.com",
    description="Terrain segmentation and camera-built costmap",
    license="MIT",
    entry_points={"console_scripts": ["segmenter = mars_perception.segmenter_node:main",
                                      "mapper = mars_perception.mapper_node:main"]},
)
