from glob import glob

from setuptools import setup

package = "mars_world"
setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
        (f"share/{package}/launch", glob("launch/*.py")),
        (f"share/{package}/worlds", glob("worlds/*.*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="anshu",
    maintainer_email="todo@example.com",
    description="Procedural Mars terrain with known ground truth",
    license="MIT",
    entry_points={"console_scripts": ["generate = mars_world.generate:main"]},
)
