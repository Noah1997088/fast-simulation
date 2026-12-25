from setuptools import find_packages, setup

package_name = "demo2_baseline"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="noah",
    maintainer_email="noah@example.com",
    description="Deterministic V1 baseline for the Demo2 pick-and-place simulation.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mission_node = demo2_baseline.mission_node:main",
            "mission_cli = demo2_baseline.mission_cli:main",
        ],
    },
)
