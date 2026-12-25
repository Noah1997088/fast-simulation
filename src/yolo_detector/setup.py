from setuptools import setup

package_name = "yolo_detector"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="noah",
    maintainer_email="noah@example.com",
    description="YOLOv8 detector node",
    license="MIT",
    entry_points={
        "console_scripts": [
            "detector = yolo_detector.detector_node:main",
        ],
    },
)
