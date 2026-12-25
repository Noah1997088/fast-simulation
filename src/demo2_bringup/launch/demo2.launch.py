import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, TimerAction
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from demo2_bringup.world_builder import build_world


def generate_launch_description():
    bringup_share = get_package_share_directory("demo2_bringup")
    description_share = get_package_share_directory("demo2_description")
    scene_path = os.path.join(bringup_share, "config", "scene.yaml")
    xacro_path = os.path.join(description_share, "urdf", "demo2_robot.urdf.xacro")

    with open(scene_path, "r", encoding="utf-8") as scene_file:
        scene = yaml.safe_load(scene_file)

    world_path = os.path.join(tempfile.gettempdir(), "demo2_scene.world")
    with open(world_path, "w", encoding="utf-8") as world_file:
        world_file.write(build_world(scene))

    robot_home = scene["robot"]["home"]
    default_cup = scene["task"]["default_cup"]
    default_plate = scene["task"]["default_plate"]
    default_arm = scene["robot"]["active_arm"]

    gui_arg = DeclareLaunchArgument("gui", default_value="true")
    auto_start_arg = DeclareLaunchArgument("auto_start", default_value="true")
    use_sim_time_arg = DeclareLaunchArgument("use_sim_time", default_value="true")
    active_arm_arg = DeclareLaunchArgument("active_arm", default_value=default_arm)
    target_cup_arg = DeclareLaunchArgument("target_cup", default_value=default_cup)
    target_plate_arg = DeclareLaunchArgument("target_plate", default_value=default_plate)

    robot_description = ParameterValue(Command(["xacro ", xacro_path]), value_type=str)
    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)

    def launch_gazebo(context):
        gui = LaunchConfiguration("gui").perform(context).strip().lower()
        executable = "gazebo" if gui in ("1", "true", "yes", "on") else "gzserver"
        return [
            ExecuteProcess(
                cmd=[
                    executable,
                    "--verbose",
                    world_path,
                    "-s",
                    "libgazebo_ros_init.so",
                    "-s",
                    "libgazebo_ros_factory.so",
                ],
                output="screen",
            )
        ]

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_description, "use_sim_time": use_sim_time}],
        output="screen",
    )

    spawn_robot = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        arguments=[
            "-topic",
            "robot_description",
            "-entity",
            scene["robot"]["name"],
            "-x",
            str(robot_home["x"]),
            "-y",
            str(robot_home["y"]),
            "-z",
            str(robot_home["z"]),
            "-Y",
            str(robot_home["yaw"]),
        ],
        output="screen",
    )

    mission_node = Node(
        package="demo2_baseline",
        executable="mission_node",
        name="demo2_mission_node",
        parameters=[
            {
                "scene_config": scene_path,
                "active_arm": LaunchConfiguration("active_arm"),
                "target_cup": LaunchConfiguration("target_cup"),
                "target_plate": LaunchConfiguration("target_plate"),
                "auto_start": ParameterValue(LaunchConfiguration("auto_start"), value_type=bool),
                "use_sim_time": use_sim_time,
            }
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            gui_arg,
            auto_start_arg,
            use_sim_time_arg,
            active_arm_arg,
            target_cup_arg,
            target_plate_arg,
            OpaqueFunction(function=launch_gazebo),
            robot_state_publisher,
            mission_node,
            TimerAction(period=4.0, actions=[spawn_robot]),
        ]
    )
