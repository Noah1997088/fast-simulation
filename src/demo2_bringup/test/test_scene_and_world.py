import math
import os
import unittest
import xml.etree.ElementTree as ET

import yaml

from demo2_baseline.geometry import Pose2D, world_to_base_xyz
from demo2_baseline.kinematics import (
    FOREARM_LENGTH,
    UPPER_ARM_LENGTH,
    finger_close_position,
    forward_kinematics,
    inverse_kinematics_top_down,
    validate_arm_joints,
)
from demo2_baseline.scene import object_top_surface_z, placement_center_z
from demo2_bringup.world_builder import build_world


def _config_path():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "..", "config", "scene.yaml"),
        os.path.join(here, "config", "scene.yaml"),
        os.path.join(
            os.path.abspath(os.path.join(here, "..", "..")),
            "src",
            "demo2_bringup",
            "config",
            "scene.yaml",
        ),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError("scene.yaml not found")


def _robot_xacro_path():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(
            here,
            "..",
            "..",
            "demo2_description",
            "urdf",
            "demo2_robot.urdf.xacro",
        ),
        os.path.join(
            os.path.abspath(os.path.join(here, "..", "..", "..")),
            "src",
            "demo2_description",
            "urdf",
            "demo2_robot.urdf.xacro",
        ),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError("demo2_robot.urdf.xacro not found")


class SceneAndWorldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(_config_path(), "r", encoding="utf-8") as scene_file:
            cls.scene = yaml.safe_load(scene_file)

    def test_multiple_colored_cups_and_plates(self):
        cups = self.scene["objects"]["cups"]
        plates = self.scene["objects"]["plates"]
        self.assertGreaterEqual(len(cups), 4)
        self.assertGreaterEqual(len(plates), 4)
        colors = [obj["color"] for obj in cups + plates]
        self.assertEqual(len(colors), len(set(colors)))
        names = [obj["name"] for obj in cups + plates]
        self.assertEqual(len(names), len(set(names)))

    def test_task_targets_exist(self):
        names = {obj["name"] for obj in self.scene["objects"]["cups"]}
        plates = {obj["name"] for obj in self.scene["objects"]["plates"]}
        self.assertIn(self.scene["task"]["default_cup"], names)
        self.assertIn(self.scene["task"]["default_plate"], plates)

    def test_placement_height_uses_plate_top_surface(self):
        clearance = float(self.scene["task"]["place_clearance"])
        cup = self.scene["objects"]["cups"][0]
        for plate in self.scene["objects"]["plates"]:
            plate_center_z = float(plate["pose"]["z"])
            plate_top_z = object_top_surface_z(plate, plate_center_z)
            target_center_z = placement_center_z(
                plate, cup, plate_center_z, clearance
            )
            self.assertAlmostEqual(
                plate_top_z,
                plate_center_z + 0.5 * float(plate["height"]),
                places=9,
            )
            self.assertAlmostEqual(
                target_center_z,
                plate_top_z + 0.5 * float(cup["height"]) + clearance,
                places=9,
            )
            self.assertGreater(
                target_center_z - 0.5 * float(cup["height"]),
                plate_top_z,
                plate["name"],
            )

    def test_objects_sit_above_their_tables(self):
        for obj in self.scene["objects"]["cups"] + self.scene["objects"]["plates"]:
            table = self.scene["tables"][obj["table"]]
            self.assertAlmostEqual(
                obj["pose"]["z"],
                table["z"] + 0.5 * obj["height"] + 0.0005,
                places=3,
            )

    def test_world_contains_all_entities(self):
        xml = build_world(self.scene)
        root = ET.fromstring(xml)
        model_names = {model.attrib["name"] for model in root.findall(".//model")}
        expected = {"table_a", "table_b", "room_floor", "wall_south", "wall_north"}
        expected.update(obj["name"] for obj in self.scene["objects"]["cups"])
        expected.update(obj["name"] for obj in self.scene["objects"]["plates"])
        self.assertTrue(expected.issubset(model_names))

    def test_world_loads_gazebo_ros_state_plugin(self):
        root = ET.fromstring(build_world(self.scene))
        plugins = {
            plugin.attrib.get("filename"): plugin
            for plugin in root.findall("./world/plugin")
        }
        self.assertIn("libgazebo_ros_state.so", plugins)
        self.assertEqual(plugins["libgazebo_ros_state.so"].attrib.get("name"), "gazebo_ros_state")

    def test_world_cylinder_inertia_uses_sdf_elements(self):
        root = ET.fromstring(build_world(self.scene))
        inertias = root.findall(".//inertia")
        self.assertEqual(len(inertias), len(self.scene["objects"]["cups"]) + len(self.scene["objects"]["plates"]))
        for inertia in inertias:
            self.assertEqual(set(inertia.attrib), set())
            for tag in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                self.assertIsNotNone(inertia.find(tag))

    def test_objects_stay_inside_tables_and_do_not_overlap(self):
        for group in ("cups", "plates"):
            objects = self.scene["objects"][group]
            for obj in objects:
                table = self.scene["tables"][obj["table"]]
                radius = float(obj["radius"])
                x_min = table["x"] - table["size_x"] / 2.0
                x_max = table["x"] + table["size_x"] / 2.0
                y_min = table["y"] - table["size_y"] / 2.0
                y_max = table["y"] + table["size_y"] / 2.0
                self.assertGreaterEqual(obj["pose"]["x"] - radius, x_min + 0.005, obj["name"])
                self.assertLessEqual(obj["pose"]["x"] + radius, x_max - 0.005, obj["name"])
                self.assertGreaterEqual(obj["pose"]["y"] - radius, y_min + 0.005, obj["name"])
                self.assertLessEqual(obj["pose"]["y"] + radius, y_max - 0.005, obj["name"])
            for index, first in enumerate(objects):
                for second in objects[index + 1 :]:
                    distance = math.hypot(
                        first["pose"]["x"] - second["pose"]["x"],
                        first["pose"]["y"] - second["pose"]["y"],
                    )
                    minimum = first["radius"] + second["radius"] + 0.005
                    self.assertGreaterEqual(
                        distance, minimum, f"{first['name']} overlaps {second['name']}"
                    )

    def test_stations_keep_clearance_from_table_edges(self):
        base_half_length = 0.33
        minimum_clearance = 0.15
        for station_name, table_name in (("table_a", "table_a"), ("table_b", "table_b")):
            station = self.scene["stations"][station_name]
            table = self.scene["tables"][table_name]
            table_near_x = table["x"] - table["size_x"] / 2.0
            clearance = table_near_x - (station["x"] + base_half_length)
            self.assertGreaterEqual(clearance + 1e-9, minimum_clearance, station_name)
            self.assertAlmostEqual(station["y"], table["y"], places=6)

    def test_robot_has_front_support_caster_and_matching_arm_geometry(self):
        root = ET.parse(_robot_xacro_path()).getroot()
        links = {link.attrib["name"] for link in root.findall("link")}
        self.assertIn("caster_wheel", links)
        self.assertIn("front_caster_wheel", links)

        front_joint = root.find("./joint[@name='front_caster_joint']")
        self.assertIsNotNone(front_joint)
        origin_xyz = [float(value) for value in front_joint.find("origin").attrib["xyz"].split()]
        self.assertGreater(origin_xyz[0], 0.20)
        self.assertLess(origin_xyz[0], 0.33)

        properties = {
            element.attrib["name"]: float(element.attrib["value"])
            for element in root
            if element.tag.endswith("property") and "value" in element.attrib
        }
        self.assertAlmostEqual(properties["upper_arm_len"], UPPER_ARM_LENGTH, places=7)
        self.assertAlmostEqual(properties["forearm_len"], FOREARM_LENGTH, places=7)

    def test_finger_tips_clear_cup_bottom_when_placing(self):
        root = ET.parse(_robot_xacro_path()).getroot()
        xacro_ns = "{http://www.ros.org/wiki/xacro}"
        finger_macro = root.find(f"{xacro_ns}macro[@name='finger']")
        self.assertIsNotNone(finger_macro)
        finger_joint_origin = finger_macro.find("joint/origin")
        finger_joint_z = float(finger_joint_origin.attrib["xyz"].split()[2])
        finger_collision = finger_macro.find("link/collision")
        collision_origin_z = float(
            finger_collision.find("origin").attrib["xyz"].split()[2]
        )
        finger_length = float(
            finger_collision.find("geometry/box").attrib["size"].split()[2]
        )
        finger_bottom_rel = (
            finger_joint_z + collision_origin_z - 0.5 * finger_length
        )
        arm_macro = root.find(f"{xacro_ns}macro[@name='arm']")
        self.assertIsNotNone(arm_macro)
        grasp_joints = [
            joint
            for joint in arm_macro.findall("joint")
            if joint.attrib.get("name", "").endswith("grasp_target_joint")
        ]
        self.assertEqual(len(grasp_joints), 1)
        grasp_joint = grasp_joints[0]
        grasp_target_z = float(grasp_joint.find("origin").attrib["xyz"].split()[2])
        cup_half_height = 0.5 * max(
            float(cup["height"]) for cup in self.scene["objects"]["cups"]
        )
        cup_bottom_rel = grasp_target_z - cup_half_height
        self.assertGreaterEqual(
            finger_bottom_rel - cup_bottom_rel,
            0.004,
            "finger collision boxes must stay above the cup bottom",
        )

    def test_all_cups_and_plates_are_reachable_by_both_arms(self):
        task = self.scene["task"]
        pre_grasp = float(task["pre_grasp_offset"])
        lift = float(task["lift_offset"])
        pre_place = float(task["pre_place_offset"])
        release_lift = float(task["release_lift_offset"])
        place_clearance = float(task["place_clearance"])
        grasp_margin = float(task["grasp_margin"])

        self.assertGreaterEqual(
            release_lift,
            pre_place + 0.06,
            "release lift must clear the cup top before stowing",
        )

        cup_for_height = self.scene["objects"]["cups"][0]
        finger_close = finger_close_position(cup_for_height["radius"], grasp_margin)
        base_offsets = ((0.0, 0.0), (0.08, 0.0), (-0.08, 0.0), (0.0, 0.08), (0.0, -0.08))

        for arm_name in ("left_arm", "right_arm"):
            for dx, dy in base_offsets:
                for cup in self.scene["objects"]["cups"]:
                    station = self.scene["stations"][cup["table"]]
                    base = Pose2D(
                        station["x"] + dx,
                        station["y"] + dy,
                        station.get("yaw", 0.0),
                    )
                    target = world_to_base_xyz(
                        base,
                        (cup["pose"]["x"], cup["pose"]["y"], cup["pose"]["z"]),
                    )
                    targets = [
                        ("grasp", target),
                        ("pre_grasp", (target[0], target[1], target[2] + pre_grasp)),
                        ("lift", (target[0], target[1], target[2] + lift)),
                    ]
                    for label, xyz in targets:
                        joints = inverse_kinematics_top_down(arm_name, xyz, finger=0.0)
                        self._assert_ik_round_trip(arm_name, label, cup["name"], xyz, joints)

                for plate in self.scene["objects"]["plates"]:
                    station = self.scene["stations"][plate["table"]]
                    base = Pose2D(
                        station["x"] + dx,
                        station["y"] + dy,
                        station.get("yaw", 0.0),
                    )
                    center_z = placement_center_z(
                        plate,
                        cup_for_height,
                        float(plate["pose"]["z"]),
                        place_clearance,
                    )
                    target = world_to_base_xyz(
                        base,
                        (plate["pose"]["x"], plate["pose"]["y"], center_z),
                    )
                    targets = [
                        ("place", target, finger_close),
                        (
                            "pre_place",
                            (target[0], target[1], target[2] + pre_place),
                            finger_close,
                        ),
                        (
                            "release_lift",
                            (target[0], target[1], target[2] + release_lift),
                            0.0,
                        ),
                    ]
                    for label, xyz, finger in targets:
                        joints = inverse_kinematics_top_down(
                            arm_name, xyz, finger=finger
                        )
                        self._assert_ik_round_trip(arm_name, label, plate["name"], xyz, joints)

    def _assert_ik_round_trip(self, arm_name, label, object_name, target, joints):
        actual = forward_kinematics(arm_name, joints)
        error = math.dist(actual, target)
        self.assertLess(error, 1e-6, f"{arm_name} {label} {object_name} error={error}")
        valid, reason = validate_arm_joints(arm_name, joints)
        self.assertTrue(valid, f"{arm_name} {label} {object_name}: {reason}")


if __name__ == "__main__":
    unittest.main()
