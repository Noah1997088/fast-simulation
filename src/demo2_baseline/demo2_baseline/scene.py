"""Scene configuration helpers for Demo2."""

import yaml

from demo2_baseline.geometry import Pose2D


def load_scene(path):
    with open(path, "r", encoding="utf-8") as scene_file:
        return yaml.safe_load(scene_file)


def iter_objects(scene):
    for group_name in ("cups", "plates"):
        for obj in scene["objects"][group_name]:
            yield group_name, obj


def get_object(scene, name):
    for group_name, obj in iter_objects(scene):
        if obj["name"] == name:
            return group_name, obj
    return None, None


def get_station(scene, name):
    station = scene["stations"][name]
    return Pose2D(x=float(station["x"]), y=float(station["y"]), yaw=float(station.get("yaw", 0.0)))


def get_home(scene):
    return get_station(scene, "home")


def get_table(scene, name):
    return scene["tables"][name]


def object_pose_xyz(obj):
    pose = obj["pose"]
    return (float(pose["x"]), float(pose["y"]), float(pose["z"]))


def object_top_surface_z(obj, center_z=None):
    if center_z is None:
        center_z = float(obj["pose"]["z"])
    return float(center_z) + 0.5 * float(obj["height"])


def placement_center_z(plate_obj, cup_obj, plate_center_z, clearance):
    plate_top_z = object_top_surface_z(plate_obj, plate_center_z)
    return plate_top_z + 0.5 * float(cup_obj["height"]) + float(clearance)


def entity_initial_poses(scene):
    poses = {}
    for _, obj in iter_objects(scene):
        pose = obj["pose"]
        poses[obj["name"]] = (float(pose["x"]), float(pose["y"]), float(pose["z"]), float(pose.get("yaw", 0.0)))
    home = scene["robot"]["home"]
    poses[scene["robot"]["name"]] = (float(home["x"]), float(home["y"]), float(home["z"]), float(home.get("yaw", 0.0)))
    return poses
