"""Planar pose and transform helpers for the Demo2 baseline."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


def quaternion_to_yaw(quaternion):
    x = quaternion.x
    y = quaternion.y
    z = quaternion.z
    w = quaternion.w
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def quaternion_upright_cosine(quaternion):
    x = float(quaternion.x)
    y = float(quaternion.y)
    z = float(quaternion.z)
    w = float(quaternion.w)
    norm_sq = x * x + y * y + z * z + w * w
    if norm_sq <= 1e-12:
        return 0.0
    return 1.0 - 2.0 * (x * x + y * y) / norm_sq


def yaw_to_quaternion(yaw):
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def compose_pose(first, second):
    cos_yaw = math.cos(first.yaw)
    sin_yaw = math.sin(first.yaw)
    x = first.x + second.x * cos_yaw - second.y * sin_yaw
    y = first.y + second.x * sin_yaw + second.y * cos_yaw
    return Pose2D(x=x, y=y, yaw=wrap_angle(first.yaw + second.yaw))


def inverse_pose(pose):
    cos_yaw = math.cos(pose.yaw)
    sin_yaw = math.sin(pose.yaw)
    return Pose2D(
        x=-(pose.x * cos_yaw + pose.y * sin_yaw),
        y=pose.x * sin_yaw - pose.y * cos_yaw,
        yaw=wrap_angle(-pose.yaw),
    )


def transform_pose(transform, pose):
    return compose_pose(transform, pose)


def world_to_base_xyz(base_pose, world_xyz):
    dx = world_xyz[0] - base_pose.x
    dy = world_xyz[1] - base_pose.y
    cos_yaw = math.cos(base_pose.yaw)
    sin_yaw = math.sin(base_pose.yaw)
    local_x = dx * cos_yaw + dy * sin_yaw
    local_y = -dx * sin_yaw + dy * cos_yaw
    return (local_x, local_y, world_xyz[2])


def base_to_world_xyz(base_pose, local_xyz):
    cos_yaw = math.cos(base_pose.yaw)
    sin_yaw = math.sin(base_pose.yaw)
    world_x = base_pose.x + local_xyz[0] * cos_yaw - local_xyz[1] * sin_yaw
    world_y = base_pose.y + local_xyz[0] * sin_yaw + local_xyz[1] * cos_yaw
    return (world_x, world_y, local_xyz[2])
