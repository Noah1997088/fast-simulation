"""Analytic kinematics for the Demo2 five-degree-of-freedom arms."""

from dataclasses import dataclass
import math

from demo2_baseline.geometry import clamp, wrap_angle


class IKError(ValueError):
    """Raised when a target pose is not reachable by the analytic IK."""


@dataclass(frozen=True)
class ArmGeometry:
    shoulder_x: float
    shoulder_y: float
    shoulder_z: float
    upper_arm_length: float
    forearm_length: float
    wrist_to_grasp_length: float


SHOULDER_X = 0.10
SHOULDER_Z = 0.61
UPPER_ARM_LENGTH = 0.42
FOREARM_LENGTH = 0.42
WRIST_TO_GRASP_LENGTH = 0.15
GRIPPER_ORIGIN_Y = 0.06
FINGER_HALF_THICKNESS = 0.0075
FINGER_MAX = 0.04
CARRY_TARGET_XYZ = (0.40, 0.78)

ARM_BASE_Y = {
    "left_arm": 0.215,
    "right_arm": -0.215,
}

JOINT_SUFFIXES = (
    "shoulder_yaw_joint",
    "shoulder_pitch_joint",
    "elbow_pitch_joint",
    "wrist_pitch_joint",
    "wrist_roll_joint",
    "pos_finger_joint",
    "neg_finger_joint",
)

JOINT_LIMITS = {
    "shoulder_yaw_joint": (-2.8, 2.8),
    "shoulder_pitch_joint": (-2.2, 2.2),
    "elbow_pitch_joint": (-2.4, 2.4),
    "wrist_pitch_joint": (-2.4, 2.4),
    "wrist_roll_joint": (-3.14, 3.14),
    "pos_finger_joint": (0.0, FINGER_MAX),
    "neg_finger_joint": (0.0, FINGER_MAX),
}


def arm_geometry(arm_name):
    if arm_name not in ARM_BASE_Y:
        raise ValueError(f"unknown arm: {arm_name}")
    return ArmGeometry(
        shoulder_x=SHOULDER_X,
        shoulder_y=ARM_BASE_Y[arm_name],
        shoulder_z=SHOULDER_Z,
        upper_arm_length=UPPER_ARM_LENGTH,
        forearm_length=FOREARM_LENGTH,
        wrist_to_grasp_length=WRIST_TO_GRASP_LENGTH,
    )


def arm_joint_names(arm_name):
    return [f"{arm_name}_{suffix}" for suffix in JOINT_SUFFIXES]


def shoulder_xyz(arm_name):
    geometry = arm_geometry(arm_name)
    return (geometry.shoulder_x, geometry.shoulder_y, geometry.shoulder_z)


def arm_joints(arm_name, yaw=0.0, shoulder=0.0, elbow=0.0, wrist=0.0, roll=0.0, finger=0.0):
    names = arm_joint_names(arm_name)
    return {
        names[0]: yaw,
        names[1]: shoulder,
        names[2]: elbow,
        names[3]: wrist,
        names[4]: roll,
        names[5]: finger,
        names[6]: finger,
    }


def stow_joints(arm_name):
    return arm_joints(arm_name)


def smoothstep(alpha):
    alpha = clamp(alpha, 0.0, 1.0)
    return alpha * alpha * (3.0 - 2.0 * alpha)


def interpolate_joints(start, goal, alpha):
    alpha = clamp(alpha, 0.0, 1.0)
    return {name: start[name] + (goal[name] - start[name]) * alpha for name in goal}


def merge_arm_joints(all_joints, arm_name, arm_values):
    merged = dict(all_joints)
    merged.update(arm_values)
    return merged


def _joint_value(joints, name, default=0.0):
    return float(joints.get(name, default))


def forward_kinematics(arm_name, joints):
    geometry = arm_geometry(arm_name)
    names = arm_joint_names(arm_name)
    yaw = _joint_value(joints, names[0])
    q1 = _joint_value(joints, names[1])
    q2 = _joint_value(joints, names[2])
    q3 = _joint_value(joints, names[3])
    radial = (
        geometry.upper_arm_length * math.sin(q1)
        + geometry.forearm_length * math.sin(q1 + q2)
        + geometry.wrist_to_grasp_length * math.sin(q1 + q2 + q3)
    )
    vertical = (
        geometry.upper_arm_length * math.cos(q1)
        + geometry.forearm_length * math.cos(q1 + q2)
        + geometry.wrist_to_grasp_length * math.cos(q1 + q2 + q3)
    )
    x = geometry.shoulder_x + radial * math.cos(yaw)
    y = geometry.shoulder_y + radial * math.sin(yaw)
    z = geometry.shoulder_z + vertical
    return (x, y, z)


def validate_arm_joints(arm_name, joints):
    names = arm_joint_names(arm_name)
    for suffix, full_name in zip(JOINT_SUFFIXES, names):
        lower, upper = JOINT_LIMITS[suffix]
        value = _joint_value(joints, full_name)
        if value < lower - 1e-9 or value > upper + 1e-9:
            return False, f"{full_name}={value:.4f} outside [{lower}, {upper}]"
    return True, "ok"


def inverse_kinematics_top_down(arm_name, target_xyz_base, roll=0.0, finger=0.0):
    geometry = arm_geometry(arm_name)
    dx = target_xyz_base[0] - geometry.shoulder_x
    dy = target_xyz_base[1] - geometry.shoulder_y
    dz = target_xyz_base[2] - geometry.shoulder_z

    yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-9 else 0.0
    radial = math.hypot(dx, dy)
    planar_x = radial
    planar_z = dz + geometry.wrist_to_grasp_length

    l1 = geometry.upper_arm_length
    l2 = geometry.forearm_length
    distance_sq = planar_x * planar_x + planar_z * planar_z
    cos_elbow = (distance_sq - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if cos_elbow > 1.0 + 1e-6 or cos_elbow < -1.0 - 1e-6:
        raise IKError(
            f"target unreachable: radial={radial:.4f}, z={dz:.4f}, distance={math.sqrt(distance_sq):.4f}"
        )

    elbow_abs = math.acos(clamp(cos_elbow, -1.0, 1.0))
    elbow_candidates = [elbow_abs]
    if elbow_abs > 1e-6:
        elbow_candidates.append(-elbow_abs)

    candidates = []
    for elbow in elbow_candidates:
        shoulder = math.atan2(planar_x, planar_z) - math.atan2(
            l2 * math.sin(elbow), l1 + l2 * math.cos(elbow)
        )
        wrist = wrap_angle(math.pi - shoulder - elbow)
        candidate = arm_joints(
            arm_name,
            yaw=wrap_angle(yaw),
            shoulder=wrap_angle(shoulder),
            elbow=elbow,
            wrist=wrist,
            roll=roll,
            finger=finger,
        )
        valid, _ = validate_arm_joints(arm_name, candidate)
        if not valid:
            continue
        score = (
            abs(candidate[arm_joint_names(arm_name)[1]])
            + 0.65 * abs(elbow)
            + 0.45 * abs(wrist)
            + 0.05 * abs(candidate[arm_joint_names(arm_name)[0]])
            + (0.15 if elbow < 0.0 else 0.0)
        )
        candidates.append((score, candidate))

    if not candidates:
        raise IKError("no joint solution satisfies limits")
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def carry_joints(arm_name):
    target = (CARRY_TARGET_XYZ[0], ARM_BASE_Y[arm_name], CARRY_TARGET_XYZ[1])
    return inverse_kinematics_top_down(arm_name, target)


def finger_close_position(object_radius, margin=0.002):
    position = GRIPPER_ORIGIN_Y - object_radius - FINGER_HALF_THICKNESS - margin
    return clamp(position, 0.002, FINGER_MAX)
