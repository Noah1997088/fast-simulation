import math
import unittest

from demo2_baseline.kinematics import (
    IKError,
    arm_joint_names,
    carry_joints,
    finger_close_position,
    forward_kinematics,
    inverse_kinematics_top_down,
    validate_arm_joints,
)


class KinematicsTest(unittest.TestCase):
    def test_round_trip_for_pick_and_place_targets(self):
        targets = [
            ("right_arm", (0.59, 0.0, 0.6105)),
            ("right_arm", (0.59, 0.0, 0.7305)),
            ("right_arm", (0.59, 0.0, 0.626)),
            ("right_arm", (0.59, 0.0, 0.726)),
            ("left_arm", (0.59, 0.43, 0.6105)),
            ("left_arm", (0.59, 0.43, 0.7305)),
        ]
        for arm_name, target in targets:
            joints = inverse_kinematics_top_down(arm_name, target)
            actual = forward_kinematics(arm_name, joints)
            error = math.dist(actual, target)
            self.assertLess(error, 1e-7, f"{arm_name} {target} error={error}")

    def test_top_down_orientation(self):
        arm_name = "right_arm"
        joints = inverse_kinematics_top_down(arm_name, (0.59, 0.0, 0.6105))
        names = arm_joint_names(arm_name)
        pitch_sum = joints[names[1]] + joints[names[2]] + joints[names[3]]
        self.assertAlmostEqual(math.sin(pitch_sum), 0.0, places=7)
        self.assertAlmostEqual(math.cos(pitch_sum), -1.0, places=7)

    def test_carry_pose(self):
        for arm_name, expected_y in (("left_arm", 0.215), ("right_arm", -0.215)):
            joints = carry_joints(arm_name)
            actual = forward_kinematics(arm_name, joints)
            self.assertAlmostEqual(actual[0], 0.40, places=7)
            self.assertAlmostEqual(actual[1], expected_y, places=7)
            self.assertAlmostEqual(actual[2], 0.78, places=7)

    def test_unreachable_target_raises(self):
        with self.assertRaises(IKError):
            inverse_kinematics_top_down("right_arm", (2.0, 0.0, 0.61))

    def test_finger_close_position(self):
        close = finger_close_position(0.038, margin=0.002)
        self.assertAlmostEqual(close, 0.0125, places=7)
        self.assertGreaterEqual(close, 0.0)
        self.assertLessEqual(close, 0.04)

    def test_limits_validation(self):
        arm_name = "right_arm"
        joints = inverse_kinematics_top_down(arm_name, (0.59, 0.0, 0.6105))
        valid, _ = validate_arm_joints(arm_name, joints)
        self.assertTrue(valid)
        joints[arm_joint_names(arm_name)[1]] = 3.0
        valid, _ = validate_arm_joints(arm_name, joints)
        self.assertFalse(valid)


if __name__ == "__main__":
    unittest.main()
