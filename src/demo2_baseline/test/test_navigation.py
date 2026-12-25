import math
import unittest
from types import SimpleNamespace

from demo2_baseline.geometry import (
    Pose2D,
    base_to_world_xyz,
    compose_pose,
    inverse_pose,
    quaternion_upright_cosine,
    world_to_base_xyz,
)
from demo2_baseline.navigation import (
    NAV_PHASE_ALIGN,
    NAV_PHASE_APPROACH,
    compute_waypoint_command,
)


class GeometryAndNavigationTest(unittest.TestCase):
    def test_pose_compose_inverse(self):
        first = Pose2D(0.5, -0.2, 0.7)
        second = Pose2D(1.1, 0.4, -0.3)
        round_trip = compose_pose(inverse_pose(first), compose_pose(first, second))
        self.assertAlmostEqual(round_trip.x, second.x, places=7)
        self.assertAlmostEqual(round_trip.y, second.y, places=7)
        self.assertAlmostEqual(round_trip.yaw, second.yaw, places=7)

    def test_xyz_transforms_round_trip(self):
        base = Pose2D(1.2, -0.7, 0.8)
        local = (0.6, -0.2, 0.55)
        world = base_to_world_xyz(base, local)
        recovered = world_to_base_xyz(base, world)
        for expected, actual in zip(local, recovered):
            self.assertAlmostEqual(expected, actual, places=7)

    def test_drive_forward(self):
        result = compute_waypoint_command(Pose2D(0.0, 0.0, 0.0), Pose2D(1.0, 0.0, 0.0))
        self.assertFalse(result.arrived)
        self.assertGreater(result.command.linear, 0.0)
        self.assertAlmostEqual(result.command.angular, 0.0, places=7)

    def test_turn_first_when_target_behind(self):
        result = compute_waypoint_command(Pose2D(0.0, 0.0, 0.0), Pose2D(-1.0, 0.0, 0.0))
        self.assertFalse(result.arrived)
        self.assertEqual(result.command.linear, 0.0)
        self.assertGreater(abs(result.command.angular), 0.5)

    def test_arrived_when_position_and_yaw_match(self):
        result = compute_waypoint_command(Pose2D(1.0, 2.0, 0.5), Pose2D(1.01, 2.0, 0.52))
        self.assertTrue(result.arrived)
        self.assertEqual(result.command.linear, 0.0)
        self.assertEqual(result.command.angular, 0.0)

    def test_rotate_to_final_yaw_after_position_reached(self):
        result = compute_waypoint_command(Pose2D(1.0, 2.0, 0.0), Pose2D(1.0, 2.0, 1.0))
        self.assertFalse(result.arrived)
        self.assertEqual(result.phase, NAV_PHASE_ALIGN)
        self.assertEqual(result.command.linear, 0.0)
        self.assertGreater(result.command.angular, 0.0)
        self.assertLessEqual(abs(result.command.angular), math.pi)

    def test_enters_final_align_inside_capture_radius(self):
        result = compute_waypoint_command(
            Pose2D(0.045, 0.0, 1.2),
            Pose2D(0.0, 0.0, 0.0),
            capture_radius=0.05,
            recovery_radius=0.08,
        )
        self.assertEqual(result.phase, NAV_PHASE_ALIGN)
        self.assertFalse(result.arrived)
        self.assertEqual(result.command.linear, 0.0)
        self.assertLess(result.command.angular, 0.0)

    def test_final_align_stays_latched_through_small_drift(self):
        target = Pose2D(0.0, 0.0, 0.0)
        result = compute_waypoint_command(
            Pose2D(0.045, 0.0, 1.0),
            target,
            capture_radius=0.05,
            recovery_radius=0.08,
        )
        self.assertEqual(result.phase, NAV_PHASE_ALIGN)

        drifted = Pose2D(0.05, 0.04, 0.4)
        result = compute_waypoint_command(
            drifted,
            target,
            phase=result.phase,
            capture_radius=0.05,
            recovery_radius=0.08,
        )
        self.assertEqual(result.phase, NAV_PHASE_ALIGN)
        self.assertFalse(result.arrived)
        self.assertEqual(result.command.linear, 0.0)
        self.assertLess(result.command.angular, 0.0)

        aligned = Pose2D(0.05, 0.04, 0.02)
        result = compute_waypoint_command(
            aligned,
            target,
            phase=result.phase,
            capture_radius=0.05,
            recovery_radius=0.08,
        )
        self.assertEqual(result.phase, NAV_PHASE_ALIGN)
        self.assertTrue(result.arrived)

    def test_final_align_reengages_approach_after_large_drift(self):
        result = compute_waypoint_command(
            Pose2D(0.09, 0.0, 0.7),
            Pose2D(0.0, 0.0, 0.0),
            phase=NAV_PHASE_ALIGN,
            capture_radius=0.05,
            recovery_radius=0.08,
        )
        self.assertEqual(result.phase, NAV_PHASE_APPROACH)
        self.assertFalse(result.arrived)

    def test_latched_alignment_converges_under_rotation_drift(self):
        target = Pose2D(0.0, 0.0, 0.0)
        current = Pose2D(0.01, 0.0, 1.2)
        phase = NAV_PHASE_APPROACH
        arrived = False
        for _ in range(200):
            result = compute_waypoint_command(
                current,
                target,
                phase=phase,
                capture_radius=0.05,
                recovery_radius=0.08,
            )
            phase = result.phase
            arrived = result.arrived
            if arrived:
                break
            drifting = abs(result.command.angular) > 1e-6
            drift_x = 0.0005 if drifting else 0.0
            drift_y = 0.0002 if drifting else 0.0
            current = Pose2D(
                current.x + result.command.linear * math.cos(current.yaw) * 0.05 + drift_x,
                current.y + result.command.linear * math.sin(current.yaw) * 0.05 + drift_y,
                (current.yaw + result.command.angular * 0.05 + math.pi) % (2.0 * math.pi)
                - math.pi,
            )
        self.assertTrue(arrived)
        self.assertEqual(phase, NAV_PHASE_ALIGN)

    def test_upright_cosine(self):
        self.assertAlmostEqual(
            quaternion_upright_cosine(SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)),
            1.0,
            places=7,
        )
        self.assertAlmostEqual(
            quaternion_upright_cosine(
                SimpleNamespace(x=0.0, y=0.0, z=math.sin(math.pi / 4.0), w=math.cos(math.pi / 4.0))
            ),
            1.0,
            places=7,
        )
        self.assertAlmostEqual(
            quaternion_upright_cosine(
                SimpleNamespace(x=math.sin(math.pi / 4.0), y=0.0, z=0.0, w=math.cos(math.pi / 4.0))
            ),
            0.0,
            places=7,
        )
        self.assertAlmostEqual(
            quaternion_upright_cosine(SimpleNamespace(x=1.0, y=0.0, z=0.0, w=0.0)),
            -1.0,
            places=7,
        )


if __name__ == "__main__":
    unittest.main()
