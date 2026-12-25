"""Open-floor differential-drive waypoint controller for the V1 baseline."""

from dataclasses import dataclass
import math

from demo2_baseline.geometry import clamp, wrap_angle


NAV_PHASE_APPROACH = "approach"
NAV_PHASE_ALIGN = "align"


@dataclass(frozen=True)
class VelocityCommand:
    linear: float = 0.0
    angular: float = 0.0


@dataclass(frozen=True)
class WaypointResult:
    command: VelocityCommand
    arrived: bool
    distance: float
    heading_error: float
    phase: str = NAV_PHASE_APPROACH


def _final_heading_result(
    current,
    target,
    distance,
    yaw_tolerance,
    max_angular,
    k_angular,
):
    final_heading_error = wrap_angle(target.yaw - current.yaw)
    if abs(final_heading_error) <= yaw_tolerance:
        return WaypointResult(
            command=VelocityCommand(),
            arrived=True,
            distance=distance,
            heading_error=final_heading_error,
            phase=NAV_PHASE_ALIGN,
        )
    angular = clamp(
        k_angular * final_heading_error,
        -0.75 * max_angular,
        0.75 * max_angular,
    )
    return WaypointResult(
        command=VelocityCommand(linear=0.0, angular=angular),
        arrived=False,
        distance=distance,
        heading_error=final_heading_error,
        phase=NAV_PHASE_ALIGN,
    )


def compute_waypoint_command(
    current,
    target,
    max_linear=0.35,
    max_angular=0.90,
    k_linear=1.2,
    k_angular=1.8,
    position_tolerance=0.035,
    yaw_tolerance=0.05,
    heading_gate=0.35,
    slow_radius=0.70,
    phase=NAV_PHASE_APPROACH,
    capture_radius=0.05,
    recovery_radius=0.08,
):
    capture_radius = max(float(capture_radius), float(position_tolerance))
    recovery_radius = max(float(recovery_radius), capture_radius + 0.02)

    dx = target.x - current.x
    dy = target.y - current.y
    distance = math.hypot(dx, dy)

    if phase == NAV_PHASE_ALIGN:
        if distance <= recovery_radius:
            return _final_heading_result(
                current,
                target,
                distance,
                yaw_tolerance,
                max_angular,
                k_angular,
            )
        phase = NAV_PHASE_APPROACH

    if distance <= capture_radius:
        return _final_heading_result(
            current,
            target,
            distance,
            yaw_tolerance,
            max_angular,
            k_angular,
        )

    desired_yaw = math.atan2(dy, dx)
    heading_error = wrap_angle(desired_yaw - current.yaw)
    if abs(heading_error) > heading_gate:
        angular = clamp(k_angular * heading_error, -max_angular, max_angular)
        return WaypointResult(
            command=VelocityCommand(linear=0.0, angular=angular),
            arrived=False,
            distance=distance,
            heading_error=heading_error,
            phase=NAV_PHASE_APPROACH,
        )
    speed_scale = 0.25 + 0.75 * min(1.0, distance / slow_radius)
    linear = max_linear * speed_scale * max(0.0, math.cos(heading_error))
    angular = clamp(k_angular * heading_error, -max_angular, max_angular)
    return WaypointResult(
        command=VelocityCommand(linear=linear, angular=angular),
        arrived=False,
        distance=distance,
        heading_error=heading_error,
        phase=NAV_PHASE_APPROACH,
    )
