"""Deterministic V1.0 mission orchestrator for Demo2."""

import math
import os
import time

import rclpy
from geometry_msgs.msg import Twist
from gazebo_msgs.srv import GetEntityState, SetEntityState
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from demo2_baseline.geometry import (
    Pose2D,
    base_to_world_xyz,
    compose_pose,
    inverse_pose,
    quaternion_to_yaw,
    quaternion_upright_cosine,
    world_to_base_xyz,
)
from demo2_baseline.kinematics import (
    ARM_BASE_Y,
    IKError,
    arm_joint_names,
    carry_joints,
    finger_close_position,
    forward_kinematics,
    inverse_kinematics_top_down,
    interpolate_joints,
    merge_arm_joints,
    smoothstep,
    stow_joints,
)
from demo2_baseline.navigation import (
    NAV_PHASE_APPROACH,
    compute_waypoint_command,
)
from demo2_baseline.scene import (
    entity_initial_poses,
    get_home,
    get_object,
    get_station,
    get_table,
    iter_objects,
    load_scene,
    object_top_surface_z,
    placement_center_z,
)
from demo2_interfaces.msg import MissionStatus
from demo2_interfaces.srv import AttachObject, DetachObject, ResetScene, RunMission


WAIT_STATES = {
    "SETTLE_AT_PICK",
    "SETTLE_AT_PLACE",
    "SETTLE_AT_GRASP",
    "SETTLE_AT_PLACEDOWN",
    "SETTLE_AFTER_OPEN",
    "SETTLE_AFTER_LIFT",
    "SETTLE_VERIFY",
}
TERMINAL_STATES = {"SUCCEEDED", "FAILED"}


class Demo2MissionNode(Node):
    def __init__(self):
        super().__init__("demo2_mission_node")

        self.declare_parameter("scene_config", "")
        scene_config = str(self.get_parameter("scene_config").value)
        if not scene_config:
            scene_config = os.environ.get("DEMO2_SCENE_CONFIG", "")
        if not scene_config:
            raise RuntimeError("scene_config parameter is required")
        self.scene_config = scene_config
        self.scene = load_scene(scene_config)

        self.robot_name = self.scene["robot"]["name"]
        self.default_cup = self.scene["task"]["default_cup"]
        self.default_plate = self.scene["task"]["default_plate"]
        self.default_arm = self.scene["robot"]["active_arm"]
        task_config = self.scene.get("task", {})

        self.declare_parameter("active_arm", self.default_arm)
        self.declare_parameter("target_cup", self.default_cup)
        self.declare_parameter("target_plate", self.default_plate)
        self.declare_parameter("auto_start", False)
        self.declare_parameter("auto_start_delay", 2.5)
        self.declare_parameter("max_linear_speed", 0.30)
        self.declare_parameter("max_angular_speed", 0.85)
        self.declare_parameter("nav_position_tolerance", 0.02)
        self.declare_parameter("nav_yaw_tolerance", 0.05)
        self.declare_parameter("nav_capture_radius", 0.05)
        self.declare_parameter("nav_recovery_radius", 0.08)
        self.declare_parameter("min_base_upright", 0.90)
        self.declare_parameter(
            "pre_grasp_offset", float(task_config.get("pre_grasp_offset", 0.12))
        )
        self.declare_parameter("lift_offset", float(task_config.get("lift_offset", 0.15)))
        self.declare_parameter(
            "pre_place_offset", float(task_config.get("pre_place_offset", 0.10))
        )
        self.declare_parameter(
            "place_clearance", float(task_config.get("place_clearance", 0.003))
        )
        self.declare_parameter(
            "grasp_margin", float(task_config.get("grasp_margin", 0.003))
        )
        self.declare_parameter(
            "release_lift_offset", float(task_config.get("release_lift_offset", 0.18))
        )
        self.declare_parameter("arm_settle_sec", 0.2)
        self.declare_parameter("post_place_settle_sec", 2.0)
        self.declare_parameter("release_open_duration", 0.5)
        self.declare_parameter("release_settle_sec", 0.5)
        self.declare_parameter("release_lift_duration", 1.0)
        self.declare_parameter("release_lift_settle_sec", 0.3)
        self.declare_parameter("nav_settle_sec", 0.4)
        self.declare_parameter("max_place_xy_error", 0.03)
        self.declare_parameter("max_place_z_error", 0.02)
        self.declare_parameter("max_final_speed", 0.03)
        self.declare_parameter("max_final_angular_speed", 0.15)
        self.declare_parameter("robot_start_retries", 60)
        self.declare_parameter("query_retries", 4)
        self.declare_parameter("query_retry_delay", 0.25)
        self.declare_parameter("robot_start_retry_delay", 0.5)
        self.declare_parameter("wait_services_timeout_sec", 30.0)
        self.declare_parameter("reset_service_timeout_sec", 5.0)
        self.declare_parameter("reset_call_timeout_sec", 2.0)

        self.active_arm = str(self.get_parameter("active_arm").value)
        self.target_cup = str(self.get_parameter("target_cup").value)
        self.target_plate = str(self.get_parameter("target_plate").value)
        self.auto_start = bool(self.get_parameter("auto_start").value)

        self.max_linear_speed = float(self.get_parameter("max_linear_speed").value)
        self.max_angular_speed = float(self.get_parameter("max_angular_speed").value)
        self.nav_position_tolerance = float(self.get_parameter("nav_position_tolerance").value)
        self.nav_yaw_tolerance = float(self.get_parameter("nav_yaw_tolerance").value)
        self.nav_capture_radius = float(self.get_parameter("nav_capture_radius").value)
        self.nav_recovery_radius = float(self.get_parameter("nav_recovery_radius").value)
        self.min_base_upright = float(self.get_parameter("min_base_upright").value)
        self.pre_grasp_offset = float(self.get_parameter("pre_grasp_offset").value)
        self.lift_offset = float(self.get_parameter("lift_offset").value)
        self.pre_place_offset = float(self.get_parameter("pre_place_offset").value)
        self.place_clearance = float(self.get_parameter("place_clearance").value)
        self.grasp_margin = float(self.get_parameter("grasp_margin").value)
        self.release_lift_offset = float(
            self.get_parameter("release_lift_offset").value
        )
        self.arm_settle_sec = float(self.get_parameter("arm_settle_sec").value)
        self.post_place_settle_sec = float(self.get_parameter("post_place_settle_sec").value)
        self.release_open_duration = float(
            self.get_parameter("release_open_duration").value
        )
        self.release_settle_sec = float(self.get_parameter("release_settle_sec").value)
        self.release_lift_duration = float(
            self.get_parameter("release_lift_duration").value
        )
        self.release_lift_settle_sec = float(
            self.get_parameter("release_lift_settle_sec").value
        )
        self.nav_settle_sec = float(self.get_parameter("nav_settle_sec").value)
        self.max_place_xy_error = float(self.get_parameter("max_place_xy_error").value)
        self.max_place_z_error = float(self.get_parameter("max_place_z_error").value)
        self.max_final_speed = float(self.get_parameter("max_final_speed").value)
        self.max_final_angular_speed = float(self.get_parameter("max_final_angular_speed").value)
        self.robot_start_retries = int(self.get_parameter("robot_start_retries").value)
        self.query_retries = int(self.get_parameter("query_retries").value)
        self.query_retry_delay = float(self.get_parameter("query_retry_delay").value)
        self.robot_start_retry_delay = float(self.get_parameter("robot_start_retry_delay").value)
        self.wait_services_timeout_sec = float(
            self.get_parameter("wait_services_timeout_sec").value
        )
        self.reset_service_timeout_sec = float(
            self.get_parameter("reset_service_timeout_sec").value
        )
        self.reset_call_timeout_sec = float(
            self.get_parameter("reset_call_timeout_sec").value
        )

        self.all_joint_names = arm_joint_names("left_arm") + arm_joint_names("right_arm")
        self.commanded_joints = {name: 0.0 for name in self.all_joint_names}

        self.cmd_vel_publisher = self.create_publisher(Twist, "/cmd_vel", 10)
        self.trajectory_publisher = self.create_publisher(JointTrajectory, "/set_joint_trajectory", 10)
        self.status_publisher = self.create_publisher(MissionStatus, "/demo2/mission_status", 10)

        self.create_subscription(Odometry, "/odom", self._on_odom, 20)
        self.get_entity_client = self.create_client(GetEntityState, "/get_entity_state")
        self.set_entity_client = self.create_client(SetEntityState, "/set_entity_state")

        self.create_service(RunMission, "/demo2/run_mission", self._on_run_mission)
        self.create_service(ResetScene, "/demo2/scene/reset", self._on_reset_scene)
        self.create_service(AttachObject, "/demo2/grasp/attach", self._on_attach_object)
        self.create_service(DetachObject, "/demo2/grasp/detach", self._on_detach_object)

        self.odom_pose = Pose2D()
        self.odom_to_world = get_home(self.scene)
        self.odom_received = False
        self.base_upright_cosine = 1.0
        self.state = "IDLE"
        self.state_message = "ready"
        self.error_code = ""
        self.mission_active = False
        self.mission_start_time = None
        self.mission_end_time = None

        self.held_object = None
        self.held_yaw = 0.0
        self.held_set_future = None

        self.arm_motion = None
        self.wait_deadline = None
        self.wait_next_state = None

        self.query_spec = None
        self.query_pending = None
        self.query_attempts = 0
        self.query_retry_at = 0.0

        self.pick_object_world = None
        self.place_object_world = None
        self.pick_plan = None
        self.place_plan = None
        self.pick_cup_spec = None
        self.place_plate_spec = None

        self.reset_entities = []
        self.reset_index = 0
        self.reset_future = None
        self.reset_had_error = False
        self.reset_robot_requested = False
        self.reset_ready_deadline = None
        self.reset_call_deadline = None
        self.reset_last_wait_log_time = -1e9
        self.reset_pending_name = None

        self.last_nav_log_time = -1e9
        self.navigation_phase = NAV_PHASE_APPROACH
        self.last_status_time = -1e9
        self.last_wait_services_log_time = -1e9

        self.auto_start_consumed = False
        self.auto_start_due = self._now() + float(self.get_parameter("auto_start_delay").value)

        self.create_timer(1.0 / 30.0, self._tick)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, msg):
        pose = msg.pose.pose
        self.odom_pose = Pose2D(
            x=float(pose.position.x),
            y=float(pose.position.y),
            yaw=quaternion_to_yaw(pose.orientation),
        )
        self.base_upright_cosine = quaternion_upright_cosine(pose.orientation)
        self.odom_received = True

    def _current_base_world(self):
        return compose_pose(self.odom_to_world, self.odom_pose)

    def _calibrate_base_from_truth(self, truth_pose):
        self.odom_to_world = compose_pose(truth_pose, inverse_pose(self.odom_pose))

    def _publish_twist(self, linear, angular):
        message = Twist()
        message.linear.x = float(linear)
        message.angular.z = float(angular)
        self.cmd_vel_publisher.publish(message)

    def _stop_base(self):
        self._publish_twist(0.0, 0.0)

    def _entity_service_diagnostics(self):
        graph_services = {
            name: list(types)
            for name, types in self.get_service_names_and_types()
            if "entity_state" in name
        }
        return (
            f"graph={graph_services}, "
            f"odom={self.odom_received}, "
            f"get_ready={self.get_entity_client.service_is_ready()}, "
            f"set_ready={self.set_entity_client.service_is_ready()}"
        )

    def _duration_msg(self, seconds):
        return Duration(seconds=max(0.01, float(seconds))).to_msg()

    def _publish_joint_goal(self, goal_joints, duration):
        trajectory = JointTrajectory()
        trajectory.header.stamp = self.get_clock().now().to_msg()
        trajectory.header.frame_id = "base_footprint"
        trajectory.joint_names = list(self.all_joint_names)
        point = JointTrajectoryPoint()
        point.positions = [float(goal_joints[name]) for name in self.all_joint_names]
        point.velocities = [0.0] * len(self.all_joint_names)
        point.time_from_start = self._duration_msg(duration)
        trajectory.points = [point]
        self.trajectory_publisher.publish(trajectory)

    def _publish_hold(self):
        if self.state == "MOVING_ARM":
            return
        self._publish_joint_goal(self.commanded_joints, 0.01)

    def _start_arm_motion(self, goal_joints, duration, next_state):
        start_joints = dict(self.commanded_joints)
        self.arm_motion = {
            "start": start_joints,
            "goal": dict(goal_joints),
            "start_time": self._now(),
            "duration": max(0.05, float(duration)),
            "next_state": next_state,
        }
        self._publish_joint_goal(start_joints, 0.01)
        self._enter_state("MOVING_ARM")

    def _start_wait(self, duration, next_state):
        self.wait_deadline = self._now() + max(0.0, float(duration))
        self.wait_next_state = next_state

    def _begin_query(self, kind, name, max_attempts, retry_delay):
        self.query_spec = {
            "kind": kind,
            "name": name,
            "max_attempts": int(max_attempts),
            "retry_delay": float(retry_delay),
        }
        self.query_pending = None
        self.query_attempts = 0
        self.query_retry_at = 0.0

    def _start_query_call(self, now):
        spec = self.query_spec
        request = GetEntityState.Request()
        request.name = spec["name"]
        request.reference_frame = "world"
        future = self.get_entity_client.call_async(request)
        self.query_pending = {"kind": spec["kind"], "name": spec["name"], "future": future}
        self.query_attempts += 1
        self.query_retry_at = now + spec["retry_delay"]

    def _poll_query(self, now):
        if self.query_pending is not None:
            future = self.query_pending["future"]
            if not future.done():
                return
            kind = self.query_pending["kind"]
            name = self.query_pending["name"]
            self.query_pending = None
            try:
                response = future.result()
            except Exception as exc:
                self._handle_query_failure(kind, f"service exception: {exc}", now)
                return
            if response is None or not response.success:
                detail = "empty response" if response is None else getattr(
                    response, "status_message", "Gazebo reported failure"
                )
                self._handle_query_failure(kind, detail, now)
                return
            self.query_spec = None
            self.query_attempts = 0
            self._handle_query_success(kind, name, response)
            return

        if self.query_spec is None:
            return
        if self.query_attempts >= self.query_spec["max_attempts"]:
            kind = self.query_spec["kind"]
            self.query_spec = None
            self._fail(self._query_error_code(kind), f"failed to query {kind} after retries")
            return
        if now >= self.query_retry_at:
            self._start_query_call(now)

    def _query_error_code(self, kind):
        if kind == "robot_start":
            return "E_GAZEBO_UNAVAILABLE"
        return "E_OBJECT_NOT_FOUND"

    def _handle_query_failure(self, kind, detail, now):
        if self.query_spec is not None and self.query_attempts >= self.query_spec["max_attempts"]:
            self.query_spec = None
            self._fail(self._query_error_code(kind), f"failed to query {kind}: {detail}")
            return
        self.get_logger().warn(f"query {kind} failed, retrying: {detail}")
        if self.query_spec is not None:
            self.query_retry_at = now + self.query_spec["retry_delay"]
        else:
            self._fail(self._query_error_code(kind), detail)

    def _state_from_entity(self, response):
        state = response.state
        pose = state.pose
        xyz = (float(pose.position.x), float(pose.position.y), float(pose.position.z))
        yaw = quaternion_to_yaw(pose.orientation)
        return xyz, yaw, state

    def _handle_query_success(self, kind, name, response):
        xyz, yaw, _ = self._state_from_entity(response)
        if kind in ("robot_start", "robot_pick", "robot_place"):
            self._calibrate_base_from_truth(Pose2D(x=xyz[0], y=xyz[1], yaw=yaw))
            if kind == "robot_start":
                self.get_logger().info(f"robot calibrated at ({xyz[0]:.3f}, {xyz[1]:.3f}, yaw={yaw:.3f})")
                self._enter_state("NAV_TO_PICK")
            elif kind == "robot_pick":
                if self._plan_pick():
                    self._enter_state("MOVE_PREGRASP")
            else:
                if self._plan_place():
                    self._enter_state("MOVE_PREPLACE")
        elif kind == "cup_pick":
            self.pick_object_world = (xyz[0], xyz[1], xyz[2], yaw)
            self.get_logger().info(
                f"target cup {name} at ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})"
            )
            self._enter_state("QUERY_ROBOT_PICK")
        elif kind == "plate_place":
            self.place_object_world = (xyz[0], xyz[1], xyz[2], yaw)
            self.get_logger().info(
                f"target plate {name} at ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})"
            )
            self._enter_state("QUERY_ROBOT_PLACE")
        elif kind == "final_cup":
            self._handle_final_cup(response)
        else:
            self._fail("E_INTERNAL", f"unknown query kind {kind}")

    def _set_arm_finger(self, arm_values, finger_value):
        values = dict(arm_values)
        values[f"{self.active_arm}_pos_finger_joint"] = float(finger_value)
        values[f"{self.active_arm}_neg_finger_joint"] = float(finger_value)
        return values

    def _arm_all_joints(self, arm_values):
        return merge_arm_joints(self.commanded_joints, self.active_arm, arm_values)

    def _plan_pick(self):
        group, cup_obj = get_object(self.scene, self.target_cup)
        if group != "cups" or cup_obj is None:
            self._fail("E_BAD_TARGET", f"{self.target_cup} is not a cup")
            return False
        self.pick_cup_spec = cup_obj
        base_pose = self._current_base_world()
        cup_xyz = self.pick_object_world[:3]
        target_base = world_to_base_xyz(base_pose, cup_xyz)
        pre_base = (target_base[0], target_base[1], target_base[2] + self.pre_grasp_offset)
        try:
            pre_joints = inverse_kinematics_top_down(self.active_arm, pre_base, finger=0.0)
            grasp_joints = inverse_kinematics_top_down(self.active_arm, target_base, finger=0.0)
        except IKError as exc:
            self._fail("E_IK_FAIL", f"pick IK failed: {exc}")
            return False
        finger_close = finger_close_position(cup_obj["radius"], self.grasp_margin)
        self.pick_plan = {
            "pre": pre_joints,
            "grasp": grasp_joints,
            "finger_close": finger_close,
            "grasp_world": cup_xyz,
        }
        self.get_logger().info(
            f"pick plan ready: cup={self.target_cup}, finger_close={finger_close:.4f}, yaw={grasp_joints[f'{self.active_arm}_shoulder_yaw_joint']:.3f}"
        )
        return True

    def _plan_place(self):
        group, plate_obj = get_object(self.scene, self.target_plate)
        if group != "plates" or plate_obj is None:
            self._fail("E_BAD_TARGET", f"{self.target_plate} is not a plate")
            return False
        if self.pick_cup_spec is None:
            _, self.pick_cup_spec = get_object(self.scene, self.target_cup)
        self.place_plate_spec = plate_obj
        plate_center_z = self.place_object_world[2]
        plate_top_z = object_top_surface_z(plate_obj, plate_center_z)
        expected_center_z = placement_center_z(
            plate_obj,
            self.pick_cup_spec,
            plate_center_z,
            self.place_clearance,
        )
        plate_x = self.place_object_world[0]
        plate_y = self.place_object_world[1]
        place_world = (plate_x, plate_y, expected_center_z)
        pre_world = (plate_x, plate_y, expected_center_z + self.pre_place_offset)
        lift_world = (
            plate_x,
            plate_y,
            expected_center_z + self.release_lift_offset,
        )
        base_pose = self._current_base_world()
        place_base = world_to_base_xyz(base_pose, place_world)
        pre_base = world_to_base_xyz(base_pose, pre_world)
        lift_base = world_to_base_xyz(base_pose, lift_world)
        finger_close = self.pick_plan["finger_close"]
        try:
            place_joints = inverse_kinematics_top_down(
                self.active_arm, place_base, finger=finger_close
            )
            pre_joints = inverse_kinematics_top_down(
                self.active_arm, pre_base, finger=finger_close
            )
            lift_joints = inverse_kinematics_top_down(
                self.active_arm, lift_base, finger=0.0
            )
        except IKError as exc:
            self._fail("E_IK_FAIL", f"place IK failed: {exc}")
            return False
        self.place_plan = {
            "pre": pre_joints,
            "place": place_joints,
            "lift": lift_joints,
            "place_world": place_world,
            "lift_world": lift_world,
            "finger_close": finger_close,
        }
        self.get_logger().info(
            f"place plan ready: plate={self.target_plate}, "
            f"plate_top_z={plate_top_z:.4f}, "
            f"expected_center_z={expected_center_z:.4f}, "
            f"release_lift_z={lift_world[2]:.4f}"
        )
        return True

    def _attach_object(self, object_name, yaw):
        self.held_object = object_name
        self.held_yaw = float(yaw)
        self._update_held_cup(force=True)

    def _send_set_entity(self, name, xyz, yaw):
        if not self.set_entity_client.service_is_ready():
            return None
        request = SetEntityState.Request()
        state = request.state
        state.name = name
        state.pose.position.x = float(xyz[0])
        state.pose.position.y = float(xyz[1])
        state.pose.position.z = float(xyz[2])
        state.pose.orientation.x = 0.0
        state.pose.orientation.y = 0.0
        state.pose.orientation.z = math.sin(0.5 * float(yaw))
        state.pose.orientation.w = math.cos(0.5 * float(yaw))
        state.reference_frame = "world"
        return self.set_entity_client.call_async(request)

    def _poll_held_set(self):
        if self.held_set_future is None or not self.held_set_future.done():
            return
        future = self.held_set_future
        self.held_set_future = None
        try:
            response = future.result()
            if response is not None and not response.success:
                self.get_logger().warn(
                    "set_entity_state failed for held object", throttle_duration_sec=1.0
                )
        except Exception as exc:
            self.get_logger().warn(
                f"set_entity_state exception for held object: {exc}", throttle_duration_sec=1.0
            )

    def _update_held_cup(self, force=False):
        if self.held_object is None:
            return
        if not force and self.held_set_future is not None and not self.held_set_future.done():
            return
        if self.held_set_future is not None and self.held_set_future.done():
            self._poll_held_set()
        base_pose = self._current_base_world()
        local_xyz = forward_kinematics(self.active_arm, self.commanded_joints)
        world_xyz = base_to_world_xyz(base_pose, local_xyz)
        self.held_set_future = self._send_set_entity(self.held_object, world_xyz, self.held_yaw)

    def _enter_state(self, state, message=""):
        self.state = state
        self.state_message = message or state
        if state in ("NAV_TO_PICK", "NAV_DEPART_PICK", "NAV_TO_PLACE", "NAV_HOME"):
            self.navigation_phase = NAV_PHASE_APPROACH
        if state == "QUERY_ROBOT_START":
            self._begin_query("robot_start", self.robot_name, self.robot_start_retries, self.robot_start_retry_delay)
        elif state == "QUERY_CUP":
            self._begin_query("cup_pick", self.target_cup, self.query_retries, self.query_retry_delay)
        elif state == "QUERY_ROBOT_PICK":
            self._begin_query("robot_pick", self.robot_name, self.query_retries, self.query_retry_delay)
        elif state == "QUERY_PLATE":
            self._begin_query("plate_place", self.target_plate, self.query_retries, self.query_retry_delay)
        elif state == "QUERY_ROBOT_PLACE":
            self._begin_query("robot_place", self.robot_name, self.query_retries, self.query_retry_delay)
        elif state == "QUERY_FINAL_CUP":
            self._begin_query("final_cup", self.target_cup, self.query_retries, self.query_retry_delay)
        elif state == "SETTLE_AT_PICK":
            self._start_wait(self.nav_settle_sec, "QUERY_CUP")
        elif state == "SETTLE_AT_PLACE":
            self._start_wait(self.nav_settle_sec, "QUERY_PLATE")
        elif state == "SETTLE_AT_GRASP":
            self._start_wait(self.arm_settle_sec, "CLOSE_GRIPPER")
        elif state == "SETTLE_AT_PLACEDOWN":
            self._start_wait(self.arm_settle_sec, "RELEASE")
        elif state == "SETTLE_AFTER_OPEN":
            self._start_wait(self.release_settle_sec, "LIFT_AFTER_RELEASE")
        elif state == "SETTLE_AFTER_LIFT":
            self._start_wait(self.release_lift_settle_sec, "STOW_AFTER_RELEASE")
        elif state == "SETTLE_VERIFY":
            self._start_wait(self.post_place_settle_sec, "QUERY_FINAL_CUP")
        elif state == "MOVE_PREGRASP":
            self._start_arm_motion(
                self._arm_all_joints(self.pick_plan["pre"]), 1.5, "MOVE_GRASP"
            )
        elif state == "MOVE_GRASP":
            self._start_arm_motion(
                self._arm_all_joints(self.pick_plan["grasp"]), 1.0, "SETTLE_AT_GRASP"
            )
        elif state == "CLOSE_GRIPPER":
            self._attach_object(self.target_cup, self.pick_object_world[3])
            close_values = self._set_arm_finger(self.pick_plan["grasp"], self.pick_plan["finger_close"])
            self._start_arm_motion(self._arm_all_joints(close_values), 0.6, "LIFT")
        elif state == "LIFT":
            base_pose = self._current_base_world()
            cup = self.pick_object_world
            lift_world = (cup[0], cup[1], cup[2] + self.lift_offset)
            lift_base = world_to_base_xyz(base_pose, lift_world)
            try:
                lift_values = inverse_kinematics_top_down(
                    self.active_arm, lift_base, finger=self.pick_plan["finger_close"]
                )
            except IKError as exc:
                self._fail("E_IK_FAIL", f"lift IK failed: {exc}")
                return
            self._start_arm_motion(self._arm_all_joints(lift_values), 0.8, "MOVE_CARRY")
        elif state == "MOVE_CARRY":
            carry_values = self._set_arm_finger(carry_joints(self.active_arm), self.pick_plan["finger_close"])
            self._start_arm_motion(self._arm_all_joints(carry_values), 1.5, "NAV_DEPART_PICK")
        elif state == "MOVE_PREPLACE":
            self._start_arm_motion(
                self._arm_all_joints(self.place_plan["pre"]), 1.5, "MOVE_PLACEDOWN"
            )
        elif state == "MOVE_PLACEDOWN":
            self._start_arm_motion(
                self._arm_all_joints(self.place_plan["place"]), 1.0, "SETTLE_AT_PLACEDOWN"
            )
        elif state == "RELEASE":
            place_xyz = self.place_plan["place_world"]
            self.held_set_future = self._send_set_entity(self.target_cup, place_xyz, self.held_yaw)
            if self.held_set_future is None:
                self._fail(
                    "E_GAZEBO_UNAVAILABLE",
                    "/set_entity_state is unavailable while releasing the cup",
                )
                return
            self.held_object = None
            open_values = self._set_arm_finger(self.place_plan["place"], 0.0)
            self._start_arm_motion(
                self._arm_all_joints(open_values),
                self.release_open_duration,
                "SETTLE_AFTER_OPEN",
            )
        elif state == "LIFT_AFTER_RELEASE":
            self._start_arm_motion(
                self._arm_all_joints(self.place_plan["lift"]),
                self.release_lift_duration,
                "SETTLE_AFTER_LIFT",
            )
        elif state == "STOW_AFTER_RELEASE":
            self._start_arm_motion(
                self._arm_all_joints(stow_joints(self.active_arm)), 1.2, "SETTLE_VERIFY"
            )
        self._publish_status(force=True)

    def _handle_final_cup(self, response):
        xyz, yaw, state = self._state_from_entity(response)
        plate_x = self.place_object_world[0]
        plate_y = self.place_object_world[1]
        expected_z = self.place_plan["place_world"][2]
        xy_error = math.hypot(xyz[0] - plate_x, xyz[1] - plate_y)
        z_error = abs(xyz[2] - expected_z)
        twist = state.twist
        linear_speed = math.sqrt(
            twist.linear.x ** 2 + twist.linear.y ** 2 + twist.linear.z ** 2
        )
        angular_speed = math.sqrt(
            twist.angular.x ** 2 + twist.angular.y ** 2 + twist.angular.z ** 2
        )
        upright_cosine = quaternion_upright_cosine(state.pose.orientation)
        self.get_logger().info(
            f"final cup check: xy_error={xy_error:.4f}, z_error={z_error:.4f}, "
            f"linear_speed={linear_speed:.4f}, angular_speed={angular_speed:.4f}, "
            f"upright_cosine={upright_cosine:.4f}"
        )
        if (
            xy_error <= self.max_place_xy_error
            and z_error <= self.max_place_z_error
            and linear_speed <= self.max_final_speed
            and angular_speed <= self.max_final_angular_speed
            and upright_cosine >= 0.95
        ):
            self.get_logger().info(f"placement verified for {self.target_cup} on {self.target_plate}")
            self._enter_state("NAV_HOME")
            return
        self._fail(
            "E_PLACE_MISS",
            f"placement check failed: xy={xy_error:.4f}, z={z_error:.4f}, "
            f"v={linear_speed:.4f}, w={angular_speed:.4f}, upright={upright_cosine:.4f}",
        )

    def _fail(self, error_code, message):
        self._stop_base()
        self.arm_motion = None
        self.wait_deadline = None
        self.query_spec = None
        self.query_pending = None
        self.mission_active = False
        self.mission_end_time = self._now()
        self.error_code = error_code
        self.state = "FAILED"
        self.state_message = message
        self.get_logger().error(f"{error_code}: {message}")
        self._publish_status(force=True)

    def _succeed(self):
        self._stop_base()
        self.arm_motion = None
        self.wait_deadline = None
        self.query_spec = None
        self.query_pending = None
        self.mission_active = False
        self.mission_end_time = self._now()
        self.error_code = ""
        self.state = "SUCCEEDED"
        self.state_message = "mission completed"
        self.get_logger().info(
            f"mission succeeded in {self.mission_end_time - self.mission_start_time:.2f} s"
        )
        self._publish_status(force=True)

    def _begin_mission(self, target_cup, target_plate, active_arm):
        if self.state != "IDLE" or self.mission_active or self.state == "RESETTING":
            return False, f"mission node is busy in state {self.state}"
        target_cup = target_cup or self.default_cup
        target_plate = target_plate or self.default_plate
        active_arm = active_arm or self.default_arm
        if active_arm not in ARM_BASE_Y:
            return False, f"unknown active arm: {active_arm}"
        cup_group, cup_obj = get_object(self.scene, target_cup)
        plate_group, plate_obj = get_object(self.scene, target_plate)
        if cup_group != "cups" or cup_obj is None:
            return False, f"unknown cup: {target_cup}"
        if plate_group != "plates" or plate_obj is None:
            return False, f"unknown plate: {target_plate}"
        if cup_obj["table"] not in self.scene["stations"]:
            return False, f"no station for {cup_obj['table']}"
        if plate_obj["table"] not in self.scene["stations"]:
            return False, f"no station for {plate_obj['table']}"

        self.target_cup = target_cup
        self.target_plate = target_plate
        self.active_arm = active_arm
        self.error_code = ""
        self.held_object = None
        self.held_set_future = None
        self.pick_object_world = None
        self.place_object_world = None
        self.pick_plan = None
        self.place_plan = None
        self.pick_cup_spec = None
        self.place_plate_spec = None
        self.arm_motion = None
        self.wait_deadline = None
        self.query_spec = None
        self.query_pending = None
        self.commanded_joints = {name: 0.0 for name in self.all_joint_names}
        self.mission_active = True
        self.mission_start_time = self._now()
        self.mission_end_time = None
        self.state = "WAIT_SERVICES"
        self.state_message = "waiting for Gazebo entity services and /odom"
        self.get_logger().info(
            f"mission requested: {target_cup} -> {target_plate} with {active_arm}"
        )
        self._publish_status(force=True)
        return True, "mission accepted"

    def _on_run_mission(self, request, response):
        accepted, message = self._begin_mission(
            request.target_cup, request.target_plate, request.active_arm
        )
        response.accepted = accepted
        response.message = message
        return response

    def _begin_reset(self, reset_robot, reset_objects):
        held_name = self.held_object
        self._stop_base()
        self.mission_active = False
        self.arm_motion = None
        self.wait_deadline = None
        self.query_spec = None
        self.query_pending = None
        self.error_code = ""
        self.mission_start_time = None
        self.mission_end_time = None
        self.commanded_joints = {name: 0.0 for name in self.all_joint_names}
        self._publish_joint_goal(self.commanded_joints, 0.8)
        self.held_object = None
        self.held_set_future = None
        self.reset_robot_requested = bool(reset_robot)

        initial = entity_initial_poses(self.scene)
        names = []
        if reset_objects:
            names.extend(obj["name"] for _, obj in iter_objects(self.scene))
        elif held_name is not None:
            names.append(held_name)
        if reset_robot:
            names.append(self.robot_name)

        self.reset_entities = []
        for name in names:
            x, y, z, yaw = initial[name]
            self.reset_entities.append((name, (x, y, z), yaw))
        self.reset_index = 0
        self.reset_future = None
        self.reset_had_error = False
        self.reset_ready_deadline = time.monotonic() + self.reset_service_timeout_sec
        self.reset_call_deadline = None
        self.reset_last_wait_log_time = -1e9
        self.reset_pending_name = None

        if not self.reset_entities:
            self.state = "IDLE"
            self.state_message = "nothing to reset"
            self._publish_status(force=True)
            return True, "nothing to reset"

        self.state = "RESETTING"
        self.state_message = "resetting scene"
        self._publish_status(force=True)
        return True, "scene reset started"

    def _on_reset_scene(self, request, response):
        success, message = self._begin_reset(bool(request.reset_robot), bool(request.reset_objects))
        response.success = success
        response.message = message
        return response

    def _on_attach_object(self, request, response):
        group, obj = get_object(self.scene, request.object_name)
        if obj is None:
            response.success = False
            response.message = f"unknown object {request.object_name}"
            return response
        self.held_object = request.object_name
        self.held_yaw = float(obj["pose"].get("yaw", 0.0))
        response.success = True
        response.message = f"attached {group}:{request.object_name}"
        return response

    def _on_detach_object(self, request, response):
        if self.held_object is None:
            response.success = True
            response.message = "no object held"
        elif request.object_name and request.object_name != self.held_object:
            response.success = False
            response.message = f"held object is {self.held_object}"
        else:
            self.held_object = None
            response.success = True
            response.message = "object detached"
        return response

    def _tick_arm_motion(self, now):
        motion = self.arm_motion
        if motion is None:
            self._fail("E_INTERNAL", "arm motion state without active motion")
            return
        elapsed = max(0.0, now - motion["start_time"])
        alpha = min(1.0, elapsed / motion["duration"])
        smooth = smoothstep(alpha)
        self.commanded_joints = interpolate_joints(motion["start"], motion["goal"], smooth)
        self._publish_joint_goal(self.commanded_joints, 0.01)
        if self.held_object is not None:
            self._update_held_cup()
        if elapsed >= motion["duration"]:
            self.commanded_joints = dict(motion["goal"])
            self._publish_joint_goal(self.commanded_joints, 0.01)
            next_state = motion["next_state"]
            self.arm_motion = None
            if self.held_object is not None:
                self._update_held_cup(force=True)
            self._enter_state(next_state)

    def _tick_navigation(self, target_pose, kind, now):
        current = self._current_base_world()
        result = compute_waypoint_command(
            current,
            target_pose,
            max_linear=self.max_linear_speed,
            max_angular=self.max_angular_speed,
            position_tolerance=self.nav_position_tolerance,
            yaw_tolerance=self.nav_yaw_tolerance,
            phase=self.navigation_phase,
            capture_radius=self.nav_capture_radius,
            recovery_radius=self.nav_recovery_radius,
        )
        self.navigation_phase = result.phase
        self._publish_twist(result.command.linear, result.command.angular)
        if now - self.last_nav_log_time >= 1.0:
            self.last_nav_log_time = now
            self.get_logger().info(
                f"nav {kind}: phase={result.phase}, distance={result.distance:.3f}, "
                f"heading_error={result.heading_error:.3f}"
            )
        if not result.arrived:
            return
        self._stop_base()
        if kind == "pick":
            self._enter_state("SETTLE_AT_PICK")
        elif kind == "place":
            self._enter_state("SETTLE_AT_PLACE")
        elif kind == "depart_pick":
            self._enter_state("NAV_TO_PLACE")
        else:
            self._succeed()

    def _departure_pose_for_table(self, table_name):
        table = get_table(self.scene, table_name)
        station = get_station(self.scene, table_name)
        y = float(table["y"]) - 0.5 * float(table["size_y"]) - 0.55
        return Pose2D(x=station.x, y=y, yaw=station.yaw)

    def _tick_reset(self):
        if not self.set_entity_client.service_is_ready():
            now_monotonic = time.monotonic()
            if self.reset_ready_deadline is None:
                self.reset_ready_deadline = now_monotonic + self.reset_service_timeout_sec
            if (
                self.reset_ready_deadline is not None
                and now_monotonic >= self.reset_ready_deadline
            ):
                self._fail(
                    "E_GAZEBO_UNAVAILABLE",
                    "/set_entity_state service is not available while resetting scene",
                )
                return
            if now_monotonic - self.reset_last_wait_log_time >= 1.0:
                self.reset_last_wait_log_time = now_monotonic
                self.get_logger().warn(
                    "waiting for /set_entity_state service before reset; "
                    + self._entity_service_diagnostics()
                )
            return
        self.reset_ready_deadline = None

        if self.reset_future is not None:
            if not self.reset_future.done():
                if (
                    self.reset_call_deadline is not None
                    and time.monotonic() >= self.reset_call_deadline
                ):
                    try:
                        self.reset_future.cancel()
                    except Exception:
                        pass
                    pending_name = self.reset_pending_name or "scene entity"
                    self._fail(
                        "E_GAZEBO_UNAVAILABLE",
                        f"/set_entity_state timed out while resetting {pending_name}",
                    )
                return
            future = self.reset_future
            self.reset_future = None
            self.reset_call_deadline = None
            pending_name = self.reset_pending_name or "scene entity"
            self.reset_pending_name = None
            try:
                response = future.result()
                if response is None or not response.success:
                    self.reset_had_error = True
                    detail = "empty response" if response is None else response.status_message
                    self.get_logger().warn(f"failed to reset {pending_name}: {detail}")
            except Exception as exc:
                self.reset_had_error = True
                self.get_logger().warn(f"failed to reset {pending_name}: {exc}")
            self.reset_index += 1

        if self.reset_index >= len(self.reset_entities):
            self.reset_call_deadline = None
            self.reset_pending_name = None
            if self.reset_had_error:
                self._fail("E_GAZEBO_UNAVAILABLE", "scene reset completed with errors")
                return
            if self.reset_robot_requested:
                home_pose = get_home(self.scene)
                self.odom_to_world = compose_pose(home_pose, inverse_pose(self.odom_pose))
            self.state = "IDLE"
            self.state_message = "scene reset complete"
            self._publish_status(force=True)
            self.get_logger().info(self.state_message)
            return

        name, xyz, yaw = self.reset_entities[self.reset_index]
        self.reset_pending_name = name
        self.get_logger().info(
            f"reset {self.reset_index + 1}/{len(self.reset_entities)}: {name}"
        )
        self.reset_future = self._send_set_entity(name, xyz, yaw)
        if self.reset_future is None:
            return
        self.reset_call_deadline = time.monotonic() + self.reset_call_timeout_sec

    def _publish_status(self, force=False):
        now = self._now()
        if not force and now - self.last_status_time < 0.2:
            return
        self.last_status_time = now
        message = MissionStatus()
        message.header.stamp = self.get_clock().now().to_msg()
        message.state = self.state
        message.message = self.state_message
        message.error_code = self.error_code
        message.target_cup = self.target_cup
        message.target_plate = self.target_plate
        message.active_arm = self.active_arm
        message.holding_object = self.held_object is not None
        if self.mission_start_time is not None:
            end_time = self.mission_end_time if self.mission_end_time is not None else now
            message.elapsed_sec = max(0.0, end_time - self.mission_start_time)
        else:
            message.elapsed_sec = 0.0
        self.status_publisher.publish(message)

    def _tick(self):
        now = self._now()
        self._poll_held_set()

        if not self.auto_start_consumed and self.auto_start and self.state == "IDLE" and now >= self.auto_start_due:
            self.auto_start_consumed = True
            accepted, message = self._begin_mission(
                self.target_cup, self.target_plate, self.active_arm
            )
            if not accepted:
                self._fail("E_AUTOSTART", message)

        if (
            self.mission_active
            and self.odom_received
            and self.state not in ("WAIT_SERVICES", "RESETTING")
            and self.base_upright_cosine < self.min_base_upright
        ):
            self._fail(
                "E_ROBOT_TIPPED",
                f"base upright cosine {self.base_upright_cosine:.3f} is below "
                f"{self.min_base_upright:.3f}",
            )

        if self.state == "WAIT_SERVICES":
            if (
                self.odom_received
                and self.get_entity_client.service_is_ready()
                and self.set_entity_client.service_is_ready()
            ):
                self._enter_state("QUERY_ROBOT_START")
            elif now - self.mission_start_time > self.wait_services_timeout_sec:
                self._fail(
                    "E_GAZEBO_UNAVAILABLE",
                    "timed out waiting for Gazebo entity services and /odom; "
                    + self._entity_service_diagnostics(),
                )
            elif now - self.last_wait_services_log_time >= 1.0:
                self.last_wait_services_log_time = now
                self.get_logger().warn(
                    "waiting for Gazebo entity services and /odom; "
                    + self._entity_service_diagnostics()
                )
        elif self.state == "RESETTING":
            self._tick_reset()
        elif self.state == "MOVING_ARM":
            self._tick_arm_motion(now)
        elif self.state == "NAV_TO_PICK":
            _, cup_obj = get_object(self.scene, self.target_cup)
            if cup_obj is None or cup_obj["table"] not in self.scene["stations"]:
                self._fail("E_CONFIG", f"missing station for {self.target_cup}")
            else:
                self._tick_navigation(get_station(self.scene, cup_obj["table"]), "pick", now)
        elif self.state == "NAV_DEPART_PICK":
            _, cup_obj = get_object(self.scene, self.target_cup)
            if cup_obj is None or cup_obj["table"] not in self.scene["stations"]:
                self._fail("E_CONFIG", f"missing station for {self.target_cup}")
            else:
                departure = self._departure_pose_for_table(cup_obj["table"])
                self._tick_navigation(departure, "depart_pick", now)
        elif self.state == "NAV_TO_PLACE":
            _, plate_obj = get_object(self.scene, self.target_plate)
            if plate_obj is None or plate_obj["table"] not in self.scene["stations"]:
                self._fail("E_CONFIG", f"missing station for {self.target_plate}")
            else:
                self._tick_navigation(get_station(self.scene, plate_obj["table"]), "place", now)
        elif self.state == "NAV_HOME":
            self._tick_navigation(get_home(self.scene), "home", now)
        elif self.state in WAIT_STATES:
            if self.wait_deadline is not None and now >= self.wait_deadline:
                next_state = self.wait_next_state
                self.wait_deadline = None
                self.wait_next_state = None
                self._enter_state(next_state)

        self._poll_query(now)

        if self.held_object is not None and self.state not in ("MOVING_ARM", "RESETTING"):
            self._update_held_cup()

        self._publish_hold()
        self._publish_status()


def main(args=None):
    rclpy.init(args=args)
    node = Demo2MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._stop_base()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
