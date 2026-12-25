"""Command-line client for the Demo2 V1 baseline mission node."""

import argparse
import sys
import time

import rclpy
from rclpy.node import Node

from demo2_interfaces.msg import MissionStatus
from demo2_interfaces.srv import ResetScene, RunMission


class MissionCli(Node):
    def __init__(self):
        super().__init__("demo2_mission_cli")
        self.last_status = None
        self.status_history = []
        self.reset_client = self.create_client(ResetScene, "/demo2/scene/reset")
        self.run_client = self.create_client(RunMission, "/demo2/run_mission")
        self.status_subscription = self.create_subscription(
            MissionStatus, "/demo2/mission_status", self._on_status, 20
        )

    def _on_status(self, message):
        self.last_status = message
        if not self.status_history or self.status_history[-1] != message.state:
            self.status_history.append(message.state)

    def _wait_for_service(self, client, name, timeout_sec):
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if client.wait_for_service(timeout_sec=0.25):
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        print(f"timeout waiting for service {name}", file=sys.stderr)
        return False

    def _call(self, client, request, timeout_sec=5.0):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_sec)
        if not future.done():
            return None
        try:
            return future.result()
        except Exception as exc:
            print(f"service call failed: {exc}", file=sys.stderr)
            return None

    def reset_scene(self, timeout_sec=15.0):
        request = ResetScene.Request()
        request.reset_robot = True
        request.reset_objects = True
        self.status_history.clear()
        self.last_status = None
        response = self._call(self.reset_client, request)
        if response is None:
            return False
        print(f"reset: {response.message}")
        if not response.success:
            return False
        deadline = time.monotonic() + timeout_sec
        saw_resetting = "RESETTING" in self.status_history
        idle_since = None
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.last_status is None:
                continue
            if self.last_status.state == "RESETTING":
                saw_resetting = True
                idle_since = None
            elif self.last_status.state == "IDLE" and saw_resetting:
                print("reset complete")
                return True
            elif self.last_status.state == "IDLE":
                if idle_since is None:
                    idle_since = time.monotonic()
                elif time.monotonic() - idle_since >= 0.6:
                    print("reset complete")
                    return True
            elif self.last_status.state == "FAILED":
                detail = self.last_status.error_code or self.last_status.message
                print(f"reset failed: {detail} - {self.last_status.message}", file=sys.stderr)
                return False
        if self.last_status is not None:
            detail = self.last_status.error_code or self.last_status.message
            print(
                f"timeout waiting for scene reset (last state: {self.last_status.state}, {detail})",
                file=sys.stderr,
            )
        else:
            print("timeout waiting for scene reset (no status received)", file=sys.stderr)
        return False

    def run_mission(self, cup, plate, arm, timeout_sec):
        request = RunMission.Request()
        request.target_cup = cup
        request.target_plate = plate
        request.active_arm = arm
        response = self._call(self.run_client, request)
        if response is None:
            return 1
        print(f"mission request: {response.message}")
        if not response.accepted:
            return 1

        deadline = time.monotonic() + timeout_sec
        last_printed_state = None
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.last_status is None:
                continue
            if self.last_status.state != last_printed_state:
                last_printed_state = self.last_status.state
                detail = self.last_status.error_code or self.last_status.message
                print(f"[{last_printed_state}] {detail}")
            if self.last_status.state == "SUCCEEDED":
                print(f"mission succeeded in {self.last_status.elapsed_sec:.2f} s")
                return 0
            if self.last_status.state == "FAILED":
                print(
                    f"mission failed: {self.last_status.error_code} - {self.last_status.message}",
                    file=sys.stderr,
                )
                return 1
        print("mission timed out", file=sys.stderr)
        return 1


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run the Demo2 V1 pick-and-place baseline")
    parser.add_argument("--cup", default="", help="target cup entity name, e.g. cup_red")
    parser.add_argument("--plate", default="", help="target plate entity name, e.g. plate_green")
    parser.add_argument("--arm", default="", help="active arm: left_arm or right_arm")
    parser.add_argument("--timeout", type=float, default=180.0, help="wall-clock timeout in seconds")
    parser.add_argument("--reset-before", action="store_true", help="reset robot and objects before running")
    parser.add_argument("--reset-only", action="store_true", help="reset scene and exit")
    return parser.parse_known_args(argv)


def main(argv=None):
    args, ros_args = parse_args(sys.argv[1:] if argv is None else argv)
    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = MissionCli()
    exit_code = 0
    try:
        if not node._wait_for_service(node.reset_client, "/demo2/scene/reset", 20.0):
            return 2
        if not node._wait_for_service(node.run_client, "/demo2/run_mission", 20.0):
            return 2
        if args.reset_before or args.reset_only:
            if not node.reset_scene():
                return 2
        if args.reset_only:
            return 0
        exit_code = node.run_mission(args.cup, args.plate, args.arm, args.timeout)
    except KeyboardInterrupt:
        exit_code = 130
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
