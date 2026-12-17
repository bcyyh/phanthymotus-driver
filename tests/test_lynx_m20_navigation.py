"""Offline unit tests for the S10-inspired Lynx M20 Pro navigation actuator card."""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "deep_robotics/lynx_m20"
for entry in (str(ROOT), str(DRIVER)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from common.vendor_runtime import DriverBundle


def _load_device():
    existing = sys.modules.get("lynx_m20_contract")
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location("lynx_m20_contract", DRIVER / "device.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules["lynx_m20_contract"] = module
    spec.loader.exec_module(module)
    return module


device = _load_device()


def _ack(msg_type: int, command: int, code: int | str = 0) -> dict:
    return {"PatrolDevice": {"Type": msg_type, "Command": command, "Items": {"ErrorCode": code}}}


def _status_reply(items: dict) -> dict:
    return {"PatrolDevice": {"Type": 1007, "Command": 1, "Items": items}}


class NavigationCardTests(unittest.TestCase):
    def setUp(self):
        self.native = Mock()
        self.native.enabled = True
        self.motion = {"state": 17, "fresh": True, "age_s": 0.1, "vel_x": 0.0, "vel_y": 0.0, "vel_yaw": 0.0}
        self.nodes = SimpleNamespace(
            native=self.native,
            _active_motion=None,
            motion_summary=lambda: dict(self.motion),
        )
        self.plugin = device.M20ProNavigationPlugin(self.nodes)
        self.bundle = DriverBundle([self.plugin])

    def call(self, **arguments):
        return self.bundle.dispatch("navigation", arguments)

    def test_schema_matches_s10_safety_contract_and_canvas_choices(self):
        tool_def, = self.bundle.get_all_tools()
        self.assertEqual(("navigation", "actuator"), (tool_def["name"], tool_def["type"]))
        schema = tool_def["inputSchema"]
        self.assertIs(True, schema["x-is-dangerous"])
        self.assertEqual(["base", "map"], schema["x-resource"])
        self.assertEqual(["check", "status", "cancel", "goal", "localize"], list(schema["x-action-params"]))
        self.assertEqual([], schema["x-action-params"]["check"]["params"])
        self.assertEqual([], schema["x-action-params"]["status"]["params"])
        self.assertEqual([], schema["x-action-params"]["cancel"]["params"])
        self.assertEqual(
            ["x", "y", "z", "yaw", "map_id", "point_type", "gait", "speed", "reverse", "avoid_obstacles", "autonomous", "confirm"],
            schema["x-action-params"]["goal"]["params"],
        )
        self.assertEqual(["x", "y", "z", "yaw", "confirm"], schema["x-action-params"]["localize"]["params"])

        props = schema["properties"]
        self.assertEqual("check", props["action"]["default"])
        for key in ("action", "point_type", "gait", "speed", "reverse", "avoid_obstacles", "autonomous", "confirm"):
            choices = props[key]["oneOf"]
            self.assertEqual(props[key]["enum"], [entry["const"] for entry in choices])
            self.assertEqual(props[key]["default"], choices[0]["const"])
            self.assertTrue(all(entry["title"] for entry in choices))

        self.assertEqual({"state": "ready"}, self.call(action="start"))
        info = self.call(action="info")
        self.assertEqual(self.call(action="check"), info)
        self.assertEqual(("ready", True, True, [], [], "rl_control", True),
                         (info["state"], info["goal_ready"], info["localize_ready"],
                          info["goal_blockers"], info["localize_blockers"],
                          info["motion_state_name"], info["motion_fresh"]))
        self.assertEqual({"state": "idle"}, self.call(action="stop"))

        with self.assertRaises(ValueError):
            self.call(action="bogus", x=1, y=2, yaw=0, confirm=True)
        self.native.request.assert_not_called()

    def test_goal_and_localize_require_confirm_and_validate_inputs(self):
        for action in ("goal", "localize"):
            for bad_confirm in (None, False, "true", 1):
                with self.subTest(action=action, confirm=bad_confirm):
                    res = self.call(action=action, x=1.0, y=2.0, yaw=0.0, confirm=bad_confirm)
                    self.assertEqual(("confirmation_required", False, False),
                                     (res["state"], res["arrival_confirmed"], res["physical_state_confirmed"]))
                    self.assertTrue(res["message"])

        bad_goal_cases = (
            {"y": 0, "yaw": 0},
            {"x": float("nan"), "y": 0, "yaw": 0},
            {"x": 0, "y": float("inf"), "yaw": 0},
            {"x": True, "y": 0, "yaw": 0},
            {"x": 0, "y": 0, "z": "bad", "yaw": 0},
            {"x": 0, "y": 0, "yaw": False},
            {"x": 0, "y": 0, "yaw": 0, "map_id": -1},
            {"x": 0, "y": 0, "yaw": 0, "map_id": True},
            {"x": 0, "y": 0, "yaw": 0, "point_type": 5},
            {"x": 0, "y": 0, "yaw": 0, "point_type": True},
            {"x": 0, "y": 0, "yaw": 0, "speed": 3},
            {"x": 0, "y": 0, "yaw": 0, "gait": "basic"},
            {"x": 0, "y": 0, "yaw": 0, "reverse": "yes"},
            {"x": 0, "y": 0, "yaw": 0, "avoid_obstacles": 1},
            {"x": 0, "y": 0, "yaw": 0, "autonomous": 0},
        )
        for bad in bad_goal_cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.call(action="goal", confirm=True, **bad)
        self.native.request.assert_not_called()

    def test_preconditions_block_unsafe_goal_and_localize(self):
        # Active chassis velocity stream blocks both goal and localize.
        self.nodes._active_motion = {"action": "velocity"}
        self.assertEqual(("precondition_failed", "chassis_motion_active"),
                         (self.call(action="goal", x=1, y=2, yaw=0, confirm=True)["state"],
                          self.call(action="goal", x=1, y=2, yaw=0, confirm=True)["reason"]))
        self.assertEqual(("precondition_failed", "chassis_motion_active"),
                         (self.call(action="localize", x=1, y=2, yaw=0, confirm=True)["state"],
                          self.call(action="localize", x=1, y=2, yaw=0, confirm=True)["reason"]))
        self.nodes._active_motion = None

        # Non-standing fresh posture blocks goal.
        for bad_state, name in ((2, "soft_estop"), (3, "damping"), (4, "lie")):
            with self.subTest(posture=name):
                self.motion = {"state": bad_state, "fresh": True, "age_s": 0.2, "vel_x": 0.0}
                res = self.call(action="goal", x=1, y=2, yaw=0, confirm=True)
                self.assertEqual(("precondition_failed", "robot_not_standing", name),
                                 (res["state"], res["reason"], res["motion_state_name"]))
        # Measured non-zero velocity blocks localize.
        self.motion = {"state": 17, "fresh": True, "age_s": 0.1, "vel_x": 0.25}
        loc_blocked = self.call(action="localize", x=1, y=2, yaw=0, confirm=True)
        self.assertEqual(("precondition_failed", "robot_moving"), (loc_blocked["state"], loc_blocked["reason"]))

        # Disabled basic_server returns disabled without calling native.request.
        self.motion = {"state": 17, "fresh": True, "age_s": 0.1, "vel_x": 0.0}
        self.native.enabled = False
        self.assertEqual("disabled", self.call(action="goal", x=1, y=2, yaw=0, confirm=True)["state"])
        self.assertEqual("disabled", self.call(action="localize", x=1, y=2, yaw=0, confirm=True)["state"])
        self.assertEqual(["disabled"], self.call(action="check")["goal_blockers"])
        self.native.request.assert_not_called()

    def test_goal_payload_task_lock_status_resolution_and_cancel(self):
        # Goal sends exact M20 1003/1 wire fields and never claims arrival.
        self.native.request.return_value = _ack(1003, 1, 0)
        res = self.call(
            action="goal", x=2.5, y=-1.0, z="", yaw="", map_id=7,
            point_type=2, gait="agile_stairs", speed=1,
            reverse=True, avoid_obstacles=False, autonomous=False, confirm=True,
        )
        self.assertEqual(("acknowledged", False, False),
                         (res["state"], res["arrival_confirmed"], res["physical_state_confirmed"]))
        self.assertEqual(["state", "message"], list(res)[:2])
        self.assertEqual(7, res["active_task"]["target"]["map_id"])
        self.native.request.assert_called_with(1003, 1, {
            "Value": 0, "MapID": 7, "PosX": 2.5, "PosY": -1.0, "PosZ": 0.0, "AngleYaw": 0.0,
            "PointInfo": 2, "Gait": device.GAITS["agile_stairs"], "Speed": 1,
            "Manner": 1, "ObsMode": 1, "NavMode": 0,
        })

        # While active_task is set, second goal and localize are rejected locally as task_in_progress.
        self.assertEqual("task_in_progress", self.call(action="goal", x=3, y=0, yaw=0, confirm=True)["state"])
        self.assertEqual("task_in_progress", self.call(action="localize", x=0, y=0, yaw=0, confirm=True)["state"])
        self.assertEqual(1, self.native.request.call_count)

        # Lifecycle stop must NEVER transmit native cancel (1004/1).
        self.assertEqual({"state": "idle"}, self.call(action="stop"))
        self.assertEqual(1, self.native.request.call_count)

        # Running status keeps active_task and arrival_confirmed=False.
        self.native.request.return_value = _status_reply({"NavState": "running"})
        running = self.call(action="status")
        self.assertEqual(("status", "running", False), (running["state"], running["task_state"], running["arrival_confirmed"]))
        self.assertIsNotNone(running["active_task"])

        # Completed status confirms arrival and releases active_task.
        self.native.request.return_value = _status_reply({"NavStatus": {"Status": "completed"}})
        done = self.call(action="status")
        self.assertEqual(("completed", "completed", True, True, None),
                         (done["state"], done["task_state"], done["arrival_confirmed"],
                          done["physical_state_confirmed"], done["active_task"]))

        # Localize sends 2101/1 cleanly now that active_task is cleared.
        self.native.request.return_value = _ack(2101, 1, 0)
        loc = self.call(action="localize", x=1.0, y=2.0, z=0.5, yaw=1.5, confirm=True)
        self.assertEqual(("acknowledged", False), (loc["state"], loc["physical_state_confirmed"]))
        self.native.request.assert_called_with(2101, 1, {"PosX": 1.0, "PosY": 2.0, "PosZ": 0.5, "Yaw": 1.5})

        # Unconfirmed goal still latches active_task; acknowledged cancel releases it without confirm.
        self.native.request.side_effect = TimeoutError("timeout")
        unconf = self.call(action="goal", x=0.5, y=0.5, yaw=0.0, confirm=True)
        self.assertEqual(("unconfirmed", "reply_timeout"), (unconf["state"], unconf["reason"]))
        self.assertIsNotNone(unconf["active_task"])

        self.native.request.side_effect = None
        self.native.request.return_value = _ack(1004, 1, 9)
        rej_cancel = self.call(action="cancel")
        self.assertEqual(("rejected", 9), (rej_cancel["state"], rej_cancel["vendor_error_code"]))
        self.assertIsNotNone(rej_cancel["active_task"])

        self.native.request.return_value = _ack(1004, 1, 0)
        ok_cancel = self.call(action="cancel")
        self.assertEqual(("acknowledged", None), (ok_cancel["state"], ok_cancel["active_task"]))
        self.assertIn("cancelled_task", ok_cancel)
        self.native.request.assert_called_with(1004, 1)

    def test_reply_classifications_and_status_error_branches(self):
        # Rejected or disabled goal never latches active_task.
        self.native.request.return_value = _ack(1003, 1, 15)
        rej = self.call(action="goal", x=0, y=0, yaw=0, confirm=True)
        self.assertEqual(("rejected", 15, None), (rej["state"], rej["vendor_error_code"], rej["active_task"]))

        self.native.request.return_value = {"state": "disabled"}
        self.assertEqual(("disabled", None), (self.call(action="goal", x=0, y=0, yaw=0, confirm=True)["state"],
                                              self.call(action="check")["active_task"]))

        # Status classification across all states and transport errors.
        for items, expected_state, expected_task in (
            ({"TaskState": "cancelled"}, "cancelled", "cancelled"),
            ({"Status": "failed"}, "failed", "failed"),
            ({"State": "idle"}, "status", "idle"),
            ({"State": "mystery_code"}, "status", "unknown"),
            ({}, "status", "unknown"),
        ):
            with self.subTest(items=items):
                self.native.request.return_value = _status_reply(items)
                st = self.call(action="status")
                self.assertEqual((expected_state, expected_task, False),
                                 (st["state"], st["task_state"], st["arrival_confirmed"]))

        for raw, expected_state in (
            ({"state": "disabled"}, "disabled"),
            (_status_reply({"ErrorCode": 11}), "status_unavailable"),
            (_status_reply({"ErrorCode": False}), "status_unavailable"),
            ({"PatrolDevice": "bad"}, "status_unavailable"),
            (None, "status_unavailable"),
        ):
            with self.subTest(raw=raw):
                self.native.request.return_value = raw
                self.assertEqual(expected_state, self.call(action="status")["state"])

        for exc, expected_reason in (
            (TimeoutError("t"), "reply_timeout"),
            (OSError("net"), "transport_error"),
            (ValueError("bad"), "invalid_reply"),
        ):
            with self.subTest(exc=type(exc).__name__):
                self.native.request.side_effect = exc
                st = self.call(action="status")
                self.assertEqual(("status_unavailable", expected_reason), (st["state"], st["reason"]))

        # Invalid age_s (negative/NaN/stale) is treated as not fresh.
        for bad_age in (-1.0, float("nan"), 5.0):
            with self.subTest(bad_age=bad_age):
                self.motion = {"state": 4, "fresh": True, "age_s": bad_age, "vel_x": 0.5}
                chk = self.call(action="check")
                self.assertEqual((False, False), (chk["motion_fresh"], chk["measured_moving"]))

    def test_motion_summary_freshness(self):
        nodes = object.__new__(device.M20Nodes)
        nodes.lock = threading.Lock()
        nodes.values = {"motion_info": {"data": {"motion_state": {"state": 17}, "gait_state": {"gait": 1}}}}
        nodes._received_at = {"motion_info": time.monotonic()}
        self.assertEqual((17, True), (nodes.motion_summary()["state"], nodes.motion_summary()["fresh"]))
        nodes._received_at["motion_info"] = time.monotonic() - 5.0
        self.assertEqual((17, False), (nodes.motion_summary()["state"], nodes.motion_summary()["fresh"]))


if __name__ == "__main__":
    unittest.main()
