"""Tests for ManipulatorFSM LASER_GRASP completion and timeout behavior."""

from __future__ import annotations

import json
from pathlib import Path

from types import SimpleNamespace

from host_brain.fsm import ArmState, ManipulatorFSM
from host_brain.kinematics import ManipulatorKinematics
from host_brain.vision import PointingGestureResult, is_pointing_gesture

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_laser_grasp_completes_when_distance_below_threshold() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)
    fsm.transition(ArmState.LASER_GRASP)

    # First step with distance > grasp_distance_mm lowers shoulder
    cmd = fsm.step({"distance_mm": 150.0}, None, None)
    assert cmd["cmd"] == "set_joints"
    assert fsm.state == ArmState.LASER_GRASP

    # Once distance_mm <= grasp_distance_mm, grasp step advances to 1 (closing gripper)
    cmd = fsm.step({"distance_mm": 50.0}, None, None)
    assert fsm.state == ArmState.LASER_GRASP
    assert fsm._grasp_step == 1

    # Simulate 0.8s elapsed in step 1 -> step 2 -> DELIVER
    fsm._state_entered_at -= 1.0
    fsm.step({"distance_mm": 50.0}, None, None)
    assert fsm._grasp_step == 2
    fsm.step({"distance_mm": 50.0}, None, None)
    assert fsm.state == ArmState.DELIVER


def test_laser_grasp_times_out_if_distance_never_reaches_target() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)
    fsm.transition(ArmState.LASER_GRASP)

    # Force timeout (> 3.0s) while distance stays above grasp_distance_mm
    fsm._state_entered_at -= 3.5
    cmd = fsm.step({"distance_mm": 150.0}, None, None)
    assert cmd == {"cmd": "move_pose", "pose": "LOOKOUT"}
    assert fsm.state == ArmState.LOOKOUT


def test_lookout_scans_horizontally_until_hand_and_transitions_only_on_pointing_gesture() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)
    assert fsm.state == ArmState.LOOKOUT

    # Simulate time advancing with no hand detected: base should sweep horizontally
    fsm._last_lookout_tick -= 0.1
    cmd1 = fsm.step({"distance_mm": 200.0}, None, None, hand_detected=False)
    assert cmd1["cmd"] == "set_joints"
    base1 = cmd1["joints"]["base"]
    assert base1 > 0.0
    assert fsm.state == ArmState.LOOKOUT

    # Reach upper scan bound and verify direction reverses
    fsm._scan_base_deg = fsm._scan_max_deg
    fsm._last_lookout_tick -= 0.1
    cmd_bound = fsm.step({"distance_mm": 200.0}, None, None, hand_detected=False)
    assert cmd_bound["joints"]["base"] == fsm._scan_max_deg
    assert fsm._scan_dir == -1.0

    # Hand detected WITHOUT pointing gesture: scanning stops, stays in LOOKOUT
    fsm._last_lookout_tick -= 0.1
    cmd_hand = fsm.step({"distance_mm": 200.0}, None, None, hand_detected=True)
    assert cmd_hand["joints"]["base"] == fsm._scan_max_deg
    assert fsm.state == ArmState.LOOKOUT

    # Pointing gesture detected: transitions to SLEW_SEARCH
    gesture = PointingGestureResult(
        table_target_xyz=(0.20, 0.04, 0.0),
        palm_deliver_xyz=(0.18, -0.08, 0.18),
        confidence=0.9,
    )
    fsm.step({"distance_mm": 200.0}, gesture, None, hand_detected=True)
    assert fsm.state == ArmState.SLEW_SEARCH


def _make_hand_landmarks(extended_fingers: set[str]) -> list[SimpleNamespace]:
    pts = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    # Wrist at (0.5, 0.2, 0.0)
    pts[0] = SimpleNamespace(x=0.5, y=0.2, z=0.0)
    finger_defs = {
        "index": (5, 6, 7, 8, 0.42),
        "middle": (9, 10, 11, 12, 0.48),
        "ring": (13, 14, 15, 16, 0.54),
        "pinky": (17, 18, 19, 20, 0.60),
    }
    for name, (mcp, pip, dip, tip, x) in finger_defs.items():
        pts[mcp] = SimpleNamespace(x=x, y=0.40, z=0.0)
        pts[pip] = SimpleNamespace(x=x, y=0.52, z=0.0)
        if name in extended_fingers:
            pts[dip] = SimpleNamespace(x=x, y=0.62, z=0.0)
            pts[tip] = SimpleNamespace(x=x, y=0.72, z=0.0)
        else:
            # Curled back toward wrist
            pts[dip] = SimpleNamespace(x=x, y=0.46, z=0.0)
            pts[tip] = SimpleNamespace(x=x, y=0.38, z=0.0)
    return pts


def test_is_pointing_gesture_rejects_non_pointing_hands() -> None:
    assert is_pointing_gesture(_make_hand_landmarks({"index"})) is True
    assert is_pointing_gesture(_make_hand_landmarks({"index", "middle", "ring", "pinky"})) is False
    assert is_pointing_gesture(_make_hand_landmarks({"index", "middle"})) is False
    assert is_pointing_gesture(_make_hand_landmarks(set())) is False
