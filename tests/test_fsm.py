"""Tests for ManipulatorFSM LASER_GRASP completion and timeout behavior."""

from __future__ import annotations

import json
from pathlib import Path

from host_brain.fsm import ArmState, ManipulatorFSM
from host_brain.kinematics import ManipulatorKinematics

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
