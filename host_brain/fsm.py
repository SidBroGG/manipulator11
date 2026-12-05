"""Finite State Machine for autonomous pick-and-deliver workflow."""

from __future__ import annotations

import logging
import time
from enum import Enum, auto
from typing import Any, Dict, Optional, Tuple

from host_brain.kinematics import ManipulatorKinematics
from host_brain.vision import ObjectDetection, PointingGestureResult

logger = logging.getLogger(__name__)


class ArmState(Enum):
    PARK = auto()
    LOOKOUT = auto()
    SLEW_SEARCH = auto()
    VISUAL_SERVO = auto()
    LASER_GRASP = auto()
    DELIVER = auto()


class ManipulatorFSM:
    """Orchestrates state transitions: PARK -> LOOKOUT -> SLEW_SEARCH -> VISUAL_SERVO -> LASER_GRASP -> DELIVER."""

    def __init__(self, config: Dict[str, Any], kinematics: ManipulatorKinematics) -> None:
        self.config = config
        self.kin = kinematics
        self.poses = config["poses"]
        self.grasp_dist_mm = float(config["sensors"].get("grasp_distance_mm", 65.0))

        self.state = ArmState.LOOKOUT
        self._state_entered_at = time.monotonic()
        self.target_table_xyz: Optional[Tuple[float, float, float]] = None
        self.deliver_palm_xyz: Optional[Tuple[float, float, float]] = None
        self._current_joints: Dict[str, float] = dict(self.poses["LOOKOUT"])
        self._grasp_step = 0

    def transition(self, new_state: ArmState) -> None:
        logger.info("FSM: %s -> %s", self.state.name, new_state.name)
        self.state = new_state
        self._state_entered_at = time.monotonic()
        self._grasp_step = 0

    def step(
        self,
        telemetry: Dict[str, Any],
        gesture: Optional[PointingGestureResult],
        detection: Optional[ObjectDetection],
    ) -> Dict[str, Any]:
        """Compute next command dict for RPi based on current state, telemetry, and vision."""
        raw_dist = telemetry.get("distance_mm")
        distance_mm = float(raw_dist) if raw_dist is not None else 200.0

        if self.state == ArmState.PARK:
            return {"cmd": "move_pose", "pose": "PARK"}

        if self.state == ArmState.LOOKOUT:
            if gesture is not None:
                self.target_table_xyz = gesture.table_target_xyz
                self.deliver_palm_xyz = gesture.palm_deliver_xyz
                self.transition(ArmState.SLEW_SEARCH)
            return {"cmd": "move_pose", "pose": "LOOKOUT"}

        if self.state == ArmState.SLEW_SEARCH:
            tx, ty, _ = self.target_table_xyz or (0.20, 0.0, 0.0)
            try:
                ik = self.kin.inverse_kinematics(tx, ty, 0.12, pitch_deg=-75.0)
                self._current_joints = ik.to_dict()
                self._current_joints["gripper"] = float(self.poses["LOOKOUT"]["gripper"])
            except ValueError as exc:
                logger.warning("IK failed in SLEW_SEARCH: %s; returning to LOOKOUT.", exc)
                self.transition(ArmState.LOOKOUT)
                return {"cmd": "move_pose", "pose": "LOOKOUT"}

            if detection is not None or (time.monotonic() - self._state_entered_at) > 1.5:
                self.transition(ArmState.VISUAL_SERVO)
            return {"cmd": "set_joints", "joints": dict(self._current_joints)}

        if self.state == ArmState.VISUAL_SERVO:
            if detection is not None:
                ex, ey = detection.error_px
                # Proportional visual servoing gain
                self._current_joints["base"] = self._current_joints.get("base", 0.0) - ex * 0.03
                self._current_joints["wrist_pitch"] = self._current_joints.get("wrist_pitch", 120.0) + ey * 0.03
                if abs(ex) < 12.0 and abs(ey) < 12.0:
                    self.transition(ArmState.LASER_GRASP)
            elif (time.monotonic() - self._state_entered_at) > 2.5:
                self.transition(ArmState.LASER_GRASP)
            return {"cmd": "set_joints", "joints": dict(self._current_joints)}

        if self.state == ArmState.LASER_GRASP:
            if self._grasp_step == 0:
                if distance_mm <= self.grasp_dist_mm:
                    self._grasp_step = 1
                    self._state_entered_at = time.monotonic()
                elif (time.monotonic() - self._state_entered_at) > 3.0:
                    logger.warning(
                        "LASER_GRASP timed out (distance=%.1f mm > %.1f mm); returning to LOOKOUT.",
                        distance_mm,
                        self.grasp_dist_mm,
                    )
                    self.target_table_xyz = None
                    self.deliver_palm_xyz = None
                    self.transition(ArmState.LOOKOUT)
                    return {"cmd": "move_pose", "pose": "LOOKOUT"}
                else:
                    self._current_joints["shoulder"] = max(25.0, self._current_joints.get("shoulder", 70.0) - 2.0)
                return {"cmd": "set_joints", "joints": dict(self._current_joints)}
            elif self._grasp_step == 1:
                self._current_joints["gripper"] = 12.0  # Close gripper
                if (time.monotonic() - self._state_entered_at) > 0.8:
                    self._grasp_step = 2
                return {"cmd": "set_joints", "joints": dict(self._current_joints)}
            else:
                self._current_joints["shoulder"] = float(self.poses["LOOKOUT"]["shoulder"])
                self.transition(ArmState.DELIVER)
                return {"cmd": "set_joints", "joints": dict(self._current_joints)}

        if self.state == ArmState.DELIVER:
            px, py, pz = self.deliver_palm_xyz or (0.18, -0.08, 0.18)
            try:
                ik = self.kin.inverse_kinematics(px, py, pz, pitch_deg=-45.0)
                joints = ik.to_dict()
            except ValueError:
                joints = dict(self.poses["LOOKOUT"])
            if (time.monotonic() - self._state_entered_at) < 1.5:
                joints["gripper"] = 12.0
                return {"cmd": "set_joints", "joints": joints}
            joints["gripper"] = float(self.poses["LOOKOUT"]["gripper"])
            if (time.monotonic() - self._state_entered_at) > 2.2:
                self.target_table_xyz = None
                self.deliver_palm_xyz = None
                self.transition(ArmState.LOOKOUT)
            return {"cmd": "set_joints", "joints": joints}

        return {"cmd": "ping"}
