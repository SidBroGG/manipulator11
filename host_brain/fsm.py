"""Finite State Machine for autonomous pick-and-deliver workflow."""

from __future__ import annotations

import logging
import math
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
        self.target_ray_dir: Optional[Tuple[float, float, float]] = None
        self.deliver_palm_xyz: Optional[Tuple[float, float, float]] = None
        self._current_joints: Dict[str, float] = dict(self.poses["LOOKOUT"])
        self._grasp_step = 0

        stepper_cfg = config.get("stepper", {})
        vis_cfg = config.get("vision", {})
        servos_cfg = config.get("servos", {})
        wrist_pitch_cfg = servos_cfg.get("wrist_pitch", {})
        gripper_cfg = servos_cfg.get("gripper", {})
        self._min_base_deg = float(stepper_cfg.get("min_angle_deg", -135.0))
        self._max_base_deg = float(stepper_cfg.get("max_angle_deg", 135.0))
        self._gripper_close_deg = float(gripper_cfg.get("close_angle_deg", 12.0))
        self._scan_min_deg = max(self._min_base_deg, float(vis_cfg.get("lookout_scan_min_deg", -60.0)))
        self._scan_max_deg = min(self._max_base_deg, float(vis_cfg.get("lookout_scan_max_deg", 60.0)))
        self._scan_speed_deg_s = float(vis_cfg.get("lookout_scan_speed_deg_s", 25.0))
        self._hand_hold_s = float(vis_cfg.get("lookout_hand_hold_s", 0.5))
        self._person_hold_s = float(vis_cfg.get("lookout_person_hold_s", 1.5))
        self._person_kp_base = float(vis_cfg.get("lookout_person_kp_base", 0.025))
        self._person_kp_pitch = float(vis_cfg.get("lookout_person_kp_pitch", 0.02))
        self._person_deadband_px = float(vis_cfg.get("lookout_person_deadband_px", 20.0))
        self._person_max_step_deg = float(vis_cfg.get("lookout_person_max_step_deg", 4.0))

        self._lookout_default_pitch = float(self.poses["LOOKOUT"].get("wrist_pitch", 58.19))
        pitch_offset = float(vis_cfg.get("lookout_pitch_offset_deg", 25.0))
        servo_pitch_min = float(wrist_pitch_cfg.get("angle_min", 0.0))
        servo_pitch_max = float(wrist_pitch_cfg.get("angle_max", 180.0))
        self._pitch_min_deg = max(servo_pitch_min, self._lookout_default_pitch - pitch_offset)
        self._pitch_max_deg = min(servo_pitch_max, self._lookout_default_pitch + pitch_offset)

        self._scan_base_deg = float(self.poses["LOOKOUT"].get("base", 0.0))
        self._lookout_pitch_deg = self._lookout_default_pitch
        self._scan_dir = 1.0
        self._last_lookout_tick = time.monotonic()
        self._last_hand_seen_at: Optional[float] = None
        self._last_person_seen_at: Optional[float] = None
        self._last_detection_at: float = time.monotonic()
        self._grasp_xyz: Optional[list[float]] = None
        self._grasp_pitch_deg: float = -75.0
        self._deliver_step: int = 0
        self._deliver_open_at: float = 0.0
        self._slew_search_speed_m_s = float(vis_cfg.get("slew_search_speed_m_s", 0.08))
        self._slew_search_range_m = float(vis_cfg.get("slew_search_range_m", 1.0))
        self._slew_search_timeout_s = float(vis_cfg.get("slew_search_timeout_s", 15.0))
        self._slew_search_settle_s = float(vis_cfg.get("slew_search_settle_s", 0.4))
        self._last_slew_tick: float = time.monotonic()
        self._slew_offset_m: float = 0.0
        self._slew_dir: float = 1.0
        self._slew_anchor: Optional[Tuple[float, float]] = None
        self._slew_workspace_hits: int = 0
        self._last_slew_log_at: float = 0.0

    def transition(self, new_state: ArmState) -> None:
        logger.info("FSM: %s -> %s", self.state.name, new_state.name)
        self.state = new_state
        now = time.monotonic()
        self._state_entered_at = now
        self._grasp_step = 0
        if new_state == ArmState.LOOKOUT:
            self._last_lookout_tick = now
            self._last_hand_seen_at = None
            self._last_person_seen_at = None
            self._lookout_pitch_deg = self._lookout_default_pitch
        elif new_state == ArmState.SLEW_SEARCH:
            self._last_slew_tick = now
            self._slew_offset_m = 0.0
            self._slew_dir = 1.0
            self._slew_anchor = None
            self._slew_workspace_hits = 0
            self._last_slew_log_at = 0.0
        elif new_state == ArmState.VISUAL_SERVO:
            self._last_detection_at = now
        elif new_state == ArmState.LASER_GRASP:
            self._grasp_xyz = None
        elif new_state == ArmState.DELIVER:
            self._deliver_step = 0
            self._deliver_open_at = now

    def _solve_ik_at_xy(self, px: float, py: float) -> Optional[Dict[str, float]]:
        """Solve camera-aimed IK at search height (z=0.12m) across pitch candidates."""
        for pitch_deg in (-75.0, -60.0, -45.0):
            try:
                ik = self.kin.inverse_kinematics_camera(px, py, 0.12, cam_pitch_deg=pitch_deg)
                return ik.to_dict()
            except ValueError:
                continue
        return None

    def _resolve_slew_anchor(self, tx: float, ty: float) -> Tuple[float, float, Dict[str, float]]:
        """Resolve reachable anchor (x, y) and joint angles for SLEW_SEARCH."""
        r = math.hypot(tx, ty)
        if r > 1e-6:
            base_deg = math.degrees(math.atan2(ty, tx))
            if not (self._min_base_deg <= base_deg <= self._max_base_deg):
                raise ValueError(f"Base angle {base_deg:.1f} outside soft limits")
            ux, uy = tx / r, ty / r
            r_clamped = max(0.17, min(0.30, r))
            candidates = [(tx, ty), (ux * r_clamped, uy * r_clamped)]
        else:
            candidates = [(0.20, 0.0)]

        last_exc: Optional[ValueError] = None
        for cx, cy in candidates:
            for pitch_deg in (-75.0, -60.0, -45.0):
                try:
                    ik = self.kin.inverse_kinematics_camera(cx, cy, 0.12, cam_pitch_deg=pitch_deg)
                    return cx, cy, ik.to_dict()
                except ValueError as exc:
                    last_exc = exc
        assert last_exc is not None
        raise last_exc

    def _solve_slew_ik(self, tx: float, ty: float) -> Dict[str, float]:
        """Solve IK for SLEW_SEARCH across pitch angles, clamping radius along bearing if needed."""
        _, _, joints = self._resolve_slew_anchor(tx, ty)
        return joints

    def _slew_ray_unit_xy(self) -> Optional[Tuple[float, float]]:
        """Return normalized XY direction of the pointing finger ray on the table plane."""
        if self.target_ray_dir is None:
            return None
        rx, ry, _ = self.target_ray_dir
        norm = math.hypot(rx, ry)
        if norm <= 1e-4:
            return None
        return (rx / norm, ry / norm)

    def _project_detection_to_table_xy(
        self,
        telemetry: Dict[str, Any],
        detection: ObjectDetection,
    ) -> Optional[Tuple[float, float]]:
        """Project a detected object's table contact point onto Z=0 using current camera pose."""
        angles = telemetry.get("state", {}).get("angles", {})
        if not isinstance(angles, dict):
            angles = {}
        lookout = self.poses["LOOKOUT"]
        base_deg = float(angles.get("base", self._current_joints.get("base", lookout["base"])))
        shoulder_deg = float(angles.get("shoulder", self._current_joints.get("shoulder", lookout["shoulder"])))
        elbow_deg = float(angles.get("elbow", self._current_joints.get("elbow", lookout["elbow"])))
        wrist_pitch_deg = float(
            angles.get("wrist_pitch", self._current_joints.get("wrist_pitch", lookout["wrist_pitch"]))
        )

        cam_origin = self.kin.camera_forward_kinematics(base_deg, shoulder_deg, elbow_deg, wrist_pitch_deg)
        cam_pitch_deg = self.kin.camera_pitch(shoulder_deg, elbow_deg, wrist_pitch_deg)

        net_cfg = self.config.get("network", {})
        vis_cfg = self.config.get("vision", {})
        width = max(1.0, float(net_cfg.get("video_width", 640)))
        height = max(1.0, float(net_cfg.get("video_height", 480)))
        hfov_deg = float(vis_cfg.get("camera_hfov_deg", 54.0))
        vfov_deg = float(vis_cfg.get("camera_vfov_deg", 41.0))

        tx_scale = 2.0 * math.tan(math.radians(hfov_deg) / 2.0)
        ty_scale = 2.0 * math.tan(math.radians(vfov_deg) / 2.0)

        # Use bottom-center of bounding box (table contact) when available, else centroid
        px_x = float(detection.cx)
        px_y = float(detection.bbox[3]) if detection.bbox[3] > 0 else float(detection.cy)
        u = (px_x / width - 0.5) * tx_scale
        v = (px_y / height - 0.5) * ty_scale

        b = math.radians(base_deg)
        a3 = math.radians(cam_pitch_deg)
        cb, sb = math.cos(b), math.sin(b)
        ca, sa = math.cos(a3), math.sin(a3)

        dx = u * sb + v * (sa * cb) + (ca * cb)
        dy = u * (-cb) + v * (sa * sb) + (ca * sb)
        dz = v * (-ca) + sa
        if dz >= -1e-4 or cam_origin[2] <= 0.0:
            return None

        t = -cam_origin[2] / dz
        if t < 0.02 or t > 5.0:
            return None
        return (cam_origin[0] + t * dx, cam_origin[1] + t * dy)

    def is_detection_reachable(
        self,
        telemetry: Dict[str, Any],
        detection: Optional[ObjectDetection],
    ) -> bool:
        """Return True if the detected object's estimated table position is within IK reach."""
        if detection is None:
            return False
        table_xy = self._project_detection_to_table_xy(telemetry, detection)
        if table_xy is None:
            return False
        for pitch_deg in (-75.0, -60.0, -45.0, -30.0):
            try:
                self.kin.inverse_kinematics(table_xy[0], table_xy[1], 0.12, pitch_deg=pitch_deg)
                return True
            except ValueError:
                continue
        return False

    @staticmethod
    def _angles_reached(
        telemetry: Dict[str, Any],
        targets: Dict[str, float],
        axes: Tuple[str, ...],
        tol_deg: float = 2.5,
    ) -> bool:
        angles = telemetry.get("state", {}).get("angles")
        if not isinstance(angles, dict):
            return False
        for axis in axes:
            if axis in targets and axis in angles:
                if abs(float(angles[axis]) - float(targets[axis])) > tol_deg:
                    return False
        return True

    def step(
        self,
        telemetry: Dict[str, Any],
        gesture: Optional[PointingGestureResult],
        detection: Optional[ObjectDetection],
        hand_detected: bool = False,
        person_detection: Optional[ObjectDetection] = None,
    ) -> Dict[str, Any]:
        """Compute next command dict for RPi based on current state, telemetry, and vision."""
        raw_dist = telemetry.get("distance_mm")
        distance_mm = float(raw_dist) if raw_dist is not None else 200.0

        if self.state == ArmState.PARK:
            return {"cmd": "move_pose", "pose": "PARK"}

        if self.state == ArmState.LOOKOUT:
            if gesture is not None:
                self.target_table_xyz = gesture.table_target_xyz
                self.target_ray_dir = gesture.ray_dir_xyz
                self.deliver_palm_xyz = gesture.palm_deliver_xyz
                logger.info(
                    "SLEW_SEARCH target: table_xyz=%s ray_dir=%s",
                    tuple(round(v, 3) for v in self.target_table_xyz),
                    tuple(round(v, 3) for v in self.target_ray_dir) if self.target_ray_dir else None,
                )
                self.transition(ArmState.SLEW_SEARCH)
                return {"cmd": "set_joints", "joints": dict(self._current_joints)}

            now = time.monotonic()
            if hand_detected:
                self._last_hand_seen_at = now
            if person_detection is not None:
                self._last_person_seen_at = now

            hand_active = hand_detected or (
                self._last_hand_seen_at is not None
                and (now - self._last_hand_seen_at) < self._hand_hold_s
            )
            person_active = person_detection is not None or (
                self._last_person_seen_at is not None
                and (now - self._last_person_seen_at) < self._person_hold_s
            )
            dt = min(0.2, max(0.0, now - self._last_lookout_tick))
            self._last_lookout_tick = now

            if person_detection is not None:
                ex, ey = person_detection.error_px
                if abs(ex) > self._person_deadband_px:
                    delta_base = max(
                        -self._person_max_step_deg,
                        min(self._person_max_step_deg, -ex * self._person_kp_base),
                    )
                    self._scan_base_deg = max(
                        self._min_base_deg,
                        min(self._max_base_deg, self._scan_base_deg + delta_base),
                    )
                if abs(ey) > self._person_deadband_px:
                    delta_pitch = max(
                        -self._person_max_step_deg,
                        min(self._person_max_step_deg, ey * self._person_kp_pitch),
                    )
                    self._lookout_pitch_deg = max(
                        self._pitch_min_deg,
                        min(self._pitch_max_deg, self._lookout_pitch_deg + delta_pitch),
                    )
            elif not hand_active and not person_active:
                if self._scan_max_deg > self._scan_min_deg:
                    self._scan_base_deg += self._scan_dir * self._scan_speed_deg_s * dt
                    if self._scan_base_deg >= self._scan_max_deg:
                        self._scan_base_deg = self._scan_max_deg
                        self._scan_dir = -1.0
                    elif self._scan_base_deg <= self._scan_min_deg:
                        self._scan_base_deg = self._scan_min_deg
                        self._scan_dir = 1.0
                # Smoothly return wrist_pitch to nominal LOOKOUT angle while scanning
                pitch_diff = self._lookout_default_pitch - self._lookout_pitch_deg
                max_return = 15.0 * dt
                if abs(pitch_diff) <= max_return:
                    self._lookout_pitch_deg = self._lookout_default_pitch
                else:
                    self._lookout_pitch_deg += max_return if pitch_diff > 0 else -max_return

            joints = dict(self.poses["LOOKOUT"])
            joints["base"] = round(self._scan_base_deg, 2)
            joints["wrist_pitch"] = round(self._lookout_pitch_deg, 2)
            self._current_joints = joints
            return {"cmd": "set_joints", "joints": dict(joints)}

        if self.state == ArmState.SLEW_SEARCH:
            now = time.monotonic()
            tx, ty, _ = self.target_table_xyz or (0.20, 0.0, 0.0)
            if self._slew_anchor is None:
                try:
                    ax, ay, joints = self._resolve_slew_anchor(tx, ty)
                except ValueError as exc:
                    logger.warning("IK failed in SLEW_SEARCH: %s; returning to LOOKOUT.", exc)
                    self.target_table_xyz = None
                    self.target_ray_dir = None
                    self.deliver_palm_xyz = None
                    self.transition(ArmState.LOOKOUT)
                    return {"cmd": "move_pose", "pose": "LOOKOUT"}
                self._slew_anchor = (ax, ay)
                self._current_joints = joints
                ray_xy = self._slew_ray_unit_xy()
                logger.info(
                    "SLEW_SEARCH anchor=(%.3f, %.3f) from target=(%.3f, %.3f), ray_xy=%s, "
                    "joints=(base=%.1f, sh=%.1f, el=%.1f, wp=%.1f)",
                    ax,
                    ay,
                    tx,
                    ty,
                    tuple(round(v, 3) for v in ray_xy) if ray_xy else None,
                    joints["base"],
                    joints["shoulder"],
                    joints["elbow"],
                    joints["wrist_pitch"],
                )
            else:
                ax, ay = self._slew_anchor
                dt = min(0.2, max(0.0, now - self._last_slew_tick))
                ray_xy = self._slew_ray_unit_xy()
                if ray_xy is None and (now - self._last_slew_log_at) >= 0.4:
                    logger.warning("SLEW_SEARCH stationary: target_ray_dir=%s has zero XY projection", self.target_ray_dir)
                    self._last_slew_log_at = now
                if ray_xy is not None and dt > 0.0:
                    ux, uy = ray_xy
                    s_next = self._slew_offset_m + self._slew_dir * self._slew_search_speed_m_s * dt
                    hit_limit = False
                    if s_next >= self._slew_search_range_m:
                        s_next = self._slew_search_range_m
                        hit_limit = True
                    elif s_next <= -self._slew_search_range_m:
                        s_next = -self._slew_search_range_m
                        hit_limit = True

                    px, py = ax + s_next * ux, ay + s_next * uy
                    joints = self._solve_ik_at_xy(px, py)
                    if joints is not None and not hit_limit:
                        self._slew_offset_m = s_next
                        self._current_joints = joints
                    else:
                        if joints is not None:
                            self._slew_offset_m = s_next
                            self._current_joints = joints
                        self._slew_workspace_hits += 1
                        logger.info(
                            "SLEW_SEARCH workspace limit #%d at xy=(%.3f, %.3f) s=%.3f; dir %.0f -> %.0f",
                            self._slew_workspace_hits,
                            px,
                            py,
                            s_next,
                            self._slew_dir,
                            -self._slew_dir,
                        )
                        if self._slew_workspace_hits >= 2:
                            logger.info("SLEW_SEARCH reached workspace limits on both ends; returning to LOOKOUT.")
                            self.target_table_xyz = None
                            self.target_ray_dir = None
                            self.deliver_palm_xyz = None
                            self.transition(ArmState.LOOKOUT)
                            return {"cmd": "move_pose", "pose": "LOOKOUT"}
                        self._slew_dir = -self._slew_dir

            self._last_slew_tick = now
            self._current_joints["gripper"] = float(self.poses["LOOKOUT"]["gripper"])

            reachable_detection = (
                detection
                if (detection is not None and self.is_detection_reachable(telemetry, detection))
                else None
            )
            if detection is not None and reachable_detection is None and (now - self._last_slew_log_at) >= 0.4:
                logger.info("SLEW_SEARCH ignoring unreachable %s; continuing along ray.", detection.label)

            elapsed = now - self._state_entered_at
            if (now - self._last_slew_log_at) >= 0.4:
                self._last_slew_log_at = now
                det_str = (
                    f"{reachable_detection.label}@({reachable_detection.error_px[0]:.0f},{reachable_detection.error_px[1]:.0f})"
                    if reachable_detection is not None
                    else ("ignored_unreachable" if detection is not None else "none")
                )
                logger.info(
                    "SLEW_SEARCH tick: s=%.3f/%.3f dir=%.0f joints=(base=%.1f, sh=%.1f, el=%.1f, wp=%.1f) "
                    "det=%s elapsed=%.2fs",
                    self._slew_offset_m,
                    self._slew_search_range_m,
                    self._slew_dir,
                    self._current_joints["base"],
                    self._current_joints["shoulder"],
                    self._current_joints["elbow"],
                    self._current_joints["wrist_pitch"],
                    det_str,
                    elapsed,
                )
            if reachable_detection is not None and elapsed > self._slew_search_settle_s:
                self.transition(ArmState.VISUAL_SERVO)
            elif elapsed > self._slew_search_timeout_s:
                logger.warning("SLEW_SEARCH timed out without object detection; returning to LOOKOUT.")
                self.target_table_xyz = None
                self.target_ray_dir = None
                self.deliver_palm_xyz = None
                self.transition(ArmState.LOOKOUT)
                return {"cmd": "move_pose", "pose": "LOOKOUT"}
            return {"cmd": "set_joints", "joints": dict(self._current_joints)}

        if self.state == ArmState.VISUAL_SERVO:
            now = time.monotonic()
            reachable_detection = (
                detection
                if (detection is not None and self.is_detection_reachable(telemetry, detection))
                else None
            )
            if reachable_detection is not None:
                self._last_detection_at = now
                ex, ey = reachable_detection.error_px
                deadband_px = 12.0
                if abs(ex) < deadband_px and abs(ey) < deadband_px:
                    self.transition(ArmState.LASER_GRASP)
                    return {"cmd": "set_joints", "joints": dict(self._current_joints)}

                angles = telemetry.get("state", {}).get("angles", {})
                actual_base = float(angles.get("base", self._current_joints.get("base", 0.0)))
                actual_pitch = float(angles.get("wrist_pitch", self._current_joints.get("wrist_pitch", 58.19)))

                if abs(ex) >= deadband_px:
                    new_base = actual_base - ex * 0.03
                    self._current_joints["base"] = max(self._min_base_deg, min(self._max_base_deg, new_base))

                if abs(ey) >= deadband_px:
                    wrist_cfg = self.config.get("servos", {}).get("wrist_pitch", {})
                    wp_min = float(wrist_cfg.get("angle_min", 0.0))
                    wp_max = float(wrist_cfg.get("angle_max", 90.0))
                    new_pitch = actual_pitch + ey * 0.03
                    self._current_joints["wrist_pitch"] = max(wp_min, min(wp_max, new_pitch))
            elif (now - self._last_detection_at) > 2.5:
                logger.warning("VISUAL_SERVO lost target for >2.5s; returning to LOOKOUT.")
                self.target_table_xyz = None
                self.target_ray_dir = None
                self.deliver_palm_xyz = None
                self.transition(ArmState.LOOKOUT)
                return {"cmd": "move_pose", "pose": "LOOKOUT"}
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
                    if self._grasp_xyz is None:
                        angles = telemetry.get("state", {}).get("angles", {})
                        b = float(angles.get("base", self._current_joints.get("base", 0.0)))
                        s = float(angles.get("shoulder", self._current_joints.get("shoulder", 45.0)))
                        e = float(angles.get("elbow", self._current_joints.get("elbow", 45.0)))
                        w = float(angles.get("wrist_pitch", self._current_joints.get("wrist_pitch", 45.0)))
                        fx, fy, fz = self.kin.forward_kinematics(b, s, e, w)
                        self._grasp_xyz = [fx, fy, fz]
                        self._grasp_pitch_deg = 90.0 - s - e - w

                    self._grasp_xyz[2] = max(0.01, self._grasp_xyz[2] - 0.005)
                    try:
                        ik = self.kin.inverse_kinematics(
                            self._grasp_xyz[0],
                            self._grasp_xyz[1],
                            self._grasp_xyz[2],
                            pitch_deg=self._grasp_pitch_deg,
                        )
                        gripper_val = float(self._current_joints.get("gripper", self.poses["LOOKOUT"]["gripper"]))
                        self._current_joints = ik.to_dict()
                        self._current_joints["gripper"] = gripper_val
                    except ValueError as exc:
                        logger.debug("LASER_GRASP IK descent clamped: %s", exc)
                return {"cmd": "set_joints", "joints": dict(self._current_joints)}
            elif self._grasp_step == 1:
                self._current_joints["gripper"] = self._gripper_close_deg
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

            now = time.monotonic()
            if self._deliver_step == 0:
                joints["gripper"] = self._gripper_close_deg
                reached = self._angles_reached(
                    telemetry,
                    joints,
                    ("base", "shoulder", "elbow", "wrist_pitch"),
                    tol_deg=2.5,
                )
                if reached or (now - self._state_entered_at) > 4.0:
                    self._deliver_step = 1
                    self._deliver_open_at = now
                return {"cmd": "set_joints", "joints": joints}

            open_gripper = float(self.poses["LOOKOUT"]["gripper"])
            joints["gripper"] = open_gripper
            gripper_opened = self._angles_reached(telemetry, joints, ("gripper",), tol_deg=3.0)
            if (gripper_opened and (now - self._deliver_open_at) > 0.25) or (now - self._deliver_open_at) > 1.5:
                self.target_table_xyz = None
                self.target_ray_dir = None
                self.deliver_palm_xyz = None
                self.transition(ArmState.LOOKOUT)
            return {"cmd": "set_joints", "joints": joints}

        return {"cmd": "ping"}
