"""Finite State Machine for autonomous pick-and-deliver workflow."""

from __future__ import annotations

import logging
import math
import time
from enum import Enum, auto
from typing import Any, Dict, Optional, Tuple

from host_brain.kinematics import KinematicsResult, ManipulatorKinematics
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
        self._grasp_start_xyz: Optional[Tuple[float, float, float]] = None
        self._grasp_target_xyz: Optional[Tuple[float, float, float]] = None
        self._grasp_target_z: float = 0.02
        self._grasp_pitch_deg: float = -75.0
        self._last_grasp_tick: float = time.monotonic()
        self._grasp_lift_at: float = time.monotonic()
        self._grasp_close_reached_at: Optional[float] = None
        self._grasp_timeout_s: float = 6.0
        self._grasp_aborting: bool = False
        self._grasp_descent_speed_m_s = float(config.get("safety", {}).get("grasp_descent_speed_m_s", 0.04))
        self._deliver_step: int = 0
        self._deliver_open_at: float = 0.0
        self._slew_cam_z_m = float(vis_cfg.get("slew_search_cam_z_m", 0.26))
        self._slew_cam_r_m = float(vis_cfg.get("slew_search_cam_r_m", 0.25))
        self._slew_cam_pitch_deg = float(vis_cfg.get("slew_search_cam_pitch_deg", -60.0))
        self._slew_sector_deg = float(vis_cfg.get("slew_search_sector_deg", 25.0))
        self._slew_scan_speed_deg_s = float(vis_cfg.get("slew_search_speed_deg_s", 20.0))
        self._slew_search_timeout_s = float(vis_cfg.get("slew_search_timeout_s", 15.0))
        self._slew_search_settle_s = float(vis_cfg.get("slew_search_settle_s", 0.4))
        self._last_slew_tick: float = time.monotonic()
        self._slew_center_base_deg: float = 0.0
        self._slew_base_offset_deg: float = 0.0
        self._slew_dir: float = 1.0
        self._slew_arrived: bool = False
        self._slew_arrived_at: float = time.monotonic()
        self._slew_anchor: Optional[Tuple[float, float]] = None
        self._slew_sector_hits: int = 0
        self._last_slew_log_at: float = 0.0
        self._visual_servo_positioned: bool = False
        self._last_visual_servo_step_at: Optional[float] = None
        self._last_table_xy: Optional[Tuple[float, float]] = None
        self._last_visual_servo_error_px: Optional[Tuple[float, float]] = None
        self._visual_servo_retreated: bool = False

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
            self._last_table_xy = None
            cur_base = float(self._current_joints.get("base", self.poses["LOOKOUT"].get("base", 0.0)))
            self._scan_base_deg = max(self._scan_min_deg, min(self._scan_max_deg, cur_base))
        elif new_state == ArmState.SLEW_SEARCH:
            self._last_slew_tick = now
            self._slew_base_offset_deg = 0.0
            self._slew_dir = 1.0
            self._slew_arrived = False
            self._slew_arrived_at = now
            self._slew_anchor = None
            self._slew_sector_hits = 0
            self._last_slew_log_at = 0.0
            self._last_table_xy = None
        elif new_state == ArmState.VISUAL_SERVO:
            self._last_detection_at = now
            self._visual_servo_positioned = False
            self._last_visual_servo_step_at = None
            self._last_table_xy = None
            self._last_visual_servo_error_px = None
            self._visual_servo_retreated = False
        elif new_state == ArmState.LASER_GRASP:
            self._grasp_xyz = None
            self._grasp_start_xyz = None
            self._grasp_target_xyz = None
            self._grasp_target_z = 0.02
            self._last_grasp_tick = now
            self._grasp_lift_at = now
            self._grasp_close_reached_at = None
            self._grasp_timeout_s = 6.0
            self._grasp_aborting = False
        elif new_state == ArmState.DELIVER:
            self._deliver_step = 0
            self._deliver_open_at = now

    def _solve_slew_pose(self, base_deg: float) -> Optional[Dict[str, float]]:
        """Solve high-clearance camera IK (z_cam ~ 0.24-0.28m, z_gripper >= 0.08m) at a fixed camera pitch."""
        clamped_base = max(self._min_base_deg, min(self._max_base_deg, float(base_deg)))
        rad = math.radians(clamped_base)
        for r_cam in (self._slew_cam_r_m, 0.30, 0.28, 0.32):
            px = r_cam * math.cos(rad)
            py = r_cam * math.sin(rad)
            try:
                ik = self.kin.inverse_kinematics_camera(
                    px,
                    py,
                    self._slew_cam_z_m,
                    cam_pitch_deg=self._slew_cam_pitch_deg,
                )
            except ValueError:
                continue
            _, _, z_grip = self.kin.forward_kinematics(ik.base, ik.shoulder, ik.elbow, ik.wrist_pitch)
            if z_grip >= 0.08:
                return ik.to_dict()
        return None

    def _resolve_slew_anchor(self, tx: float, ty: float) -> Tuple[float, float, Dict[str, float]]:
        """Resolve reachable high-clearance anchor (x, y) and joint angles for SLEW_SEARCH."""
        r = math.hypot(tx, ty)
        base_deg = math.degrees(math.atan2(ty, tx)) if r > 1e-6 else 0.0
        if not (self._min_base_deg <= base_deg <= self._max_base_deg):
            raise ValueError(f"Base angle {base_deg:.1f} outside soft limits")
        joints = self._solve_slew_pose(base_deg)
        if joints is None:
            raise ValueError(
                f"No high-clearance camera IK at base={base_deg:.1f}deg z_cam={self._slew_cam_z_m:.2f}m"
            )
        rad = math.radians(joints["base"])
        return self._slew_cam_r_m * math.cos(rad), self._slew_cam_r_m * math.sin(rad), joints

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
        use_bbox_bottom: bool = True,
    ) -> Optional[Tuple[float, float]]:
        """Project a detected object's table contact point (or centroid) onto Z=0 using current camera pose."""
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

        # Use bottom-center of bounding box (table contact) when requested and available, else centroid
        px_x = float(detection.cx)
        px_y = float(detection.bbox[3]) if (use_bbox_bottom and detection.bbox[3] > 0) else float(detection.cy)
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

    def _compute_grasp_target_xyz(
        self,
        base_deg: float,
        shoulder_deg: float,
        elbow_deg: float,
        wrist_pitch_deg: float,
        distance_mm: Optional[float],
        table_xy: Optional[Tuple[float, float]] = None,
    ) -> Optional[Tuple[float, float, float]]:
        """Compute object 3D world (x, y, z) from camera pose, laser offset, and rangefinder distance."""
        cx, cy, cz = self.kin.camera_forward_kinematics(
            base_deg, shoulder_deg, elbow_deg, wrist_pitch_deg
        )
        cam_pitch_deg = self.kin.camera_pitch(shoulder_deg, elbow_deg, wrist_pitch_deg)
        b_rad = math.radians(base_deg)
        p_rad = math.radians(cam_pitch_deg)

        net_cfg = self.config.get("network", {})
        vis_cfg = self.config.get("vision", {})
        sens_cfg = self.config.get("sensors", {})
        width = max(1.0, float(net_cfg.get("video_width", 640)))
        height = max(1.0, float(net_cfg.get("video_height", 480)))
        hfov_deg = float(vis_cfg.get("camera_hfov_deg", 54.0))
        vfov_deg = float(vis_cfg.get("camera_vfov_deg", 41.0))
        laser_offset = sens_cfg.get("laser_offset_px", [0.0, 0.0])
        off_x = float(laser_offset[0]) if len(laser_offset) >= 1 else 0.0
        off_y = float(laser_offset[1]) if len(laser_offset) >= 2 else 0.0

        u = (off_x / width) * 2.0 * math.tan(math.radians(hfov_deg) / 2.0)
        v = (off_y / height) * 2.0 * math.tan(math.radians(vfov_deg) / 2.0)

        cb, sb = math.cos(b_rad), math.sin(b_rad)
        ca, sa = math.cos(p_rad), math.sin(p_rad)
        dx = u * sb + v * (sa * cb) + (ca * cb)
        dy = u * (-cb) + v * (sa * sb) + (ca * sb)
        dz = v * (-ca) + sa
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if norm > 1e-9:
            dx /= norm
            dy /= norm
            dz /= norm

        ox: Optional[float] = None
        oy: Optional[float] = None
        oz: float = 0.02

        if distance_mm is not None and 20.0 <= distance_mm <= 1500.0:
            d_m = distance_mm / 1000.0
            ox = cx + d_m * dx
            oy = cy + d_m * dy
            oz = max(0.02, min(0.12, cz + d_m * dz))
        elif dz < -1e-4 and cz > 0.0:
            t = -cz / dz
            if 0.02 <= t <= 2.0:
                ox = cx + t * dx
                oy = cy + t * dy
                oz = 0.02

        if ox is None or oy is None:
            return None

        if table_xy is not None:
            r_table = math.hypot(table_xy[0], table_xy[1])
            r_laser = math.hypot(ox, oy)
            if r_laser > r_table + 0.06 and r_laser > 1e-6:
                scale = r_table / r_laser
                ox *= scale
                oy *= scale

        return (ox, oy, oz)

    def _solve_grasp_ik(
        self,
        x: float,
        y: float,
        z: float,
        preferred_pitch_deg: float,
    ) -> Optional[KinematicsResult]:
        """Solve gripper-tip IK trying preferred_pitch_deg first, then fallback pitches."""
        pitches = [preferred_pitch_deg]
        for p in (-75.0, -60.0, -85.0, -45.0, -30.0):
            if abs(p - preferred_pitch_deg) > 1e-3:
                pitches.append(p)
        for pitch_deg in pitches:
            try:
                return self.kin.inverse_kinematics(x, y, z, pitch_deg=pitch_deg)
            except ValueError:
                continue
        return None

    def _grasp_ik_for_xy(self, x: float, y: float) -> Optional[Dict[str, float]]:
        """Return IK solution if (x, y) is reachable for grasping at z = 0.04..0.08 m."""
        for z_grasp in (0.06, 0.04, 0.08):
            for pitch_deg in (-75.0, -60.0, -45.0):
                try:
                    return self.kin.inverse_kinematics(x, y, z_grasp, pitch_deg=pitch_deg).to_dict()
                except ValueError:
                    continue
        return None

    def is_detection_reachable(
        self,
        telemetry: Dict[str, Any],
        detection: Optional[ObjectDetection],
    ) -> bool:
        """Return True if the detected object's estimated table position is within grasp IK reach (z=0.04..0.08m)."""
        if detection is None:
            return False
        table_xy = self._project_detection_to_table_xy(telemetry, detection)
        if table_xy is None:
            return False
        return self._grasp_ik_for_xy(table_xy[0], table_xy[1]) is not None

    def _distance_to_gesture_ray(self, ox: float, oy: float) -> float:
        """Compute 2D distance from object (ox, oy) to gesture target point / ray on Z=0."""
        tx, ty, _ = self.target_table_xyz or (0.30, 0.0, 0.0)
        dx, dy = ox - tx, oy - ty
        pt_dist = math.hypot(dx, dy)
        ray_xy = self._slew_ray_unit_xy()
        if ray_xy is None:
            return pt_dist
        ux, uy = ray_xy
        proj = dx * ux + dy * uy
        if proj < -0.10:
            return pt_dist
        perp_dist = abs(dx * uy - dy * ux)
        return 0.7 * perp_dist + 0.3 * pt_dist

    def select_best_detection(
        self,
        telemetry: Dict[str, Any],
        candidates: list[ObjectDetection],
    ) -> Optional[ObjectDetection]:
        """Select the grasp-reachable object closest to the pointing gesture ray/point."""
        best_det: Optional[ObjectDetection] = None
        best_score = float("inf")
        for det in candidates:
            table_xy = self._project_detection_to_table_xy(telemetry, det)
            if table_xy is None:
                continue
            if self._grasp_ik_for_xy(table_xy[0], table_xy[1]) is None:
                continue
            score = self._distance_to_gesture_ray(table_xy[0], table_xy[1])
            if score < best_score:
                best_score = score
                best_det = det
        return best_det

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
        raw_detection_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compute next command dict for RPi based on current state, telemetry, and vision."""
        raw_dist = telemetry.get("distance_mm")
        distance_mm: Optional[float] = float(raw_dist) if raw_dist is not None else None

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
            tx, ty, _ = self.target_table_xyz or (self._slew_cam_r_m, 0.0, 0.0)
            reachable_detection = (
                detection
                if (self._slew_arrived and detection is not None and self.is_detection_reachable(telemetry, detection))
                else None
            )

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
                self._slew_center_base_deg = float(joints["base"])
                self._slew_base_offset_deg = 0.0
                self._current_joints = joints
                self._last_slew_tick = now
                logger.info(
                    "SLEW_SEARCH anchor=(%.3f, %.3f) center_base=%.1fdeg z_cam=%.2fm cam_pitch=%.1fdeg "
                    "joints=(base=%.1f, sh=%.1f, el=%.1f, wp=%.1f)",
                    ax,
                    ay,
                    self._slew_center_base_deg,
                    self._slew_cam_z_m,
                    self._slew_cam_pitch_deg,
                    joints["base"],
                    joints["shoulder"],
                    joints["elbow"],
                    joints["wrist_pitch"],
                )
            elif not self._slew_arrived:
                if self._angles_reached(
                    telemetry,
                    self._current_joints,
                    ("base", "shoulder", "elbow", "wrist_pitch"),
                    tol_deg=3.0,
                ):
                    self._slew_arrived = True
                    self._slew_arrived_at = now
                    self._last_slew_tick = now
                    logger.info("SLEW_SEARCH reached start angle %.1fdeg; starting sector scan.", self._slew_center_base_deg)
            elif reachable_detection is not None:
                angles = telemetry.get("state", {}).get("angles", {})
                if isinstance(angles, dict) and "base" in angles:
                    self._current_joints["base"] = float(angles["base"])
            else:
                dt = min(0.2, max(0.0, now - self._last_slew_tick))
                self._last_slew_tick = now
                if dt > 0.0:
                    next_offset = self._slew_base_offset_deg + self._slew_dir * self._slew_scan_speed_deg_s * dt
                    target_base = self._slew_center_base_deg + next_offset
                    hit_limit = False
                    if next_offset >= self._slew_sector_deg or target_base >= self._max_base_deg:
                        target_base = min(self._slew_center_base_deg + self._slew_sector_deg, self._max_base_deg)
                        next_offset = target_base - self._slew_center_base_deg
                        hit_limit = True
                    elif next_offset <= -self._slew_sector_deg or target_base <= self._min_base_deg:
                        target_base = max(self._slew_center_base_deg - self._slew_sector_deg, self._min_base_deg)
                        next_offset = target_base - self._slew_center_base_deg
                        hit_limit = True

                    self._slew_base_offset_deg = next_offset
                    self._current_joints["base"] = round(target_base, 3)
                    if hit_limit:
                        self._slew_sector_hits += 1
                        if self._slew_sector_hits >= 2:
                            logger.info("SLEW_SEARCH completed sector scan without target; returning to LOOKOUT.")
                            self.target_table_xyz = None
                            self.target_ray_dir = None
                            self.deliver_palm_xyz = None
                            self.transition(ArmState.LOOKOUT)
                            return {"cmd": "move_pose", "pose": "LOOKOUT"}
                        self._slew_dir = -self._slew_dir

            self._current_joints["gripper"] = float(self.poses["LOOKOUT"]["gripper"])

            elapsed = now - self._state_entered_at
            if (now - self._last_slew_log_at) >= 0.4:
                self._last_slew_log_at = now
                det_str = (
                    f"{reachable_detection.label}@({reachable_detection.error_px[0]:.0f},{reachable_detection.error_px[1]:.0f})"
                    if reachable_detection is not None
                    else ("waiting_arrival" if not self._slew_arrived else "none")
                )
                raw_count = (
                    raw_detection_count
                    if raw_detection_count is not None
                    else (1 if detection is not None else 0)
                )
                logger.info(
                    "SLEW_SEARCH tick: arrived=%s offset=%.1f/%.1fdeg dir=%.0f joints=(base=%.1f, sh=%.1f, el=%.1f, wp=%.1f) "
                    "raw_det=%d det=%s elapsed=%.2fs",
                    self._slew_arrived,
                    self._slew_base_offset_deg,
                    self._slew_sector_deg,
                    self._slew_dir,
                    self._current_joints["base"],
                    self._current_joints["shoulder"],
                    self._current_joints["elbow"],
                    self._current_joints["wrist_pitch"],
                    raw_count,
                    det_str,
                    elapsed,
                )
            if reachable_detection is not None and (now - self._slew_arrived_at) > self._slew_search_settle_s:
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
            if detection is not None:
                self._last_detection_at = now
                self._visual_servo_retreated = False
                proj_xy = self._project_detection_to_table_xy(telemetry, detection, use_bbox_bottom=False)
                if proj_xy is not None:
                    self._last_table_xy = proj_xy
                ex, ey = detection.error_px
                self._last_visual_servo_error_px = (float(ex), float(ey))
                deadband_px = 24.0
                if abs(ex) < deadband_px and abs(ey) < deadband_px:
                    if self._angles_reached(
                        telemetry,
                        self._current_joints,
                        ("base", "shoulder", "elbow", "wrist_pitch"),
                        tol_deg=2.0,
                    ):
                        self.transition(ArmState.LASER_GRASP)
                    return {"cmd": "set_joints", "joints": dict(self._current_joints)}

                positioned_via_ik = False
                if not self._visual_servo_positioned:
                    table_xy = self._project_detection_to_table_xy(
                        telemetry, detection, use_bbox_bottom=False
                    )
                    if table_xy is not None:
                        tx, ty = table_xy
                        r_obj = math.hypot(tx, ty)
                        phi = math.atan2(ty, tx)
                        for z_cam, cam_pitch in (
                            (0.26, -70.0),
                            (0.28, -70.0),
                            (0.26, -65.0),
                            (0.28, -65.0),
                            (0.30, -65.0),
                            (0.26, -60.0),
                            (0.28, -60.0),
                            (0.30, -60.0),
                        ):
                            r_cam = r_obj - z_cam / math.tan(math.radians(abs(cam_pitch)))
                            if r_cam <= 0.08:
                                continue
                            cam_x = r_cam * math.cos(phi)
                            cam_y = r_cam * math.sin(phi)
                            try:
                                ik = self.kin.inverse_kinematics_camera(
                                    cam_x,
                                    cam_y,
                                    z_cam,
                                    cam_pitch_deg=cam_pitch,
                                )
                            except ValueError:
                                continue
                            _, _, z_grip = self.kin.forward_kinematics(
                                ik.base, ik.shoulder, ik.elbow, ik.wrist_pitch
                            )
                            if z_grip < 0.08:
                                continue
                            gripper_val = float(
                                self._current_joints.get("gripper", self.poses["LOOKOUT"]["gripper"])
                            )
                            self._current_joints = ik.to_dict()
                            self._current_joints["gripper"] = gripper_val
                            self._visual_servo_positioned = True
                            positioned_via_ik = True
                            break

                p_step_ready = (
                    self._last_visual_servo_step_at is None
                    or (now - self._last_visual_servo_step_at) >= 0.2
                )
                if (
                    not positioned_via_ik
                    and p_step_ready
                    and self._angles_reached(
                        telemetry,
                        self._current_joints,
                        ("base", "shoulder", "elbow", "wrist_pitch"),
                        tol_deg=1.0,
                    )
                ):
                    angles = telemetry.get("state", {}).get("angles", {})
                    actual_base = float(angles.get("base", self._current_joints.get("base", 0.0)))
                    actual_pitch = float(angles.get("wrist_pitch", self._current_joints.get("wrist_pitch", 58.19)))

                    stepped = False
                    if abs(ex) >= deadband_px:
                        delta_base = max(-2.5, min(2.5, -ex * 0.03))
                        new_base = actual_base + delta_base
                        self._current_joints["base"] = max(self._min_base_deg, min(self._max_base_deg, new_base))
                        stepped = True

                    if abs(ey) >= deadband_px:
                        wrist_cfg = self.config.get("servos", {}).get("wrist_pitch", {})
                        wp_min = float(wrist_cfg.get("angle_min", 0.0))
                        wp_max = float(wrist_cfg.get("angle_max", 90.0))
                        delta_pitch = max(-2.5, min(2.5, ey * 0.03))
                        new_pitch = actual_pitch + delta_pitch
                        clamped_pitch = max(wp_min, min(wp_max, new_pitch))
                        self._current_joints["wrist_pitch"] = clamped_pitch
                        if new_pitch <= wp_min or new_pitch >= wp_max:
                            self._visual_servo_positioned = False
                        stepped = True

                    if stepped:
                        self._last_visual_servo_step_at = now
            else:
                lost_for = now - self._last_detection_at
                if lost_for > 2.5:
                    logger.warning("VISUAL_SERVO lost target for >2.5s; returning to LOOKOUT.")
                    self.target_table_xyz = None
                    self.target_ray_dir = None
                    self.deliver_palm_xyz = None
                    self.transition(ArmState.LOOKOUT)
                    return {"cmd": "move_pose", "pose": "LOOKOUT"}
                if lost_for > 0.8:
                    close_to_center = (
                        self._last_visual_servo_error_px is not None
                        and math.hypot(
                            self._last_visual_servo_error_px[0],
                            self._last_visual_servo_error_px[1],
                        )
                        < 60.0
                    )
                    distance_valid = distance_mm is not None and 20.0 <= distance_mm <= 1500.0
                    if close_to_center and self._last_table_xy is not None and distance_valid:
                        logger.info(
                            "VISUAL_SERVO target lost >0.8s near center (err=%s, dist=%.1fmm); "
                            "transitioning to LASER_GRASP.",
                            self._last_visual_servo_error_px,
                            distance_mm,
                        )
                        self.transition(ArmState.LASER_GRASP)
                        return {"cmd": "set_joints", "joints": dict(self._current_joints)}
                    if not self._visual_servo_retreated:
                        angles = telemetry.get("state", {}).get("angles", {})
                        if not isinstance(angles, dict):
                            angles = {}
                        b = float(angles.get("base", self._current_joints.get("base", 0.0)))
                        s = float(angles.get("shoulder", self._current_joints.get("shoulder", 45.0)))
                        e = float(angles.get("elbow", self._current_joints.get("elbow", 45.0)))
                        w = float(angles.get("wrist_pitch", self._current_joints.get("wrist_pitch", 45.0)))
                        cam_x, cam_y, cam_z = self.kin.camera_forward_kinematics(b, s, e, w)
                        cam_pitch = self.kin.camera_pitch(s, e, w)
                        retreat_ik = None
                        for dz in (0.05, 0.06, 0.04):
                            for pitch_try in (cam_pitch, -65.0, -60.0):
                                try:
                                    ik = self.kin.inverse_kinematics_camera(
                                        cam_x, cam_y, cam_z + dz, cam_pitch_deg=pitch_try
                                    )
                                except ValueError:
                                    continue
                                _, _, z_grip = self.kin.forward_kinematics(
                                    ik.base, ik.shoulder, ik.elbow, ik.wrist_pitch
                                )
                                if z_grip >= 0.08:
                                    retreat_ik = ik
                                    break
                            if retreat_ik is not None:
                                break
                        if retreat_ik is not None:
                            gripper_val = float(
                                self._current_joints.get("gripper", self.poses["LOOKOUT"]["gripper"])
                            )
                            self._current_joints = retreat_ik.to_dict()
                            self._current_joints["gripper"] = gripper_val
                            self._visual_servo_positioned = False
                            logger.info(
                                "VISUAL_SERVO lost target >0.8s; retreating camera z_cam=%.3fm -> %.3fm.",
                                cam_z,
                                cam_z + dz,
                            )
                        self._visual_servo_retreated = True
            return {"cmd": "set_joints", "joints": dict(self._current_joints)}

        if self.state == ArmState.LASER_GRASP:
            now = time.monotonic()
            if self._grasp_step == 0:
                if distance_mm is None:
                    logger.warning("LASER_GRASP lost rangefinder telemetry (distance_mm=None); aborting to LOOKOUT.")
                    self.target_table_xyz = None
                    self.target_ray_dir = None
                    self.deliver_palm_xyz = None
                    self.transition(ArmState.LOOKOUT)
                    return {"cmd": "move_pose", "pose": "LOOKOUT"}

                if self._grasp_xyz is None:
                    angles = telemetry.get("state", {}).get("angles", {})
                    b = float(angles.get("base", self._current_joints.get("base", 0.0)))
                    s = float(angles.get("shoulder", self._current_joints.get("shoulder", 45.0)))
                    e = float(angles.get("elbow", self._current_joints.get("elbow", 45.0)))
                    w = float(angles.get("wrist_pitch", self._current_joints.get("wrist_pitch", 45.0)))
                    fx, fy, fz = self.kin.forward_kinematics(b, s, e, w)
                    self._grasp_pitch_deg = 90.0 - s - e - w
                    self._grasp_target_z = 0.02

                    table_xy = (
                        self._project_detection_to_table_xy(telemetry, detection, use_bbox_bottom=False)
                        if detection is not None
                        else self._last_table_xy
                    )
                    target_xyz = self._compute_grasp_target_xyz(
                        b, s, e, w, distance_mm, table_xy=table_xy
                    )
                    if (
                        target_xyz is not None
                        and self._solve_grasp_ik(
                            target_xyz[0], target_xyz[1], target_xyz[2], self._grasp_pitch_deg
                        )
                        is not None
                    ):
                        fallback = False
                        self._grasp_start_xyz = (fx, fy, fz)
                        self._grasp_target_xyz = (target_xyz[0], target_xyz[1], target_xyz[2])
                        self._grasp_xyz = [fx, fy, fz]
                        self._grasp_target_z = target_xyz[2]
                    else:
                        fallback = True
                        self._grasp_start_xyz = (fx, fy, fz)
                        self._grasp_target_xyz = (fx, fy, self._grasp_target_z)
                        self._grasp_xyz = [fx, fy, fz]
                    self._grasp_timeout_s = max(
                        4.5,
                        max(0.0, fz - self._grasp_target_z) / max(0.01, self._grasp_descent_speed_m_s) + 3.0,
                    )
                    logger.info(
                        "LASER_GRASP start: tip=(%.3f, %.3f, %.3f), table_xy=%s, distance_mm=%.1f, "
                        "target_xyz=%s, fallback=%s",
                        fx,
                        fy,
                        fz,
                        f"({table_xy[0]:.3f}, {table_xy[1]:.3f})" if table_xy is not None else "None",
                        distance_mm,
                        (
                            f"({target_xyz[0]:.3f}, {target_xyz[1]:.3f}, {target_xyz[2]:.3f})"
                            if target_xyz is not None
                            else "None"
                        ),
                        fallback,
                    )
                    self._last_grasp_tick = now
                else:
                    has_angles = isinstance(telemetry.get("state", {}).get("angles"), dict)
                    angles_ok = (
                        self._angles_reached(
                            telemetry,
                            self._current_joints,
                            ("base", "shoulder", "elbow", "wrist_pitch"),
                            tol_deg=4.0,
                        )
                        if has_angles
                        else True
                    )
                    close_by_laser = distance_mm <= min(self.grasp_dist_mm, 80.0) or (
                        distance_mm <= self.grasp_dist_mm
                        and self._grasp_xyz[2] <= self._grasp_target_z + 0.015
                    )
                    at_target_z = self._grasp_xyz[2] <= self._grasp_target_z + 0.005
                    if angles_ok and (close_by_laser or at_target_z):
                        self._grasp_step = 1
                        self._state_entered_at = now
                        self._grasp_close_reached_at = None
                        return {"cmd": "set_joints", "joints": dict(self._current_joints)}
                    if (now - self._state_entered_at) > self._grasp_timeout_s:
                        logger.warning(
                            "LASER_GRASP timed out (distance_mm=%.1f, grasp_dist_mm=%.1f, "
                            "z=%.3fm, target_z=%.3fm, angles_ok=%s); lifting shoulder before LOOKOUT.",
                            distance_mm,
                            self.grasp_dist_mm,
                            self._grasp_xyz[2],
                            self._grasp_target_z,
                            angles_ok,
                        )
                        self._grasp_aborting = True
                        self._grasp_step = 2
                        self._grasp_lift_at = now
                        return {"cmd": "set_joints", "joints": dict(self._current_joints)}

                dt = min(0.2, max(0.0, now - self._last_grasp_tick))
                self._last_grasp_tick = now
                new_z = max(
                    self._grasp_target_z,
                    self._grasp_xyz[2] - self._grasp_descent_speed_m_s * dt,
                )
                self._grasp_xyz[2] = new_z
                if self._grasp_start_xyz is not None and self._grasp_target_xyz is not None:
                    sx, sy, sz = self._grasp_start_xyz
                    tx, ty, tz = self._grasp_target_xyz
                    dz_total = sz - tz
                    if dz_total > 1e-6:
                        progress = max(0.0, min(1.0, (sz - new_z) / dz_total))
                    else:
                        progress = 1.0
                    self._grasp_xyz[0] = sx + (tx - sx) * progress
                    self._grasp_xyz[1] = sy + (ty - sy) * progress
                ik = self._solve_grasp_ik(
                    self._grasp_xyz[0],
                    self._grasp_xyz[1],
                    self._grasp_xyz[2],
                    self._grasp_pitch_deg,
                )
                if ik is not None:
                    gripper_val = float(self._current_joints.get("gripper", self.poses["LOOKOUT"]["gripper"]))
                    self._current_joints = ik.to_dict()
                    self._current_joints["gripper"] = gripper_val
                else:
                    logger.debug("LASER_GRASP IK descent clamped at (%.3f, %.3f, %.3f)", *self._grasp_xyz)
                return {"cmd": "set_joints", "joints": dict(self._current_joints)}
            elif self._grasp_step == 1:
                self._current_joints["gripper"] = self._gripper_close_deg
                gripper_closed = self._angles_reached(
                    telemetry, self._current_joints, ("gripper",), tol_deg=3.0
                )
                if gripper_closed:
                    if self._grasp_close_reached_at is None:
                        self._grasp_close_reached_at = now
                else:
                    self._grasp_close_reached_at = None
                held_after_close = (
                    self._grasp_close_reached_at is not None
                    and (now - self._grasp_close_reached_at) >= 0.25
                )
                if held_after_close or (now - self._state_entered_at) > 2.0:
                    self._grasp_step = 2
                    self._grasp_lift_at = now
                return {"cmd": "set_joints", "joints": dict(self._current_joints)}
            else:
                self._current_joints["shoulder"] = float(self.poses["LOOKOUT"]["shoulder"])
                if self._angles_reached(telemetry, self._current_joints, ("shoulder",), tol_deg=3.0) or (now - self._grasp_lift_at) > 2.0:
                    if self._grasp_aborting:
                        self.target_table_xyz = None
                        self.target_ray_dir = None
                        self.deliver_palm_xyz = None
                        self.transition(ArmState.LOOKOUT)
                    else:
                        self.transition(ArmState.DELIVER)
                return {"cmd": "set_joints", "joints": dict(self._current_joints)}

        if self.state == ArmState.DELIVER:
            px, py, pz = self.deliver_palm_xyz or (0.18, -0.08, 0.18)
            try:
                ik = self.kin.inverse_kinematics(px, py, pz, pitch_deg=-45.0)
                joints = ik.to_dict()
            except ValueError as exc:
                logger.warning(
                    "DELIVER IK failed for deliver_palm_xyz=(%.3f, %.3f, %.3f): %s; falling back to LOOKOUT.",
                    px,
                    py,
                    pz,
                    exc,
                )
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
