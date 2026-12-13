"""Analytical Forward and Inverse Kinematics (FK/IK) for the 6-DOF manipulator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class KinematicsResult:
    base: float
    shoulder: float
    elbow: float
    wrist_pitch: float
    wrist_roll: float = 90.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "base": self.base,
            "shoulder": self.shoulder,
            "elbow": self.elbow,
            "wrist_pitch": self.wrist_pitch,
            "wrist_roll": self.wrist_roll,
        }


class ManipulatorKinematics:
    """Analytical 6-DOF kinematics with workspace and joint limit validation."""

    def __init__(self, config: Dict[str, Any]) -> None:
        geom = config["geometry"]
        self.H_base = float(geom["H_base_m"])
        self.L1 = float(geom["L1_m"])
        self.L2 = float(geom["L2_m"])
        self.L3 = float(geom["L3_m"])
        self.camera_pitch_offset_deg = float(geom.get("camera_pitch_offset_deg", 0.0))
        cam_off = geom.get("camera_offset_m", [0.0, 0.0, 0.0])
        if len(cam_off) != 3:
            raise ValueError("geometry.camera_offset_m must have 3 elements [fwd, left, up]")
        self.camera_offset_m = (float(cam_off[0]), float(cam_off[1]), float(cam_off[2]))
        self.servos_cfg = config["servos"]
        self.stepper_cfg = config["stepper"]

    def camera_pitch(
        self,
        shoulder_deg: float,
        elbow_deg: float,
        wrist_pitch_deg: float,
    ) -> float:
        """Return world camera optical axis pitch in degrees."""
        return 90.0 - shoulder_deg - elbow_deg - wrist_pitch_deg + self.camera_pitch_offset_deg

    def camera_forward_kinematics(
        self,
        base_deg: float,
        shoulder_deg: float,
        elbow_deg: float,
        wrist_pitch_deg: float,
    ) -> Tuple[float, float, float]:
        """Compute camera optical center (x, y, z) in meters from joint angles in degrees."""
        a1 = math.radians(90.0 - shoulder_deg)
        a2 = a1 - math.radians(elbow_deg)
        a3 = a2 - math.radians(wrist_pitch_deg)

        d_fwd, d_left, d_up = self.camera_offset_m
        r_w = self.L1 * math.cos(a1) + self.L2 * math.cos(a2)
        z_w = self.H_base + self.L1 * math.sin(a1) + self.L2 * math.sin(a2)

        r_plane = r_w + (self.L3 + d_fwd) * math.cos(a3) - d_up * math.sin(a3)
        z = z_w + (self.L3 + d_fwd) * math.sin(a3) + d_up * math.cos(a3)

        b = math.radians(base_deg)
        x = r_plane * math.cos(b) - d_left * math.sin(b)
        y = r_plane * math.sin(b) + d_left * math.cos(b)
        return (x, y, z)

    def forward_kinematics(
        self,
        base_deg: float,
        shoulder_deg: float,
        elbow_deg: float,
        wrist_pitch_deg: float,
    ) -> Tuple[float, float, float]:
        """Compute end-effector (x, y, z) in meters from joint angles in degrees.

        Joint convention: 0 deg = vertical/straight (PARK), 90 deg = bent forward/down toward table.
        """
        a1 = math.radians(90.0 - shoulder_deg)
        a2 = a1 - math.radians(elbow_deg)
        a3 = a2 - math.radians(wrist_pitch_deg)

        r = self.L1 * math.cos(a1) + self.L2 * math.cos(a2) + self.L3 * math.cos(a3)
        z = self.H_base + self.L1 * math.sin(a1) + self.L2 * math.sin(a2) + self.L3 * math.sin(a3)

        b = math.radians(base_deg)
        x = r * math.cos(b)
        y = r * math.sin(b)
        return (x, y, z)

    def _solve_2link_ik(
        self,
        base_deg: float,
        r_w: float,
        z_w: float,
        a3: float,
        roll_deg: float,
        target_xyz: Tuple[float, float, float],
    ) -> KinematicsResult:
        d = math.hypot(r_w, z_w)
        min_reach = abs(self.L1 - self.L2) + 1e-6
        max_reach = self.L1 + self.L2 - 1e-6
        if d < min_reach or d > max_reach:
            tx, ty, tz = target_xyz
            raise ValueError(
                f"Target ({tx:.3f}, {ty:.3f}, {tz:.3f}) out of reach: wrist dist={d:.3f}m, "
                f"allowed=[{min_reach:.3f}, {max_reach:.3f}]"
            )

        cos_interior = (self.L1**2 + self.L2**2 - d**2) / (2.0 * self.L1 * self.L2)
        cos_interior = max(-1.0, min(1.0, cos_interior))
        elbow_deg = 180.0 - math.degrees(math.acos(cos_interior))

        beta = math.atan2(z_w, r_w)
        cos_gamma = (self.L1**2 + d**2 - self.L2**2) / (2.0 * self.L1 * d)
        cos_gamma = max(-1.0, min(1.0, cos_gamma))
        gamma = math.acos(cos_gamma)

        # Elbow-up configuration
        a1 = beta + gamma
        shoulder_deg = 90.0 - math.degrees(a1)
        a2 = a1 - math.radians(elbow_deg)
        wrist_pitch_deg = math.degrees(a2 - a3)

        self._validate_limits(base_deg, shoulder_deg, elbow_deg, wrist_pitch_deg, roll_deg)
        return KinematicsResult(
            base=round(base_deg, 3),
            shoulder=round(shoulder_deg, 3),
            elbow=round(elbow_deg, 3),
            wrist_pitch=round(wrist_pitch_deg, 3),
            wrist_roll=round(roll_deg, 3),
        )

    def inverse_kinematics(
        self,
        x: float,
        y: float,
        z: float,
        pitch_deg: float = -75.0,
        roll_deg: float = 90.0,
    ) -> KinematicsResult:
        """Compute joint angles (degrees) for gripper tip (x, y, z) in meters and world wrist pitch."""
        base_deg = math.degrees(math.atan2(y, x)) if (abs(x) > 1e-9 or abs(y) > 1e-9) else 0.0
        r_total = math.hypot(x, y)

        a3 = math.radians(pitch_deg)
        r_w = r_total - self.L3 * math.cos(a3)
        z_w = z - self.H_base - self.L3 * math.sin(a3)
        return self._solve_2link_ik(base_deg, r_w, z_w, a3, roll_deg, (x, y, z))

    def inverse_kinematics_camera(
        self,
        x: float,
        y: float,
        z: float,
        cam_pitch_deg: float = -75.0,
        roll_deg: float = 90.0,
    ) -> KinematicsResult:
        """Compute joint angles (degrees) to place the camera at (x, y, z) with world pitch cam_pitch_deg."""
        d_fwd, d_left, d_up = self.camera_offset_m
        r_xy = math.hypot(x, y)
        if abs(d_left) > 1e-9:
            if r_xy <= abs(d_left) + 1e-6:
                raise ValueError(
                    f"Target ({x:.3f}, {y:.3f}, {z:.3f}) closer than camera lateral offset {abs(d_left):.3f}m"
                )
            r_plane = math.sqrt(r_xy**2 - d_left**2)
            base_deg = math.degrees(math.atan2(y, x) - math.atan2(d_left, r_plane))
        else:
            r_plane = r_xy
            base_deg = math.degrees(math.atan2(y, x)) if r_xy > 1e-9 else 0.0

        gripper_pitch_deg = cam_pitch_deg - self.camera_pitch_offset_deg
        a3 = math.radians(gripper_pitch_deg)
        r_w = r_plane - (self.L3 + d_fwd) * math.cos(a3) + d_up * math.sin(a3)
        z_w = z - self.H_base - (self.L3 + d_fwd) * math.sin(a3) - d_up * math.cos(a3)
        return self._solve_2link_ik(base_deg, r_w, z_w, a3, roll_deg, (x, y, z))

    def _validate_limits(
        self,
        base_deg: float,
        shoulder_deg: float,
        elbow_deg: float,
        wrist_pitch_deg: float,
        roll_deg: float,
    ) -> None:
        if not (self.stepper_cfg["min_angle_deg"] <= base_deg <= self.stepper_cfg["max_angle_deg"]):
            raise ValueError(f"Base angle {base_deg:.1f} outside soft limits")
        checks = {
            "elbow": elbow_deg,
            "wrist_pitch": wrist_pitch_deg,
            "wrist_roll": roll_deg,
        }
        for sname in ("shoulder_a", "shoulder_b"):
            if sname in self.servos_cfg:
                checks[sname] = shoulder_deg
        for name, val in checks.items():
            cfg = self.servos_cfg[name]
            if not (cfg["angle_min"] <= val <= cfg["angle_max"]):
                raise ValueError(
                    f"Joint {name}={val:.1f} outside [{cfg['angle_min']}, {cfg['angle_max']}]"
                )
