"""Unit tests for analytical IK/FK and 3D ray-plane intersection."""

import json
import unittest
from pathlib import Path

import numpy as np

from host_brain.kinematics import ManipulatorKinematics
from host_brain.vision import intersect_ray_with_table_z0

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


class TestKinematics(unittest.TestCase):
    def setUp(self) -> None:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.kin = ManipulatorKinematics(self.config)

    def test_ik_fk_round_trip(self) -> None:
        targets = [
            (0.26, 0.0, 0.06, -75.0),
            (0.22, 0.06, 0.10, -60.0),
            (0.24, -0.08, 0.14, -45.0),
        ]
        for tx, ty, tz, pitch in targets:
            sol = self.kin.inverse_kinematics(tx, ty, tz, pitch_deg=pitch)
            fx, fy, fz = self.kin.forward_kinematics(
                sol.base, sol.shoulder, sol.elbow, sol.wrist_pitch
            )
            self.assertAlmostEqual(fx, tx, places=3)
            self.assertAlmostEqual(fy, ty, places=3)
            self.assertAlmostEqual(fz, tz, places=3)

    def test_unreachable_target_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.kin.inverse_kinematics(0.9, 0.0, 0.5, pitch_deg=0.0)

    def test_ray_table_intersection(self) -> None:
        origin = np.array([0.2, 0.0, 0.3])
        direction = np.array([0.0, 0.0, -1.0])
        hit = intersect_ray_with_table_z0(origin, direction)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit[0], 0.2, places=5)
        self.assertAlmostEqual(hit[1], 0.0, places=5)
        self.assertAlmostEqual(hit[2], 0.0, places=5)

    def test_camera_ik_fk_round_trip_with_offsets(self) -> None:
        cfg = json.loads(json.dumps(self.config))
        cfg["geometry"]["camera_pitch_offset_deg"] = 20.0
        cfg["geometry"]["camera_offset_m"] = [-0.04, 0.03, 0.02]
        kin = ManipulatorKinematics(cfg)

        targets = [
            (0.24, 0.0, 0.12, -45.0),
            (0.26, 0.05, 0.12, -45.0),
            (0.25, -0.06, 0.14, -40.0),
        ]
        for tx, ty, tz, cam_pitch in targets:
            sol = kin.inverse_kinematics_camera(tx, ty, tz, cam_pitch_deg=cam_pitch)
            cx, cy, cz = kin.camera_forward_kinematics(
                sol.base, sol.shoulder, sol.elbow, sol.wrist_pitch
            )
            actual_pitch = kin.camera_pitch(sol.shoulder, sol.elbow, sol.wrist_pitch)
            self.assertAlmostEqual(cx, tx, places=3)
            self.assertAlmostEqual(cy, ty, places=3)
            self.assertAlmostEqual(cz, tz, places=3)
            self.assertAlmostEqual(actual_pitch, cam_pitch, places=2)


if __name__ == "__main__":
    unittest.main()
