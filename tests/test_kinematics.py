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
            (0.24, 0.0, 0.05, -75.0),
            (0.22, 0.06, 0.10, -60.0),
            (0.22, -0.08, 0.14, -45.0),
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


if __name__ == "__main__":
    unittest.main()
