"""Unit tests for smooth servo calibration utility."""

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from rpi_client.actuators import MockPigpio
from scripts.calibrate_servos import (
    DEFAULT_CONFIG,
    _build_servo_targets,
    calibrate,
    park_targets_us,
    smooth_move_servos,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


class RecordingMockPigpio(MockPigpio):
    """MockPigpio that records every pulsewidth write per GPIO."""

    def __init__(self) -> None:
        super().__init__()
        self.history: dict[int, list[int]] = {}

    def set_servo_pulsewidth(self, gpio: int, pulsewidth: int) -> int:
        self.history.setdefault(gpio, []).append(int(pulsewidth))
        return super().set_servo_pulsewidth(gpio, pulsewidth)


class TestCalibrateServos(unittest.TestCase):
    def setUp(self) -> None:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            self.config = json.load(f)

    def test_smooth_move_servos_interpolates_monotonically_with_easing(self) -> None:
        pi = RecordingMockPigpio()
        servos = self.config["servos"]
        gpio = int(servos["elbow"]["gpio"])
        current_us = {"elbow": 1000}

        smooth_move_servos(
            pi,
            servos,
            current_us,
            {"elbow": 1400},
            control_hz=50.0,
            speed_us_s=400.0,
            step_delay=0.0,
        )

        self.assertEqual(current_us["elbow"], 1400)
        writes = pi.history[gpio]
        # 400 us at 400 us/s and 50 Hz -> ~50 steps, definitely multi-step
        self.assertGreater(len(writes), 10)
        self.assertEqual(writes[-1], 1400)
        # Strictly non-decreasing
        self.assertTrue(all(b >= a for a, b in zip(writes, writes[1:])))
        # Cosine ease-in/ease-out: middle step delta > first step delta
        first_delta = writes[0] - 1000
        mid_idx = len(writes) // 2
        mid_delta = writes[mid_idx] - writes[mid_idx - 1]
        self.assertGreater(mid_delta, first_delta)

    def test_build_servo_targets_inverse_shoulder_sync(self) -> None:
        servos = self.config["servos"]
        current_us = {"shoulder_a": 1000, "shoulder_b": 2000}
        targets = _build_servo_targets("shoulder_a", 1200, servos, current_us, shoulder_sync=True)
        self.assertEqual(targets["shoulder_a"], 1200)
        self.assertEqual(targets["shoulder_b"], 1800)

    def test_calibrate_interactive_mock_parks_smoothly_before_release(self) -> None:
        commands = iter(["+25", "1800", "speed 200", "sync", "+50", "quit"])
        mock_pi = RecordingMockPigpio()
        park_us = park_targets_us(self.config["servos"], self.config["poses"]["PARK"])
        gpio_a = int(self.config["servos"]["shoulder_a"]["gpio"])

        with (
            patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
            patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            calibrate(str(CONFIG_PATH), mock=True, speed_us_s=400.0)

        writes_a = mock_pi.history[gpio_a]
        # Starts at PARK, ends with PARK followed by 0 (PWM release)
        self.assertEqual(writes_a[0], park_us["shoulder_a"])
        self.assertEqual(writes_a[-1], 0)
        self.assertEqual(writes_a[-2], park_us["shoulder_a"])
        # Ensure multiple intermediate steps occurred when returning to PARK
        self.assertGreater(len(writes_a), 20)

    def test_shoulder_sync_default_and_joint_set_min_max(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = Path(tmpdir) / "config.json"
            tmp_cfg.write_text(json.dumps(self.config), encoding="utf-8")

            # shoulder_sync is ON by default: move +100, set_min, move +500, set_max, save, quit
            commands = iter(["+100", "set_min", "+500", "set_max", "save", "quit"])
            mock_pi = RecordingMockPigpio()
            park_us = park_targets_us(self.config["servos"], self.config["poses"]["PARK"])

            with (
                patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
                patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
                patch("sys.stdout", new_callable=io.StringIO),
            ):
                calibrate(str(tmp_cfg), mock=True, speed_us_s=400.0)

            saved = json.loads(tmp_cfg.read_text(encoding="utf-8"))
            # shoulder_a (inverted=False): min = park+100, max = park+600
            self.assertEqual(saved["servos"]["shoulder_a"]["us_min"], park_us["shoulder_a"] + 100)
            self.assertEqual(saved["servos"]["shoulder_a"]["us_max"], park_us["shoulder_a"] + 600)
            # shoulder_b (inverted=True): min angle -> us_max = park-100, max angle -> us_min = park-600
            self.assertEqual(saved["servos"]["shoulder_b"]["us_max"], park_us["shoulder_b"] - 100)
            self.assertEqual(saved["servos"]["shoulder_b"]["us_min"], park_us["shoulder_b"] - 600)

    def test_calibrate_creates_default_config_when_missing(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            missing_cfg = Path(tmpdir) / "nested" / "config.json"
            self.assertFalse(missing_cfg.exists())

            commands = iter(["+50", "set_min", "save", "quit"])
            mock_pi = RecordingMockPigpio()

            with (
                patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
                patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
                patch("sys.stdout", new_callable=io.StringIO),
            ):
                calibrate(str(missing_cfg), mock=True, speed_us_s=400.0)

            self.assertTrue(missing_cfg.exists())
            saved = json.loads(missing_cfg.read_text(encoding="utf-8"))
            self.assertEqual(set(saved.keys()), set(DEFAULT_CONFIG.keys()))
            park_us = park_targets_us(DEFAULT_CONFIG["servos"], DEFAULT_CONFIG["poses"]["PARK"])
            self.assertEqual(saved["servos"]["shoulder_a"]["us_min"], park_us["shoulder_a"] + 50)
            # Ensure DEFAULT_CONFIG was not mutated
            self.assertEqual(DEFAULT_CONFIG["servos"]["shoulder_a"]["us_min"], 550)


if __name__ == "__main__":
    unittest.main()
