"""Unit tests for the interactive base stepper rotation script."""

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from rpi_client.actuators import ActuatorController, MockPigpio, angle_to_steps
from scripts.rotate_base import clamp_angle, run_base_control

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


class RecordingStepperMockPigpio(MockPigpio):
    """MockPigpio that records DIR levels for every STEP pulse."""

    def __init__(self) -> None:
        super().__init__()
        self.dir_history: list[int] = []

    def gpio_trigger(self, gpio: int, pulse_len: int = 10, level: int = 1) -> int:
        self.dir_history.append(self.outputs.get(27, 0))
        return super().gpio_trigger(gpio, pulse_len, level)


class TestRotateBase(unittest.TestCase):
    def setUp(self) -> None:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.stepper_cfg = self.config["stepper"]

    def test_clamp_angle_respects_limits(self) -> None:
        self.assertEqual(clamp_angle(200.0, self.stepper_cfg, enforce_limits=True), float(self.stepper_cfg["max_angle_deg"]))
        self.assertEqual(clamp_angle(-200.0, self.stepper_cfg, enforce_limits=True), float(self.stepper_cfg["min_angle_deg"]))
        self.assertEqual(clamp_angle(200.0, self.stepper_cfg, enforce_limits=False), 200.0)

    def test_run_base_control_interactive_mock_returns_home_on_exit(self) -> None:
        commands = iter(["45", "+15", "r -30", "s 10", "status", "q"])
        mock_pi = RecordingStepperMockPigpio()

        def make_ctrl(cfg, mock=True, register_signals=False):
            return ActuatorController(cfg, mock=mock, pi_factory=lambda: mock_pi, register_signals=register_signals)

        with (
            patch("scripts.rotate_base.ActuatorController", side_effect=make_ctrl),
            patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            run_base_control(str(CONFIG_PATH), mock=True, home_on_exit=True, step_delay=False)

        steps_30_deg = angle_to_steps(30.0, self.stepper_cfg)
        steps_45_deg = angle_to_steps(45.0, self.stepper_cfg)
        steps_60_deg = angle_to_steps(60.0, self.stepper_cfg)
        expected_pulses = (
            steps_45_deg
            + (steps_60_deg - steps_45_deg)
            + (steps_60_deg - steps_30_deg)
            + 10
            + (steps_30_deg + 10)
        )
        self.assertEqual(mock_pi.step_pulses, expected_pulses)
        self.assertFalse(mock_pi.connected)


if __name__ == "__main__":
    unittest.main()
