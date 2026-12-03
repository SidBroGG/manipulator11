"""Unit tests for the interactive base stepper rotation script."""

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from rpi_client.actuators import MockPigpio, angle_to_steps
from scripts.rotate_base import clamp_angle, move_stepper_steps, run_base_control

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
        self.assertEqual(clamp_angle(200.0, self.stepper_cfg, enforce_limits=True), 135.0)
        self.assertEqual(clamp_angle(-200.0, self.stepper_cfg, enforce_limits=True), -135.0)
        self.assertEqual(clamp_angle(200.0, self.stepper_cfg, enforce_limits=False), 200.0)

    def test_move_stepper_steps_forward_and_backward(self) -> None:
        pi = RecordingStepperMockPigpio()
        cur = move_stepper_steps(pi, self.stepper_cfg, 0, 50, step_delay=False)
        self.assertEqual(cur, 50)
        self.assertEqual(pi.step_pulses, 50)
        self.assertTrue(all(d == 1 for d in pi.dir_history))

        cur = move_stepper_steps(pi, self.stepper_cfg, cur, 10, step_delay=False)
        self.assertEqual(cur, 10)
        self.assertEqual(pi.step_pulses, 90)
        self.assertTrue(all(d == 0 for d in pi.dir_history[50:]))

    def test_run_base_control_interactive_mock_returns_home_on_exit(self) -> None:
        commands = iter(["45", "+15", "r -30", "s 10", "status", "q"])
        mock_pi = RecordingStepperMockPigpio()

        with (
            patch("scripts.rotate_base.MockPigpio", return_value=mock_pi),
            patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            run_base_control(str(CONFIG_PATH), mock=True, home_on_exit=True, step_delay=False)

        # 45 deg + 15 deg - 30 deg = 30 deg -> +10 steps -> return to 0 on exit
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
