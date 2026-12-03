"""Unit tests for microsecond/step conversions, synchronous shoulder inversion, PARK safety, and watchdog."""

import json
import time
import unittest
from pathlib import Path

from rpi_client.actuators import (
    ActuatorController,
    MockPigpio,
    angle_to_pulsewidth,
    angle_to_steps,
)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


class TestActuators(unittest.TestCase):
    def setUp(self) -> None:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            self.config = json.load(f)

    def test_angle_to_pulsewidth_and_shoulder_inversion(self) -> None:
        cfg_a = self.config["servos"]["shoulder_a"]
        cfg_b = self.config["servos"]["shoulder_b"]
        # At 0 deg, A is us_min, B (inverted) is us_max
        self.assertEqual(angle_to_pulsewidth(0.0, cfg_a), cfg_a["us_min"])
        self.assertEqual(angle_to_pulsewidth(0.0, cfg_b), cfg_b["us_max"])
        # At 180 deg, A is us_max, B is us_min
        self.assertEqual(angle_to_pulsewidth(180.0, cfg_a), cfg_a["us_max"])
        self.assertEqual(angle_to_pulsewidth(180.0, cfg_b), cfg_b["us_min"])

    def test_angle_to_steps_microstep_1_and_soft_limits(self) -> None:
        scfg = self.config["stepper"]
        self.assertEqual(scfg["MICROSTEP"], 1)
        # 200 steps/rev * 1 microstep * 4.0 gear_ratio = 800 steps/rev -> 90 deg = 200 steps
        self.assertEqual(angle_to_steps(90.0, scfg), 200)
        # Clamped to max_angle_deg (135 deg -> 300 steps)
        self.assertEqual(angle_to_steps(999.0, scfg), 300)
        self.assertEqual(angle_to_steps(-999.0, scfg), -300)

    def test_active_pwm_on_start_and_safe_park_on_shutdown(self) -> None:
        mock_pi = MockPigpio()
        ctrl = ActuatorController(
            self.config, mock=True, pi_factory=lambda: mock_pi, register_signals=False
        )
        # Immediately active PWM on startup for all servos except shoulder_b (idle)
        for name, cfg in self.config["servos"].items():
            pw = mock_pi.get_servo_pulsewidth(cfg["gpio"])
            if name == "shoulder_b":
                self.assertEqual(pw, 0, "shoulder_b PWM must be 0 when idle")
            else:
                self.assertGreater(pw, 0, f"{name} PWM not active")

        # Move to LOOKOUT: both shoulder_a and shoulder_b must be active while moving
        ctrl.move_to_pose("LOOKOUT", from_host=True)
        ctrl.step_tick(0.02)
        self.assertGreater(mock_pi.get_servo_pulsewidth(self.config["servos"]["shoulder_a"]["gpio"]), 0)
        self.assertGreater(mock_pi.get_servo_pulsewidth(self.config["servos"]["shoulder_b"]["gpio"]), 0)

        for _ in range(150):
            ctrl.step_tick(0.02)

        self.assertFalse(ctrl.is_at_pose("PARK"))
        # Once idle at LOOKOUT, only shoulder_a holds position; shoulder_b is released
        self.assertGreater(mock_pi.get_servo_pulsewidth(self.config["servos"]["shoulder_a"]["gpio"]), 0)
        self.assertEqual(mock_pi.get_servo_pulsewidth(self.config["servos"]["shoulder_b"]["gpio"]), 0)

        # Safe shutdown must park first, THEN set pulsewidths to 0
        ctrl.safe_park_and_shutdown(timeout_s=5.0)
        self.assertTrue(ctrl.is_at_pose("PARK"))
        for cfg in self.config["servos"].values():
            self.assertEqual(mock_pi.get_servo_pulsewidth(cfg["gpio"]), 0)

    def test_watchdog_freezes_motion_and_keeps_pwm_active(self) -> None:
        mock_pi = MockPigpio()
        self.config["safety"]["watchdog_timeout_s"] = 0.2
        ctrl = ActuatorController(
            self.config, mock=True, pi_factory=lambda: mock_pi, register_signals=False
        )
        ctrl.move_to_pose("LOOKOUT", from_host=True)
        ctrl.step_tick(0.02)
        time.sleep(0.25)

        triggered = ctrl.check_watchdog()
        self.assertTrue(triggered)
        self.assertTrue(ctrl.get_state()["watchdog_triggered"])
        # Load-bearing servos must STILL have active PWM (> 0), except shoulder_b when frozen/idle
        for name, cfg in self.config["servos"].items():
            if name == "shoulder_b":
                self.assertEqual(mock_pi.get_servo_pulsewidth(cfg["gpio"]), 0)
            elif cfg.get("load_bearing"):
                self.assertGreater(mock_pi.get_servo_pulsewidth(cfg["gpio"]), 0)
        ctrl.safe_park_and_shutdown(timeout_s=5.0)


if __name__ == "__main__":
    unittest.main()
