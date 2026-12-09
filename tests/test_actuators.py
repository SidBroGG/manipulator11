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
        # At angle_max, A is us_max, B is us_min
        self.assertEqual(angle_to_pulsewidth(cfg_a["angle_max"], cfg_a), cfg_a["us_max"])
        self.assertEqual(angle_to_pulsewidth(cfg_b["angle_max"], cfg_b), cfg_b["us_min"])

    def test_angle_to_steps_microstep_1_and_soft_limits(self) -> None:
        scfg = self.config["stepper"]
        self.assertEqual(scfg["MICROSTEP"], 1)
        # 200 steps/rev * 1 microstep * 4.0 gear_ratio = 800 steps/rev -> 90 deg = 200 steps
        self.assertEqual(angle_to_steps(90.0, scfg), 200)
        # Clamped to max_angle_deg / min_angle_deg from config.json ([-90, 90] -> +/-200 steps)
        expected_max = angle_to_steps(scfg["max_angle_deg"], scfg)
        expected_min = angle_to_steps(scfg["min_angle_deg"], scfg)
        self.assertEqual(angle_to_steps(999.0, scfg), expected_max)
        self.assertEqual(angle_to_steps(-999.0, scfg), expected_min)

    def test_fractional_step_accumulator_reaches_single_step_without_overshoot(self) -> None:
        mock_pi = MockPigpio()
        ctrl = ActuatorController(
            self.config, mock=True, pi_factory=lambda: mock_pi, register_signals=False
        )
        # 1 step = 0.45 deg at MICROSTEP=1, gear_ratio=4.0
        ctrl.set_targets({"base": 0.45}, from_host=True)
        for _ in range(10):
            ctrl.step_tick(0.02)
        self.assertEqual(ctrl._current_steps, 1)
        self.assertEqual(mock_pi.step_pulses, 1)
        ctrl.safe_park_and_shutdown(timeout_s=1.0)

    def test_active_pwm_on_start_and_safe_park_on_shutdown(self) -> None:
        mock_pi = MockPigpio()
        ctrl = ActuatorController(
            self.config, mock=True, pi_factory=lambda: mock_pi, register_signals=False
        )
        # Immediately active PWM on startup for all holding servos; shoulder_b is off when idle
        for name, cfg in self.config["servos"].items():
            pw = mock_pi.get_servo_pulsewidth(cfg["gpio"])
            if name == "shoulder_b":
                self.assertEqual(pw, 0, "shoulder_b should be disabled when shoulder is idle")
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
        # Once idle at LOOKOUT, shoulder_a holds position while shoulder_b is disabled
        self.assertGreater(mock_pi.get_servo_pulsewidth(self.config["servos"]["shoulder_a"]["gpio"]), 0)
        self.assertEqual(mock_pi.get_servo_pulsewidth(self.config["servos"]["shoulder_b"]["gpio"]), 0)

        # Moving another joint while shoulder stays still keeps shoulder_b disabled
        ctrl.set_targets({"elbow": 30.0}, from_host=True)
        ctrl.step_tick(0.02)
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
        # Holding load-bearing servos keep active PWM (> 0); shoulder_b is off since motion is frozen
        for name, cfg in self.config["servos"].items():
            if cfg.get("load_bearing"):
                if name == "shoulder_b":
                    self.assertEqual(mock_pi.get_servo_pulsewidth(cfg["gpio"]), 0)
                else:
                    self.assertGreater(
                        mock_pi.get_servo_pulsewidth(cfg["gpio"]),
                        0,
                        f"load-bearing {name} dropped PWM during watchdog",
                    )
        ctrl.safe_park_and_shutdown(timeout_s=5.0)

    def test_pi_without_output_attr_and_idempotent_shutdown(self) -> None:
        class RealLikePi:
            def __init__(self) -> None:
                self.stop_calls = 0
                self.modes = {}
                self.pulsewidths = {}

            def set_mode(self, gpio: int, mode: int) -> int:
                self.modes[gpio] = mode
                return 0

            def write(self, gpio: int, level: int) -> int:
                return 0

            def gpio_trigger(self, gpio: int, pulse_len: int = 10, level: int = 1) -> int:
                return 0

            def set_servo_pulsewidth(self, gpio: int, pulsewidth: int) -> int:
                self.pulsewidths[gpio] = pulsewidth
                return 0

            def stop(self) -> None:
                self.stop_calls += 1

        pi = RealLikePi()
        ctrl = ActuatorController(
            self.config, mock=True, pi_factory=lambda: pi, register_signals=False
        )
        self.assertEqual(pi.modes[self.config["stepper"]["gpio_step"]], 1)
        self.assertEqual(pi.modes[self.config["stepper"]["gpio_dir"]], 1)

        ctrl.move_to_pose("LOOKOUT", from_host=True)
        for _ in range(50):
            ctrl.step_tick(0.02)

        # Even if parking times out (timeout_s=0.0), second shutdown call must be a no-op
        ctrl.safe_park_and_shutdown(timeout_s=0.0)
        ctrl.safe_park_and_shutdown(timeout_s=0.0)
        self.assertEqual(pi.stop_calls, 1)


if __name__ == "__main__":
    unittest.main()
