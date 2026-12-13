"""Unit tests for microsecond/step conversions, shoulder inversion, PARK safety, and watchdog."""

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
        self.assertNotEqual(bool(cfg_a.get("inverted", False)), bool(cfg_b.get("inverted", False)))

        self.assertTrue(cfg_a.get("inverted", False))
        self.assertEqual(angle_to_pulsewidth(0.0, cfg_a), cfg_a["us_max"])
        self.assertEqual(angle_to_pulsewidth(cfg_a["angle_max"], cfg_a), cfg_a["us_min"])

        self.assertFalse(cfg_b.get("inverted", False))
        self.assertEqual(angle_to_pulsewidth(0.0, cfg_b), cfg_b["us_min"])
        self.assertEqual(angle_to_pulsewidth(cfg_b["angle_max"], cfg_b), cfg_b["us_max"])

        # Moving shoulder angle up moves shoulder_a and shoulder_b in opposite pulsewidth directions
        da = angle_to_pulsewidth(45.0, cfg_a) - angle_to_pulsewidth(0.0, cfg_a)
        db = angle_to_pulsewidth(45.0, cfg_b) - angle_to_pulsewidth(0.0, cfg_b)
        self.assertLess(da * db, 0)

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
        # Immediately active PWM on startup for all servos including shoulder_b
        for name, cfg in self.config["servos"].items():
            pw = mock_pi.get_servo_pulsewidth(cfg["gpio"])
            self.assertGreater(pw, 0, f"{name} PWM not active")

        # Move to LOOKOUT: both shoulder_a and shoulder_b must remain active and move in opposite directions
        gpio_a = self.config["servos"]["shoulder_a"]["gpio"]
        gpio_b = self.config["servos"]["shoulder_b"]["gpio"]
        park_pw_a = mock_pi.get_servo_pulsewidth(gpio_a)
        park_pw_b = mock_pi.get_servo_pulsewidth(gpio_b)

        ctrl.move_to_pose("LOOKOUT", from_host=True)
        ctrl.step_tick(0.02)
        self.assertGreater(mock_pi.get_servo_pulsewidth(gpio_a), 0)
        self.assertGreater(mock_pi.get_servo_pulsewidth(gpio_b), 0)

        for _ in range(150):
            ctrl.step_tick(0.02)

        self.assertFalse(ctrl.is_at_pose("PARK"))
        lookout_pw_a = mock_pi.get_servo_pulsewidth(gpio_a)
        lookout_pw_b = mock_pi.get_servo_pulsewidth(gpio_b)
        self.assertGreater(lookout_pw_a, 0)
        self.assertGreater(lookout_pw_b, 0)
        self.assertLess((lookout_pw_a - park_pw_a) * (lookout_pw_b - park_pw_b), 0)

        # Moving another joint while shoulder stays still keeps both shoulder servos active
        ctrl.set_targets({"elbow": 30.0}, from_host=True)
        ctrl.step_tick(0.02)
        self.assertGreater(mock_pi.get_servo_pulsewidth(gpio_a), 0)
        self.assertGreater(mock_pi.get_servo_pulsewidth(gpio_b), 0)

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
        # All load-bearing servos (including shoulder_b) keep active PWM (> 0)
        for name, cfg in self.config["servos"].items():
            if cfg.get("load_bearing"):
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

    def test_startup_reads_active_pulsewidths_without_jerking_to_park(self) -> None:
        mock_pi = MockPigpio()
        sh_cfg = self.config["servos"]["shoulder_a"]
        sh_gpio = int(sh_cfg["gpio"])
        active_pw = angle_to_pulsewidth(45.0, sh_cfg)
        mock_pi.set_servo_pulsewidth(sh_gpio, active_pw)

        ctrl = ActuatorController(
            self.config, mock=True, pi_factory=lambda: mock_pi, register_signals=False
        )
        # Must preserve active 45 deg instead of jumping to PARK (0 deg)
        self.assertAlmostEqual(ctrl.get_state()["angles"]["shoulder"], 45.0, places=1)
        self.assertEqual(mock_pi.get_servo_pulsewidth(sh_gpio), active_pw)
        ctrl.safe_park_and_shutdown(timeout_s=2.0)

    def test_stepper_decelerates_to_zero_before_reversing_direction(self) -> None:
        mock_pi = MockPigpio()
        ctrl = ActuatorController(
            self.config, mock=True, pi_factory=lambda: mock_pi, register_signals=False
        )
        ctrl.set_targets({"base": 45.0}, from_host=True)
        for _ in range(15):
            ctrl.step_tick(0.02)
        self.assertGreater(ctrl._step_velocity, 0.0)
        self.assertEqual(ctrl._step_direction, 1)

        # Reverse target mid-flight: velocity must decelerate to 0 before direction flips to -1
        ctrl.set_targets({"base": -45.0}, from_host=True)
        prev_vel = ctrl._step_velocity
        reversed_cleanly = False
        for _ in range(40):
            ctrl.step_tick(0.02)
            if ctrl._step_direction == -1:
                reversed_cleanly = True
                break
            self.assertLessEqual(ctrl._step_velocity, prev_vel)
            prev_vel = ctrl._step_velocity
        self.assertTrue(reversed_cleanly)
        ctrl.safe_park_and_shutdown(timeout_s=1.0)

    def test_startup_handles_pigpio_not_in_use_error(self) -> None:
        import types
        from unittest.mock import patch

        class FakePigpioError(Exception):
            pass

        class RaisingMockPigpio(MockPigpio):
            def get_servo_pulsewidth(self, gpio: int) -> int:
                if gpio not in self.pulsewidths:
                    raise FakePigpioError("GPIO is not in use for servo pulses")
                return super().get_servo_pulsewidth(gpio)

        fake_pigpio = types.SimpleNamespace(OUTPUT=1, error=FakePigpioError)
        mock_pi = RaisingMockPigpio()
        with patch("rpi_client.actuators.pigpio", fake_pigpio):
            ctrl = ActuatorController(
                self.config, mock=True, pi_factory=lambda: mock_pi, register_signals=False
            )
            self.assertTrue(ctrl.is_at_pose("PARK"))
            ctrl.safe_park_and_shutdown(timeout_s=1.0)

    def test_startup_shoulder_falls_back_to_shoulder_b_when_shoulder_a_inactive(self) -> None:
        mock_pi = MockPigpio()
        sh_b_cfg = self.config["servos"]["shoulder_b"]
        sh_b_gpio = int(sh_b_cfg["gpio"])
        active_pw_b = angle_to_pulsewidth(45.0, sh_b_cfg)
        mock_pi.set_servo_pulsewidth(sh_b_gpio, active_pw_b)

        ctrl = ActuatorController(
            self.config, mock=True, pi_factory=lambda: mock_pi, register_signals=False
        )
        self.assertAlmostEqual(ctrl.get_state()["angles"]["shoulder"], 45.0, places=1)
        self.assertEqual(mock_pi.get_servo_pulsewidth(sh_b_gpio), active_pw_b)
        ctrl.safe_park_and_shutdown(timeout_s=2.0)

    def test_step_tick_defers_stepper_without_blocking_when_wave_busy(self) -> None:
        import types
        from unittest.mock import patch

        class WaveMockPigpio(MockPigpio):
            def __init__(self) -> None:
                super().__init__()
                self.busy = False
                self.next_wid = 1
                self.sent_waves: list[int] = []
                self.deleted_waves: list[int] = []

            def wave_add_generic(self, pulses: list) -> int:
                return len(pulses)

            def wave_create(self) -> int:
                wid = self.next_wid
                self.next_wid += 1
                return wid

            def wave_send_once(self, wid: int) -> int:
                self.sent_waves.append(wid)
                self.busy = True
                return 0

            def wave_tx_busy(self) -> int:
                return 1 if self.busy else 0

            def wave_delete(self, wid: int) -> int:
                self.deleted_waves.append(wid)
                return 0

            def wave_tx_stop(self) -> int:
                self.busy = False
                return 0

            def wave_clear(self) -> int:
                return 0

        fake_pigpio = types.SimpleNamespace(
            OUTPUT=1,
            pulse=lambda on, off, delay: (on, off, delay),
        )
        wave_pi = WaveMockPigpio()

        with patch("rpi_client.actuators.pigpio", fake_pigpio):
            ctrl = ActuatorController(
                self.config, mock=False, pi_factory=lambda: wave_pi, register_signals=False
            )
            # Stop background thread so we control step_tick deterministically
            ctrl._stop_event.set()
            ctrl._thread.join(timeout=1.0)

            ctrl.set_targets({"base": 45.0, "elbow": 30.0}, from_host=True)
            # First tick(s) until a wave is emitted
            for _ in range(10):
                ctrl.step_tick(0.02)
                if wave_pi.sent_waves:
                    break
            self.assertEqual(len(wave_pi.sent_waves), 1)
            steps_after_first_wave = ctrl._current_steps
            elbow_before_busy = ctrl._current_angles["elbow"]

            # While wave is busy, step_tick must not sleep, must not plan/advance steps, and must still move servos
            with patch("rpi_client.actuators.time.sleep") as mock_sleep:
                ctrl.step_tick(0.02)
                mock_sleep.assert_not_called()

            self.assertEqual(ctrl._current_steps, steps_after_first_wave)
            self.assertEqual(len(wave_pi.sent_waves), 1)
            self.assertEqual(wave_pi.deleted_waves, [])
            self.assertGreater(ctrl._current_angles["elbow"], elbow_before_busy)

            # Once wave finishes, next step_tick deletes finished wave and emits the next one
            wave_pi.busy = False
            ctrl.step_tick(0.02)
            self.assertEqual(wave_pi.deleted_waves, [1])
            self.assertGreater(ctrl._current_steps, steps_after_first_wave)
            self.assertEqual(len(wave_pi.sent_waves), 2)

            ctrl.safe_park_and_shutdown(timeout_s=0.1)


if __name__ == "__main__":
    unittest.main()
