"""Unit tests for smooth servo calibration utility."""

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from rpi_client.actuators import MockPigpio, angle_to_pulsewidth, pulsewidth_to_angle
from scripts.calibrate_servos import (
    _build_degree_targets,
    _build_servo_targets,
    _parse_degree_command,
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

    def test_smooth_move_servos_realtime_deadline_pacing(self) -> None:
        pi = RecordingMockPigpio()
        servos = self.config["servos"]
        gpio = int(servos["elbow"]["gpio"])
        current_us = {"elbow": 1000}

        now = [100.0]
        sleeps: list[float] = []

        def fake_monotonic() -> float:
            return now[0]

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            now[0] += dt

        def fake_set_pw(pin: int, pw: int) -> int:
            # Simulate 2ms pigpiod IPC overhead per call
            now[0] += 0.002
            return RecordingMockPigpio.set_servo_pulsewidth(pi, pin, pw)

        with (
            patch("scripts.calibrate_servos.time.monotonic", side_effect=fake_monotonic),
            patch("scripts.calibrate_servos.time.sleep", side_effect=fake_sleep),
            patch.object(pi, "set_servo_pulsewidth", side_effect=fake_set_pw),
        ):
            smooth_move_servos(
                pi,
                servos,
                current_us,
                {"elbow": 1200},
                control_hz=100.0,
                speed_us_s=400.0,
                step_delay=0.01,
            )

        self.assertEqual(current_us["elbow"], 1200)
        writes = pi.history[gpio]
        self.assertGreater(len(writes), 15)
        self.assertEqual(writes[-1], 1200)
        self.assertTrue(all(b >= a for a, b in zip(writes, writes[1:])))
        # Sleep durations must never exceed step_delay and must compensate for 2ms IPC overhead
        self.assertTrue(all(0.0 < s <= 0.010001 for s in sleeps))
        self.assertTrue(any(s < 0.009 for s in sleeps))

    def test_build_servo_targets_clamps_to_bounds_and_syncs_opposite(self) -> None:
        servos = self.config["servos"]
        current_us = {"shoulder_a": 2000, "shoulder_b": 1000}
        targets = _build_servo_targets("shoulder_a", 1800, servos, current_us, shoulder_sync=True)
        # Proportional scaling: -200 * (930 / 2000) * (-1) = +93
        self.assertEqual(targets, {"shoulder_a": 1800, "shoulder_b": 1093})

        targets_off = _build_servo_targets("shoulder_a", 1800, servos, current_us, shoulder_sync=False)
        self.assertEqual(targets_off, {"shoulder_a": 1800})

        # Same inverted flag -> positive sign
        same_inv_servos = {
            "shoulder_a": {"us_min": 500, "us_max": 2500, "angle_min": 0.0, "angle_max": 90.0, "inverted": False},
            "shoulder_b": {"us_min": 500, "us_max": 1500, "angle_min": 0.0, "angle_max": 90.0, "inverted": False},
        }
        self.assertEqual(
            _build_servo_targets("shoulder_a", 1800, same_inv_servos, current_us, shoulder_sync=True),
            {"shoulder_a": 1800, "shoulder_b": 900},
        )

        # Zero-span protection (no ZeroDivisionError)
        zero_span_servos = {
            "shoulder_a": {"us_min": 1500, "us_max": 1500, "angle_min": 0.0, "angle_max": 0.0, "inverted": True},
            "shoulder_b": {"us_min": 500, "us_max": 1430, "angle_min": 0.0, "angle_max": 90.0, "inverted": False},
        }
        self.assertEqual(
            _build_servo_targets("shoulder_a", 1800, zero_span_servos, current_us, shoulder_sync=True),
            {"shoulder_a": 1800, "shoulder_b": 1200},
        )

        self.assertEqual(
            _build_servo_targets("elbow", 300, servos, {"elbow": 1500}, shoulder_sync=True),
            {"elbow": 500},
        )
        self.assertEqual(
            _build_servo_targets("elbow", 3000, servos, {"elbow": 1500}, shoulder_sync=True),
            {"elbow": 2500},
        )

    def test_calibrate_interactive_mock_parks_smoothly_before_release(self) -> None:
        commands = iter(["-100", "1500", "speed 200", "-50", "quit"])
        mock_pi = RecordingMockPigpio()
        park_us = park_targets_us(self.config["servos"], self.config["poses"]["PARK"])
        gpio_a = int(self.config["servos"]["shoulder_a"]["gpio"])
        gpio_b = int(self.config["servos"]["shoulder_b"]["gpio"])

        with (
            patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
            patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            calibrate(str(CONFIG_PATH), mock=True, speed_us_s=400.0)

        writes_a = mock_pi.history[gpio_a]
        writes_b = mock_pi.history[gpio_b]
        # Starts at PARK, ends with PARK followed by 0 (PWM release)
        self.assertEqual(writes_a[0], park_us["shoulder_a"])
        self.assertEqual(writes_a[-1], 0)
        self.assertEqual(writes_a[-2], park_us["shoulder_a"])
        self.assertEqual(writes_b[0], park_us["shoulder_b"])
        self.assertEqual(writes_b[-1], 0)
        self.assertEqual(writes_b[-2], park_us["shoulder_b"])
        # Ensure multiple intermediate steps occurred when returning to PARK
        self.assertGreater(len(writes_a), 20)
        self.assertGreater(len(writes_b), 20)

    def test_set_min_max_updates_bounds_with_sync_and_inversion(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = Path(tmpdir) / "config.json"
            tmp_cfg.write_text(json.dumps(self.config), encoding="utf-8")

            # shoulder_a starts at PARK (2500us, inverted=True -> angle_min=0).
            # Move -200 (shoulder_a=2300, shoulder_b=593), set_max (updates shoulder_a.us_max and shoulder_b.us_min),
            # move -500 (shoulder_a=1800, shoulder_b=826), set_min (updates shoulder_a.us_min and shoulder_b.us_max), save, quit.
            commands = iter(["-200", "set_max", "-500", "set_min", "save", "quit"])
            mock_pi = RecordingMockPigpio()
            park_us = park_targets_us(self.config["servos"], self.config["poses"]["PARK"])

            with (
                patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
                patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
                patch("sys.stdout", new_callable=io.StringIO),
            ):
                calibrate(str(tmp_cfg), mock=True, speed_us_s=400.0)

            saved = json.loads(tmp_cfg.read_text(encoding="utf-8"))
            # set_max updates active (shoulder_a).us_max and opposite-inverted pair (shoulder_b).us_min
            # set_min updates active (shoulder_a).us_min and opposite-inverted pair (shoulder_b).us_max
            self.assertEqual(saved["servos"]["shoulder_a"]["us_max"], park_us["shoulder_a"] - 200)
            self.assertEqual(saved["servos"]["shoulder_a"]["us_min"], park_us["shoulder_a"] - 700)
            # Proportional scaling: first move -200 -> round(500 + 200 * 930 / 2000) = 593
            # After set_max: span_a=1800, span_b=837 -> second move -500 -> round(593 + 500 * 837 / 1800) = 826
            expected_b_min = round(park_us["shoulder_b"] + 200 * (930 / 2000))
            expected_b_max = round(expected_b_min + 500 * ((1430 - expected_b_min) / 1800))
            self.assertEqual(saved["servos"]["shoulder_b"]["us_min"], expected_b_min)
            self.assertEqual(saved["servos"]["shoulder_b"]["us_max"], expected_b_max)

    def test_calibrate_raises_when_config_missing(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            missing_cfg = Path(tmpdir) / "nested" / "config.json"
            self.assertFalse(missing_cfg.exists())
            with self.assertRaises(FileNotFoundError):
                calibrate(str(missing_cfg), mock=True, speed_us_s=400.0)

    def test_set_park_updates_park_pose_and_persists_on_save(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = Path(tmpdir) / "config.json"
            tmp_cfg.write_text(json.dumps(self.config), encoding="utf-8")

            # Move shoulder_a to 1700us and set_park, then switch to elbow, move to 1600us, set_park, save, quit
            commands = iter(["1700", "set_park", "elbow", "1600", "set_park", "save", "quit"])
            mock_pi = RecordingMockPigpio()

            with (
                patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
                patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
                patch("sys.stdout", new_callable=io.StringIO),
            ):
                calibrate(str(tmp_cfg), mock=True, speed_us_s=400.0)

            saved = json.loads(tmp_cfg.read_text(encoding="utf-8"))
            expected_shoulder = pulsewidth_to_angle(1700, self.config["servos"]["shoulder_a"])
            expected_elbow = pulsewidth_to_angle(1600, self.config["servos"]["elbow"])
            self.assertEqual(saved["poses"]["PARK"]["shoulder"], expected_shoulder)
            self.assertEqual(saved["poses"]["PARK"]["elbow"], expected_elbow)

            # Verify quit parked elbow at the updated PARK pulsewidth before releasing PWM
            gpio_elbow = int(self.config["servos"]["elbow"]["gpio"])
            elbow_writes = mock_pi.history[gpio_elbow]
            self.assertEqual(elbow_writes[-1], 0)
            self.assertEqual(
                elbow_writes[-2],
                angle_to_pulsewidth(expected_elbow, self.config["servos"]["elbow"]),
            )

    def test_shoulder_a_and_b_hold_pwm_on_startup_and_during_motion(self) -> None:
        commands = iter(["-100", "quit"])
        mock_pi = RecordingMockPigpio()
        park_us = park_targets_us(self.config["servos"], self.config["poses"]["PARK"])
        gpio_a = int(self.config["servos"]["shoulder_a"]["gpio"])
        gpio_b = int(self.config["servos"]["shoulder_b"]["gpio"])

        with (
            patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
            patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            calibrate(str(CONFIG_PATH), mock=True, speed_us_s=400.0)

        writes_a = mock_pi.history[gpio_a]
        writes_b = mock_pi.history[gpio_b]
        # On startup: both shoulder_a and shoulder_b hold PARK; move -100 on a -> +100 on b; ends at 0 on shutdown
        self.assertEqual(writes_a[0], park_us["shoulder_a"])
        self.assertEqual(writes_b[0], park_us["shoulder_b"])
        self.assertIn(park_us["shoulder_a"] - 100, writes_a)
        self.assertIn(park_us["shoulder_b"] + 46, writes_b)
        self.assertNotIn(0, writes_a[:-1])
        self.assertNotIn(0, writes_b[:-1])
        self.assertEqual(writes_a[-1], 0)
        self.assertEqual(writes_b[-1], 0)

    def test_parse_degree_command(self) -> None:
        self.assertEqual(_parse_degree_command("deg 45"), (False, 45.0))
        self.assertEqual(_parse_degree_command("45deg"), (False, 45.0))
        self.assertEqual(_parse_degree_command("36.4 deg"), (False, 36.4))
        self.assertEqual(_parse_degree_command("30d"), (False, 30.0))
        self.assertEqual(_parse_degree_command("deg +10"), (True, 10.0))
        self.assertEqual(_parse_degree_command("-5.5deg"), (True, -5.5))
        self.assertEqual(_parse_degree_command("+2.5d"), (True, 2.5))

        self.assertIsNone(_parse_degree_command("deg"))
        self.assertIsNone(_parse_degree_command("mid"))
        self.assertIsNone(_parse_degree_command("1500"))
        self.assertIsNone(_parse_degree_command("deg nan"))
        self.assertIsNone(_parse_degree_command("infdeg"))

    def test_build_degree_targets_syncs_shoulder_a_and_b(self) -> None:
        servos = self.config["servos"]
        targets = _build_degree_targets("shoulder_a", 45.0, servos, shoulder_sync=True)
        self.assertEqual(set(targets.keys()), {"shoulder_a", "shoulder_b"})
        self.assertEqual(targets["shoulder_a"], angle_to_pulsewidth(45.0, servos["shoulder_a"]))
        self.assertEqual(targets["shoulder_b"], angle_to_pulsewidth(45.0, servos["shoulder_b"]))

        targets_unsync = _build_degree_targets("shoulder_a", 45.0, servos, shoulder_sync=False)
        self.assertEqual(list(targets_unsync.keys()), ["shoulder_a"])

    def test_calibrate_interactive_degree_commands(self) -> None:
        commands = iter(["elbow", "deg 45", "+15deg", "shoulder", "30d", "quit"])
        mock_pi = RecordingMockPigpio()
        servos = self.config["servos"]
        gpio_elbow = int(servos["elbow"]["gpio"])
        gpio_a = int(servos["shoulder_a"]["gpio"])
        gpio_b = int(servos["shoulder_b"]["gpio"])

        with (
            patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
            patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            calibrate(str(CONFIG_PATH), mock=True, speed_us_s=400.0)

        self.assertIn(angle_to_pulsewidth(45.0, servos["elbow"]), mock_pi.history[gpio_elbow])
        self.assertIn(angle_to_pulsewidth(60.0, servos["elbow"]), mock_pi.history[gpio_elbow])
        self.assertIn(angle_to_pulsewidth(30.0, servos["shoulder_a"]), mock_pi.history[gpio_a])
        self.assertIn(angle_to_pulsewidth(30.0, servos["shoulder_b"]), mock_pi.history[gpio_b])

    def test_min_max_mid_use_logical_degrees_with_inverted(self) -> None:
        commands = iter(["min", "max", "mid", "quit"])
        mock_pi = RecordingMockPigpio()
        servos = self.config["servos"]
        gpio_a = int(servos["shoulder_a"]["gpio"])
        gpio_b = int(servos["shoulder_b"]["gpio"])

        with (
            patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
            patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            calibrate(str(CONFIG_PATH), mock=True, speed_us_s=400.0)

        # shoulder_a is inverted=True: logical min -> us_max, logical max -> us_min
        self.assertIn(servos["shoulder_a"]["us_max"], mock_pi.history[gpio_a])
        self.assertIn(servos["shoulder_a"]["us_min"], mock_pi.history[gpio_a])
        self.assertIn(servos["shoulder_b"]["us_min"], mock_pi.history[gpio_b])
        self.assertIn(servos["shoulder_b"]["us_max"], mock_pi.history[gpio_b])
        mid_a = angle_to_pulsewidth(
            0.5 * (servos["shoulder_a"]["angle_min"] + servos["shoulder_a"]["angle_max"]),
            servos["shoulder_a"],
        )
        mid_b = angle_to_pulsewidth(
            0.5 * (servos["shoulder_b"]["angle_min"] + servos["shoulder_b"]["angle_max"]),
            servos["shoulder_b"],
        )
        self.assertIn(mid_a, mock_pi.history[gpio_a])
        self.assertIn(mid_b, mock_pi.history[gpio_b])

    def test_save_rejects_invalid_us_min_ge_us_max(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = Path(tmpdir) / "config.json"
            tmp_cfg.write_text(json.dumps(self.config), encoding="utf-8")

            # Move shoulder_a to 2500us (us_max) and set_min -> sets us_min = 2500 == us_max
            commands = iter(["2500", "set_min", "save", "quit"])
            mock_pi = RecordingMockPigpio()
            stdout = io.StringIO()

            with (
                patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
                patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
                patch("sys.stdout", stdout),
            ):
                calibrate(str(tmp_cfg), mock=True, speed_us_s=400.0)

            saved = json.loads(tmp_cfg.read_text(encoding="utf-8"))
            self.assertEqual(saved["servos"]["shoulder_a"]["us_min"], self.config["servos"]["shoulder_a"]["us_min"])
            self.assertIn("Warning: shoulder_a.us_min (2500) >= us_max (2500)", stdout.getvalue())
            self.assertIn("Error: cannot save invalid servo bounds", stdout.getvalue())

    def test_set_min_max_updates_us_min_us_max_directly_when_unsynced(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = Path(tmpdir) / "config.json"
            tmp_cfg.write_text(json.dumps(self.config), encoding="utf-8")

            commands = iter(["sync off", "800", "set_min", "1700", "set_max", "save", "quit"])
            mock_pi = RecordingMockPigpio()

            with (
                patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
                patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
                patch("sys.stdout", new_callable=io.StringIO),
            ):
                calibrate(str(tmp_cfg), mock=True, speed_us_s=400.0)

            saved = json.loads(tmp_cfg.read_text(encoding="utf-8"))
            self.assertEqual(saved["servos"]["shoulder_a"]["us_min"], 800)
            self.assertEqual(saved["servos"]["shoulder_a"]["us_max"], 1700)

    def test_sync_on_off_and_shoulder_status_messages(self) -> None:
        commands = iter(["sync off", "shoulder_b", "shoulder", "sync on", "sync", "shoulder_a", "quit"])
        mock_pi = RecordingMockPigpio()
        stdout = io.StringIO()

        with (
            patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
            patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
            patch("sys.stdout", stdout),
        ):
            calibrate(str(CONFIG_PATH), mock=True, speed_us_s=400.0)

        out = stdout.getvalue()
        self.assertIn("Shoulder A/B inverse sync: OFF", out)
        self.assertIn("Selected shoulder_b; Shoulder A/B inverse sync: OFF", out)
        self.assertIn("Selected shoulder_a; Shoulder A/B inverse sync: ON", out)
        self.assertIn("Shoulder A/B inverse sync: ON", out)
        self.assertIn("Selected shoulder_a; Shoulder A/B inverse sync: OFF", out)

    def test_startup_preserves_active_pwm_and_parks_only_inactive_with_pigpio_error(self) -> None:
        import types

        class FakePigpioError(Exception):
            pass

        class RaisingMockPigpio(RecordingMockPigpio):
            def get_servo_pulsewidth(self, gpio: int) -> int:
                if gpio not in self.pulsewidths:
                    raise FakePigpioError("GPIO not in use")
                return super().get_servo_pulsewidth(gpio)

        fake_pigpio = types.SimpleNamespace(error=FakePigpioError)
        mock_pi = RaisingMockPigpio()
        gpio_elbow = int(self.config["servos"]["elbow"]["gpio"])
        gpio_a = int(self.config["servos"]["shoulder_a"]["gpio"])
        # Pre-activate elbow at 1800us; leave others inactive
        mock_pi.pulsewidths[gpio_elbow] = 1800

        commands = iter(["quit"])
        with (
            patch("scripts.calibrate_servos.pigpio", fake_pigpio),
            patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
            patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            calibrate(str(CONFIG_PATH), mock=True, speed_us_s=400.0)

        # Inactive channel (shoulder_a) was parked on startup
        park_a = park_targets_us(self.config["servos"], self.config["poses"]["PARK"])["shoulder_a"]
        self.assertEqual(mock_pi.history[gpio_a][0], park_a)
        # Active channel (elbow) was NOT written to PARK on startup; first write is smooth return from 1800
        self.assertNotEqual(mock_pi.history[gpio_elbow][0], park_targets_us(self.config["servos"], self.config["poses"]["PARK"])["elbow"])
        self.assertGreater(mock_pi.history[gpio_elbow][0], 1700)

    def test_calibrate_uses_safety_control_hz(self) -> None:
        commands = iter(["-100", "quit"])
        mock_pi = RecordingMockPigpio()
        captured_hz: list[float] = []

        orig_smooth = smooth_move_servos

        def spy_smooth(*args, **kwargs):
            captured_hz.append(kwargs.get("control_hz", 0.0))
            return orig_smooth(*args, **kwargs)

        with (
            patch("scripts.calibrate_servos.MockPigpio", return_value=mock_pi),
            patch("scripts.calibrate_servos.smooth_move_servos", side_effect=spy_smooth),
            patch("builtins.input", side_effect=lambda _prompt="": next(commands)),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            calibrate(str(CONFIG_PATH), mock=True, speed_us_s=400.0)

        self.assertTrue(captured_hz)
        self.assertEqual(captured_hz[0], float(self.config["safety"]["control_hz"]))


if __name__ == "__main__":
    unittest.main()
