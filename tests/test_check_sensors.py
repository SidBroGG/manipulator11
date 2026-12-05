"""Unit tests for the camera and VL53L0X rangefinder check script."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.check_sensors import check_camera_local, check_rangefinder_local, main

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


class TestCheckSensors(unittest.TestCase):
    def setUp(self) -> None:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            self.config = json.load(f)

    def test_check_rangefinder_local_mock(self) -> None:
        report = check_rangefinder_local(self.config, samples=5, interval_s=0.0, mock=True)
        self.assertTrue(report.ok)
        self.assertEqual(len(report.samples), 5)
        self.assertGreater(report.avg_mm, 0.0)
        self.assertGreater(report.rate_hz, 0.0)

    def test_check_camera_local_mock_and_save_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "frame.jpg"
            report = check_camera_local(self.config, frames=3, mock=True, save_frame_path=out_path)
            self.assertTrue(report.ok)
            self.assertEqual(report.frames_captured, 3)
            self.assertGreater(report.avg_bytes, 0.0)
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 0)

    def test_main_mock_returns_zero(self) -> None:
        with patch("sys.stdout", new_callable=io.StringIO):
            rc = main(["--config", str(CONFIG_PATH), "--mock", "--samples", "3", "--frames", "2", "--interval", "0"])
        self.assertEqual(rc, 0)

    def test_main_returns_nonzero_when_sensor_fails(self) -> None:
        with (
            patch("scripts.check_sensors.Rangefinder", side_effect=RuntimeError("No I2C device")),
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            rc = main(["--config", str(CONFIG_PATH), "--only-rangefinder", "--samples", "2", "--interval", "0"])
        self.assertEqual(rc, 1)

    def test_main_only_camera_succeeds_when_rangefinder_broken(self) -> None:
        with (
            patch("scripts.check_sensors.Rangefinder", side_effect=RuntimeError("No I2C device")),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            rc = main(
                ["--config", str(CONFIG_PATH), "--mock", "--only-camera", "--frames", "2"]
            )
        self.assertEqual(rc, 0)
        self.assertIn("[OV5647 Camera]       : OK", stdout.getvalue())

    def test_main_checks_camera_even_if_rangefinder_fails(self) -> None:
        with (
            patch("scripts.check_sensors.Rangefinder", side_effect=RuntimeError("No I2C device")),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            rc = main(["--config", str(CONFIG_PATH), "--samples", "2", "--frames", "2", "--interval", "0"])
        self.assertEqual(rc, 1)
        out = stdout.getvalue()
        self.assertIn("[VL53L0X Rangefinder] : FAIL", out)
        # In non-mock mode CameraStreamer may also fail on Windows, so verify camera check actually ran
        self.assertIn("[OV5647 Camera]", out)


if __name__ == "__main__":
    unittest.main()
