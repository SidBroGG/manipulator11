"""Unit tests for the camera and VL53L0X rangefinder check script."""

import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from rpi_client.sensors import CameraStreamer
from scripts.check_sensors import (
    CameraReport,
    RangefinderReport,
    check_camera_local,
    check_rangefinder_local,
    live_local,
    live_remote,
    main,
)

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

    def test_camera_streamer_sets_framerate_via_controls(self) -> None:
        """Picamera2.create_video_configuration on Bookworm/older releases lacks an fps kwarg."""
        captured_kwargs = {}

        class FakePicamera2:
            def create_video_configuration(self, *, main=None, buffer_count=None, controls=None):
                captured_kwargs["main"] = main
                captured_kwargs["buffer_count"] = buffer_count
                captured_kwargs["controls"] = controls
                return {"main": main, "buffer_count": buffer_count, "controls": controls}

            def configure(self, cfg):
                captured_kwargs["configured"] = cfg

            def start(self):
                captured_kwargs["started"] = True

            def stop(self):
                pass

            def close(self):
                pass

        fake_mod = types.ModuleType("picamera2")
        fake_mod.Picamera2 = FakePicamera2

        with patch.dict(sys.modules, {"picamera2": fake_mod}):
            cam = CameraStreamer(self.config, mock=False)
            cam.close()

        self.assertTrue(captured_kwargs.get("started"))
        self.assertEqual(
            captured_kwargs["controls"],
            {"FrameRate": int(self.config["network"]["video_fps"])},
        )

    @staticmethod
    def _make_fake_cv2():
        import numpy as np

        calls = {"imshow": 0, "putText": 0, "destroyed": False}

        class FakeCV2:
            IMREAD_COLOR = 1
            MARKER_CROSS = 0
            LINE_AA = 16
            FONT_HERSHEY_SIMPLEX = 0
            WND_PROP_VISIBLE = 1

            @staticmethod
            def imdecode(_arr, _flags):
                return np.zeros((480, 640, 3), dtype=np.uint8)

            @staticmethod
            def drawMarker(*_args, **_kwargs):
                pass

            @staticmethod
            def rectangle(*_args, **_kwargs):
                pass

            @staticmethod
            def addWeighted(*_args, **_kwargs):
                pass

            @staticmethod
            def putText(*_args, **_kwargs):
                calls["putText"] += 1

            @staticmethod
            def imshow(_name, _img):
                calls["imshow"] += 1

            @staticmethod
            def waitKey(_delay):
                return -1

            @staticmethod
            def getWindowProperty(_name, _prop):
                return 1.0

            @staticmethod
            def destroyAllWindows():
                calls["destroyed"] = True

        return FakeCV2(), calls

    def test_live_local_mock_camera_and_rangefinder(self) -> None:
        fake_cv2, calls = self._make_fake_cv2()
        with patch("scripts.check_sensors._try_import_cv2", return_value=fake_cv2):
            rf_report, cam_report = live_local(
                self.config,
                check_rf=True,
                check_cam=True,
                interval_s=0.0,
                mock=True,
                max_frames=3,
            )
        self.assertIsNotNone(rf_report)
        self.assertIsNotNone(cam_report)
        assert rf_report is not None and cam_report is not None
        self.assertTrue(rf_report.ok)
        self.assertTrue(cam_report.ok)
        self.assertEqual(cam_report.frames_captured, 3)
        self.assertGreaterEqual(len(rf_report.samples), 1)
        self.assertEqual(calls["imshow"], 3)
        self.assertGreater(calls["putText"], 0)
        self.assertTrue(calls["destroyed"])

    def test_live_local_only_rangefinder_mock(self) -> None:
        with patch("sys.stdout", new_callable=io.StringIO):
            rf_report, cam_report = live_local(
                self.config,
                check_rf=True,
                check_cam=False,
                interval_s=0.0,
                mock=True,
                max_frames=3,
            )
        self.assertIsNotNone(rf_report)
        self.assertIsNone(cam_report)
        assert rf_report is not None
        self.assertTrue(rf_report.ok)
        self.assertEqual(len(rf_report.samples), 3)

    def test_live_remote_streams_camera_and_rangefinder_simultaneously(self) -> None:
        import zmq

        cam = CameraStreamer(self.config, mock=True)
        sample_jpeg = cam.capture_jpeg()
        cam.close()

        class FakeSocket:
            def __init__(self, sock_type: int) -> None:
                self.sock_type = sock_type
                self.RCVTIMEO = 0
                self.SNDTIMEO = 0
                self.LINGER = 0

            def setsockopt(self, *_args, **_kwargs) -> None:
                pass

            def connect(self, *_args, **_kwargs) -> None:
                pass

            def send_json(self, _payload) -> None:
                pass

            def recv_json(self):
                return {"ok": True, "distance_mm": 123.4}

            def recv(self) -> bytes:
                import time

                time.sleep(0.01)
                return sample_jpeg

            def close(self, linger=None) -> None:
                pass

        class FakeContext:
            def socket(self, sock_type: int) -> FakeSocket:
                return FakeSocket(sock_type)

            def term(self) -> None:
                pass

        fake_cv2, calls = self._make_fake_cv2()
        with (
            patch.object(zmq, "Context", return_value=FakeContext()),
            patch("scripts.check_sensors._try_import_cv2", return_value=fake_cv2),
        ):
            rf_report, cam_report = live_remote(
                self.config,
                check_rf=True,
                check_cam=True,
                interval_s=0.005,
                max_frames=3,
            )

        self.assertIsNotNone(rf_report)
        self.assertIsNotNone(cam_report)
        assert rf_report is not None and cam_report is not None
        self.assertTrue(cam_report.ok)
        self.assertEqual(cam_report.frames_captured, 3)
        self.assertEqual(calls["imshow"], 3)
        self.assertTrue(rf_report.ok)
        self.assertIn(123.4, rf_report.samples)

    def test_main_live_dispatches_to_live_remote(self) -> None:
        fake_rf = RangefinderReport(ok=True, samples=[100.0], min_mm=100.0, max_mm=100.0, avg_mm=100.0, rate_hz=10.0)
        fake_cam = CameraReport(ok=True, frames_captured=5, avg_bytes=1024.0, fps=30.0, is_jpeg=True)
        with (
            patch("scripts.check_sensors.live_remote", return_value=(fake_rf, fake_cam)) as mock_live,
            patch("sys.stdout", new_callable=io.StringIO),
        ):
            rc = main(["--config", str(CONFIG_PATH), "--remote", "--live"])
        self.assertEqual(rc, 0)
        mock_live.assert_called_once()

    def test_camera_streamer_uses_mjpeg_encoder_when_available(self) -> None:
        """CameraStreamer uses picamera2 MJPEGEncoder + YUV420 when encoders package is available."""
        state: dict = {}

        class FakePicamera2:
            def create_video_configuration(self, *, main=None, buffer_count=None, controls=None):
                state["main"] = main
                state["controls"] = controls
                return {"main": main}

            def configure(self, cfg):
                state["configured"] = cfg

            def start_recording(self, encoder, output, quality=None):
                state["encoder"] = encoder
                state["output"] = output
                state["quality"] = quality
                output.write(b"\xff\xd8\xff\xd9")

            def stop_recording(self):
                state["stopped"] = True

            def close(self):
                state["closed"] = True

        class FakeQuality:
            LOW = 1
            MEDIUM = 2
            HIGH = 3

        class FakeMJPEGEncoder:
            pass

        class FakeJpegEncoder:
            def __init__(self, num_threads=4):
                self.num_threads = num_threads

        class FakeFileOutput:
            def __init__(self, target):
                self.target = target

            def write(self, buf):
                return self.target.write(buf)

        fake_picam = types.ModuleType("picamera2")
        fake_picam.Picamera2 = FakePicamera2
        fake_encoders = types.ModuleType("picamera2.encoders")
        fake_encoders.MJPEGEncoder = FakeMJPEGEncoder
        fake_encoders.JpegEncoder = FakeJpegEncoder
        fake_encoders.Quality = FakeQuality
        fake_outputs = types.ModuleType("picamera2.outputs")
        fake_outputs.FileOutput = FakeFileOutput

        with patch.dict(
            sys.modules,
            {
                "picamera2": fake_picam,
                "picamera2.encoders": fake_encoders,
                "picamera2.outputs": fake_outputs,
            },
        ):
            cam = CameraStreamer(self.config, mock=False)
            frame = cam.capture_jpeg()
            cam.close()

        self.assertEqual(state["main"]["format"], "YUV420")
        self.assertIsInstance(state["encoder"], FakeMJPEGEncoder)
        self.assertEqual(frame, b"\xff\xd8\xff\xd9")
        self.assertTrue(state.get("stopped"))
        self.assertTrue(state.get("closed"))


if __name__ == "__main__":
    unittest.main()
