"""Sensor drivers for VL53L0X (I2C High-Speed + median filter) and OV5647 (picamera2)."""

from __future__ import annotations

import io
import logging
import statistics
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


class Rangefinder:
    """VL53L0X laser rangefinder wrapper with High-Speed timing budget and median filter."""

    def __init__(self, config: Dict[str, Any], mock: bool = False) -> None:
        self.mock = mock
        sensors_cfg = config.get("sensors", {})
        self.timing_budget_us = max(20000, int(sensors_cfg.get("vl53l0x_timing_budget_us", 20000)))
        window_size = max(1, int(sensors_cfg.get("vl53l0x_median_window", 5)))
        self._window: Deque[float] = deque(maxlen=window_size)
        self._outlier_streak: int = 0
        self._outlier_reset_count: int = min(3, window_size)
        self._mock_distance_mm = 150.0
        self._sensor = None

        if not mock:
            try:
                import board  # type: ignore
                import busio  # type: ignore
                import adafruit_vl53l0x  # type: ignore

                i2c = busio.I2C(board.SCL, board.SDA)
                self._sensor = adafruit_vl53l0x.VL53L0X(i2c)
                self._sensor.measurement_timing_budget = self.timing_budget_us
                self._sensor.start_continuous()
            except Exception as exc:
                raise RuntimeError(f"Failed to initialize VL53L0X on I2C: {exc}") from exc

    def set_mock_distance_mm(self, distance_mm: float) -> None:
        self._mock_distance_mm = float(distance_mm)

    def read_mm(self) -> float:
        """Read raw distance in mm and return median-filtered value, resetting stale buffer on outlier streaks."""
        if self.mock or self._sensor is None:
            raw = self._mock_distance_mm
        else:
            raw = float(self._sensor.range)
        if raw < 8000.0:
            self._outlier_streak = 0
            self._window.append(raw)
        else:
            self._outlier_streak += 1
            if self._outlier_streak >= self._outlier_reset_count:
                self._window.clear()
        if not self._window:
            return float(raw)
        return float(statistics.median(self._window))

    def close(self) -> None:
        if self._sensor is not None:
            try:
                self._sensor.stop_continuous()
            except Exception:
                pass


class _JpegStreamOutput(io.BufferedIOBase):
    """Thread-safe in-memory sink for picamera2 FileOutput that keeps the latest JPEG frame."""

    def __init__(self) -> None:
        super().__init__()
        self._cond = threading.Condition()
        self._frame: Optional[bytes] = None
        self._seq: int = 0
        self._last_read_seq: int = 0

    def writable(self) -> bool:
        return True

    def write(self, buf: Any) -> int:
        data = bytes(buf)
        if data:
            with self._cond:
                self._frame = data
                self._seq += 1
                self._cond.notify_all()
        return len(buf)

    def read_frame(self, timeout: float = 2.0) -> bytes:
        with self._cond:
            target_seq = self._last_read_seq
            if self._seq == target_seq:
                self._cond.wait(timeout=timeout)
            if self._frame is None:
                raise RuntimeError("Timed out waiting for camera frame")
            self._last_read_seq = self._seq
            return self._frame


class CameraStreamer:
    """OV5647 MIPI CSI camera wrapper using picamera2 hardware MJPEG encoder at 640x480 @ 30 FPS."""

    def __init__(self, config: Dict[str, Any], mock: bool = False) -> None:
        self.mock = mock
        net_cfg = config.get("network", {})
        self.width = int(net_cfg.get("video_width", 640))
        self.height = int(net_cfg.get("video_height", 480))
        self.fps = int(net_cfg.get("video_fps", 30))
        self.jpeg_quality = int(net_cfg.get("jpeg_quality", 80))
        self._picam2 = None
        self._stream_output: Optional[_JpegStreamOutput] = None
        self._cv2 = None

        try:
            import cv2  # type: ignore
            self._cv2 = cv2
        except ImportError:
            self._cv2 = None

        if not mock:
            try:
                from picamera2 import Picamera2  # type: ignore

                self._picam2 = Picamera2()
                try:
                    from picamera2.encoders import JpegEncoder, MJPEGEncoder, Quality  # type: ignore
                    from picamera2.outputs import FileOutput  # type: ignore
                    has_encoders = hasattr(self._picam2, "start_recording")
                except ImportError:
                    has_encoders = False

                if has_encoders:
                    video_cfg = self._picam2.create_video_configuration(
                        main={"size": (self.width, self.height), "format": "YUV420"},
                        buffer_count=4,
                        controls={"FrameRate": self.fps},
                    )
                    self._picam2.configure(video_cfg)
                    self._stream_output = _JpegStreamOutput()

                    if self.jpeg_quality >= 85:
                        quality = Quality.HIGH
                    elif self.jpeg_quality >= 60:
                        quality = Quality.MEDIUM
                    else:
                        quality = Quality.LOW

                    try:
                        encoder = MJPEGEncoder()
                        self._picam2.start_recording(encoder, FileOutput(self._stream_output), quality=quality)
                    except Exception as enc_exc:
                        logger.warning("MJPEGEncoder unavailable (%s); falling back to JpegEncoder", enc_exc)
                        encoder = JpegEncoder(num_threads=1)
                        self._picam2.start_recording(encoder, FileOutput(self._stream_output), quality=quality)
                else:
                    video_cfg = self._picam2.create_video_configuration(
                        main={"size": (self.width, self.height), "format": "RGB888"},
                        buffer_count=4,
                        controls={"FrameRate": self.fps},
                    )
                    self._picam2.configure(video_cfg)
                    self._picam2.start()
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize picamera2 (install via 'sudo apt install python3-picamera2'): {exc}"
                ) from exc

    def capture_jpeg(self) -> bytes:
        """Return the latest 640x480 JPEG-encoded frame for low-latency ZMQ transport."""
        if not self.mock and self._stream_output is not None:
            return self._stream_output.read_frame(timeout=2.0)

        if self.mock or self._picam2 is None:
            frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            if self._cv2 is not None:
                ts = f"MOCK OV5647 {time.strftime('%H:%M:%S')}"
                self._cv2.putText(frame, ts, (20, 40), self._cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                self._cv2.circle(frame, (self.width // 2 + 40, self.height // 2), 25, (0, 0, 255), -1)
        else:
            # Picamera2's RGB888 format stores pixels in BGR byte order, matching OpenCV.
            frame = self._picam2.capture_array("main")

        if self._cv2 is not None:
            ok, buf = self._cv2.imencode(".jpg", frame, [int(self._cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if ok:
                return buf.tobytes()
        return frame.tobytes()

    def close(self) -> None:
        if self._picam2 is not None:
            if self._stream_output is not None and hasattr(self._picam2, "stop_recording"):
                try:
                    self._picam2.stop_recording()
                except Exception:
                    pass
            elif hasattr(self._picam2, "stop"):
                try:
                    self._picam2.stop()
                except Exception:
                    pass
            try:
                self._picam2.close()
            except Exception:
                pass
