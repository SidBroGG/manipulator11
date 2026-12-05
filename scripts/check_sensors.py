"""Diagnostic utility to verify OV5647 camera and VL53L0X laser rangefinder."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpi_client.sensors import CameraStreamer, Rangefinder  # noqa: E402


@dataclass
class RangefinderReport:
    ok: bool
    samples: List[float]
    min_mm: float = 0.0
    max_mm: float = 0.0
    avg_mm: float = 0.0
    rate_hz: float = 0.0
    error: Optional[str] = None


@dataclass
class CameraReport:
    ok: bool
    frames_captured: int = 0
    avg_bytes: float = 0.0
    fps: float = 0.0
    is_jpeg: bool = False
    saved_path: Optional[str] = None
    error: Optional[str] = None


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load JSON configuration from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _is_jpeg_bytes(data: bytes) -> bool:
    return len(data) >= 4 and data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"


def _save_frame(path: str | Path, frame_bytes: bytes) -> str:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(frame_bytes)
    return str(out_path)


def _try_import_cv2() -> Any:
    try:
        import cv2  # type: ignore

        return cv2
    except ImportError:
        return None


def _decode_jpeg(cv2: Any, frame: bytes, width: int = 640, height: int = 480) -> Any:
    if cv2 is None or not frame:
        return None
    import numpy as np

    arr = np.frombuffer(frame, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    expected_raw = width * height * 3
    if len(frame) == expected_raw:
        return arr.reshape((height, width, 3)).copy()
    return None


def _draw_hud(
    cv2: Any,
    img: Any,
    *,
    distance_mm: Optional[float] = None,
    rf_error: Optional[str] = None,
    rf_rate_hz: float = 0.0,
    fps: float = 0.0,
    laser_offset_px: Optional[List[int]] = None,
    show_rf: bool = True,
) -> Any:
    """Overlay real-time rangefinder, FPS, and laser crosshair onto a BGR frame."""
    h, w = img.shape[:2]

    # Laser crosshair at optical center + calibrated offset
    dx, dy = (int(laser_offset_px[0]), int(laser_offset_px[1])) if laser_offset_px and len(laser_offset_px) >= 2 else (0, 0)
    cx, cy = w // 2 + dx, h // 2 + dy
    cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

    # Top-left HUD background box
    box_h = 68 if show_rf else 42
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (340, 8 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    if show_rf:
        if distance_mm is not None:
            dist_text = f"VL53L0X: {distance_mm:6.1f} mm ({rf_rate_hz:.1f} Hz)"
            dist_color = (0, 255, 0)
        elif rf_error:
            dist_text = f"VL53L0X: ERR ({rf_error[:24]})"
            dist_color = (0, 80, 255)
        else:
            dist_text = "VL53L0X: waiting..."
            dist_color = (0, 220, 255)
        cv2.putText(img, dist_text, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, dist_color, 2, cv2.LINE_AA)
        fps_y = 62
    else:
        fps_y = 34

    cv2.putText(img, f"Camera : {w}x{h} @ {fps:.1f} FPS", (16, fps_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "q/Esc: quit | s: save frame", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def _window_closed(cv2: Any, window_name: str) -> bool:
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except Exception:
        return False


def _show_frame(cv2: Any, window_name: str, frame: bytes) -> bool:
    """Decode JPEG bytes and display in an OpenCV window. Returns False if user pressed 'q'."""
    img = _decode_jpeg(cv2, frame)
    if img is not None:
        cv2.imshow(window_name, img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or _window_closed(cv2, window_name):
            return False
    return True


def _build_camera_report(
    sizes: List[int],
    last_frame: bytes,
    elapsed_s: float,
    save_frame_path: Optional[str | Path],
) -> CameraReport:
    saved = _save_frame(save_frame_path, last_frame) if (save_frame_path and last_frame) else None
    return CameraReport(
        ok=len(sizes) > 0,
        frames_captured=len(sizes),
        avg_bytes=round(statistics.mean(sizes), 1) if sizes else 0.0,
        fps=round(len(sizes) / max(1e-6, elapsed_s), 1) if sizes else 0.0,
        is_jpeg=_is_jpeg_bytes(last_frame),
        saved_path=saved,
    )


def check_rangefinder_local(
    config: Dict[str, Any],
    samples: int = 10,
    interval_s: float = 0.05,
    mock: bool = False,
) -> RangefinderReport:
    """Initialize VL53L0X locally and collect distance samples."""
    try:
        rf = Rangefinder(config, mock=mock)
    except Exception as exc:
        return RangefinderReport(ok=False, samples=[], error=str(exc))

    readings: List[float] = []
    t_start = time.monotonic()
    try:
        for i in range(max(1, samples)):
            if mock:
                rf.set_mock_distance_mm(120.0 + (i % 5) * 2.0)
            readings.append(round(rf.read_mm(), 2))
            if interval_s > 0 and i + 1 < samples:
                time.sleep(interval_s)
    except Exception as exc:
        return RangefinderReport(ok=False, samples=readings, error=str(exc))
    finally:
        rf.close()

    elapsed = max(1e-6, time.monotonic() - t_start)
    return RangefinderReport(
        ok=len(readings) > 0,
        samples=readings,
        min_mm=min(readings),
        max_mm=max(readings),
        avg_mm=round(statistics.mean(readings), 2),
        rate_hz=round(len(readings) / elapsed, 1),
    )


def check_camera_local(
    config: Dict[str, Any],
    frames: int = 15,
    mock: bool = False,
    save_frame_path: Optional[str | Path] = None,
    show: bool = False,
) -> CameraReport:
    """Initialize OV5647 camera locally and capture test frames."""
    try:
        cam = CameraStreamer(config, mock=mock)
    except Exception as exc:
        return CameraReport(ok=False, error=str(exc))

    cv2 = _try_import_cv2() if show else None

    sizes: List[int] = []
    last_frame: bytes = b""
    t_start = time.monotonic()
    try:
        for _ in range(max(1, frames)):
            frame = cam.capture_jpeg()
            if not frame:
                raise RuntimeError("Empty frame captured from camera")
            last_frame = frame
            sizes.append(len(frame))
            if not _show_frame(cv2, "Camera Check (press q to quit)", frame):
                break
    except Exception as exc:
        return CameraReport(ok=False, frames_captured=len(sizes), error=str(exc))
    finally:
        cam.close()
        if cv2 is not None:
            cv2.destroyAllWindows()

    return _build_camera_report(sizes, last_frame, time.monotonic() - t_start, save_frame_path)


def check_remote(
    config: Dict[str, Any],
    host: Optional[str] = None,
    check_rf: bool = True,
    check_cam: bool = True,
    samples: int = 10,
    frames: int = 15,
    interval_s: float = 0.05,
    save_frame_path: Optional[str | Path] = None,
    show: bool = False,
) -> tuple[Optional[RangefinderReport], Optional[CameraReport]]:
    """Verify rangefinder and camera via running rpi_client.server over ZeroMQ."""
    import zmq

    net_cfg = config["network"]
    rpi_host = host or net_cfg["rpi_host"]
    cmd_port = int(net_cfg["cmd_port"])
    video_port = int(net_cfg["video_port"])

    ctx = zmq.Context()
    rf_report: Optional[RangefinderReport] = None
    cam_report: Optional[CameraReport] = None

    try:
        if check_rf:
            req = ctx.socket(zmq.REQ)
            req.RCVTIMEO = 2000
            req.SNDTIMEO = 2000
            req.LINGER = 0
            req.connect(f"tcp://{rpi_host}:{cmd_port}")
            readings: List[float] = []
            t_start = time.monotonic()
            try:
                for i in range(max(1, samples)):
                    req.send_json({"cmd": "get_telemetry"})
                    resp = req.recv_json()
                    if not resp.get("ok"):
                        raise RuntimeError(f"Server error: {resp}")
                    if resp.get("distance_mm") is None:
                        raise RuntimeError(resp.get("rangefinder_error") or "Rangefinder unavailable on server")
                    readings.append(float(resp["distance_mm"]))
                    if interval_s > 0 and i + 1 < samples:
                        time.sleep(interval_s)
                elapsed = max(1e-6, time.monotonic() - t_start)
                rf_report = RangefinderReport(
                    ok=len(readings) > 0,
                    samples=readings,
                    min_mm=min(readings),
                    max_mm=max(readings),
                    avg_mm=round(statistics.mean(readings), 2),
                    rate_hz=round(len(readings) / elapsed, 1),
                )
            except Exception as exc:
                rf_report = RangefinderReport(ok=False, samples=readings, error=str(exc))
            finally:
                req.close()

        if check_cam:
            sub = ctx.socket(zmq.SUB)
            sub.setsockopt(zmq.CONFLATE, 1)
            sub.setsockopt(zmq.SUBSCRIBE, b"")
            sub.RCVTIMEO = 3000
            sub.LINGER = 0
            sub.connect(f"tcp://{rpi_host}:{video_port}")

            cv2 = _try_import_cv2() if show else None

            sizes: List[int] = []
            last_frame: bytes = b""
            t_start = time.monotonic()
            try:
                for _ in range(max(1, frames)):
                    frame = sub.recv()
                    if not frame:
                        raise RuntimeError("Empty frame received over ZeroMQ")
                    last_frame = frame
                    sizes.append(len(frame))
                    if not _show_frame(cv2, "Remote Camera Check (press q to quit)", frame):
                        break

                cam_report = _build_camera_report(
                    sizes, last_frame, time.monotonic() - t_start, save_frame_path
                )
            except Exception as exc:
                cam_report = CameraReport(ok=False, frames_captured=len(sizes), error=str(exc))
            finally:
                sub.close()
                if cv2 is not None:
                    cv2.destroyAllWindows()
    finally:
        ctx.term()

    return rf_report, cam_report


def _build_rangefinder_report(
    readings: List[float],
    elapsed_s: float,
    error: Optional[str] = None,
) -> RangefinderReport:
    if error and not readings:
        return RangefinderReport(ok=False, samples=[], error=error)
    return RangefinderReport(
        ok=len(readings) > 0 and error is None,
        samples=readings,
        min_mm=min(readings) if readings else 0.0,
        max_mm=max(readings) if readings else 0.0,
        avg_mm=round(statistics.mean(readings), 2) if readings else 0.0,
        rate_hz=round(len(readings) / max(1e-6, elapsed_s), 1) if readings else 0.0,
        error=error,
    )


class _ResilientReqClient:
    """ZeroMQ REQ client that resets its socket on timeout or state error."""

    def __init__(self, ctx: Any, host: str, port: int, timeout_ms: int = 1500) -> None:
        import zmq

        self._zmq = zmq
        self._ctx = ctx
        self._endpoint = f"tcp://{host}:{port}"
        self._timeout_ms = timeout_ms
        self._sock = self._connect()

    def _connect(self) -> Any:
        sock = self._ctx.socket(self._zmq.REQ)
        sock.RCVTIMEO = self._timeout_ms
        sock.SNDTIMEO = self._timeout_ms
        sock.LINGER = 0
        sock.connect(self._endpoint)
        return sock

    def _reset(self) -> None:
        self._sock.close(linger=0)
        self._sock = self._connect()

    def get_telemetry(self) -> Dict[str, Any]:
        try:
            self._sock.send_json({"cmd": "get_telemetry"})
            return self._sock.recv_json()
        except (self._zmq.Again, self._zmq.ZMQError) as exc:
            self._reset()
            raise RuntimeError(f"Telemetry request failed: {exc}") from exc

    def close(self) -> None:
        self._sock.close(linger=0)


def _handle_live_key(cv2: Any, window_name: str, last_frame: bytes) -> bool:
    """Process OpenCV window events; return False to quit, True to continue."""
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27) or _window_closed(cv2, window_name):
        return False
    if key == ord("s") and last_frame:
        snap_name = f"snapshot_{int(time.time())}.jpg"
        saved = _save_frame(snap_name, last_frame)
        print(f"\nSaved snapshot: {saved}")
    return True


def live_local(
    config: Dict[str, Any],
    check_rf: bool = True,
    check_cam: bool = True,
    interval_s: float = 0.05,
    mock: bool = False,
    save_frame_path: Optional[str | Path] = None,
    max_frames: int = 0,
) -> tuple[Optional[RangefinderReport], Optional[CameraReport]]:
    """Stream local camera and/or rangefinder readings in real time."""
    rf: Optional[Rangefinder] = None
    cam: Optional[CameraStreamer] = None
    cv2 = None

    if check_rf:
        try:
            rf = Rangefinder(config, mock=mock)
        except Exception as exc:
            if not check_cam:
                return RangefinderReport(ok=False, samples=[], error=str(exc)), None
            rf_init_error = str(exc)
        else:
            rf_init_error = None
    else:
        rf_init_error = None

    if check_cam:
        cv2 = _try_import_cv2()
        if cv2 is None:
            if rf is not None:
                rf.close()
            return None, CameraReport(ok=False, error="OpenCV (cv2) is required for --live camera preview")
        try:
            cam = CameraStreamer(config, mock=mock)
        except Exception as exc:
            if rf is not None:
                rf.close()
            return (
                RangefinderReport(ok=False, samples=[], error=rf_init_error) if check_rf else None,
                CameraReport(ok=False, error=str(exc)),
            )

    laser_offset = config.get("sensors", {}).get("laser_offset_px")
    readings: List[float] = []
    sizes: List[int] = []
    last_frame: bytes = b""
    last_dist: Optional[float] = None
    rf_error: Optional[str] = rf_init_error
    rf_rate = 0.0
    t_start = time.monotonic()
    last_rf_t = 0.0
    window_name = "Sensors Live (Local)"

    try:
        if check_cam and cam is not None:
            while True:
                now = time.monotonic()
                if check_rf and rf is not None and (now - last_rf_t >= interval_s):
                    last_rf_t = now
                    try:
                        if mock:
                            rf.set_mock_distance_mm(120.0 + (len(readings) % 10) * 3.0)
                        last_dist = round(rf.read_mm(), 2)
                        readings.append(last_dist)
                        rf_error = None
                        rf_rate = len(readings) / max(1e-6, now - t_start)
                    except Exception as exc:
                        rf_error = str(exc)

                frame = cam.capture_jpeg()
                if not frame:
                    raise RuntimeError("Empty frame captured from camera")
                last_frame = frame
                sizes.append(len(frame))
                fps = len(sizes) / max(1e-6, time.monotonic() - t_start)

                img = _decode_jpeg(cv2, frame)
                if img is not None:
                    _draw_hud(
                        cv2,
                        img,
                        distance_mm=last_dist,
                        rf_error=rf_error,
                        rf_rate_hz=rf_rate,
                        fps=fps,
                        laser_offset_px=laser_offset,
                        show_rf=check_rf,
                    )
                    cv2.imshow(window_name, img)
                    if not _handle_live_key(cv2, window_name, last_frame):
                        break

                if max_frames > 0 and len(sizes) >= max_frames:
                    break
        elif check_rf and rf is not None:
            print("Streaming VL53L0X rangefinder in real time (Ctrl+C to stop)...")
            while True:
                if mock:
                    rf.set_mock_distance_mm(120.0 + (len(readings) % 10) * 3.0)
                dist = round(rf.read_mm(), 2)
                readings.append(dist)
                rate = len(readings) / max(1e-6, time.monotonic() - t_start)
                print(f"\rVL53L0X: {dist:7.2f} mm | samples: {len(readings):4d} | rate: {rate:5.1f} Hz", end="", flush=True)
                if max_frames > 0 and len(readings) >= max_frames:
                    break
                if interval_s > 0:
                    time.sleep(interval_s)
            print()
    except KeyboardInterrupt:
        print()
    finally:
        if cam is not None:
            cam.close()
        if rf is not None:
            rf.close()
        if cv2 is not None:
            cv2.destroyAllWindows()

    elapsed = time.monotonic() - t_start
    rf_report = _build_rangefinder_report(readings, elapsed, rf_error if not readings else None) if check_rf else None
    cam_report = _build_camera_report(sizes, last_frame, elapsed, save_frame_path) if check_cam else None
    return rf_report, cam_report


def live_remote(
    config: Dict[str, Any],
    host: Optional[str] = None,
    check_rf: bool = True,
    check_cam: bool = True,
    interval_s: float = 0.05,
    save_frame_path: Optional[str | Path] = None,
    max_frames: int = 0,
) -> tuple[Optional[RangefinderReport], Optional[CameraReport]]:
    """Stream camera video and rangefinder telemetry in real time from rpi_client.server."""
    import zmq

    net_cfg = config["network"]
    rpi_host = host or net_cfg["rpi_host"]
    cmd_port = int(net_cfg["cmd_port"])
    video_port = int(net_cfg["video_port"])
    laser_offset = config.get("sensors", {}).get("laser_offset_px")

    cv2 = None
    if check_cam:
        cv2 = _try_import_cv2()
        if cv2 is None:
            return None, CameraReport(ok=False, error="OpenCV (cv2) is required for --live camera preview")

    ctx = zmq.Context()
    stop_event = threading.Event()
    lock = threading.Lock()
    rf_state: Dict[str, Any] = {
        "distance_mm": None,
        "error": None,
        "readings": [],
        "rate_hz": 0.0,
    }
    t_start = time.monotonic()

    def telemetry_loop() -> None:
        req = _ResilientReqClient(ctx, rpi_host, cmd_port, timeout_ms=1500)
        try:
            while not stop_event.is_set():
                t0 = time.monotonic()
                try:
                    resp = req.get_telemetry()
                    if not resp.get("ok"):
                        raise RuntimeError(f"Server error: {resp}")
                    dist = resp.get("distance_mm")
                    if dist is None:
                        raise RuntimeError(resp.get("rangefinder_error") or "Rangefinder unavailable on server")
                    val = float(dist)
                    with lock:
                        rf_state["readings"].append(val)
                        rf_state["distance_mm"] = val
                        rf_state["error"] = None
                        rf_state["rate_hz"] = len(rf_state["readings"]) / max(1e-6, time.monotonic() - t_start)
                except Exception as exc:
                    with lock:
                        rf_state["error"] = str(exc)
                dt = time.monotonic() - t0
                wait_s = max(0.0, interval_s - dt)
                if wait_s > 0:
                    stop_event.wait(wait_s)
        finally:
            req.close()

    rf_thread: Optional[threading.Thread] = None
    sizes: List[int] = []
    last_frame: bytes = b""
    cam_error: Optional[str] = None
    window_name = f"RPi Sensors Live ({rpi_host})"

    try:
        if check_cam:
            if check_rf:
                rf_thread = threading.Thread(target=telemetry_loop, daemon=True, name="TelemetryPoll")
                rf_thread.start()

            sub = ctx.socket(zmq.SUB)
            sub.setsockopt(zmq.CONFLATE, 1)
            sub.setsockopt(zmq.RCVHWM, 1)
            sub.setsockopt(zmq.SUBSCRIBE, b"")
            sub.RCVTIMEO = 100
            sub.LINGER = 0
            sub.connect(f"tcp://{rpi_host}:{video_port}")

            vid_w = int(net_cfg.get("video_width", 640))
            vid_h = int(net_cfg.get("video_height", 480))

            import numpy as np

            waiting_img = np.zeros((vid_h, vid_w, 3), dtype=np.uint8)
            cv2.putText(
                waiting_img,
                f"Waiting for video: tcp://{rpi_host}:{video_port}",
                (24, vid_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )

            last_img = None
            try:
                while True:
                    try:
                        frame = sub.recv()
                        if frame:
                            last_frame = frame
                            sizes.append(len(frame))
                            decoded = _decode_jpeg(cv2, frame, width=vid_w, height=vid_h)
                            if decoded is not None:
                                last_img = decoded
                    except zmq.Again:
                        pass

                    display_img = (last_img if last_img is not None else waiting_img).copy()
                    fps = len(sizes) / max(1e-6, time.monotonic() - t_start)
                    with lock:
                        dist = rf_state["distance_mm"]
                        err = rf_state["error"]
                        rf_rate = rf_state["rate_hz"]
                    _draw_hud(
                        cv2,
                        display_img,
                        distance_mm=dist,
                        rf_error=err,
                        rf_rate_hz=rf_rate,
                        fps=fps,
                        laser_offset_px=laser_offset,
                        show_rf=check_rf,
                    )
                    cv2.imshow(window_name, display_img)
                    if not _handle_live_key(cv2, window_name, last_frame):
                        break

                    if max_frames > 0 and len(sizes) >= max_frames:
                        break
            except KeyboardInterrupt:
                pass
            except Exception as exc:
                cam_error = str(exc)
            finally:
                sub.close(linger=0)
                cv2.destroyAllWindows()
        elif check_rf:
            req = _ResilientReqClient(ctx, rpi_host, cmd_port, timeout_ms=1500)
            print(f"Streaming VL53L0X from {rpi_host}:{cmd_port} (Ctrl+C to stop)...")
            try:
                while True:
                    t0 = time.monotonic()
                    try:
                        resp = req.get_telemetry()
                        if not resp.get("ok"):
                            raise RuntimeError(f"Server error: {resp}")
                        dist = resp.get("distance_mm")
                        if dist is None:
                            raise RuntimeError(resp.get("rangefinder_error") or "Rangefinder unavailable on server")
                        val = float(dist)
                        rf_state["readings"].append(val)
                        rate = len(rf_state["readings"]) / max(1e-6, time.monotonic() - t_start)
                        rf_state["error"] = None
                        print(
                            f"\rVL53L0X: {val:7.2f} mm | samples: {len(rf_state['readings']):4d} | rate: {rate:5.1f} Hz",
                            end="",
                            flush=True,
                        )
                    except Exception as exc:
                        rf_state["error"] = str(exc)
                        print(f"\rVL53L0X error: {exc}", end="", flush=True)
                    if max_frames > 0 and len(rf_state["readings"]) >= max_frames:
                        break
                    dt = time.monotonic() - t0
                    if interval_s - dt > 0:
                        time.sleep(interval_s - dt)
            except KeyboardInterrupt:
                pass
            finally:
                print()
                req.close()
    finally:
        stop_event.set()
        if rf_thread is not None:
            rf_thread.join(timeout=1.0)
        ctx.term()

    elapsed = time.monotonic() - t_start
    with lock:
        readings = list(rf_state["readings"])
        last_rf_err = rf_state["error"] if not readings else None

    rf_report = _build_rangefinder_report(readings, elapsed, last_rf_err) if check_rf else None
    if check_cam:
        cam_report = (
            CameraReport(ok=False, frames_captured=len(sizes), error=cam_error)
            if cam_error
            else _build_camera_report(sizes, last_frame, elapsed, save_frame_path)
        )
    else:
        cam_report = None
    return rf_report, cam_report


def _print_reports(rf_report: Optional[RangefinderReport], cam_report: Optional[CameraReport]) -> None:
    print("\n=== Sensor Check Report ===")
    if rf_report is not None:
        status = "OK" if rf_report.ok else "FAIL"
        print(f"[VL53L0X Rangefinder] : {status}")
        if rf_report.ok:
            print(
                f"  Samples ({len(rf_report.samples)}): {rf_report.samples}\n"
                f"  Min/Avg/Max (mm): {rf_report.min_mm:.1f} / {rf_report.avg_mm:.1f} / {rf_report.max_mm:.1f}\n"
                f"  Rate            : {rf_report.rate_hz:.1f} Hz"
            )
        else:
            print(f"  Error: {rf_report.error}")

    if cam_report is not None:
        status = "OK" if cam_report.ok else "FAIL"
        print(f"[OV5647 Camera]       : {status}")
        if cam_report.ok:
            print(
                f"  Frames captured : {cam_report.frames_captured}\n"
                f"  FPS             : {cam_report.fps:.1f}\n"
                f"  Avg frame size  : {cam_report.avg_bytes:.0f} bytes (JPEG={cam_report.is_jpeg})"
            )
            if cam_report.saved_path:
                print(f"  Saved frame     : {cam_report.saved_path}")
        else:
            print(f"  Error: {cam_report.error}")
    print()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check OV5647 camera and VL53L0X laser rangefinder")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--mock", action="store_true", help="Run in mock mode without hardware")
    parser.add_argument("--remote", action="store_true", help="Check via running rpi_client.server over ZeroMQ")
    parser.add_argument("--host", default=None, help="Override RPi host IP for --remote mode")
    parser.add_argument("--only-camera", action="store_true", help="Check only the camera")
    parser.add_argument("--only-rangefinder", action="store_true", help="Check only the VL53L0X rangefinder")
    parser.add_argument("--samples", type=int, default=10, help="Number of rangefinder samples")
    parser.add_argument("--frames", type=int, default=15, help="Number of camera frames to capture")
    parser.add_argument("--interval", type=float, default=0.05, help="Delay between rangefinder samples (s)")
    parser.add_argument("--save-frame", default=None, help="Save last captured frame to path (e.g. frame.jpg)")
    parser.add_argument("--show", action="store_true", help="Display camera frames in an OpenCV window")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Stream camera image and rangefinder readings in real time (quit with q, Esc, or Ctrl+C)",
    )
    args = parser.parse_args(argv)

    if args.only_camera and args.only_rangefinder:
        parser.error("Cannot use --only-camera and --only-rangefinder together")

    config = load_config(args.config)
    do_rf = not args.only_camera
    do_cam = not args.only_rangefinder

    if args.live:
        if args.remote:
            rf_report, cam_report = live_remote(
                config,
                host=args.host,
                check_rf=do_rf,
                check_cam=do_cam,
                interval_s=args.interval,
                save_frame_path=args.save_frame,
            )
        else:
            rf_report, cam_report = live_local(
                config,
                check_rf=do_rf,
                check_cam=do_cam,
                interval_s=args.interval,
                mock=args.mock,
                save_frame_path=args.save_frame,
            )
    elif args.remote:
        rf_report, cam_report = check_remote(
            config,
            host=args.host,
            check_rf=do_rf,
            check_cam=do_cam,
            samples=args.samples,
            frames=args.frames,
            interval_s=args.interval,
            save_frame_path=args.save_frame,
            show=args.show,
        )
    else:
        rf_report = (
            check_rangefinder_local(config, samples=args.samples, interval_s=args.interval, mock=args.mock)
            if do_rf
            else None
        )
        cam_report = (
            check_camera_local(
                config,
                frames=args.frames,
                mock=args.mock,
                save_frame_path=args.save_frame,
                show=args.show,
            )
            if do_cam
            else None
        )

    _print_reports(rf_report, cam_report)

    ok_rf = True if rf_report is None else rf_report.ok
    ok_cam = True if cam_report is None else cam_report.ok
    return 0 if (ok_rf and ok_cam) else 1


if __name__ == "__main__":
    raise SystemExit(main())
