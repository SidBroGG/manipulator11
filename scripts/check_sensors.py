"""Diagnostic utility to verify OV5647 camera and VL53L0X laser rangefinder."""

from __future__ import annotations

import argparse
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import ResilientReqClient, load_config  # noqa: E402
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
    if len(frame) == width * height * 3:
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
    dx, dy = (int(laser_offset_px[0]), int(laser_offset_px[1])) if laser_offset_px and len(laser_offset_px) >= 2 else (0, 0)
    cv2.drawMarker(img, (w // 2 + dx, h // 2 + dy), (0, 0, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

    box_h = 68 if show_rf else 42
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (340, 8 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    if show_rf:
        if distance_mm is not None:
            dist_text, dist_color = f"VL53L0X: {distance_mm:6.1f} mm ({rf_rate_hz:.1f} Hz)", (0, 255, 0)
        elif rf_error:
            dist_text, dist_color = f"VL53L0X: ERR ({rf_error[:24]})", (0, 80, 255)
        else:
            dist_text, dist_color = "VL53L0X: waiting...", (0, 220, 255)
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


def _handle_window_events(cv2: Any, window_name: str, last_frame: bytes, allow_snapshot: bool) -> bool:
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27) or _window_closed(cv2, window_name):
        return False
    if allow_snapshot and key == ord("s") and last_frame:
        saved = _save_frame(f"snapshot_{int(time.time())}.jpg", last_frame)
        print(f"\nSaved snapshot: {saved}")
    return True


def _build_camera_report(
    sizes: List[int],
    last_frame: bytes,
    elapsed_s: float,
    save_frame_path: Optional[str | Path],
    error: Optional[str] = None,
) -> CameraReport:
    if error and not sizes:
        return CameraReport(ok=False, error=error)
    saved = _save_frame(save_frame_path, last_frame) if (save_frame_path and last_frame) else None
    return CameraReport(
        ok=len(sizes) > 0 and error is None,
        frames_captured=len(sizes),
        avg_bytes=round(statistics.mean(sizes), 1) if sizes else 0.0,
        fps=round(len(sizes) / max(1e-6, elapsed_s), 1) if sizes else 0.0,
        is_jpeg=_is_jpeg_bytes(last_frame),
        saved_path=saved,
        error=error,
    )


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


def _run_rf_only(
    read_fn: Callable[[int], float],
    max_samples: int,
    interval_s: float,
    live: bool,
    on_close: Callable[[], None],
) -> RangefinderReport:
    readings: List[float] = []
    t_start = time.monotonic()
    error: Optional[str] = None
    if live:
        print("Streaming VL53L0X rangefinder in real time (Ctrl+C to stop)...")
    try:
        i = 0
        while max_samples <= 0 or i < max_samples:
            t0 = time.monotonic()
            try:
                val = round(read_fn(i), 2)
                readings.append(val)
                if live:
                    rate = len(readings) / max(1e-6, time.monotonic() - t_start)
                    print(f"\rVL53L0X: {val:7.2f} mm | samples: {len(readings):4d} | rate: {rate:5.1f} Hz", end="", flush=True)
            except Exception as exc:
                error = str(exc)
                if not live:
                    break
                print(f"\rVL53L0X error: {exc}", end="", flush=True)
            i += 1
            if max_samples > 0 and i >= max_samples:
                break
            wait_s = interval_s - (time.monotonic() - t0)
            if wait_s > 0:
                time.sleep(wait_s)
    except KeyboardInterrupt:
        pass
    finally:
        if live:
            print()
        on_close()
    return _build_rangefinder_report(readings, time.monotonic() - t_start, error if not readings or not live else None)


def _run_session(
    config: Dict[str, Any],
    *,
    remote: bool = False,
    host: Optional[str] = None,
    check_rf: bool = True,
    check_cam: bool = True,
    samples: int = 10,
    frames: int = 15,
    interval_s: float = 0.05,
    mock: bool = False,
    save_frame_path: Optional[str | Path] = None,
    show: bool = False,
    live: bool = False,
) -> tuple[Optional[RangefinderReport], Optional[CameraReport]]:
    """Unified parameterized runner for local/remote check and live modes."""
    net_cfg = config["network"]
    rpi_host = host or net_cfg["rpi_host"]
    cmd_port = int(net_cfg["cmd_port"])
    video_port = int(net_cfg["video_port"])
    vid_w = int(net_cfg.get("video_width", 640))
    vid_h = int(net_cfg.get("video_height", 480))
    laser_offset = config.get("sensors", {}).get("laser_offset_px")

    cv2 = _try_import_cv2() if (show or (live and check_cam)) else None
    if live and check_cam and cv2 is None:
        return None, CameraReport(ok=False, error="OpenCV (cv2) is required for --live camera preview")

    if not check_cam and check_rf:
        if not remote:
            try:
                rf = Rangefinder(config, mock=mock)
            except Exception as exc:
                return RangefinderReport(ok=False, samples=[], error=str(exc)), None

            def _read_local(idx: int) -> float:
                if mock:
                    rf.set_mock_distance_mm(120.0 + (idx % 10 if live else idx % 5) * (3.0 if live else 2.0))
                return rf.read_mm()

            return _run_rf_only(_read_local, frames if live else samples, interval_s, live, rf.close), None

        import zmq

        ctx = zmq.Context()
        req = ResilientReqClient(ctx, rpi_host, cmd_port, timeout_ms=2000)

        def _read_remote(_idx: int) -> float:
            resp = req.request({"cmd": "get_telemetry"})
            if not resp or not resp.get("ok"):
                raise RuntimeError(f"Server error: {resp}")
            if resp.get("distance_mm") is None:
                raise RuntimeError(resp.get("rangefinder_error") or "Rangefinder unavailable on server")
            return float(resp["distance_mm"])

        def _close_remote() -> None:
            req.close()
            ctx.term()

        return _run_rf_only(_read_remote, frames if live else samples, interval_s, live, _close_remote), None

    # Camera (with optional rangefinder)
    rf_report: Optional[RangefinderReport] = None
    rf: Optional[Rangefinder] = None
    cam: Optional[CameraStreamer] = None
    ctx = None
    sub = None
    stop_event = threading.Event()
    rf_lock = threading.Lock()
    rf_state: Dict[str, Any] = {"distance_mm": None, "error": None, "readings": [], "rate_hz": 0.0}
    t_start = time.monotonic()

    if not remote:
        if check_rf and not live:
            rf_report = _run_rf_only(
                lambda i: (rf.set_mock_distance_mm(120.0 + (i % 5) * 2.0) if mock else None) or rf.read_mm(),  # type: ignore[union-attr]
                samples,
                interval_s,
                False,
                lambda: None,
            ) if False else None
        if check_rf:
            if not live:
                rf_report = check_rangefinder_local(config, samples=samples, interval_s=interval_s, mock=mock)
            else:
                try:
                    rf = Rangefinder(config, mock=mock)
                except Exception as exc:
                    rf_state["error"] = str(exc)
        try:
            cam = CameraStreamer(config, mock=mock)
        except Exception as exc:
            if rf is not None:
                rf.close()
            return (
                RangefinderReport(ok=False, samples=[], error=rf_state["error"]) if (live and check_rf) else rf_report,
                CameraReport(ok=False, error=str(exc)),
            )
    else:
        import zmq

        ctx = zmq.Context()
        if check_rf and not live:
            rf_report, _ = _run_session(
                config,
                remote=True,
                host=host,
                check_rf=True,
                check_cam=False,
                samples=samples,
                interval_s=interval_s,
            )
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.CONFLATE, 1)
        sub.setsockopt(zmq.RCVHWM, 1)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.RCVTIMEO = 100 if live else 3000
        sub.LINGER = 0
        sub.connect(f"tcp://{rpi_host}:{video_port}")

    rf_thread: Optional[threading.Thread] = None
    if remote and live and check_rf and ctx is not None:
        def _telemetry_loop() -> None:
            req = ResilientReqClient(ctx, rpi_host, cmd_port, timeout_ms=1500)
            try:
                while not stop_event.is_set():
                    t0 = time.monotonic()
                    try:
                        resp = req.request({"cmd": "get_telemetry"})
                        if not resp or not resp.get("ok"):
                            raise RuntimeError(f"Server error: {resp}")
                        dist = resp.get("distance_mm")
                        if dist is None:
                            raise RuntimeError(resp.get("rangefinder_error") or "Rangefinder unavailable on server")
                        val = float(dist)
                        with rf_lock:
                            rf_state["readings"].append(val)
                            rf_state["distance_mm"] = val
                            rf_state["error"] = None
                            rf_state["rate_hz"] = len(rf_state["readings"]) / max(1e-6, time.monotonic() - t_start)
                    except Exception as exc:
                        with rf_lock:
                            rf_state["error"] = str(exc)
                    wait_s = max(0.0, interval_s - (time.monotonic() - t0))
                    if wait_s > 0:
                        stop_event.wait(wait_s)
            finally:
                req.close()

        rf_thread = threading.Thread(target=_telemetry_loop, daemon=True, name="TelemetryPoll")
        rf_thread.start()

    sizes: List[int] = []
    last_frame: bytes = b""
    cam_error: Optional[str] = None
    last_rf_t = 0.0
    last_img = None
    waiting_img = None
    window_name = f"RPi Sensors Live ({rpi_host})" if (remote and live) else ("Sensors Live (Local)" if live else "Camera Check")
    if live and cv2 is not None and remote:
        import numpy as np

        waiting_img = np.zeros((vid_h, vid_w, 3), dtype=np.uint8)
        cv2.putText(waiting_img, f"Waiting for video: tcp://{rpi_host}:{video_port}", (24, vid_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)

    max_frames = frames if not live else frames
    try:
        while max_frames <= 0 or len(sizes) < max_frames:
            now = time.monotonic()
            if not remote and live and check_rf and rf is not None and (now - last_rf_t >= interval_s):
                last_rf_t = now
                try:
                    if mock:
                        rf.set_mock_distance_mm(120.0 + (len(rf_state["readings"]) % 10) * 3.0)
                    val = round(rf.read_mm(), 2)
                    rf_state["readings"].append(val)
                    rf_state["distance_mm"] = val
                    rf_state["error"] = None
                    rf_state["rate_hz"] = len(rf_state["readings"]) / max(1e-6, now - t_start)
                except Exception as exc:
                    rf_state["error"] = str(exc)

            frame: Optional[bytes] = None
            if not remote and cam is not None:
                frame = cam.capture_jpeg()
                if not frame:
                    raise RuntimeError("Empty frame captured from camera")
            elif sub is not None:
                import zmq

                try:
                    frame = sub.recv()
                    if not frame:
                        raise RuntimeError("Empty frame received over ZeroMQ")
                except zmq.Again:
                    if not live:
                        raise

            if frame:
                last_frame = frame
                sizes.append(len(frame))
                if cv2 is not None:
                    decoded = _decode_jpeg(cv2, frame, width=vid_w, height=vid_h)
                    if decoded is not None:
                        last_img = decoded

            if cv2 is not None and (live or last_img is not None):
                img = (last_img if last_img is not None else waiting_img)
                if img is not None:
                    disp = img.copy() if live else img
                    if live:
                        fps = len(sizes) / max(1e-6, time.monotonic() - t_start)
                        with rf_lock:
                            dist, err, rf_rate = rf_state["distance_mm"], rf_state["error"], rf_state["rate_hz"]
                        _draw_hud(cv2, disp, distance_mm=dist, rf_error=err, rf_rate_hz=rf_rate, fps=fps, laser_offset_px=laser_offset, show_rf=check_rf)
                    cv2.imshow(window_name, disp)
                    if not _handle_window_events(cv2, window_name, last_frame, allow_snapshot=live):
                        break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        cam_error = str(exc)
    finally:
        stop_event.set()
        if rf_thread is not None:
            rf_thread.join(timeout=1.0)
        if cam is not None:
            cam.close()
        if rf is not None:
            rf.close()
        if sub is not None:
            sub.close(linger=0)
        if ctx is not None:
            ctx.term()
        if cv2 is not None:
            cv2.destroyAllWindows()

    elapsed = time.monotonic() - t_start
    if live and check_rf:
        with rf_lock:
            readings = list(rf_state["readings"])
            err = rf_state["error"] if not readings else None
        rf_report = _build_rangefinder_report(readings, elapsed, err)
    cam_report = _build_camera_report(sizes, last_frame, elapsed, save_frame_path, cam_error)
    return rf_report, cam_report


def check_rangefinder_local(config: Dict[str, Any], samples: int = 10, interval_s: float = 0.05, mock: bool = False) -> RangefinderReport:
    rf_report, _ = _run_session(config, remote=False, check_rf=True, check_cam=False, samples=samples, interval_s=interval_s, mock=mock)
    assert rf_report is not None
    return rf_report


def check_camera_local(config: Dict[str, Any], frames: int = 15, mock: bool = False, save_frame_path: Optional[str | Path] = None, show: bool = False) -> CameraReport:
    _, cam_report = _run_session(config, remote=False, check_rf=False, check_cam=True, frames=frames, mock=mock, save_frame_path=save_frame_path, show=show)
    assert cam_report is not None
    return cam_report


def check_remote(config: Dict[str, Any], host: Optional[str] = None, check_rf: bool = True, check_cam: bool = True, samples: int = 10, frames: int = 15, interval_s: float = 0.05, save_frame_path: Optional[str | Path] = None, show: bool = False) -> tuple[Optional[RangefinderReport], Optional[CameraReport]]:
    return _run_session(config, remote=True, host=host, check_rf=check_rf, check_cam=check_cam, samples=samples, frames=frames, interval_s=interval_s, save_frame_path=save_frame_path, show=show)


def live_local(config: Dict[str, Any], check_rf: bool = True, check_cam: bool = True, interval_s: float = 0.05, mock: bool = False, save_frame_path: Optional[str | Path] = None, max_frames: int = 0) -> tuple[Optional[RangefinderReport], Optional[CameraReport]]:
    return _run_session(config, remote=False, check_rf=check_rf, check_cam=check_cam, frames=max_frames, interval_s=interval_s, mock=mock, save_frame_path=save_frame_path, live=True)


def live_remote(config: Dict[str, Any], host: Optional[str] = None, check_rf: bool = True, check_cam: bool = True, interval_s: float = 0.05, save_frame_path: Optional[str | Path] = None, max_frames: int = 0) -> tuple[Optional[RangefinderReport], Optional[CameraReport]]:
    return _run_session(config, remote=True, host=host, check_rf=check_rf, check_cam=check_cam, frames=max_frames, interval_s=interval_s, save_frame_path=save_frame_path, live=True)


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
    parser.add_argument("--live", action="store_true", help="Stream camera image and rangefinder readings in real time")
    args = parser.parse_args(argv)

    if args.only_camera and args.only_rangefinder:
        parser.error("Cannot use --only-camera and --only-rangefinder together")

    config = load_config(args.config)
    do_rf = not args.only_camera
    do_cam = not args.only_rangefinder

    if args.live:
        fn = live_remote if args.remote else live_local
        kwargs: Dict[str, Any] = dict(check_rf=do_rf, check_cam=do_cam, interval_s=args.interval, save_frame_path=args.save_frame)
        if args.remote:
            kwargs["host"] = args.host
        else:
            kwargs["mock"] = args.mock
        rf_report, cam_report = fn(config, **kwargs)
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
        rf_report = check_rangefinder_local(config, samples=args.samples, interval_s=args.interval, mock=args.mock) if do_rf else None
        cam_report = check_camera_local(config, frames=args.frames, mock=args.mock, save_frame_path=args.save_frame, show=args.show) if do_cam else None

    _print_reports(rf_report, cam_report)
    ok_rf = True if rf_report is None else rf_report.ok
    ok_cam = True if cam_report is None else cam_report.ok
    return 0 if (ok_rf and ok_cam) else 1


if __name__ == "__main__":
    raise SystemExit(main())
