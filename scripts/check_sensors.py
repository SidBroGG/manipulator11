"""Diagnostic utility to verify OV5647 camera and VL53L0X laser rangefinder."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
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


def _show_frame(cv2: Any, window_name: str, frame: bytes) -> bool:
    """Decode JPEG bytes and display in an OpenCV window. Returns False if user pressed 'q'."""
    if cv2 is None or not _is_jpeg_bytes(frame):
        return True
    import numpy as np

    arr = np.frombuffer(frame, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        cv2.imshow(window_name, img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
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
        avg_bytes=round(statistics.mean(sizes), 1),
        fps=round(len(sizes) / max(1e-6, elapsed_s), 1),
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
    args = parser.parse_args(argv)

    if args.only_camera and args.only_rangefinder:
        parser.error("Cannot use --only-camera and --only-rangefinder together")

    config = load_config(args.config)
    do_rf = not args.only_camera
    do_cam = not args.only_rangefinder

    if args.remote:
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
