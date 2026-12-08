"""ZeroMQ server for Raspberry Pi Zero 1.1 W: commands/telemetry (REP) + video stream (PUB)."""

from __future__ import annotations

import argparse
import logging
import threading
import time
from typing import Any, Dict, Optional

import zmq

from common import load_config
from rpi_client.actuators import ActuatorController
from rpi_client.sensors import CameraStreamer, Rangefinder

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("rpi_server")


def run_server(config_path: str, mock: bool = False) -> None:
    config = load_config(config_path)
    net_cfg = config["network"]
    cmd_port = int(net_cfg["cmd_port"])
    video_port = int(net_cfg["video_port"])
    fps = int(net_cfg.get("video_fps", 30))

    actuators = ActuatorController(config, mock=mock)
    try:
        rangefinder: Rangefinder | None = Rangefinder(config, mock=mock)
    except Exception as exc:
        logger.warning("VL53L0X rangefinder unavailable (%s); continuing without rangefinder", exc)
        rangefinder = None
    camera = CameraStreamer(config, mock=mock)

    ctx = zmq.Context()
    rep_sock = ctx.socket(zmq.REP)
    rep_sock.RCVTIMEO = 200
    rep_sock.bind(f"tcp://*:{cmd_port}")

    pub_sock = ctx.socket(zmq.PUB)
    pub_sock.setsockopt(zmq.SNDHWM, 1)
    pub_sock.bind(f"tcp://*:{video_port}")

    stop_event = threading.Event()
    rf_lock = threading.Lock()
    rf_state: Dict[str, Any] = {
        "distance_mm": None,
        "error": "VL53L0X rangefinder unavailable" if rangefinder is None else None,
    }

    def rangefinder_loop() -> None:
        if rangefinder is None:
            return
        poll_period = max(0.01, rangefinder.timing_budget_us / 1_000_000.0)
        while not stop_event.is_set():
            t0 = time.monotonic()
            if mock:
                state = actuators.get_state()
                shoulder_deg = float(state["angles"].get("shoulder", 75.0))
                sim_mm = max(40.0, min(200.0, 40.0 + (shoulder_deg - 25.0) * 3.0))
                rangefinder.set_mock_distance_mm(sim_mm)
            try:
                dist = round(rangefinder.read_mm(), 2)
                with rf_lock:
                    rf_state["distance_mm"] = dist
                    rf_state["error"] = None
            except Exception as exc:
                logger.warning("Rangefinder read failed: %s", exc)
                with rf_lock:
                    rf_state["distance_mm"] = None
                    rf_state["error"] = str(exc)
            dt = time.monotonic() - t0
            if poll_period - dt > 0:
                stop_event.wait(poll_period - dt)

    def _build_telemetry() -> Dict[str, Any]:
        with rf_lock:
            dist = rf_state["distance_mm"]
            err = rf_state["error"]
        payload: Dict[str, Any] = {
            "state": actuators.get_state(),
            "distance_mm": dist,
        }
        if err is not None:
            payload["rangefinder_error"] = err
        return payload

    def video_loop() -> None:
        period = 1.0 / max(1, fps)
        while not stop_event.is_set():
            t0 = time.monotonic()
            try:
                jpg = camera.capture_jpeg()
                pub_sock.send(jpg, flags=zmq.NOBLOCK)
            except zmq.Again:
                pass
            except Exception as exc:
                logger.warning("Video capture/send error: %s", exc)
            dt = time.monotonic() - t0
            if period - dt > 0:
                time.sleep(period - dt)

    rf_thread: Optional[threading.Thread] = None
    if rangefinder is not None:
        rf_thread = threading.Thread(target=rangefinder_loop, daemon=True, name="RangefinderLoop")
        rf_thread.start()

    vid_thread = threading.Thread(target=video_loop, daemon=True, name="VideoStream")
    vid_thread.start()
    logger.info("RPi server started (mock=%s) on cmd=%d video=%d", mock, cmd_port, video_port)

    try:
        while not stop_event.is_set() and not actuators.shutdown_requested.is_set():
            try:
                raw = rep_sock.recv_json()
            except zmq.Again:
                continue
            except Exception as exc:
                logger.warning("Malformed JSON request: %s", exc)
                rep_sock.send_json({"ok": False, "error": f"Invalid JSON: {exc}"})
                continue

            if not isinstance(raw, dict):
                rep_sock.send_json({"ok": False, "error": "Request must be a JSON object"})
                continue

            cmd = raw.get("cmd")
            resp: Dict[str, Any] = {"ok": True}
            should_break = False

            try:
                if cmd == "ping":
                    actuators.feed_watchdog()
                    resp.update(_build_telemetry())
                elif cmd == "set_joints":
                    joints = raw.get("joints", {})
                    if not isinstance(joints, dict):
                        raise ValueError("'joints' must be an object")
                    actuators.set_targets(joints, from_host=True)
                    resp.update(_build_telemetry())
                elif cmd == "move_pose":
                    pose = raw.get("pose")
                    if not isinstance(pose, str):
                        raise ValueError("'pose' must be a string")
                    actuators.move_to_pose(pose, from_host=True)
                    resp.update(_build_telemetry())
                elif cmd == "get_telemetry":
                    actuators.feed_watchdog()
                    resp.update(_build_telemetry())
                elif cmd == "shutdown":
                    logger.info("Shutdown command received; parking safely...")
                    resp = {"ok": True, "status": "parking"}
                    should_break = True
                else:
                    resp = {"ok": False, "error": f"Unknown command: {cmd}"}
            except Exception as exc:
                logger.warning("Command %r failed: %s", cmd, exc)
                resp = {"ok": False, "error": str(exc)}

            rep_sock.send_json(resp)
            if should_break:
                break
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received; shutting down.")
    finally:
        stop_event.set()
        if rf_thread is not None:
            rf_thread.join(timeout=1.0)
        vid_thread.join(timeout=1.0)
        camera.close()
        if rangefinder is not None:
            rangefinder.close()
        actuators.safe_park_and_shutdown()
        rep_sock.close(linger=0)
        pub_sock.close(linger=0)
        ctx.term()


def main() -> None:
    parser = argparse.ArgumentParser(description="RPi Zero 1.1 W 6-DOF Manipulator Thin Client")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--mock", action="store_true", help="Run without physical hardware")
    args = parser.parse_args()
    run_server(args.config, mock=args.mock)


if __name__ == "__main__":
    main()
