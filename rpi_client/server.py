"""ZeroMQ server for Raspberry Pi Zero 1.1 W: commands/telemetry (REP) + video stream (PUB)."""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict

import zmq

from rpi_client.actuators import ActuatorController
from rpi_client.sensors import CameraStreamer, Rangefinder

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("rpi_server")


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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

    vid_thread = threading.Thread(target=video_loop, daemon=True, name="VideoStream")
    vid_thread.start()
    logger.info("RPi server started (mock=%s) on cmd=%d video=%d", mock, cmd_port, video_port)

    try:
        while not stop_event.is_set():
            try:
                raw = rep_sock.recv_json()
            except zmq.Again:
                continue

            cmd = raw.get("cmd")
            resp: Dict[str, Any] = {"ok": True}

            if cmd == "ping":
                actuators.feed_watchdog()
            elif cmd == "set_joints":
                actuators.set_targets(raw.get("joints", {}), from_host=True)
            elif cmd == "move_pose":
                actuators.move_to_pose(raw["pose"], from_host=True)
            elif cmd == "get_telemetry":
                actuators.feed_watchdog()
                state = actuators.get_state()
                resp["state"] = state
                if rangefinder is None:
                    resp["distance_mm"] = None
                    resp["rangefinder_error"] = "VL53L0X rangefinder unavailable"
                else:
                    if mock:
                        shoulder_deg = float(state["angles"].get("shoulder", 75.0))
                        # Simulate object approaching laser sensor as shoulder lowers toward table
                        sim_mm = max(40.0, min(200.0, 40.0 + (shoulder_deg - 25.0) * 3.0))
                        rangefinder.set_mock_distance_mm(sim_mm)
                    try:
                        resp["distance_mm"] = round(rangefinder.read_mm(), 2)
                    except Exception as exc:
                        logger.warning("Rangefinder read failed: %s", exc)
                        resp["distance_mm"] = None
                        resp["rangefinder_error"] = str(exc)
            elif cmd == "shutdown":
                logger.info("Shutdown command received; parking safely...")
                rep_sock.send_json({"ok": True, "status": "parking"})
                break
            else:
                resp = {"ok": False, "error": f"Unknown command: {cmd}"}

            rep_sock.send_json(resp)
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received; shutting down.")
    finally:
        stop_event.set()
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
