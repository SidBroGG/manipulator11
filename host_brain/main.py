"""Compute-host main loop: ZMQ client (REQ + SUB CONFLATE=1), VisionPipeline, and ManipulatorFSM."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import zmq

from host_brain.fsm import ArmState, ManipulatorFSM
from host_brain.kinematics import ManipulatorKinematics
from host_brain.vision import PointingGestureResult, VisionPipeline

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("host_brain")


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class _ReqClient:
    """Resilient ZMQ REQ client that resets the socket on timeout or ZMQ state errors."""

    def __init__(self, ctx: zmq.Context, host: str, cmd_port: int, timeout_ms: int = 1500) -> None:
        self._ctx = ctx
        self._host = host
        self._cmd_port = cmd_port
        self._timeout_ms = timeout_ms
        self._sock = self._connect()

    def _connect(self) -> zmq.Socket:
        sock = self._ctx.socket(zmq.REQ)
        sock.RCVTIMEO = self._timeout_ms
        sock.SNDTIMEO = self._timeout_ms
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self._host}:{self._cmd_port}")
        return sock

    def _reset(self) -> None:
        self._sock.close(linger=0)
        self._sock = self._connect()

    def request(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Send a JSON command and return the JSON reply, or None on timeout/error."""
        try:
            self._sock.send_json(payload)
            return self._sock.recv_json()
        except zmq.Again:
            logger.warning("RPi command %s timed out; resetting REQ socket.", payload.get("cmd"))
            self._reset()
            return None
        except zmq.ZMQError as exc:
            logger.warning("ZMQ error on command %s (%s); resetting REQ socket.", payload.get("cmd"), exc)
            self._reset()
            return None

    def close(self) -> None:
        self._sock.close(linger=0)


def run_host(config_path: str, mock: bool = False, no_gui: bool = False) -> None:
    config = load_config(config_path)
    net = config["network"]
    host = net["rpi_host"]
    cmd_port = int(net["cmd_port"])
    video_port = int(net["video_port"])

    ctx = zmq.Context()
    req_client = _ReqClient(ctx, host, cmd_port)

    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.CONFLATE, 1)
    sub.setsockopt(zmq.RCVHWM, 1)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.RCVTIMEO = 100
    sub.connect(f"tcp://{host}:{video_port}")

    kin = ManipulatorKinematics(config)
    vision = VisionPipeline(config, mock=mock)
    fsm = ManipulatorFSM(config, kin)

    logger.info("Host connected to RPi at %s (cmd=%d, video=%d, mock=%s)", host, cmd_port, video_port, mock)

    mock_triggered = False
    try:
        while True:
            frame: Optional[np.ndarray] = None
            try:
                jpg = sub.recv()
                arr = np.frombuffer(jpg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            except zmq.Again:
                pass

            # Fetch telemetry (also feeds RPi watchdog)
            telemetry = req_client.request({"cmd": "get_telemetry"})
            if telemetry is None:
                time.sleep(0.1)
                continue

            gesture = None
            detection = None
            person_detection = None
            hand_detected = False
            if frame is not None:
                if fsm.state == ArmState.LOOKOUT:
                    angles = telemetry.get("state", {}).get("angles", {})
                    lookout_pose = config["poses"]["LOOKOUT"]
                    base_deg = float(angles.get("base", fsm._current_joints.get("base", 0.0)))
                    cam_origin = kin.forward_kinematics(
                        base_deg,
                        float(angles.get("shoulder", lookout_pose["shoulder"])),
                        float(angles.get("elbow", lookout_pose["elbow"])),
                        float(angles.get("wrist_pitch", lookout_pose["wrist_pitch"])),
                    )
                    person_detection = vision.detect_person(frame)
                    gesture = vision.detect_pointing_gesture(
                        frame,
                        camera_origin_xyz=cam_origin,
                        base_deg=base_deg,
                    )
                    hand_detected = vision.hand_detected
                elif fsm.state in (ArmState.SLEW_SEARCH, ArmState.VISUAL_SERVO):
                    detection = vision.detect_target_object(frame)

            if mock and not mock_triggered and fsm.state == ArmState.LOOKOUT:
                gesture = PointingGestureResult(
                    table_target_xyz=(0.20, 0.04, 0.0),
                    palm_deliver_xyz=(0.18, -0.08, 0.18),
                    confidence=1.0,
                )
                hand_detected = True
                mock_triggered = True

            cmd = fsm.step(
                telemetry,
                gesture,
                detection,
                hand_detected=hand_detected,
                person_detection=person_detection,
            )
            if req_client.request(cmd) is None:
                time.sleep(0.1)
                continue

            if not no_gui and frame is not None:
                cv2.putText(frame, f"STATE: {fsm.state.name}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                if person_detection is not None:
                    vision.draw_person_overlay(frame, person_detection)
                if fsm.state == ArmState.LOOKOUT or gesture is not None:
                    vision.draw_gesture_overlay(frame, gesture)
                if detection is not None:
                    x1, y1, x2, y2 = detection.bbox
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.imshow("6-DOF Manipulator Vision", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            time.sleep(0.02)
    except KeyboardInterrupt:
        logger.info("Interrupted by user; requesting safe PARK shutdown.")
    finally:
        try:
            req_client.request({"cmd": "shutdown"})
        except Exception:
            pass
        vision.close()
        if not no_gui:
            cv2.destroyAllWindows()
        req_client.close()
        sub.close(linger=0)
        ctx.term()


def main() -> None:
    parser = argparse.ArgumentParser(description="6-DOF Manipulator Compute Host")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--mock", action="store_true", help="Simulate gesture & vision")
    parser.add_argument("--no-gui", action="store_true", help="Disable OpenCV preview window")
    args = parser.parse_args()
    run_host(args.config, mock=args.mock, no_gui=args.no_gui)


if __name__ == "__main__":
    main()
