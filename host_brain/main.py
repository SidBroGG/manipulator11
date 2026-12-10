"""Compute-host main loop: ZMQ client (REQ + SUB CONFLATE=1), VisionPipeline, and ManipulatorFSM."""

from __future__ import annotations

import argparse
import logging
import math
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import zmq

from common import ResilientReqClient, load_config
from host_brain.fsm import ArmState, ManipulatorFSM
from host_brain.kinematics import ManipulatorKinematics
from host_brain.vision import PointingGestureResult, VisionPipeline

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("host_brain")


def run_host(config_path: str, mock: bool = False, no_gui: bool = False) -> None:
    config = load_config(config_path)
    net = config["network"]
    host = net["rpi_host"]
    cmd_port = int(net["cmd_port"])
    video_port = int(net["video_port"])

    ctx = zmq.Context()
    req_client = ResilientReqClient(ctx, host, cmd_port)

    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.CONFLATE, 1)
    sub.setsockopt(zmq.RCVHWM, 1)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(f"tcp://{host}:{video_port}")

    kin = ManipulatorKinematics(config)
    vision = VisionPipeline(config, mock=mock)
    fsm = ManipulatorFSM(config, kin)

    logger.info("Host connected to RPi at %s (cmd=%d, video=%d, mock=%s)", host, cmd_port, video_port, mock)

    mock_triggered = False
    telemetry: Optional[Dict[str, Any]] = None
    lookout_frame_idx = 0
    last_servo_bbox: Optional[Tuple[int, int, int, int]] = None
    last_servo_template: Optional[np.ndarray] = None
    no_frame_interval_s = max(0.02, 1.0 / max(1.0, float(net.get("video_fps", 20))))
    last_no_frame_req_at = 0.0
    try:
        while True:
            if telemetry is None:
                telemetry = req_client.request({"cmd": "ping"})
                if telemetry is None:
                    time.sleep(0.1)
                    continue

            frame: Optional[np.ndarray] = None
            try:
                jpg = sub.recv(flags=zmq.NOBLOCK)
                arr = np.frombuffer(jpg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            except zmq.Again:
                pass

            gesture = None
            detection = None
            person_detection = None
            hand_detected = False
            raw_detection_count: Optional[int] = None
            if frame is not None:
                if fsm.state == ArmState.LOOKOUT:
                    angles = telemetry.get("state", {}).get("angles", {})
                    lookout_pose = config["poses"]["LOOKOUT"]
                    base_deg = float(angles.get("base", fsm._current_joints.get("base", 0.0)))
                    shoulder_deg = float(angles.get("shoulder", lookout_pose["shoulder"]))
                    elbow_deg = float(angles.get("elbow", lookout_pose["elbow"]))
                    wrist_pitch_deg = float(angles.get("wrist_pitch", lookout_pose["wrist_pitch"]))
                    cam_origin = kin.camera_forward_kinematics(
                        base_deg,
                        shoulder_deg,
                        elbow_deg,
                        wrist_pitch_deg,
                    )
                    cam_pitch_deg = kin.camera_pitch(shoulder_deg, elbow_deg, wrist_pitch_deg)
                    gesture = vision.detect_pointing_gesture(
                        frame,
                        camera_origin_xyz=cam_origin,
                        base_deg=base_deg,
                        camera_pitch_deg=cam_pitch_deg,
                    )
                    hand_detected = vision.hand_detected
                    if not hand_detected and (lookout_frame_idx % 4 == 0):
                        person_detection = vision.detect_person(frame)
                    lookout_frame_idx += 1
                elif fsm.state == ArmState.SLEW_SEARCH:
                    candidates = vision.detect_target_objects(frame)
                    raw_detection_count = len(candidates)
                    detection = fsm.select_best_detection(telemetry, candidates)
                elif fsm.state == ArmState.VISUAL_SERVO:
                    candidates = vision.detect_target_objects(frame)
                    if candidates:
                        detection = min(
                            candidates,
                            key=lambda d: math.hypot(d.error_px[0], d.error_px[1]),
                        )
                        last_servo_bbox = detection.bbox
                        x1, y1, x2, y2 = detection.bbox
                        if x2 > x1 and y2 > y1:
                            last_servo_template = frame[max(0, y1):y2, max(0, x1):x2].copy()
                    elif last_servo_bbox is not None:
                        detection = vision.detect_target_in_roi(
                            frame, last_servo_bbox, template_bgr=last_servo_template
                        )
                        if detection is not None:
                            last_servo_bbox = detection.bbox

            if mock and not mock_triggered and fsm.state == ArmState.LOOKOUT:
                gesture = PointingGestureResult(
                    table_target_xyz=(0.28, 0.04, 0.0),
                    palm_deliver_xyz=(0.24, -0.08, 0.18),
                    confidence=1.0,
                    ray_dir_xyz=(0.7, 0.1, -0.7),
                    target_base_deg=math.degrees(math.atan2(0.04, 0.28)),
                )
                hand_detected = True
                mock_triggered = True

            if frame is None:
                if not no_gui and (cv2.waitKey(1) & 0xFF == ord("q")):
                    break
                now = time.monotonic()
                if (now - last_no_frame_req_at) < no_frame_interval_s and gesture is None:
                    time.sleep(0.01)
                    continue
                last_no_frame_req_at = now

            cmd = fsm.step(
                telemetry,
                gesture,
                detection,
                hand_detected=hand_detected,
                person_detection=person_detection,
                raw_detection_count=raw_detection_count,
            )
            if fsm.state != ArmState.VISUAL_SERVO:
                last_servo_bbox = None
                last_servo_template = None
            resp = req_client.request(cmd)
            if resp is None:
                telemetry = None
                time.sleep(0.1)
                continue
            telemetry = resp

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
