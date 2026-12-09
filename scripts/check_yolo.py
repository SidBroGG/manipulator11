"""Interactive diagnostic script to test YOLO object detection on live camera frames."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import load_config  # noqa: E402
from host_brain.vision import VisionPipeline  # noqa: E402


def _open_zmq_stream(host: str, video_port: int) -> Tuple[zmq.Context, zmq.Socket]:
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.CONFLATE, 1)
    sub.setsockopt(zmq.RCVHWM, 1)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(f"tcp://{host}:{video_port}")
    return ctx, sub


def _read_zmq_frame(sub: zmq.Socket) -> Optional[np.ndarray]:
    try:
        jpg = sub.recv(flags=zmq.NOBLOCK)
    except zmq.Again:
        return None
    arr = np.frombuffer(jpg, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test YOLO object recognition on live camera stream.")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold (default: 0.25)")
    parser.add_argument(
        "--webcam",
        type=int,
        default=None,
        help="Optional local webcam index (e.g. 0). If omitted, connects to RPi ZMQ video stream.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    vis_cfg = config.get("vision", {})
    model_name = vis_cfg.get("yolo_model", "yolo26n.pt")
    model_path = VisionPipeline._resolve_yolo_model_path(model_name)

    from ultralytics import YOLO  # type: ignore

    print(f"Loading YOLO model: {model_path} (conf >= {args.conf:.2f})...")
    yolo = YOLO(model_path)
    print("Model loaded. Press 'q' or Esc in the video window to exit.")

    cap: Optional[cv2.VideoCapture] = None
    ctx: Optional[zmq.Context] = None
    sub: Optional[zmq.Socket] = None

    if args.webcam is not None:
        cap = cv2.VideoCapture(args.webcam)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open webcam index {args.webcam}")
        print(f"Using local webcam #{args.webcam}")
    else:
        net = config["network"]
        host = net["rpi_host"]
        video_port = int(net["video_port"])
        ctx, sub = _open_zmq_stream(host, video_port)
        print(f"Subscribed to RPi video stream at tcp://{host}:{video_port}")

    last_summary: Optional[str] = None

    try:
        while True:
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    frame = None
            else:
                assert sub is not None
                frame = _read_zmq_frame(sub)

            if frame is None:
                time.sleep(0.01)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue

            results = yolo.predict(frame, verbose=False, conf=args.conf)
            detected_items: List[str] = []

            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                names = getattr(results[0], "names", None) or getattr(yolo, "names", {})
                for box in results[0].boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    cls_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)

                    detected_items.append(f"{cls_name} (id={cls_id}, conf={conf:.2f}, size={x2 - x1}x{y2 - y1})")
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"{cls_name} {conf:.2f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

            if detected_items:
                summary = "; ".join(detected_items)
                status_text = f"Detected: {len(detected_items)}"
                status_color = (0, 255, 0)
            else:
                summary = "Nothing recognized"
                status_text = "Nothing recognized"
                status_color = (0, 140, 255)

            if summary != last_summary:
                print(f"[YOLO] {summary}")
                last_summary = summary

            cv2.putText(frame, status_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2)
            cv2.imshow("YOLO Check", frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()
        if sub is not None:
            sub.close(linger=0)
        if ctx is not None:
            ctx.term()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
