"""Computer vision pipeline: MediaPipe Tasks HandLandmarker (VIDEO mode), ray-plane Z=0, and Visual Servoing."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore
import numpy as np

logger = logging.getLogger(__name__)

# Standard 21-point hand skeleton connections (avoids deprecated mp.solutions)
_HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (13, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass
class PointingGestureResult:
    table_target_xyz: Tuple[float, float, float]
    palm_deliver_xyz: Tuple[float, float, float]
    confidence: float
    ray_dir_xyz: Optional[Tuple[float, float, float]] = None
    cam_ray_xyz: Optional[Tuple[float, float, float]] = None
    target_base_deg: Optional[float] = None


@dataclass
class ObjectDetection:
    cx: float
    cy: float
    bbox: Tuple[int, int, int, int]
    error_px: Tuple[float, float]
    label: str = "object"


def _dist3(a: Any, b: Any) -> float:
    return math.sqrt(
        (float(a.x) - float(b.x)) ** 2
        + (float(a.y) - float(b.y)) ** 2
        + (float(a.z) - float(b.z)) ** 2
    )


def _is_finger_extended(lm: Sequence[Any], mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
    wrist = lm[0]
    mcp = lm[mcp_idx]
    pip = lm[pip_idx]
    tip = lm[tip_idx]

    if _dist3(wrist, tip) <= _dist3(wrist, pip) * 1.15:
        return False

    v1x, v1y, v1z = float(pip.x - mcp.x), float(pip.y - mcp.y), float(pip.z - mcp.z)
    v2x, v2y, v2z = float(tip.x - pip.x), float(tip.y - pip.y), float(tip.z - pip.z)
    n1 = math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
    n2 = math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
    if n1 < 1e-6 or n2 < 1e-6:
        return False
    cos_angle = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)
    return cos_angle > 0.5


def is_pointing_gesture(lm: Sequence[Any]) -> bool:
    """Return True only when index finger is extended and middle/ring/pinky are curled."""
    if len(lm) < 21:
        return False
    index_ext = _is_finger_extended(lm, 5, 6, 8)
    middle_ext = _is_finger_extended(lm, 9, 10, 12)
    ring_ext = _is_finger_extended(lm, 13, 14, 16)
    pinky_ext = _is_finger_extended(lm, 17, 18, 20)
    return index_ext and not (middle_ext or ring_ext or pinky_ext)


def intersect_ray_with_table_z0(
    origin: np.ndarray,
    direction: np.ndarray,
    min_dist: float = 0.05,
    max_dist: float = 1.5,
) -> Optional[Tuple[float, float, float]]:
    """Intersect 3D ray (origin + t * direction) with table plane Z = 0."""
    dz = float(direction[2])
    if abs(dz) < 1e-6:
        return None
    t = -float(origin[2]) / dz
    if t < min_dist or t > max_dist:
        return None
    hit = origin + t * direction
    return (float(hit[0]), float(hit[1]), 0.0)


class VisionPipeline:
    """Handles MediaPipe Tasks HandLandmarker (no mp.solutions) and YOLO26n / OpenCV object detection."""

    def __init__(self, config: Dict[str, Any], mock: bool = False) -> None:
        self.config = config
        self.mock = mock
        vis_cfg = config.get("vision", {})
        net_cfg = config.get("network", {})
        sensors_cfg = config.get("sensors", {})

        self.width = int(net_cfg.get("video_width", 640))
        self.height = int(net_cfg.get("video_height", 480))
        self.hfov_deg = float(vis_cfg.get("camera_hfov_deg", 54.0))
        self.vfov_deg = float(vis_cfg.get("camera_vfov_deg", 41.0))
        self.laser_offset_px = sensors_cfg.get("laser_offset_px", [0, 12])

        self._hand_landmarker = None
        self._yolo = None
        self._yolo_classes = vis_cfg.get("yolo_classes")
        self._yolo_conf = float(vis_cfg.get("yolo_conf", 0.25))
        self._person_conf = float(vis_cfg.get("person_conf", 0.4))
        self._gesture_confirm_frames = max(1, int(vis_cfg.get("gesture_confirm_frames", 4)))
        self._gesture_streak = 0
        self._origin_window: list[np.ndarray] = []
        self._ray_window: list[np.ndarray] = []
        self._cam_ray_window: list[Tuple[float, float, float]] = []
        self._wrist_x_window: list[float] = []
        self._last_ts_ms = 0
        self._last_hand_landmarks: Optional[list[Tuple[float, float]]] = None
        self._last_gesture_hit: Optional[Tuple[float, float, float]] = None
        self._last_gesture_status: str = ""
        self._last_cam_ray: Optional[Tuple[float, float, float]] = None
        self._last_target_base_deg: Optional[float] = None

        if not mock:
            self._init_mediapipe(vis_cfg.get("hand_landmarker_model", "models/hand_landmarker.task"))
            self._init_yolo(vis_cfg.get("yolo_model", "models/yolo26n.pt"))

    def _init_mediapipe(self, model_path: str) -> None:
        if not Path(model_path).exists():
            logger.warning("HandLandmarker model not found at %s; gesture detection disabled.", model_path)
            return
        try:
            import mediapipe as mp  # type: ignore

            BaseOptions = mp.tasks.BaseOptions
            HandLandmarker = mp.tasks.vision.HandLandmarker
            HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
            VisionRunningMode = mp.tasks.vision.RunningMode

            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=VisionRunningMode.VIDEO,
                num_hands=1,
            )
            self._hand_landmarker = HandLandmarker.create_from_options(options)
            self._mp = mp
            logger.info("Initialized MediaPipe Tasks HandLandmarker (VIDEO mode).")
        except Exception as exc:
            logger.warning("Failed to initialize MediaPipe HandLandmarker: %s", exc)

    @staticmethod
    def _resolve_yolo_model_path(model_name: str) -> str:
        """Ensure local/bare YOLO model names resolve inside the models/ directory."""
        if "://" in model_name:
            return model_name
        model_path = Path(model_name)
        if model_path.parent == Path("."):
            model_path = Path("models") / model_path
        model_path.parent.mkdir(parents=True, exist_ok=True)
        return str(model_path)

    def _init_yolo(self, model_name: str) -> None:
        resolved = self._resolve_yolo_model_path(model_name)
        try:
            from ultralytics import YOLO  # type: ignore

            self._yolo = YOLO(resolved)
            self._yolo_classes = self._resolve_yolo_classes(self._yolo_classes)
            logger.info("Loaded Ultralytics model %s.", resolved)
        except Exception as exc:
            logger.info("YOLO unavailable (%s); using OpenCV contour detector.", exc)

    def _resolve_yolo_classes(self, raw_classes: Any) -> Optional[list[int]]:
        """Normalize configured YOLO class IDs or names into integer class IDs."""
        if raw_classes is None or self._yolo is None:
            return None
        names = getattr(self._yolo, "names", None) or {}
        name_to_id = {
            str(name).strip().lower(): int(cls_id)
            for cls_id, name in names.items()
        }
        resolved: list[int] = []
        for item in raw_classes:
            if isinstance(item, int) and not isinstance(item, bool):
                resolved.append(item)
            elif isinstance(item, str):
                key = item.strip().lower().replace("_", " ")
                if key in name_to_id:
                    resolved.append(name_to_id[key])
                else:
                    logger.warning("Unknown YOLO class name in config: %r", item)
        return resolved

    @property
    def hand_detected(self) -> bool:
        """Return True if a hand was detected in the most recent frame."""
        return self._last_hand_landmarks is not None

    def _reset_gesture_window(self) -> None:
        self._gesture_streak = 0
        self._origin_window.clear()
        self._ray_window.clear()
        self._cam_ray_window.clear()
        self._wrist_x_window.clear()

    def detect_pointing_gesture(
        self,
        bgr_frame: np.ndarray,
        camera_origin_xyz: Tuple[float, float, float] = (0.18, 0.0, 0.28),
        base_deg: float = 0.0,
        camera_pitch_deg: float = -5.0,
    ) -> Optional[PointingGestureResult]:
        """Detect pointing finger via MediaPipe Tasks HandLandmarker and intersect ray with Z=0."""
        self._last_hand_landmarks = None
        self._last_gesture_hit = None
        self._last_gesture_status = ""
        self._last_cam_ray = None
        self._last_target_base_deg = None
        if self._hand_landmarker is None or cv2 is None:
            self._reset_gesture_window()
            return None

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        ts_ms = max(self._last_ts_ms + 1, time.monotonic_ns() // 1_000_000)
        self._last_ts_ms = ts_ms

        result = self._hand_landmarker.detect_for_video(mp_image, ts_ms)
        if not result.hand_landmarks:
            self._reset_gesture_window()
            return None

        lm = result.hand_landmarks[0]
        self._last_hand_landmarks = [(float(p.x), float(p.y)) for p in lm]

        wlm = None
        if getattr(result, "hand_world_landmarks", None):
            wlm = result.hand_world_landmarks[0]

        gesture_lm = wlm if (wlm is not None and len(wlm) >= 21) else lm
        if not is_pointing_gesture(gesture_lm):
            self._reset_gesture_window()
            self._last_gesture_status = "not_pointing"
            return None

        # Index finger: MCP (5) -> TIP (8), Wrist (0)
        mcp = lm[5]
        tip = lm[8]
        wrist = lm[0]

        tx_scale = 2.0 * math.tan(math.radians(self.hfov_deg) / 2.0)
        ty_scale = 2.0 * math.tan(math.radians(self.vfov_deg) / 2.0)

        # Estimate hand depth Z_c (meters from camera) using metric palm size vs angular span
        z_cam_dist = 0.70
        if wlm is not None and len(wlm) >= 18:
            sum_world_xy = 0.0
            sum_ang = 0.0
            for i, j in ((0, 5), (0, 9), (0, 17), (5, 17)):
                du = (float(lm[j].x) - float(lm[i].x)) * tx_scale
                dv = (float(lm[j].y) - float(lm[i].y)) * ty_scale
                sum_ang += math.hypot(du, dv)
                sum_world_xy += math.hypot(
                    float(wlm[j].x) - float(wlm[i].x),
                    float(wlm[j].y) - float(wlm[i].y),
                )
            if sum_ang > 1e-4 and sum_world_xy > 1e-4:
                z_cam_dist = max(0.25, min(2.0, sum_world_xy / sum_ang))
        else:
            du = (float(lm[9].x) - float(lm[0].x)) * tx_scale
            dv = (float(lm[9].y) - float(lm[0].y)) * ty_scale
            d_ang = math.hypot(du, dv)
            if d_ang > 1e-4:
                z_cam_dist = max(0.25, min(2.0, 0.09 / d_ang))

        # Camera-space pointing vector
        if wlm is not None and len(wlm) >= 9:
            dx_cam = float(wlm[8].x) - float(wlm[5].x)
            dy_cam = float(wlm[8].y) - float(wlm[5].y)
            dz_cam = float(wlm[8].z) - float(wlm[5].z)
        else:
            dx_cam = (float(tip.x) - float(mcp.x)) * tx_scale
            dy_cam = (float(tip.y) - float(mcp.y)) * ty_scale
            dz_cam = (float(tip.z) - float(mcp.z)) * tx_scale

        # Rotate camera-space ray and finger origin into world frame
        b = math.radians(base_deg)
        a3 = math.radians(camera_pitch_deg)
        cb, sb = math.cos(b), math.sin(b)
        ca, sa = math.cos(a3), math.sin(a3)

        x_cam_w = np.array([sb, -cb, 0.0], dtype=float)
        y_cam_w = np.array([sa * cb, sa * sb, -ca], dtype=float)
        z_cam_w = np.array([ca * cb, ca * sb, sa], dtype=float)

        ray_dir = dx_cam * x_cam_w + dy_cam * y_cam_w + dz_cam * z_cam_w
        norm = np.linalg.norm(ray_dir)
        if norm < 1e-6:
            self._reset_gesture_window()
            self._last_gesture_status = "ray_missed"
            return None
        ray_dir = ray_dir / norm

        cam_norm = math.sqrt(dx_cam * dx_cam + dy_cam * dy_cam + dz_cam * dz_cam)
        if cam_norm > 1e-6:
            cam_ray = (dx_cam / cam_norm, dy_cam / cam_norm, dz_cam / cam_norm)
            self._last_cam_ray = cam_ray
        else:
            cam_ray = (0.0, 0.0, 0.0)

        u_mcp = (float(mcp.x) - 0.5) * tx_scale
        v_mcp = (float(mcp.y) - 0.5) * ty_scale
        cam_origin = np.array(camera_origin_xyz, dtype=float)
        finger_origin = (
            cam_origin
            + (u_mcp * z_cam_dist) * x_cam_w
            + (v_mcp * z_cam_dist) * y_cam_w
            + z_cam_dist * z_cam_w
        )

        # Check direction stability across the confirmation window (<= 25 deg spread)
        if self._ray_window:
            ref_ray = np.median(np.stack(self._ray_window), axis=0)
            ref_norm = float(np.linalg.norm(ref_ray))
            if ref_norm > 1e-6:
                cos_sim = float(np.dot(ray_dir, ref_ray / ref_norm))
                if cos_sim < math.cos(math.radians(25.0)):
                    self._reset_gesture_window()

        self._origin_window.append(finger_origin)
        self._ray_window.append(ray_dir)
        self._cam_ray_window.append(cam_ray)
        self._wrist_x_window.append(float(wrist.x))
        self._gesture_streak = len(self._ray_window)

        if self._gesture_streak < self._gesture_confirm_frames:
            self._last_gesture_status = f"confirming ({self._gesture_streak}/{self._gesture_confirm_frames})"
            return None

        med_origin = np.median(np.stack(self._origin_window), axis=0)
        med_ray = np.median(np.stack(self._ray_window), axis=0)
        med_norm = float(np.linalg.norm(med_ray))
        if med_norm < 1e-6:
            self._reset_gesture_window()
            self._last_gesture_status = "ray_missed"
            return None
        med_ray = med_ray / med_norm

        med_cam_ray = tuple(
            float(v) for v in np.median(np.array(self._cam_ray_window, dtype=float), axis=0)
        )
        med_wrist_x = float(np.median(np.array(self._wrist_x_window, dtype=float)))

        hit = intersect_ray_with_table_z0(med_origin, med_ray, min_dist=0.05, max_dist=2.5)
        if hit is None:
            self._reset_gesture_window()
            self._last_gesture_status = "ray_missed"
            return None

        raw_hit = hit
        r_hit = math.hypot(hit[0], hit[1])
        if r_hit > 0.55:
            # Monocular Z from hand_world_landmarks can point away from the camera, sending the
            # Z=0 intersection far past the workspace. Compute target_base_deg from hand bearing
            # and full-range 2D finger vector within stepper soft limits.
            stepper_cfg = self.config.get("stepper", {})
            geom_cfg = self.config.get("geometry", {})
            min_base = float(stepper_cfg.get("min_angle_deg", -90.0))
            max_base = float(stepper_cfg.get("max_angle_deg", 90.0))
            hand_bearing_deg = math.degrees(math.atan2(med_origin[1], med_origin[0]))
            lead_deg = math.degrees(math.atan2(-med_cam_ray[0], max(1e-3, med_cam_ray[1])))
            proj_base_deg = max(min_base, min(max_base, hand_bearing_deg + lead_deg))
            proj_rad = math.radians(proj_base_deg)
            r_ws = max(0.28, min(0.36, float(geom_cfg.get("L1_m", 0.135)) + float(geom_cfg.get("L2_m", 0.138)) + 0.03))
            hit = (r_ws * math.cos(proj_rad), r_ws * math.sin(proj_rad), 0.0)
            inward = np.array([hit[0] - med_origin[0], hit[1] - med_origin[1], -med_origin[2]], dtype=float)
            in_norm = float(np.linalg.norm(inward))
            if in_norm > 1e-6:
                med_ray = inward / in_norm

        target_base_deg = math.degrees(math.atan2(hit[1], hit[0]))
        self._last_target_base_deg = target_base_deg
        self._last_gesture_hit = hit
        self._last_gesture_status = "hit"
        self._last_cam_ray = med_cam_ray
        self._reset_gesture_window()

        logger.info(
            "Pointing gesture confirmed: base=%.1f cam_pitch=%.1f z_cam=%.2fm origin=(%.3f,%.3f,%.3f) "
            "cam_ray=%s ray=(%.3f,%.3f,%.3f) raw_hit=(%.3f,%.3f,%.3f) hit=(%.3f,%.3f,%.3f) target_base=%.1f",
            base_deg,
            camera_pitch_deg,
            z_cam_dist,
            med_origin[0],
            med_origin[1],
            med_origin[2],
            tuple(round(v, 2) for v in med_cam_ray),
            med_ray[0],
            med_ray[1],
            med_ray[2],
            raw_hit[0],
            raw_hit[1],
            raw_hit[2],
            hit[0],
            hit[1],
            hit[2],
            target_base_deg,
        )

        local_dx = 0.05
        local_dy = -(med_wrist_x - 0.5) * 0.3
        palm_xyz = (
            float(cam_origin[0] + local_dx * cb - local_dy * sb),
            float(cam_origin[1] + local_dx * sb + local_dy * cb),
            0.18,
        )
        return PointingGestureResult(
            table_target_xyz=hit,
            palm_deliver_xyz=palm_xyz,
            confidence=0.9,
            ray_dir_xyz=(float(med_ray[0]), float(med_ray[1]), float(med_ray[2])),
            cam_ray_xyz=med_cam_ray,
            target_base_deg=target_base_deg,
        )

    def _is_person_box(self, box: Any, names: Any) -> bool:
        cls_attr = getattr(box, "cls", None)
        if cls_attr is None or len(cls_attr) == 0:
            return False
        cls_val = cls_attr[0]
        cls_id = int(cls_val.item()) if hasattr(cls_val, "item") else int(cls_val)
        if isinstance(names, dict):
            return str(names.get(cls_id, "")).strip().lower() == "person"
        return cls_id == 0

    def detect_target_objects(self, bgr_frame: np.ndarray) -> list[ObjectDetection]:
        """Detect all candidate graspable objects using YOLO26n (excluding 'person') or OpenCV fallback."""
        target_x = self.width / 2.0 + float(self.laser_offset_px[0])
        target_y = self.height / 2.0 + float(self.laser_offset_px[1])
        detections: list[ObjectDetection] = []

        person_boxes: list[Tuple[int, int, int, int]] = []
        if self._yolo is not None:
            predict_classes = self._yolo_classes
            if predict_classes is not None and 0 not in predict_classes:
                predict_classes = [0, *predict_classes]
            results = self._yolo.predict(
                bgr_frame,
                verbose=False,
                conf=self._yolo_conf,
                classes=predict_classes,
            )
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                names = getattr(results[0], "names", None) or getattr(self._yolo, "names", None)
                for box in results[0].boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    if self._is_person_box(box, names):
                        person_boxes.append((x1, y1, x2, y2))
                        continue
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    detections.append(
                        ObjectDetection(
                            cx=cx,
                            cy=cy,
                            bbox=(x1, y1, x2, y2),
                            error_px=(cx - target_x, cy - target_y),
                            label="yolo_obj",
                        )
                    )
            if detections:
                return detections

        if cv2 is None or bgr_frame is None or bgr_frame.size == 0:
            return detections

        # OpenCV CIE Lab contrast fallback: Euclidean distance from median border color
        h, w = bgr_frame.shape[:2]
        lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
        border = max(4, min(h, w) // 20)
        jaw_mask_y = int(h * 0.90)
        border_samples = np.concatenate(
            [
                lab[:border, :, :].reshape(-1, 3),
                lab[:jaw_mask_y, :border, :].reshape(-1, 3),
                lab[:jaw_mask_y, -border:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        median_lab = np.median(border_samples, axis=0).astype(np.float32)
        dist = np.linalg.norm(lab.astype(np.float32) - median_lab, axis=2)
        mask = (dist > 28.0).astype(np.uint8) * 255
        # Mask out narrow bottom strip where gripper jaws may enter the frame
        mask[jaw_mask_y:, :] = 0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return detections

        max_area = 0.35 * float(h * w)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if area < 200.0:
                break
            if area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            cx, cy = x + bw / 2.0, y + bh / 2.0
            if any(px1 <= cx <= px2 and py1 <= cy <= py2 for px1, py1, px2, py2 in person_boxes):
                continue
            detections.append(
                ObjectDetection(
                    cx=cx,
                    cy=cy,
                    bbox=(x, y, x + bw, y + bh),
                    error_px=(cx - target_x, cy - target_y),
                    label="cv_obj",
                )
            )
        return detections

    def detect_target_object(self, bgr_frame: np.ndarray) -> Optional[ObjectDetection]:
        """Detect graspable object using YOLO26n (excluding 'person') or OpenCV fallback."""
        detections = self.detect_target_objects(bgr_frame)
        return detections[0] if detections else None

    def detect_target_in_roi(
        self,
        bgr_frame: np.ndarray,
        last_bbox: Tuple[int, int, int, int],
        template_bgr: Optional[np.ndarray] = None,
    ) -> Optional[ObjectDetection]:
        """Local OpenCV fallback in ROI around last_bbox when YOLO returns empty at close range."""
        if cv2 is None or bgr_frame is None or bgr_frame.size == 0:
            return None

        frame_h, frame_w = bgr_frame.shape[:2]
        lx1, ly1, lx2, ly2 = [int(v) for v in last_bbox]
        bw = max(1, lx2 - lx1)
        bh = max(1, ly2 - ly1)
        margin = max(40, int(0.5 * max(bw, bh)))
        rx1 = max(0, lx1 - margin)
        ry1 = max(0, ly1 - margin)
        rx2 = min(frame_w, lx2 + margin)
        ry2 = min(frame_h, ly2 + margin)
        if rx2 - rx1 < 8 or ry2 - ry1 < 8:
            return None

        roi = bgr_frame[ry1:ry2, rx1:rx2]
        roi_h, roi_w = roi.shape[:2]
        target_x = frame_w / 2.0 + float(self.laser_offset_px[0])
        target_y = frame_h / 2.0 + float(self.laser_offset_px[1])

        if (
            template_bgr is not None
            and template_bgr.size > 0
            and template_bgr.shape[0] >= 8
            and template_bgr.shape[1] >= 8
            and template_bgr.shape[0] <= roi_h
            and template_bgr.shape[1] <= roi_w
        ):
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            tmpl_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
            if float(tmpl_gray.std()) > 5.0:
                res = cv2.matchTemplate(roi_gray, tmpl_gray, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val >= 0.50:
                    tw, th = template_bgr.shape[1], template_bgr.shape[0]
                    bx1 = rx1 + int(max_loc[0])
                    by1 = ry1 + int(max_loc[1])
                    bx2 = bx1 + tw
                    by2 = by1 + th
                    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                    return ObjectDetection(
                        cx=cx,
                        cy=cy,
                        bbox=(bx1, by1, bx2, by2),
                        error_px=(cx - target_x, cy - target_y),
                        label="cv_roi",
                    )

        # Contour fallback inside ROI: try saturated HSV first, then Canny edges
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask_hsv = cv2.inRange(hsv_roi, np.array([0, 50, 40]), np.array([180, 255, 255]))
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray_roi, (5, 5), 0), 40, 120)
        mask_edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)

        last_cx = (lx1 + lx2) / 2.0
        last_cy = (ly1 + ly2) / 2.0
        for mask in (mask_hsv, mask_edges):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_det: Optional[ObjectDetection] = None
            best_dist = float("inf")
            for contour in contours:
                if cv2.contourArea(contour) < 150:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                if w >= int(roi_w * 0.95) and h >= int(roi_h * 0.95):
                    continue
                bx1, by1 = rx1 + x, ry1 + y
                bx2, by2 = bx1 + w, by1 + h
                cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                dist = math.hypot(cx - last_cx, cy - last_cy)
                if dist < best_dist:
                    best_dist = dist
                    best_det = ObjectDetection(
                        cx=cx,
                        cy=cy,
                        bbox=(bx1, by1, bx2, by2),
                        error_px=(cx - target_x, cy - target_y),
                        label="cv_roi",
                    )
            if best_det is not None:
                return best_det

        return None

    def detect_person(self, bgr_frame: np.ndarray) -> Optional[ObjectDetection]:
        """Detect the most prominent person in the frame and return pixel error to frame center."""
        frame_h, frame_w = bgr_frame.shape[:2]
        target_x = frame_w / 2.0
        target_y = frame_h / 2.0

        if self._yolo is not None:
            results = self._yolo.predict(
                bgr_frame,
                verbose=False,
                conf=self._person_conf,
                classes=[0],
            )
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                best_box = None
                best_area = -1.0
                for box in results[0].boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    area = max(0, x2 - x1) * max(0, y2 - y1)
                    if area > best_area:
                        best_area = float(area)
                        best_box = (x1, y1, x2, y2)
                if best_box is not None and best_area > 0:
                    x1, y1, x2, y2 = best_box
                    cx = (x1 + x2) / 2.0
                    # Aim at upper torso / head level so both person and pointing hand stay in view
                    cy = y1 + (y2 - y1) * 0.35
                    return ObjectDetection(
                        cx=cx,
                        cy=cy,
                        bbox=(x1, y1, x2, y2),
                        error_px=(cx - target_x, cy - target_y),
                        label="person",
                    )

        return None

    def draw_person_overlay(
        self,
        bgr_frame: np.ndarray,
        person: Optional[ObjectDetection],
    ) -> None:
        """Draw detected person bounding box and focus point onto bgr_frame."""
        if cv2 is None or person is None:
            return
        x1, y1, x2, y2 = person.bbox
        color = (255, 200, 0)
        cv2.rectangle(bgr_frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(bgr_frame, (int(person.cx), int(person.cy)), 5, color, -1, cv2.LINE_AA)
        cv2.putText(
            bgr_frame,
            "PERSON LOCK",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    def draw_gesture_overlay(
        self,
        bgr_frame: np.ndarray,
        gesture: Optional[PointingGestureResult] = None,
    ) -> None:
        """Draw detected hand skeleton, pointing arrow, and ray-hit status onto bgr_frame."""
        if cv2 is None or not self._last_hand_landmarks:
            return

        h, w = bgr_frame.shape[:2]
        pts = [(int(x * w), int(y * h)) for x, y in self._last_hand_landmarks]
        hit = gesture.table_target_xyz if gesture is not None else self._last_gesture_hit
        if hit is not None:
            color = (0, 255, 0)
            target_b = (
                gesture.target_base_deg
                if (gesture is not None and gesture.target_base_deg is not None)
                else self._last_target_base_deg
            )
            base_str = f" b={target_b:.1f}deg" if target_b is not None else ""
            label = f"GESTURE: ({hit[0]:.2f}, {hit[1]:.2f})m{base_str}"
        elif self._last_gesture_status == "ray_missed":
            color = (0, 80, 255)
            label = "POINTING: ray missed table"
        else:
            color = (0, 165, 255)
            label = "HAND: show pointing gesture"

        for a, b in _HAND_CONNECTIONS:
            cv2.line(bgr_frame, pts[a], pts[b], (200, 200, 200), 1, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(bgr_frame, (px, py), 3, color, -1, cv2.LINE_AA)

        # Highlight index finger pointing vector (MCP=5 -> TIP=8)
        mcp_pt = pts[5]
        tip_pt = pts[8]
        ext_pt = (tip_pt[0] + (tip_pt[0] - mcp_pt[0]), tip_pt[1] + (tip_pt[1] - mcp_pt[1]))
        cv2.arrowedLine(bgr_frame, mcp_pt, ext_pt, color, 2, cv2.LINE_AA, tipLength=0.25)

        cv2.putText(bgr_frame, label, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cam_ray = (
            gesture.cam_ray_xyz
            if (gesture is not None and gesture.cam_ray_xyz is not None)
            else self._last_cam_ray
        )
        if cam_ray is not None:
            ray_label = f"CAM_RAY: ({cam_ray[0]:+.2f}, {cam_ray[1]:+.2f}, {cam_ray[2]:+.2f})"
            cv2.putText(bgr_frame, ray_label, (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    def close(self) -> None:
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()
