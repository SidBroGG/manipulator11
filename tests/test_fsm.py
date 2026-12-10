"""Unit tests for ManipulatorFSM, VisionPipeline, and Rangefinder."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from host_brain.fsm import ArmState, ManipulatorFSM
from host_brain.kinematics import ManipulatorKinematics
from host_brain.vision import ObjectDetection, PointingGestureResult, VisionPipeline, is_pointing_gesture
from rpi_client.sensors import Rangefinder

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _make_hand_landmarks(extended_fingers: set[str]) -> list[SimpleNamespace]:
    pts = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    pts[0] = SimpleNamespace(x=0.5, y=0.2, z=0.0)
    finger_defs = {
        "index": (5, 6, 7, 8, 0.42),
        "middle": (9, 10, 11, 12, 0.48),
        "ring": (13, 14, 15, 16, 0.54),
        "pinky": (17, 18, 19, 20, 0.60),
    }
    for name, (mcp, pip, dip, tip, x) in finger_defs.items():
        pts[mcp] = SimpleNamespace(x=x, y=0.40, z=0.0)
        pts[pip] = SimpleNamespace(x=x, y=0.52, z=0.0)
        if name in extended_fingers:
            pts[dip] = SimpleNamespace(x=x, y=0.62, z=0.0)
            pts[tip] = SimpleNamespace(x=x, y=0.72, z=0.0)
        else:
            pts[dip] = SimpleNamespace(x=x, y=0.46, z=0.0)
            pts[tip] = SimpleNamespace(x=x, y=0.38, z=0.0)
    return pts


def _make_pointing_frame_landmarks(
    vision: VisionPipeline,
    dx_cam: float,
    dy_cam: float,
    dz_cam: float,
    z_c: float = 0.50,
    x_c: float = 0.0,
    y_c: float = 0.0,
) -> tuple[list[SimpleNamespace], list[SimpleNamespace]]:
    tx_scale = 2.0 * math.tan(math.radians(vision.hfov_deg) / 2.0)
    ty_scale = 2.0 * math.tan(math.radians(vision.vfov_deg) / 2.0)
    mcp_x_img = 0.5 + (x_c / z_c) / tx_scale
    mcp_y_img = 0.5 + (y_c / z_c) / ty_scale

    lm = [SimpleNamespace(x=mcp_x_img, y=mcp_y_img, z=0.0) for _ in range(21)]
    wlm = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)]

    wlm[0] = SimpleNamespace(x=0.0, y=-0.09, z=0.0)
    lm[0] = SimpleNamespace(x=mcp_x_img, y=mcp_y_img + (-0.09 / z_c) / ty_scale, z=0.0)
    wlm[9] = SimpleNamespace(x=-0.03, y=0.0, z=0.0)
    lm[9] = SimpleNamespace(x=mcp_x_img + (-0.03 / z_c) / tx_scale, y=mcp_y_img, z=0.0)
    wlm[17] = SimpleNamespace(x=-0.06, y=0.02, z=0.0)
    lm[17] = SimpleNamespace(x=mcp_x_img + (-0.06 / z_c) / tx_scale, y=mcp_y_img + (0.02 / z_c) / ty_scale, z=0.0)

    scale = 0.08 / max(1e-6, math.sqrt(dx_cam**2 + dy_cam**2 + dz_cam**2))
    dx, dy, dz = dx_cam * scale, dy_cam * scale, dz_cam * scale
    wlm[5] = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    wlm[6] = SimpleNamespace(x=dx * 0.5, y=dy * 0.5, z=dz * 0.5)
    wlm[8] = SimpleNamespace(x=dx, y=dy, z=dz)
    for idx, f in ((6, 0.5), (8, 1.0)):
        zc_i = z_c + dz * f
        lm[idx] = SimpleNamespace(
            x=0.5 + ((x_c + dx * f) / zc_i) / tx_scale,
            y=0.5 + ((y_c + dy * f) / zc_i) / ty_scale,
            z=dz * f,
        )

    for mcp_i, pip_i, tip_i in ((9, 10, 12), (13, 14, 16), (17, 18, 20)):
        wlm[pip_i] = SimpleNamespace(x=wlm[mcp_i].x, y=wlm[mcp_i].y + 0.02, z=0.0)
        wlm[tip_i] = SimpleNamespace(x=wlm[mcp_i].x, y=wlm[mcp_i].y - 0.03, z=0.0)
        lm[pip_i] = SimpleNamespace(x=lm[mcp_i].x, y=lm[mcp_i].y + 0.04, z=0.0)
        lm[tip_i] = SimpleNamespace(x=lm[mcp_i].x, y=lm[mcp_i].y - 0.02, z=0.0)

    return lm, wlm


class TestFSMAndVision(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = _load_config()
        self.kin = ManipulatorKinematics(self.cfg)
        self.fsm = ManipulatorFSM(self.cfg, self.kin)

    def test_laser_grasp_completes_after_shoulder_lift(self) -> None:
        self.fsm.transition(ArmState.LASER_GRASP)

        cmd = self.fsm.step({"distance_mm": 150.0}, None, None)
        self.assertEqual(cmd["cmd"], "set_joints")
        self.assertEqual(self.fsm.state, ArmState.LASER_GRASP)

        self.fsm.step({"distance_mm": 50.0}, None, None)
        self.assertEqual(self.fsm.state, ArmState.LASER_GRASP)
        self.assertEqual(self.fsm._grasp_step, 1)

        # Must not advance to lift before gripper reaches close_angle_deg + 0.25s hold (or 2.0s timeout)
        self.fsm._state_entered_at -= 1.0
        self.fsm.step({"distance_mm": 50.0, "state": {"angles": {"gripper": 20.0}}}, None, None)
        self.assertEqual(self.fsm._grasp_step, 1)

        # Gripper reaches close_angle_deg -> starts 0.25s hold, then advances on next tick after 0.25s
        close_deg = float(self.cfg["servos"]["gripper"]["close_angle_deg"])
        self.assertEqual(close_deg, 80.0)
        self.fsm.step({"distance_mm": 50.0, "state": {"angles": {"gripper": close_deg}}}, None, None)
        self.assertEqual(self.fsm._grasp_step, 1)
        self.fsm._grasp_close_reached_at -= 0.3
        self.fsm.step({"distance_mm": 50.0, "state": {"angles": {"gripper": close_deg}}}, None, None)
        self.assertEqual(self.fsm._grasp_step, 2)

        # Must wait for shoulder lift telemetry before transitioning to DELIVER
        cmd_lift = self.fsm.step({"distance_mm": 50.0, "state": {"angles": {"shoulder": 70.0}}}, None, None)
        self.assertEqual(self.fsm.state, ArmState.LASER_GRASP)
        lookout_sh = float(self.cfg["poses"]["LOOKOUT"]["shoulder"])
        self.assertEqual(cmd_lift["joints"]["shoulder"], lookout_sh)

        self.fsm.step({"distance_mm": 50.0, "state": {"angles": {"shoulder": lookout_sh}}}, None, None)
        self.assertEqual(self.fsm.state, ArmState.DELIVER)

    def test_laser_grasp_aborts_safely_when_distance_is_none(self) -> None:
        self.fsm.transition(ArmState.LASER_GRASP)
        cmd = self.fsm.step({"distance_mm": None}, None, None)
        self.assertEqual(cmd, {"cmd": "move_pose", "pose": "LOOKOUT"})
        self.assertEqual(self.fsm.state, ArmState.LOOKOUT)

    def test_laser_grasp_times_out_if_distance_never_reaches_target(self) -> None:
        self.fsm.target_table_xyz = (0.25, 0.0, 0.0)
        self.fsm.target_ray_dir = (0.7, 0.0, -0.7)
        self.fsm.deliver_palm_xyz = (0.20, -0.08, 0.18)
        self.fsm.transition(ArmState.LASER_GRASP)
        ik = self.kin.inverse_kinematics(0.25, 0.0, 0.16, pitch_deg=-60.0)
        far_angles = ik.to_dict()
        # First tick initializes _grasp_xyz and dynamic _grasp_timeout_s
        self.fsm.step({"distance_mm": 350.0, "state": {"angles": far_angles}}, None, None)
        self.assertGreaterEqual(self.fsm._grasp_timeout_s, 4.5)

        # Exceed dynamic timeout while still above target_z and outside grasp_dist_mm
        self.fsm._state_entered_at -= self.fsm._grasp_timeout_s + 0.5
        cmd_timeout = self.fsm.step({"distance_mm": 350.0, "state": {"angles": far_angles}}, None, None)
        self.assertEqual(cmd_timeout["cmd"], "set_joints")
        self.assertTrue(self.fsm._grasp_aborting)
        self.assertEqual(self.fsm._grasp_step, 2)
        self.assertEqual(self.fsm.state, ArmState.LASER_GRASP)

        # Next tick in _grasp_step == 2 lifts shoulder to LOOKOUT["shoulder"]
        cmd_lift = self.fsm.step({"distance_mm": 350.0, "state": {"angles": far_angles}}, None, None)
        self.assertEqual(cmd_lift["cmd"], "set_joints")
        self.assertEqual(cmd_lift["joints"]["shoulder"], float(self.cfg["poses"]["LOOKOUT"]["shoulder"]))
        self.assertEqual(self.fsm.state, ArmState.LASER_GRASP)

        # Once shoulder reaches LOOKOUT["shoulder"], FSM clears targets and transitions to LOOKOUT (not DELIVER)
        lifted_angles = dict(cmd_lift["joints"])
        self.fsm.step({"distance_mm": 350.0, "state": {"angles": lifted_angles}}, None, None)
        self.assertEqual(self.fsm.state, ArmState.LOOKOUT)
        self.assertIsNone(self.fsm.target_table_xyz)
        self.assertIsNone(self.fsm.target_ray_dir)
        self.assertIsNone(self.fsm.deliver_palm_xyz)

    def test_laser_grasp_descent_scales_with_dt(self) -> None:
        self.fsm.transition(ArmState.LASER_GRASP)
        ik = self.kin.inverse_kinematics(0.28, 0.0, 0.14, pitch_deg=-60.0)
        telemetry = {"distance_mm": 150.0, "state": {"angles": ik.to_dict()}}
        self.fsm.step(telemetry, None, None)
        z0 = self.fsm._grasp_xyz[2]
        self.fsm._last_grasp_tick -= 0.1
        self.fsm.step(telemetry, None, None)
        z1 = self.fsm._grasp_xyz[2]
        expected_drop = self.fsm._grasp_descent_speed_m_s * 0.1
        self.assertAlmostEqual(z0 - z1, expected_drop, places=3)

    def test_laser_grasp_aligns_gripper_tip_with_camera_target_and_descends(self) -> None:
        # Place camera at r_cam=0.22, z_cam=0.22, cam_pitch=-75deg looking at table object
        ik_cam = self.kin.inverse_kinematics_camera(0.22, 0.0, 0.22, cam_pitch_deg=-75.0)
        cam_joints = ik_cam.to_dict()
        fx_tip, _, fz_tip = self.kin.forward_kinematics(
            cam_joints["base"], cam_joints["shoulder"], cam_joints["elbow"], cam_joints["wrist_pitch"]
        )
        # Distance from camera (z=0.22) along -75deg to table (z=0.0) is ~0.228m (228mm)
        dist_mm = 228.0
        self.fsm.transition(ArmState.LASER_GRASP)
        telemetry = {"distance_mm": dist_mm, "state": {"angles": cam_joints}}
        cmd1 = self.fsm.step(telemetry, None, None)
        self.assertEqual(self.fsm._grasp_step, 0)
        self.assertIsNotNone(self.fsm._grasp_xyz)
        self.assertIsNotNone(self.fsm._grasp_target_xyz)
        # Diagonal descent starts at current gripper tip (fx_tip) and targets shifted XY (> fx_tip + 0.05)
        self.assertAlmostEqual(self.fsm._grasp_xyz[0], fx_tip, places=4)
        self.assertGreater(self.fsm._grasp_target_xyz[0], fx_tip + 0.05)
        # Must NOT close prematurely in mid-air before descending to target Z
        self.assertEqual(cmd1["joints"]["gripper"], float(self.cfg["poses"]["LOOKOUT"]["gripper"]))

        # Simulate reaching aligned XY and descending diagonally to target Z
        mid_x = None
        for idx in range(25):
            self.fsm._last_grasp_tick -= 0.1
            cmd = self.fsm.step({"distance_mm": dist_mm, "state": {"angles": self.fsm._current_joints}}, None, None)
            if idx == 3:
                mid_x = self.fsm._grasp_xyz[0]
            if self.fsm._grasp_step == 1:
                break
        self.assertIsNotNone(mid_x)
        self.assertGreater(mid_x, fx_tip)
        self.assertLess(mid_x, self.fsm._grasp_target_xyz[0])
        self.assertEqual(self.fsm._grasp_step, 1)
        self.assertGreater(self.fsm._grasp_xyz[0], fx_tip + 0.05)
        self.assertLessEqual(self.fsm._grasp_xyz[2], 0.036)
        cmd_close = self.fsm.step({"distance_mm": dist_mm, "state": {"angles": self.fsm._current_joints}}, None, None)
        self.assertEqual(cmd_close["joints"]["gripper"], float(self.cfg["servos"]["gripper"]["close_angle_deg"]))

    def test_lookout_scans_horizontally_until_hand_and_transitions_only_on_pointing_gesture(self) -> None:
        self.assertEqual(self.fsm.state, ArmState.LOOKOUT)

        self.fsm._last_lookout_tick -= 0.1
        cmd1 = self.fsm.step({"distance_mm": 200.0}, None, None, hand_detected=False)
        self.assertEqual(cmd1["cmd"], "set_joints")
        self.assertGreater(cmd1["joints"]["base"], 0.0)
        self.assertEqual(self.fsm.state, ArmState.LOOKOUT)

        self.fsm._scan_base_deg = self.fsm._scan_max_deg
        self.fsm._last_lookout_tick -= 0.1
        cmd_bound = self.fsm.step({"distance_mm": 200.0}, None, None, hand_detected=False)
        self.assertEqual(cmd_bound["joints"]["base"], self.fsm._scan_max_deg)
        self.assertEqual(self.fsm._scan_dir, -1.0)

        self.fsm._last_lookout_tick -= 0.1
        cmd_hand = self.fsm.step({"distance_mm": 200.0}, None, None, hand_detected=True)
        self.assertEqual(cmd_hand["joints"]["base"], self.fsm._scan_max_deg)
        self.assertEqual(self.fsm.state, ArmState.LOOKOUT)

        gesture = PointingGestureResult(
            table_target_xyz=(0.28, 0.04, 0.0),
            palm_deliver_xyz=(0.24, -0.08, 0.18),
            confidence=0.9,
        )
        self.fsm.step({"distance_mm": 200.0}, gesture, None, hand_detected=True)
        self.assertEqual(self.fsm.state, ArmState.SLEW_SEARCH)

    def test_is_pointing_gesture_rejects_non_pointing_hands(self) -> None:
        self.assertTrue(is_pointing_gesture(_make_hand_landmarks({"index"})))
        self.assertFalse(is_pointing_gesture(_make_hand_landmarks({"index", "middle", "ring", "pinky"})))
        self.assertFalse(is_pointing_gesture(_make_hand_landmarks({"index", "middle"})))
        self.assertFalse(is_pointing_gesture(_make_hand_landmarks(set())))

    def test_lookout_tracks_and_holds_person(self) -> None:
        initial_base = float(self.cfg["poses"]["LOOKOUT"]["base"])
        initial_pitch = float(self.cfg["poses"]["LOOKOUT"]["wrist_pitch"])

        person_right_low = ObjectDetection(
            cx=420.0, cy=320.0, bbox=(360, 200, 480, 440), error_px=(100.0, 80.0), label="person"
        )
        cmd = self.fsm.step({"distance_mm": 200.0}, None, None, person_detection=person_right_low)
        self.assertEqual(self.fsm.state, ArmState.LOOKOUT)
        tracked_base = cmd["joints"]["base"]
        tracked_pitch = cmd["joints"]["wrist_pitch"]
        self.assertLess(tracked_base, initial_base)
        self.assertGreater(tracked_pitch, initial_pitch)

        person_centered = ObjectDetection(
            cx=328.0, cy=234.0, bbox=(260, 120, 396, 420), error_px=(8.0, -6.0), label="person"
        )
        self.fsm._last_lookout_tick -= 0.1
        cmd_hold = self.fsm.step({"distance_mm": 200.0}, None, None, person_detection=person_centered)
        self.assertEqual(cmd_hold["joints"]["base"], tracked_base)
        self.assertEqual(cmd_hold["joints"]["wrist_pitch"], tracked_pitch)

        self.fsm._last_lookout_tick -= 0.1
        cmd_brief_loss = self.fsm.step({"distance_mm": 200.0}, None, None, person_detection=None)
        self.assertEqual(cmd_brief_loss["joints"]["base"], tracked_base)

        self.fsm._last_person_seen_at -= self.fsm._person_hold_s + 0.5
        self.fsm._last_lookout_tick -= 0.1
        cmd_resume = self.fsm.step({"distance_mm": 200.0}, None, None, person_detection=None)
        self.assertNotEqual(cmd_resume["joints"]["base"], tracked_base)
        self.assertLess(cmd_resume["joints"]["wrist_pitch"], tracked_pitch)

    def test_detect_person_selects_largest_yolo_person(self) -> None:
        vision = VisionPipeline(self.cfg, mock=True)

        class _FakeTensor:
            def __init__(self, coords: list[int]) -> None:
                self._coords = coords

            def tolist(self) -> list[int]:
                return self._coords

        class _FakeBox:
            def __init__(self, coords: list[int]) -> None:
                self.xyxy = [_FakeTensor(coords)]

        class _FakeYOLO:
            def predict(self, *args, **kwargs):
                boxes = [_FakeBox([10, 10, 60, 60]), _FakeBox([200, 100, 400, 300])]
                return [SimpleNamespace(boxes=boxes)]

        vision._yolo = _FakeYOLO()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det = vision.detect_person(frame)

        self.assertIsNotNone(det)
        self.assertEqual(det.label, "person")
        self.assertEqual(det.bbox, (200, 100, 400, 300))
        self.assertEqual(det.cx, 300.0)
        self.assertEqual(det.cy, 170.0)

    def test_detect_target_object_excludes_person_and_disables_hsv_when_yolo_loaded(self) -> None:
        vision = VisionPipeline(self.cfg, mock=True)
        vision._yolo_classes = [41]

        class _FakeTensor:
            def __init__(self, coords: list[int]) -> None:
                self._coords = coords

            def tolist(self) -> list[int]:
                return self._coords

        class _FakeBox:
            def __init__(self, coords: list[int], cls_id: int) -> None:
                self.xyxy = [_FakeTensor(coords)]
                self.cls = [cls_id]

        class _FakeYOLO:
            names = {0: "person", 41: "cup"}

            def __init__(self, boxes: list[_FakeBox]) -> None:
                self._boxes = boxes
                self.last_classes = None

            def predict(self, *args, **kwargs):
                self.last_classes = kwargs.get("classes")
                return [SimpleNamespace(boxes=self._boxes, names=self.names)]

        # 1. Only person in YOLO and contrasting patch INSIDE person_boxes -> excluded -> None
        frame_inside = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_inside[240:290, 200:250] = (0, 255, 0)
        fake_yolo = _FakeYOLO([_FakeBox([50, 50, 300, 400], cls_id=0)])
        vision._yolo = fake_yolo
        self.assertIsNone(vision.detect_target_object(frame_inside))
        self.assertIn(0, fake_yolo.last_classes)
        self.assertIn(41, fake_yolo.last_classes)

        # 2. Only person in YOLO and contrasting patch OUTSIDE person_boxes -> CIE Lab fallback detects cv_obj
        frame_outside = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_outside[240:290, 330:380] = (0, 255, 0)
        det_fallback = vision.detect_target_object(frame_outside)
        self.assertIsNotNone(det_fallback)
        self.assertEqual(det_fallback.label, "cv_obj")

        # 3. Person + cup -> selects cup via YOLO
        vision._yolo = _FakeYOLO([
            _FakeBox([50, 50, 300, 400], cls_id=0),
            _FakeBox([320, 200, 380, 280], cls_id=41),
        ])
        det = vision.detect_target_object(frame_outside)
        self.assertIsNotNone(det)
        self.assertEqual(det.label, "yolo_obj")
        self.assertEqual(det.bbox, (320, 200, 380, 280))

    def test_resolve_yolo_model_path_uses_models_dir(self) -> None:
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                resolved_bare = VisionPipeline._resolve_yolo_model_path("yolo26n.pt")
                self.assertEqual(resolved_bare.replace("\\", "/"), "models/yolo26n.pt")
                self.assertTrue((Path(tmpdir) / "models").is_dir())

                resolved_explicit = VisionPipeline._resolve_yolo_model_path("models/custom.pt")
                self.assertEqual(resolved_explicit.replace("\\", "/"), "models/custom.pt")
            finally:
                os.chdir(orig_cwd)

    def test_visual_servo_positions_via_ik_and_keeps_close_detection(self) -> None:
        self.fsm.transition(ArmState.VISUAL_SERVO)
        slew_joints = self.fsm._solve_slew_pose(0.0)
        self.assertIsNotNone(slew_joints)
        telemetry = {"distance_mm": 200.0, "state": {"angles": slew_joints}}

        # Detection with large error_px positioned on table -> should adjust shoulder/elbow via IK
        det_far = ObjectDetection(cx=320.0, cy=320.0, bbox=(300, 290, 340, 350), error_px=(0.0, 80.0))
        cmd = self.fsm.step(telemetry, None, det_far)
        self.assertEqual(self.fsm.state, ArmState.VISUAL_SERVO)
        self.assertTrue(
            cmd["joints"]["shoulder"] != slew_joints["shoulder"]
            or cmd["joints"]["elbow"] != slew_joints["elbow"]
        )

        # Very close detection whose bbox bottom is outside table reach must NOT be dropped,
        # but transition to LASER_GRASP must wait until actuators reach cmd["joints"] (tol_deg=2.0).
        close_det = ObjectDetection(cx=325.0, cy=10.0, bbox=(280, 0, 370, 20), error_px=(5.0, -5.0))
        self.fsm.step(telemetry, None, close_det)
        self.assertEqual(self.fsm.state, ArmState.VISUAL_SERVO)

        settled_telemetry = {"distance_mm": 200.0, "state": {"angles": dict(cmd["joints"])}}
        self.fsm.step(settled_telemetry, None, close_det)
        self.assertEqual(self.fsm.state, ArmState.LASER_GRASP)

    def test_laser_grasp_clamps_wide_beam_to_table_projection_and_uses_laser_offset(self) -> None:
        ik_cam = self.kin.inverse_kinematics_camera(0.22, 0.0, 0.22, cam_pitch_deg=-75.0)
        j = ik_cam.to_dict()
        # Laser offset [0, 12] tilts ray slightly downward (closer to base) than [0, 0]
        pt_with_offset = self.fsm._compute_grasp_target_xyz(
            j["base"], j["shoulder"], j["elbow"], j["wrist_pitch"], 228.0
        )
        self.assertIsNotNone(pt_with_offset)
        # Small difference (r_laser - r_table <= 0.06m) must NOT be clamped inward
        r_laser_raw = math.hypot(pt_with_offset[0], pt_with_offset[1])
        unclamped_pt = self.fsm._compute_grasp_target_xyz(
            j["base"],
            j["shoulder"],
            j["elbow"],
            j["wrist_pitch"],
            228.0,
            table_xy=(r_laser_raw - 0.03, 0.0),
        )
        self.assertIsNotNone(unclamped_pt)
        self.assertAlmostEqual(math.hypot(unclamped_pt[0], unclamped_pt[1]), r_laser_raw, places=4)
        # Obvious rangefinder outlier (r_laser > r_table + 0.06m) must still clamp to r_table
        clamped_pt = self.fsm._compute_grasp_target_xyz(
            j["base"], j["shoulder"], j["elbow"], j["wrist_pitch"], 400.0, table_xy=(0.23, 0.0)
        )
        self.assertIsNotNone(clamped_pt)
        self.assertAlmostEqual(math.hypot(clamped_pt[0], clamped_pt[1]), 0.23, places=4)

    def test_visual_servo_and_laser_grasp_use_detection_center_not_bbox_bottom(self) -> None:
        slew_joints = self.fsm._solve_slew_pose(0.0)
        self.assertIsNotNone(slew_joints)
        telemetry = {"distance_mm": 220.0, "state": {"angles": slew_joints}}

        det_tall = ObjectDetection(cx=320.0, cy=240.0, bbox=(280, 160, 360, 320), error_px=(0.0, 0.0))
        det_short = ObjectDetection(cx=320.0, cy=240.0, bbox=(300, 220, 340, 260), error_px=(0.0, 0.0))
        expected_xy = self.fsm._project_detection_to_table_xy(telemetry, det_tall, use_bbox_bottom=False)
        self.assertIsNotNone(expected_xy)

        self.fsm.transition(ArmState.VISUAL_SERVO)
        self.fsm.step(telemetry, None, det_tall)
        self.assertIsNotNone(self.fsm._last_table_xy)
        self.assertAlmostEqual(self.fsm._last_table_xy[0], expected_xy[0], places=6)
        self.assertAlmostEqual(self.fsm._last_table_xy[1], expected_xy[1], places=6)

        self.fsm.transition(ArmState.VISUAL_SERVO)
        self.fsm.step(telemetry, None, det_short)
        self.assertAlmostEqual(self.fsm._last_table_xy[0], expected_xy[0], places=6)

        # In LASER_GRASP, target_xyz must also ignore bbox[3] when cx/cy are identical
        self.fsm.transition(ArmState.LASER_GRASP)
        self.fsm.step(telemetry, None, det_tall)
        target_tall = self.fsm._grasp_target_xyz
        self.fsm.transition(ArmState.LASER_GRASP)
        self.fsm.step(telemetry, None, det_short)
        target_short = self.fsm._grasp_target_xyz
        self.assertEqual(target_tall, target_short)

    def test_laser_grasp_far_target_unreachable_at_start_z_but_reachable_on_table(self) -> None:
        ik = self.kin.inverse_kinematics(0.24, 0.0, 0.16, pitch_deg=-60.0)
        joints = ik.to_dict()
        fx, fy, fz = self.kin.forward_kinematics(
            joints["base"], joints["shoulder"], joints["elbow"], joints["wrist_pitch"]
        )
        dist_mm = 390.0
        expected_target = self.fsm._compute_grasp_target_xyz(
            joints["base"], joints["shoulder"], joints["elbow"], joints["wrist_pitch"], dist_mm
        )
        self.assertIsNotNone(expected_target)
        # Must be unreachable at starting fz=0.16m, but reachable at table target_xyz[2]=0.02m (with -30deg)
        self.assertIsNone(self.fsm._solve_grasp_ik(expected_target[0], expected_target[1], fz, -60.0))
        self.assertIsNotNone(
            self.fsm._solve_grasp_ik(expected_target[0], expected_target[1], expected_target[2], -60.0)
        )

        self.fsm.transition(ArmState.LASER_GRASP)
        telemetry = {"distance_mm": dist_mm, "state": {"angles": joints}}
        with self.assertLogs("host_brain.fsm", level="INFO") as cm:
            self.fsm.step(telemetry, None, None)

        self.assertIsNotNone(self.fsm._grasp_target_xyz)
        self.assertAlmostEqual(self.fsm._grasp_target_xyz[0], expected_target[0], places=4)
        self.assertAlmostEqual(self.fsm._grasp_target_xyz[2], expected_target[2], places=4)
        self.assertTrue(
            any("LASER_GRASP start:" in msg and "fallback=False" in msg and "distance_mm=390.0" in msg for msg in cm.output)
        )

        # Diagonal descent reaches target XY on the table without falling back to vertical drop at fx
        for _ in range(40):
            self.fsm._last_grasp_tick -= 0.1
            self.fsm.step({"distance_mm": dist_mm, "state": {"angles": self.fsm._current_joints}}, None, None)
            if self.fsm._grasp_step == 1:
                break
        self.assertEqual(self.fsm._grasp_step, 1)
        self.assertLessEqual(abs(self.fsm._grasp_xyz[0] - expected_target[0]), 0.01)
        self.assertGreater(self.fsm._grasp_xyz[0], fx + 0.15)

    def test_visual_servo_p_control_pause_step_clamp_and_wrist_limit_reset(self) -> None:
        self.fsm.transition(ArmState.VISUAL_SERVO)
        slew_joints = self.fsm._solve_slew_pose(0.0)
        self.assertIsNotNone(slew_joints)
        det = ObjectDetection(cx=320.0, cy=180.0, bbox=(300, 160, 340, 200), error_px=(200.0, 200.0))

        # First tick runs initial IK using bbox bottom (z_cam 0.26..0.30, pitch -60..-70)
        cmd_ik = self.fsm.step({"distance_mm": 200.0, "state": {"angles": slew_joints}}, None, det)
        self.assertTrue(self.fsm._visual_servo_positioned)

        # Within 1.0 deg -> P-control steps, clamped to +-2.5 deg
        reached = dict(cmd_ik["joints"])
        cmd_p1 = self.fsm.step({"distance_mm": 200.0, "state": {"angles": reached}}, None, det)
        self.assertAlmostEqual(cmd_p1["joints"]["base"] - reached["base"], -2.5, places=4)
        self.assertAlmostEqual(cmd_p1["joints"]["wrist_pitch"] - reached["wrist_pitch"], 2.5, places=4)

        # Immediately on next tick (< 0.2s pause), P-control must wait for fresh frame
        reached_p1 = dict(cmd_p1["joints"])
        cmd_wait = self.fsm.step({"distance_mm": 200.0, "state": {"angles": reached_p1}}, None, det)
        self.assertEqual(cmd_wait["joints"]["base"], reached_p1["base"])
        self.assertEqual(cmd_wait["joints"]["wrist_pitch"], reached_p1["wrist_pitch"])

        # After 0.2s pause, if wrist_pitch hits angle_max, _visual_servo_positioned resets to False
        wp_max = float(self.cfg["servos"]["wrist_pitch"]["angle_max"])
        at_limit = dict(reached_p1)
        at_limit["wrist_pitch"] = wp_max
        self.fsm._current_joints["wrist_pitch"] = wp_max
        self.fsm._last_visual_servo_step_at -= 0.25
        cmd_limit = self.fsm.step({"distance_mm": 200.0, "state": {"angles": at_limit}}, None, det)
        self.assertEqual(cmd_limit["joints"]["wrist_pitch"], wp_max)
        self.assertFalse(self.fsm._visual_servo_positioned)

        # Deadband 24px: error_px=(18, -18) transitions to LASER_GRASP when settled
        det_ok = ObjectDetection(cx=338.0, cy=222.0, bbox=(318, 202, 358, 242), error_px=(18.0, -18.0))
        self.fsm.step({"distance_mm": 200.0, "state": {"angles": dict(cmd_limit["joints"])}}, None, det_ok)
        self.assertEqual(self.fsm.state, ArmState.LASER_GRASP)

    def test_visual_servo_waits_for_angle_arrival_before_p_control(self) -> None:
        self.fsm.transition(ArmState.VISUAL_SERVO)
        slew_joints = self.fsm._solve_slew_pose(0.0)
        self.assertIsNotNone(slew_joints)
        telemetry_slew = {"distance_mm": 200.0, "state": {"angles": slew_joints}}

        det_far = ObjectDetection(cx=320.0, cy=180.0, bbox=(300, 160, 340, 200), error_px=(60.0, 80.0))
        cmd_ik = self.fsm.step(telemetry_slew, None, det_far)
        self.assertTrue(self.fsm._visual_servo_positioned)
        cam_pitch = self.kin.camera_pitch(
            cmd_ik["joints"]["shoulder"], cmd_ik["joints"]["elbow"], cmd_ik["joints"]["wrist_pitch"]
        )
        self.assertLessEqual(cam_pitch, -60.0)
        self.assertGreaterEqual(cam_pitch, -70.0)
        _, _, z_cam = self.kin.camera_forward_kinematics(
            cmd_ik["joints"]["base"], cmd_ik["joints"]["shoulder"], cmd_ik["joints"]["elbow"], cmd_ik["joints"]["wrist_pitch"]
        )
        self.assertGreaterEqual(z_cam, 0.259)
        self.assertLessEqual(z_cam, 0.301)
        _, _, z_grip = self.kin.forward_kinematics(
            cmd_ik["joints"]["base"], cmd_ik["joints"]["shoulder"], cmd_ik["joints"]["elbow"], cmd_ik["joints"]["wrist_pitch"]
        )
        self.assertGreaterEqual(z_grip, 0.08)

        # Before arm reaches IK angles (>4 deg away), P-control must NOT modify joints
        far_angles = dict(cmd_ik["joints"])
        far_angles["shoulder"] = float(far_angles["shoulder"]) + 10.0
        cmd_wait = self.fsm.step({"distance_mm": 200.0, "state": {"angles": far_angles}}, None, det_far)
        self.assertEqual(cmd_wait["joints"]["base"], cmd_ik["joints"]["base"])
        self.assertEqual(cmd_wait["joints"]["wrist_pitch"], cmd_ik["joints"]["wrist_pitch"])

        # Once arm reaches IK angles (within 4 deg), P-control adjusts base and wrist_pitch
        reached_angles = dict(cmd_ik["joints"])
        cmd_p = self.fsm.step({"distance_mm": 200.0, "state": {"angles": reached_angles}}, None, det_far)
        self.assertNotEqual(cmd_p["joints"]["base"], cmd_ik["joints"]["base"])
        self.assertNotEqual(cmd_p["joints"]["wrist_pitch"], cmd_ik["joints"]["wrist_pitch"])

    def test_visual_servo_timeout_returns_to_lookout(self) -> None:
        self.fsm.transition(ArmState.VISUAL_SERVO)
        self.fsm._last_detection_at -= 3.0
        cmd = self.fsm.step({"distance_mm": 200.0}, None, None)
        self.assertEqual(cmd, {"cmd": "move_pose", "pose": "LOOKOUT"})
        self.assertEqual(self.fsm.state, ArmState.LOOKOUT)

    def test_deliver_synchronizes_on_telemetry_angles(self) -> None:
        self.fsm.deliver_palm_xyz = (0.28, -0.08, 0.18)
        self.fsm.transition(ArmState.DELIVER)

        cmd1 = self.fsm.step(
            {"state": {"angles": {"base": 0.0, "shoulder": 0.0, "elbow": 0.0, "wrist_pitch": 0.0, "gripper": 12.0}}},
            None,
            None,
        )
        self.assertEqual(self.fsm.state, ArmState.DELIVER)
        self.assertEqual(self.fsm._deliver_step, 0)
        self.assertEqual(cmd1["joints"]["gripper"], self.fsm._gripper_close_deg)

        cmd2 = self.fsm.step({"state": {"angles": {**cmd1["joints"]}}}, None, None)
        self.assertEqual(self.fsm.state, ArmState.DELIVER)
        self.assertEqual(self.fsm._deliver_step, 1)

        self.fsm._deliver_open_at -= 0.3
        open_angles = dict(cmd2["joints"])
        open_angles["gripper"] = float(self.cfg["poses"]["LOOKOUT"]["gripper"])
        self.fsm.step({"state": {"angles": open_angles}}, None, None)
        self.assertEqual(self.fsm.state, ArmState.LOOKOUT)

    def test_rangefinder_resets_stale_buffer_on_outlier_streak(self) -> None:
        rf = Rangefinder(self.cfg, mock=True)
        rf.set_mock_distance_mm(100.0)
        self.assertEqual(rf.read_mm(), 100.0)
        rf.set_mock_distance_mm(8190.0)
        # Single outlier is filtered out
        self.assertEqual(rf.read_mm(), 100.0)
        # Sustained streak of >= 8000mm clears stale buffer
        for _ in range(3):
            val = rf.read_mm()
        self.assertGreaterEqual(val, 8000.0)
        rf.close()

    def test_slew_search_high_clearance_and_waits_for_arrival(self) -> None:
        gesture = PointingGestureResult(
            table_target_xyz=(0.30, 0.05, 0.0),
            palm_deliver_xyz=(0.24, -0.08, 0.18),
            confidence=0.95,
            ray_dir_xyz=(0.7, 0.12, -0.7),
        )
        self.fsm.step({"distance_mm": 200.0}, gesture, None, hand_detected=True)
        self.assertEqual(self.fsm.state, ArmState.SLEW_SEARCH)

        # First step computes high-clearance pose (z_cam ~ 0.24..0.28m, z_gripper >= 0.08m)
        cmd0 = self.fsm.step({"distance_mm": 200.0, "state": {"angles": {"base": 0.0}}}, None, None)
        self.assertEqual(cmd0["cmd"], "set_joints")
        _, _, z_grip = self.kin.forward_kinematics(
            cmd0["joints"]["base"], cmd0["joints"]["shoulder"], cmd0["joints"]["elbow"], cmd0["joints"]["wrist_pitch"]
        )
        _, _, z_cam = self.kin.camera_forward_kinematics(
            cmd0["joints"]["base"], cmd0["joints"]["shoulder"], cmd0["joints"]["elbow"], cmd0["joints"]["wrist_pitch"]
        )
        self.assertGreaterEqual(z_cam, 0.24)
        self.assertLessEqual(z_cam, 0.28)
        self.assertGreaterEqual(z_grip, 0.08)

        # Detection arriving before arm reaches start angle must be ignored
        det = ObjectDetection(cx=320.0, cy=320.0, bbox=(300, 300, 340, 340), error_px=(0.0, 0.0))
        self.fsm._state_entered_at -= 1.0
        self.fsm.step({"distance_mm": 200.0, "state": {"angles": {"base": -50.0}}}, None, det)
        self.assertEqual(self.fsm.state, ArmState.SLEW_SEARCH)
        self.assertFalse(self.fsm._slew_arrived)

        # Once telemetry matches start pose, _slew_arrived becomes True
        self.fsm.step({"distance_mm": 200.0, "state": {"angles": cmd0["joints"]}}, None, None)
        self.assertTrue(self.fsm._slew_arrived)

        # After settle time, reachable detection transitions to VISUAL_SERVO
        self.fsm._slew_arrived_at -= 0.6
        self.fsm.step({"distance_mm": 200.0, "state": {"angles": cmd0["joints"]}}, None, det)
        self.assertEqual(self.fsm.state, ArmState.VISUAL_SERVO)

    def test_slew_search_sector_scan_reverses_and_times_out(self) -> None:
        gesture = PointingGestureResult(
            table_target_xyz=(0.30, 0.0, 0.0),
            palm_deliver_xyz=(0.24, -0.08, 0.18),
            confidence=0.95,
            ray_dir_xyz=(0.7, 0.0, -0.7),
        )
        self.fsm.step({"distance_mm": 200.0}, gesture, None, hand_detected=True)
        cmd0 = self.fsm.step({"distance_mm": 200.0}, None, None)
        telemetry = {"distance_mm": 200.0, "state": {"angles": cmd0["joints"]}}
        self.fsm.step(telemetry, None, None)
        self.assertTrue(self.fsm._slew_arrived)

        for _ in range(20):
            self.fsm._last_slew_tick -= 0.2
            self.fsm.step(telemetry, None, None)
            if self.fsm._slew_dir < 0:
                break
        self.assertEqual(self.fsm._slew_dir, -1.0)

        self.fsm._state_entered_at -= self.fsm._slew_search_timeout_s + 0.5
        cmd_timeout = self.fsm.step(telemetry, None, None)
        self.assertEqual(self.fsm.state, ArmState.LOOKOUT)
        self.assertEqual(cmd_timeout, {"cmd": "move_pose", "pose": "LOOKOUT"})

    def test_slew_search_selects_closest_reachable_object_to_gesture_ray(self) -> None:
        self.fsm.target_table_xyz = (0.30, 0.0, 0.0)
        self.fsm.target_ray_dir = (0.7, 0.0, -0.7)
        slew_joints = self.fsm._solve_slew_pose(0.0)
        self.assertIsNotNone(slew_joints)
        telemetry = {"state": {"angles": slew_joints}}

        # Unreachable far object at top, off-axis reachable object, and on-ray reachable object
        far_unreach = ObjectDetection(cx=320.0, cy=10.0, bbox=(300, 5, 340, 20), error_px=(0.0, -230.0))
        off_axis = ObjectDetection(cx=180.0, cy=320.0, bbox=(160, 300, 200, 340), error_px=(-140.0, 80.0))
        on_ray = ObjectDetection(cx=320.0, cy=320.0, bbox=(300, 300, 340, 340), error_px=(0.0, 80.0))

        best = self.fsm.select_best_detection(telemetry, [far_unreach, off_axis, on_ray])
        self.assertIs(best, on_ray)

    def test_detect_pointing_gesture_casts_ray_from_finger_3d_position(self) -> None:
        cfg = _load_config()
        cfg["vision"]["gesture_confirm_frames"] = 1
        vision = VisionPipeline(cfg, mock=True)
        lm, wlm = _make_pointing_frame_landmarks(
            vision, dx_cam=0.10, dy_cam=0.25, dz_cam=-0.59, z_c=0.50, x_c=-0.15, y_c=0.07
        )
        vision._mp = SimpleNamespace(
            Image=lambda image_format, data: data,
            ImageFormat=SimpleNamespace(SRGB="SRGB"),
        )
        vision._hand_landmarker = SimpleNamespace(
            detect_for_video=lambda img, ts: SimpleNamespace(
                hand_landmarks=[lm],
                hand_world_landmarks=[wlm],
            )
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = vision.detect_pointing_gesture(
            frame, camera_origin_xyz=(0.29, 0.0, 0.32), base_deg=0.0, camera_pitch_deg=0.0
        )
        self.assertIsNotNone(res)
        hx, hy, hz = res.table_target_xyz
        self.assertLess(abs(hx - 0.20), 0.03)
        self.assertLess(abs(hy - 0.05), 0.03)
        self.assertEqual(hz, 0.0)

    def test_detect_pointing_gesture_median_averages_and_rejects_unstable_ray(self) -> None:
        cfg = _load_config()
        cfg["vision"]["gesture_confirm_frames"] = 3
        vision = VisionPipeline(cfg, mock=True)

        lm1, wlm1 = _make_pointing_frame_landmarks(vision, dx_cam=0.10, dy_cam=0.25, dz_cam=-0.59)
        lm_wild, wlm_wild = _make_pointing_frame_landmarks(vision, dx_cam=-0.60, dy_cam=0.10, dz_cam=-0.10)

        frames = iter([(lm1, wlm1), (lm_wild, wlm_wild), (lm1, wlm1), (lm1, wlm1), (lm1, wlm1)])
        vision._mp = SimpleNamespace(
            Image=lambda image_format, data: data,
            ImageFormat=SimpleNamespace(SRGB="SRGB"),
        )
        vision._hand_landmarker = SimpleNamespace(
            detect_for_video=lambda img, ts: (
                lambda pair: SimpleNamespace(hand_landmarks=[pair[0]], hand_world_landmarks=[pair[1]])
            )(next(frames))
        )

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Frame 1: confirming (1/3)
        self.assertIsNone(vision.detect_pointing_gesture(frame, camera_origin_xyz=(0.29, 0.0, 0.32), base_deg=0.0, camera_pitch_deg=0.0))
        # Frame 2: wild jump resets window to 1/3
        self.assertIsNone(vision.detect_pointing_gesture(frame, camera_origin_xyz=(0.29, 0.0, 0.32), base_deg=0.0, camera_pitch_deg=0.0))
        # Frame 3: resets off wild frame -> 1/3
        self.assertIsNone(vision.detect_pointing_gesture(frame, camera_origin_xyz=(0.29, 0.0, 0.32), base_deg=0.0, camera_pitch_deg=0.0))
        # Frame 4: 2/3
        self.assertIsNone(vision.detect_pointing_gesture(frame, camera_origin_xyz=(0.29, 0.0, 0.32), base_deg=0.0, camera_pitch_deg=0.0))
        # Frame 5: 3/3 -> confirmed!
        res = vision.detect_pointing_gesture(frame, camera_origin_xyz=(0.29, 0.0, 0.32), base_deg=0.0, camera_pitch_deg=0.0)
        self.assertIsNotNone(res)

    def test_detect_pointing_gesture_fallback_far_away_hit_uses_2d_vector(self) -> None:
        cfg = _load_config()
        cfg["vision"]["gesture_confirm_frames"] = 1
        vision = VisionPipeline(cfg, mock=True)
        # Finger points strongly right (+dx_cam) and away (+dz_cam) -> r_hit > 0.55 fallback
        lm, wlm = _make_pointing_frame_landmarks(vision, dx_cam=0.08, dy_cam=0.02, dz_cam=0.04)
        vision._mp = SimpleNamespace(
            Image=lambda image_format, data: data,
            ImageFormat=SimpleNamespace(SRGB="SRGB"),
        )
        vision._hand_landmarker = SimpleNamespace(
            detect_for_video=lambda img, ts: SimpleNamespace(
                hand_landmarks=[lm],
                hand_world_landmarks=[wlm],
            )
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = vision.detect_pointing_gesture(
            frame, camera_origin_xyz=(0.18, 0.22, 0.32), base_deg=50.0, camera_pitch_deg=-3.0
        )
        self.assertIsNotNone(res)
        hx, hy, hz = res.table_target_xyz
        self.assertEqual(hz, 0.0)
        self.assertGreaterEqual(math.hypot(hx, hy), 0.28)
        # Strong +dx_cam should allow turning more than the old 15 deg limit
        self.assertLess(res.target_base_deg, 35.0)
        self.assertGreaterEqual(res.target_base_deg, float(cfg["stepper"]["min_angle_deg"]))

    def test_slew_search_stops_scan_and_fixes_base_on_reachable_detection(self) -> None:
        gesture = PointingGestureResult(
            table_target_xyz=(0.30, 0.0, 0.0),
            palm_deliver_xyz=(0.24, -0.08, 0.18),
            confidence=0.95,
            ray_dir_xyz=(0.7, 0.0, -0.7),
        )
        self.fsm.step({"distance_mm": 200.0}, gesture, None, hand_detected=True)
        cmd0 = self.fsm.step({"distance_mm": 200.0, "state": {"angles": {"base": 0.0}}}, None, None)
        # Arrive at start angle
        self.fsm.step({"distance_mm": 200.0, "state": {"angles": cmd0["joints"]}}, None, None)
        self.assertTrue(self.fsm._slew_arrived)

        # Advance scan slightly so base_offset != 0
        self.fsm._last_slew_tick -= 0.15
        self.fsm.step({"distance_mm": 200.0, "state": {"angles": cmd0["joints"]}}, None, None)
        offset_before = self.fsm._slew_base_offset_deg
        self.assertGreater(offset_before, 0.0)

        # Now reachable detection arrives with actual telemetry base = 1.75 deg
        actual_angles = dict(cmd0["joints"])
        actual_angles["base"] = 1.75
        det = ObjectDetection(cx=320.0, cy=320.0, bbox=(300, 300, 340, 340), error_px=(10.0, 10.0))
        self.fsm._last_slew_tick -= 0.15
        self.fsm._slew_arrived_at -= 0.6
        cmd_trans = self.fsm.step({"distance_mm": 200.0, "state": {"angles": actual_angles}}, None, det)
        self.assertEqual(self.fsm.state, ArmState.VISUAL_SERVO)
        self.assertAlmostEqual(self.fsm._slew_base_offset_deg, offset_before, places=6)
        self.assertAlmostEqual(cmd_trans["joints"]["base"], 1.75, places=6)
        self.assertAlmostEqual(self.fsm._current_joints["base"], 1.75, places=6)

    def test_visual_servo_recovers_to_laser_grasp_when_lost_near_center(self) -> None:
        self.fsm.transition(ArmState.VISUAL_SERVO)
        slew_joints = self.fsm._solve_slew_pose(0.0)
        self.assertIsNotNone(slew_joints)
        telemetry = {"distance_mm": 240.0, "state": {"angles": slew_joints}}

        # Last seen near center (< 60 px) so _last_table_xy and _last_visual_servo_error_px are saved
        det = ObjectDetection(cx=350.0, cy=255.0, bbox=(330, 235, 370, 275), error_px=(30.0, 15.0))
        self.fsm.step(telemetry, None, det)
        self.assertIsNotNone(self.fsm._last_table_xy)

        # Target lost for > 0.8 s (but < 2.5 s) with valid distance_mm -> transition to LASER_GRASP
        self.fsm._last_detection_at -= 0.9
        self.fsm.step(telemetry, None, None)
        self.assertEqual(self.fsm.state, ArmState.LASER_GRASP)

    def test_visual_servo_retreats_upward_when_lost_off_center(self) -> None:
        self.fsm.transition(ArmState.VISUAL_SERVO)
        slew_joints = self.fsm._solve_slew_pose(0.0)
        self.assertIsNotNone(slew_joints)
        # Position camera at z=0.22m, pitch=-70deg so +0.05m retreat (z=0.27m) is reachable
        low_ik = self.kin.inverse_kinematics_camera(0.25, 0.0, 0.22, cam_pitch_deg=-70.0)
        low_joints = low_ik.to_dict()
        low_joints["gripper"] = self.cfg["poses"]["LOOKOUT"]["gripper"]
        self.fsm._current_joints = dict(low_joints)
        self.fsm._visual_servo_positioned = True
        telemetry = {"distance_mm": 240.0, "state": {"angles": low_joints}}

        det_off = ObjectDetection(cx=450.0, cy=180.0, bbox=(430, 160, 470, 200), error_px=(130.0, -60.0))
        self.fsm.step(telemetry, None, det_off)

        # Lost for > 0.8 s (but < 2.5 s) off-center -> retreat camera upward by +0.04..0.06m
        self.fsm._last_detection_at -= 0.9
        cmd_retreat = self.fsm.step(telemetry, None, None)
        self.assertEqual(self.fsm.state, ArmState.VISUAL_SERVO)
        self.assertTrue(self.fsm._visual_servo_retreated)
        _, _, z_before = self.kin.camera_forward_kinematics(
            low_joints["base"], low_joints["shoulder"], low_joints["elbow"], low_joints["wrist_pitch"]
        )
        _, _, z_after = self.kin.camera_forward_kinematics(
            cmd_retreat["joints"]["base"],
            cmd_retreat["joints"]["shoulder"],
            cmd_retreat["joints"]["elbow"],
            cmd_retreat["joints"]["wrist_pitch"],
        )
        self.assertGreaterEqual(z_after - z_before, 0.039)
        self.assertLessEqual(z_after - z_before, 0.061)

    def test_detect_target_in_roi_fallback_tracks_when_yolo_empty(self) -> None:
        vision = VisionPipeline(self.cfg, mock=True)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Draw a distinct textured colored object inside ROI around last_bbox=(280, 200, 340, 260)
        frame[210:260, 295:345] = (0, 200, 255)
        frame[222:248, 307:333] = (20, 60, 200)
        template = frame[210:260, 295:345].copy()

        # Contour fallback (no template)
        det_contour = vision.detect_target_in_roi(frame, (280, 200, 340, 260))
        self.assertIsNotNone(det_contour)
        self.assertEqual(det_contour.label, "cv_roi")
        self.assertAlmostEqual(det_contour.cx, 320.0, delta=5.0)
        self.assertAlmostEqual(det_contour.cy, 235.0, delta=5.0)

        # Template matching fallback when object shifts slightly inside ROI
        shifted_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        shifted_frame[215:265, 310:360] = (0, 200, 255)
        shifted_frame[227:253, 322:348] = (20, 60, 200)
        det_tmpl = vision.detect_target_in_roi(shifted_frame, (295, 210, 345, 260), template_bgr=template)
        self.assertIsNotNone(det_tmpl)
        self.assertEqual(det_tmpl.label, "cv_roi")
        self.assertAlmostEqual(det_tmpl.cx, 335.0, delta=5.0)
        self.assertAlmostEqual(det_tmpl.cy, 240.0, delta=5.0)


if __name__ == "__main__":
    unittest.main()
