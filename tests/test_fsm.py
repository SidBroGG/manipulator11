"""Tests for ManipulatorFSM LASER_GRASP completion and timeout behavior."""

from __future__ import annotations

import json
from pathlib import Path

from types import SimpleNamespace

from host_brain.fsm import ArmState, ManipulatorFSM
from host_brain.kinematics import ManipulatorKinematics
from host_brain.vision import ObjectDetection, PointingGestureResult, VisionPipeline, is_pointing_gesture

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_laser_grasp_completes_when_distance_below_threshold() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)
    fsm.transition(ArmState.LASER_GRASP)

    # First step with distance > grasp_distance_mm lowers shoulder
    cmd = fsm.step({"distance_mm": 150.0}, None, None)
    assert cmd["cmd"] == "set_joints"
    assert fsm.state == ArmState.LASER_GRASP

    # Once distance_mm <= grasp_distance_mm, grasp step advances to 1 (closing gripper)
    cmd = fsm.step({"distance_mm": 50.0}, None, None)
    assert fsm.state == ArmState.LASER_GRASP
    assert fsm._grasp_step == 1

    # Simulate 0.8s elapsed in step 1 -> step 2 -> DELIVER
    fsm._state_entered_at -= 1.0
    fsm.step({"distance_mm": 50.0}, None, None)
    assert fsm._grasp_step == 2
    fsm.step({"distance_mm": 50.0}, None, None)
    assert fsm.state == ArmState.DELIVER


def test_laser_grasp_times_out_if_distance_never_reaches_target() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)
    fsm.transition(ArmState.LASER_GRASP)

    # Force timeout (> 3.0s) while distance stays above grasp_distance_mm
    fsm._state_entered_at -= 3.5
    cmd = fsm.step({"distance_mm": 150.0}, None, None)
    assert cmd == {"cmd": "move_pose", "pose": "LOOKOUT"}
    assert fsm.state == ArmState.LOOKOUT


def test_lookout_scans_horizontally_until_hand_and_transitions_only_on_pointing_gesture() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)
    assert fsm.state == ArmState.LOOKOUT

    # Simulate time advancing with no hand detected: base should sweep horizontally
    fsm._last_lookout_tick -= 0.1
    cmd1 = fsm.step({"distance_mm": 200.0}, None, None, hand_detected=False)
    assert cmd1["cmd"] == "set_joints"
    base1 = cmd1["joints"]["base"]
    assert base1 > 0.0
    assert fsm.state == ArmState.LOOKOUT

    # Reach upper scan bound and verify direction reverses
    fsm._scan_base_deg = fsm._scan_max_deg
    fsm._last_lookout_tick -= 0.1
    cmd_bound = fsm.step({"distance_mm": 200.0}, None, None, hand_detected=False)
    assert cmd_bound["joints"]["base"] == fsm._scan_max_deg
    assert fsm._scan_dir == -1.0

    # Hand detected WITHOUT pointing gesture: scanning stops, stays in LOOKOUT
    fsm._last_lookout_tick -= 0.1
    cmd_hand = fsm.step({"distance_mm": 200.0}, None, None, hand_detected=True)
    assert cmd_hand["joints"]["base"] == fsm._scan_max_deg
    assert fsm.state == ArmState.LOOKOUT

    # Pointing gesture detected: transitions to SLEW_SEARCH
    gesture = PointingGestureResult(
        table_target_xyz=(0.20, 0.04, 0.0),
        palm_deliver_xyz=(0.18, -0.08, 0.18),
        confidence=0.9,
    )
    fsm.step({"distance_mm": 200.0}, gesture, None, hand_detected=True)
    assert fsm.state == ArmState.SLEW_SEARCH


def _make_hand_landmarks(extended_fingers: set[str]) -> list[SimpleNamespace]:
    pts = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    # Wrist at (0.5, 0.2, 0.0)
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
            # Curled back toward wrist
            pts[dip] = SimpleNamespace(x=x, y=0.46, z=0.0)
            pts[tip] = SimpleNamespace(x=x, y=0.38, z=0.0)
    return pts


def test_is_pointing_gesture_rejects_non_pointing_hands() -> None:
    assert is_pointing_gesture(_make_hand_landmarks({"index"})) is True
    assert is_pointing_gesture(_make_hand_landmarks({"index", "middle", "ring", "pinky"})) is False
    assert is_pointing_gesture(_make_hand_landmarks({"index", "middle"})) is False
    assert is_pointing_gesture(_make_hand_landmarks(set())) is False


def test_lookout_tracks_and_holds_person() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)
    assert fsm.state == ArmState.LOOKOUT

    initial_base = float(cfg["poses"]["LOOKOUT"]["base"])
    initial_pitch = float(cfg["poses"]["LOOKOUT"]["wrist_pitch"])

    # Person is to the right (+100px) and below (+80px) frame center -> base decreases, wrist_pitch increases
    person_right_low = ObjectDetection(
        cx=420.0,
        cy=320.0,
        bbox=(360, 200, 480, 440),
        error_px=(100.0, 80.0),
        label="person",
    )
    cmd = fsm.step({"distance_mm": 200.0}, None, None, person_detection=person_right_low)
    assert fsm.state == ArmState.LOOKOUT
    tracked_base = cmd["joints"]["base"]
    tracked_pitch = cmd["joints"]["wrist_pitch"]
    assert tracked_base < initial_base
    assert tracked_pitch > initial_pitch

    # Inside deadband: position should hold steady (no jitter, no scanning)
    person_centered = ObjectDetection(
        cx=328.0,
        cy=234.0,
        bbox=(260, 120, 396, 420),
        error_px=(8.0, -6.0),
        label="person",
    )
    fsm._last_lookout_tick -= 0.1
    cmd_hold = fsm.step({"distance_mm": 200.0}, None, None, person_detection=person_centered)
    assert cmd_hold["joints"]["base"] == tracked_base
    assert cmd_hold["joints"]["wrist_pitch"] == tracked_pitch

    # Brief loss (< lookout_person_hold_s): still holds position
    fsm._last_lookout_tick -= 0.1
    cmd_brief_loss = fsm.step({"distance_mm": 200.0}, None, None, person_detection=None)
    assert cmd_brief_loss["joints"]["base"] == tracked_base

    # Prolonged loss (> lookout_person_hold_s): resumes scanning and returns pitch toward LOOKOUT
    fsm._last_person_seen_at -= fsm._person_hold_s + 0.5
    fsm._last_lookout_tick -= 0.1
    cmd_resume = fsm.step({"distance_mm": 200.0}, None, None, person_detection=None)
    assert cmd_resume["joints"]["base"] != tracked_base
    assert cmd_resume["joints"]["wrist_pitch"] < tracked_pitch


def test_detect_person_selects_largest_yolo_person() -> None:
    import numpy as np

    cfg = _load_config()
    vision = VisionPipeline(cfg, mock=True)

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
            # Two people: small (area=2500) and large (area=40000)
            boxes = [_FakeBox([10, 10, 60, 60]), _FakeBox([200, 100, 400, 300])]
            return [SimpleNamespace(boxes=boxes)]

    vision._yolo = _FakeYOLO()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    det = vision.detect_person(frame)

    assert det is not None
    assert det.label == "person"
    assert det.bbox == (200, 100, 400, 300)
    assert det.cx == 300.0
    assert det.cy == 170.0
    assert det.error_px == (300.0 - 320.0, 170.0 - 240.0)


def test_detect_target_object_excludes_person() -> None:
    import numpy as np

    cfg = _load_config()
    vision = VisionPipeline(cfg, mock=True)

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

        def predict(self, *args, **kwargs):
            return [SimpleNamespace(boxes=self._boxes, names=self.names)]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Only a person in frame -> must not be selected for grasping
    vision._yolo = _FakeYOLO([_FakeBox([50, 50, 300, 400], cls_id=0)])
    assert vision.detect_target_object(frame) is None

    # Person + cup -> skips person and selects cup
    vision._yolo = _FakeYOLO([
        _FakeBox([50, 50, 300, 400], cls_id=0),
        _FakeBox([320, 200, 380, 280], cls_id=41),
    ])
    det = vision.detect_target_object(frame)
    assert det is not None
    assert det.label == "yolo_obj"
    assert det.bbox == (320, 200, 380, 280)


def test_resolve_yolo_model_path_uses_models_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    resolved_bare = VisionPipeline._resolve_yolo_model_path("yolo26n.pt")
    assert resolved_bare == str(tmp_path / "models" / "yolo26n.pt") or resolved_bare == str(
        tmp_path.joinpath("models", "yolo26n.pt").relative_to(tmp_path)
    )
    assert (tmp_path / "models").is_dir()

    resolved_explicit = VisionPipeline._resolve_yolo_model_path("models/custom.pt")
    assert resolved_explicit.replace("\\", "/") == "models/custom.pt"


def test_visual_servo_timeout_returns_to_lookout() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)
    fsm.transition(ArmState.VISUAL_SERVO)

    fsm._last_detection_at -= 3.0
    cmd = fsm.step({"distance_mm": 200.0}, None, None)
    assert cmd == {"cmd": "move_pose", "pose": "LOOKOUT"}
    assert fsm.state == ArmState.LOOKOUT


def test_deliver_synchronizes_on_telemetry_angles() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)
    fsm.deliver_palm_xyz = (0.18, -0.08, 0.18)
    fsm.transition(ArmState.DELIVER)

    # Not yet at target angles -> stays in deliver_step 0 with closed gripper
    cmd1 = fsm.step({"state": {"angles": {"base": 0.0, "shoulder": 0.0, "elbow": 0.0, "wrist_pitch": 0.0, "gripper": 12.0}}}, None, None)
    assert fsm.state == ArmState.DELIVER
    assert fsm._deliver_step == 0
    assert cmd1["joints"]["gripper"] == fsm._gripper_close_deg

    # Telemetry matches target angles -> advances to deliver_step 1 (opening gripper)
    cmd2 = fsm.step({"state": {"angles": {**cmd1["joints"]}}}, None, None)
    assert fsm.state == ArmState.DELIVER
    assert fsm._deliver_step == 1

    # Gripper opens and settles -> transitions to LOOKOUT
    fsm._deliver_open_at -= 0.3
    open_angles = dict(cmd2["joints"])
    open_angles["gripper"] = float(cfg["poses"]["LOOKOUT"]["gripper"])
    fsm.step({"state": {"angles": open_angles}}, None, None)
    assert fsm.state == ArmState.LOOKOUT


def test_rangefinder_discards_out_of_range_outliers() -> None:
    from rpi_client.sensors import Rangefinder

    cfg = _load_config()
    rf = Rangefinder(cfg, mock=True)
    rf.set_mock_distance_mm(100.0)
    assert rf.read_mm() == 100.0
    rf.set_mock_distance_mm(8190.0)
    assert rf.read_mm() == 100.0
    rf.close()


def test_slew_search_handles_extended_and_near_table_targets() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)

    for tx, ty in ((0.26, 0.05), (0.38, 0.05), (0.10, 0.02)):
        fsm.target_table_xyz = (tx, ty, 0.0)
        fsm.transition(ArmState.SLEW_SEARCH)
        cmd = fsm.step({"distance_mm": 200.0}, None, None)
        assert fsm.state == ArmState.SLEW_SEARCH
        assert cmd["cmd"] == "set_joints"

    # Target behind the robot's base soft limits still aborts to LOOKOUT
    fsm.target_table_xyz = (-0.20, 0.0, 0.0)
    fsm.transition(ArmState.SLEW_SEARCH)
    cmd_back = fsm.step({"distance_mm": 200.0}, None, None)
    assert fsm.state == ArmState.LOOKOUT
    assert cmd_back == {"cmd": "move_pose", "pose": "LOOKOUT"}


def test_detect_pointing_gesture_casts_ray_from_finger_3d_position() -> None:
    import math
    import numpy as np

    cfg = _load_config()
    cfg["vision"]["gesture_confirm_frames"] = 1
    vision = VisionPipeline(cfg, mock=True)

    # Camera at (0.29, 0.0, 0.32), looking along +X (base=0, pitch=0)
    # Finger MCP at world (0.79, 0.15, 0.25) -> in camera frame: Z_c = 0.50m, X_c = -0.15m, Y_c = +0.07m
    # Pointing toward table target (0.20, 0.05, 0.0) -> dir_world = (-0.59, -0.10, -0.25)
    # In camera frame: dx_cam = +0.10, dy_cam = +0.25, dz_cam = -0.59
    tx_scale = 2.0 * math.tan(math.radians(vision.hfov_deg) / 2.0)
    ty_scale = 2.0 * math.tan(math.radians(vision.vfov_deg) / 2.0)

    z_c = 0.50
    mcp_x_img = 0.5 + (-0.15 / z_c) / tx_scale
    mcp_y_img = 0.5 + (0.07 / z_c) / ty_scale

    # Build image landmarks (21 points) & metric world landmarks
    lm = [SimpleNamespace(x=mcp_x_img, y=mcp_y_img, z=0.0) for _ in range(21)]
    wlm = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)]

    # Wrist (0) 9 cm above MCP (5) so pointing downward extends away from wrist
    wlm[0] = SimpleNamespace(x=0.0, y=-0.09, z=0.0)
    lm[0] = SimpleNamespace(x=mcp_x_img, y=mcp_y_img + (-0.09 / z_c) / ty_scale, z=0.0)
    wlm[9] = SimpleNamespace(x=-0.03, y=0.0, z=0.0)
    lm[9] = SimpleNamespace(x=mcp_x_img + (-0.03 / z_c) / tx_scale, y=mcp_y_img, z=0.0)
    wlm[17] = SimpleNamespace(x=-0.06, y=0.02, z=0.0)
    lm[17] = SimpleNamespace(x=mcp_x_img + (-0.06 / z_c) / tx_scale, y=mcp_y_img + (0.02 / z_c) / ty_scale, z=0.0)

    # Index finger extended along (-0.59, -0.10, -0.25) -> cam (+0.10, +0.25, -0.59)
    scale = 0.08 / math.sqrt(0.10**2 + 0.25**2 + 0.59**2)
    dx, dy, dz = 0.10 * scale, 0.25 * scale, -0.59 * scale
    wlm[5] = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    wlm[6] = SimpleNamespace(x=dx * 0.5, y=dy * 0.5, z=dz * 0.5)
    wlm[8] = SimpleNamespace(x=dx, y=dy, z=dz)
    for idx, f in ((6, 0.5), (8, 1.0)):
        zc_i = z_c + dz * f
        lm[idx] = SimpleNamespace(
            x=0.5 + ((-0.15 + dx * f) / zc_i) / tx_scale,
            y=0.5 + ((0.07 + dy * f) / zc_i) / ty_scale,
            z=dz * f,
        )

    # Curl middle, ring, pinky toward wrist (above MCP)
    for mcp_i, pip_i, tip_i in ((9, 10, 12), (13, 14, 16), (17, 18, 20)):
        lm[pip_i] = SimpleNamespace(x=lm[mcp_i].x, y=lm[mcp_i].y + 0.04, z=0.0)
        lm[tip_i] = SimpleNamespace(x=lm[mcp_i].x, y=lm[mcp_i].y - 0.02, z=0.0)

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

    # Mock cv2.cvtColor only if cv2 is None; in real env cv2 is available
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = vision.detect_pointing_gesture(
        frame,
        camera_origin_xyz=(0.29, 0.0, 0.32),
        base_deg=0.0,
        camera_pitch_deg=0.0,
    )
    assert res is not None
    hx, hy, hz = res.table_target_xyz
    assert abs(hx - 0.20) < 0.03
    assert abs(hy - 0.05) < 0.03
    assert hz == 0.0
    assert res.ray_dir_xyz is not None
    rx, ry, rz = res.ray_dir_xyz
    # Expected unit ray direction: (-0.59, -0.10, -0.25) normalized
    assert rx < -0.8
    assert ry < 0.0
    assert rz < 0.0


def test_slew_search_sweeps_along_pointing_ray_vector() -> None:
    import math

    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)

    # Pointing ray hits (0.22, 0.0) and points along +Y (tangential to base radius)
    gesture = PointingGestureResult(
        table_target_xyz=(0.22, 0.0, 0.0),
        palm_deliver_xyz=(0.18, -0.08, 0.18),
        confidence=0.95,
        ray_dir_xyz=(0.0, 0.9, -0.43589),
    )
    fsm.step({"distance_mm": 200.0}, gesture, None, hand_detected=True)
    assert fsm.state == ArmState.SLEW_SEARCH

    # First step moves to anchor (0.22, 0.0, 0.12)
    cmd0 = fsm.step({"distance_mm": 200.0}, None, None)
    assert cmd0["cmd"] == "set_joints"
    x0, y0, _ = kin.forward_kinematics(
        cmd0["joints"]["base"],
        cmd0["joints"]["shoulder"],
        cmd0["joints"]["elbow"],
        cmd0["joints"]["wrist_pitch"],
    )
    assert abs(x0 - 0.22) < 0.01
    assert abs(y0 - 0.0) < 0.01

    # Advance time: end-effector moves along +Y (the ray's XY tangent) while X stays near 0.22
    for _ in range(5):
        fsm._last_slew_tick -= 0.1
        cmd = fsm.step({"distance_mm": 200.0}, None, None)
    x1, y1, _ = kin.forward_kinematics(
        cmd["joints"]["base"],
        cmd["joints"]["shoulder"],
        cmd["joints"]["elbow"],
        cmd["joints"]["wrist_pitch"],
    )
    assert abs(x1 - 0.22) < 0.015
    assert y1 > y0 + 0.02

    # When object is detected after settle time, transitions to VISUAL_SERVO
    det = ObjectDetection(cx=320.0, cy=240.0, bbox=(300, 220, 340, 260), error_px=(0.0, 0.0))
    fsm._state_entered_at -= 0.6
    fsm._last_slew_tick -= 0.05
    fsm.step({"distance_mm": 200.0}, None, det)
    assert fsm.state == ArmState.VISUAL_SERVO


def test_slew_search_reverses_at_workspace_limit_and_times_out_to_lookout() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)

    # Ray pointing radially outward from near max reach (0.29, 0.0)
    gesture = PointingGestureResult(
        table_target_xyz=(0.29, 0.0, 0.0),
        palm_deliver_xyz=(0.18, -0.08, 0.18),
        confidence=0.95,
        ray_dir_xyz=(0.95, 0.0, -0.31),
    )
    fsm.step({"distance_mm": 200.0}, gesture, None, hand_detected=True)
    fsm.step({"distance_mm": 200.0}, None, None)

    # Stepping outward hits reach limit and reverses sweep direction (-1.0)
    for _ in range(6):
        fsm._last_slew_tick -= 0.15
        fsm.step({"distance_mm": 200.0}, None, None)
        if fsm._slew_dir < 0:
            break
    assert fsm._slew_dir == -1.0

    # Timeout without detection returns to LOOKOUT
    fsm._state_entered_at -= fsm._slew_search_timeout_s + 0.5
    cmd_timeout = fsm.step({"distance_mm": 200.0}, None, None)
    assert fsm.state == ArmState.LOOKOUT
    assert cmd_timeout == {"cmd": "move_pose", "pose": "LOOKOUT"}


def test_detect_pointing_gesture_clamps_far_away_hit_to_hand_bearing() -> None:
    import math
    import numpy as np

    cfg = _load_config()
    cfg["vision"]["gesture_confirm_frames"] = 1
    vision = VisionPipeline(cfg, mock=True)

    tx_scale = 2.0 * math.tan(math.radians(vision.hfov_deg) / 2.0)
    ty_scale = 2.0 * math.tan(math.radians(vision.vfov_deg) / 2.0)
    z_c = 0.50

    lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    wlm = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)]
    wlm[0] = SimpleNamespace(x=0.0, y=-0.09, z=0.0)
    lm[0] = SimpleNamespace(x=0.5, y=0.5 + (-0.09 / z_c) / ty_scale, z=0.0)
    wlm[9] = SimpleNamespace(x=-0.03, y=0.0, z=0.0)
    lm[9] = SimpleNamespace(x=0.5 + (-0.03 / z_c) / tx_scale, y=0.5, z=0.0)
    wlm[17] = SimpleNamespace(x=-0.06, y=0.02, z=0.0)
    lm[17] = SimpleNamespace(x=0.5 + (-0.06 / z_c) / tx_scale, y=0.5 + (0.02 / z_c) / ty_scale, z=0.0)

    # Finger points right and down AND away from camera (+dz_cam)
    dx, dy, dz = 0.04, 0.05, 0.04
    wlm[5] = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    wlm[6] = SimpleNamespace(x=dx * 0.5, y=dy * 0.5, z=dz * 0.5)
    wlm[8] = SimpleNamespace(x=dx, y=dy, z=dz)
    for idx, f in ((6, 0.5), (8, 1.0)):
        zc_i = z_c + dz * f
        lm[idx] = SimpleNamespace(
            x=0.5 + ((dx * f) / zc_i) / tx_scale,
            y=0.5 + ((dy * f) / zc_i) / ty_scale,
            z=dz * f,
        )

    for mcp_i, pip_i, tip_i in ((9, 10, 12), (13, 14, 16), (17, 18, 20)):
        lm[pip_i] = SimpleNamespace(x=lm[mcp_i].x, y=lm[mcp_i].y + 0.04, z=0.0)
        lm[tip_i] = SimpleNamespace(x=lm[mcp_i].x, y=lm[mcp_i].y - 0.02, z=0.0)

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
        frame,
        camera_origin_xyz=(0.18, 0.22, 0.32),
        base_deg=50.0,
        camera_pitch_deg=-3.0,
    )
    assert res is not None
    hx, hy, hz = res.table_target_xyz
    assert hz == 0.0
    assert abs(math.hypot(hx, hy) - 0.24) < 1e-6
    assert res.target_base_deg is not None
    # Hand is centered at base=50 deg and points right (+dx_cam) -> base decreases slightly (~40 deg), not to 0 deg
    assert 30.0 < res.target_base_deg < 50.0
    assert res.cam_ray_xyz is not None


def test_slew_search_ignores_unreachable_objects_and_continues_along_ray() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)

    # Pointing ray starts at (0.26, 0.0) and points along +X (pitch=-60 deg, so cy=20 projects >0.39m, out of reach)
    gesture = PointingGestureResult(
        table_target_xyz=(0.26, 0.0, 0.0),
        palm_deliver_xyz=(0.18, -0.08, 0.18),
        confidence=0.95,
        ray_dir_xyz=(0.9, 0.0, -0.43589),
    )
    fsm.step({"distance_mm": 200.0}, gesture, None, hand_detected=True)
    cmd0 = fsm.step({"distance_mm": 200.0}, None, None)
    assert cmd0["cmd"] == "set_joints"

    # Unreachable object near top of frame (projects beyond IK reach)
    far_det = ObjectDetection(cx=320.0, cy=20.0, bbox=(300, 5, 340, 35), error_px=(0.0, -232.0))
    fsm._state_entered_at -= 0.6
    for _ in range(4):
        fsm._last_slew_tick -= 0.1
        cmd = fsm.step({"distance_mm": 200.0}, None, far_det)
        # Must stay in SLEW_SEARCH and keep advancing along +X
        assert fsm.state == ArmState.SLEW_SEARCH
    assert fsm._slew_offset_m > 0.02

    # Once a reachable object appears lower in frame (table hit inside reach), transitions to VISUAL_SERVO
    near_det = ObjectDetection(cx=320.0, cy=440.0, bbox=(300, 420, 340, 460), error_px=(0.0, 188.0))
    fsm._last_slew_tick -= 0.05
    fsm.step({"distance_mm": 200.0}, None, near_det)
    assert fsm.state == ArmState.VISUAL_SERVO


def test_slew_search_sweeps_full_reachable_zone_beyond_12cm_and_exits_at_both_limits() -> None:
    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)

    # Start near inner limit (0.17, 0.0) pointing radially outward (+X): reachable zone extends ~0.19m (> 0.12m)
    gesture = PointingGestureResult(
        table_target_xyz=(0.17, 0.0, 0.0),
        palm_deliver_xyz=(0.18, -0.08, 0.18),
        confidence=0.95,
        ray_dir_xyz=(0.9, 0.0, -0.43589),
    )
    fsm.step({"distance_mm": 200.0}, gesture, None, hand_detected=True)
    fsm.step({"distance_mm": 200.0}, None, None)

    max_offset = 0.0
    for _ in range(30):
        fsm._last_slew_tick -= 0.15
        fsm.step({"distance_mm": 200.0}, None, None)
        max_offset = max(max_offset, fsm._slew_offset_m)
        if fsm._slew_dir < 0:
            break
    # Must sweep past the old 0.12m cap to the actual IK workspace limit
    assert max_offset > 0.12
    assert fsm._slew_dir == -1.0

    # Continue sweeping backward until hitting the inner workspace limit -> returns to LOOKOUT
    for _ in range(40):
        fsm._last_slew_tick -= 0.15
        cmd = fsm.step({"distance_mm": 200.0}, None, None)
        if fsm.state == ArmState.LOOKOUT:
            assert cmd == {"cmd": "move_pose", "pose": "LOOKOUT"}
            break
    assert fsm.state == ArmState.LOOKOUT


def test_detect_target_objects_allows_skipping_unreachable_for_reachable() -> None:
    import numpy as np

    cfg = _load_config()
    kin = ManipulatorKinematics(cfg)
    fsm = ManipulatorFSM(cfg, kin)
    vision = VisionPipeline(cfg, mock=True)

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
        names = {41: "cup", 39: "bottle"}

        def predict(self, *args, **kwargs):
            # First box is high in the frame (unreachable), second box is on the table (reachable)
            return [
                SimpleNamespace(
                    boxes=[
                        _FakeBox([300, 5, 340, 35], cls_id=41),
                        _FakeBox([300, 220, 340, 260], cls_id=39),
                    ],
                    names=self.names,
                )
            ]

    vision._yolo = _FakeYOLO()
    ik = kin.inverse_kinematics(0.28, 0.0, 0.12, pitch_deg=-60.0)
    telemetry = {"state": {"angles": ik.to_dict()}}
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    candidates = vision.detect_target_objects(frame)
    assert len(candidates) == 2
    selected = next((det for det in candidates if fsm.is_detection_reachable(telemetry, det)), None)
    assert selected is not None
    assert selected.bbox == (300, 220, 340, 260)


def test_detect_target_objects_falls_back_to_opencv_when_yolo_empty() -> None:
    import numpy as np

    cfg = _load_config()
    vision = VisionPipeline(cfg, mock=True)
    seen_confs: list[float] = []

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
        names = {0: "person"}

        def predict(self, *args, **kwargs):
            seen_confs.append(float(kwargs["conf"]))
            return [SimpleNamespace(boxes=[_FakeBox([10, 10, 120, 200], cls_id=0)], names=self.names)]

    vision._yolo = _FakeYOLO()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Saturated green object inside person bbox (ignored) and saturated blue object outside (picked up)
    frame[40:90, 40:90] = (0, 255, 0)
    frame[240:290, 300:350] = (255, 0, 0)

    detections = vision.detect_target_objects(frame)
    assert seen_confs == [0.25]
    assert len(detections) == 1
    assert detections[0].label == "cv_obj"
    assert detections[0].bbox[0] >= 295






