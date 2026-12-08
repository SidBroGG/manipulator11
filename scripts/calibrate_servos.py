"""Interactive console utility for smooth, safe microsecond servo calibration without dropping PWM hold."""

from __future__ import annotations

import argparse
import copy
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpi_client.actuators import MockPigpio, angle_to_pulsewidth, pulsewidth_to_angle  # noqa: E402

MIN_US = 500
MAX_US = 2500
DEFAULT_SPEED_US_S = 400.0

DEFAULT_CONFIG: Dict[str, Any] = {
    "geometry": {
        "H_base_m": 0.085,
        "L1_m": 0.145,
        "L2_m": 0.140,
        "L3_m": 0.115,
    },
    "network": {
        "rpi_host": "192.168.50.64",
        "cmd_port": 5555,
        "video_port": 5556,
        "video_width": 640,
        "video_height": 480,
        "video_fps": 30,
        "jpeg_quality": 80,
    },
    "safety": {
        "watchdog_timeout_s": 1.5,
        "control_hz": 50,
        "max_servo_speed_deg_s": 60.0,
        "park_tolerance_deg": 1.5,
    },
    "stepper": {
        "gpio_step": 17,
        "gpio_dir": 27,
        "MICROSTEP": 1,
        "steps_per_rev": 200,
        "gear_ratio": 4.0,
        "min_angle_deg": -135.0,
        "max_angle_deg": 135.0,
        "max_speed_steps_s": 400.0,
        "accel_steps_s2": 800.0,
    },
    "servos": {
        "shoulder_a": {
            "gpio": 26,
            "us_min": 550,
            "us_max": 2450,
            "angle_min": 0.0,
            "angle_max": 180.0,
            "inverted": False,
            "load_bearing": True,
        },
        "shoulder_b": {
            "gpio": 19,
            "us_min": 560,
            "us_max": 2440,
            "angle_min": 0.0,
            "angle_max": 180.0,
            "inverted": True,
            "load_bearing": True,
        },
        "elbow": {
            "gpio": 13,
            "us_min": 550,
            "us_max": 2450,
            "angle_min": 0.0,
            "angle_max": 180.0,
            "inverted": False,
            "load_bearing": True,
        },
        "wrist_pitch": {
            "gpio": 6,
            "us_min": 550,
            "us_max": 2450,
            "angle_min": 0.0,
            "angle_max": 180.0,
            "inverted": False,
            "load_bearing": True,
        },
        "wrist_roll": {
            "gpio": 5,
            "us_min": 500,
            "us_max": 2500,
            "angle_min": 0.0,
            "angle_max": 180.0,
            "inverted": False,
            "load_bearing": False,
        },
        "gripper": {
            "gpio": 22,
            "us_min": 700,
            "us_max": 2100,
            "angle_min": 0.0,
            "angle_max": 90.0,
            "inverted": False,
            "load_bearing": False,
        },
    },
    "poses": {
        "PARK": {
            "base": 0.0,
            "shoulder": 20.0,
            "elbow": 150.0,
            "wrist_pitch": 130.0,
            "wrist_roll": 90.0,
            "gripper": 10.0,
        },
        "LOOKOUT": {
            "base": 0.0,
            "shoulder": 75.0,
            "elbow": 105.0,
            "wrist_pitch": 120.0,
            "wrist_roll": 90.0,
            "gripper": 75.0,
        },
    },
    "sensors": {
        "vl53l0x_timing_budget_us": 20000,
        "vl53l0x_median_window": 5,
        "laser_offset_px": [0, 12],
        "laser_offset_m": [0.0, 0.0, -0.015],
        "grasp_distance_mm": 65.0,
    },
    "vision": {
        "hand_landmarker_model": "models/hand_landmarker.task",
        "yolo_model": "models/yolo26n.pt",
        "camera_hfov_deg": 54.0,
        "camera_vfov_deg": 41.0,
    },
}


def load_or_create_config(path: Path) -> Dict[str, Any]:
    """Load config from path, or create and return a default config if missing."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        config = copy.deepcopy(DEFAULT_CONFIG)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
        print(f"Config not found at {path}; created default config.")
        return config
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clamp_us(value: int) -> int:
    """Clamp pulsewidth to safe standard servo bounds [500, 2500] us."""
    return max(MIN_US, min(MAX_US, int(value)))


def smoothstep_cos(t: float) -> float:
    """Cosine ease-in-out curve mapping t in [0, 1] -> [0, 1] with zero endpoint velocity."""
    t_clamped = max(0.0, min(1.0, t))
    return 0.5 * (1.0 - math.cos(math.pi * t_clamped))


def smooth_move_servos(
    pi: Any,
    servos_cfg: Dict[str, Dict[str, Any]],
    current_us: Dict[str, int],
    targets_us: Dict[str, int],
    control_hz: float = 50.0,
    speed_us_s: float = DEFAULT_SPEED_US_S,
    step_delay: Optional[float] = None,
) -> None:
    """Smoothly interpolate one or more servos from current_us to targets_us using cosine easing."""
    if not targets_us:
        return

    hz = max(10.0, float(control_hz))
    speed = max(20.0, float(speed_us_s))
    delay = (1.0 / hz) if step_delay is None else max(0.0, float(step_delay))

    start_us = {name: int(current_us[name]) for name in targets_us}
    clamped_targets = {name: clamp_us(us) for name, us in targets_us.items()}
    max_delta = max(abs(clamped_targets[name] - start_us[name]) for name in clamped_targets)

    if max_delta == 0:
        return

    duration_s = max(1.0 / hz, max_delta / speed)
    n_steps = max(1, int(round(duration_s * hz)))

    def _apply_alpha(alpha: float) -> None:
        for name, target in clamped_targets.items():
            start = start_us[name]
            interp = int(round(start + alpha * (target - start)))
            if interp != current_us[name]:
                pi.set_servo_pulsewidth(int(servos_cfg[name]["gpio"]), interp)
                current_us[name] = interp

    if delay <= 0.0:
        for step in range(1, n_steps + 1):
            _apply_alpha(smoothstep_cos(step / n_steps))
    else:
        t_start = time.monotonic()
        next_tick = t_start
        while True:
            t_norm = min(1.0, (time.monotonic() - t_start) / duration_s)
            _apply_alpha(smoothstep_cos(t_norm))
            if t_norm >= 1.0:
                break
            next_tick += delay
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                # Re-sync deadline if a tick overran significantly
                next_tick = time.monotonic()

    # Ensure exact final targets are applied
    for name, target in clamped_targets.items():
        if current_us[name] != target:
            pi.set_servo_pulsewidth(int(servos_cfg[name]["gpio"]), target)
            current_us[name] = target


def park_targets_us(servos_cfg: Dict[str, Dict[str, Any]], park_pose: Dict[str, Any]) -> Dict[str, int]:
    """Compute target PARK pulsewidths for all configured servos."""
    targets: Dict[str, int] = {}
    for name, cfg in servos_cfg.items():
        axis = "shoulder" if name.startswith("shoulder_") else name
        targets[name] = clamp_us(angle_to_pulsewidth(float(park_pose[axis]), cfg))
    return targets


def _parse_relative_us(cmd: str) -> Optional[int]:
    """Parse signed relative microsecond offset like +10, -25, +150."""
    if len(cmd) >= 2 and cmd[0] in ("+", "-") and cmd[1:].isdigit():
        return int(cmd)
    return None


def _build_servo_targets(
    active: str,
    target_val: int,
    servos: Dict[str, Dict[str, Any]],
    current_us: Dict[str, int],
    shoulder_sync: bool,
) -> Dict[str, int]:
    """Build target pulsewidth map, applying inverse sync for shoulder_a/b when enabled."""
    clamped = clamp_us(target_val)
    targets = {active: clamped}
    if shoulder_sync and active in ("shoulder_a", "shoulder_b"):
        pair = "shoulder_b" if active == "shoulder_a" else "shoulder_a"
        if pair in servos:
            applied_delta = clamped - current_us[active]
            targets[pair] = clamp_us(current_us[pair] - applied_delta)
    return targets


def calibrate(
    config_path: str,
    mock: bool = False,
    speed_us_s: float = DEFAULT_SPEED_US_S,
) -> None:
    path = Path(config_path)
    config: Dict[str, Any] = load_or_create_config(path)

    if mock:
        pi = MockPigpio()
    else:
        import pigpio  # type: ignore

        pi = pigpio.pi()
        if not pi.connected:
            raise RuntimeError("Cannot connect to pigpiod. Start it with 'sudo pigpiod'.")

    servos: Dict[str, Dict[str, Any]] = config["servos"]
    park_pose: Dict[str, Any] = config["poses"]["PARK"]
    safety = config.get("safety", {})
    # Oversample 50 Hz servo PWM (>= 100 Hz) to avoid frame-skipping beat jitter
    control_hz = max(100.0, float(safety.get("control_hz", 50.0)))
    step_delay = 0.0 if mock else (1.0 / control_hz)
    speed = max(20.0, float(speed_us_s))

    # Immediately enable active PWM hold on all servos at PARK pulsewidths
    current_us = park_targets_us(servos, park_pose)
    for name, cfg in servos.items():
        pi.set_servo_pulsewidth(int(cfg["gpio"]), current_us[name])

    shoulder_sync = True

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    prev_sigterm = None
    is_main = threading.current_thread() is threading.main_thread()
    if is_main:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)

    names = list(servos.keys())
    active = names[0]
    print("=== Safe Smooth Servo Calibration (Active PWM Hold Enabled) ===")
    print("Servos:", ", ".join(names))
    print(
        "Commands: <name> | shoulder | +N / -N | <us_value> | min | mid | max | park | "
        "speed <us/s> | sync | set_min | set_max | set_park | save | quit"
    )

    try:
        while True:
            cfg = servos[active]
            sync_tag = " [SYNC]" if (shoulder_sync and active.startswith("shoulder_")) else ""
            prompt = (
                f"[{active}{sync_tag} GPIO={cfg['gpio']} cur={current_us[active]}us "
                f"min={cfg['us_min']} max={cfg['us_max']} spd={int(speed)}us/s]> "
            )
            try:
                cmd = input(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not cmd:
                continue

            if cmd == "shoulder" and "shoulder_a" in servos:
                active = "shoulder_a"
                shoulder_sync = True
                continue

            if cmd in servos:
                active = cmd
                continue

            rel = _parse_relative_us(cmd)
            if rel is not None:
                targets = _build_servo_targets(active, current_us[active] + rel, servos, current_us, shoulder_sync)
                smooth_move_servos(
                    pi, servos, current_us, targets,
                    control_hz=control_hz, speed_us_s=speed, step_delay=step_delay,
                )
            elif cmd.isdigit():
                targets = _build_servo_targets(active, int(cmd), servos, current_us, shoulder_sync)
                smooth_move_servos(
                    pi, servos, current_us, targets,
                    control_hz=control_hz, speed_us_s=speed, step_delay=step_delay,
                )
            elif cmd in ("min", "max", "mid"):
                if cmd == "min":
                    raw_target = int(cfg["us_min"])
                elif cmd == "max":
                    raw_target = int(cfg["us_max"])
                else:
                    raw_target = (int(cfg["us_min"]) + int(cfg["us_max"])) // 2
                targets = _build_servo_targets(active, raw_target, servos, current_us, shoulder_sync)
                smooth_move_servos(
                    pi, servos, current_us, targets,
                    control_hz=control_hz, speed_us_s=speed, step_delay=step_delay,
                )
            elif cmd == "park":
                smooth_move_servos(
                    pi, servos, current_us, park_targets_us(servos, park_pose),
                    control_hz=control_hz, speed_us_s=speed, step_delay=step_delay,
                )
            elif cmd.startswith("speed "):
                parts = cmd.split(maxsplit=1)
                if len(parts) == 2 and parts[1].replace(".", "", 1).isdigit():
                    speed = max(20.0, min(2000.0, float(parts[1])))
                    print(f"Smooth speed set to {speed:.0f} us/s")
                else:
                    print("Usage: speed <us_per_sec> (20..2000)")
            elif cmd == "sync":
                shoulder_sync = not shoulder_sync
                print(f"Shoulder A/B inverse sync: {'ON' if shoulder_sync else 'OFF'}")
            elif cmd == "set_min":
                if shoulder_sync and active in ("shoulder_a", "shoulder_b"):
                    for sname in ("shoulder_a", "shoulder_b"):
                        if sname in servos:
                            scfg = servos[sname]
                            key = "us_max" if scfg.get("inverted", False) else "us_min"
                            scfg[key] = current_us[sname]
                            print(f"Updated {sname}.{key} = {scfg[key]}")
                else:
                    cfg["us_min"] = current_us[active]
                    print(f"Updated {active}.us_min = {cfg['us_min']}")
            elif cmd == "set_max":
                if shoulder_sync and active in ("shoulder_a", "shoulder_b"):
                    for sname in ("shoulder_a", "shoulder_b"):
                        if sname in servos:
                            scfg = servos[sname]
                            key = "us_min" if scfg.get("inverted", False) else "us_max"
                            scfg[key] = current_us[sname]
                            print(f"Updated {sname}.{key} = {scfg[key]}")
                else:
                    cfg["us_max"] = current_us[active]
                    print(f"Updated {active}.us_max = {cfg['us_max']}")
            elif cmd == "set_park":
                axis = "shoulder" if active.startswith("shoulder_") else active
                park_pose[axis] = pulsewidth_to_angle(current_us[active], cfg)
                print(
                    f"Updated poses.PARK.{axis} = {park_pose[axis]} deg "
                    f"(from {active}={current_us[active]}us)"
                )
            elif cmd == "save":
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(config, f, indent=2)
                    f.write("\n")
                print(f"Saved calibration to {path}")
            elif cmd in ("quit", "exit", "q"):
                break
            else:
                print("Unknown command.")
    finally:
        if is_main and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        # Smoothly return all servos to PARK before releasing PWM
        print("Smoothly returning to PARK...")
        smooth_move_servos(
            pi,
            servos,
            current_us,
            park_targets_us(servos, park_pose),
            control_hz=control_hz,
            speed_us_s=speed,
            step_delay=step_delay,
        )
        if not mock:
            time.sleep(0.3)
        for cfg in servos.values():
            pi.set_servo_pulsewidth(int(cfg["gpio"]), 0)
        pi.stop()
        print("Returned to PARK and released PWM.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe Smooth Servo Microsecond Calibration")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--mock", action="store_true", help="Run without physical pigpio")
    parser.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_SPEED_US_S,
        help="Smooth interpolation speed in us/s (default: 400)",
    )
    args = parser.parse_args()
    calibrate(args.config, mock=args.mock, speed_us_s=args.speed)


if __name__ == "__main__":
    main()
