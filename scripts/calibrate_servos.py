"""Interactive console utility for smooth, safe microsecond servo calibration without dropping PWM hold."""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import load_config  # noqa: E402
from rpi_client.actuators import MockPigpio, angle_to_pulsewidth, pulsewidth_to_angle  # noqa: E402

try:
    import pigpio  # type: ignore
except ImportError:
    pigpio = None

MIN_US = 500
MAX_US = 2500
DEFAULT_SPEED_US_S = 400.0


def load_or_create_config(path: Path) -> Dict[str, Any]:
    """Load config from path; raise FileNotFoundError if missing."""
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return load_config(path)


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


def _parse_degree_command(cmd: str) -> Optional[Tuple[bool, float]]:
    """Parse degree command like 'deg 45', '45deg', '+10deg', 'deg -5.5', '30d'.

    Returns (is_relative, value_deg) or None if not a degree command.
    """
    s = cmd.strip().lower()
    if s.startswith("deg "):
        arg = s[4:].strip()
    elif s.endswith("deg"):
        arg = s[:-3].strip()
    elif s.endswith("d"):
        arg = s[:-1].strip()
    else:
        return None

    if not arg:
        return None

    is_relative = arg[0] in ("+", "-")
    try:
        val = float(arg)
    except ValueError:
        return None

    if not math.isfinite(val):
        return None
    return is_relative, val


def _build_degree_targets(
    active: str,
    target_angle: float,
    servos: Dict[str, Dict[str, Any]],
    shoulder_sync: bool = True,
) -> Dict[str, int]:
    """Build target pulsewidth map from a target angle in degrees."""
    targets = {active: clamp_us(angle_to_pulsewidth(target_angle, servos[active]))}
    if shoulder_sync and active in ("shoulder_a", "shoulder_b"):
        pair = "shoulder_b" if active == "shoulder_a" else "shoulder_a"
        if pair in servos:
            targets[pair] = clamp_us(angle_to_pulsewidth(target_angle, servos[pair]))
    return targets


def _build_servo_targets(
    active: str,
    target_val: int,
    servos: Dict[str, Dict[str, Any]],
    current_us: Dict[str, int],
    shoulder_sync: bool = True,
) -> Dict[str, int]:
    """Build target pulsewidth map, applying proportional sync for shoulder_a/b when enabled."""
    clamped = clamp_us(target_val)
    targets = {active: clamped}
    if shoulder_sync and active in ("shoulder_a", "shoulder_b"):
        pair = "shoulder_b" if active == "shoulder_a" else "shoulder_a"
        if pair in servos:
            active_cfg = servos[active]
            pair_cfg = servos[pair]
            applied_delta = clamped - current_us[active]
            a_span_active = float(active_cfg["angle_max"]) - float(active_cfg["angle_min"])
            a_span_pair = float(pair_cfg["angle_max"]) - float(pair_cfg["angle_min"])
            us_span_active = float(active_cfg["us_max"]) - float(active_cfg["us_min"])
            us_span_pair = float(pair_cfg["us_max"]) - float(pair_cfg["us_min"])
            sign = -1.0 if bool(active_cfg.get("inverted", False)) != bool(pair_cfg.get("inverted", False)) else 1.0
            if a_span_active > 0.0 and a_span_pair > 0.0 and us_span_active != 0.0:
                scale_active = us_span_active / a_span_active
                scale_pair = us_span_pair / a_span_pair
                pair_delta = sign * applied_delta * (scale_pair / scale_active)
            else:
                pair_delta = sign * applied_delta
            targets[pair] = clamp_us(round(current_us[pair] + pair_delta))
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
        if pigpio is None:
            raise RuntimeError("pigpio Python module is not installed. Run with --mock or install pigpio.")
        pi = pigpio.pi()
        if not pi.connected:
            raise RuntimeError("Cannot connect to pigpiod. Start it with 'sudo pigpiod'.")

    servos: Dict[str, Dict[str, Any]] = config["servos"]
    park_pose: Dict[str, Any] = config["poses"]["PARK"]
    safety = config.get("safety", {})
    control_hz = max(10.0, float(safety.get("control_hz", 50.0)))
    step_delay = 0.0 if mock else (1.0 / control_hz)
    speed = max(20.0, float(speed_us_s))

    # Preserve already-active PWM channels to avoid startup jerks; park only inactive channels
    park_targets = park_targets_us(servos, park_pose)
    current_us: Dict[str, int] = {}
    pigpio_error = getattr(pigpio, "error", None)
    for name, cfg in servos.items():
        gpio = int(cfg["gpio"])
        active_pw = 0
        if hasattr(pi, "get_servo_pulsewidth"):
            try:
                active_pw = int(pi.get_servo_pulsewidth(gpio))
            except Exception as exc:
                if pigpio_error is not None and isinstance(exc, pigpio_error):
                    active_pw = 0
                else:
                    raise
        if MIN_US <= active_pw <= MAX_US:
            current_us[name] = active_pw
        else:
            current_us[name] = park_targets[name]
            pi.set_servo_pulsewidth(gpio, current_us[name])

    shoulder_sync = True

    def _move_servos(targets: Dict[str, int]) -> None:
        smooth_move_servos(
            pi, servos, current_us, targets,
            control_hz=control_hz, speed_us_s=speed, step_delay=step_delay,
        )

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
        "Commands: <name> | shoulder | +N / -N | <us_value> | deg <angle> / <angle>deg | "
        "min | mid | max | park | speed <us/s> | sync [on|off] | set_min | set_max | set_park | save | quit"
    )

    try:
        while True:
            cfg = servos[active]
            cur_deg = pulsewidth_to_angle(current_us[active], cfg)
            sync_tag = " [SYNC]" if (shoulder_sync and active.startswith("shoulder_")) else ""
            prompt = (
                f"[{active}{sync_tag} GPIO={cfg['gpio']} cur={current_us[active]}us ({cur_deg:g}deg) "
                f"min={cfg['us_min']} max={cfg['us_max']} spd={int(speed)}us/s]> "
            )
            try:
                cmd = input(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not cmd:
                continue

            if cmd == "shoulder":
                if "shoulder_a" in servos:
                    active = "shoulder_a"
                elif "shoulder_b" in servos:
                    active = "shoulder_b"
                shoulder_sync = True
                print(f"Selected {active}; Shoulder A/B inverse sync: ON")
                continue

            if cmd in servos:
                active = cmd
                if active in ("shoulder_a", "shoulder_b"):
                    print(f"Selected {active}; Shoulder A/B inverse sync: {'ON' if shoulder_sync else 'OFF'}")
                continue

            rel = _parse_relative_us(cmd)
            deg_cmd = _parse_degree_command(cmd)
            if rel is not None:
                _move_servos(_build_servo_targets(active, current_us[active] + rel, servos, current_us, shoulder_sync))
            elif deg_cmd is not None:
                is_rel, deg_val = deg_cmd
                target_deg = (pulsewidth_to_angle(current_us[active], cfg) + deg_val) if is_rel else deg_val
                _move_servos(_build_degree_targets(active, target_deg, servos, shoulder_sync))
            elif cmd.isdigit():
                _move_servos(_build_servo_targets(active, int(cmd), servos, current_us, shoulder_sync))
            elif cmd in ("min", "max", "mid"):
                if cmd == "min":
                    target_deg = float(cfg["angle_min"])
                elif cmd == "max":
                    target_deg = float(cfg["angle_max"])
                else:
                    target_deg = 0.5 * (float(cfg["angle_min"]) + float(cfg["angle_max"]))
                _move_servos(_build_degree_targets(active, target_deg, servos, shoulder_sync))
            elif cmd == "park":
                _move_servos(park_targets_us(servos, park_pose))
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
            elif cmd == "sync on":
                shoulder_sync = True
                print("Shoulder A/B inverse sync: ON")
            elif cmd == "sync off":
                shoulder_sync = False
                print("Shoulder A/B inverse sync: OFF")
            elif cmd in ("set_min", "set_max"):
                active_key = "us_min" if cmd == "set_min" else "us_max"
                cfg[active_key] = current_us[active]
                print(f"Updated {active}.{active_key} = {cfg[active_key]}")
                if int(cfg["us_min"]) >= int(cfg["us_max"]):
                    print(
                        f"Warning: {active}.us_min ({cfg['us_min']}) >= us_max ({cfg['us_max']}); "
                        "update the other bound before saving."
                    )
                if shoulder_sync and active in ("shoulder_a", "shoulder_b"):
                    pair = "shoulder_b" if active == "shoulder_a" else "shoulder_a"
                    if pair in servos:
                        pcfg = servos[pair]
                        opposite = bool(cfg.get("inverted", False)) != bool(pcfg.get("inverted", False))
                        pair_key = ("us_max" if active_key == "us_min" else "us_min") if opposite else active_key
                        pcfg[pair_key] = current_us[pair]
                        print(f"Updated {pair}.{pair_key} = {pcfg[pair_key]}")
                        if int(pcfg["us_min"]) >= int(pcfg["us_max"]):
                            print(
                                f"Warning: {pair}.us_min ({pcfg['us_min']}) >= us_max ({pcfg['us_max']}); "
                                "update the other bound before saving."
                            )
            elif cmd == "set_park":
                axis = "shoulder" if active.startswith("shoulder_") else active
                park_pose[axis] = pulsewidth_to_angle(current_us[active], cfg)
                print(
                    f"Updated poses.PARK.{axis} = {park_pose[axis]} deg "
                    f"(from {active}={current_us[active]}us)"
                )
            elif cmd == "save":
                invalid = [
                    f"{sname} (us_min={scfg['us_min']} >= us_max={scfg['us_max']})"
                    for sname, scfg in servos.items()
                    if int(scfg["us_min"]) >= int(scfg["us_max"])
                ]
                if invalid:
                    print("Error: cannot save invalid servo bounds (us_min must be < us_max): " + ", ".join(invalid))
                    continue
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
        _move_servos(park_targets_us(servos, park_pose))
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
