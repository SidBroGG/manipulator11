"""Interactive console utility to rotate the NEMA 17 base stepper by entering numbers."""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpi_client.actuators import MockPigpio, angle_to_steps, steps_to_angle  # noqa: E402


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load JSON configuration from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clamp_angle(angle_deg: float, stepper_cfg: Dict[str, Any], enforce_limits: bool = True) -> float:
    """Clamp target angle to configured soft limits when enabled."""
    if not enforce_limits:
        return float(angle_deg)
    min_a = float(stepper_cfg.get("min_angle_deg", -135.0))
    max_a = float(stepper_cfg.get("max_angle_deg", 135.0))
    return max(min_a, min(max_a, float(angle_deg)))


def move_stepper_steps(
    pi: Any,
    stepper_cfg: Dict[str, Any],
    current_steps: int,
    target_steps: int,
    max_speed_steps_s: Optional[float] = None,
    accel_steps_s2: Optional[float] = None,
    step_delay: bool = True,
) -> int:
    """Move stepper smoothly from current_steps to target_steps with trapezoidal velocity profile."""
    diff = target_steps - current_steps
    if diff == 0:
        return current_steps

    gpio_step = int(stepper_cfg["gpio_step"])
    gpio_dir = int(stepper_cfg["gpio_dir"])
    max_spd = max(1.0, float(max_speed_steps_s or stepper_cfg.get("max_speed_steps_s", 400.0)))
    accel = max(1.0, float(accel_steps_s2 or stepper_cfg.get("accel_steps_s2", 800.0)))

    direction = 1 if diff > 0 else -1
    total_steps = abs(diff)

    pi.write(gpio_dir, 1 if direction > 0 else 0)

    # Number of steps needed to accelerate from 0 to max_spd
    accel_steps = int(math.floor((max_spd ** 2) / (2.0 * accel)))
    if 2 * accel_steps > total_steps:
        accel_steps = total_steps // 2

    min_start_spd = min(max_spd, max(20.0, math.sqrt(2.0 * accel)))

    for i in range(total_steps):
        if i < accel_steps:
            # Acceleration phase
            v = math.sqrt(2.0 * accel * (i + 1))
        elif i >= total_steps - accel_steps:
            # Deceleration phase
            rem = total_steps - i
            v = math.sqrt(2.0 * accel * max(1, rem))
        else:
            # Cruise phase
            v = max_spd

        v = max(min_start_spd, min(max_spd, v))
        pi.gpio_trigger(gpio_step, 10, 1)
        current_steps += direction

        if step_delay:
            time.sleep(1.0 / v)

    return current_steps


def _send_remote_base_angle(sock: Any, angle_deg: float) -> Dict[str, Any]:
    """Send target base angle to running rpi_client.server over ZeroMQ REQ socket."""
    sock.send_json({"cmd": "set_joints", "joints": {"base": float(angle_deg)}})
    return sock.recv_json()


def _parse_number(text: str) -> Optional[float]:
    try:
        return float(text)
    except ValueError:
        return None


def _print_help(stepper_cfg: Dict[str, Any], remote: bool) -> None:
    min_a = float(stepper_cfg.get("min_angle_deg", -135.0))
    max_a = float(stepper_cfg.get("max_angle_deg", 135.0))
    print("\n=== Base Stepper Control ===")
    print(f"Mode        : {'REMOTE (ZeroMQ)' if remote else 'LOCAL (pigpio)'}")
    print(f"Soft limits : {min_a:.1f} .. {max_a:.1f} deg")
    print("Commands:")
    print("  <num>         - Move to absolute angle in degrees (e.g. 45, -30, 0)")
    print("  +<num>        - Move relative by +degrees (e.g. +15)")
    print("  r <num>       - Move relative by +/-degrees (e.g. r -15, r 10)")
    if not remote:
        print("  s <num>       - Move relative by +/-steps (e.g. s 200, s -50)")
        print("  speed <val>   - Set max speed in steps/s (e.g. speed 300)")
        print("  zero          - Set current position as 0.0 deg")
    print("  limits        - Toggle soft angle limits ON/OFF")
    print("  home          - Return to 0.0 deg")
    print("  status        - Show current angle and settings")
    print("  help          - Show this help")
    print("  q / quit      - Exit\n")


def run_base_control(
    config_path: str | Path,
    mock: bool = False,
    remote: bool = False,
    home_on_exit: bool = True,
    step_delay: Optional[bool] = None,
) -> None:
    """Run interactive console loop for rotating the manipulator base."""
    config = load_config(config_path)
    stepper_cfg = config["stepper"]
    net_cfg = config["network"]

    if step_delay is None:
        step_delay = not mock

    enforce_limits = True
    max_speed = float(stepper_cfg.get("max_speed_steps_s", 400.0))
    accel = float(stepper_cfg.get("accel_steps_s2", 800.0))

    pi: Any = None
    zmq_ctx: Any = None
    req_sock: Any = None

    current_steps = 0
    current_angle_deg = 0.0

    if remote:
        import zmq  # local import so local mode doesn't require pyzmq

        zmq_ctx = zmq.Context()
        req_sock = zmq_ctx.socket(zmq.REQ)
        req_sock.RCVTIMEO = 2000
        req_sock.SNDTIMEO = 2000
        req_sock.LINGER = 0
        host = net_cfg["rpi_host"]
        port = int(net_cfg["cmd_port"])
        req_sock.connect(f"tcp://{host}:{port}")
        # Sync current angle from server telemetry if available
        try:
            req_sock.send_json({"cmd": "get_telemetry"})
            resp = req_sock.recv_json()
            if resp.get("ok") and "state" in resp:
                current_angle_deg = float(resp["state"]["angles"].get("base", 0.0))
        except Exception as exc:
            print(f"Warning: could not fetch initial telemetry ({exc}); assuming 0.0 deg")
    else:
        if mock:
            pi = MockPigpio()
            output_mode = MockPigpio.OUTPUT
        else:
            import pigpio  # type: ignore

            pi = pigpio.pi()
            if not pi.connected:
                raise RuntimeError("Could not connect to pigpiod daemon. Start it with 'sudo pigpiod'.")
            output_mode = pigpio.OUTPUT

        gpio_step = int(stepper_cfg["gpio_step"])
        gpio_dir = int(stepper_cfg["gpio_dir"])
        pi.set_mode(gpio_step, output_mode)
        pi.set_mode(gpio_dir, output_mode)
        pi.write(gpio_step, 0)
        pi.write(gpio_dir, 0)

    def _sigterm_handler(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    import threading

    is_main = threading.current_thread() is threading.main_thread()
    prev_sigterm = None
    if is_main:
        prev_sigterm = signal.signal(signal.SIGTERM, _sigterm_handler)

    _print_help(stepper_cfg, remote=remote)

    def move_to_angle(target_deg: float) -> None:
        nonlocal current_steps, current_angle_deg
        clamped = clamp_angle(target_deg, stepper_cfg, enforce_limits=enforce_limits)
        if abs(clamped - target_deg) > 1e-6:
            print(f"Clamped {target_deg:.2f} deg -> {clamped:.2f} deg (soft limits)")

        if remote:
            resp = _send_remote_base_angle(req_sock, clamped)
            if not resp.get("ok", False):
                print(f"Server error: {resp.get('error', 'unknown')}")
                return
            current_angle_deg = clamped
            print(f"Target sent: {current_angle_deg:.2f} deg")
        else:
            if enforce_limits:
                target_steps = angle_to_steps(clamped, stepper_cfg)
            else:
                steps_per_deg = (
                    float(stepper_cfg["steps_per_rev"])
                    * int(stepper_cfg.get("MICROSTEP", 1))
                    * float(stepper_cfg.get("gear_ratio", 1.0))
                ) / 360.0
                target_steps = int(round(clamped * steps_per_deg))

            current_steps = move_stepper_steps(
                pi,
                stepper_cfg,
                current_steps,
                target_steps,
                max_speed_steps_s=max_speed,
                accel_steps_s2=accel,
                step_delay=step_delay,
            )
            current_angle_deg = steps_to_angle(current_steps, stepper_cfg)
            print(f"Base: {current_angle_deg:.2f} deg ({current_steps} steps)")

    try:
        while True:
            try:
                raw = input(f"[base={current_angle_deg:.2f} deg] > ").strip()
            except EOFError:
                break

            if not raw:
                continue

            low = raw.lower()
            if low in ("q", "quit", "exit"):
                break
            if low in ("help", "h", "?"):
                _print_help(stepper_cfg, remote=remote)
                continue
            if low == "home":
                move_to_angle(0.0)
                continue
            if low == "limits":
                enforce_limits = not enforce_limits
                print(f"Soft limits: {'ON' if enforce_limits else 'OFF'}")
                continue
            if low == "status":
                print(
                    f"Angle: {current_angle_deg:.2f} deg | Steps: {current_steps} | "
                    f"Speed: {max_speed:.0f} steps/s | Limits: {'ON' if enforce_limits else 'OFF'}"
                )
                continue
            if low == "zero":
                if remote:
                    print("'zero' is only supported in local mode.")
                else:
                    current_steps = 0
                    current_angle_deg = 0.0
                    print("Current position reset to 0.0 deg (0 steps).")
                continue

            if low.startswith("speed "):
                val = _parse_number(low.split(maxsplit=1)[1])
                if val is not None and val > 0:
                    max_speed = max(10.0, min(5000.0, val))
                    print(f"Max speed set to {max_speed:.0f} steps/s")
                else:
                    print("Usage: speed <steps_per_sec>")
                continue

            if low.startswith("r ") or low.startswith("rel "):
                val = _parse_number(low.split(maxsplit=1)[1])
                if val is not None:
                    move_to_angle(current_angle_deg + val)
                else:
                    print("Usage: r <delta_deg>")
                continue

            if low.startswith("s ") or low.startswith("steps "):
                if remote:
                    print("Step-level moves are only supported in local mode.")
                    continue
                val = _parse_number(low.split(maxsplit=1)[1])
                if val is not None:
                    delta_steps = int(round(val))
                    target_steps = current_steps + delta_steps
                    if enforce_limits:
                        min_s = angle_to_steps(float(stepper_cfg["min_angle_deg"]), stepper_cfg)
                        max_s = angle_to_steps(float(stepper_cfg["max_angle_deg"]), stepper_cfg)
                        target_steps = max(min_s, min(max_s, target_steps))
                    current_steps = move_stepper_steps(
                        pi,
                        stepper_cfg,
                        current_steps,
                        target_steps,
                        max_speed_steps_s=max_speed,
                        accel_steps_s2=accel,
                        step_delay=step_delay,
                    )
                    current_angle_deg = steps_to_angle(current_steps, stepper_cfg)
                    print(f"Base: {current_angle_deg:.2f} deg ({current_steps} steps)")
                else:
                    print("Usage: s <delta_steps>")
                continue

            # Explicit '+' prefix means relative degrees; plain number (including negative) is absolute
            if raw.startswith("+"):
                val = _parse_number(raw[1:])
                if val is not None:
                    move_to_angle(current_angle_deg + val)
                    continue

            val = _parse_number(raw)
            if val is not None:
                move_to_angle(val)
                continue

            print("Unknown command. Type 'help' for instructions.")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if is_main and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if home_on_exit and abs(current_angle_deg) > 1e-3:
            try:
                print("Returning base to 0.0 deg...")
                move_to_angle(0.0)
            except Exception as exc:
                print(f"Warning during home on exit: {exc}")
        if pi is not None:
            pi.stop()
        if req_sock is not None:
            req_sock.close(linger=0)
        if zmq_ctx is not None:
            zmq_ctx.term()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive NEMA 17 Base Rotation Utility")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--mock", action="store_true", help="Run without physical pigpio hardware")
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Send base commands over ZeroMQ to a running rpi_client.server",
    )
    parser.add_argument(
        "--no-home-on-exit",
        action="store_true",
        help="Do not automatically return base to 0.0 deg on exit",
    )
    args = parser.parse_args()
    run_base_control(
        args.config,
        mock=args.mock,
        remote=args.remote,
        home_on_exit=not args.no_home_on_exit,
    )


if __name__ == "__main__":
    main()
