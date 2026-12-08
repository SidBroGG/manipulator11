"""Interactive console utility to rotate the NEMA 17 base stepper (local via ActuatorController or --remote)."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import ResilientReqClient, load_config  # noqa: E402
from rpi_client.actuators import ActuatorController, angle_to_steps, steps_to_angle  # noqa: E402


def clamp_angle(angle_deg: float, stepper_cfg: Dict[str, Any], enforce_limits: bool = True) -> float:
    """Clamp target angle to configured soft limits when enabled."""
    if not enforce_limits:
        return float(angle_deg)
    min_a = float(stepper_cfg.get("min_angle_deg", -90.0))
    max_a = float(stepper_cfg.get("max_angle_deg", 90.0))
    return max(min_a, min(max_a, float(angle_deg)))


def _parse_number(text: str) -> Optional[float]:
    try:
        return float(text)
    except ValueError:
        return None


def _print_help(stepper_cfg: Dict[str, Any], remote: bool) -> None:
    min_a = float(stepper_cfg.get("min_angle_deg", -90.0))
    max_a = float(stepper_cfg.get("max_angle_deg", 90.0))
    print("\n=== Base Stepper Control ===")
    print(f"Mode        : {'REMOTE (ZeroMQ)' if remote else 'LOCAL (ActuatorController)'}")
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
    ctrl: Optional[ActuatorController] = None
    zmq_ctx: Any = None
    req_client: Optional[ResilientReqClient] = None
    current_angle_deg = 0.0

    if remote:
        import zmq

        zmq_ctx = zmq.Context()
        req_client = ResilientReqClient(zmq_ctx, net_cfg["rpi_host"], int(net_cfg["cmd_port"]), timeout_ms=2000)
        resp = req_client.request({"cmd": "get_telemetry"})
        if resp and resp.get("ok") and "state" in resp:
            current_angle_deg = float(resp["state"]["angles"].get("base", 0.0))
    else:
        ctrl = ActuatorController(config, mock=mock, register_signals=False)

    def _sigterm_handler(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    is_main = threading.current_thread() is threading.main_thread()
    prev_sigterm = signal.signal(signal.SIGTERM, _sigterm_handler) if is_main else None

    _print_help(stepper_cfg, remote=remote)

    def _wait_local_base(target_steps: int) -> None:
        assert ctrl is not None
        if not step_delay:
            for _ in range(500):
                ctrl.step_tick(0.02)
                with ctrl._lock:
                    if ctrl._current_steps == target_steps:
                        break
            return
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            with ctrl._lock:
                if ctrl._current_steps == target_steps:
                    break
            time.sleep(0.02)

    def move_to_angle(target_deg: float) -> None:
        nonlocal current_angle_deg
        clamped = clamp_angle(target_deg, stepper_cfg, enforce_limits=enforce_limits)
        if abs(clamped - target_deg) > 1e-6:
            print(f"Clamped {target_deg:.2f} deg -> {clamped:.2f} deg (soft limits)")

        if remote:
            assert req_client is not None
            resp = req_client.request({"cmd": "set_joints", "joints": {"base": float(clamped)}})
            if not resp or not resp.get("ok", False):
                print(f"Server error: {resp.get('error', 'timeout') if resp else 'timeout'}")
                return
            current_angle_deg = clamped
            print(f"Target sent: {current_angle_deg:.2f} deg")
        else:
            assert ctrl is not None
            if enforce_limits:
                target_steps = angle_to_steps(clamped, stepper_cfg)
                ctrl.set_targets({"base": clamped}, from_host=True)
            else:
                steps_per_deg = (
                    float(stepper_cfg["steps_per_rev"])
                    * int(stepper_cfg.get("MICROSTEP", 1))
                    * float(stepper_cfg.get("gear_ratio", 1.0))
                ) / 360.0
                target_steps = int(round(clamped * steps_per_deg))
                with ctrl._lock:
                    ctrl.feed_watchdog()
                    ctrl._target_steps = target_steps
            _wait_local_base(target_steps)
            with ctrl._lock:
                cur_steps = ctrl._current_steps
            current_angle_deg = steps_to_angle(cur_steps, stepper_cfg)
            print(f"Base: {current_angle_deg:.2f} deg ({cur_steps} steps)")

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
                steps_str = str(ctrl._current_steps) if ctrl is not None else "n/a"
                spd = float(stepper_cfg.get("max_speed_steps_s", 400.0))
                print(
                    f"Angle: {current_angle_deg:.2f} deg | Steps: {steps_str} | "
                    f"Speed: {spd:.0f} steps/s | Limits: {'ON' if enforce_limits else 'OFF'}"
                )
                continue
            if low == "zero":
                if remote or ctrl is None:
                    print("'zero' is only supported in local mode.")
                else:
                    with ctrl._lock:
                        ctrl._current_steps = 0
                        ctrl._target_steps = 0
                    current_angle_deg = 0.0
                    print("Current position reset to 0.0 deg (0 steps).")
                continue
            if low.startswith("speed "):
                val = _parse_number(low.split(maxsplit=1)[1])
                if val is not None and val > 0:
                    stepper_cfg["max_speed_steps_s"] = max(10.0, min(5000.0, val))
                    print(f"Max speed set to {stepper_cfg['max_speed_steps_s']:.0f} steps/s")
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
                if remote or ctrl is None:
                    print("Step-level moves are only supported in local mode.")
                    continue
                val = _parse_number(low.split(maxsplit=1)[1])
                if val is not None:
                    delta_steps = int(round(val))
                    with ctrl._lock:
                        target_steps = ctrl._current_steps + delta_steps
                        if enforce_limits:
                            min_s = angle_to_steps(float(stepper_cfg["min_angle_deg"]), stepper_cfg)
                            max_s = angle_to_steps(float(stepper_cfg["max_angle_deg"]), stepper_cfg)
                            target_steps = max(min_s, min(max_s, target_steps))
                        ctrl.feed_watchdog()
                        ctrl._target_steps = target_steps
                    _wait_local_base(target_steps)
                    with ctrl._lock:
                        cur_steps = ctrl._current_steps
                    current_angle_deg = steps_to_angle(cur_steps, stepper_cfg)
                    print(f"Base: {current_angle_deg:.2f} deg ({cur_steps} steps)")
                else:
                    print("Usage: s <delta_steps>")
                continue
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
        if ctrl is not None:
            ctrl.safe_park_and_shutdown(timeout_s=5.0)
        if req_client is not None:
            req_client.close()
        if zmq_ctx is not None:
            zmq_ctx.term()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive NEMA 17 Base Rotation Utility")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--mock", action="store_true", help="Run without physical pigpio hardware")
    parser.add_argument("--remote", action="store_true", help="Send base commands over ZeroMQ to rpi_client.server")
    parser.add_argument("--no-home-on-exit", action="store_true", help="Do not return base to 0.0 deg on exit")
    args = parser.parse_args()
    run_base_control(args.config, mock=args.mock, remote=args.remote, home_on_exit=not args.no_home_on_exit)


if __name__ == "__main__":
    main()
