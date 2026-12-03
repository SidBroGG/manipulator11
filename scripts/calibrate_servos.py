"""Interactive console utility for safe microsecond servo calibration without dropping PWM hold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpi_client.actuators import MockPigpio, angle_to_pulsewidth  # noqa: E402


def calibrate(config_path: str, mock: bool = False) -> None:
    path = Path(config_path)
    with open(path, "r", encoding="utf-8") as f:
        config: Dict[str, Any] = json.load(f)

    if mock:
        pi = MockPigpio()
    else:
        import pigpio  # type: ignore

        pi = pigpio.pi()
        if not pi.connected:
            raise RuntimeError("Cannot connect to pigpiod. Start it with 'sudo pigpiod'.")

    servos = config["servos"]
    park = config["poses"]["PARK"]

    # Immediately enable active PWM hold on all servos at PARK pulsewidths
    current_us: Dict[str, int] = {}
    for name, cfg in servos.items():
        axis = "shoulder" if name.startswith("shoulder_") else name
        us = angle_to_pulsewidth(float(park[axis]), cfg)
        current_us[name] = us
        pi.set_servo_pulsewidth(int(cfg["gpio"]), us)

    names = list(servos.keys())
    active = names[0]
    print("=== Safe Servo Calibration (Active PWM Hold Enabled) ===")
    print("Servos:", ", ".join(names))
    print("Commands: <name> | +10 | -10 | +50 | -50 | <us_value> | set_min | set_max | save | quit")

    try:
        while True:
            cfg = servos[active]
            prompt = f"[{active} GPIO={cfg['gpio']} cur={current_us[active]}us min={cfg['us_min']} max={cfg['us_max']}]> "
            cmd = input(prompt).strip()
            if not cmd:
                continue
            if cmd in servos:
                active = cmd
            elif cmd in ("+10", "-10", "+50", "-50", "+1", "-1"):
                new_us = max(500, min(2500, current_us[active] + int(cmd)))
                current_us[active] = new_us
                pi.set_servo_pulsewidth(int(cfg["gpio"]), new_us)
            elif cmd.isdigit():
                new_us = max(500, min(2500, int(cmd)))
                current_us[active] = new_us
                pi.set_servo_pulsewidth(int(cfg["gpio"]), new_us)
            elif cmd == "set_min":
                cfg["us_min"] = current_us[active]
                print(f"Updated {active}.us_min = {cfg['us_min']}")
            elif cmd == "set_max":
                cfg["us_max"] = current_us[active]
                print(f"Updated {active}.us_max = {cfg['us_max']}")
            elif cmd == "save":
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(config, f, indent=2)
                print(f"Saved calibration to {path}")
            elif cmd in ("quit", "exit", "q"):
                break
            else:
                print("Unknown command.")
    finally:
        # Return all servos to PARK pulsewidths before releasing PWM
        for name, cfg in servos.items():
            axis = "shoulder" if name.startswith("shoulder_") else name
            us = angle_to_pulsewidth(float(park[axis]), cfg)
            pi.set_servo_pulsewidth(int(cfg["gpio"]), us)
        for cfg in servos.values():
            pi.set_servo_pulsewidth(int(cfg["gpio"]), 0)
        pi.stop()
        print("Returned to PARK and released PWM.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe Servo Microsecond Calibration")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--mock", action="store_true", help="Run without physical pigpio")
    args = parser.parse_args()
    calibrate(args.config, mock=args.mock)


if __name__ == "__main__":
    main()
