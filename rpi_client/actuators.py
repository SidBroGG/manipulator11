"""Hardware-timed pigpio actuator controller with active PWM hold, safe parking, and watchdog."""

from __future__ import annotations

import atexit
import logging
import signal
import threading
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

try:
    import pigpio  # type: ignore
except ImportError:
    pigpio = None


class MockPigpio:
    """In-memory pigpio stub for --mock mode and unit testing without hardware."""

    OUTPUT = 1

    def __init__(self) -> None:
        self.connected = True
        self.modes: Dict[int, int] = {}
        self.outputs: Dict[int, int] = {}
        self.pulsewidths: Dict[int, int] = {}
        self.step_pulses: int = 0

    def set_mode(self, gpio: int, mode: int) -> int:
        self.modes[gpio] = mode
        return 0

    def write(self, gpio: int, level: int) -> int:
        self.outputs[gpio] = level
        return 0

    def gpio_trigger(self, gpio: int, pulse_len: int = 10, level: int = 1) -> int:
        self.step_pulses += 1
        self.outputs[gpio] = 0
        return 0

    def set_servo_pulsewidth(self, gpio: int, pulsewidth: int) -> int:
        self.pulsewidths[gpio] = int(pulsewidth)
        return 0

    def get_servo_pulsewidth(self, gpio: int) -> int:
        return self.pulsewidths.get(gpio, 0)

    def stop(self) -> None:
        self.connected = False


def angle_to_pulsewidth(angle_deg: float, servo_cfg: Dict[str, Any]) -> int:
    """Convert a joint angle in degrees to calibrated servo pulsewidth in microseconds."""
    a_min = float(servo_cfg["angle_min"])
    a_max = float(servo_cfg["angle_max"])
    us_min = int(servo_cfg["us_min"])
    us_max = int(servo_cfg["us_max"])
    inverted = bool(servo_cfg.get("inverted", False))

    clamped = max(a_min, min(a_max, float(angle_deg)))
    span = a_max - a_min
    norm = (clamped - a_min) / span if span > 0 else 0.0
    if inverted:
        norm = 1.0 - norm
    return int(round(us_min + norm * (us_max - us_min)))


def pulsewidth_to_angle(pulsewidth_us: int, servo_cfg: Dict[str, Any]) -> float:
    """Convert a calibrated servo pulsewidth in microseconds to a joint angle in degrees."""
    a_min = float(servo_cfg["angle_min"])
    a_max = float(servo_cfg["angle_max"])
    us_min = int(servo_cfg["us_min"])
    us_max = int(servo_cfg["us_max"])
    inverted = bool(servo_cfg.get("inverted", False))

    span_us = us_max - us_min
    if span_us == 0:
        return a_min
    norm = (float(pulsewidth_us) - us_min) / span_us
    norm = max(0.0, min(1.0, norm))
    if inverted:
        norm = 1.0 - norm
    return round(a_min + norm * (a_max - a_min), 2)


def angle_to_steps(angle_deg: float, stepper_cfg: Dict[str, Any]) -> int:
    """Convert base angle in degrees to integer motor steps respecting soft limits."""
    min_a = float(stepper_cfg["min_angle_deg"])
    max_a = float(stepper_cfg["max_angle_deg"])
    clamped = max(min_a, min(max_a, float(angle_deg)))

    steps_per_rev = float(stepper_cfg["steps_per_rev"])
    microstep = int(stepper_cfg.get("MICROSTEP", 1))
    gear_ratio = float(stepper_cfg.get("gear_ratio", 1.0))
    steps_per_deg = (steps_per_rev * microstep * gear_ratio) / 360.0
    return int(round(clamped * steps_per_deg))


def steps_to_angle(steps: int, stepper_cfg: Dict[str, Any]) -> float:
    """Convert integer motor steps back to base angle in degrees."""
    steps_per_rev = float(stepper_cfg["steps_per_rev"])
    microstep = int(stepper_cfg.get("MICROSTEP", 1))
    gear_ratio = float(stepper_cfg.get("gear_ratio", 1.0))
    steps_per_deg = (steps_per_rev * microstep * gear_ratio) / 360.0
    return steps / steps_per_deg if steps_per_deg > 0 else 0.0


class ActuatorController:
    """Manages 6 servos (via pigpio 50Hz PWM) and NEMA 17 base stepper with safety interlocks."""

    SERVO_AXES = ("shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper")

    def __init__(
        self,
        config: Dict[str, Any],
        mock: bool = False,
        pi_factory: Optional[Callable[[], Any]] = None,
        register_signals: bool = True,
    ) -> None:
        self.config = config
        self.mock = mock
        self._lock = threading.RLock()

        if pi_factory is not None:
            self.pi = pi_factory()
        elif mock:
            self.pi = MockPigpio()
        else:
            if pigpio is None:
                raise RuntimeError("pigpio Python module is not installed. Run with --mock or install pigpio.")
            self.pi = pigpio.pi()
            if not self.pi.connected:
                raise RuntimeError("Could not connect to pigpiod daemon. Start it with 'sudo pigpiod'.")

        self.servos_cfg: Dict[str, Dict[str, Any]] = config["servos"]
        self.stepper_cfg: Dict[str, Any] = config["stepper"]
        self.safety_cfg: Dict[str, Any] = config["safety"]
        self.poses_cfg: Dict[str, Dict[str, float]] = config["poses"]

        self.control_hz = float(self.safety_cfg.get("control_hz", 50))
        self.watchdog_timeout_s = float(self.safety_cfg.get("watchdog_timeout_s", 1.5))
        self.max_servo_speed = float(self.safety_cfg.get("max_servo_speed_deg_s", 60.0))
        self.park_tolerance = float(self.safety_cfg.get("park_tolerance_deg", 1.5))

        # Initialize stepper GPIO; current startup position is software zero (0 deg)
        self._gpio_step = int(self.stepper_cfg["gpio_step"])
        self._gpio_dir = int(self.stepper_cfg["gpio_dir"])
        self.pi.set_mode(self._gpio_step, self.pi.OUTPUT)
        self.pi.set_mode(self._gpio_dir, self.pi.OUTPUT)
        self.pi.write(self._gpio_step, 0)
        self.pi.write(self._gpio_dir, 0)

        self._current_steps: int = 0
        self._target_steps: int = 0
        self._step_velocity: float = 0.0

        # Start in PARK pose with immediate active PWM hold to prevent collapse
        park_pose = self.poses_cfg["PARK"]
        self._current_angles: Dict[str, float] = {
            axis: float(park_pose[axis]) for axis in self.SERVO_AXES
        }
        self._target_angles: Dict[str, float] = dict(self._current_angles)
        self._pwm_active: bool = True
        self._shoulder_b_active: bool = False
        self._shutting_down: bool = False
        self._watchdog_triggered: bool = False
        self._last_heartbeat: float = time.monotonic()

        self._apply_all_servos(shoulder_b_active=False)

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._control_loop, daemon=True, name="ActuatorLoop")
        self._thread.start()

        if register_signals:
            atexit.register(self.safe_park_and_shutdown)
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, self._signal_handler)
                signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum: int, _frame: Any) -> None:
        logger.warning("Received signal %s; parking manipulator safely...", signum)
        self.safe_park_and_shutdown()
        raise SystemExit(0)

    def feed_watchdog(self) -> None:
        """Reset watchdog timer on valid command/heartbeat from host."""
        with self._lock:
            self._last_heartbeat = time.monotonic()
            if self._watchdog_triggered:
                logger.info("Host connection restored; clearing watchdog freeze.")
                self._watchdog_triggered = False

    def set_targets(self, joints: Dict[str, float], from_host: bool = True) -> None:
        """Set target joint angles (degrees) with soft-limit clamping."""
        with self._lock:
            if self._shutting_down:
                return
            if from_host:
                self.feed_watchdog()
            if "base" in joints:
                self._target_steps = angle_to_steps(float(joints["base"]), self.stepper_cfg)
            for axis in self.SERVO_AXES:
                if axis in joints:
                    cfg = self._servo_cfg_for_axis(axis)
                    val = max(float(cfg["angle_min"]), min(float(cfg["angle_max"]), float(joints[axis])))
                    self._target_angles[axis] = val

    def move_to_pose(self, pose_name: str, from_host: bool = True) -> None:
        """Move smoothly to a named pose from config.json (e.g., PARK, LOOKOUT)."""
        if pose_name not in self.poses_cfg:
            raise ValueError(f"Unknown pose: {pose_name}")
        self.set_targets(self.poses_cfg[pose_name], from_host=from_host)

    def get_state(self) -> Dict[str, Any]:
        """Return current joint angles, pulsewidths, and safety flags."""
        with self._lock:
            angles = dict(self._current_angles)
            angles["base"] = round(steps_to_angle(self._current_steps, self.stepper_cfg), 3)
            return {
                "angles": angles,
                "pwm_active": self._pwm_active,
                "watchdog_triggered": self._watchdog_triggered,
                "shutting_down": self._shutting_down,
                "at_park": self.is_at_pose("PARK"),
            }

    def is_at_pose(self, pose_name: str) -> bool:
        """Check if all joints are within park_tolerance of the named pose."""
        pose = self.poses_cfg[pose_name]
        with self._lock:
            base_deg = steps_to_angle(self._current_steps, self.stepper_cfg)
            if abs(base_deg - float(pose["base"])) > self.park_tolerance:
                return False
            for axis in self.SERVO_AXES:
                if abs(self._current_angles[axis] - float(pose[axis])) > self.park_tolerance:
                    return False
            return True

    def check_watchdog(self, now: Optional[float] = None) -> bool:
        """Evaluate watchdog timeout; if expired, freeze targets at current position with active PWM."""
        t = now if now is not None else time.monotonic()
        with self._lock:
            if self._shutting_down:
                return False
            if (t - self._last_heartbeat) > self.watchdog_timeout_s:
                if not self._watchdog_triggered:
                    logger.warning(
                        "Watchdog timeout (%.2fs)! Freezing motion and holding current PWM.",
                        self.watchdog_timeout_s,
                    )
                    self._target_angles = dict(self._current_angles)
                    self._target_steps = self._current_steps
                    self._step_velocity = 0.0
                    self._watchdog_triggered = True
                    self._release_shoulder_b()
                return True
            return False

    def step_tick(self, dt: float) -> None:
        """Advance one control tick (50 Hz): interpolate servos, step NEMA 17, and enforce watchdog."""
        self.check_watchdog()
        with self._lock:
            if not self._pwm_active:
                return

            max_delta = self.max_servo_speed * dt
            changed = False
            shoulder_moved = False
            for axis in self.SERVO_AXES:
                cur = self._current_angles[axis]
                tgt = self._target_angles[axis]
                diff = tgt - cur
                if abs(diff) > 1e-4:
                    step = max(-max_delta, min(max_delta, diff))
                    self._current_angles[axis] = cur + step
                    changed = True
                    if axis == "shoulder":
                        shoulder_moved = True

            if changed:
                self._apply_all_servos(shoulder_b_active=shoulder_moved)
            elif self._shoulder_b_active:
                self._release_shoulder_b()

            self._advance_stepper(dt)

    def _advance_stepper(self, dt: float) -> None:
        """Trapezoidal acceleration/deceleration step generator for NEMA 17 + A4988."""
        diff_steps = self._target_steps - self._current_steps
        if diff_steps == 0:
            self._step_velocity = 0.0
            return

        max_spd = float(self.stepper_cfg.get("max_speed_steps_s", 400.0))
        accel = float(self.stepper_cfg.get("accel_steps_s2", 800.0))
        direction = 1 if diff_steps > 0 else -1

        # Stopping distance: v^2 / (2 * a)
        stop_dist = (self._step_velocity ** 2) / (2.0 * accel) if accel > 0 else 0.0
        if abs(diff_steps) <= stop_dist:
            self._step_velocity = max(0.0, self._step_velocity - accel * dt)
        else:
            self._step_velocity = min(max_spd, self._step_velocity + accel * dt)

        steps_this_tick = max(1, int(round(self._step_velocity * dt)))
        steps_this_tick = min(steps_this_tick, abs(diff_steps))

        self.pi.write(self._gpio_dir, 1 if direction > 0 else 0)
        for _ in range(steps_this_tick):
            self.pi.gpio_trigger(self._gpio_step, 10, 1)
            self._current_steps += direction

    def _servo_cfg_for_axis(self, axis: str) -> Dict[str, Any]:
        if axis == "shoulder":
            return self.servos_cfg["shoulder_a"]
        return self.servos_cfg[axis]

    def _release_shoulder_b(self) -> None:
        """Disable PWM on shoulder_b when shoulder is idle so only shoulder_a holds position."""
        if self._shoulder_b_active:
            self.pi.set_servo_pulsewidth(int(self.servos_cfg["shoulder_b"]["gpio"]), 0)
            self._shoulder_b_active = False

    def _apply_all_servos(self, shoulder_b_active: bool = False) -> None:
        """Write microsecond pulsewidths to servos (shoulder_b only active while shoulder moves)."""
        shoulder_deg = self._current_angles["shoulder"]
        us_a = angle_to_pulsewidth(shoulder_deg, self.servos_cfg["shoulder_a"])
        self.pi.set_servo_pulsewidth(int(self.servos_cfg["shoulder_a"]["gpio"]), us_a)

        gpio_b = int(self.servos_cfg["shoulder_b"]["gpio"])
        if shoulder_b_active:
            us_b = angle_to_pulsewidth(shoulder_deg, self.servos_cfg["shoulder_b"])
            self.pi.set_servo_pulsewidth(gpio_b, us_b)
            self._shoulder_b_active = True
        else:
            self.pi.set_servo_pulsewidth(gpio_b, 0)
            self._shoulder_b_active = False

        for axis in ("elbow", "wrist_pitch", "wrist_roll", "gripper"):
            cfg = self.servos_cfg[axis]
            us = angle_to_pulsewidth(self._current_angles[axis], cfg)
            self.pi.set_servo_pulsewidth(int(cfg["gpio"]), us)

    def _disable_all_pwm_only_at_park(self) -> None:
        """Release servo PWM ONLY after reaching the safe PARK pose."""
        if not self.is_at_pose("PARK"):
            logger.error("Refusing to disable PWM: manipulator is NOT in PARK pose!")
            return
        for cfg in self.servos_cfg.values():
            self.pi.set_servo_pulsewidth(int(cfg["gpio"]), 0)
        self._shoulder_b_active = False
        self._pwm_active = False
        logger.info("Manipulator parked safely; PWM disabled.")

    def _control_loop(self) -> None:
        dt = 1.0 / self.control_hz
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            self.step_tick(dt)
            elapsed = time.monotonic() - t0
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def safe_park_and_shutdown(self, timeout_s: float = 8.0) -> None:
        """Smoothly move to PARK pose first, then disable PWM and stop pigpio."""
        with self._lock:
            if not self._pwm_active and self._shutting_down:
                return
            self._shutting_down = True
            park_pose = self.poses_cfg["PARK"]
            self._target_steps = angle_to_steps(float(park_pose["base"]), self.stepper_cfg)
            for axis in self.SERVO_AXES:
                self._target_angles[axis] = float(park_pose[axis])

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.is_at_pose("PARK"):
                break
            time.sleep(0.05)

        self._stop_event.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)

        with self._lock:
            self._disable_all_pwm_only_at_park()
            self.pi.stop()
