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
        output_mode = getattr(self.pi, "OUTPUT", pigpio.OUTPUT if pigpio is not None else 1)
        self.pi.set_mode(self._gpio_step, output_mode)
        self.pi.set_mode(self._gpio_dir, output_mode)
        self.pi.write(self._gpio_step, 0)
        self.pi.write(self._gpio_dir, 0)

        self._current_steps: int = 0
        self._target_steps: int = 0
        self._step_velocity: float = 0.0
        self._step_direction: int = 0
        self._step_accum: float = 0.0

        # Start from active pigpio pulsewidths if already running to avoid jerking to PARK
        park_pose = self.poses_cfg["PARK"]
        pigpio_error = getattr(pigpio, "error", None)
        self._current_angles: Dict[str, float] = {}
        for axis in self.SERVO_AXES:
            candidate_cfgs = (
                [self.servos_cfg[name] for name in ("shoulder_a", "shoulder_b") if name in self.servos_cfg]
                if axis == "shoulder"
                else [self._servo_cfg_for_axis(axis)]
            )
            for cfg in candidate_cfgs:
                active_pw = self._read_active_pulsewidth(int(cfg["gpio"]), pigpio_error)
                if 500 <= active_pw <= 2500:
                    self._current_angles[axis] = pulsewidth_to_angle(active_pw, cfg)
                    break
            else:
                self._current_angles[axis] = float(park_pose[axis])
        self._target_angles: Dict[str, float] = dict(self._current_angles)
        self._pwm_active: bool = True
        self._shutting_down: bool = False
        self._stopped: bool = False
        self._watchdog_triggered: bool = False
        self._last_heartbeat: float = time.monotonic()
        self._last_pulsewidths: Dict[int, int] = {}
        self._last_wave_id: Optional[int] = None

        self._apply_all_servos(force=True)

        self.shutdown_requested = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._control_loop, daemon=True, name="ActuatorLoop")
        self._thread.start()

        if register_signals:
            atexit.register(self.safe_park_and_shutdown)
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, self._signal_handler)
                signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum: int, _frame: Any) -> None:
        self.shutdown_requested.set()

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
                    if axis == "shoulder":
                        a_min, a_max = self._shoulder_angle_limits()
                    else:
                        cfg = self._servo_cfg_for_axis(axis)
                        a_min, a_max = float(cfg["angle_min"]), float(cfg["angle_max"])
                    val = max(a_min, min(a_max, float(joints[axis])))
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
                    self._step_direction = 0
                    self._step_accum = 0.0
                    self._watchdog_triggered = True
                    if hasattr(self.pi, "wave_tx_stop"):
                        self.pi.wave_tx_stop()
                return True
            return False

    def step_tick(self, dt: float) -> None:
        """Advance one control tick (50 Hz): interpolate servos, step NEMA 17, and enforce watchdog."""
        self.check_watchdog()
        direction = 0
        steps_this_tick = 0
        with self._lock:
            if not self._pwm_active:
                return

            max_delta = self.max_servo_speed * dt
            changed = False
            for axis in self.SERVO_AXES:
                cur = self._current_angles[axis]
                tgt = self._target_angles[axis]
                diff = tgt - cur
                if abs(diff) > 1e-4:
                    step = max(-max_delta, min(max_delta, diff))
                    self._current_angles[axis] = cur + step
                    changed = True

            if changed:
                self._apply_all_servos()

            if self._poll_wave_idle():
                direction, steps_this_tick = self._plan_stepper_tick(dt)

        if steps_this_tick > 0:
            self.pi.write(self._gpio_dir, 1 if direction > 0 else 0)
            self._emit_stepper_pulses(steps_this_tick, dt)

    def _plan_stepper_tick(self, dt: float) -> tuple[int, int]:
        """Trapezoidal acceleration/deceleration step planner with safe zero-velocity reversal."""
        diff_steps = self._target_steps - self._current_steps
        if diff_steps == 0:
            self._step_velocity = 0.0
            self._step_direction = 0
            self._step_accum = 0.0
            return (0, 0)

        max_spd = float(self.stepper_cfg.get("max_speed_steps_s", 400.0))
        accel = float(self.stepper_cfg.get("accel_steps_s2", 800.0))
        desired_dir = 1 if diff_steps > 0 else -1

        if self._step_direction == 0:
            self._step_direction = desired_dir

        if desired_dir != self._step_direction:
            # Decelerate to zero velocity before reversing direction
            if self._step_velocity > 0.0:
                self._step_velocity = max(0.0, self._step_velocity - accel * dt)
            if self._step_velocity <= 0.0:
                self._step_velocity = 0.0
                self._step_direction = desired_dir
                self._step_accum = 0.0
                return (0, 0)
            direction = self._step_direction
        else:
            direction = desired_dir
            # Stopping distance: v^2 / (2 * a)
            stop_dist = (self._step_velocity ** 2) / (2.0 * accel) if accel > 0 else 0.0
            if abs(diff_steps) <= stop_dist:
                self._step_velocity = max(0.0, self._step_velocity - accel * dt)
            else:
                self._step_velocity = min(max_spd, self._step_velocity + accel * dt)

        self._step_accum += self._step_velocity * dt
        steps_this_tick = int(self._step_accum)
        if steps_this_tick <= 0:
            return (0, 0)

        self._step_accum -= steps_this_tick
        if direction == desired_dir:
            steps_this_tick = min(steps_this_tick, abs(diff_steps))
        self._current_steps += direction * steps_this_tick
        if self._current_steps == self._target_steps:
            self._step_velocity = 0.0
            self._step_direction = 0
            self._step_accum = 0.0
        return (direction, steps_this_tick)

    def _read_active_pulsewidth(self, gpio: int, pigpio_error: Any) -> int:
        """Read current pigpio servo pulsewidth, returning 0 if inactive or not in use."""
        if not hasattr(self.pi, "get_servo_pulsewidth"):
            return 0
        try:
            return int(self.pi.get_servo_pulsewidth(gpio))
        except Exception as exc:
            if pigpio_error is not None and isinstance(exc, pigpio_error):
                return 0
            raise

    def _poll_wave_idle(self) -> bool:
        """Non-blockingly check if any active pigpio DMA waveform finished and delete it."""
        if self._last_wave_id is not None and hasattr(self.pi, "wave_tx_busy"):
            if self.pi.wave_tx_busy():
                return False
            if hasattr(self.pi, "wave_delete"):
                self.pi.wave_delete(self._last_wave_id)
            self._last_wave_id = None
        return True

    def _emit_stepper_pulses(self, steps_count: int, dt: float) -> None:
        """Emit evenly spaced step pulses using pigpio DMA waveforms when available."""
        if steps_count <= 0:
            return

        if (
            not self.mock
            and pigpio is not None
            and hasattr(self.pi, "wave_add_generic")
            and hasattr(self.pi, "wave_create")
            and hasattr(self.pi, "wave_send_once")
        ):
            if not self._poll_wave_idle():
                return

            pulse_high_us = 10
            period_us = max(pulse_high_us + 10, int(round((dt * 1_000_000.0) / steps_count)))
            pulse_low_us = period_us - pulse_high_us

            step_mask = 1 << self._gpio_step
            pulses = []
            for _ in range(steps_count):
                pulses.append(pigpio.pulse(step_mask, 0, pulse_high_us))
                pulses.append(pigpio.pulse(0, step_mask, pulse_low_us))

            self.pi.wave_add_generic(pulses)
            wid = self.pi.wave_create()
            if wid >= 0:
                self.pi.wave_send_once(wid)
                self._last_wave_id = wid
                return

        for _ in range(steps_count):
            self.pi.gpio_trigger(self._gpio_step, 10, 1)

    def _shoulder_angle_limits(self) -> tuple[float, float]:
        """Return effective [angle_min, angle_max] intersection across configured shoulder servos."""
        cfgs = [self.servos_cfg[name] for name in ("shoulder_a", "shoulder_b") if name in self.servos_cfg]
        if not cfgs:
            raise KeyError("Neither shoulder_a nor shoulder_b is configured in servos")
        return max(float(c["angle_min"]) for c in cfgs), min(float(c["angle_max"]) for c in cfgs)

    def _servo_cfg_for_axis(self, axis: str) -> Dict[str, Any]:
        if axis == "shoulder":
            if "shoulder_a" in self.servos_cfg:
                return self.servos_cfg["shoulder_a"]
            return self.servos_cfg["shoulder_b"]
        return self.servos_cfg[axis]

    def _set_servo_us(self, gpio: int, us: int, force: bool = False) -> None:
        """Send servo pulsewidth to pigpio only when changed (or forced)."""
        if force or self._last_pulsewidths.get(gpio) != us:
            self.pi.set_servo_pulsewidth(gpio, us)
            self._last_pulsewidths[gpio] = us

    def _apply_all_servos(self, force: bool = False) -> None:
        """Write microsecond pulsewidths to all servos with continuous active PWM hold."""
        shoulder_deg = self._current_angles["shoulder"]
        for sname in ("shoulder_a", "shoulder_b"):
            if sname in self.servos_cfg:
                cfg = self.servos_cfg[sname]
                us = angle_to_pulsewidth(shoulder_deg, cfg)
                self._set_servo_us(int(cfg["gpio"]), us, force=force)

        for axis in ("elbow", "wrist_pitch", "wrist_roll", "gripper"):
            cfg = self.servos_cfg[axis]
            us = angle_to_pulsewidth(self._current_angles[axis], cfg)
            self._set_servo_us(int(cfg["gpio"]), us, force=force)

    def _disable_all_pwm_only_at_park(self) -> None:
        """Release servo PWM ONLY after reaching the safe PARK pose."""
        if not self.is_at_pose("PARK"):
            logger.error("Refusing to disable PWM: manipulator is NOT in PARK pose!")
            return
        for cfg in self.servos_cfg.values():
            gpio = int(cfg["gpio"])
            self.pi.set_servo_pulsewidth(gpio, 0)
            self._last_pulsewidths[gpio] = 0
        self._pwm_active = False
        logger.info("Manipulator parked safely; PWM disabled.")

    def _control_loop(self) -> None:
        period = 1.0 / self.control_hz
        last_t = time.monotonic() - period
        next_deadline = time.monotonic() + period
        while not self._stop_event.is_set():
            now = time.monotonic()
            real_dt = min(0.1, max(1e-4, now - last_t))
            last_t = now
            self.step_tick(real_dt)
            sleep_time = next_deadline - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
                next_deadline += period
            else:
                next_deadline = time.monotonic() + period

    def safe_park_and_shutdown(self, timeout_s: float = 8.0) -> None:
        """Smoothly move to PARK pose first, then disable PWM and stop pigpio."""
        with self._lock:
            if self._stopped or (not self._pwm_active and self._shutting_down):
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
            if not self._stopped:
                self._disable_all_pwm_only_at_park()
                if hasattr(self.pi, "wave_tx_stop"):
                    self.pi.wave_tx_stop()
                if hasattr(self.pi, "wave_clear"):
                    self.pi.wave_clear()
                self.pi.stop()
                self._stopped = True
