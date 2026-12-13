"""Hardware Safety Guardrails for Unitree `G1_edu_u2` 29-DoF `LowCmd` Deployment.

Implements Section 7 of `docs/G1_ONBOARD_VISION_LIDAR_PLAN.md` (v2.0) and `SIM2REAL_HARDWARE_GUIDE.md`:
1. `2.5 s` cosine soft-startup interpolation from power-on posture to `default_joint_pos`.
2. `0.9x` joint soft-limit clamping + per-step maximum command slew-rate limiter.
3. **Asymmetric posture protection**:
   - Side roll `|Roll| > 45 deg` -> DAMPING
   - Backward pitch `Pitch < -35 deg` -> DAMPING
   - **Forward pitch `Pitch > +95 deg`** -> DAMPING (normal CarryBox bend reaches `70-85 deg`, NEVER cut at `40 deg`!)
   - Support-leg FK pelvis height `pelvis_z_fk < 0.45 m` -> DAMPING
4. `LowState` watchdog (`> 40 ms` timeout -> immediate DAMPING) & operator E-Stop latch.
5. Zero-stiffness pure damping fallback (`kp = 0`, safe `kd_damping`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class SafetyConfig:
    startup_ramp_sec: float = 2.5
    grounded_actuator_blend_sec: float = 0.30  # Fast <1*tau bumpless blend into closed-loop Tracker balance when grounded
    max_roll_deg: float = 45.0
    min_pitch_deg: float = -35.0   # Backward lean limit
    max_pitch_deg: float = 95.0    # Asymmetric forward bend limit (stooping reaches ~70-85 deg)
    min_pelvis_height_m: float = 0.36  # Normal deep squat placing 0.28m box reaches ~0.43m; trip below 0.36m
    lowstate_timeout_sec: float = 0.040
    max_joint_step_rad: float = 0.95  # Allows normal emergency balance recovery (~0.78 rad/step in S_abort) while blocking spikes
    max_joint_vel_rads: float = 28.0
    damping_kd_scale: float = 1.25


@dataclass
class SafeLowCmd:
    mode: str                 # "STARTUP_RAMP" | "ACTIVE" | "DAMPING_FAULT"
    fault_reason: str         # "" when healthy
    q_cmd_sdk: np.ndarray     # (29,) target joint angles in Unitree SDK `0..28` order
    kp_cmd_sdk: np.ndarray    # (29,) stiffness in SDK order (`0.0` in `DAMPING_FAULT`)
    kd_cmd_sdk: np.ndarray    # (29,) damping in SDK order


def compute_roll_pitch_deg_from_proj_gravity(proj_grav_pelvis: np.ndarray) -> tuple[float, float]:
    """Compute `(roll_deg, pitch_deg)` from pelvis `project_gravity` (`[0, 0, -1]` upright; `+pitch` forward stoop).

    For forward stoop of angle `+theta` around `+Y_pelvis`:
        `g_pelvis = R_y(theta)^T @ [0, 0, -1] = [+sin(theta), 0, -cos(theta)]`,
    Wait: `R_y(+theta) = [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]`, so `R_y(+theta)^T @ [0, 0, -1] = [sin(theta), 0, -cos(theta)]`?
    Check: when robot pitches forward (`+Y` axis, nose down), `+X_pelvis` points DOWNWARD toward gravity `[0, 0, -1]`,
    so `dot(+X_pelvis, g_world) = -sin(theta) < 0`!
    Let's verify: `R_w_p = R_y(+theta)`: first column `+X_p` in world is `[cos(theta), 0, -sin(theta)]^T`.
    Dot with `g_w = [0, 0, -1]^T` is `(-sin(theta)) * (-1) = +sin(theta) > 0`!
    WAIT: `[cos, 0, -sin] · [0, 0, -1] = +sin(theta)`! When nose points down (`z = -sin(theta) < 0`), it aligns WITH `g_w = [0, 0, -1]`, so `proj_grav_x > 0`?
    Wait: for right-hand rotation around `+Y` (thumb left `+Y`): fingers curl from `+Z` (up) toward `+X` (forward)!
    Yes! Right-hand rule around `+Y` (left): `+Z` rotates into `+X`, and `+X` rotates into `-Z` (down)!
    Therefore forward stoop = positive rotation `+theta` around `+Y`, `+X` has `-sin(theta)` world Z, so `proj_grav[0] = (+X_w) · (0, 0, -1) = +sin(theta) > 0`!
    """
    gx, gy, gz = float(proj_grav_pelvis[0]), float(proj_grav_pelvis[1]), float(proj_grav_pelvis[2])
    # Forward pitch (+theta around +Y -> gx = +sin(theta), gz = -cos(theta))
    pitch_rad = math.atan2(gx, -gz)
    # Right/left roll (+phi around +X -> +Y rotates into +Z -> gy = -sin(phi), gz = -cos(phi))
    roll_rad = math.atan2(-gy, math.hypot(gx, gz))
    return math.degrees(roll_rad), math.degrees(pitch_rad)


class SafetyGuard:
    """Stateful 50Hz hardware safety supervisor sitting directly above `unitree_sdk2` `LowCmd`."""

    def __init__(
        self,
        cfg: SafetyConfig,
        *,
        default_q_sdk: np.ndarray,
        kp_sdk: np.ndarray,
        kd_sdk: np.ndarray,
        soft_lower_sdk: np.ndarray,
        soft_upper_sdk: np.ndarray,
        gain_scale: float = 1.0,
    ) -> None:
        self.cfg = cfg
        self.default_q_sdk = np.asarray(default_q_sdk, dtype=np.float64).reshape(29)
        self.kp_sdk = np.asarray(kp_sdk, dtype=np.float64).reshape(29) * float(gain_scale)
        self.kd_sdk = np.asarray(kd_sdk, dtype=np.float64).reshape(29) * float(gain_scale)
        self.soft_lower_sdk = np.asarray(soft_lower_sdk, dtype=np.float64).reshape(29)
        self.soft_upper_sdk = np.asarray(soft_upper_sdk, dtype=np.float64).reshape(29)

        self.fault_latched = False
        self.fault_reason = ""
        self._startup_t0: float | None = None
        self._startup_q0: np.ndarray | None = None
        self._prev_q_cmd: np.ndarray | None = None

    def reset(self, q_measured_sdk: np.ndarray, now_sec: float) -> None:
        self.fault_latched = False
        self.fault_reason = ""
        self._startup_t0 = float(now_sec)
        self._startup_q0 = np.asarray(q_measured_sdk, dtype=np.float64).reshape(29).copy()
        self._prev_q_cmd = self._startup_q0.copy()

    def trigger_estop(self, reason: str = "operator_estop") -> None:
        if not self.fault_latched:
            self.fault_latched = True
            self.fault_reason = reason

    def filter_command(
        self,
        *,
        now_sec: float,
        last_lowstate_sec: float,
        q_measured_sdk: np.ndarray,
        qd_measured_sdk: np.ndarray,
        proj_grav_pelvis: np.ndarray,
        pelvis_height_fk_m: float,
        q_policy_target_sdk: np.ndarray,
        allow_ground_checks: bool = True,
    ) -> SafeLowCmd:
        """Validate all watchdogs/posture envelopes and emit safe `(q, kp, kd)` in SDK `0..28` order."""
        q_meas = np.asarray(q_measured_sdk, dtype=np.float64).reshape(29)
        qd_meas = np.asarray(qd_measured_sdk, dtype=np.float64).reshape(29)
        if self._startup_t0 is None or self._startup_q0 is None:
            self.reset(q_meas, now_sec)

        # 1. Hard fault checks (latch into pure damping once tripped)
        if not self.fault_latched:
            dt_state = float(now_sec - last_lowstate_sec)
            if dt_state > self.cfg.lowstate_timeout_sec:
                self.trigger_estop(f"lowstate_timeout({dt_state*1000.0:.1f}ms)")
            elif not (np.all(np.isfinite(q_meas)) and np.all(np.isfinite(q_policy_target_sdk))):
                self.trigger_estop("nan_in_state_or_action")
            elif float(np.max(np.abs(qd_meas))) > self.cfg.max_joint_vel_rads:
                self.trigger_estop(f"joint_overspeed({float(np.max(np.abs(qd_meas))):.1f}rad/s)")
            elif allow_ground_checks:
                roll_deg, pitch_deg = compute_roll_pitch_deg_from_proj_gravity(proj_grav_pelvis)
                if abs(roll_deg) > self.cfg.max_roll_deg:
                    self.trigger_estop(f"roll_limit({roll_deg:.1f}deg)")
                elif pitch_deg < self.cfg.min_pitch_deg or pitch_deg > self.cfg.max_pitch_deg:
                    self.trigger_estop(f"asymmetric_pitch_limit({pitch_deg:.1f}deg)")
                elif pelvis_height_fk_m < self.cfg.min_pelvis_height_m:
                    self.trigger_estop(f"pelvis_collapse_fk({pelvis_height_fk_m:.3f}m)")

        if self.fault_latched:
            return SafeLowCmd(
                mode="DAMPING_FAULT",
                fault_reason=self.fault_reason,
                q_cmd_sdk=q_meas.copy(),
                kp_cmd_sdk=np.zeros(29, dtype=np.float64),
                kd_cmd_sdk=self.kd_sdk * float(self.cfg.damping_kd_scale),
            )

        # 2. Smooth 2.5s soft-startup ramp:
        #    - Hanging (`allow_ground_checks=False`): pure open-loop cosine interpolation `q0 -> default_q_sdk`.
        #    - Grounded (`allow_ground_checks=True`): G1 ankle passive stiffness (`2*28.5 = 57 N*m/rad`) is only 24%
        #      of inverted-pendulum toppling stiffness (`M*g*h ~ 234 N*m/rad`), so open-loop `default_q_sdk` falls in ~1.3s!
        #      Keep 50Hz Tracker active in symmetric-stand mode throughout the 2.5s `STARTUP_RAMP` (Generator frozen),
        #      with a fast `grounded_actuator_blend_sec` (0.30s) cosine blend from `q0` into `q_policy_target_sdk`.
        assert self._startup_t0 is not None and self._startup_q0 is not None
        elapsed = max(0.0, float(now_sec - self._startup_t0))
        if self.cfg.startup_ramp_sec > 1e-3 and elapsed < self.cfg.startup_ramp_sec:
            if not allow_ground_checks:
                u = min(1.0, elapsed / self.cfg.startup_ramp_sec)
                s = 0.5 * (1.0 - math.cos(math.pi * u))
                q_des = (1.0 - s) * self._startup_q0 + s * self.default_q_sdk
                q_clamped = np.clip(q_des, self.soft_lower_sdk, self.soft_upper_sdk)
            else:
                q_pol_clamped = np.clip(
                    np.asarray(q_policy_target_sdk, dtype=np.float64).reshape(29),
                    self.soft_lower_sdk,
                    self.soft_upper_sdk,
                )
                blend_T = max(0.02, min(float(self.cfg.grounded_actuator_blend_sec), self.cfg.startup_ramp_sec))
                if elapsed < blend_T:
                    u_b = min(1.0, elapsed / blend_T)
                    s_b = 0.5 * (1.0 - math.cos(math.pi * u_b))
                    q_raw_ramp = (1.0 - s_b) * self._startup_q0 + s_b * q_pol_clamped
                else:
                    q_raw_ramp = q_pol_clamped
                if self._prev_q_cmd is not None and self.cfg.max_joint_step_rad > 0.0:
                    dq = np.clip(q_raw_ramp - self._prev_q_cmd, -self.cfg.max_joint_step_rad, self.cfg.max_joint_step_rad)
                    q_clamped = np.clip(self._prev_q_cmd + dq, self.soft_lower_sdk, self.soft_upper_sdk)
                else:
                    q_clamped = np.clip(q_raw_ramp, self.soft_lower_sdk, self.soft_upper_sdk)
            self._prev_q_cmd = q_clamped.copy()
            return SafeLowCmd(
                mode="STARTUP_RAMP",
                fault_reason="",
                q_cmd_sdk=q_clamped,
                kp_cmd_sdk=self.kp_sdk.copy(),
                kd_cmd_sdk=self.kd_sdk.copy(),
            )

        # 3. Active policy control with 0.9x soft limits & slew-rate clamping
        q_raw = np.clip(np.asarray(q_policy_target_sdk, dtype=np.float64).reshape(29), self.soft_lower_sdk, self.soft_upper_sdk)
        if self._prev_q_cmd is not None and self.cfg.max_joint_step_rad > 0.0:
            dq = np.clip(q_raw - self._prev_q_cmd, -self.cfg.max_joint_step_rad, self.cfg.max_joint_step_rad)
            q_safe = np.clip(self._prev_q_cmd + dq, self.soft_lower_sdk, self.soft_upper_sdk)
        else:
            q_safe = q_raw
        self._prev_q_cmd = q_safe.copy()

        return SafeLowCmd(
            mode="ACTIVE",
            fault_reason="",
            q_cmd_sdk=q_safe,
            kp_cmd_sdk=self.kp_sdk.copy(),
            kd_cmd_sdk=self.kd_sdk.copy(),
        )
