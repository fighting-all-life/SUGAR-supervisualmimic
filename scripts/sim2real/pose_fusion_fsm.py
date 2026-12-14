"""50Hz Blind-Zone Box Pose Fusion State Machine (`VISION_TRACK` <-> `BLIND_FK_LOCK` <-> `RELEASE_HOLD`).

Implements Section 5 of `docs/G1_ONBOARD_VISION_LIDAR_PLAN.md` (v2.0):
- Aligns `BLIND_FK_LOCK` entry threshold strictly with `trainer.py` L1569-1573:
  `contact_intent > 0.5` AND `|obj_pos_b| < 0.36 m`.
- Eliminates post-release FK dead-zone via `RELEASE_HOLD`: the instant `contact_intent < 0.25`,
  exits `BLIND_FK_LOCK` immediately and projects the last valid FK box pose onto the level ground
  plane (`z_W = 0.14 m`, `roll = pitch = 0`) as a world snapshot until D435i re-locks for `>= 3` frames.
- Enforces C4 yaw continuity across frames (no 90°/180° orientation flips) and split filtering:
  low-latency path for 50Hz `Tracker` vs EMA low-pass path for 2.5Hz `Generator`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .depth_box_perception import BoxDetectionResult
from .kinematics_np import (
    OnboardKinematicsState,
    quat_mul_np,
    quat_normalize_np,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
    rpy_to_rotmat_np,
    sugar_rot6d_from_quat_np,
)


# Below the 45-degree C4 branch boundary, above normal inter-frame motion.
_PICKUP_YAW_MAX_STEP_RAD = math.radians(20.0)

_C4_QUATS_Z = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [math.cos(0.25 * math.pi), 0.0, 0.0, math.sin(0.25 * math.pi)],
        [0.0, 0.0, 0.0, 1.0],
        [math.cos(0.75 * math.pi), 0.0, 0.0, math.sin(0.75 * math.pi)],
    ],
    dtype=np.float64,
)


def canonicalize_c4_quat_with_mul(
    quat_b_wxyz: np.ndarray,
    ref_quat_b_wxyz: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the C4 Z-symmetric equivalent `{q * Rz(k*pi/2)}` closest to `ref_quat_b_wxyz` and return `(best_q, best_q_c4)`."""
    q = quat_normalize_np(quat_b_wxyz)
    if ref_quat_b_wxyz is None:
        ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        ref = quat_normalize_np(ref_quat_b_wxyz)

    best_q = q
    best_c4 = _C4_QUATS_Z[0].copy()
    best_dot = -1.0
    for q_c4 in _C4_QUATS_Z:
        cand = quat_normalize_np(quat_mul_np(q, q_c4))
        d = abs(float(np.dot(cand, ref)))
        if d > best_dot:
            best_dot = d
            best_q = cand if float(np.dot(cand, ref)) >= 0.0 else -cand
            best_c4 = q_c4.copy()
    if best_q[0] < 0.0:
        best_q = -best_q
    return best_q, best_c4


def canonicalize_c4_quat_continuity(quat_b_wxyz: np.ndarray, ref_quat_b_wxyz: np.ndarray | None) -> np.ndarray:
    """Pick the C4 Z-symmetric equivalent `{q * Rz(k*pi/2)}` closest to `ref_quat_b_wxyz` (or torso +X on frame 0)."""
    best_q, _ = canonicalize_c4_quat_with_mul(quat_b_wxyz, ref_quat_b_wxyz)
    return best_q


def slerp_quat_np(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0n = quat_normalize_np(q0)
    q1n = quat_normalize_np(q1)
    dot = float(np.dot(q0n, q1n))
    if dot < 0.0:
        q1n = -q1n
        dot = -dot
    if dot > 0.9995:
        q = quat_normalize_np((1.0 - alpha) * q0n + alpha * q1n)
    else:
        theta_0 = math.acos(max(-1.0, min(1.0, dot)))
        sin_0 = math.sin(theta_0)
        theta = theta_0 * alpha
        s0 = math.cos(theta) - dot * math.sin(theta) / sin_0
        s1 = math.sin(theta) / sin_0
        q = quat_normalize_np(s0 * q0n + s1 * q1n)
    return -q if q[0] < 0.0 else q


@dataclass
class FusedBoxPoseOutput:
    state: str                      # "VISION_TRACK" | "BLIND_FK_LOCK" | "RELEASE_HOLD"
    tracker_obj_pos_b: np.ndarray   # (3,) low-latency `torso_link` position for 50Hz Tracker
    tracker_obj_quat_b: np.ndarray  # (4,) `wxyz` for diagnostics
    tracker_obj_ori_6d: np.ndarray  # (6,) SUGAR column-6D for 510-D Tracker
    gen_obj_pos_b: np.ndarray       # (3,) EMA-smoothed `torso_link` position for 2.5Hz Generator
    gen_obj_quat_b: np.ndarray      # (4,) EMA-smoothed `wxyz` for 54-D Generator
    est_obj_z_above_floor_m: float  # Estimated box center height above floor (m) for latch without mocap
    est_obj_speed_mps: float        # Estimated box linear speed (m/s) for latch without mocap
    vision_dropout_steps: int
    vision_lost_timeout: bool       # Position or pickup heading stale outside FK lock


class BoxPoseFusionFSM:
    """50Hz stateful pose fusion across D435i depth geometry, bilateral palm FK, and world ground snapshot."""

    def __init__(
        self,
        *,
        box_rest_z_m: float = 0.14,
        fk_entry_dist_m: float = 0.36,
        fk_palm_span_range_m: tuple[float, float] = (0.26, 0.41),
        fk_palm_consistency_m: float = 0.16,
        fk_entry_contact_thresh: float = 0.50,
        fk_exit_contact_thresh: float = 0.25,
        reacquire_vision_frames: int = 3,
        max_vision_dropout_steps: int = 20,
        gen_ema_alpha: float = 0.40,
        transition_blend_steps: int = 3,
        control_dt: float = 0.02,
    ) -> None:
        self.box_rest_z_m = float(box_rest_z_m)
        self.fk_entry_dist_m = float(fk_entry_dist_m)
        self.fk_palm_span_range_m = (float(fk_palm_span_range_m[0]), float(fk_palm_span_range_m[1]))
        self.fk_palm_consistency_m = float(fk_palm_consistency_m)
        self.fk_entry_contact_thresh = float(fk_entry_contact_thresh)
        self.fk_exit_contact_thresh = float(fk_exit_contact_thresh)
        self.reacquire_vision_frames = max(1, int(reacquire_vision_frames))
        self.max_vision_dropout_steps = max(1, int(max_vision_dropout_steps))
        self.gen_ema_alpha = max(0.05, min(1.0, float(gen_ema_alpha)))
        self.transition_blend_steps = max(0, int(transition_blend_steps))
        self.control_dt = float(control_dt)
        self.reset()

    def reset(
        self,
        init_pos_b: np.ndarray | None = None,
        init_quat_b: np.ndarray | None = None,
        ref_forward_quat_b: np.ndarray | None = None,
    ) -> None:
        self.state = "VISION_TRACK"
        self._last_pos_b = np.array([0.55, 0.0, -0.65], dtype=np.float64) if init_pos_b is None else np.asarray(init_pos_b, dtype=np.float64).copy()
        q_ref0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if ref_forward_quat_b is None else quat_normalize_np(ref_forward_quat_b)
        self._last_quat_b = (
            q_ref0.copy()
            if init_quat_b is None
            else canonicalize_c4_quat_continuity(quat_normalize_np(init_quat_b), q_ref0)
        )
        self._gen_pos_b = self._last_pos_b.copy()
        self._gen_quat_b = self._last_quat_b.copy()
        self._world_hold_pos_w: np.ndarray | None = None
        self._world_hold_yaw_w: float = 0.0
        self._vision_streak = 0
        self._vision_dropout_steps = 0
        self._blend_remaining = 0
        self._blend_from_pos = self._last_pos_b.copy()
        self._blend_from_quat = self._last_quat_b.copy()
        self._settled = False
        self._had_contact_intent = False
        self._vision_yaw_w: float | None = None
        self._yaw_reject_steps = 0
        self._world_pos_ring: list[np.ndarray] = []
        self._est_speed_mps = 0.0

    def _latch_world_ground_snapshot(
        self,
        pos_b: np.ndarray,
        quat_b: np.ndarray,
        kin: OnboardKinematicsState,
        T_W_torso: np.ndarray | None,
        *,
        project_to_ground: bool,
    ) -> None:
        """Cache box pose in world `W` (if LIO available) so body motion during dropout/release stays compensated."""
        if T_W_torso is None:
            self._world_hold_pos_w = None
            return
        R_wt = T_W_torso[:3, :3]
        p_wt = T_W_torso[:3, 3]
        pos_w = R_wt @ pos_b + p_wt
        R_wb = R_wt @ quat_to_rotmat_np(quat_b)
        yaw_w = math.atan2(float(R_wb[1, 0]), float(R_wb[0, 0]))
        if project_to_ground:
            pos_w = np.array([pos_w[0], pos_w[1], self.box_rest_z_m], dtype=np.float64)
        self._world_hold_pos_w = pos_w
        self._world_hold_yaw_w = yaw_w

    def _read_world_snapshot_in_torso(
        self,
        kin: OnboardKinematicsState,
        T_W_torso: np.ndarray | None,
        *,
        force_ground_z: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        if T_W_torso is not None and self._world_hold_pos_w is not None:
            R_wt = T_W_torso[:3, :3]
            p_wt = T_W_torso[:3, 3]
            pos_b = R_wt.T @ (self._world_hold_pos_w - p_wt)
            R_wb = rpy_to_rotmat_np(0.0, 0.0, self._world_hold_yaw_w)
            quat_b = rotmat_to_quat_np(R_wt.T @ R_wb)
            return pos_b, canonicalize_c4_quat_continuity(quat_b, self._last_quat_b)

        # LIO-free fallback: enforce level ground height in 500Hz gravity-aligned torso frame
        pos_gt = kin.R_g_torso @ self._last_pos_b
        if force_ground_z:
            pos_gt[2] = kin.z_floor_in_g_torso + self.box_rest_z_m
        R_gt_b = kin.R_g_torso @ quat_to_rotmat_np(self._last_quat_b)
        yaw_gt = math.atan2(float(R_gt_b[1, 0]), float(R_gt_b[0, 0]))
        pos_b = kin.R_g_torso.T @ pos_gt
        quat_b = rotmat_to_quat_np(kin.R_g_torso.T @ rpy_to_rotmat_np(0.0, 0.0, yaw_gt))
        return pos_b, canonicalize_c4_quat_continuity(quat_b, self._last_quat_b)

    def _vision_orientation(
        self,
        quat_b: np.ndarray,
        kin: OnboardKinematicsState,
        T_W_torso: np.ndarray | None,
        picking_up: bool,
        new_frame: bool,
    ) -> np.ndarray:
        # During hand closure the visible top face can fit a diagonal. Do not
        # let a sequence of such fits move the C4 reference by a quarter turn.
        heading = 0.0 if T_W_torso is None else math.atan2(T_W_torso[1, 0], T_W_torso[0, 0])
        ref = self._last_quat_b
        if self._vision_yaw_w is not None and (picking_up or self._yaw_reject_steps):
            # Use current gravity for roll/pitch even between LIO updates.
            R_g_box = rpy_to_rotmat_np(0.0, 0.0, self._vision_yaw_w - heading)
            ref = rotmat_to_quat_np(kin.R_g_torso.T @ R_g_box)
            q = canonicalize_c4_quat_continuity(quat_b, ref)
            # The depth estimator is level in the gravity frame, so the
            # quaternion distance here measures only the change in yaw.
            if (self._yaw_reject_steps and not new_frame) or (
                abs(float(np.dot(q, ref))) < math.cos(_PICKUP_YAW_MAX_STEP_RAD / 2)
            ):
                self._yaw_reject_steps += 1
                return ref
        else:
            q = canonicalize_c4_quat_continuity(quat_b, ref)
        self._yaw_reject_steps = 0
        R_g_box = kin.R_g_torso @ quat_to_rotmat_np(q)
        self._vision_yaw_w = heading + math.atan2(R_g_box[1, 0], R_g_box[0, 0])
        return q

    def _start_transition_blend(self) -> None:
        if self.transition_blend_steps > 0:
            self._blend_from_pos = self._last_pos_b.copy()
            self._blend_from_quat = self._last_quat_b.copy()
            self._blend_remaining = self.transition_blend_steps

    def update(
        self,
        *,
        vision_det: BoxDetectionResult | None,
        has_new_vision_frame: bool,
        kin: OnboardKinematicsState,
        contact_intent: float,
        T_W_torso: np.ndarray | None = None,
        settled: bool = False,
    ) -> FusedBoxPoseOutput:
        """Advance 50Hz fusion FSM by one control step (`20 ms`)."""
        vision_valid = (vision_det is not None) and bool(vision_det.valid) and (vision_det.confidence >= 0.35)
        # Budget is measured in control ticks, including a silent camera worker.
        if has_new_vision_frame and vision_valid:
            self._vision_streak += 1
            self._vision_dropout_steps = 0
        else:
            self._vision_dropout_steps += 1
            if has_new_vision_frame or self._vision_dropout_steps >= self.max_vision_dropout_steps:
                self._vision_streak = 0
        if self._vision_dropout_steps >= self.max_vision_dropout_steps:
            vision_valid = False

        cur_dist = float(np.linalg.norm(self._last_pos_b))
        palm_dist = float(np.linalg.norm(kin.palm_box_pos_b))
        palm_vs_vis = float(np.linalg.norm(kin.palm_box_pos_b - self._last_pos_b))
        valid_clamp_grasp = (
            (self.fk_palm_span_range_m[0] <= kin.palm_span_m <= self.fk_palm_span_range_m[1])
            and (palm_vs_vis < self.fk_palm_consistency_m)
        )
        # Vision-first principle: enter `BLIND_FK_LOCK` ONLY when inside `< 0.36m` D435i near-chest blind zone
        # OR when D435i actually loses clean view (`not vision_valid`) while hands clamp the box!
        near_chest = (
            (cur_dist < self.fk_entry_dist_m)
            or ((not vision_valid) and ((palm_dist < self.fk_entry_dist_m) or valid_clamp_grasp))
        )

        prev_state = self.state
        if self.state == "VISION_TRACK":
            if (contact_intent > self.fk_entry_contact_thresh) and near_chest:
                self.state = "BLIND_FK_LOCK"
                self._vision_dropout_steps = 0
        elif self.state == "BLIND_FK_LOCK":
            # Exit FK immediately on release (`contact_intent < 0.25`) OR when clean D435i vision recovers outside `< 0.36m`!
            if contact_intent < self.fk_exit_contact_thresh:
                self._latch_world_ground_snapshot(
                    self._last_pos_b,
                    self._last_quat_b,
                    kin,
                    T_W_torso,
                    project_to_ground=True,
                )
                self.state = "VISION_TRACK" if (vision_valid and self._vision_streak >= self.reacquire_vision_frames) else "RELEASE_HOLD"
                self._vision_dropout_steps = 0
            elif vision_valid and (self._vision_streak >= self.reacquire_vision_frames) and (cur_dist >= self.fk_entry_dist_m):
                self.state = "VISION_TRACK"
                self._vision_dropout_steps = 0
        elif self.state == "RELEASE_HOLD":
            if (contact_intent > self.fk_entry_contact_thresh) and ((palm_dist < self.fk_entry_dist_m) or valid_clamp_grasp):
                self.state = "BLIND_FK_LOCK"
            elif vision_valid and self._vision_streak >= self.reacquire_vision_frames:
                self.state = "VISION_TRACK"
                self._vision_dropout_steps = 0

        if self.state != prev_state:
            self._vision_yaw_w = None
            self._yaw_reject_steps = 0
            self._start_transition_blend()

        # Once placed, keep a static world anchor, not a stale torso-relative measurement.
        # Use fresh gravity for roll/pitch, even between LIO updates.
        if settled and not self._settled:
            self._latch_world_ground_snapshot(
                self._last_pos_b, self._last_quat_b, kin, T_W_torso, project_to_ground=True
            )
            self._settled = True
        if self._settled:
            raw_pos_b, raw_quat_b = self._read_world_snapshot_in_torso(kin, T_W_torso, force_ground_z=True)
            if T_W_torso is not None:
                R = T_W_torso[:3, :3]
                heading = math.atan2(float(R[1, 0]), float(R[0, 0]))
                R_g_box = rpy_to_rotmat_np(0.0, 0.0, self._world_hold_yaw_w - heading)
                raw_quat_b = canonicalize_c4_quat_continuity(
                    rotmat_to_quat_np(kin.R_g_torso.T @ R_g_box), self._last_quat_b
                )
        elif self.state == "BLIND_FK_LOCK":
            raw_pos_b = kin.palm_box_pos_b.copy()
            raw_quat_b = canonicalize_c4_quat_continuity(kin.palm_box_quat_b, self._last_quat_b)
        elif self.state == "RELEASE_HOLD":
            raw_pos_b, raw_quat_b = self._read_world_snapshot_in_torso(kin, T_W_torso, force_ground_z=True)
        else:  # VISION_TRACK
            if vision_valid and vision_det is not None:
                if vision_det.R_g_torso_at_capture is not None:
                    dR_now_from_cap = kin.R_g_torso.T @ vision_det.R_g_torso_at_capture
                    comp_pos_b = dR_now_from_cap @ vision_det.obj_pos_b
                    comp_quat_b = rotmat_to_quat_np(dR_now_from_cap @ quat_to_rotmat_np(vision_det.obj_quat_b))
                else:
                    comp_pos_b = vision_det.obj_pos_b.copy()
                    comp_quat_b = vision_det.obj_quat_b.copy()
                raw_pos_b = comp_pos_b
                box_height = float((kin.R_g_torso @ comp_pos_b)[2] - kin.z_floor_in_g_torso)
                picking_up = (
                    contact_intent > self.fk_entry_contact_thresh
                    and box_height < self.box_rest_z_m + 0.15
                )
                raw_quat_b = self._vision_orientation(
                    comp_quat_b, kin, T_W_torso, picking_up, has_new_vision_frame
                )
                self._latch_world_ground_snapshot(raw_pos_b, raw_quat_b, kin, T_W_torso, project_to_ground=False)
            else:
                # Short occlusion hold (< 0.4s): compensate torso motion via cached world snapshot
                if self._yaw_reject_steps:
                    self._yaw_reject_steps += 1
                raw_pos_b, raw_quat_b = self._read_world_snapshot_in_torso(kin, T_W_torso, force_ground_z=False)

        # Optional short 3-step bumpless transition blend across state switches
        if self._blend_remaining > 0 and self.transition_blend_steps > 0:
            alpha = float(self.transition_blend_steps - self._blend_remaining + 1) / float(self.transition_blend_steps + 1)
            raw_pos_b = (1.0 - alpha) * self._blend_from_pos + alpha * raw_pos_b
            raw_quat_b = slerp_quat_np(self._blend_from_quat, raw_quat_b, alpha)
            self._blend_remaining -= 1

        self._last_pos_b = raw_pos_b
        self._last_quat_b = raw_quat_b
        ori_6d = sugar_rot6d_from_quat_np(raw_quat_b)

        # Split EMA low-pass filter exclusively for 2.5Hz Generator (Review #12)
        a_g = self.gen_ema_alpha
        self._gen_pos_b = (1.0 - a_g) * self._gen_pos_b + a_g * raw_pos_b
        self._gen_quat_b = slerp_quat_np(self._gen_quat_b, raw_quat_b, a_g)

        # Estimate box height above floor & linear speed for mocap-free steady-state latch
        pos_gt = kin.R_g_torso @ raw_pos_b
        est_z_above_floor = float(pos_gt[2] - kin.z_floor_in_g_torso)
        # A released cuboid can settle on a different face. Only correct the
        # latch height; keep the policy input and the motion estimate independent.
        if contact_intent > self.fk_entry_contact_thresh:
            self._had_contact_intent = True
        if (
            self._had_contact_intent and contact_intent < self.fk_exit_contact_thresh
            and self.state == "VISION_TRACK" and not self._settled
            and vision_valid and vision_det is not None and vision_det.side_rest_center_z_m is not None
        ):
            est_z_above_floor = vision_det.side_rest_center_z_m
        if T_W_torso is not None:
            pos_w_now = T_W_torso[:3, :3] @ raw_pos_b + T_W_torso[:3, 3]
        else:
            pos_w_now = pos_gt
        # Use median-filtered 15-step (`0.30 s`) window displacement so single-frame depth cluster jitter
        # (~1-2 cm) cannot masquerade as >0.15 m/s box motion and block steady-state post-place latch!
        self._world_pos_ring.append(pos_w_now.copy())
        if len(self._world_pos_ring) > 19:
            self._world_pos_ring.pop(0)
        if len(self._world_pos_ring) >= 15:
            arr_w = np.stack(self._world_pos_ring, axis=0)
            p_head = np.median(arr_w[-4:], axis=0)
            p_tail = np.median(arr_w[:4], axis=0)
            dt_span = float(len(self._world_pos_ring) - 4) * max(self.control_dt, 1e-4)
            win_spd = float(np.linalg.norm(p_head - p_tail)) / max(dt_span, 0.10)
            self._est_speed_mps = 0.65 * self._est_speed_mps + 0.35 * min(win_spd, 3.0)

        lost_timeout = self.state != "BLIND_FK_LOCK" and (
            max(self._vision_dropout_steps, self._yaw_reject_steps) >= self.max_vision_dropout_steps
        )
        return FusedBoxPoseOutput(
            state=self.state,
            tracker_obj_pos_b=raw_pos_b.copy(),
            tracker_obj_quat_b=raw_quat_b.copy(),
            tracker_obj_ori_6d=ori_6d,
            gen_obj_pos_b=self._gen_pos_b.copy(),
            gen_obj_quat_b=self._gen_quat_b.copy(),
            est_obj_z_above_floor_m=est_z_above_floor,
            est_obj_speed_mps=self._est_speed_mps,
            vision_dropout_steps=self._vision_dropout_steps,
            vision_lost_timeout=lost_timeout,
        )
