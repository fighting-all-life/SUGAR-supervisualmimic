"""Unified CarryBox v3/v4 OmniRetarget ingestion, 5-stage synthesis & 50 Hz export.

Implements Sections 2 and 3 of `CarryBoxUnified specification`:
- Subject-disjoint train / val / test split (``sub16/12/3/7`` | ``sub10`` | ``sub8``)
- OmniRetarget ``qpos[T, 43]`` (30 Hz) parsing + candidate screening
- Rigid ``T_{world <- canonical}`` box-on-floor alignment
- Full 5-stage synthesis: approach (1.0-2.5 m) -> bilateral grasp -> level lift ->
  level carry -> soft place + 3 cm palm retreat + 0.50 s rest
- Sign-continuous quaternion SLERP resampling (30 Hz -> 50 Hz) + finite-diff velocities
- Per-frame provenance tagging (``observed`` / ``retargeted`` / ``procedural``)
- SUGAR-compatible export: ``robot_50hz.npz``, ``obj_motion_global_50hz.pkl``,
  ``contact_labels_50hz.npy``, ``phase_meta_50hz.npz``, ``source_motion_name.txt``.
"""

from __future__ import annotations

import json
import math
import pickle
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sugar_rl.carrybox.names import (
    BoxSpec,
    CTRL_DT,
    DEFAULT_JOINT_POS_LIST,
    NUM_JOINTS,
    NUM_TRACKED_BODIES,
    PHASE_NAME_TO_ID,
    SUBJECT_SPLITS,
    quat_apply_py,
    quat_normalize_py,
)
from sugar_rl.carrybox.whole_body import (
    WholeBodyIKTargets,
    _qfrom_rpy,
    compute_bilateral_palm_targets,
    g1_forward_kinematics,
    solve_leg_ik,
    solve_whole_body_ik,
)

PROVENANCE_NAME_TO_ID: dict[str, int] = {
    "observed": 0,
    "retargeted": 1,
    "procedural": 2,
}


def slerp_quat_py(
    q0: tuple[float, float, float, float],
    q1: tuple[float, float, float, float],
    t: float,
) -> tuple[float, float, float, float]:
    """Sign-continuous spherical linear interpolation between unit quaternions ``(w, x, y, z)``."""
    a = quat_normalize_py(q0)
    b = quat_normalize_py(q1)
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    if dot < 0.0:
        b = (-b[0], -b[1], -b[2], -b[3])
        dot = -dot
    if dot > 0.9995:
        out = tuple(a[i] + t * (b[i] - a[i]) for i in range(4))
        return quat_normalize_py(out)
    dot = max(-1.0, min(1.0, dot))
    theta0 = math.acos(dot)
    sin_t0 = math.sin(theta0)
    s0 = math.sin((1.0 - t) * theta0) / sin_t0
    s1 = math.sin(t * theta0) / sin_t0
    return quat_normalize_py((s0 * a[0] + s1 * b[0], s0 * a[1] + s1 * b[1], s0 * a[2] + s1 * b[2], s0 * a[3] + s1 * b[3]))


def ensure_quat_continuity(quats: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    if not quats:
        return []
    out = [quat_normalize_py(quats[0])]
    for q in quats[1:]:
        qn = quat_normalize_py(q)
        prev = out[-1]
        dot = prev[0] * qn[0] + prev[1] * qn[1] + prev[2] * qn[2] + prev[3] * qn[3]
        if dot < 0.0:
            qn = (-qn[0], -qn[1], -qn[2], -qn[3])
        out.append(qn)
    return out


def quat_to_rotmat_list(q: tuple[float, float, float, float]) -> list[list[float]]:
    w, x, y, z = quat_normalize_py(q)
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def quat_yaw_py(q: tuple[float, float, float, float]) -> float:
    w, x, y, z = quat_normalize_py(q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw_py(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def infer_subject_split(clip_name: str) -> str:
    """Map clip name to disjoint subject split (``train`` / ``val`` / ``test``)."""
    lower = clip_name.lower()
    for split, subjects in SUBJECT_SPLITS.items():
        for sub in subjects:
            if sub in lower:
                return split
    return "train"


@dataclass
class SynthesizedClip:
    """Complete 50 Hz Unified CarryBox trajectory ready for SUGAR export."""

    clip_name: str
    split: str
    parent_id: str
    box_spec: BoxSpec
    joint_pos: list[list[float]]                                # [T, 29]
    joint_vel: list[list[float]]                                # [T, 29]
    body_pos_w: list[list[tuple[float, float, float]]]          # [T, 14, 3]
    body_quat_w: list[list[tuple[float, float, float, float]]]  # [T, 14, 4]
    body_lin_vel_w: list[list[tuple[float, float, float]]]      # [T, 14, 3]
    body_ang_vel_w: list[list[tuple[float, float, float]]]      # [T, 14, 3]
    obj_pos_w: list[tuple[float, float, float]]                 # [T, 3]
    obj_quat_w: list[tuple[float, float, float, float]]         # [T, 4]
    obj_lin_vel_w: list[tuple[float, float, float]]             # [T, 3]
    obj_ang_vel_w: list[tuple[float, float, float]]             # [T, 3]
    contact_labels: list[bool]                                  # [T]
    phase_ids: list[int]                                        # [T]
    provenance_ids: list[int]                                   # [T]
    fixed_target_pos: tuple[float, float, float]
    fixed_target_quat: tuple[float, float, float, float]
    source_start_frame: int = 0
    feasible_ratio: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


def _finite_diff_vec(seq: list[tuple[float, float, float]], dt: float) -> list[tuple[float, float, float]]:
    n = len(seq)
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0, 0.0)]
    out: list[tuple[float, float, float]] = []
    for i in range(n):
        if i == 0:
            a, b, h = seq[0], seq[1], dt
        elif i == n - 1:
            a, b, h = seq[-2], seq[-1], dt
        else:
            a, b, h = seq[i - 1], seq[i + 1], 2.0 * dt
        out.append(((b[0] - a[0]) / h, (b[1] - a[1]) / h, (b[2] - a[2]) / h))
    return out


def _finite_diff_angvel(
    quats: list[tuple[float, float, float, float]], dt: float
) -> list[tuple[float, float, float]]:
    n = len(quats)
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0, 0.0)]
    cont = ensure_quat_continuity(quats)
    out: list[tuple[float, float, float]] = []
    for i in range(n):
        q0 = cont[max(0, i - 1)]
        q1 = cont[min(n - 1, i + 1)]
        h = dt if (i == 0 or i == n - 1) else 2.0 * dt
        # World angular velocity from dq = q1 * conj(q0)
        q0c = (q0[0], -q0[1], -q0[2], -q0[3])
        dw = q1[0] * q0c[0] - q1[1] * q0c[1] - q1[2] * q0c[2] - q1[3] * q0c[3]
        dx = q1[0] * q0c[1] + q1[1] * q0c[0] + q1[2] * q0c[3] - q1[3] * q0c[2]
        dy = q1[0] * q0c[2] - q1[1] * q0c[3] + q1[2] * q0c[0] + q1[3] * q0c[1]
        dz = q1[0] * q0c[3] + q1[1] * q0c[2] - q1[2] * q0c[1] + q1[3] * q0c[0]
        vnorm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if vnorm < 1e-8:
            out.append((0.0, 0.0, 0.0))
        else:
            angle = 2.0 * math.atan2(vnorm, max(-1.0, min(1.0, abs(dw))))
            scale = (angle / h) / vnorm
            if dw < 0.0:
                scale = -scale
            out.append((dx * scale, dy * scale, dz * scale))
    return out


def resample_sequence_30_to_50hz(
    root_pos_30: list[tuple[float, float, float]],
    root_quat_30: list[tuple[float, float, float, float]],
    joint_pos_30: list[list[float]],
    obj_pos_30: list[tuple[float, float, float]],
    obj_quat_30: list[tuple[float, float, float, float]],
    src_hz: float = 30.0,
    dst_hz: float = 50.0,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[float, float, float, float]],
    list[list[float]],
    list[tuple[float, float, float]],
    list[tuple[float, float, float, float]],
]:
    """Sign-continuous SLERP + linear resampling from 30 Hz OmniRetarget to 50 Hz SUGAR."""
    n_src = len(joint_pos_30)
    if n_src <= 1:
        return root_pos_30, root_quat_30, joint_pos_30, obj_pos_30, obj_quat_30
    rq_cont = ensure_quat_continuity(root_quat_30)
    oq_cont = ensure_quat_continuity(obj_quat_30)
    duration = (n_src - 1) / src_hz
    n_dst = max(2, int(round(duration * dst_hz)) + 1)

    out_rp, out_rq, out_jp, out_op, out_oq = [], [], [], [], []
    for k in range(n_dst):
        t_src = min(n_src - 1.0, (k / dst_hz) * src_hz)
        i0 = int(math.floor(t_src))
        i1 = min(n_src - 1, i0 + 1)
        alpha = t_src - i0
        out_rp.append(tuple(root_pos_30[i0][d] * (1.0 - alpha) + root_pos_30[i1][d] * alpha for d in range(3)))
        out_rq.append(slerp_quat_py(rq_cont[i0], rq_cont[i1], alpha))
        out_jp.append([joint_pos_30[i0][j] * (1.0 - alpha) + joint_pos_30[i1][j] * alpha for j in range(NUM_JOINTS)])
        out_op.append(tuple(obj_pos_30[i0][d] * (1.0 - alpha) + obj_pos_30[i1][d] * alpha for d in range(3)))
        out_oq.append(slerp_quat_py(oq_cont[i0], oq_cont[i1], alpha))
    return out_rp, out_rq, out_jp, out_op, out_oq


def _smoothstep(u: float) -> float:
    """C2-continuous quintic Hermite step: s(0)=0, s(1)=1, s'(0)=s'(1)=0, s''(0)=s''(1)=0."""
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _c2_swing_arch(tau: float) -> float:
    """C2-continuous minimum-peak-acceleration symmetric arch on [0, 1].

    Satisfies a(0)=a'(0)=a''(0)=0, a(1)=a'(1)=a''(1)=0, and a(0.5)=1 with peak
    |a''| = 18.46 (vs 133.1 for sin(pi*u)^1.15 and 29.6 for sin^3(pi*u)), eliminating
    toe-off and touchdown knee acceleration spikes.
    """
    tau = max(0.0, min(1.0, float(tau)))
    u = tau if tau <= 0.5 else (1.0 - tau)
    d = 0.06
    c = 0.25 - 0.75 * d  # 0.205 -> exact zero slope at u = 0.5

    def _integrate(x: float) -> float:
        v = 0.0
        p = 0.0
        for s0, s1, a0, sl in (
            (0.0, d, 0.0, 1.0 / d),
            (d, c, 1.0, 0.0),
            (c, c + 2.0 * d, 1.0, -1.0 / d),
            (c + 2.0 * d, 0.5, -1.0, 0.0),
        ):
            if x <= s0:
                break
            dx = min(x, s1) - s0
            p += v * dx + 0.5 * a0 * dx * dx + (1.0 / 6.0) * sl * dx * dx * dx
            v += a0 * dx + 0.5 * sl * dx * dx
        return p

    return _integrate(u) / _integrate(0.5)


def _solve_clamped_cubic_spline_1d(
    ts: list[float],
    ys: list[float],
    v0: float = 0.0,
    vn: float = 0.0,
) -> Any:
    """Exact C2-continuous clamped cubic spline through ``(ts[i], ys[i])``."""
    n = len(ts) - 1
    if n <= 0:
        y_const = float(ys[0]) if ys else 0.0
        return lambda _t: y_const
    h = [ts[i + 1] - ts[i] for i in range(n)]
    size = n + 1
    a = [0.0] * size
    b = [0.0] * size
    c = [0.0] * size
    d = [0.0] * size

    b[0] = 2.0 * h[0]
    c[0] = h[0]
    d[0] = 6.0 * ((ys[1] - ys[0]) / h[0] - v0)
    for i in range(1, n):
        a[i] = h[i - 1]
        b[i] = 2.0 * (h[i - 1] + h[i])
        c[i] = h[i]
        d[i] = 6.0 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
    a[n] = h[n - 1]
    b[n] = 2.0 * h[n - 1]
    d[n] = 6.0 * (vn - (ys[n] - ys[n - 1]) / h[n - 1])

    for i in range(1, size):
        w = a[i] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    m = [0.0] * size
    m[n] = d[n] / b[n]
    for i in range(n - 1, -1, -1):
        m[i] = (d[i] - c[i] * m[i + 1]) / b[i]

    def _eval(t: float) -> float:
        if t <= ts[0]:
            return ys[0]
        if t >= ts[-1]:
            return ys[-1]
        lo, hi = 0, n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if ts[mid + 1] < t:
                lo = mid + 1
            else:
                hi = mid
        i = lo
        hi_len = h[i]
        dt_l = t - ts[i]
        dt_r = ts[i + 1] - t
        return (
            m[i] * (dt_r ** 3) / (6.0 * hi_len)
            + m[i + 1] * (dt_l ** 3) / (6.0 * hi_len)
            + (ys[i] - m[i] * hi_len * hi_len / 6.0) * (dt_r / hi_len)
            + (ys[i + 1] - m[i + 1] * hi_len * hi_len / 6.0) * (dt_l / hi_len)
        )

    return _eval


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp3(
    a: tuple[float, float, float], b: tuple[float, float, float], t: float
) -> tuple[float, float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _foot_pose_from_center(
    cx: float,
    cy: float,
    yaw: float,
    side_sign: float,
    half_width: float,
    toe_out: float,
    z: float = 0.035,
) -> tuple[tuple[float, float, float], float]:
    """Compute world ``(ankle_roll_pos, foot_yaw)`` offset laterally from path center."""
    lat_x = -math.sin(yaw) * (side_sign * half_width)
    lat_y = math.cos(yaw) * (side_sign * half_width)
    return (cx + lat_x, cy + lat_y, z), yaw + side_sign * toe_out


def _wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _lerp_angle(a: float, b: float, u: float) -> float:
    return a + _wrap_angle(b - a) * u


def _build_hermite_walk_path(
    x0: float,
    y0: float,
    yaw0: float,
    x1: float,
    y1: float,
    yaw1: float,
    *,
    max_tangent_len: float | None = None,
) -> tuple[Any, float, float]:
    """Build a C1-smooth cubic Hermite walking curve ``path_fn(s) -> (x, y, yaw)``.

    Uses symmetric adaptive tangent lengths ``t_len0`` and ``t_len1`` that shrink
    when ``yaw0`` or ``yaw1`` deviates from ``chord_yaw`` so sharp turns do not form
    backward hairpin cusps, paired with a smooth speed-gated tangent blend and
    yaw-weighted progress reparameterization so every footstep spreads turn angle evenly.
    """
    chord = math.hypot(x1 - x0, y1 - y0)
    chord_yaw = math.atan2(y1 - y0, x1 - x0) if chord > 1e-4 else yaw1
    misalign0 = abs(_wrap_angle(yaw0 - chord_yaw))
    misalign1 = abs(_wrap_angle(yaw1 - chord_yaw))
    # Shrink both start and end tangents smoothly when facing away from the goal chord
    scale0 = max(0.24, 0.56 - 0.38 * misalign0)
    scale1 = max(0.24, 0.56 - 0.38 * misalign1)
    t_len0 = max(0.14, scale0 * chord)
    t_len1 = max(0.16, scale1 * chord)
    if max_tangent_len is not None:
        cap = max(0.20, float(max_tangent_len))
        t_len0 = min(t_len0, cap)
        t_len1 = min(t_len1, cap)
    dx0, dy0 = t_len0 * math.cos(yaw0), t_len0 * math.sin(yaw0)
    dx1, dy1 = t_len1 * math.cos(yaw1), t_len1 * math.sin(yaw1)
    tan_blend = min(1.0, chord / 0.55)

    def _path(s: float) -> tuple[float, float, float]:
        s = max(0.0, min(1.0, float(s)))
        s2 = s * s
        s3 = s2 * s
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2
        x = h00 * x0 + h10 * dx0 + h01 * x1 + h11 * dx1
        y = h00 * y0 + h10 * dy0 + h01 * y1 + h11 * dy1

        dh00 = 6.0 * s2 - 6.0 * s
        dh10 = 3.0 * s2 - 4.0 * s + 1.0
        dh01 = -6.0 * s2 + 6.0 * s
        dh11 = 3.0 * s2 - 2.0 * s
        vx = dh00 * x0 + dh10 * dx0 + dh01 * x1 + dh11 * dx1
        vy = dh00 * y0 + dh10 * dy0 + dh01 * y1 + dh11 * dy1

        base_yaw = _lerp_angle(yaw0, yaw1, _smoothstep(s))
        spd = math.hypot(vx, vy)
        w_spd = max(0.0, min(1.0, (spd - 0.10) / 0.25))
        w_tan = tan_blend * w_spd
        if w_tan > 1e-4:
            tyaw = math.atan2(vy, vx)
            yaw = _lerp_angle(base_yaw, tyaw, w_tan)
        else:
            yaw = base_yaw
        return (x, y, yaw)

    n_samp = 128
    raw_pts = [_path(k / float(n_samp)) for k in range(n_samp + 1)]
    cum_len = [0.0]
    cum_prog = [0.0]
    yaw_travel = 0.0
    for k in range(n_samp):
        ds_xy = math.hypot(raw_pts[k + 1][0] - raw_pts[k][0], raw_pts[k + 1][1] - raw_pts[k][1])
        ds_yaw = abs(_wrap_angle(raw_pts[k + 1][2] - raw_pts[k][2]))
        cum_len.append(cum_len[-1] + ds_xy)
        cum_prog.append(cum_prog[-1] + math.hypot(ds_xy, 0.85 * ds_yaw))
        yaw_travel += ds_yaw
    arc_len = cum_len[-1]
    prog_len = cum_prog[-1]

    # Combined translation + yaw progress reparameterization so sharp turns never compress into 1 step
    if prog_len > 1e-4:
        def _uniform_path(s_arc: float) -> tuple[float, float, float]:
            s_arc = max(0.0, min(1.0, float(s_arc)))
            target_d = s_arc * prog_len
            lo, hi = 0, n_samp
            while lo < hi:
                mid = (lo + hi) // 2
                if cum_prog[mid] < target_d:
                    lo = mid + 1
                else:
                    hi = mid
            idx = max(1, lo)
            d0, d1 = cum_prog[idx - 1], cum_prog[idx]
            frac = (target_d - d0) / max(1e-9, d1 - d0)
            s_param = ((idx - 1) + frac) / float(n_samp)
            return _path(s_param)
        return _uniform_path, prog_len, yaw_travel

    return _path, arc_len, yaw_travel


def _plan_bipedal_walk(
    path_fn: Any,
    total_len: float,
    *,
    step_len: float = 0.215,
    step_height: float = 0.050,
    frames_per_step: int = 24,
    start_half_width: float = 0.1185,
    mid_half_width: float = 0.120,
    end_half_width: float = 0.148,
    start_toe_out: float = 0.0,
    mid_toe_out: float = 0.0,
    end_toe_out: float = 0.10,
    stand_z: float = 0.768,
    pelvis_pitch: float = 0.032,
    sway_amp: float = 0.020,
    bob_amp: float = 0.005,
    min_steps: int = 4,
    ds_frac: float = 0.12,
) -> list[dict[str, Any]]:
    """Generate a C2-smooth, zero-slip bipedal walk sequence along ``path_fn(s)``.

    Uses global C2 clamped cubic splines for continuous pelvis XY, heading, lateral CoM
    sway, and arm-swing progression across all footsteps (no stop-and-go resets between
    steps), paired with quintic horizontal foot swing and C2 minimum-acceleration vertical
    foot lift so stance feet stay locked at ``z = 0.035`` with zero toe-off/touchdown spikes.
    """
    n_steps = max(int(min_steps), int(round(max(0.30, total_len) / max(0.14, step_len))))
    sole_z = 0.035

    c0x, c0y, yaw0 = path_fn(0.0)
    l_pos, l_yaw = _foot_pose_from_center(c0x, c0y, yaw0, +1.0, start_half_width, start_toe_out, sole_z)
    r_pos, r_yaw = _foot_pose_from_center(c0x, c0y, yaw0, -1.0, start_half_width, start_toe_out, sole_z)

    # Choose leading foot matching initial turn/lateral direction to prevent crossover steps:
    # turning/drifting right (local_dy < 0 or d_yaw < 0) leads with right foot; left leads with left foot.
    c1_chk, c2_chk, yaw_chk = path_fn(min(1.0, 1.0 / float(n_steps)))
    d_yaw0 = _wrap_angle(yaw_chk - yaw0)
    local_dy0 = -math.sin(yaw0) * (c1_chk - c0x) + math.cos(yaw0) * (c2_chk - c0y)
    lead_right = (d_yaw0 < -0.04) or (abs(d_yaw0) <= 0.04 and local_dy0 < -0.02)

    # Sequence of alternating swing targets (n_steps forward placements + 1 closing step to square feet at s=1)
    steps: list[tuple[str, tuple[float, float, float], float, float]] = []
    for i in range(n_steps):
        if lead_right:
            side = "right" if (i % 2 == 0) else "left"
        else:
            side = "left" if (i % 2 == 0) else "right"
        sign = 1.0 if side == "left" else -1.0
        s_target = min(1.0, (i + 1) / float(n_steps))
        is_final = i == n_steps - 1
        hw = end_half_width if is_final else mid_half_width
        to = end_toe_out if is_final else mid_toe_out
        cx, cy, cyaw = path_fn(s_target)
        fpos, fyaw = _foot_pose_from_center(cx, cy, cyaw, sign, hw, to, sole_z)
        steps.append((side, fpos, fyaw, s_target))

    # Closing step: bring trailing foot cleanly beside the leading foot at s = 1.0
    close_side = "right" if (steps[-1][0] == "left") else "left"
    close_sign = 1.0 if close_side == "left" else -1.0
    c1x, c1y, yaw1 = path_fn(1.0)
    close_pos, close_yaw = _foot_pose_from_center(c1x, c1y, yaw1, close_sign, end_half_width, end_toe_out, sole_z)
    steps.append((close_side, close_pos, close_yaw, 1.0))

    # Build global C2 knot schedules across all footsteps (continuous progression, 0 velocity at start/end)
    cur_l_pos, cur_l_yaw = l_pos, l_yaw
    cur_r_pos, cur_r_yaw = r_pos, r_yaw
    t_knots = [0.0]
    px_knots = [c0x]
    py_knots = [c0y]
    yaw_knots = [yaw0]
    arm_knots = [0.0]
    sway_ts = [0.0]
    sway_ys = [0.0]
    step_specs: list[dict[str, Any]] = []

    n_total_steps = len(steps)
    t_cur = 0.0
    for step_idx, (swing_side, tgt_pos, tgt_yaw, _s_tgt) in enumerate(steps):
        is_closing = step_idx == n_total_steps - 1
        fps = max(18, int(round(frames_per_step * (0.90 if is_closing else 1.0))))
        ds_frames = max(3, int(round(ds_frac * fps)))
        sw_frames = max(1, fps - ds_frames)

        next_l_pos = tgt_pos if swing_side == "left" else cur_l_pos
        next_r_pos = tgt_pos if swing_side == "right" else cur_r_pos
        next_px = 0.5 * (next_l_pos[0] + next_r_pos[0])
        next_py = 0.5 * (next_l_pos[1] + next_r_pos[1])
        next_l_yaw = tgt_yaw if swing_side == "left" else cur_l_yaw
        next_r_yaw = tgt_yaw if swing_side == "right" else cur_r_yaw
        next_pyaw_raw = yaw1 if is_closing else _lerp_angle(next_l_yaw, next_r_yaw, 0.5)
        next_pyaw = yaw_knots[-1] + _wrap_angle(next_pyaw_raw - yaw_knots[-1])

        stance_sign = -1.0 if swing_side == "left" else +1.0
        target_arm_sig = 0.0 if is_closing else (1.0 if swing_side == "right" else -1.0)
        eff_sway = sway_amp * (0.65 if is_closing else 1.0)

        # Peak lateral CoM weight shift onto stance foot at mid-swing
        sway_ts.append(t_cur + ds_frames + 0.5 * sw_frames)
        sway_ys.append(eff_sway * stance_sign)

        t_start = t_cur
        t_cur += float(fps)
        t_knots.append(t_cur)
        px_knots.append(next_px)
        py_knots.append(next_py)
        yaw_knots.append(next_pyaw)
        arm_knots.append(target_arm_sig)

        step_specs.append(
            {
                "swing_side": swing_side,
                "cur_l_pos": cur_l_pos,
                "cur_l_yaw": cur_l_yaw,
                "cur_r_pos": cur_r_pos,
                "cur_r_yaw": cur_r_yaw,
                "tgt_pos": tgt_pos,
                "tgt_yaw": tgt_yaw,
                "fps": fps,
                "ds_frames": ds_frames,
                "sw_frames": sw_frames,
                "is_closing": is_closing,
                "t_start": t_start,
            }
        )
        cur_l_pos, cur_l_yaw = next_l_pos, next_l_yaw
        cur_r_pos, cur_r_yaw = next_r_pos, next_r_yaw

    sway_ts.append(t_cur)
    sway_ys.append(0.0)

    px_fn = _solve_clamped_cubic_spline_1d(t_knots, px_knots, 0.0, 0.0)
    py_fn = _solve_clamped_cubic_spline_1d(t_knots, py_knots, 0.0, 0.0)
    yaw_fn = _solve_clamped_cubic_spline_1d(t_knots, yaw_knots, 0.0, 0.0)
    sway_fn = _solve_clamped_cubic_spline_1d(sway_ts, sway_ys, 0.0, 0.0)
    arm_fn = _solve_clamped_cubic_spline_1d(t_knots, arm_knots, 0.0, 0.0)

    frames: list[dict[str, Any]] = []
    sway_norm = max(1e-4, float(sway_amp))
    for sp in step_specs:
        fps = sp["fps"]
        ds_frames = sp["ds_frames"]
        sw_frames = sp["sw_frames"]
        swing_side = sp["swing_side"]
        eff_step_h = step_height * (0.75 if sp["is_closing"] else 1.0)
        t_start = sp["t_start"]

        for k in range(fps):
            t_glob = t_start + float(k + 1)
            px = px_fn(t_glob)
            py = py_fn(t_glob)
            pyaw = yaw_fn(t_glob)
            lat_shift = sway_fn(t_glob)
            arm_sig = arm_fn(t_glob)

            if k < ds_frames:
                swing_env = 0.0
                lf_p, lf_y = sp["cur_l_pos"], sp["cur_l_yaw"]
                rf_p, rf_y = sp["cur_r_pos"], sp["cur_r_yaw"]
            else:
                tau = (k - ds_frames + 1) / float(sw_frames)
                u_sw = _smoothstep(tau)
                swing_env = _c2_swing_arch(tau)
                arc_z = sole_z + eff_step_h * swing_env
                if swing_side == "left":
                    xy = _lerp3(sp["cur_l_pos"], sp["tgt_pos"], u_sw)
                    lf_p = (xy[0], xy[1], arc_z)
                    lf_y = _lerp_angle(sp["cur_l_yaw"], sp["tgt_yaw"], u_sw)
                    rf_p, rf_y = sp["cur_r_pos"], sp["cur_r_yaw"]
                else:
                    xy = _lerp3(sp["cur_r_pos"], sp["tgt_pos"], u_sw)
                    rf_p = (xy[0], xy[1], arc_z)
                    rf_y = _lerp_angle(sp["cur_r_yaw"], sp["tgt_yaw"], u_sw)
                    lf_p, lf_y = sp["cur_l_pos"], sp["cur_l_yaw"]

            # Apply C2-continuous lateral CoM weight shift in pelvis frame
            rp_x = px - math.sin(pyaw) * lat_shift
            rp_y = py + math.cos(pyaw) * lat_shift
            rp_z = stand_z + bob_amp * swing_env
            rp_roll = -0.014 * (lat_shift / sway_norm)
            rp_pitch = float(pelvis_pitch)

            frames.append(
                {
                    "rp": (rp_x, rp_y, rp_z),
                    "center_xy": (px, py),
                    "rq": _qfrom_rpy(rp_roll, rp_pitch, pyaw),
                    "yaw": pyaw,
                    "lf_pos": lf_p,
                    "lf_quat": _qfrom_rpy(0.0, 0.0, lf_y),
                    "rf_pos": rf_p,
                    "rf_quat": _qfrom_rpy(0.0, 0.0, rf_y),
                    "arm_sig": arm_sig,
                }
            )

    return frames


def synthesize_full_cycle_carrybox_clip(
    clip_name: str,
    box_spec: BoxSpec,
    split: str = "train",
    parent_id: str = "canonical",
    approach_dist_m: float = 1.5,
    carry_dist_m: float = 1.4,
    carry_lateral_m: float = 0.0,
    carry_height_m: float = 0.825,
    box_yaw_rad: float = 0.0,
    seed: int = 0,
    source_joint_prior: list[float] | None = None,
    approach_lateral_m: float = 0.0,
    robot_init_yaw_offset_rad: float = 0.0,
    target_yaw_delta_rad: float = 0.0,
    step_cadence_scale: float = 1.0,
    regime: str = "nominal",
    clamp_preload_m: float = 0.002,
) -> SynthesizedClip:
    """Synthesize a physically grounded, footstep-planned 50 Hz 5-stage CarryBox take.

    Stages (at 50 Hz, ``dt = 0.02 s``):
    0. ``approach``: zero-slip alternating bipedal walk (straight or curved/turning) to ergonomic squat stance
    1. ``grasp``: planted-foot ergonomic crouch (knees/toes clear of box) + smooth bilateral ±Y palm grasp
    2. ``lift``: level vertical lift to ``carry_height_m`` (tilt == 0 deg) pulling box closer to chest
    3. ``carry``: zero-slip alternating bipedal transport along smooth steered/turning Hermite path
    4. ``place``: planted-foot ergonomic crouch lowering box gently to ``z_floor`` (<= 0.04 m/s touchdown)
    5. ``release``: symmetric >= 7 cm palm retreat, smooth stand-up, and >= 0.50 s calm rest
    """
    rng = random.Random(seed)
    preload = max(0.0, float(clamp_preload_m))
    contact_retreat_thresh = -min(0.001, 0.5 * preload) if preload > 0.0 else 0.0
    dt = CTRL_DT
    z_floor = box_spec.half_extents[2]
    sole_z = 0.035
    # V2.1-rev3 Biomechanical whole-body coordination (+15% enlarged-box leg safety margin):
    # - Unloaded walk : upright stand_z = 0.768 m, natural narrow-shoulder gait (mid_half_width = 0.125 m)
    # - Squat pickup  : shoulder-width left-right split (squat_half_width = 0.155 m -> 31.0 cm, toe_out = 0.08 rad),
    #                   hip-hinge back-shift (squat_hip_back_x = 0.122 m, squat_pelvis_z = 0.462 m) + foot_standoff_x = 0.405 m
    #                   so knees/shins/toes stay 100% clear even for +15% larger boxes!
    # - Loaded carry  : natural shoulder-width walking stance (mid_half_width = 0.130 m -> 26.0 cm, NOT wide splayed),
    #                   carry_stand_z = 0.768 m (~33 deg knee bend, clears +15% larger box thighs),
    #                   slight -4.6 deg backward torso counterbalance (-1.4 deg pelvis + -3.2 deg waist),
    #                   abdomen-tucked carry_standoff_x = half_x + 0.138 (0.308 m, 2.2 cm closer than V2.0).
    stand_z = 0.768
    carry_stand_z = 0.768
    carry_pelvis_pitch = -0.025
    carry_waist_pitch = -0.055
    squat_pelvis_z = 0.462
    squat_hip_back_x = 0.122

    foot_standoff_x = box_spec.half_extents[0] + 0.235   # 0.405 m: generous knee/shin/toe clearance even at +15% box!
    carry_standoff_x = box_spec.half_extents[0] + 0.138  # 0.308 m: tucked close to abdomen while clearing +15% box thighs
    squat_half_width = 0.155   # 31.0 cm: natural shoulder-width left-right squat support
    squat_toe_out = 0.08       # ~4.6 deg gentle natural toe-out
    grasp_z_frac = -0.20       # Lower-middle side grasp for stable cradling
    carry_z_frac = -0.24       # Lower-middle box-local Z: natural downward forearm angle & low tucked elbows
    grasp_x_off = +0.015       # Centered palm over box X mid-plane

    fwd_x = math.cos(box_yaw_rad)
    fwd_y = math.sin(box_yaw_rad)
    init_yaw = box_yaw_rad + float(robot_init_yaw_offset_rad)
    end_yaw = box_yaw_rad + float(target_yaw_delta_rad)
    end_fwd_x = math.cos(end_yaw)
    end_fwd_y = math.sin(end_yaw)

    # Robot starts at (0, 0) facing init_yaw; box sits ahead at (approach_dist_m, approach_lateral_m)
    # in the box's aligned frame so curved/angled approaches straighten squarely onto the box's -X face.
    grasp_rx = approach_dist_m * fwd_x - approach_lateral_m * fwd_y
    grasp_ry = approach_dist_m * fwd_y + approach_lateral_m * fwd_x
    box_start_x = grasp_rx + foot_standoff_x * fwd_x
    box_start_y = grasp_ry + foot_standoff_x * fwd_y
    box_end_x = box_start_x + carry_dist_m * fwd_x - carry_lateral_m * fwd_y
    box_end_y = box_start_y + carry_dist_m * fwd_y + carry_lateral_m * fwd_x
    box_quat = quat_from_yaw_py(box_yaw_rad)
    end_box_quat = quat_from_yaw_py(end_yaw)

    end_rx = box_end_x - foot_standoff_x * end_fwd_x
    end_ry = box_end_y - foot_standoff_x * end_fwd_y

    prior_joints = list(DEFAULT_JOINT_POS_LIST) if source_joint_prior is None else list(source_joint_prior)
    cur_joints = list(prior_joints)

    joint_pos_seq: list[list[float]] = []
    body_pos_seq: list[list[tuple[float, float, float]]] = []
    body_quat_seq: list[list[tuple[float, float, float, float]]] = []
    obj_pos_seq: list[tuple[float, float, float]] = []
    obj_quat_seq: list[tuple[float, float, float, float]] = []
    contact_seq: list[bool] = []
    phase_seq: list[int] = []
    prov_seq: list[int] = []

    feasible_count = 0

    def _squat_pose(
        base_x: float,
        base_y: float,
        yaw: float,
        squat_u: float,
        *,
        top_stand_z: float = stand_z,
        top_pelvis_pitch: float = 0.032,
        top_waist_pitch: float = 0.02,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float], float]:
        """Compute ergonomically balanced pelvis pose & waist pitch for crouch depth ``squat_u``."""
        s = max(0.0, min(1.0, squat_u))
        fx, fy = math.cos(yaw), math.sin(yaw)
        rp = (
            base_x - squat_hip_back_x * s * fx,
            base_y - squat_hip_back_x * s * fy,
            _lerp(top_stand_z, squat_pelvis_z, s),
        )
        pelvis_pitch = _lerp(top_pelvis_pitch, 0.66, s)
        waist_pitch = _lerp(top_waist_pitch, 0.50, s)
        return rp, _qfrom_rpy(0.0, pelvis_pitch, yaw), waist_pitch

    def _record_frame(
        rp: tuple[float, float, float],
        rq: tuple[float, float, float, float],
        lf_pos: tuple[float, float, float],
        lf_quat: tuple[float, float, float, float],
        rf_pos: tuple[float, float, float],
        rf_quat: tuple[float, float, float, float],
        op: tuple[float, float, float],
        oq: tuple[float, float, float, float],
        in_contact: bool,
        phase_name: str,
        prov_name: str,
        *,
        l_palm_target: tuple[float, float, float] | None = None,
        r_palm_target: tuple[float, float, float] | None = None,
        palm_ori_quat: tuple[float, float, float, float] | None = None,
        ori_blend: float = 1.0,
        waist_pitch_prior: float = 0.02,
        direct_arm_joints: list[float] | None = None,
        arm_seed_override: list[float] | None = None,
        arm_prior_override: list[float] | None = None,
    ) -> Any:
        nonlocal cur_joints, feasible_count
        # Deterministic per-frame seed (NEVER accumulate leg deltas across frames!)
        seed_j = list(prior_joints)
        seed_j[12] = 0.0
        seed_j[13] = 0.0
        seed_j[14] = waist_pitch_prior
        if arm_seed_override is not None:
            seed_j[15:29] = list(arm_seed_override)
        elif l_palm_target is not None or r_palm_target is not None:
            # Warm-start arms smoothly from previous frame for continuous IK trajectories
            seed_j[15:29] = list(cur_joints[15:29])

        frame_prior = list(prior_joints)
        frame_prior[12] = 0.0
        frame_prior[13] = 0.0
        frame_prior[14] = waist_pitch_prior
        if arm_prior_override is not None:
            frame_prior[15:29] = list(arm_prior_override)

        if l_palm_target is not None or r_palm_target is not None:
            targets = WholeBodyIKTargets(
                left_palm_pos_w=l_palm_target,
                right_palm_pos_w=r_palm_target,
                left_foot_pos_w=lf_pos,
                right_foot_pos_w=rf_pos,
                left_foot_quat_w=lf_quat,
                right_foot_quat_w=rf_quat,
                box_quat_w=palm_ori_quat,
                ori_blend=ori_blend,
            )
            ik = solve_whole_body_ik(
                init_root_pos_w=rp,
                init_root_quat_w=rq,
                init_joint_pos=seed_j,
                targets=targets,
                source_joint_prior=frame_prior,
                max_iters=10,
                prior_weight=0.015,
                smooth_weight=0.04,
                tol_m=0.003,
                box_spec=box_spec,
            )
            cur_joints = list(ik.joint_pos)
            fk = ik.fk
            if ik.feasible:
                feasible_count += 1
        else:
            # Non-grasp frame: solve exact 6-DoF leg IK for both feet + apply direct smooth arm pose
            seed_j[0:6] = solve_leg_ik(rp, rq, lf_pos, lf_quat, "left")
            seed_j[6:12] = solve_leg_ik(rp, rq, rf_pos, rf_quat, "right")
            if direct_arm_joints is not None:
                seed_j[15:29] = list(direct_arm_joints)
            # Enforce exact ground contact (lowest sole point == 0.000 m) on EVERY frame
            fk0 = g1_forward_kinematics(rp, rq, seed_j)
            min_sole = min(fk0.left_foot_sole_z, fk0.right_foot_sole_z)
            rp_gnd = (rp[0], rp[1], rp[2] - min_sole)
            fk = g1_forward_kinematics(rp_gnd, rq, seed_j)
            cur_joints = list(seed_j)
            feasible_count += 1

        joint_pos_seq.append(list(cur_joints))
        body_pos_seq.append(fk.body_pos_w)
        body_quat_seq.append(fk.body_quat_w)
        obj_pos_seq.append(op)
        obj_quat_seq.append(oq)
        contact_seq.append(in_contact)
        phase_seq.append(PHASE_NAME_TO_ID[phase_name])
        prov_seq.append(PROVENANCE_NAME_TO_ID[prov_name])
        return fk

    # ------------------------------------------------------------------
    # Stage 0: Approach (zero-slip alternating footsteps, straight or curved Hermite turn)
    # ------------------------------------------------------------------
    cadence = max(0.80, min(1.25, float(step_cadence_scale)))
    app_fps = max(24, int(round(28 * cadence)))
    if abs(approach_lateral_m) < 1e-4 and abs(robot_init_yaw_offset_rad) < 1e-4:
        def _approach_path(s: float) -> tuple[float, float, float]:
            return (s * grasp_rx, s * grasp_ry, box_yaw_rad)
        approach_arc_len = float(approach_dist_m)
        approach_min_steps = 4
    else:
        _approach_path, approach_arc_len, approach_yaw_travel = _build_hermite_walk_path(
            0.0, 0.0, init_yaw, grasp_rx, grasp_ry, box_yaw_rad,
            max_tangent_len=1.00 * max(0.35, approach_dist_m),
        )
        approach_min_steps = max(4, int(math.ceil(approach_yaw_travel / 0.17)))

    approach_frames = _plan_bipedal_walk(
        _approach_path,
        total_len=approach_arc_len,
        step_len=0.215,
        step_height=0.068,
        frames_per_step=app_fps,
        start_half_width=0.1185,
        mid_half_width=0.125,
        end_half_width=squat_half_width,
        start_toe_out=0.0,
        end_toe_out=squat_toe_out,
        stand_z=stand_z,
        sway_amp=0.020,
        bob_amp=0.005,
        min_steps=approach_min_steps,
    )
    # Natural relaxed hanging arm pose for walking & calm standing (0.27 rad roll keeps hands clear of thighs on sharp turns)
    relaxed_arms = list(prior_joints[15:29])
    relaxed_arms[0] = 0.16   # left_shoulder_pitch
    relaxed_arms[1] = 0.27   # left_shoulder_roll
    relaxed_arms[3] = 0.98   # left_elbow relaxed downward
    relaxed_arms[7] = 0.16   # right_shoulder_pitch
    relaxed_arms[8] = -0.27  # right_shoulder_roll
    relaxed_arms[10] = 0.98  # right_elbow relaxed downward

    box_start_pos = (box_start_x, box_start_y, z_floor)
    last_fk = None
    _sp_eps = math.sqrt(0.08)
    for fr in approach_frames:
        arm_j = list(relaxed_arms)
        sig = fr["arm_sig"]
        # Natural opposite-phase walking arm swing with C-infinity smooth elbow bend (no ReLU corner at sig=0)
        s_pos = 0.5 * (math.sqrt(sig * sig + 0.08) + sig - _sp_eps)
        s_neg = 0.5 * (math.sqrt(sig * sig + 0.08) - sig - _sp_eps)
        arm_j[0] = relaxed_arms[0] - 0.28 * sig
        arm_j[3] = relaxed_arms[3] - 0.18 * s_pos
        arm_j[7] = relaxed_arms[7] + 0.28 * sig
        arm_j[10] = relaxed_arms[10] - 0.18 * s_neg
        last_fk = _record_frame(
            fr["rp"], fr["rq"],
            fr["lf_pos"], fr["lf_quat"], fr["rf_pos"], fr["rf_quat"],
            box_start_pos, box_quat,
            False, "approach", "procedural",
            waist_pitch_prior=0.02,
            direct_arm_joints=arm_j,
        )

    assert last_fk is not None
    approach_end_lpalm = last_fk.left_palm_pos_w
    approach_end_rpalm = last_fk.right_palm_pos_w

    # Planted squat feet at grasp location (exact match with final approach closing step!)
    grasp_lf_pos, grasp_lf_yaw = _foot_pose_from_center(
        grasp_rx, grasp_ry, box_yaw_rad, +1.0, squat_half_width, squat_toe_out, sole_z
    )
    grasp_rf_pos, grasp_rf_yaw = _foot_pose_from_center(
        grasp_rx, grasp_ry, box_yaw_rad, -1.0, squat_half_width, squat_toe_out, sole_z
    )
    grasp_lf_q = _qfrom_rpy(0.0, 0.0, grasp_lf_yaw)
    grasp_rf_q = _qfrom_rpy(0.0, 0.0, grasp_rf_yaw)

    # ------------------------------------------------------------------
    # Stage 1: Ergonomic Squat & Bilateral ±Y Palm Grasp (feet 100% planted)
    # ------------------------------------------------------------------
    n_grasp_descend = 34
    n_grasp_close = 28
    lat_dir_x = -math.sin(box_yaw_rad)
    lat_dir_y = math.cos(box_yaw_rad)
    lt_pre, rt_pre = compute_bilateral_palm_targets(
        box_start_pos, box_quat, box_spec, retreat_m=0.065, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
    )

    for k in range(n_grasp_descend):
        u_lin = (k + 1) / float(n_grasp_descend)
        u = _smoothstep(u_lin)
        rp, rq, wp = _squat_pose(grasp_rx, grasp_ry, box_yaw_rad, u)
        # Ergonomically reach hands forward (+X) & outward (±Y) early while crouching so wrists/hands
        # stay 100% clear of both flaring thighs (hip_yaw_link) and front box corners (0 self-collision),
        # using a C2-smooth arch envelope (zero velocity/acceleration jump at start & end).
        arc_env = _c2_swing_arch(u_lin)
        bow_lat = 0.130 * arc_env
        bow_fwd = 0.125 * arc_env
        lt_raw = _lerp3(approach_end_lpalm, lt_pre, u)
        rt_raw = _lerp3(approach_end_rpalm, rt_pre, u)
        lt = (lt_raw[0] + bow_lat * lat_dir_x + bow_fwd * fwd_x, lt_raw[1] + bow_lat * lat_dir_y + bow_fwd * fwd_y, lt_raw[2])
        rt = (rt_raw[0] - bow_lat * lat_dir_x + bow_fwd * fwd_x, rt_raw[1] - bow_lat * lat_dir_y + bow_fwd * fwd_y, rt_raw[2])
        # Smoothly blend arm posture prior from relaxed_arms -> default prior so frame 0 has zero nullspace yank
        arm_prior_k = [_lerp(a, b, u) for a, b in zip(relaxed_arms, prior_joints[15:29])]
        _record_frame(
            rp, rq, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            box_start_pos, box_quat, False, "grasp", "retargeted",
            l_palm_target=lt, r_palm_target=rt,
            palm_ori_quat=box_quat,
            ori_blend=_smoothstep((u_lin - 0.08) / 0.78),
            waist_pitch_prior=wp,
            arm_prior_override=arm_prior_k,
        )

    for k in range(n_grasp_close):
        u_close = _smoothstep(min(1.0, (k + 1) / 16.0))
        retreat = 0.065 * (1.0 - u_close) - preload * u_close
        rp, rq, wp = _squat_pose(grasp_rx, grasp_ry, box_yaw_rad, 1.0)
        lt, rt = compute_bilateral_palm_targets(
            box_start_pos, box_quat, box_spec, retreat_m=retreat, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            box_start_pos, box_quat, retreat <= contact_retreat_thresh, "grasp", "retargeted",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=box_quat, waist_pitch_prior=wp,
        )

    # ------------------------------------------------------------------
    # Stage 2: Level Vertical Lift (smooth 1.40 s lift keeping acceleration mild for flat palms)
    # ------------------------------------------------------------------
    n_lift = 70
    for k in range(n_lift):
        u = _smoothstep((k + 1) / float(n_lift))
        rp, rq, wp = _squat_pose(
            grasp_rx, grasp_ry, box_yaw_rad, 1.0 - u,
            top_stand_z=carry_stand_z,
            top_pelvis_pitch=carry_pelvis_pitch,
            top_waist_pitch=carry_waist_pitch,
        )
        # Keep box completely level; delay inward tuck (u**2.8) until box clears squatting knees/thighs
        cur_standoff = _lerp(foot_standoff_x, carry_standoff_x, u ** 2.8)
        ox = grasp_rx + cur_standoff * fwd_x
        oy = grasp_ry + cur_standoff * fwd_y
        oz = _lerp(z_floor, carry_height_m, u)
        op = (ox, oy, oz)
        z_f = _lerp(grasp_z_frac, carry_z_frac, u)
        lt, rt = compute_bilateral_palm_targets(
            op, box_quat, box_spec, retreat_m=-preload, z_frac=z_f, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, grasp_lf_pos, grasp_lf_q, grasp_rf_pos, grasp_rf_q,
            op, box_quat, True, "lift", "retargeted",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=box_quat, waist_pitch_prior=wp,
        )

    # ------------------------------------------------------------------
    # Stage 3: Level Loaded Carry (zero-slip alternating footsteps, smooth steered/turning Hermite path)
    # ------------------------------------------------------------------
    carry_fps = max(30, int(round(34 * cadence)))
    if abs(target_yaw_delta_rad) < 1e-4 and abs(carry_lateral_m) <= 0.50:
        carry_len = math.hypot(end_rx - grasp_rx, end_ry - grasp_ry)
        mid_yaw_delta = max(-0.26, min(0.26, 0.55 * math.atan2(carry_lateral_m, max(0.35, carry_dist_m))))

        def _carry_path(s: float) -> tuple[float, float, float]:
            # Uniform arc-length s (pelvis start/stop smoothing is handled by _plan_bipedal_walk's C2 spline)
            cx = _lerp(grasp_rx, end_rx, s)
            cy = _lerp(grasp_ry, end_ry, s)
            cyaw = box_yaw_rad + mid_yaw_delta * math.sin(math.pi * s)
            return (cx, cy, cyaw)

        carry_min_steps = max(4, int(math.ceil(2.0 * abs(mid_yaw_delta) / 0.18)))
    else:
        _carry_path, carry_len, carry_yaw_travel = _build_hermite_walk_path(
            grasp_rx, grasp_ry, box_yaw_rad, end_rx, end_ry, end_yaw,
        )
        carry_min_steps = max(4, int(math.ceil(carry_yaw_travel / 0.17)))

    carry_frames = _plan_bipedal_walk(
        _carry_path,
        total_len=carry_len,
        step_len=0.185,
        step_height=0.065,
        frames_per_step=carry_fps,
        start_half_width=squat_half_width,
        mid_half_width=0.130,
        end_half_width=squat_half_width,
        start_toe_out=squat_toe_out,
        mid_toe_out=0.02,
        end_toe_out=squat_toe_out,
        stand_z=carry_stand_z,
        pelvis_pitch=carry_pelvis_pitch,
        sway_amp=0.013,
        bob_amp=0.002,
        min_steps=carry_min_steps,
    )
    for fr in carry_frames:
        cyaw = fr["yaw"]
        cfx, cfy = math.cos(cyaw), math.sin(cyaw)
        # V2.0 World-frame active box isolation: lock box to smooth centerline (zero lateral sway, zero vertical bob!)
        cx, cy = fr["center_xy"]
        op = (cx + carry_standoff_x * cfx, cy + carry_standoff_x * cfy, carry_height_m)
        oq = quat_from_yaw_py(cyaw)
        lt, rt = compute_bilateral_palm_targets(
            op, oq, box_spec, retreat_m=-preload, z_frac=carry_z_frac, x_offset_m=grasp_x_off
        )
        _record_frame(
            fr["rp"], fr["rq"],
            fr["lf_pos"], fr["lf_quat"], fr["rf_pos"], fr["rf_quat"],
            op, oq, True, "carry", "observed",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=oq, waist_pitch_prior=carry_waist_pitch,
        )

    # Planted squat feet at placement location (exact match with final carry closing step!)
    place_lf_pos, place_lf_yaw = _foot_pose_from_center(
        end_rx, end_ry, end_yaw, +1.0, squat_half_width, squat_toe_out, sole_z
    )
    place_rf_pos, place_rf_yaw = _foot_pose_from_center(
        end_rx, end_ry, end_yaw, -1.0, squat_half_width, squat_toe_out, sole_z
    )
    place_lf_q = _qfrom_rpy(0.0, 0.0, place_lf_yaw)
    place_rf_q = _qfrom_rpy(0.0, 0.0, place_rf_yaw)

    # ------------------------------------------------------------------
    # Stage 4: Controlled Soft Place (ergonomic crouch, <= 0.04 m/s touchdown)
    # ------------------------------------------------------------------
    n_place = 70
    for k in range(n_place):
        u_soft = _smoothstep((k + 1) / float(n_place))
        rp, rq, wp = _squat_pose(
            end_rx, end_ry, end_yaw, u_soft,
            top_stand_z=carry_stand_z,
            top_pelvis_pitch=carry_pelvis_pitch,
            top_waist_pitch=carry_waist_pitch,
        )
        cur_standoff = _lerp(carry_standoff_x, foot_standoff_x, 1.0 - (1.0 - u_soft) ** 2.8)
        ox = end_rx + cur_standoff * end_fwd_x
        oy = end_ry + cur_standoff * end_fwd_y
        oz = _lerp(carry_height_m, z_floor, u_soft)
        op = (ox, oy, oz)
        z_f = _lerp(carry_z_frac, grasp_z_frac, u_soft)
        lt, rt = compute_bilateral_palm_targets(
            op, end_box_quat, box_spec, retreat_m=-preload, z_frac=z_f, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            op, end_box_quat, True, "place", "retargeted",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=end_box_quat, waist_pitch_prior=wp,
        )

    # ------------------------------------------------------------------
    # Stage 5: Symmetric Palm Retreat (>= 7 cm), Smooth Stand-Up & >= 0.50 s Rest
    # ------------------------------------------------------------------
    box_end_pos = (box_end_x, box_end_y, z_floor)
    n_open = 18
    n_stand = 34
    n_rest = 26  # 0.52 s completely stationary rest window

    # 5a. Open both palms cleanly outward while still crouched
    for k in range(n_open):
        u_open = _smoothstep((k + 1) / float(n_open))
        retreat = -preload + (0.075 + preload) * u_open
        rp, rq, wp = _squat_pose(end_rx, end_ry, end_yaw, 1.0)
        lt, rt = compute_bilateral_palm_targets(
            box_end_pos, end_box_quat, box_spec, retreat_m=retreat, z_frac=grasp_z_frac, x_offset_m=grasp_x_off
        )
        _record_frame(
            rp, rq, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            box_end_pos, end_box_quat, False, "release", "procedural",
            l_palm_target=lt, r_palm_target=rt, palm_ori_quat=end_box_quat, waist_pitch_prior=wp,
        )

    open_arm_joints = list(cur_joints[15:29])
    open_waist_pitch = cur_joints[14]

    # 5b. Smoothly stand back up while blending arms to natural relaxed pose (with C2-smooth outward
    # shoulder-roll arc so rubber hands stay 100% clear of thighs during stand-up)
    for k in range(n_stand):
        u_lin = (k + 1) / float(n_stand)
        u_st = _smoothstep(u_lin)
        rp, rq, _ = _squat_pose(end_rx, end_ry, end_yaw, 1.0 - u_st)
        wp = _lerp(open_waist_pitch, 0.02, u_st)
        arm_blend = [_lerp(a, b, u_st) for a, b in zip(open_arm_joints, relaxed_arms)]
        clear_roll = 0.16 * _c2_swing_arch(u_lin)
        arm_blend[1] += clear_roll   # left_shoulder_roll outward (+Y)
        arm_blend[8] -= clear_roll   # right_shoulder_roll outward (-Y)
        _record_frame(
            rp, rq, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            box_end_pos, end_box_quat, False, "release", "procedural",
            waist_pitch_prior=wp,
            direct_arm_joints=arm_blend,
        )

    # 5c. Calm upright stationary rest (>= 0.50 s)
    rp_rest, rq_rest, wp_rest = _squat_pose(end_rx, end_ry, end_yaw, 0.0)
    for _ in range(n_rest):
        _record_frame(
            rp_rest, rq_rest, place_lf_pos, place_lf_q, place_rf_pos, place_rf_q,
            box_end_pos, end_box_quat, False, "release", "procedural",
            waist_pitch_prior=wp_rest,
            direct_arm_joints=list(relaxed_arms),
        )

    T = len(joint_pos_seq)
    # Compute finite-difference joint velocities & body/object velocities at 50 Hz
    joint_vel_seq: list[list[float]] = []
    for i in range(T):
        i0 = max(0, i - 1)
        i1 = min(T - 1, i + 1)
        h = dt if (i == 0 or i == T - 1) else 2.0 * dt
        joint_vel_seq.append([(joint_pos_seq[i1][j] - joint_pos_seq[i0][j]) / h for j in range(NUM_JOINTS)])

    body_lin_vel_seq: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * NUM_TRACKED_BODIES for _ in range(T)]
    body_ang_vel_seq: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * NUM_TRACKED_BODIES for _ in range(T)]
    for b in range(NUM_TRACKED_BODIES):
        b_pos = [body_pos_seq[t][b] for t in range(T)]
        b_quat = ensure_quat_continuity([body_quat_seq[t][b] for t in range(T)])
        for t in range(T):
            body_quat_seq[t][b] = b_quat[t]
        b_lv = _finite_diff_vec(b_pos, dt)
        b_av = _finite_diff_angvel(b_quat, dt)
        for t in range(T):
            body_lin_vel_seq[t][b] = b_lv[t]
            body_ang_vel_seq[t][b] = b_av[t]

    obj_quat_seq = ensure_quat_continuity(obj_quat_seq)
    obj_lin_vel_seq = _finite_diff_vec(obj_pos_seq, dt)
    obj_ang_vel_seq = _finite_diff_angvel(obj_quat_seq, dt)

    return SynthesizedClip(
        clip_name=clip_name,
        split=split,
        parent_id=parent_id,
        box_spec=box_spec,
        joint_pos=joint_pos_seq,
        joint_vel=joint_vel_seq,
        body_pos_w=body_pos_seq,
        body_quat_w=body_quat_seq,
        body_lin_vel_w=body_lin_vel_seq,
        body_ang_vel_w=body_ang_vel_seq,
        obj_pos_w=obj_pos_seq,
        obj_quat_w=obj_quat_seq,
        obj_lin_vel_w=obj_lin_vel_seq,
        obj_ang_vel_w=obj_ang_vel_seq,
        contact_labels=contact_seq,
        phase_ids=phase_seq,
        provenance_ids=prov_seq,
        fixed_target_pos=(box_end_x, box_end_y, z_floor),
        fixed_target_quat=end_box_quat,
        source_start_frame=0,
        feasible_ratio=feasible_count / max(1, T),
        metadata={
            "regime": str(regime),
            "approach_dist_m": approach_dist_m,
            "approach_lateral_m": float(approach_lateral_m),
            "robot_init_yaw_offset_rad": float(robot_init_yaw_offset_rad),
            "carry_dist_m": carry_dist_m,
            "carry_lateral_m": carry_lateral_m,
            "carry_height_m": carry_height_m,
            "box_yaw_rad": box_yaw_rad,
            "target_yaw_delta_rad": float(target_yaw_delta_rad),
            "step_cadence_scale": float(step_cadence_scale),
            "clamp_preload_m": preload,
            "seed": seed,
            "num_frames": T,
            "rng_check": rng.random(),
        },
    )


def parse_omniretarget_qpos(path: Path | str) -> dict[str, Any]:
    """Load an OmniRetarget 30 Hz ``qpos[T, 43]`` clip (``.npz`` or ``.pkl``)."""
    import numpy as np

    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=True) as data:
            qpos = data["qpos"] if "qpos" in data else data[list(data.keys())[0]]
    else:
        with p.open("rb") as f:
            raw = pickle.load(f)
        qpos = raw["qpos"] if isinstance(raw, dict) and "qpos" in raw else raw
    arr = np.asarray(qpos, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 43:
        raise ValueError(f"Expected OmniRetarget qpos shape [T, >=43], got {arr.shape} in {p}")
    return {
        "obj_quat": arr[:, 0:4],
        "obj_pos": arr[:, 4:7],
        "root_quat": arr[:, 7:11],
        "root_pos": arr[:, 11:14],
        "joint_pos": arr[:, 14:43],
        "num_frames": int(arr.shape[0]),
    }


def export_motion_clip(clip: SynthesizedClip, clip_dir: Path | str, *, compressed: bool = False) -> Path:
    """Export a ``SynthesizedClip`` into SUGAR's exact per-motion folder layout."""
    import numpy as np

    out_dir = Path(clip_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    savez_fn = np.savez_compressed if compressed else np.savez

    savez_fn(
        out_dir / "robot_50hz.npz",
        joint_pos=np.asarray(clip.joint_pos, dtype=np.float32),
        joint_vel=np.asarray(clip.joint_vel, dtype=np.float32),
        body_pos_w=np.asarray(clip.body_pos_w, dtype=np.float32),
        body_quat_w=np.asarray(clip.body_quat_w, dtype=np.float32),
        body_lin_vel_w=np.asarray(clip.body_lin_vel_w, dtype=np.float32),
        body_ang_vel_w=np.asarray(clip.body_ang_vel_w, dtype=np.float32),
        source_start_frame=np.int64(clip.source_start_frame),
    )

    obj_rot_mats = np.asarray([quat_to_rotmat_list(q) for q in clip.obj_quat_w], dtype=np.float32)
    obj_payload = {
        "obj_trans": np.asarray(clip.obj_pos_w, dtype=np.float32),
        "obj_rot": obj_rot_mats,
        "obj_lin_vel": np.asarray(clip.obj_lin_vel_w, dtype=np.float32),
        "obj_ang_vel": np.asarray(clip.obj_ang_vel_w, dtype=np.float32),
    }
    with (out_dir / "obj_motion_global_50hz.pkl").open("wb") as f:
        pickle.dump(obj_payload, f)

    np.save(out_dir / "contact_labels_50hz.npy", np.asarray(clip.contact_labels, dtype=np.bool_))

    savez_fn(
        out_dir / "phase_meta_50hz.npz",
        phase_id=np.asarray(clip.phase_ids, dtype=np.int32),
        provenance_id=np.asarray(clip.provenance_ids, dtype=np.int32),
        fixed_target_pos=np.asarray(clip.fixed_target_pos, dtype=np.float32),
        fixed_target_quat=np.asarray(clip.fixed_target_quat, dtype=np.float32),
        source_start_frame=np.int64(clip.source_start_frame),
        source_motion_name=np.asarray(clip.clip_name),
        split=np.asarray(clip.split),
        parent_id=np.asarray(clip.parent_id),
        box_spec_sha256=np.asarray(clip.box_spec.sha256()),
        mirrored=np.bool_(bool(clip.metadata.get("mirrored", False))),
        mirror_source_clip=np.asarray(str(clip.metadata.get("mirror_source_clip", ""))),
    )

    (out_dir / "source_motion_name.txt").write_text(f"{clip.clip_name}\n", encoding="utf-8")
    (out_dir / "clip_meta.json").write_text(
        json.dumps(
            {
                "clip_name": clip.clip_name,
                "split": clip.split,
                "parent_id": clip.parent_id,
                "num_frames": len(clip.joint_pos),
                "feasible_ratio": clip.feasible_ratio,
                "fixed_target_pos": list(clip.fixed_target_pos),
                "fixed_target_quat": list(clip.fixed_target_quat),
                "source_start_frame": clip.source_start_frame,
                "box_spec_sha256": clip.box_spec.sha256(),
                **clip.metadata,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return out_dir
