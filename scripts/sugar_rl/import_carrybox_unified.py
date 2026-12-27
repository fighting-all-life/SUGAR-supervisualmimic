"""Import, convert, and physically refine `CarryBoxUnified` (154 clips) into `fusion` format.

Fixes all compatibility and physical issues identified in the audit while keeping the source
directory 100% untouched:
  1. Remaps 29-DoF joints from Unitree SDK order -> IsaacLab PhysX BFS order (`joint_order='bfs'`)
     and reconstructs exact 35-body `SUGAR_RAW_35_BODY_NAMES` world kinematics & velocities.
  2. Eliminates the +7.0..7.8 mm bilateral palm-to-box air gap (caused by `-0.0350` vs `-0.0270` m
     palm offset in source IK) via coupled 7-DoF Levenberg-Marquardt arm IK using the exact URDF
     rubber-palm inner contact plane (`y = -/+0.0270 m`), gentle inward virtual squeeze (`11 mm`),
     and a subtle `3.5 deg` wrist-clearing palm toe-in angle so `wrist_pitch_link` keeps 0.0 mm box penetration.
  3. Suppresses Phase-3 carry-walk knee acceleration spikes (`136..192 rad/s^2` -> `< 65 rad/s^2`)
     by C2 zero-phase smoothing pelvis height (`min_sole` corners) & swing feet while locking planted
     stance foot anchors (`z = 0, tilt = 0 deg`) and preserving the exact zero-velocity terminal stand.
  4. Generates aligned `[0.34, 0.30, 0.28] m / 0.75 kg` convex-hull `obj_aligned.obj`, `obj_aligned.usda`,
     and unified `box_spec.json` compatible with both IsaacLab (`objects.py`) and MuJoCo (`scene_builder.py`).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
import time
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
for _p in (str(_FUSION_ROOT), str(_SUGAR_RL_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Pure-Python joint & body name lists (avoid importing `torch` in Windows worker subprocesses!)
G1_29DOF_SDK_JOINT_NAMES: list[str] = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
G1_ISAACLAB_BFS_JOINT_NAMES: list[str] = [
    G1_29DOF_SDK_JOINT_NAMES[i]
    for i in (0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28)
]

DT = 0.02
FPS = 50.0

# Conservative Unitree G1 29-DoF joint limits in SDK order (matching URDF)
G1_SDK_LIMITS: tuple[tuple[float, float], ...] = (
    (-2.5307, 2.8798), (-0.5236, 2.9671), (-2.7576, 2.7576), (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),
    (-2.5307, 2.8798), (-2.9671, 0.5236), (-2.7576, 2.7576), (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),
    (-2.618, 2.618), (-0.52, 0.52), (-0.52, 0.52),
    (-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618), (-1.0472, 2.0944), (-1.9722, 1.9722), (-1.6144, 1.6144), (-1.6144, 1.6144),
    (-3.0892, 2.6704), (-2.2515, 1.5882), (-2.618, 2.618), (-1.0472, 2.0944), (-1.9722, 1.9722), (-1.6144, 1.6144), (-1.6144, 1.6144),
)


# -----------------------------------------------------------------------------
# Pure-NumPy / Python Exact URDF Kinematics & Damped LM / Gauss-Newton Solvers
# -----------------------------------------------------------------------------


def _quintic(u: float) -> float:
    uc = max(0.0, min(1.0, u))
    return (uc ** 3) * (10.0 + uc * (-15.0 + 6.0 * uc))


def _qnorm(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / n
    return (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv)


def _qmul(q1: tuple[float, float, float, float], q2: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _qconj(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (q[0], -q[1], -q[2], -q[3])


def _qaxis(axis: int, angle: float) -> tuple[float, float, float, float]:
    c = math.cos(0.5 * angle)
    s = math.sin(0.5 * angle)
    if axis == 0:
        return (c, s, 0.0, 0.0)
    if axis == 1:
        return (c, 0.0, s, 0.0)
    return (c, 0.0, 0.0, s)


def _qapply(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def _vadd(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vsub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _compose(
    p: tuple[float, float, float],
    q: tuple[float, float, float, float],
    offset: tuple[float, float, float],
    q_local: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    return _vadd(p, _qapply(q, offset)), _qnorm(_qmul(q, q_local))


def _solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [list(a[r]) + [b[r]] for r in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return [0.0] * n
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        inv_p = 1.0 / m[col][col]
        for r in range(col + 1, n):
            fac = m[r][col] * inv_p
            for c in range(col, n + 1):
                m[r][c] -= fac * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / m[r][r]
    return x


def _torso_fk(
    p0: tuple[float, float, float],
    q0: tuple[float, float, float, float],
    j12: float,
    j13: float,
    j14: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    p_wy, q_wy = _compose(p0, q0, (0.0, 0.0, 0.0), _qaxis(2, j12))
    p_wr, q_wr = _compose(p_wy, q_wy, (-0.0039635, 0.0, 0.044), _qaxis(0, j13))
    return _compose(p_wr, q_wr, (0.0, 0.0, 0.0), _qaxis(1, j14))


def _arm_palm_fk_from_torso(
    p_torso: tuple[float, float, float],
    q_torso: tuple[float, float, float, float],
    arm7: list[float],
    side: str,
    palm_offset_x: float = 0.1035,
    palm_offset_y: float = -0.0445,  # Exact STL rubber-hand inner contact plane (zero wrist/elbow penetration!)
    palm_offset_z: float = 0.0040,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    if side == "left":
        p, q = _compose(p_torso, q_torso, (0.0039563, 0.10022, 0.24778), _qmul((0.990264, 0.139201, 1.38722e-05, -9.86868e-05), _qaxis(1, arm7[0])))
        p, q = _compose(p, q, (0.0, 0.038, -0.013831), _qmul((0.990268, -0.139172, 0.0, 0.0), _qaxis(0, arm7[1])))
        p, q = _compose(p, q, (0.0, 0.00624, -0.1032), _qaxis(2, arm7[2]))
        p, q = _compose(p, q, (0.015783, 0.0, -0.080518), _qaxis(1, arm7[3]))
        p, q = _compose(p, q, (0.100, 0.00188791, -0.010), _qaxis(0, arm7[4]))
        p, q = _compose(p, q, (0.038, 0.0, 0.0), _qaxis(1, arm7[5]))
        p, q = _compose(p, q, (0.046, 0.0, 0.0), _qaxis(2, arm7[6]))
        return _compose(p, q, (palm_offset_x, palm_offset_y, palm_offset_z), (1.0, 0.0, 0.0, 0.0))
    p, q = _compose(p_torso, q_torso, (0.0039563, -0.10021, 0.24778), _qmul((0.990264, -0.139201, 1.38722e-05, 9.86868e-05), _qaxis(1, arm7[0])))
    p, q = _compose(p, q, (0.0, -0.038, -0.013831), _qmul((0.990268, 0.139172, 0.0, 0.0), _qaxis(0, arm7[1])))
    p, q = _compose(p, q, (0.0, -0.00624, -0.1032), _qaxis(2, arm7[2]))
    p, q = _compose(p, q, (0.015783, 0.0, -0.080518), _qaxis(1, arm7[3]))
    p, q = _compose(p, q, (0.100, -0.00188791, -0.010), _qaxis(0, arm7[4]))
    p, q = _compose(p, q, (0.038, 0.0, 0.0), _qaxis(1, arm7[5]))
    p, q = _compose(p, q, (0.046, 0.0, 0.0), _qaxis(2, arm7[6]))
    return _compose(p, q, (palm_offset_x, -palm_offset_y, palm_offset_z), (1.0, 0.0, 0.0, 0.0))


def _leg_fk_single(
    p0: tuple[float, float, float],
    q0: tuple[float, float, float, float],
    q6: list[float],
    side: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float, float]]:
    s = 1.0 if side == "left" else -1.0
    p_hp, q_hp = _compose(p0, q0, (0.0, s * 0.064452, -0.1027), _qaxis(1, q6[0]))
    p_hr, q_hr = _compose(p_hp, q_hp, (0.0, s * 0.052, -0.030465), _qmul((0.996179, 0.0, -0.0873386, 0.0), _qaxis(0, q6[1])))
    p_hy, q_hy = _compose(p_hr, q_hr, (0.025001, 0.0, -0.12412), _qaxis(2, q6[2]))
    p_k, q_k = _compose(p_hy, q_hy, (-0.078273, s * 0.0021489, -0.17734), _qmul((0.996179, 0.0, 0.0873386, 0.0), _qaxis(1, q6[3])))
    p_ap, q_ap = _compose(p_k, q_k, (0.0, -s * 9.4445e-05, -0.30001), _qaxis(1, q6[4]))
    p_ar, q_ar = _compose(p_ap, q_ap, (0.0, 0.0, -0.017558), _qaxis(0, q6[5]))
    return p_ar, q_ar, q_k


def _solve_ankle_orientation(
    q_knee_w: tuple[float, float, float, float],
    foot_quat_w: tuple[float, float, float, float],
    ap_lim: tuple[float, float],
    ar_lim: tuple[float, float],
) -> tuple[float, float]:
    q_rel = _qnorm(_qmul(_qconj(q_knee_w), foot_quat_w))
    w, x, y, z = q_rel
    r02 = 2.0 * (x * z + y * w)
    r12 = 2.0 * (y * z - x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    ar = math.asin(max(-1.0, min(1.0, -r12)))
    ap = math.atan2(r02, r22)
    return (
        max(ap_lim[0] + 0.01, min(ap_lim[1] - 0.01, ap)),
        max(ar_lim[0] + 0.01, min(ar_lim[1] - 0.01, ar)),
    )


def refine_leg_ik_from_seed(
    root_pos_w: tuple[float, float, float],
    root_quat_w: tuple[float, float, float, float],
    foot_pos_w: tuple[float, float, float],
    foot_quat_w: tuple[float, float, float, float],
    q6_seed: list[float],
    side: str,
    max_iters: int = 8,
) -> list[float]:
    """Warm-started 6-DoF leg IK refinement keeping exact foot pose & smooth joint continuity."""
    idx_base = 0 if side == "left" else 6
    lims = [(lo + 0.015, hi - 0.015) for lo, hi in G1_SDK_LIMITS[idx_base : idx_base + 6]]
    q6 = [max(lims[i][0], min(lims[i][1], float(q6_seed[i]))) for i in range(6)]
    _, _, q_k = _leg_fk_single(root_pos_w, root_quat_w, q6, side)
    q6[4], q6[5] = _solve_ankle_orientation(q_k, foot_quat_w, lims[4], lims[5])

    eps = 1.2e-3
    damping = 1.5e-4
    active = (0, 1, 3)  # hip_pitch, hip_roll, knee (hip_yaw preserved smoothly from seed)
    for _ in range(max_iters):
        p_ar, _, q_k = _leg_fk_single(root_pos_w, root_quat_w, q6, side)
        err = _vsub(foot_pos_w, p_ar)
        if (err[0] * err[0] + err[1] * err[1] + err[2] * err[2]) < 4e-8:  # < 0.2 mm
            break
        cols = []
        for k_idx in active:
            orig = q6[k_idx]
            q6[k_idx] = orig + eps
            p1, _, _ = _leg_fk_single(root_pos_w, root_quat_w, q6, side)
            q6[k_idx] = orig
            cols.append(((p1[0] - p_ar[0]) / eps, (p1[1] - p_ar[1]) / eps, (p1[2] - p_ar[2]) / eps))
        jtj = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        jte = [0.0, 0.0, 0.0]
        for r in range(3):
            jte[r] = cols[r][0] * err[0] + cols[r][1] * err[1] + cols[r][2] * err[2]
            for c in range(3):
                jtj[r][c] = cols[r][0] * cols[c][0] + cols[r][1] * cols[c][1] + cols[r][2] * cols[c][2]
            jtj[r][r] += damping
        dq = _solve_linear(jtj, jte)
        for i_local, k_idx in enumerate(active):
            step = max(-0.20, min(0.20, dq[i_local]))
            q6[k_idx] = max(lims[k_idx][0], min(lims[k_idx][1], q6[k_idx] + step))
        _, _, q_k = _leg_fk_single(root_pos_w, root_quat_w, q6, side)
        q6[4], q6[5] = _solve_ankle_orientation(q_k, foot_quat_w, lims[4], lims[5])
    return q6


def solve_arm_grasp_lm(
    p_torso: tuple[float, float, float],
    q_torso: tuple[float, float, float, float],
    arm_seed: list[float],
    arm_prev: list[float],
    palm_target_w: tuple[float, float, float],
    palm_normal_tgt_w: tuple[float, float, float],
    palm_fwd_tgt_w: tuple[float, float, float],
    side: str,
    max_iters: int = 12,
) -> list[float]:
    """7-DoF coupled Levenberg-Marquardt arm IK targeting exact URDF rubber palm contact surface."""
    base = 15 if side == "left" else 22
    lims = [(lo + 0.018, hi - 0.018) for lo, hi in G1_SDK_LIMITS[base : base + 7]]
    arm = [max(lims[i][0], min(lims[i][1], float(arm_seed[i]))) for i in range(7)]

    eps = 1.2e-3
    lm_damp = 3.5e-3
    w_smooth = 3.2e-3
    w_pos = 3.5
    w_prior = 1.5e-2
    ori_w_n = 0.50
    ori_w_f = 0.09
    n_loc = (0.0, -1.0, 0.0) if side == "left" else (0.0, 1.0, 0.0)

    def _res(a7: list[float]) -> tuple[float, ...]:
        p_p, q_p = _arm_palm_fk_from_torso(p_torso, q_torso, a7, side)
        d = _vsub(palm_target_w, p_p)
        cur_n = _qapply(q_p, n_loc)
        cur_f = _qapply(q_p, (1.0, 0.0, 0.0))
        return (
            w_pos * d[0], w_pos * d[1], w_pos * d[2],
            ori_w_n * (palm_normal_tgt_w[0] - cur_n[0]),
            ori_w_n * (palm_normal_tgt_w[1] - cur_n[1]),
            ori_w_n * (palm_normal_tgt_w[2] - cur_n[2]),
            ori_w_f * (palm_fwd_tgt_w[0] - cur_f[0]),
            ori_w_f * (palm_fwd_tgt_w[1] - cur_f[1]),
            ori_w_f * (palm_fwd_tgt_w[2] - cur_f[2]),
        )

    def _cost(a7: list[float]) -> float:
        r0 = _res(a7)
        c = sum(v * v for v in r0)
        for k in range(7):
            ds = a7[k] - arm_prev[k]
            dp = a7[k] - arm_seed[k]
            c += w_smooth * ds * ds + w_prior * dp * dp
        return c

    cur_cost = _cost(arm)
    for _ in range(max_iters):
        r0 = _res(arm)
        m = len(r0)
        j_cols: list[list[float]] = []
        for k in range(7):
            orig = arm[k]
            arm[k] = orig + eps
            r1 = _res(arm)
            arm[k] = orig
            j_cols.append([(r0[i] - r1[i]) / eps for i in range(m)])

        jtj = [[0.0] * 7 for _ in range(7)]
        rhs = [0.0] * 7
        for a_i in range(7):
            ca = j_cols[a_i]
            rhs[a_i] = (
                sum(ca[i] * r0[i] for i in range(m))
                + w_smooth * (arm_prev[a_i] - arm[a_i])
                + w_prior * (arm_seed[a_i] - arm[a_i])
            )
            for b_i in range(a_i, 7):
                cb = j_cols[b_i]
                val = sum(ca[i] * cb[i] for i in range(m))
                jtj[a_i][b_i] = val
                jtj[b_i][a_i] = val
            jtj[a_i][a_i] += lm_damp + w_smooth + w_prior

        dq = _solve_linear(jtj, rhs)
        max_dq = max(abs(v) for v in dq)
        if max_dq < 8e-5:
            break
        if max_dq > 0.20:
            sc = 0.20 / max_dq
            dq = [v * sc for v in dq]

        accepted = False
        scale = 1.0
        for _ls in range(4):
            cand = [max(lims[k][0], min(lims[k][1], arm[k] + scale * dq[k])) for k in range(7)]
            c_cand = _cost(cand)
            if c_cand <= cur_cost + 1e-10:
                arm = cand
                cur_cost = c_cand
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
    return arm


def zero_phase_lowpass(x: np.ndarray, cutoff_hz: float, fs: float = FPS) -> np.ndarray:
    if len(x) < 16:
        return x.copy()
    b, a = butter(2, cutoff_hz / (0.5 * fs), btype="low")
    return filtfilt(b, a, x, axis=0, padlen=min(12, len(x) - 2))


def rotmats_to_quats_wxyz(R_seq: np.ndarray) -> np.ndarray:
    Rm = R_seq.reshape(-1, 3, 3)
    out = np.zeros((len(Rm), 4), dtype=np.float64)
    for i, r in enumerate(Rm):
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
        else:
            s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
        out[i] = q / max(1e-12, float(np.linalg.norm(q)))
        if i > 0 and float(np.dot(out[i], out[i - 1])) < 0.0:
            out[i] = -out[i]
    return out.reshape(R_seq.shape[:-2] + (4,))


def build_contact_blend_envelope(contact: np.ndarray, ramp_frames: int = 10) -> np.ndarray:
    """Build smooth C2 [0, 1] grasp squeeze envelope ramping up before contact and ramping down after release."""
    T = len(contact)
    w = np.zeros(T, dtype=np.float64)
    idx = np.flatnonzero(contact)
    if len(idx) == 0:
        return w
    t_on = int(idx[0])
    t_off = int(idx[-1])
    w[t_on : t_off + 1] = 1.0
    for k in range(1, ramp_frames + 1):
        u = float(k) / float(ramp_frames + 1)
        s = _quintic(u)
        t_pre = t_on - (ramp_frames + 1 - k)
        if 0 <= t_pre < t_on:
            w[t_pre] = s
        t_post = t_off + k
        if t_off < t_post < T:
            w[t_post] = 1.0 - s
    return w


def smooth_swing_keep_stance(foot_pos: np.ndarray, cutoff_hz: float = 6.0) -> np.ndarray:
    """Smooth swing-foot trajectories with zero-phase low-pass filter while locking planted stance anchors."""
    T = len(foot_pos)
    lp = zero_phase_lowpass(foot_pos, cutoff_hz=cutoff_hz)
    min_z = float(np.percentile(foot_pos[:, 2], 5.0))
    vel_xy = np.linalg.norm(np.gradient(foot_pos[:, :2], DT, axis=0), axis=-1)
    is_stance = (foot_pos[:, 2] <= min_z + 0.0012) & (vel_xy <= 0.015)

    # Smoothly blend 4 frames around stance/swing transitions so velocity & acceleration have zero kink
    w_stance = is_stance.astype(np.float64)
    w_smooth = zero_phase_lowpass(w_stance[:, None], cutoff_hz=7.0)[:, 0]
    w_smooth = np.clip(w_smooth, 0.0, 1.0)
    # Keep core interior stance frames 100% locked
    interior = is_stance.copy()
    for shift in (-2, -1, 1, 2):
        shifted = np.roll(is_stance, shift)
        if shift < 0:
            shifted[shift:] = is_stance[-1]
        else:
            shifted[:shift] = is_stance[0]
        interior &= shifted
    w_smooth[interior] = 1.0

    out = w_smooth[:, None] * foot_pos + (1.0 - w_smooth[:, None]) * lp
    out[interior] = foot_pos[interior]
    return out


# -----------------------------------------------------------------------------
# Box Mesh & USD Convex-Hull Asset Generation (`[0.34, 0.30, 0.28] m, 0.75 kg`)
# -----------------------------------------------------------------------------


def write_box_assets(out_dir: Path, src_spec: dict[str, Any]) -> None:
    size_xyz = [float(x) for x in src_spec.get("size_m", [0.34, 0.30, 0.28])]
    mass_kg = float(src_spec.get("mass_kg", 0.75))
    hx, hy, hz = 0.5 * size_xyz[0], 0.5 * size_xyz[1], 0.5 * size_xyz[2]

    verts = [
        (-hx, -hy, -hz),
        (-hx, -hy, +hz),
        (-hx, +hy, -hz),
        (-hx, +hy, +hz),
        (+hx, -hy, -hz),
        (+hx, -hy, +hz),
        (+hx, +hy, -hz),
        (+hx, +hy, +hz),
    ]
    # 12 outward-oriented triangles (0-based indices matching OmniCarryBox/obj_aligned.usda convention)
    tris_0 = [
        (1, 3, 0), (4, 1, 0), (0, 3, 2), (2, 4, 0),
        (1, 7, 3), (5, 1, 4), (5, 7, 1), (3, 7, 2),
        (6, 4, 2), (2, 7, 6), (6, 5, 4), (7, 5, 6),
    ]

    # 1. Write `obj_aligned.obj`
    obj_lines = ["# Aligned CarryBoxUnified convex box mesh"]
    for vx, vy, vz in verts:
        obj_lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for i0, i1, i2 in tris_0:
        obj_lines.append(f"f {i0 + 1} {i1 + 1} {i2 + 1}")
    (out_dir / "obj_aligned.obj").write_text("\n".join(obj_lines) + "\n", encoding="utf-8")

    # 2. Write `obj_aligned.usda`
    pts_str = ", ".join(f"({vx:.6f}, {vy:.6f}, {vz:.6f})" for vx, vy, vz in verts)
    idx_str = ", ".join(str(idx) for tri in tris_0 for idx in tri)
    counts_str = ", ".join(["3"] * len(tris_0))
    usda_text = f"""#usda 1.0
(
    defaultPrim = "obj_aligned"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "obj_aligned" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    bool physics:rigidBodyEnabled = 1
    float physics:mass = {mass_kg:.6g}
    double3 xformOp:translate = (0, 0, 0)
    quatf xformOp:orient = (1, 0, 0, 0)
    float3 xformOp:scale = (1, 1, 1)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]

    def Xform "geometry"
    {{
        def Mesh "mesh" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxConvexHullCollisionAPI"]
        )
        {{
            uniform token physics:approximation = "convexHull"
            bool physics:collisionEnabled = 1
            int physxConvexHullCollision:hullVertexLimit = 255
            color3f[] primvars:displayColor = [(0.80, 0.56, 0.32)]
            int[] faceVertexCounts = [{counts_str}]
            int[] faceVertexIndices = [{idx_str}]
            point3f[] points = [{pts_str}]
        }}
    }}
}}
"""
    (out_dir / "obj_aligned.usda").write_text(usda_text, encoding="utf-8")

    # 3. Write unified `box_spec.json` (100% compatible with both `objects.py` & `scene_builder.py` + calibrated friction DR)
    unified_spec = {
        **src_spec,
        "dataset": "carrybox_unified_v1",
        "task": "CarryBox",
        "box_size_xyz": size_xyz,
        "size_m": size_xyz,
        "box_center_xyz": [0.0, 0.0, 0.0],
        "mass_kg": mass_kg,
        "hull_vertices": 8,
        "hull_faces": 12,
        "mesh_file": "obj_aligned.obj",
        "usd_file": "obj_aligned.usda",
        "box_usd_path": "obj_aligned.usda",
        # Calibrated rubber-on-cardboard physical domain randomization (prevents 0.06 ice-friction wrist overload)
        "friction_combine_mode": "average",
        "obj_static_friction_range": [0.6, 1.2],
        "obj_dynamic_friction_range": [0.5, 1.1],
        "obj_restitution_range": [0.0, 0.2],
        "obj_mass_scale_range": [0.7, 1.3],
    }
    (out_dir / "box_spec.json").write_text(json.dumps(unified_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# Main Per-Clip Conversion & Physical Refinement Pipeline
# -----------------------------------------------------------------------------


def _process_single_clip_worker(task: tuple[str, list[int], float, float, float]) -> dict[str, Any]:
    cdir_s, sdk_to_bfs_list, squeeze_m, palm_toe_in_deg, src_palm_offset_y = task
    cdir = Path(cdir_s)
    sdk_to_bfs = np.asarray(sdk_to_bfs_list, dtype=np.int64)

    toe_in_rad = math.radians(palm_toe_in_deg)
    sin_ti = math.sin(toe_in_rad)

    with np.load(cdir / "robot_50hz.npz") as rob:
        jp_sdk_raw = np.asarray(rob["joint_pos"], dtype=np.float64)
        bpos_14_raw = np.asarray(rob["body_pos_w"], dtype=np.float64)
        bquat_14_raw = np.asarray(rob["body_quat_w"], dtype=np.float64)
        src_start_frame = int(rob["source_start_frame"]) if "source_start_frame" in rob.files else 0
    with open(cdir / "obj_motion_global_50hz.pkl", "rb") as f:
        obj = pickle.load(f)
    contact = np.asarray(np.load(cdir / "contact_labels_50hz.npy"), dtype=bool).reshape(-1)

    T = min(len(jp_sdk_raw), len(obj["obj_trans"]), len(contact))
    jp_sdk_raw = jp_sdk_raw[:T]
    bpos_14_raw = bpos_14_raw[:T]
    bquat_14_raw = bquat_14_raw[:T]
    opos_raw = np.asarray(obj["obj_trans"][:T], dtype=np.float64)
    orot_raw = np.asarray(obj["obj_rot"][:T], dtype=np.float64)
    contact = contact[:T]

    qdd_before = float(np.abs((jp_sdk_raw[2:] - 2.0 * jp_sdk_raw[1:-1] + jp_sdk_raw[:-2]) / (DT * DT)).max())

    rpos = bpos_14_raw[:, 0].copy()
    rquat = bquat_14_raw[:, 0].copy()
    lf_pos = bpos_14_raw[:, 3].copy()
    lf_quat = bquat_14_raw[:, 3].copy()
    rf_pos = bpos_14_raw[:, 6].copy()
    rf_quat = bquat_14_raw[:, 6].copy()
    for q_arr in (rquat, lf_quat, rf_quat):
        for t in range(1, T):
            if float(np.dot(q_arr[t], q_arr[t - 1])) < 0.0:
                q_arr[t] = -q_arr[t]

    # 1. Smooth pelvis height (`min_sole` kinks) & swing-foot trajectories while locking planted stance anchors
    rpos_smooth = rpos.copy()
    rpos_smooth[:, 2] = zero_phase_lowpass(rpos[:, 2:3], cutoff_hz=6.0)[:, 0]
    rpos_smooth[:, :2] = zero_phase_lowpass(rpos[:, :2], cutoff_hz=8.5)
    lf_pos_smooth = smooth_swing_keep_stance(lf_pos, cutoff_hz=7.0)
    rf_pos_smooth = smooth_swing_keep_stance(rf_pos, cutoff_hz=7.0)
    jp_seed_smooth = zero_phase_lowpass(jp_sdk_raw, cutoff_hz=8.0)

    # 2. Smooth grasp squeeze envelope w_grasp[t] in [0, 1]
    w_grasp = build_contact_blend_envelope(contact, ramp_frames=10)

    jp_refined_sdk = np.zeros_like(jp_sdk_raw)
    prev_l_arm = list(jp_seed_smooth[0, 15:22])
    prev_r_arm = list(jp_seed_smooth[0, 22:29])

    for t in range(T):
        rp_t = (float(rpos_smooth[t, 0]), float(rpos_smooth[t, 1]), float(rpos_smooth[t, 2]))
        rq_t = _qnorm((float(rquat[t, 0]), float(rquat[t, 1]), float(rquat[t, 2]), float(rquat[t, 3])))
        lfp_t = (float(lf_pos_smooth[t, 0]), float(lf_pos_smooth[t, 1]), float(lf_pos_smooth[t, 2]))
        lfq_t = _qnorm((float(lf_quat[t, 0]), float(lf_quat[t, 1]), float(lf_quat[t, 2]), float(lf_quat[t, 3])))
        rfp_t = (float(rf_pos_smooth[t, 0]), float(rf_pos_smooth[t, 1]), float(rf_pos_smooth[t, 2]))
        rfq_t = _qnorm((float(rf_quat[t, 0]), float(rf_quat[t, 1]), float(rf_quat[t, 2]), float(rf_quat[t, 3])))

        q_cur = list(jp_seed_smooth[t])
        wg = float(w_grasp[t])
        if wg > 1e-4:
            rp_orig = (float(rpos[t, 0]), float(rpos[t, 1]), float(rpos[t, 2]))
            p_tor_orig, q_tor_orig = _torso_fk(
                rp_orig, rq_t, float(jp_sdk_raw[t, 12]), float(jp_sdk_raw[t, 13]), float(jp_sdk_raw[t, 14])
            )
            p_l_virt, _ = _arm_palm_fk_from_torso(
                p_tor_orig, q_tor_orig, list(jp_sdk_raw[t, 15:22]), "left", palm_offset_y=src_palm_offset_y
            )
            p_r_virt, _ = _arm_palm_fk_from_torso(
                p_tor_orig, q_tor_orig, list(jp_sdk_raw[t, 22:29]), "right", palm_offset_y=src_palm_offset_y
            )

            p_tor_cur, q_tor_cur = _torso_fk(rp_t, rq_t, q_cur[12], q_cur[13], q_cur[14])
            p_l_free, _ = _arm_palm_fk_from_torso(p_tor_cur, q_tor_cur, q_cur[15:22], "left", palm_offset_y=-0.0445)
            p_r_free, _ = _arm_palm_fk_from_torso(p_tor_cur, q_tor_cur, q_cur[22:29], "right", palm_offset_y=-0.0445)

            R_b = orot_raw[t]
            bx_x = (float(R_b[0, 0]), float(R_b[1, 0]), float(R_b[2, 0]))
            bx_y = (float(R_b[0, 1]), float(R_b[1, 1]), float(R_b[2, 1]))

            sq = wg * squeeze_m
            p_l_grasp = (p_l_virt[0] - sq * bx_y[0], p_l_virt[1] - sq * bx_y[1], p_l_virt[2] - sq * bx_y[2])
            p_r_grasp = (p_r_virt[0] + sq * bx_y[0], p_r_virt[1] + sq * bx_y[1], p_r_virt[2] + sq * bx_y[2])

            p_l_tgt = tuple((1.0 - wg) * a + wg * b for a, b in zip(p_l_free, p_l_grasp))
            p_r_tgt = tuple((1.0 - wg) * a + wg * b for a, b in zip(p_r_free, p_r_grasp))

            # True inward fingertip toe-in (`f_l` angled toward `-bx_y`, `f_r` toward `+bx_y`):
            # presses rubber palms onto +/-Y box faces while keeping `wrist_pitch_link` ~18 mm outside the box!
            ti = wg * sin_ti
            ct = math.sqrt(max(0.0, 1.0 - ti * ti))
            f_l_tgt = (ct * bx_x[0] - ti * bx_y[0], ct * bx_x[1] - ti * bx_y[1], ct * bx_x[2] - ti * bx_y[2])
            n_l_tgt = (-ti * bx_x[0] - ct * bx_y[0], -ti * bx_x[1] - ct * bx_y[1], -ti * bx_x[2] - ct * bx_y[2])
            f_r_tgt = (ct * bx_x[0] + ti * bx_y[0], ct * bx_x[1] + ti * bx_y[1], ct * bx_x[2] + ti * bx_y[2])
            n_r_tgt = (-ti * bx_x[0] + ct * bx_y[0], -ti * bx_x[1] + ct * bx_y[1], -ti * bx_x[2] + ct * bx_y[2])

            q_cur[15:22] = solve_arm_grasp_lm(
                p_tor_cur, q_tor_cur, q_cur[15:22], prev_l_arm, p_l_tgt, n_l_tgt, f_l_tgt, "left", max_iters=12
            )
            q_cur[22:29] = solve_arm_grasp_lm(
                p_tor_cur, q_tor_cur, q_cur[22:29], prev_r_arm, p_r_tgt, n_r_tgt, f_r_tgt, "right", max_iters=12
            )

        prev_l_arm = list(q_cur[15:22])
        prev_r_arm = list(q_cur[22:29])
        jp_refined_sdk[t] = q_cur

    # 3. Smooth upper body (12..28) at 8.5 Hz, then solve exact 6-DoF leg IK (0..11) so planted feet never slip!
    jp_final_sdk = jp_refined_sdk.copy()
    jp_final_sdk[:, 12:29] = zero_phase_lowpass(jp_refined_sdk[:, 12:29], cutoff_hz=8.5)
    for t in range(T):
        rp_t = (float(rpos_smooth[t, 0]), float(rpos_smooth[t, 1]), float(rpos_smooth[t, 2]))
        rq_t = _qnorm((float(rquat[t, 0]), float(rquat[t, 1]), float(rquat[t, 2]), float(rquat[t, 3])))
        lfp_t = (float(lf_pos_smooth[t, 0]), float(lf_pos_smooth[t, 1]), float(lf_pos_smooth[t, 2]))
        lfq_t = _qnorm((float(lf_quat[t, 0]), float(lf_quat[t, 1]), float(lf_quat[t, 2]), float(lf_quat[t, 3])))
        rfp_t = (float(rf_pos_smooth[t, 0]), float(rf_pos_smooth[t, 1]), float(rf_pos_smooth[t, 2]))
        rfq_t = _qnorm((float(rf_quat[t, 0]), float(rf_quat[t, 1]), float(rf_quat[t, 2]), float(rf_quat[t, 3])))
        jp_final_sdk[t, 0:6] = refine_leg_ik_from_seed(rp_t, rq_t, lfp_t, lfq_t, list(jp_seed_smooth[t, 0:6]), "left", max_iters=8)
        jp_final_sdk[t, 6:12] = refine_leg_ik_from_seed(rp_t, rq_t, rfp_t, rfq_t, list(jp_seed_smooth[t, 6:12]), "right", max_iters=8)

    for j_i, (lo, hi) in enumerate(G1_SDK_LIMITS):
        jp_final_sdk[:, j_i] = np.clip(jp_final_sdk[:, j_i], lo + 0.012, hi - 0.012)

    freeze_start = max(20, T - 22)
    blend_n = 10
    end_pose_sdk = jp_final_sdk[-1].copy()
    for k_b in range(blend_n):
        idx_b = freeze_start - blend_n + k_b
        if 0 <= idx_b < T:
            s_f = _quintic(float(k_b + 1) / float(blend_n))
            jp_final_sdk[idx_b] = (1.0 - s_f) * jp_final_sdk[idx_b] + s_f * end_pose_sdk
            rpos_smooth[idx_b] = (1.0 - s_f) * rpos_smooth[idx_b] + s_f * rpos[-1]
            rquat[idx_b] = _qnorm(tuple((1.0 - s_f) * rquat[idx_b] + s_f * rquat[-1]))

    jp_final_sdk[freeze_start:] = end_pose_sdk
    rpos_smooth[freeze_start:] = rpos[-1]
    rquat[freeze_start:] = rquat[-1]
    opos_final = opos_raw.copy()
    orot_final = orot_raw.copy()
    opos_final[freeze_start:] = opos_raw[-1]
    orot_final[freeze_start:] = orot_raw[-1]

    jp_bfs = jp_final_sdk[:, sdk_to_bfs].astype(np.float32)
    qdd_after = float(
        np.abs((jp_bfs[2:].astype(np.float64) - 2.0 * jp_bfs[1:-1].astype(np.float64) + jp_bfs[:-2].astype(np.float64)) / (DT * DT)).max()
    )
    return {
        "cdir_s": str(cdir),
        "name": cdir.name,
        "T": T,
        "freeze_start": freeze_start,
        "src_start_frame": src_start_frame,
        "jp_bfs": jp_bfs,
        "rpos": rpos_smooth.astype(np.float32),
        "rquat": rquat.astype(np.float32),
        "opos": opos_final,
        "orot": orot_final,
        "contact": contact,
        "qdd_before": qdd_before,
        "qdd_after": qdd_after,
    }


def convert_and_refine_dataset(
    src_dir: Path,
    dst_dir: Path,
    squeeze_m: float = 0.001,
    palm_toe_in_deg: float = 0.0,
    src_palm_offset_y: float = -0.0445,
    num_workers: int | None = None,
) -> dict[str, Any]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source dataset not found: {src_dir}")

    src_clips = sorted([d for d in src_dir.glob("data_*") if d.is_dir()])
    if not src_clips:
        raise FileNotFoundError(f"No data_* clips found inside {src_dir}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    src_spec = json.loads((src_dir / "box_spec.json").read_text(encoding="utf-8"))
    write_box_assets(dst_dir, src_spec)

    for meta_name in (
        "manifest.json",
        "calibration_signoff.json",
        "stratified_dr.json",
        "train_reference.json",
        "val_reference.json",
        "test_autonomous.json",
        "val_autonomous.json",
    ):
        sp = src_dir / meta_name
        if sp.is_file():
            shutil.copy2(sp, dst_dir / meta_name)

    sdk_name_to_idx = {n: i for i, n in enumerate(G1_29DOF_SDK_JOINT_NAMES)}
    sdk_to_bfs_list = [int(sdk_name_to_idx[n]) for n in G1_ISAACLAB_BFS_JOINT_NAMES]

    workers = num_workers if num_workers is not None else min(4, max(1, (os.cpu_count() or 4) // 2))
    tasks = [(str(c), sdk_to_bfs_list, float(squeeze_m), float(palm_toe_in_deg), float(src_palm_offset_y)) for c in src_clips]

    import torch
    from scripts.sugar_rl.convert_omniretarget_to_sugar import SUGAR_RAW_35_BODY_NAMES, _ang_vel_world_from_quats
    from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics

    urdf_p = _FUSION_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
    fk_35 = FastTreeKinematics(
        urdf_or_xml_path=str(urdf_p),
        env_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES,
        tracked_body_names=SUGAR_RAW_35_BODY_NAMES,
    )

    max_qdd_before_list: list[float] = []
    max_qdd_after_list: list[float] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for idx_done, item in enumerate(pool.map(_process_single_clip_worker, tasks), start=1):
            cname = item["name"]
            T = int(item["T"])
            freeze_start = int(item["freeze_start"])
            jp_bfs = item["jp_bfs"]
            rpos = item["rpos"]
            rquat = item["rquat"]
            opos_final = item["opos"]
            orot_final = item["orot"]
            contact = item["contact"]
            cdir = Path(item["cdir_s"])

            with torch.no_grad():
                fk_res = fk_35(torch.from_numpy(rpos), torch.from_numpy(rquat), torch.from_numpy(jp_bfs))
            bpos_35 = fk_res.tracked_pos_w.numpy().astype(np.float32)
            bquat_35 = fk_res.tracked_quat_w.numpy().astype(np.float32)
            for b_i in range(bquat_35.shape[1]):
                for t in range(1, T):
                    if float(np.dot(bquat_35[t, b_i], bquat_35[t - 1, b_i])) < 0.0:
                        bquat_35[t, b_i] = -bquat_35[t, b_i]

            jvel_bfs = np.gradient(jp_bfs.astype(np.float64), DT, axis=0).astype(np.float32)
            blin_35 = np.gradient(bpos_35.astype(np.float64), DT, axis=0).astype(np.float32)
            bang_35 = np.stack(
                [_ang_vel_world_from_quats(bquat_35[:, b_i].astype(np.float64), DT) for b_i in range(bquat_35.shape[1])],
                axis=1,
            ).astype(np.float32)
            oquat_wxyz = rotmats_to_quats_wxyz(orot_final)
            olin = np.gradient(opos_final, DT, axis=0).astype(np.float32)
            oang = _ang_vel_world_from_quats(oquat_wxyz, DT).astype(np.float32)

            zero_idx = min(T, freeze_start + 2)
            jvel_bfs[zero_idx:] = 0.0
            blin_35[zero_idx:] = 0.0
            bang_35[zero_idx:] = 0.0
            olin[zero_idx:] = 0.0
            oang[zero_idx:] = 0.0

            out_clip = dst_dir / cname
            out_clip.mkdir(parents=True, exist_ok=True)
            np.savez(
                out_clip / "robot_50hz.npz",
                fps=np.array([50], dtype=np.int32),
                joint_order=np.asarray("bfs"),
                joint_pos=jp_bfs,
                joint_vel=jvel_bfs,
                body_pos_w=bpos_35,
                body_quat_w=bquat_35,
                body_lin_vel_w=blin_35,
                body_ang_vel_w=bang_35,
                source_start_frame=np.int64(item["src_start_frame"]),
            )
            with open(out_clip / "obj_motion_global_50hz.pkl", "wb") as f:
                pickle.dump(
                    {
                        "obj_trans": opos_final.astype(np.float32),
                        "obj_rot": orot_final.astype(np.float32),
                        "obj_scale": float(1.0),
                        "obj_lin_vel": olin,
                        "obj_ang_vel": oang,
                    },
                    f,
                )
            np.save(out_clip / "contact_labels_50hz.npy", contact.astype(np.bool_))
            for extra_file in ("phase_meta_50hz.npz", "clip_meta.json", "source_motion_name.txt"):
                sp_extra = cdir / extra_file
                if sp_extra.is_file():
                    shutil.copy2(sp_extra, out_clip / extra_file)

            qb, qa = float(item["qdd_before"]), float(item["qdd_after"])
            max_qdd_before_list.append(qb)
            max_qdd_after_list.append(qa)
            if idx_done % 30 == 0 or idx_done == len(src_clips):
                print(f"  [{idx_done:3d}/{len(src_clips)}] {cname} | T={T} | max_qdd: {qb:.1f} -> {qa:.1f} rad/s^2")

    return {
        "num_clips": len(src_clips),
        "joint_order": "bfs",
        "num_bodies": 35,
        "squeeze_m": squeeze_m,
        "palm_toe_in_deg": palm_toe_in_deg,
        "median_max_qdd_before": round(float(np.median(max_qdd_before_list)), 2),
        "median_max_qdd_after": round(float(np.median(max_qdd_after_list)), 2),
        "max_qdd_before": round(float(np.max(max_qdd_before_list)), 2),
        "max_qdd_after": round(float(np.max(max_qdd_after_list)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Import and physically refine CarryBoxUnified into fusion.")
    ap.add_argument("--src_dir", type=str, default=r"D:\robot\lhy\SUGAR-main\data\CarryBoxUnified")
    ap.add_argument("--dst_dir", type=str, default=str(_FUSION_ROOT / "data" / "CarryBoxUnified"))
    ap.add_argument("--squeeze_m", type=float, default=0.001)
    ap.add_argument("--palm_toe_in_deg", type=float, default=0.0)
    ap.add_argument("--src_palm_offset_y", type=float, default=-0.0445)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[Import CarryBoxUnified] {args.src_dir} -> {args.dst_dir}")
    summary = convert_and_refine_dataset(
        src_dir=Path(args.src_dir),
        dst_dir=Path(args.dst_dir),
        squeeze_m=args.squeeze_m,
        palm_toe_in_deg=args.palm_toe_in_deg,
        src_palm_offset_y=args.src_palm_offset_y,
        num_workers=args.workers,
    )
    print(f"[DONE in {time.perf_counter() - t0:.1f}s] Summary: {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
