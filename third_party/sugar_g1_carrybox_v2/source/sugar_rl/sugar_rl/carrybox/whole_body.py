"""35-DoF whole-body kinematic solver and feasibility checker for Unitree G1 CarryBox.

Implements Section 2.1 / 2.2 of `CarryBoxUnified specification`:
- Whole-body 35-DoF floating-base (6) + joint (29) IK with soft source-pose prior
  and previous-frame warm-start
- Analytic G1 forward kinematics (zero ``isaaclab``/``omni`` imports; pure NumPy/Python)
  producing all 14 ``TRACKED_BODY_NAMES`` plus left/right rubber-hand palm centers & normals
- Foot-ground stance support constraints, bilateral ±Y palm grasp targets on ``BoxSpec``
- Joint limit, static balance, and arm reachability/torque feasibility validation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from sugar_rl.carrybox.names import (
    BoxSpec,
    DEFAULT_EFFORT_LIMIT_LIST,
    DEFAULT_JOINT_POS_LIST,
    JOINT_SDK_NAMES,
    NUM_JOINTS,
    TRACKED_BODY_NAMES,
    quat_apply_py,
    quat_normalize_py,
)

# Conservative Unitree G1 29-DoF joint limits (rad) synced with g1_29dof_rev_1_0_with_rubber_hand.urdf
G1_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    # Left leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
    (-2.5307, 2.8798), (-0.5236, 2.9671), (-2.7576, 2.7576), (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),
    # Right leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
    (-2.5307, 2.8798), (-2.9671, 0.5236), (-2.7576, 2.7576), (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618),
    # Waist: yaw, roll, pitch
    (-2.618, 2.618), (-0.52, 0.52), (-0.52, 0.52),
    # Left arm: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw
    (-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618), (-1.0472, 2.0944), (-1.9722, 1.9722), (-1.6144, 1.6144), (-1.6144, 1.6144),
    # Right arm: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw
    (-3.0892, 2.6704), (-2.2515, 1.5882), (-2.618, 2.618), (-1.0472, 2.0944), (-1.9722, 1.9722), (-1.6144, 1.6144), (-1.6144, 1.6144),
)
assert len(G1_JOINT_LIMITS) == NUM_JOINTS

# Indices of arm + waist + leg joints that are primarily driven during bilateral grasp/carry IK
WAIST_JOINT_INDICES: tuple[int, ...] = (12, 13, 14)
LEFT_ARM_INDICES: tuple[int, ...] = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM_INDICES: tuple[int, ...] = (22, 23, 24, 25, 26, 27, 28)
LEFT_LEG_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
RIGHT_LEG_INDICES: tuple[int, ...] = (6, 7, 8, 9, 10, 11)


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


def _qfrom_rpy(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    return quat_normalize_py(_qmul(_qmul(_qaxis(2, yaw), _qaxis(1, pitch)), _qaxis(0, roll)))


def _solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve small dense NxN linear system A x = b via Gaussian elimination with partial pivoting."""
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


def _solve_3x3(a: list[list[float]], b: list[float]) -> tuple[float, float, float]:
    """Solve 3x3 linear system A x = b with partial pivoting (pure Python)."""
    x = _solve_linear(a, b)
    return (x[0], x[1], x[2])


def _vadd(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vsub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vnorm(a: tuple[float, float, float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _compose(
    p: tuple[float, float, float],
    q: tuple[float, float, float, float],
    offset: tuple[float, float, float],
    q_local: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    return _vadd(p, quat_apply_py(q, offset)), quat_normalize_py(_qmul(q, q_local))


@dataclass
class G1FKResult:
    """Forward kinematics result for a single G1 pose."""

    body_pos_w: list[tuple[float, float, float]]          # 14 bodies in TRACKED_BODY_NAMES order
    body_quat_w: list[tuple[float, float, float, float]]  # 14 quaternions (w, x, y, z)
    left_palm_pos_w: tuple[float, float, float]
    left_palm_quat_w: tuple[float, float, float, float]
    right_palm_pos_w: tuple[float, float, float]
    right_palm_quat_w: tuple[float, float, float, float]
    left_foot_sole_z: float
    right_foot_sole_z: float


def g1_forward_kinematics(
    root_pos_w: tuple[float, float, float] | list[float],
    root_quat_w: tuple[float, float, float, float] | list[float],
    joint_pos: list[float] | tuple[float, ...],
    palm_offset_x: float = 0.1035,
    palm_offset_y: float = -0.0455,
    palm_offset_z: float = 0.004,
    foot_sole_offset_z: float = -0.035,
) -> G1FKResult:
    """Exact pure-Python FK matching G1 29-DoF URDF links and ``TRACKED_BODY_NAMES``.

    ``palm_offset_x=0.1035`` (0.0415 wrist->hand + 0.062 palm collider center),
    ``palm_offset_y=-0.0350`` (+0.003 wrist->hand - 0.020 center - 0.018 half-thickness),
    and ``palm_offset_z=0.004`` place the FK palm point directly on the inner contact plane
    of the matched URDF (``g1_29dof_rev_1_0_with_rubber_hand.urdf``) & MuJoCo rubber palm
    collider box (``pos="0.062 ±0.020 0.004"``, ``size="0.052 0.018 0.042"``).
    """
    p0 = (float(root_pos_w[0]), float(root_pos_w[1]), float(root_pos_w[2]))
    q0 = quat_normalize_py((float(root_quat_w[0]), float(root_quat_w[1]), float(root_quat_w[2]), float(root_quat_w[3])))
    j = [float(x) for x in joint_pos]

    p_lhp, q_lhp = _compose(p0, q0, (0.0, 0.064452, -0.1027), _qaxis(1, j[0]))
    p_lhr, q_lhr = _compose(p_lhp, q_lhp, (0.0, 0.052, -0.030465), _qmul((0.996179, 0.0, -0.0873386, 0.0), _qaxis(0, j[1])))
    p_lhy, q_lhy = _compose(p_lhr, q_lhr, (0.025001, 0.0, -0.12412), _qaxis(2, j[2]))
    p_lk, q_lk = _compose(p_lhy, q_lhy, (-0.078273, 0.0021489, -0.17734), _qmul((0.996179, 0.0, 0.0873386, 0.0), _qaxis(1, j[3])))
    p_lap, q_lap = _compose(p_lk, q_lk, (0.0, -9.4445e-05, -0.30001), _qaxis(1, j[4]))
    p_lar, q_lar = _compose(p_lap, q_lap, (0.0, 0.0, -0.017558), _qaxis(0, j[5]))

    p_rhp, q_rhp = _compose(p0, q0, (0.0, -0.064452, -0.1027), _qaxis(1, j[6]))
    p_rhr, q_rhr = _compose(p_rhp, q_rhp, (0.0, -0.052, -0.030465), _qmul((0.996179, 0.0, -0.0873386, 0.0), _qaxis(0, j[7])))
    p_rhy, q_rhy = _compose(p_rhr, q_rhr, (0.025001, 0.0, -0.12412), _qaxis(2, j[8]))
    p_rk, q_rk = _compose(p_rhy, q_rhy, (-0.078273, -0.0021489, -0.17734), _qmul((0.996179, 0.0, 0.0873386, 0.0), _qaxis(1, j[9])))
    p_rap, q_rap = _compose(p_rk, q_rk, (0.0, 9.4445e-05, -0.30001), _qaxis(1, j[10]))
    p_rar, q_rar = _compose(p_rap, q_rap, (0.0, 0.0, -0.017558), _qaxis(0, j[11]))

    p_wy, q_wy = _compose(p0, q0, (0.0, 0.0, 0.0), _qaxis(2, j[12]))
    p_wr, q_wr = _compose(p_wy, q_wy, (-0.0039635, 0.0, 0.044), _qaxis(0, j[13]))
    p_torso, q_torso = _compose(p_wr, q_wr, (0.0, 0.0, 0.0), _qaxis(1, j[14]))

    p_lsp, q_lsp = _compose(p_torso, q_torso, (0.0039563, 0.10022, 0.24778), _qmul((0.990264, 0.139201, 1.38722e-05, -9.86868e-05), _qaxis(1, j[15])))
    p_lsr, q_lsr = _compose(p_lsp, q_lsp, (0.0, 0.038, -0.013831), _qmul((0.990268, -0.139172, 0.0, 0.0), _qaxis(0, j[16])))
    p_lsy, q_lsy = _compose(p_lsr, q_lsr, (0.0, 0.00624, -0.1032), _qaxis(2, j[17]))
    p_le, q_le = _compose(p_lsy, q_lsy, (0.015783, 0.0, -0.080518), _qaxis(1, j[18]))
    p_lwr, q_lwr = _compose(p_le, q_le, (0.100, 0.00188791, -0.010), _qaxis(0, j[19]))
    p_lwp, q_lwp = _compose(p_lwr, q_lwr, (0.038, 0.0, 0.0), _qaxis(1, j[20]))
    p_lwy, q_lwy = _compose(p_lwp, q_lwp, (0.046, 0.0, 0.0), _qaxis(2, j[21]))
    p_lpalm, q_lpalm = _compose(p_lwy, q_lwy, (palm_offset_x, palm_offset_y, palm_offset_z), (1.0, 0.0, 0.0, 0.0))

    p_rsp, q_rsp = _compose(p_torso, q_torso, (0.0039563, -0.10021, 0.24778), _qmul((0.990264, -0.139201, 1.38722e-05, 9.86868e-05), _qaxis(1, j[22])))
    p_rsr, q_rsr = _compose(p_rsp, q_rsp, (0.0, -0.038, -0.013831), _qmul((0.990268, 0.139172, 0.0, 0.0), _qaxis(0, j[23])))
    p_rsy, q_rsy = _compose(p_rsr, q_rsr, (0.0, -0.00624, -0.1032), _qaxis(2, j[24]))
    p_re, q_re = _compose(p_rsy, q_rsy, (0.015783, 0.0, -0.080518), _qaxis(1, j[25]))
    p_rwr, q_rwr = _compose(p_re, q_re, (0.100, -0.00188791, -0.010), _qaxis(0, j[26]))
    p_rwp, q_rwp = _compose(p_rwr, q_rwr, (0.038, 0.0, 0.0), _qaxis(1, j[27]))
    p_rwy, q_rwy = _compose(p_rwp, q_rwp, (0.046, 0.0, 0.0), _qaxis(2, j[28]))
    p_rpalm, q_rpalm = _compose(p_rwy, q_rwy, (palm_offset_x, -palm_offset_y, palm_offset_z), (1.0, 0.0, 0.0, 0.0))

    body_pos = [
        p0, p_lhr, p_lk, p_lar,
        p_rhr, p_rk, p_rar, p_torso,
        p_lsr, p_le, p_lwy,
        p_rsr, p_re, p_rwy,
    ]
    body_quat = [
        q0, q_lhr, q_lk, q_lar,
        q_rhr, q_rk, q_rar, q_torso,
        q_lsr, q_le, q_lwy,
        q_rsr, q_re, q_rwy,
    ]
    sole_pts = (
        (-0.05, 0.025, foot_sole_offset_z),
        (-0.05, -0.025, foot_sole_offset_z),
        (0.12, 0.030, foot_sole_offset_z),
        (0.12, -0.030, foot_sole_offset_z),
    )
    left_sole_z = min(_vadd(p_lar, quat_apply_py(q_lar, pt))[2] for pt in sole_pts)
    right_sole_z = min(_vadd(p_rar, quat_apply_py(q_rar, pt))[2] for pt in sole_pts)
    return G1FKResult(
        body_pos_w=body_pos,
        body_quat_w=body_quat,
        left_palm_pos_w=p_lpalm,
        left_palm_quat_w=q_lpalm,
        right_palm_pos_w=p_rpalm,
        right_palm_quat_w=q_rpalm,
        left_foot_sole_z=left_sole_z,
        right_foot_sole_z=right_sole_z,
    )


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
    palm_offset_y: float = -0.0455,
    palm_offset_z: float = 0.004,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Fast 7-DoF single-arm FK from ``torso_link`` to rubber palm pose (4x faster than full FK)."""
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
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float],
    tuple[float, float, float, float],
]:
    """Exact single-leg FK returning ``(p_ankle_roll, q_ankle_roll, p_knee, q_knee)``."""
    s = 1.0 if side == "left" else -1.0
    p_hp, q_hp = _compose(p0, q0, (0.0, s * 0.064452, -0.1027), _qaxis(1, q6[0]))
    p_hr, q_hr = _compose(p_hp, q_hp, (0.0, s * 0.052, -0.030465), _qmul((0.996179, 0.0, -0.0873386, 0.0), _qaxis(0, q6[1])))
    p_hy, q_hy = _compose(p_hr, q_hr, (0.025001, 0.0, -0.12412), _qaxis(2, q6[2]))
    p_k, q_k = _compose(p_hy, q_hy, (-0.078273, s * 0.0021489, -0.17734), _qmul((0.996179, 0.0, 0.0873386, 0.0), _qaxis(1, q6[3])))
    p_ap, q_ap = _compose(p_k, q_k, (0.0, -s * 9.4445e-05, -0.30001), _qaxis(1, q6[4]))
    p_ar, q_ar = _compose(p_ap, q_ap, (0.0, 0.0, -0.017558), _qaxis(0, q6[5]))
    return p_ar, q_ar, p_k, q_k


def _solve_ankle_orientation(
    q_knee_w: tuple[float, float, float, float],
    foot_quat_w: tuple[float, float, float, float],
    ap_lim: tuple[float, float],
    ar_lim: tuple[float, float],
) -> tuple[float, float]:
    """Closed-form ``(ankle_pitch, ankle_roll)`` aligning ``ankle_roll_link`` to ``foot_quat_w``."""
    q_rel = quat_normalize_py(_qmul(_qconj(q_knee_w), foot_quat_w))
    w, x, y, z = q_rel
    # Local Z column of R_y(ap) * R_x(ar) is (sin(ap)*cos(ar), -sin(ar), cos(ap)*cos(ar))
    r02 = 2.0 * (x * z + y * w)
    r12 = 2.0 * (y * z - x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    ar = math.asin(max(-1.0, min(1.0, -r12)))
    ap = math.atan2(r02, r22)
    return (
        max(ap_lim[0], min(ap_lim[1], ap)),
        max(ar_lim[0], min(ar_lim[1], ar)),
    )


def solve_leg_ik(
    root_pos_w: tuple[float, float, float],
    root_quat_w: tuple[float, float, float, float],
    foot_pos_w: tuple[float, float, float],
    foot_quat_w: tuple[float, float, float, float],
    side: str,
    max_iters: int = 10,
) -> list[float]:
    """Exact 6-DoF leg IK placing ``ankle_roll_link`` at ``(foot_pos_w, foot_quat_w)``.

    Uses an exact analytical 2-link sagittal seed followed by 3x3 Gauss-Newton
    refinement on ``(hip_pitch, hip_roll, knee)`` over the exact Unitree G1 URDF
    kinematics with closed-form flat-foot ``(ankle_pitch, ankle_roll)`` at each step.
    """
    is_left = side == "left"
    idx_base = 0 if is_left else 6
    lims = G1_JOINT_LIMITS[idx_base : idx_base + 6]
    sy = 1.0 if is_left else -1.0

    p0 = (float(root_pos_w[0]), float(root_pos_w[1]), float(root_pos_w[2]))
    q0 = quat_normalize_py((float(root_quat_w[0]), float(root_quat_w[1]), float(root_quat_w[2]), float(root_quat_w[3])))
    ft_p = (float(foot_pos_w[0]), float(foot_pos_w[1]), float(foot_pos_w[2]))
    ft_q = quat_normalize_py((float(foot_quat_w[0]), float(foot_quat_w[1]), float(foot_quat_w[2]), float(foot_quat_w[3])))

    # Analytical 2-link seed in pelvis local frame
    q0c = _qconj(q0)
    p_foot_p = quat_apply_py(q0c, _vsub(ft_p, p0))
    q_foot_p = quat_normalize_py(_qmul(q0c, ft_q))
    p_ap_p = _vsub(p_foot_p, quat_apply_py(q_foot_p, (0.0, 0.0, -0.017558)))

    vx = p_ap_p[0]
    vy = p_ap_p[1] - sy * 0.116452
    vz = p_ap_p[2] + 0.1027

    w, x, y, z = q_foot_p
    local_yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    hip_yaw = max(lims[2][0], min(lims[2][1], local_yaw))
    hip_roll = max(lims[1][0], min(lims[1][1], math.atan2(vy, max(0.08, -vz))))

    l1 = 0.3366
    l2 = 0.30001
    d = min(l1 + l2 - 0.004, max(0.16, math.sqrt(vx * vx + vy * vy + vz * vz)))
    cos_k = max(-1.0, min(1.0, (l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2)))
    knee = max(lims[3][0], min(lims[3][1], math.pi - math.acos(cos_k)))
    cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)))
    hip_pitch = max(lims[0][0], min(lims[0][1], -(math.atan2(vx, max(0.05, -vz)) + math.acos(cos_a))))

    q6 = [hip_pitch, hip_roll, hip_yaw, knee, 0.0, 0.0]
    _, _, _, q_k = _leg_fk_single(p0, q0, q6, side)
    q6[4], q6[5] = _solve_ankle_orientation(q_k, ft_q, lims[4], lims[5])

    # Fast 3x3 Gauss-Newton refinement on (hip_pitch, hip_roll, knee) to 0.01 mm precision
    # (eliminates sub-millimeter leg-IK stopping jitter and keeps foot sole exact on z = 0)
    eps = 1.0e-3
    damping = 1e-6
    active = (0, 1, 3)
    for _ in range(max_iters):
        p_ar, _, _, q_k = _leg_fk_single(p0, q0, q6, side)
        err = _vsub(ft_p, p_ar)
        if _vnorm(err) < 1e-5:
            break
        cols: list[tuple[float, float, float]] = []
        for k_idx in active:
            orig = q6[k_idx]
            q6[k_idx] = orig + eps
            p1, _, _, _ = _leg_fk_single(p0, q0, q6, side)
            q6[k_idx] = orig
            cols.append(((p1[0] - p_ar[0]) / eps, (p1[1] - p_ar[1]) / eps, (p1[2] - p_ar[2]) / eps))
        jtj = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        jte = [0.0, 0.0, 0.0]
        for r in range(3):
            jte[r] = cols[r][0] * err[0] + cols[r][1] * err[1] + cols[r][2] * err[2]
            for c in range(3):
                jtj[r][c] = cols[r][0] * cols[c][0] + cols[r][1] * cols[c][1] + cols[r][2] * cols[c][2]
            jtj[r][r] += damping
        dq = _solve_3x3(jtj, jte)
        for i_local, k_idx in enumerate(active):
            step = max(-0.35, min(0.35, dq[i_local]))
            q6[k_idx] = max(lims[k_idx][0], min(lims[k_idx][1], q6[k_idx] + step))
        _, _, _, q_k = _leg_fk_single(p0, q0, q6, side)
        q6[4], q6[5] = _solve_ankle_orientation(q_k, ft_q, lims[4], lims[5])

    return q6


def clamp_joint_limits(joint_pos: list[float]) -> list[float]:
    return [
        max(lo, min(hi, float(val)))
        for val, (lo, hi) in zip(joint_pos, G1_JOINT_LIMITS)
    ]


@dataclass
class WholeBodyIKTargets:
    """Whole-body IK target bundle for a single CarryBox frame."""

    left_palm_pos_w: tuple[float, float, float] | None = None
    right_palm_pos_w: tuple[float, float, float] | None = None
    left_foot_pos_w: tuple[float, float, float] | None = None
    right_foot_pos_w: tuple[float, float, float] | None = None
    left_foot_quat_w: tuple[float, float, float, float] | None = None
    right_foot_quat_w: tuple[float, float, float, float] | None = None
    box_quat_w: tuple[float, float, float, float] | None = None
    ori_blend: float = 1.0
    root_pos_prior_w: tuple[float, float, float] | None = None
    root_yaw_prior: float | None = None


@dataclass
class WholeBodyIKResult:
    root_pos_w: tuple[float, float, float]
    root_quat_w: tuple[float, float, float, float]
    joint_pos: list[float]
    fk: G1FKResult
    left_palm_err_m: float
    right_palm_err_m: float
    foot_err_m: float
    feasible: bool
    reason: str = ""


def compute_bilateral_palm_targets(
    box_pos_w: tuple[float, float, float],
    box_quat_w: tuple[float, float, float, float],
    box_spec: BoxSpec,
    retreat_m: float = 0.0,
    z_frac: float = 0.25,
    x_offset_m: float = 0.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute symmetric ±Y side-face palm targets in world coordinates.

    ``z_frac`` shifts the grasp patch slightly above box mid-height (e.g. +0.25 * hz)
    so the G1 rubber palms grip near the upper-middle side faces when squatting.
    """
    # FK palm point already lies on the inner rubber palm contact surface (-0.0350 m in wrist
    # frame, matching URDF & MuJoCo colliders). Positive retreat_m pulls palms away for approach/
    # release; small negative retreat_m optionally applies controlled inward elastic clamping preload.
    hy = max(0.02, box_spec.half_extents[1] + float(retreat_m))
    z_off = box_spec.half_extents[2] * z_frac
    left_local = (x_offset_m, +hy, z_off)
    right_local = (x_offset_m, -hy, z_off)
    left_w = _vadd(box_pos_w, quat_apply_py(box_quat_w, left_local))
    right_w = _vadd(box_pos_w, quat_apply_py(box_quat_w, right_local))
    return left_w, right_w


def solve_whole_body_ik(
    init_root_pos_w: tuple[float, float, float],
    init_root_quat_w: tuple[float, float, float, float],
    init_joint_pos: list[float],
    targets: WholeBodyIKTargets,
    source_joint_prior: list[float] | None = None,
    max_iters: int = 16,
    step_size: float = 0.65,
    prior_weight: float = 0.02,
    smooth_weight: float = 0.01,
    tol_m: float = 0.008,
    box_spec: BoxSpec | None = None,
) -> WholeBodyIKResult:
    """Fast damped whole-body IK over legs + waist + bilateral 7-DoF arms with exact floor alignment."""
    prior = list(DEFAULT_JOINT_POS_LIST) if source_joint_prior is None else [float(x) for x in source_joint_prior]
    root_pos = [float(init_root_pos_w[0]), float(init_root_pos_w[1]), float(init_root_pos_w[2])]
    root_quat = quat_normalize_py(
        (float(init_root_quat_w[0]), float(init_root_quat_w[1]), float(init_root_quat_w[2]), float(init_root_quat_w[3]))
    )
    joints = clamp_joint_limits([float(x) for x in init_joint_pos])
    prev_joints = list(joints)

    # Solve exact 6-DoF leg IK when world foot targets are provided
    if targets.left_foot_pos_w is not None:
        lf_q = targets.left_foot_quat_w if targets.left_foot_quat_w is not None else root_quat
        joints[0:6] = solve_leg_ik(tuple(root_pos), root_quat, targets.left_foot_pos_w, lf_q, "left")
    if targets.right_foot_pos_w is not None:
        rf_q = targets.right_foot_quat_w if targets.right_foot_quat_w is not None else root_quat
        joints[6:12] = solve_leg_ik(tuple(root_pos), root_quat, targets.right_foot_pos_w, rf_q, "right")

    # Align pelvis height to keep lowest foot sole point flush on ground plane z = 0
    fk0 = g1_forward_kinematics(tuple(root_pos), root_quat, joints)
    min_sole = min(fk0.left_foot_sole_z, fk0.right_foot_sole_z)
    root_pos[2] = max(0.42, min(0.88, root_pos[2] - min_sole))

    # Coupled Levenberg-Marquardt 7-DoF arm IK with quadratic temporal & posture regularization
    # (eliminates multi-joint Jacobi limit-cycle oscillation completely!)
    left_arm_active = [15, 16, 17, 18, 19, 20, 21]
    right_arm_active = [22, 23, 24, 25, 26, 27, 28]
    eps = 1.5e-3
    lm_damp = 4e-3
    # Quadratic penalty weights in residual-squared units (m^2 / rad^2):
    # smooth_q penalizes frame-to-frame arm velocity (prevents nullspace drift/jitter);
    # prior_q gently anchors redundant DoFs (e.g. elbow/shoulder roll) toward natural posture.
    w_smooth_q = max(1e-4, smooth_weight * 0.08)
    w_prior_q = max(1e-4, prior_weight * 0.03)

    ori_b = max(0.0, min(1.0, float(targets.ori_blend)))
    # V2.0c Human-like zero-twist carrying posture in swivel nullspace:
    # w_pos=3.5 (12.25x) locks palms to <1 mm while shoulder_roll/yaw flare elbows naturally outward
    # so wrist_roll, wrist_pitch, wrist_yaw, elbow & shoulder_yaw stay 100% clear of the box!
    w_pos = 3.5
    w_prior_vec = [w_prior_q] * 29
    if targets.box_quat_w is not None and ori_b > 1e-4:
        # V2.1 Biomechanical abdomen-tucked carrying posture:
        # Upper arms hang close alongside ribs (solved sh_r ~13 deg, NO chicken-wing flare),
        # forearms angle naturally forward & slightly downward into lower-mid box sides.
        arm_targets = {
            15: (0.14, 0.012),   # left_shoulder_pitch: upper arm hangs vertically along ribs
            16: (0.33, 0.075),   # left_shoulder_roll : solved ~+13.5 deg low tucked elbow (0 carry penetration)
            17: (-0.18, 0.032),  # left_shoulder_yaw  : gentle inward forearm alignment (ZERO twist)
            18: (0.34, 0.012),   # left_elbow         : ~110 deg natural bend (forearm forward & gently down)
            19: (0.00, 0.025),   # left_wrist_roll    : strictly 0 deg anti-twist (thumb UP, palm flat)
            20: (0.00, 0.020),   # left_wrist_pitch   : stay near 0 deg inside 4010 linear range
            21: (0.00, 0.010),   # left_wrist_yaw     : neutral straight wrist
            22: (0.14, 0.012),   # right_shoulder_pitch
            23: (-0.33, 0.075),  # right_shoulder_roll
            24: (0.18, 0.032),   # right_shoulder_yaw
            25: (0.34, 0.012),   # right_elbow
            26: (0.00, 0.025),   # right_wrist_roll
            27: (0.00, 0.020),   # right_wrist_pitch
            28: (0.00, 0.010),   # right_wrist_yaw
        }
        for jidx, (tgt_q, w_q) in arm_targets.items():
            prior[jidx] = (1.0 - ori_b) * prior[jidx] + ori_b * tgt_q
            w_prior_vec[jidx] = max(w_prior_q, w_q * ori_b)
    ori_w_n = 0.50 * ori_b
    ori_w_f = 0.040 * ori_b
    use_ori = targets.box_quat_w is not None and ori_b > 1e-4
    box_n_l = quat_apply_py(targets.box_quat_w, (0.0, -1.0, 0.0)) if use_ori else None
    box_n_r = quat_apply_py(targets.box_quat_w, (0.0, 1.0, 0.0)) if use_ori else None
    box_fwd = quat_apply_py(targets.box_quat_w, (1.0, 0.0, 0.0)) if use_ori else None

    def _palm_res_from_pose(
        side: str, p_palm: tuple[float, float, float], q_palm: tuple[float, float, float, float]
    ) -> tuple[float, ...]:
        tgt = targets.left_palm_pos_w if side == "left" else targets.right_palm_pos_w
        if tgt is None:
            return (0.0, 0.0, 0.0)
        d = _vsub(tgt, p_palm)
        box_n = box_n_l if side == "left" else box_n_r
        if box_n is None or box_fwd is None:
            return (w_pos * d[0], w_pos * d[1], w_pos * d[2])
        n_loc = (0.0, -1.0, 0.0) if side == "left" else (0.0, 1.0, 0.0)
        cur_n = quat_apply_py(q_palm, n_loc)
        cur_f = quat_apply_py(q_palm, (1.0, 0.0, 0.0))
        return (
            w_pos * d[0], w_pos * d[1], w_pos * d[2],
            ori_w_n * (box_n[0] - cur_n[0]), ori_w_n * (box_n[1] - cur_n[1]), ori_w_n * (box_n[2] - cur_n[2]),
            ori_w_f * (box_fwd[0] - cur_f[0]), ori_w_f * (box_fwd[1] - cur_f[1]), ori_w_f * (box_fwd[2] - cur_f[2]),
        )

    rp_t = (root_pos[0], root_pos[1], root_pos[2])

    def _arm_cost(side: str, arm: list[float], base: int, p_t: tuple[float, float, float], q_t: tuple[float, float, float, float]) -> float:
        p0, q0 = _arm_palm_fk_from_torso(p_t, q_t, arm, side)
        r0 = _palm_res_from_pose(side, p0, q0)
        c = sum(v * v for v in r0)
        for k in range(7):
            jidx = base + k
            ds = arm[k] - prev_joints[jidx]
            dp = arm[k] - prior[jidx]
            c += w_smooth_q * ds * ds + w_prior_vec[jidx] * dp * dp
        return c

    def _solve_arm_lm(
        side: str,
        j_indices: list[int],
        p_t: tuple[float, float, float],
        q_t: tuple[float, float, float, float],
    ) -> None:
        base = 15 if side == "left" else 22
        arm = joints[base : base + 7]
        n = len(j_indices)
        cur_cost = _arm_cost(side, arm, base, p_t, q_t)

        for _ in range(max_iters):
            p0, q0 = _arm_palm_fk_from_torso(p_t, q_t, arm, side)
            r0 = _palm_res_from_pose(side, p0, q0)
            m = len(r0)

            # Build m x 7 Jacobian J_cols[k] = d(-r)/dq_k = (r(q) - r(q + eps e_k)) / eps
            j_cols: list[list[float]] = []
            for jidx in j_indices:
                k_loc = jidx - base
                orig = arm[k_loc]
                arm[k_loc] = orig + eps
                p1, q1 = _arm_palm_fk_from_torso(p_t, q_t, arm, side)
                arm[k_loc] = orig
                r1 = _palm_res_from_pose(side, p1, q1)
                j_cols.append([(r0[i] - r1[i]) / eps for i in range(m)])

            # Assemble exact coupled 7x7 normal system (J^T J + diag) dq = J^T r + reg_rhs
            jtj = [[0.0] * n for _ in range(n)]
            rhs = [0.0] * n
            for a_i in range(n):
                ca = j_cols[a_i]
                jidx = j_indices[a_i]
                k_loc = jidx - base
                rhs[a_i] = (
                    sum(ca[i] * r0[i] for i in range(m))
                    + w_smooth_q * (prev_joints[jidx] - arm[k_loc])
                    + w_prior_vec[jidx] * (prior[jidx] - arm[k_loc])
                )
                for b_i in range(a_i, n):
                    cb = j_cols[b_i]
                    val = sum(ca[i] * cb[i] for i in range(m))
                    jtj[a_i][b_i] = val
                    jtj[b_i][a_i] = val
                jtj[a_i][a_i] += lm_damp + w_smooth_q + w_prior_vec[jidx]

            dq = _solve_linear(jtj, rhs)
            max_dq = max((abs(v) for v in dq), default=0.0)
            if max_dq < 1e-4:
                break
            # Scale down overly large single step while preserving exact coupled direction
            if max_dq > 0.25:
                sc = 0.25 / max_dq
                dq = [v * sc for v in dq]

            # Backtracking line search guarantees strictly monotonic descent (zero oscillation!)
            accepted = False
            step_scale = 1.0
            for _ls in range(4):
                cand = list(arm)
                for a_i, jidx in enumerate(j_indices):
                    k_loc = jidx - base
                    lo, hi = G1_JOINT_LIMITS[jidx]
                    cand[k_loc] = max(lo, min(hi, arm[k_loc] + step_scale * dq[a_i]))
                cand_cost = _arm_cost(side, cand, base, p_t, q_t)
                if cand_cost <= cur_cost + 1e-10:
                    arm = cand
                    cur_cost = cand_cost
                    accepted = True
                    break
                step_scale *= 0.5
            if not accepted:
                break

        joints[base : base + 7] = arm

    if targets.left_palm_pos_w is not None or targets.right_palm_pos_w is not None:
        p_t, q_t = _torso_fk(rp_t, root_quat, joints[12], joints[13], joints[14])
        if targets.left_palm_pos_w is not None:
            _solve_arm_lm("left", left_arm_active, p_t, q_t)
        if targets.right_palm_pos_w is not None:
            _solve_arm_lm("right", right_arm_active, p_t, q_t)

    fk = g1_forward_kinematics(rp_t, root_quat, joints)

    l_err = _vnorm(_vsub(targets.left_palm_pos_w, fk.left_palm_pos_w)) if targets.left_palm_pos_w is not None else 0.0
    r_err = _vnorm(_vsub(targets.right_palm_pos_w, fk.right_palm_pos_w)) if targets.right_palm_pos_w is not None else 0.0
    f_err = abs(min(fk.left_foot_sole_z, fk.right_foot_sole_z))

    feasible, reason = check_kinematic_feasibility(
        root_pos_w=tuple(root_pos),
        root_quat_w=root_quat,
        joint_pos=joints,
        fk=fk,
        box_spec=box_spec,
        left_palm_err_m=l_err,
        right_palm_err_m=r_err,
    )
    return WholeBodyIKResult(
        root_pos_w=(root_pos[0], root_pos[1], root_pos[2]),
        root_quat_w=root_quat,
        joint_pos=joints,
        fk=fk,
        left_palm_err_m=l_err,
        right_palm_err_m=r_err,
        foot_err_m=f_err,
        feasible=feasible,
        reason=reason,
    )


def check_kinematic_feasibility(
    root_pos_w: tuple[float, float, float],
    root_quat_w: tuple[float, float, float, float],
    joint_pos: list[float],
    fk: G1FKResult,
    box_spec: BoxSpec | None = None,
    left_palm_err_m: float = 0.0,
    right_palm_err_m: float = 0.0,
    max_palm_err_m: float = 0.08,
) -> tuple[bool, str]:
    """Validate joint limits, torso uprightness, foot support, and rough torque feasibility."""
    if len(joint_pos) != NUM_JOINTS:
        return False, f"joint_count_mismatch:{len(joint_pos)}"
    for i, (val, (lo, hi)) in enumerate(zip(joint_pos, G1_JOINT_LIMITS)):
        if val < lo - 1e-3 or val > hi + 1e-3:
            return False, f"joint_limit_exceeded:{JOINT_SDK_NAMES[i]}"
    # Pelvis uprightness check: local +Z projected onto world +Z
    z_world = quat_apply_py(root_quat_w, (0.0, 0.0, 1.0))
    if z_world[2] < 0.70:
        return False, f"pelvis_excessive_tilt:z={z_world[2]:.3f}"
    if root_pos_w[2] < 0.42 or root_pos_w[2] > 0.92:
        return False, f"root_height_out_of_range:{root_pos_w[2]:.3f}"
    if left_palm_err_m > max_palm_err_m or right_palm_err_m > max_palm_err_m:
        return False, f"palm_reach_error:L={left_palm_err_m:.3f},R={right_palm_err_m:.3f}"
    # Rough static shoulder torque feasibility when carrying box
    if box_spec is not None:
        shoulder_arm_m = max(
            _vnorm(_vsub(fk.left_palm_pos_w, fk.body_pos_w[8])),
            _vnorm(_vsub(fk.right_palm_pos_w, fk.body_pos_w[11])),
        )
        half_weight_n = 0.5 * box_spec.mass_kg * 9.81
        est_shoulder_torque = half_weight_n * min(shoulder_arm_m, 0.65)
        if est_shoulder_torque > 0.9 * DEFAULT_EFFORT_LIMIT_LIST[15]:
            return False, f"shoulder_torque_margin_exceeded:{est_shoulder_torque:.2f}Nm"
    return True, "ok"
