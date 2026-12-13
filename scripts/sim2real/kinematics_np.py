"""Pure-NumPy G1 29-DoF Forward Kinematics, Gravity Alignment & Sensor Extrinsics.

Zero dependency on PyTorch, MuJoCo, or ROS so the 50Hz onboard control loop and 30Hz
depth geometry process run natively on Jetson Orin NX (`Python 3.8 + NumPy`) in <0.15 ms.

Matches `sugar_rl/supermimic/urdf_kinematics.py` and `hoi_task.py` (`estimate_box_pose_b_from_palms`)
to floating-point precision (`< 1e-6`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


# -----------------------------------------------------------------------------
# Canonical 29-DoF Joint Orders (Unitree SDK DFS vs IsaacLab PhysX BFS)
# -----------------------------------------------------------------------------

G1_29DOF_SDK_JOINT_NAMES: list[str] = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Exact G1 29-DoF rev_1_0 kinematic tree:
# (parent, link, joint_or_None, pos_xyz, quat_wxyz, axis_xyz, lower_rad, upper_rad)
G1_29DOF_KINEMATIC_TREE: list[tuple] = [
    (None, "pelvis", None, (0.0, 0.0, 0.793), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0),
    ("pelvis", "pelvis_contour_link", None, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0),
    # Left leg (6 DoF)
    ("pelvis", "left_hip_pitch_link", "left_hip_pitch_joint", (0.0, 0.064452, -0.1027), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -2.5307, 2.8798),
    ("left_hip_pitch_link", "left_hip_roll_link", "left_hip_roll_joint", (0.0, 0.052, -0.030465), (0.996179, 0.0, -0.0873386, 0.0), (1.0, 0.0, 0.0), -0.5236, 2.9671),
    ("left_hip_roll_link", "left_hip_yaw_link", "left_hip_yaw_joint", (0.025001, 0.0, -0.12412), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -2.7576, 2.7576),
    ("left_hip_yaw_link", "left_knee_link", "left_knee_joint", (-0.078273, 0.0021489, -0.17734), (0.996179, 0.0, 0.0873386, 0.0), (0.0, 1.0, 0.0), -0.087267, 2.8798),
    ("left_knee_link", "left_ankle_pitch_link", "left_ankle_pitch_joint", (0.0, -9.4445e-05, -0.30001), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -0.87267, 0.5236),
    ("left_ankle_pitch_link", "left_ankle_roll_link", "left_ankle_roll_joint", (0.0, 0.0, -0.017558), (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -0.2618, 0.2618),
    # Right leg (6 DoF)
    ("pelvis", "right_hip_pitch_link", "right_hip_pitch_joint", (0.0, -0.064452, -0.1027), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -2.5307, 2.8798),
    ("right_hip_pitch_link", "right_hip_roll_link", "right_hip_roll_joint", (0.0, -0.052, -0.030465), (0.996179, 0.0, -0.0873386, 0.0), (1.0, 0.0, 0.0), -2.9671, 0.5236),
    ("right_hip_roll_link", "right_hip_yaw_link", "right_hip_yaw_joint", (0.025001, 0.0, -0.12412), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -2.7576, 2.7576),
    ("right_hip_yaw_link", "right_knee_link", "right_knee_joint", (-0.078273, -0.0021489, -0.17734), (0.996179, 0.0, 0.0873386, 0.0), (0.0, 1.0, 0.0), -0.087267, 2.8798),
    ("right_knee_link", "right_ankle_pitch_link", "right_ankle_pitch_joint", (0.0, 9.4445e-05, -0.30001), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -0.87267, 0.5236),
    ("right_ankle_pitch_link", "right_ankle_roll_link", "right_ankle_roll_joint", (0.0, 0.0, -0.017558), (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -0.2618, 0.2618),
    # Waist & Torso (3 DoF)
    ("pelvis", "waist_yaw_link", "waist_yaw_joint", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -2.618, 2.618),
    ("waist_yaw_link", "waist_roll_link", "waist_roll_joint", (-0.0039635, 0.0, 0.044), (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -0.52, 0.52),
    ("waist_roll_link", "torso_link", "waist_pitch_joint", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -0.52, 0.52),
    ("torso_link", "head_link", None, (0.0039635, 0.0, -0.044), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0),
    # Left arm (7 DoF + fixed rubber hand)
    ("torso_link", "left_shoulder_pitch_link", "left_shoulder_pitch_joint", (0.0039563, 0.10022, 0.24778), (0.990264, 0.139201, 1.38722e-05, -9.86868e-05), (0.0, 1.0, 0.0), -3.0892, 2.6704),
    ("left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_roll_joint", (0.0, 0.038, -0.013831), (0.990268, -0.139172, 0.0, 0.0), (1.0, 0.0, 0.0), -1.5882, 2.2515),
    ("left_shoulder_roll_link", "left_shoulder_yaw_link", "left_shoulder_yaw_joint", (0.0, 0.00624, -0.1032), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -2.618, 2.618),
    ("left_shoulder_yaw_link", "left_elbow_link", "left_elbow_joint", (0.015783, 0.0, -0.080518), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -1.0472, 2.0944),
    ("left_elbow_link", "left_wrist_roll_link", "left_wrist_roll_joint", (0.1, 0.00188791, -0.01), (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -1.97222, 1.97222),
    ("left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_pitch_joint", (0.038, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -1.61443, 1.61443),
    ("left_wrist_pitch_link", "left_wrist_yaw_link", "left_wrist_yaw_joint", (0.046, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -1.61443, 1.61443),
    ("left_wrist_yaw_link", "left_rubber_hand", None, (0.0415, 0.003, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0),
    # Right arm (7 DoF + fixed rubber hand)
    ("torso_link", "right_shoulder_pitch_link", "right_shoulder_pitch_joint", (0.0039563, -0.10021, 0.24778), (0.990264, -0.139201, 1.38722e-05, 9.86868e-05), (0.0, 1.0, 0.0), -3.0892, 2.6704),
    ("right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_roll_joint", (0.0, -0.038, -0.013831), (0.990268, 0.139172, 0.0, 0.0), (1.0, 0.0, 0.0), -2.2515, 1.5882),
    ("right_shoulder_roll_link", "right_shoulder_yaw_link", "right_shoulder_yaw_joint", (0.0, -0.00624, -0.1032), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -2.618, 2.618),
    ("right_shoulder_yaw_link", "right_elbow_link", "right_elbow_joint", (0.015783, 0.0, -0.080518), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -1.0472, 2.0944),
    ("right_elbow_link", "right_wrist_roll_link", "right_wrist_roll_joint", (0.1, -0.00188791, -0.01), (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -1.97222, 1.97222),
    ("right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_pitch_joint", (0.038, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -1.61443, 1.61443),
    ("right_wrist_pitch_link", "right_wrist_yaw_link", "right_wrist_yaw_joint", (0.046, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -1.61443, 1.61443),
    ("right_wrist_yaw_link", "right_rubber_hand", None, (0.0415, -0.003, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0),
]


def compute_isaaclab_bfs_joint_names() -> list[str]:
    children: dict[str | None, list[tuple]] = {}
    for row in G1_29DOF_KINEMATIC_TREE:
        children.setdefault(row[0], []).append(row)
    bfs_joints: list[str] = []
    q: deque[str | None] = deque([None])
    while q:
        parent = q.popleft()
        for row in children.get(parent, []):
            if row[2] is not None:
                bfs_joints.append(row[2])
            q.append(row[1])
    return bfs_joints


G1_ISAACLAB_BFS_JOINT_NAMES: list[str] = compute_isaaclab_bfs_joint_names()


def build_joint_permutation(src_names: Sequence[str], dst_names: Sequence[str]) -> np.ndarray:
    """Return index array `perm` such that `arr_dst = arr_src[..., perm]`."""
    src_map = {n: i for i, n in enumerate(src_names)}
    return np.asarray([src_map[n] for n in dst_names], dtype=np.int64)


# -----------------------------------------------------------------------------
# Pure-NumPy SO(3) / SE(3) & SUGAR 6D Rotation Helpers (`wxyz` convention)
# -----------------------------------------------------------------------------

def quat_normalize_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 1e-12, q / np.maximum(n, 1e-12), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))


def quat_conjugate_np(q: np.ndarray) -> np.ndarray:
    out = np.asarray(q, dtype=np.float64).copy()
    out[..., 1:] *= -1.0
    return out


def quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    qn = quat_normalize_np(q)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return np.stack(
        [
            np.stack([r00, r01, r02], axis=-1),
            np.stack([r10, r11, r12], axis=-1),
            np.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )


def rotmat_to_quat_np(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion `(w, x, y, z)` with `w >= 0`."""
    R = np.asarray(R, dtype=np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = quat_normalize_np(np.array([w, x, y, z], dtype=np.float64))
    if q[0] < 0.0:
        q = -q
    return q


def axis_angle_to_rotmat_np(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = ax / n
    c = math.cos(angle)
    s = math.sin(angle)
    ux, uy, uz = u[0], u[1], u[2]
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def rpy_to_rotmat_np(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def sugar_rot6d_from_rotmat_np(R: np.ndarray) -> np.ndarray:
    """Match `sugar_rot6d_from_mat` / `quat_to_6d_rotation_col`: `[r00, r01, r10, r11, r20, r21]`."""
    return np.array([R[0, 0], R[0, 1], R[1, 0], R[1, 1], R[2, 0], R[2, 1]], dtype=np.float64)


def sugar_rot6d_from_quat_np(q: np.ndarray) -> np.ndarray:
    return sugar_rot6d_from_rotmat_np(quat_to_rotmat_np(q))


def make_se3(R: np.ndarray, t: Sequence[float] | np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -(R.T @ t)
    return Ti


def subtract_frame_transforms_np(
    t01: np.ndarray,
    q01: np.ndarray,
    t02: np.ndarray,
    q02: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(t12, q12)` of frame 2 expressed in frame 1 (both `q01`, `q02` in `wxyz`)."""
    R01 = quat_to_rotmat_np(q01)
    t12 = R01.T @ (np.asarray(t02, dtype=np.float64) - np.asarray(t01, dtype=np.float64))
    q12 = quat_normalize_np(quat_mul_np(quat_conjugate_np(quat_normalize_np(q01)), quat_normalize_np(q02)))
    if q12[0] < 0.0:
        q12 = -q12
    return t12, q12


def gravity_alignment_rotmat(up_vec_in_frame: np.ndarray, forward_hint_in_frame: np.ndarray | None = None) -> np.ndarray:
    """Compute `R_g_frame` such that `R_g_frame @ up_vec_in_frame == [0, 0, +1]` and yaw aligns with `forward_hint`."""
    up = np.asarray(up_vec_in_frame, dtype=np.float64)
    un = float(np.linalg.norm(up))
    if un < 1e-9:
        return np.eye(3, dtype=np.float64)
    z_g_in_f = up / un  # World +Z expressed in `frame`

    fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64) if forward_hint_in_frame is None else np.asarray(forward_hint_in_frame, dtype=np.float64)
    x_proj = fwd - float(np.dot(fwd, z_g_in_f)) * z_g_in_f
    xn = float(np.linalg.norm(x_proj))
    if xn < 1e-6:
        alt = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_proj = np.cross(alt, z_g_in_f)
        xn = float(np.linalg.norm(x_proj))
    x_g_in_f = x_proj / max(xn, 1e-9)
    y_g_in_f = np.cross(z_g_in_f, x_g_in_f)
    y_g_in_f /= max(float(np.linalg.norm(y_g_in_f)), 1e-9)
    # Rows of `R_g_frame` are the basis vectors of `g` expressed in `frame`
    return np.stack([x_g_in_f, y_g_in_f, z_g_in_f], axis=0)


# -----------------------------------------------------------------------------
# Verified Unitree `G1_edu_u2` Sensor Extrinsics (from official URDF L547-576)
# -----------------------------------------------------------------------------

# d435_link relative to torso_link: xyz=(0.05762, 0.01753, 0.42987), rpy=(0, +0.83078, 0)
URDF_D435_POS_TORSO = np.array([0.05762, 0.01753, 0.42987], dtype=np.float64)
URDF_D435_RPY_TORSO = (0.0, 0.8307767239493009, 0.0)
T_TORSO_D435_LINK = make_se3(rpy_to_rotmat_np(*URDF_D435_RPY_TORSO), URDF_D435_POS_TORSO)

# RealSense optical frame (+Z forward, +X right, +Y down) -> URDF link (+X forward, +Y left, +Z up)
R_LINK_FROM_OPTICAL = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)
T_LINK_FROM_OPTICAL = make_se3(R_LINK_FROM_OPTICAL, (0.0, 0.0, 0.0))

# MuJoCo OpenGL camera frame (+X right, +Y up, -Z forward) -> URDF link (+X forward, +Y left, +Z up)
R_LINK_FROM_MUJOCO_CAM = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# mid360_link relative to torso_link in URDF: xyz=(0.00028, 0.00003, 0.41618), rpy=(0, +0.04014, 0)
# NOTE: URDF does NOT include physical upside-down roll=pi mounting; `T_TORSO_MID360_RAW` explicitly appends Rx(pi).
URDF_MID360_POS_TORSO = np.array([0.00028, 0.00003, 0.41618], dtype=np.float64)
URDF_MID360_RPY_TORSO = (0.0, 0.04014257279586958, 0.0)
T_TORSO_MID360_LINK = make_se3(rpy_to_rotmat_np(*URDF_MID360_RPY_TORSO), URDF_MID360_POS_TORSO)
R_X_PI = rpy_to_rotmat_np(math.pi, 0.0, 0.0)
T_TORSO_MID360_RAW_INVERTED = T_TORSO_MID360_LINK @ make_se3(R_X_PI, (0.0, 0.0, 0.0))

# Official Livox Mid-360 internal LiDAR-to-IMU translation offset (m) for FAST-LIO2 (`extrinsic_est_en: false`)
LIVOX_MID360_EXT_T_IMU = np.array([-0.011, -0.02329, 0.04412], dtype=np.float64)


def build_d435_optical_to_torso(
    calib_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0),
    calib_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    lens_offset_in_link_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Build `T_torso_from_depth_opt` including optional `rs2` lens offset (~15mm) and field calibration."""
    T_calib = make_se3(rpy_to_rotmat_np(*calib_rpy_rad), calib_xyz_m)
    T_lens = make_se3(np.eye(3, dtype=np.float64), lens_offset_in_link_m)
    return T_TORSO_D435_LINK @ T_calib @ T_lens @ T_LINK_FROM_OPTICAL


def mujoco_d435_camera_pose_in_torso() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(pos_in_torso, x_axis_in_torso, y_axis_in_torso)` for `<camera name='d435_depth' xyaxes=.../>`."""
    R_torso_mjcam = T_TORSO_D435_LINK[:3, :3] @ R_LINK_FROM_MUJOCO_CAM
    return URDF_D435_POS_TORSO.copy(), R_torso_mjcam[:, 0].copy(), R_torso_mjcam[:, 1].copy()


# -----------------------------------------------------------------------------
# Fast Pure-NumPy 29-DoF Forward Kinematics Engine
# -----------------------------------------------------------------------------

@dataclass
class OnboardKinematicsState:
    """Complete kinematic snapshot derived from 500Hz `LowState` (`q_sdk` + `pelvis` IMU)."""

    link_pos_pelvis: dict[str, np.ndarray]
    link_rot_pelvis: dict[str, np.ndarray]
    torso_pos_pelvis: np.ndarray
    torso_rot_pelvis: np.ndarray        # R_pelvis_from_torso
    R_g_pelvis: np.ndarray              # Gravity-aligned pelvis rotation (+Z strictly up)
    R_g_torso: np.ndarray               # Gravity-aligned torso rotation (+Z strictly up, +X torso horizontal forward)
    z_floor_in_g_torso: float           # Support-foot sole z coordinate in gravity-aligned torso frame (negative ~ -0.79m)
    pelvis_height_above_floor_m: float  # Support-leg FK `pel_z` (replaces mocap `root_pos_w[2]` for latch & safety)
    max_ankle_height_m: float           # Support-leg FK `max_ankle_z` (replaces mocap `max_ankle_z` for latch)
    palm_box_pos_b: np.ndarray          # (3,) `estimate_box_pose_b_from_palms` position in `torso_link`
    palm_box_quat_b: np.ndarray         # (4,) `wxyz` quaternion in `torso_link`
    palm_box_ori_6d: np.ndarray         # (6,) SUGAR column-wise 6D rotation in `torso_link`
    palm_span_m: float                  # Distance between left & right inner palm centers (m)
    arm_sphere_centers_torso: np.ndarray  # (N_spheres, 3) self-filtering spheres in `torso_link`


class G1NumpyKinematics:
    """Zero-PyTorch G1 29-DoF FK matching `FastTreeKinematics` and `SugarHOITask`."""

    # Calibrated constants for `v6.0` (`0.34x0.30x0.28m` V-cradle CarryBox: 1.36 cm median lifted accuracy vs 8.42 cm for legacy `[0.112, 0, 0.020]`)
    PALM_OFFSET_LEFT = np.array([0.1065, -0.019, 0.0], dtype=np.float64)
    PALM_OFFSET_RIGHT = np.array([0.1065, +0.019, 0.0], dtype=np.float64)
    DEFAULT_BOX_CENTER_FROM_PALM_MID = np.array([0.1054, 0.0, 0.0962], dtype=np.float64)
    FOOT_SOLE_Z_OFFSET = -0.035  # Bottom of G1 foot contact spheres/sole relative to `*_ankle_roll_link`

    # Left/right thigh & knee links so stooping down never mistakes robot's own knees (`z ~ 0.25-0.45m`) for the box!
    LEG_SELF_FILTER_LINKS: tuple[str, ...] = (
        "left_hip_yaw_link",
        "left_knee_link",
        "right_hip_yaw_link",
        "right_knee_link",
    )
    ARM_SELF_FILTER_LINKS: tuple[str, ...] = (
        "left_shoulder_yaw_link",
        "left_elbow_link",
        "left_wrist_pitch_link",
        "left_rubber_hand",
        "right_shoulder_yaw_link",
        "right_elbow_link",
        "right_wrist_pitch_link",
        "right_rubber_hand",
    )

    def __init__(
        self,
        box_center_from_palm_mid: tuple[float, float, float] | np.ndarray | None = None,
    ) -> None:
        self.box_center_from_palm_mid = (
            self.DEFAULT_BOX_CENTER_FROM_PALM_MID.copy()
            if box_center_from_palm_mid is None
            else np.asarray(box_center_from_palm_mid, dtype=np.float64).reshape(3)
        )
        self.sdk_name_to_idx = {n: i for i, n in enumerate(G1_29DOF_SDK_JOINT_NAMES)}
        self._nodes: list[tuple[str | None, str, int | None, np.ndarray, np.ndarray, np.ndarray]] = []
        self.joint_lower_sdk = np.zeros(29, dtype=np.float64)
        self.joint_upper_sdk = np.zeros(29, dtype=np.float64)

        for parent, link, jname, pos_xyz, quat_wxyz, axis_xyz, lower, upper in G1_29DOF_KINEMATIC_TREE:
            j_idx = self.sdk_name_to_idx[jname] if jname is not None else None
            if j_idx is not None:
                self.joint_lower_sdk[j_idx] = float(lower)
                self.joint_upper_sdk[j_idx] = float(upper)
            pos_np = np.zeros(3, dtype=np.float64) if parent is None else np.asarray(pos_xyz, dtype=np.float64)
            rot_np = np.eye(3, dtype=np.float64) if parent is None else quat_to_rotmat_np(np.asarray(quat_wxyz, dtype=np.float64))
            ax_np = np.asarray(axis_xyz, dtype=np.float64)
            self._nodes.append((parent, link, j_idx, pos_np, rot_np, ax_np))

    def forward_kinematics_in_pelvis(self, q_sdk: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Compute `(pos_in_pelvis, rot_in_pelvis)` for every link given 29-DoF `q_sdk`."""
        q = np.asarray(q_sdk, dtype=np.float64).reshape(29)
        pos_map: dict[str, np.ndarray] = {}
        rot_map: dict[str, np.ndarray] = {}
        for parent, link, j_idx, p_off, R_off, axis in self._nodes:
            if parent is None:
                pos_map[link] = np.zeros(3, dtype=np.float64)
                rot_map[link] = np.eye(3, dtype=np.float64)
                continue
            p_par = pos_map[parent]
            R_par = rot_map[parent]
            R_j = R_off @ axis_angle_to_rotmat_np(axis, float(q[j_idx])) if j_idx is not None else R_off
            pos_map[link] = p_par + R_par @ p_off
            rot_map[link] = R_par @ R_j
        return pos_map, rot_map

    def compute_state(
        self,
        q_sdk: np.ndarray,
        *,
        pelvis_quat_wxyz: np.ndarray | None = None,
        project_gravity_pelvis: np.ndarray | None = None,
    ) -> OnboardKinematicsState:
        """Compute full gravity-aligned torso kinematics, leg floor height, palm FK box pose & arm mask spheres."""
        pos_p, rot_p = self.forward_kinematics_in_pelvis(q_sdk)
        p_torso = pos_p["torso_link"]
        R_p_torso = rot_p["torso_link"]

        if project_gravity_pelvis is not None:
            g_pel = np.asarray(project_gravity_pelvis, dtype=np.float64).reshape(3)
            up_in_pelvis = -g_pel
        elif pelvis_quat_wxyz is not None:
            R_w_pel = quat_to_rotmat_np(np.asarray(pelvis_quat_wxyz, dtype=np.float64).reshape(4))
            up_in_pelvis = R_w_pel.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            up_in_pelvis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        R_g_pelvis = gravity_alignment_rotmat(up_in_pelvis, forward_hint_in_frame=np.array([1.0, 0.0, 0.0]))
        up_in_torso = R_p_torso.T @ up_in_pelvis
        R_g_torso = gravity_alignment_rotmat(up_in_torso, forward_hint_in_frame=np.array([1.0, 0.0, 0.0]))

        # Foot sole points in gravity-aligned pelvis & gravity-aligned torso frames (500Hz leg FK, zero LIO!)
        sole_local = np.array([0.035, 0.0, self.FOOT_SOLE_Z_OFFSET], dtype=np.float64)
        p_la_p = pos_p["left_ankle_roll_link"]
        p_ra_p = pos_p["right_ankle_roll_link"]
        p_lsole_p = p_la_p + rot_p["left_ankle_roll_link"] @ sole_local
        p_rsole_p = p_ra_p + rot_p["right_ankle_roll_link"] @ sole_local

        z_lsole_gp = float((R_g_pelvis @ p_lsole_p)[2])
        z_rsole_gp = float((R_g_pelvis @ p_rsole_p)[2])
        floor_z_gp = min(z_lsole_gp, z_rsole_gp)
        pelvis_h = float(-floor_z_gp)

        z_la_gp = float((R_g_pelvis @ p_la_p)[2]) - floor_z_gp
        z_ra_gp = float((R_g_pelvis @ p_ra_p)[2]) - floor_z_gp
        max_ankle_h = max(z_la_gp, z_ra_gp)

        p_lsole_t = R_p_torso.T @ (p_lsole_p - p_torso)
        p_rsole_t = R_p_torso.T @ (p_rsole_p - p_torso)
        z_floor_gt = min(float((R_g_torso @ p_lsole_t)[2]), float((R_g_torso @ p_rsole_t)[2]))

        # Bilateral palm FK box estimator (`hoi_task.py` L889-905 exact match)
        R_lw_p = rot_p["left_wrist_yaw_link"]
        R_rw_p = rot_p["right_wrist_yaw_link"]
        p_lpalm_p = pos_p["left_wrist_yaw_link"] + R_lw_p @ self.PALM_OFFSET_LEFT
        p_rpalm_p = pos_p["right_wrist_yaw_link"] + R_rw_p @ self.PALM_OFFSET_RIGHT
        p_mid_p = 0.5 * (p_lpalm_p + p_rpalm_p)
        diff_lr = p_lpalm_p - p_rpalm_p
        palm_span = float(np.linalg.norm(diff_lr))
        y_ax = diff_lr / max(palm_span, 1e-6)
        f_mid = 0.5 * (R_lw_p[:, 0] + R_rw_p[:, 0])
        z_ax = np.cross(f_mid, y_ax)
        z_ax /= max(float(np.linalg.norm(z_ax)), 1e-6)
        x_ax = np.cross(y_ax, z_ax)
        R_box_p = np.column_stack([x_ax, y_ax, z_ax])
        p_box_p = p_mid_p + R_box_p @ self.box_center_from_palm_mid

        palm_pos_b = R_p_torso.T @ (p_box_p - p_torso)
        R_box_b = R_p_torso.T @ R_box_p
        palm_quat_b = rotmat_to_quat_np(R_box_b)
        palm_ori_6d = sugar_rot6d_from_rotmat_np(R_box_b)

        # Arm + knee self-occlusion / self-filtering sphere centers in `torso_link`
        spheres_t: list[np.ndarray] = []
        for lk in self.ARM_SELF_FILTER_LINKS:
            spheres_t.append(R_p_torso.T @ (pos_p[lk] - p_torso))
        spheres_t.append(R_p_torso.T @ (p_lpalm_p - p_torso))
        spheres_t.append(R_p_torso.T @ (p_rpalm_p - p_torso))
        for lk in self.LEG_SELF_FILTER_LINKS:
            spheres_t.append(R_p_torso.T @ (pos_p[lk] - p_torso))

        return OnboardKinematicsState(
            link_pos_pelvis=pos_p,
            link_rot_pelvis=rot_p,
            torso_pos_pelvis=p_torso,
            torso_rot_pelvis=R_p_torso,
            R_g_pelvis=R_g_pelvis,
            R_g_torso=R_g_torso,
            z_floor_in_g_torso=z_floor_gt,
            pelvis_height_above_floor_m=pelvis_h,
            max_ankle_height_m=max_ankle_h,
            palm_box_pos_b=palm_pos_b,
            palm_box_quat_b=palm_quat_b,
            palm_box_ori_6d=palm_ori_6d,
            palm_span_m=palm_span,
            arm_sphere_centers_torso=np.stack(spheres_t, axis=0),
        )
