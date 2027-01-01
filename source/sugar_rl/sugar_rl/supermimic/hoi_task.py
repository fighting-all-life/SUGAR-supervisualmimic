"""Differentiable Whole-Body Human-Object Interaction (HOI) Task Layer for SuperMimic x SUGAR.

Unifies:
1. 84-D joint robot-object state representation & SE(2)-invariant world-model features / deltas
2. Zero-mismatch differentiable observation builders for:
   - Stage 1 `PrivilegedCfg` / `TeacherCfg` (890-D)
   - Stage 2 `TrackerCfg` (510-D, including differentiable 5-step proprioception history shift)
3. Exact SUGAR multi-term analytical rewards + expected contact rewards across all 6 tasks
   (`CarryBox`, `KickBox`, `PickBottle`, `PushBox`, `SitChair`, `StandBottle`)
4. Smooth sigmoid soft terminations matching SUGAR's 5 termination criteria for 32-step BPTT.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import torch
import torch.nn.functional as F
from torch import Tensor

from .rotations import (
    axis_angle_to_quat,
    heading_inv_rotmat,
    heading_rotmat,
    mat_mul,
    mat_mul_t,
    mat_t_mul,
    mat_t_vec,
    mat_vec,
    quat_apply_inverse,
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_to_axis_angle,
    quat_to_rotmat,
    rot6d_col,
    rotmat_error_magnitude,
    subtract_frame_transforms,
    sugar_anchor_vel_rotmat,
    sugar_anchor_vel_rotmat_from_mat,
    sugar_rot6d_from_mat,
    sugar_rot6d_from_quat,
    yaw_quat,
    yaw_rotmat_from_mat,
)
from .urdf_kinematics import (
    FKResult,
    FastTreeKinematics,
    SUGAR_EE_TERMINATION_BODY_NAMES,
    SUGAR_TRACKED_BODY_NAMES,
)

# -----------------------------------------------------------------------------
# Dimensions & constants
# -----------------------------------------------------------------------------

ROBOT_SDIM = 71        # pos(3) + quat(4) + q(29) + lin_vel(3) + ang_vel(3) + qd(29)
OBJ_SDIM = 13          # obj_pos(3) + obj_quat(4) + obj_lin_vel(3) + obj_ang_vel(3)
SDIM = ROBOT_SDIM + OBJ_SDIM  # 84

ROBOT_DELTA_DIM = 70   # dp_h_res(3) + dtheta_b_res(3) + dq_res(29) + dv_h(3) + dw_b(3) + dqd(29)
OBJ_DELTA_DIM = 12     # dobj_p_h_res(3) + dobj_theta_b_res(3) + dobj_v_h(3) + dobj_w_b(3)
DELTA_DIM = ROBOT_DELTA_DIM + OBJ_DELTA_DIM  # 82

WM_STATE_FEAT_DIM = 123  # robot(71) + obj_rel(16) + contact_pts_in_obj(21) + anticol_pts_in_obj(15)
WM_BOX_SDF_NUM_SPHERES = 15  # 7 upper (L/R palm, wrist, forearm, chest) + 8 lower (L/R knee, shin, forefoot, heel)
WM_BOX_SDF_DIM = 4 * WM_BOX_SDF_NUM_SPHERES  # 60: 15 spheres x [clearance_norm(1) + faded_normal_h(3)] to 6-DoF box
WM_STATE_FEAT_SDF_DIM = WM_STATE_FEAT_DIM + WM_BOX_SDF_DIM  # 183
WM_BOX_SDF_NUM_SPHERES_V22 = 18  # 15 base + 1 pelvis anterior + 2 L/R anterior thigh midpoints (full front envelope)
WM_BOX_SDF_DIM_V22 = 4 * WM_BOX_SDF_NUM_SPHERES_V22  # 72
WM_STATE_FEAT_SDF_DIM_V22 = WM_STATE_FEAT_DIM + WM_BOX_SDF_DIM_V22  # 195
TERM_FEAT_DIM = 9        # [d_anc_pos(1), d_anc_ori(1), ee_err(4), d_obj_pos(1), d_obj_ori(1), ref_anc_z(1)]
CONTACT_DIM = 5          # [hoi_obj, feet_obj, left_foot_gnd, right_foot_gnd, undesired]

# Indices inside `SUGAR_TRACKED_BODY_NAMES` for key anti-collision links:
# [7]=torso_link, [9]=left_elbow_link, [10]=left_wrist_yaw_link, [12]=right_elbow_link, [13]=right_wrist_yaw_link
_WM_ANTICOL_TRACKED_INDICES: tuple[int, ...] = (7, 9, 10, 12, 13)
PROPRIO_STEP_DIM = 93    # ang_vel(3) + q_rel(29) + qd_rel(29) + last_action(29) + proj_grav(3)

PRIVILEGED_OBS_DIM = 890
TRACKER_OBS_DIM = 510
TRACKER_CMD_DIM = 36
HISTORY_LEN = 5
FUTURE_FRAMES = 8
# 4-substep (200Hz physics / 50Hz control) trapezoidal drift weight `(n + 1) / (2n) = 5/8 = 0.625`:
# reduces 1-step position integration residual std by ~35% vs pure 1.0*v_next while keeping zero-delta == v_0*dt.
SUBSTEP_DRIFT_W: float = 0.625

# Exact 18-term layout of SUGAR's 890-D `PrivilegedCfg` / `TeacherCfg` for startup verification
PRIVILEGED_OBS_SLICES: tuple[tuple[str, int, int], ...] = (
    ("joint_pos_vel_future", 0, 464),
    ("motion_anchor_pos_b_future", 464, 488),
    ("motion_anchor_ori_b_future", 488, 536),
    ("ref_obj_pos_b_future", 536, 560),
    ("ref_obj_ori_b_future", 560, 608),
    ("ref_obj_lin_vel_b_future", 608, 632),
    ("ref_obj_ang_vel_b_future", 632, 656),
    ("body_pos", 656, 698),
    ("body_ori", 698, 782),
    ("base_lin_vel", 782, 785),
    ("base_ang_vel", 785, 788),
    ("joint_pos_rel", 788, 817),
    ("joint_vel_rel", 817, 846),
    ("last_action", 846, 875),
    ("obj_pos_b", 875, 878),
    ("obj_ori_b", 878, 884),
    ("obj_lin_vel_b", 884, 887),
    ("obj_ang_vel_b", 887, 890),
)

# Physical domain randomization context vector xi:
# [robot_static_fric(1), robot_dyn_fric(1), obj_static_fric(1), obj_dyn_fric(1),
#  obj_mass_scale(1), joint_default_offset(29), torso_com_offset(3)] = 37
# Optional 38th channel (`XI_DELAY_DIM`): normalized causal actuator delay level (`delay_steps / 2.0`).
XI_DIM = 37
XI_DELAY_DIM = 38


@dataclass
class TaskRewardProfile:
    """Task- and stage-specific reward settings matching `sugar_rl/.../*_{refiner,tracker}_env_cfg.py`."""

    task_name: str
    hoi_mode: str                        # "hands" | "feet" | "sit"
    hoi_weight: float = 1.0
    undesired_weight: float = -0.1
    undesired_threshold: float = 1.0
    num_undesired_bodies: int = 26       # Overwritten by live ContactSensor body count in SugarEnvBridge
    feet_slide_weight: float = -0.5
    feet_air_time_weight: float = 1.5
    feet_air_time_threshold: float = 0.25
    avoid_feet_obj_weight: float = 0.0


TASK_PROFILES: dict[str, TaskRewardProfile] = {
    "CarryBox": TaskRewardProfile(
        "CarryBox",
        hoi_mode="hands",
        undesired_weight=-1.0,
        undesired_threshold=0.1,
        num_undesired_bodies=29,
        feet_slide_weight=-0.5,
    ),
    "PickBottle": TaskRewardProfile(
        "PickBottle", hoi_mode="hands", undesired_weight=-0.1, undesired_threshold=1.0, num_undesired_bodies=26
    ),
    "StandBottle": TaskRewardProfile(
        "StandBottle", hoi_mode="hands", undesired_weight=-0.1, undesired_threshold=1.0, num_undesired_bodies=24
    ),
    "PushBox": TaskRewardProfile(
        "PushBox",
        hoi_mode="hands",
        undesired_weight=-0.1,
        undesired_threshold=1.0,
        num_undesired_bodies=26,
        feet_slide_weight=-0.5,
        avoid_feet_obj_weight=1.0,
    ),
    "KickBox": TaskRewardProfile(
        "KickBox",
        hoi_mode="feet",
        undesired_weight=-0.1,
        undesired_threshold=1.0,
        num_undesired_bodies=28,
        feet_slide_weight=0.0,
    ),
    "SitChair": TaskRewardProfile(
        "SitChair", hoi_mode="sit", undesired_weight=-0.1, undesired_threshold=1.0, num_undesired_bodies=20
    ),
}


def resolve_task_profile(task_id_or_name: str, stage: str | None = None) -> TaskRewardProfile:
    """Extract independent task profile copy from Gym ID or name, accounting for Refiner vs Tracker diffs."""
    matched = TASK_PROFILES["CarryBox"]
    for key, prof in TASK_PROFILES.items():
        if key.lower() in task_id_or_name.lower():
            matched = prof
            break
    prof_copy = replace(matched)
    is_tracker = (stage == "tracker") or ("tracker" in task_id_or_name.lower())
    if prof_copy.task_name == "PushBox" and is_tracker:
        # `push_box_tracker_env_cfg.py` uses stronger undesired_contacts (-1.0, threshold=0.1) than Refiner
        prof_copy.undesired_weight = -1.0
        prof_copy.undesired_threshold = 0.1
    return prof_copy


# -----------------------------------------------------------------------------
# Reference trajectory data structures (env-origin normalized world frame)
# -----------------------------------------------------------------------------

@dataclass
class RefFrame:
    """Single-frame reference targets at control step `t` for batch `B`."""

    joint_pos: Tensor         # (B, 29)
    joint_vel: Tensor         # (B, 29)
    body_pos_w: Tensor        # (B, 14, 3)
    body_quat_w: Tensor       # (B, 14, 4)
    body_lin_vel_w: Tensor    # (B, 14, 3)
    body_ang_vel_w: Tensor    # (B, 14, 3)
    obj_pos_w: Tensor         # (B, 3)
    obj_quat_w: Tensor        # (B, 4)
    obj_lin_vel_w: Tensor     # (B, 3)
    obj_ang_vel_w: Tensor     # (B, 3)
    contact_label: Tensor     # (B,) or (B, 1) float in {0.0, 1.0}
    body_rotmat_w: Tensor | None = None    # (B, 14, 3, 3) optional precomputed rotation matrices
    obj_rotmat_w: Tensor | None = None     # (B, 3, 3) optional precomputed object rotation matrix
    o2b_pos_ref: Tensor | None = None      # (B, 14, 3) optional precomputed obj pos in each tracked body frame
    o2b_rotmat_ref: Tensor | None = None   # (B, 14, 3, 3) optional precomputed R_body^T @ R_obj
    anc_pg_z_ref: Tensor | None = None     # (B,) optional precomputed projected gravity Z in ref anchor frame

    def tracker_command_36(self) -> Tensor:
        """Build 36-D single-frame Tracker reference command `[q_ref(29), v_b(3), w_b(3), contact(1)]`."""
        if self.body_rotmat_w is not None:
            R_root_ref = self.body_rotmat_w[:, 0]
            v_b = mat_t_vec(R_root_ref, self.body_lin_vel_w[:, 0])
            w_b = mat_t_vec(R_root_ref, self.body_ang_vel_w[:, 0])
        else:
            root_q = self.body_quat_w[:, 0]
            v_b = quat_apply_inverse(root_q, self.body_lin_vel_w[:, 0])
            w_b = quat_apply_inverse(root_q, self.body_ang_vel_w[:, 0])
        c = self.contact_label.float().reshape(-1, 1)
        return torch.cat([self.joint_pos, v_b, w_b, c], dim=-1)


@dataclass
class RefFutureWindow:
    """8-frame lookahead window (`t, t+1, ..., t+7`) required by `PrivilegedCfg` / `TeacherCfg`."""

    joint_pos: Tensor         # (B, 8, 29)
    joint_vel: Tensor         # (B, 8, 29)
    anchor_pos_w: Tensor      # (B, 8, 3)
    anchor_quat_w: Tensor     # (B, 8, 4)
    obj_pos_w: Tensor         # (B, 8, 3)
    obj_quat_w: Tensor        # (B, 8, 4)
    obj_lin_vel_w: Tensor     # (B, 8, 3)
    obj_ang_vel_w: Tensor     # (B, 8, 3)
    anchor_rotmat_w: Tensor | None = None  # (B, 8, 3, 3) optional precomputed anchor rotation matrices
    obj_rotmat_w: Tensor | None = None     # (B, 8, 3, 3) optional precomputed object rotation matrices


@dataclass
class TrackerHistoryState:
    """5-step rolling proprioceptive history (`t-4 .. t`) for `TrackerCfg`."""

    base_ang_vel: Tensor      # (B, 5, 3)
    joint_pos_rel: Tensor     # (B, 5, 29)
    joint_vel_rel: Tensor     # (B, 5, 29)
    actions: Tensor           # (B, 5, 29)
    project_gravity: Tensor   # (B, 5, 3)
    is_noisy: bool = False    # True when noise was already sampled per entry upon queue push

    def detach(self) -> "TrackerHistoryState":
        return TrackerHistoryState(
            base_ang_vel=self.base_ang_vel.detach(),
            joint_pos_rel=self.joint_pos_rel.detach(),
            joint_vel_rel=self.joint_vel_rel.detach(),
            actions=self.actions.detach(),
            project_gravity=self.project_gravity.detach(),
            is_noisy=self.is_noisy,
        )


# -----------------------------------------------------------------------------
# Differentiable HOI Task Engine
# -----------------------------------------------------------------------------

def build_g1_mirror_maps(
    joint_names: list[str] | tuple[str, ...],
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Build exact XZ-plane (Y -> -Y) reflection permutation & sign tensors for any 29-DoF G1 joint order.

    Under XZ-plane reflection:
      - `left_*` <-> `right_*`, `waist_*` -> itself
      - Y-axis joints (`pitch`, `knee`, `elbow`) keep sign (+1.0)
      - X/Z-axis joints (`roll`, `yaw`) flip sign (-1.0)
    """
    name_to_idx = {n: i for i, n in enumerate(joint_names)}
    perm: list[int] = []
    sign: list[float] = []
    for n in joint_names:
        if n.startswith("left_"):
            partner = "right_" + n[len("left_"):]
        elif n.startswith("right_"):
            partner = "left_" + n[len("right_"):]
        else:
            partner = n
        if partner not in name_to_idx:
            raise KeyError(f"Mirror partner '{partner}' for joint '{n}' not found in joint_names.")
        perm.append(name_to_idx[partner])
        if ("roll" in n) or ("yaw" in n):
            sign.append(-1.0)
        else:
            # pitch, knee, elbow all rotate about local +Y axis -> axial mirror sign is +1
            sign.append(1.0)
    return (
        torch.tensor(perm, dtype=torch.long, device=device),
        torch.tensor(sign, dtype=torch.float32, device=device),
    )


class SugarHOITask:
    """Pure-PyTorch differentiable task layer bridging SuperMimic WM-BPTT and SUGAR."""

    def __init__(
        self,
        fk: FastTreeKinematics,
        task_name_or_id: str = "CarryBox",
        step_dt: float = 0.02,
        pos_term_temp: float = 0.03,
        ori_term_temp: float = 0.08,
        stage: str | None = None,
        torso_sway_weight: float = 0.0,
        stand_still_weight: float = 0.0,
        flat_feet_weight: float = 0.0,
        cmd_noise_scale: float = 1.0,
        palm_slip_weight: float = 0.35,
        use_box_sdf: bool = False,
        box_sdf_probes: int = WM_BOX_SDF_NUM_SPHERES,
        box_half_extents: tuple[float, float, float] = (0.17, 0.15, 0.14),
        history_len: int = HISTORY_LEN,
        load_acc_weight: float = 0.0,
        load_tilt_weight: float = 0.0,
        load_vz_weight: float = 0.0,
        palm_sym_weight: float = 0.0,
        wrist_sat_weight: float = 0.0,
        upper_smooth_mult: float = 1.0,
        upper_posture_weight: float = 0.0,
        posture_huber_delta: float = 0.45,
        asym_backlean_scale: float = 1.0,
        asym_backlean_margin_rad: float = 0.069813,
        lower_posture_weight: float = 0.0,
        elbow_pos_weight: float = 0.0,
        leg_clearance_weight: float = 0.0,
        leg_clearance_margin: float = 0.05,
        leg_lat_corridor_weight: float = 0.0,
        leg_lat_foot_margin: float = 0.14,
        leg_lat_knee_margin: float = 0.13,
        leg_turn_boost: float = 0.0,
        leg_toe_in_weight: float = 0.0,
    ) -> None:
        self.fk = fk
        self.profile = resolve_task_profile(task_name_or_id, stage=stage)
        self.step_dt = step_dt
        self.pos_term_temp = pos_term_temp
        self.ori_term_temp = ori_term_temp
        self.torso_sway_weight = float(torso_sway_weight)
        self.stand_still_weight = float(stand_still_weight)
        self.flat_feet_weight = float(flat_feet_weight)
        self.cmd_noise_scale = float(cmd_noise_scale)
        self.palm_slip_weight = float(palm_slip_weight)
        self.load_acc_weight = float(load_acc_weight)
        self.load_tilt_weight = float(load_tilt_weight)
        self.load_vz_weight = float(load_vz_weight)
        self.palm_sym_weight = float(palm_sym_weight)
        self.wrist_sat_weight = float(wrist_sat_weight)
        self.upper_smooth_mult = float(upper_smooth_mult)
        self.upper_posture_weight = float(upper_posture_weight)
        self.posture_huber_delta = max(0.05, float(posture_huber_delta))
        self.asym_backlean_scale = max(1.0, float(asym_backlean_scale))
        self.asym_backlean_margin_rad = max(0.0, float(asym_backlean_margin_rad))
        self.lower_posture_weight = max(0.0, float(lower_posture_weight))
        self.elbow_pos_weight = float(elbow_pos_weight)
        self.leg_clearance_weight = float(leg_clearance_weight)
        self.leg_clearance_margin = float(leg_clearance_margin)
        self.leg_lat_corridor_weight = float(leg_lat_corridor_weight)
        self.leg_lat_foot_margin = float(leg_lat_foot_margin)
        self.leg_lat_knee_margin = float(leg_lat_knee_margin)
        self.leg_turn_boost = float(leg_turn_boost)
        self.leg_toe_in_weight = float(leg_toe_in_weight)
        self.use_box_sdf = bool(use_box_sdf)
        self.history_len = max(1, int(history_len))
        self.anchor_idx = fk.anchor_tracked_idx  # 7 (`torso_link`)
        self.ee_indices = [SUGAR_TRACKED_BODY_NAMES.index(n) for n in SUGAR_EE_TERMINATION_BODY_NAMES]
        dev = fk.default_joint_pos.device
        self._box_half = torch.tensor(box_half_extents, dtype=torch.float32, device=dev)
        self._sdf_sphere_radii_18 = torch.tensor(
            [
                # Upper body (7): L/R palm, L/R wrist_yaw, L/R forearm midpoint, torso chest
                0.030, 0.030, 0.035, 0.035, 0.045, 0.045, 0.110,
                # Lower body (8): L/R knee (patella), L/R shin midpoint, L/R forefoot (toe), L/R heel
                0.055, 0.055, 0.045, 0.045, 0.028, 0.028, 0.028, 0.028,
                # V2.2 full front envelope (+3 -> 18): pelvis anterior shell + L/R anterior thigh midpoint
                0.095, 0.070, 0.070,
            ],
            dtype=torch.float32,
            device=dev,
        )
        self.box_sdf_probes: int = WM_BOX_SDF_NUM_SPHERES
        self.wm_box_sdf_dim: int = WM_BOX_SDF_DIM
        self.wm_state_feat_dim: int = WM_STATE_FEAT_DIM
        self._sdf_sphere_radii: Tensor = self._sdf_sphere_radii_18[:WM_BOX_SDF_NUM_SPHERES]
        self.set_box_sdf_probes(box_sdf_probes)
        self._chest_local_offset = torch.tensor([0.06, 0.0, 0.08], dtype=torch.float32, device=dev)
        # V2.2 pelvis anterior shell offset in `pelvis` frame (idx 0) & anterior thigh offset in `*_hip_roll_link` (idx [1, 4])
        self._pelvis_local_offset = torch.tensor([0.040, 0.0, -0.020], dtype=torch.float32, device=dev)
        self._thigh_local_offset = torch.tensor([0.035, 0.0, 0.0], dtype=torch.float32, device=dev)
        # Anterior patella cap offset in `*_knee_link` frame (idx [2, 5])
        self._knee_local_offset = torch.tensor([0.025, 0.0, -0.020], dtype=torch.float32, device=dev)
        # Forefoot (toe) and heel offsets in `*_ankle_roll_link` frame (idx [3, 6], sole x in [-0.05..+0.12], z=-0.035)
        self._forefoot_local_offset = torch.tensor([0.092, 0.0, -0.015], dtype=torch.float32, device=dev)
        self._heel_local_offset = torch.tensor([-0.032, 0.0, -0.015], dtype=torch.float32, device=dev)
        # V2.2 STL-calibrated G1 inter-leg collision capsule geometry (thigh=0.052m, shin=0.042m, foot=0.038m)
        # Foot STL `left_ankle_roll_link.STL` spans x=[-0.066,+0.142], y=[-0.038,+0.038] -> exact heel/toe endpoints:
        self._leg_heel_local_offset = torch.tensor([-0.028, 0.0, -0.015], dtype=torch.float32, device=dev)
        self._leg_toe_local_offset = torch.tensor([0.104, 0.0, -0.015], dtype=torch.float32, device=dev)
        _leg_r = torch.tensor([0.052, 0.042, 0.038], dtype=torch.float32, device=dev)
        self._leg_capsule_r_sum = (_leg_r[:, None] + _leg_r[None, :]).reshape(9)
        # Left / right inner rubber-palm contact centers relative to wrist_yaw_link (tracked indices [10, 13])
        self._palm_local_offset_from_wrist = torch.tensor(
            [[0.1065, -0.019, 0.0], [0.1065, 0.019, 0.0]],
            dtype=torch.float32,
            device=dev,
        )
        # Calibrated box-center offset from bilateral palm midpoint in box local frame `(-x_off, 0, -z_off)`
        self._box_center_from_palm_mid = torch.tensor([0.112, 0.0, 0.020], dtype=torch.float32, device=dev)
        # Extra Sim2Real hardware protection weights on G1 parallel `ankle_roll` & 5 N*m `4010` wrist pitch/yaw motors
        extra_tau_w = [
            3.0 if ("ankle_roll" in jn or "wrist_pitch" in jn or "wrist_yaw" in jn) else 0.0
            for jn in fk.env_joint_names
        ]
        extra_rate_w = [
            1.2 if ("ankle_roll" in jn) else (1.5 if ("wrist_pitch" in jn or "wrist_yaw" in jn) else 0.0)
            for jn in fk.env_joint_names
        ]
        self._extra_torque_weights = torch.tensor(extra_tau_w, dtype=torch.float32, device=dev).unsqueeze(0)
        self._extra_rate_weights = torch.tensor(extra_rate_w, dtype=torch.float32, device=dev).unsqueeze(0)
        # V2.0 upper-body + waist (17-DoF) mask for decoupled contact smoothing & 4010 wrist saturation protection
        upper_mask = [
            1.0 if ("waist" in jn or "shoulder" in jn or "elbow" in jn or "wrist" in jn) else 0.0
            for jn in fk.env_joint_names
        ]
        wrist_4010_mask = [
            1.0 if ("wrist_pitch" in jn or "wrist_yaw" in jn) else 0.0
            for jn in fk.env_joint_names
        ]
        self._upper_joint_mask = torch.tensor(upper_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        self._wrist_4010_mask = torch.tensor(wrist_4010_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        # V2.2 lower-body-only (12 leg DoF) mask for reparameterized BPTT execution noise (strictly 0 on arms/wrists/waist)
        loco_mask = [
            1.0 if ("hip" in jn or "knee" in jn or "ankle" in jn) else 0.0
            for jn in fk.env_joint_names
        ]
        self._loco_noise_mask = torch.tensor(loco_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        # V2.2 non-saturating upper-body + waist posture fidelity weights (legs, waist_yaw & wrists stay 0.0 for compliance!)
        posture_w = []
        for jn in fk.env_joint_names:
            if jn == "waist_pitch_joint":
                posture_w.append(2.0)
            elif jn == "waist_roll_joint":
                posture_w.append(1.0)
            elif "shoulder_pitch" in jn:
                posture_w.append(1.5)
            elif "shoulder_roll" in jn:
                posture_w.append(1.2)
            elif "shoulder_yaw" in jn:
                posture_w.append(0.8)
            elif "elbow" in jn:
                posture_w.append(2.0)
            else:
                posture_w.append(0.0)
        self._posture_joint_weights = torch.tensor(posture_w, dtype=torch.float32, device=dev).unsqueeze(0)
        # V3.1 Plan-2 opt-in mild lower-body posture weights (hip_pitch + knee only; ankles & hip_roll/yaw stay 0.0)
        lower_posture_w = []
        for jn in fk.env_joint_names:
            if "hip_pitch" in jn:
                lower_posture_w.append(1.0)
            elif "knee" in jn:
                lower_posture_w.append(1.2)
            else:
                lower_posture_w.append(0.0)
        self._lower_posture_joint_weights = torch.tensor(lower_posture_w, dtype=torch.float32, device=dev).unsqueeze(0)
        self._mirror_perm_q, self._mirror_sign_q = build_g1_mirror_maps(fk.env_joint_names, device=dev)
        self._mirror_vel_sign = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float32, device=dev)
        self._mirror_ang_sign = torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32, device=dev)

    def set_box_sdf_probes(self, num_probes: int) -> None:
        """Configure analytical 6-DoF box SDF probe count (`15` = 183-D V2.1, `18` = 195-D V2.2 pelvis+thighs)."""
        n = int(num_probes)
        if n not in (WM_BOX_SDF_NUM_SPHERES, WM_BOX_SDF_NUM_SPHERES_V22):
            raise ValueError(
                f"Unsupported box_sdf_probes={n}; expected {WM_BOX_SDF_NUM_SPHERES} or {WM_BOX_SDF_NUM_SPHERES_V22}."
            )
        self.box_sdf_probes = n
        self.wm_box_sdf_dim = 4 * n
        self._sdf_sphere_radii = self._sdf_sphere_radii_18[:n]
        self.wm_state_feat_dim = (WM_STATE_FEAT_DIM + self.wm_box_sdf_dim) if self.use_box_sdf else WM_STATE_FEAT_DIM

    def to(self, device: torch.device | str) -> "SugarHOITask":
        """Move all internal task constant buffers onto `device` (used by 2-GPU async pipeline)."""
        dev = torch.device(device)
        self._box_half = self._box_half.to(dev)
        self._sdf_sphere_radii_18 = self._sdf_sphere_radii_18.to(dev)
        self._sdf_sphere_radii = self._sdf_sphere_radii_18[: self.box_sdf_probes]
        self._chest_local_offset = self._chest_local_offset.to(dev)
        self._pelvis_local_offset = self._pelvis_local_offset.to(dev)
        self._thigh_local_offset = self._thigh_local_offset.to(dev)
        self._knee_local_offset = self._knee_local_offset.to(dev)
        self._forefoot_local_offset = self._forefoot_local_offset.to(dev)
        self._heel_local_offset = self._heel_local_offset.to(dev)
        self._leg_heel_local_offset = self._leg_heel_local_offset.to(dev)
        self._leg_toe_local_offset = self._leg_toe_local_offset.to(dev)
        self._leg_capsule_r_sum = self._leg_capsule_r_sum.to(dev)
        self._palm_local_offset_from_wrist = self._palm_local_offset_from_wrist.to(dev)
        self._box_center_from_palm_mid = self._box_center_from_palm_mid.to(dev)
        self._extra_torque_weights = self._extra_torque_weights.to(dev)
        self._extra_rate_weights = self._extra_rate_weights.to(dev)
        self._upper_joint_mask = self._upper_joint_mask.to(dev)
        self._wrist_4010_mask = self._wrist_4010_mask.to(dev)
        self._loco_noise_mask = self._loco_noise_mask.to(dev)
        self._posture_joint_weights = self._posture_joint_weights.to(dev)
        self._lower_posture_joint_weights = self._lower_posture_joint_weights.to(dev)
        self._mirror_perm_q = self._mirror_perm_q.to(dev)
        self._mirror_sign_q = self._mirror_sign_q.to(dev)
        self._mirror_vel_sign = self._mirror_vel_sign.to(dev)
        self._mirror_ang_sign = self._mirror_ang_sign.to(dev)
        return self

    def compute_posture_penalty(
        self,
        q_next: Tensor,
        ref_q: Tensor,
        pel_rotmat_w: Tensor,
        ref_pel_rotmat_w: Tensor,
        anc_rotmat_w: Tensor,
        ref_anc_rotmat_w: Tensor,
    ) -> Tensor:
        """Compute V2.2/V3.1 Plan-2 non-saturating upper/lower posture & asymmetric backward-lean penalty.

        Uses fixed reference amplitude `0.45^2` with configurable Huber knee `posture_huber_delta`:
        - At `posture_huber_delta=0.45, asym_backlean_scale=1.0, lower_posture_weight=0.0`: bit-identical to V2.2/V3.1.
        - Tightening `posture_huber_delta` (e.g. `0.20 rad` ~= 11.5 deg) sharpens posture tracking (~4x at 15 deg)
          while retaining a bounded linear Pseudo-Huber tail.
        - `asym_backlean_scale > 1.0` (e.g. `2.5`) adds asymmetric backward-lean resistance whenever
          `torso_pitch < ref_torso_pitch - asym_backlean_margin_rad` (default 4 deg deadzone), without affecting squatting.
        - `lower_posture_weight > 0.0` (e.g. `0.35`) adds mild `hip_pitch`/`knee` fidelity to prevent empty-walk knee slump.
        """
        total_pen = torch.zeros(q_next.shape[0], dtype=q_next.dtype, device=q_next.device)
        delta_q = self.posture_huber_delta
        ref_amp_sq = 0.45 * 0.45

        if self.upper_posture_weight > 0.0:
            dq_post = q_next - ref_q
            huber_q = ref_amp_sq * (torch.sqrt(1.0 + (dq_post / delta_q) ** 2) - 1.0)
            pen_post_q = (self._posture_joint_weights * huber_q).sum(dim=-1)

            err_pel_tilt = ((pel_rotmat_w[:, 2, :2] - ref_pel_rotmat_w[:, 2, :2]) ** 2).sum(dim=-1)
            err_tor_tilt = ((anc_rotmat_w[:, 2, :2] - ref_anc_rotmat_w[:, 2, :2]) ** 2).sum(dim=-1)
            pen_post_tilt = ref_amp_sq * (
                2.0 * (torch.sqrt(1.0 + err_pel_tilt / (delta_q ** 2)) - 1.0)
                + 3.0 * (torch.sqrt(1.0 + err_tor_tilt / (delta_q ** 2)) - 1.0)
            )
            if self.asym_backlean_scale > 1.0:
                tor_pitch_rob = torch.atan2(
                    -anc_rotmat_w[:, 2, 0],
                    torch.sqrt(anc_rotmat_w[:, 2, 1] ** 2 + anc_rotmat_w[:, 2, 2] ** 2 + 1e-8),
                )
                tor_pitch_ref = torch.atan2(
                    -ref_anc_rotmat_w[:, 2, 0],
                    torch.sqrt(ref_anc_rotmat_w[:, 2, 1] ** 2 + ref_anc_rotmat_w[:, 2, 2] ** 2 + 1e-8),
                )
                # Backward lean => tor_pitch_rob < tor_pitch_ref
                backlean_excess = ((tor_pitch_ref - tor_pitch_rob) - self.asym_backlean_margin_rad).clamp_min(0.0)
                pen_post_tilt = pen_post_tilt + (self.asym_backlean_scale - 1.0) * 3.0 * ref_amp_sq * (
                    torch.sqrt(1.0 + (backlean_excess / delta_q) ** 2) - 1.0
                )
            total_pen = total_pen + self.upper_posture_weight * (pen_post_q + pen_post_tilt)

        if self.lower_posture_weight > 0.0:
            dq_low = q_next - ref_q
            huber_low = ref_amp_sq * (torch.sqrt(1.0 + (dq_low / delta_q) ** 2) - 1.0)
            pen_lower_q = (self._lower_posture_joint_weights * huber_low).sum(dim=-1)
            total_pen = total_pen + self.lower_posture_weight * pen_lower_q

        return total_pen

    # ------------------------------------------------------------------
    # V2.0 Exact XZ-Plane Left-Right Mirror Operators (for M3 Symmetry Loss)
    # ------------------------------------------------------------------

    @staticmethod
    def mirror_depth_img(
        depth_img: Tensor,
        *,
        cam_y_offset: float = 0.0,
        fx: float = 45.844,
        near: float = 0.28,
        far: float = 3.00,
    ) -> Tensor:
        """Horizontally reflect `(..., H, W)` normalized depth image under XZ-plane symmetry.

        When `cam_y_offset != 0.0` (e.g. G1 D435i optical center `y_cam = +0.01753 m` left of
        torso centerline), applies an exact depth-dependent horizontal parallax warp:
            `u_mir = u_flip + (2 * fx * y_cam) / d_m`
        using forward z-buffered splatting (closest surface wins at foreground edges) with
        backward-warped disocclusion fill, eliminating the ~2.5 px (~3.5 cm) mirror parallax bias
        that otherwise causes one-handed early grasp asymmetry.
        """
        d_flip = torch.flip(depth_img, dims=[-1])
        y_off = float(cam_y_offset)
        if abs(y_off) < 1e-7:
            return d_flip

        orig_shape = d_flip.shape
        H, W = int(orig_shape[-2]), int(orig_shape[-1])
        d4 = d_flip.reshape(-1, 1, H, W)
        N = d4.shape[0]
        dev, dt = d4.device, d4.dtype

        span = float(far - near)
        d_m = ((d4 + 0.5) * span + float(near)).clamp(min=float(near), max=float(far))  # (N, 1, H, W)
        delta_u = (2.0 * float(fx) * y_off) / d_m  # positive shift in pixel columns

        # 1. Backward warp baseline (smooth everywhere & exact for disoccluded background pixels)
        u_col = torch.arange(W, device=dev, dtype=dt) + 0.5
        v_row = torch.arange(H, device=dev, dtype=dt) + 0.5
        v_norm = (2.0 * v_row / float(H) - 1.0).view(1, H, 1).expand(N, H, W)
        u_src = (u_col.view(1, 1, 1, W) - delta_u).squeeze(1)  # (N, H, W)
        u_norm = 2.0 * u_src / float(W) - 1.0
        grid = torch.stack([u_norm, v_norm], dim=-1)
        bg_fill = F.grid_sample(d4, grid, mode="bilinear", padding_mode="border", align_corners=False)

        # 2. Exact forward z-buffered splat (`amin` in depth) so foreground box edges shift accurately
        u_dst = (torch.arange(W, device=dev, dtype=dt).view(1, 1, 1, W) + delta_u).squeeze(1)  # (N, H, W)
        u_lo = torch.floor(u_dst).long()
        u_hi = u_lo + 1
        d_src = d4.squeeze(1)  # (N, H, W)

        sentinel = torch.full((N, H, W), 1e4, device=dev, dtype=dt)
        zbuf = sentinel.clone()
        for u_idx in (u_lo, u_hi):
            in_b = (u_idx >= 0) & (u_idx < W)
            idx_c = u_idx.clamp(0, W - 1)
            val_c = torch.where(in_b, d_src, sentinel)
            zbuf.scatter_reduce_(2, idx_c, val_c, reduce="amin", include_self=True)

        out4 = torch.where(zbuf < 1e3, zbuf, bg_fill.squeeze(1)).unsqueeze(1)
        return out4.reshape(orig_shape)

    def mirror_action(self, action: Tensor) -> Tensor:
        """Mirror 29-DoF policy action / joint vector under XZ-plane reflection."""
        perm = self._mirror_perm_q.to(action.device)
        sign = self._mirror_sign_q.to(action.device, dtype=action.dtype)
        return action.index_select(-1, perm) * sign

    def mirror_cmd_36(self, cmd_36: Tensor) -> Tensor:
        """Mirror 36-D Tracker command `[q_ref(29), v_b(3), w_b(3), contact(1)]`."""
        q_m = self.mirror_action(cmd_36[..., :29])
        v_m = cmd_36[..., 29:32] * self._mirror_vel_sign.to(cmd_36.device, dtype=cmd_36.dtype)
        w_m = cmd_36[..., 32:35] * self._mirror_ang_sign.to(cmd_36.device, dtype=cmd_36.dtype)
        c_m = cmd_36[..., 35:36]
        return torch.cat([q_m, v_m, w_m, c_m], dim=-1)

    def mirror_pure_proprio_history(self, prop_hist: Tensor, history_len: int | None = None) -> Tensor:
        """Mirror field-grouped pure proprio history `(B, L * 93)`:
        `[base_ang_vel(L*3), joint_pos_rel(L*29), joint_vel_rel(L*29), actions(L*29), project_gravity(L*3)]`.
        """
        L = int(history_len) if history_len is not None else int(self.history_len)
        B = prop_hist.shape[0]
        assert prop_hist.shape[-1] == L * PROPRIO_STEP_DIM, (
            f"Expected proprio dim {L * PROPRIO_STEP_DIM}, got {prop_hist.shape[-1]}"
        )
        i0 = 0
        i1 = i0 + L * 3
        i2 = i1 + L * 29
        i3 = i2 + L * 29
        i4 = i3 + L * 29
        i5 = i4 + L * 3
        ang = prop_hist[:, i0:i1].reshape(B, L, 3) * self._mirror_ang_sign.to(prop_hist.device, dtype=prop_hist.dtype)
        q_rel = self.mirror_action(prop_hist[:, i1:i2].reshape(B, L, 29))
        qd_rel = self.mirror_action(prop_hist[:, i2:i3].reshape(B, L, 29))
        acts = self.mirror_action(prop_hist[:, i3:i4].reshape(B, L, 29))
        grav = prop_hist[:, i4:i5].reshape(B, L, 3) * self._mirror_vel_sign.to(prop_hist.device, dtype=prop_hist.dtype)
        return torch.cat(
            [ang.reshape(B, -1), q_rel.reshape(B, -1), qd_rel.reshape(B, -1), acts.reshape(B, -1), grav.reshape(B, -1)],
            dim=-1,
        )

    # ------------------------------------------------------------------
    # 1. State packing / unpacking & kinematics
    # ------------------------------------------------------------------

    @staticmethod
    def pack_state(
        root_pos: Tensor,
        root_quat: Tensor,
        q: Tensor,
        root_lin_vel: Tensor,
        root_ang_vel: Tensor,
        qd: Tensor,
        obj_pos: Tensor,
        obj_quat: Tensor,
        obj_lin_vel: Tensor,
        obj_ang_vel: Tensor,
    ) -> Tensor:
        return torch.cat(
            [
                root_pos,
                quat_normalize(root_quat),
                q,
                root_lin_vel,
                root_ang_vel,
                qd,
                obj_pos,
                quat_normalize(obj_quat),
                obj_lin_vel,
                obj_ang_vel,
            ],
            dim=-1,
        )

    @staticmethod
    def unpack_state(s_flat: Tensor) -> tuple[Tensor, ...]:
        root_pos = s_flat[..., 0:3]
        root_quat = quat_normalize(s_flat[..., 3:7])
        q = s_flat[..., 7:36]
        root_lin_vel = s_flat[..., 36:39]
        root_ang_vel = s_flat[..., 39:42]
        qd = s_flat[..., 42:71]
        obj_pos = s_flat[..., 71:74]
        obj_quat = quat_normalize(s_flat[..., 74:78])
        obj_lin_vel = s_flat[..., 78:81]
        obj_ang_vel = s_flat[..., 81:84]
        return (
            root_pos,
            root_quat,
            q,
            root_lin_vel,
            root_ang_vel,
            qd,
            obj_pos,
            obj_quat,
            obj_lin_vel,
            obj_ang_vel,
        )

    def run_fk(
        self, s_flat: Tensor, with_quat: bool = True, with_anchor_quat: bool = True
    ) -> FKResult:
        root_pos, root_quat, q, root_v, root_w, qd, _, _, _, _ = self.unpack_state(s_flat)
        return self.fk(
            root_pos,
            root_quat,
            q,
            root_v,
            root_w,
            qd,
            ang_vel_in_world=True,
            with_quat=with_quat,
            with_anchor_quat=with_anchor_quat,
        )

    def effective_default_joint_pos(self, xi: Tensor | None = None) -> Tensor:
        """Return nominal default joint positions plus optional per-env calibration offset `xi[..., 5:34]`."""
        q_def = self.fk.default_joint_pos
        if xi is not None:
            return q_def + xi[..., 5:34]
        return q_def

    def raw_action_to_setpoint(self, raw_action: Tensor, xi: Tensor | None = None) -> Tensor:
        """Convert policy raw action `a` to joint PD target `q_default_nominal (+ offset) + scale * a`."""
        return self.effective_default_joint_pos(xi) + self.fk.action_scale * raw_action

    # ------------------------------------------------------------------
    # 2. SE(2)-invariant world model features, delta integration & loss
    # ------------------------------------------------------------------

    def _compute_box_contact_sdf(
        self,
        fk_res: FKResult,
        obj_pos: Tensor,
        R_obj: Tensor,
        R_h_inv: Tensor,
        reach: float = 0.25,
    ) -> Tensor:
        """Differentiable 15-sphere (183-D) or 18-sphere (195-D) analytical OBB SDF adapted from SuperVisualMimic.

        Upper body (7): L/R rubber palm, L/R wrist_yaw, L/R forearm midpoints, torso chest.
        Lower body (8): L/R knee (patella), L/R shin midpoints, L/R forefoot (toe), L/R heel.
        V2.2 full front envelope (+3 when `box_sdf_probes == 18`): pelvis anterior shell, L/R anterior thigh midpoints.
        Returns `[clearance / reach (1), faded_outward_normal_in_heading_frame (3)]` per sphere.
        """
        B = obj_pos.shape[0]
        tp = fk_res.tracked_pos_w
        tm = fk_res.tracked_rotmat_w

        # Upper-body probes (7)
        palm_off = self._palm_local_offset_from_wrist.to(obj_pos.device).unsqueeze(0)
        palms_w = tp[:, [10, 13]] + mat_vec(tm[:, [10, 13]], palm_off)       # (B, 2, 3)
        wrists_w = tp[:, [10, 13]]                                           # (B, 2, 3)
        forearms_w = 0.5 * (tp[:, [9, 12]] + tp[:, [10, 13]])                # (B, 2, 3)
        chest_off = self._chest_local_offset.to(obj_pos.device).unsqueeze(0).expand(B, -1)
        chest_w = (fk_res.anchor_pos_w + mat_vec(fk_res.anchor_rotmat_w, chest_off)).unsqueeze(1)  # (B, 1, 3)

        # Lower-body probes (8): reuse already-computed knee [2, 5] & ankle_roll [3, 6] FK (zero extra FK)
        knee_off = self._knee_local_offset.to(obj_pos.device).view(1, 1, 3)
        knees_w = tp[:, [2, 5]] + mat_vec(tm[:, [2, 5]], knee_off)           # (B, 2, 3)
        shins_w = 0.5 * (tp[:, [2, 5]] + tp[:, [3, 6]])                      # (B, 2, 3)
        forefoot_off = self._forefoot_local_offset.to(obj_pos.device).view(1, 1, 3)
        forefeet_w = tp[:, [3, 6]] + mat_vec(tm[:, [3, 6]], forefoot_off)    # (B, 2, 3)
        heel_off = self._heel_local_offset.to(obj_pos.device).view(1, 1, 3)
        heels_w = tp[:, [3, 6]] + mat_vec(tm[:, [3, 6]], heel_off)           # (B, 2, 3)

        probe_list = [palms_w, wrists_w, forearms_w, chest_w, knees_w, shins_w, forefeet_w, heels_w]
        if self.box_sdf_probes >= WM_BOX_SDF_NUM_SPHERES_V22:
            # V2.2 full front envelope (+3): pelvis anterior shell [0] + L/R anterior thigh midpoint [1,4]-[2,5]
            pelvis_off = self._pelvis_local_offset.to(obj_pos.device).unsqueeze(0).expand(B, -1)
            pelvis_w = (tp[:, 0] + mat_vec(tm[:, 0], pelvis_off)).unsqueeze(1)  # (B, 1, 3)
            thigh_off = self._thigh_local_offset.to(obj_pos.device).view(1, 1, 3)
            thighs_w = 0.5 * (tp[:, [1, 4]] + tp[:, [2, 5]]) + mat_vec(tm[:, [1, 4]], thigh_off)  # (B, 2, 3)
            probe_list.extend([pelvis_w, thighs_w])

        centers_w = torch.cat(probe_list, dim=1)                             # (B, P, 3)
        p_loc = mat_t_vec(R_obj.unsqueeze(1), centers_w - obj_pos.unsqueeze(1))  # (B, P, 3)

        h = self._box_half.to(obj_pos.device).view(1, 1, 3)
        radii = self._sdf_sphere_radii.to(obj_pos.device).view(1, self.box_sdf_probes)
        q = p_loc.abs() - h                                                  # (B, P, 3)
        q_pos = q.clamp_min(0.0)
        d_out = torch.sqrt((q_pos * q_pos).sum(dim=-1) + 1e-12)              # (B, P) NaN-safe at 0
        q_max, q_argmax = q.max(dim=-1)
        d_in = q_max.clamp_max(0.0)
        sdf = d_out + d_in - radii                                           # (B, P)

        signs = torch.where(p_loc >= 0.0, 1.0, -1.0)
        n_out = signs * q_pos / torch.sqrt((q_pos * q_pos).sum(dim=-1, keepdim=True) + 1e-8)
        n_in = signs * F.one_hot(q_argmax, num_classes=3).to(dtype=p_loc.dtype)
        n_loc = torch.where((q_max > 0.0).unsqueeze(-1), n_out, n_in)        # (B, P, 3)

        R_h_obj = mat_mul(R_h_inv, R_obj)                                    # (B, 3, 3)
        n_h = mat_vec(R_h_obj.unsqueeze(1), n_loc)                           # (B, P, 3)

        inv_r = 1.0 / float(reach)
        c_norm = (sdf * inv_r).clamp(-1.0, 1.0).unsqueeze(-1)                # (B, P, 1)
        fade = (1.0 - sdf.clamp(0.0, float(reach)) * inv_r).unsqueeze(-1)    # (B, P, 1)
        return torch.cat([c_norm, n_h * fade], dim=-1).reshape(B, self.wm_box_sdf_dim)

    def state_features(
        self,
        s_flat: Tensor,
        fk_res: FKResult | None = None,
        obj_rotmat_w: Tensor | None = None,
    ) -> Tensor:
        """Extract 123-D (or 183-D with `use_box_sdf=True`) SE(2)-invariant feature vector for `JointWorldModel`."""
        if fk_res is None:
            fk_res = self.run_fk(s_flat, with_quat=False, with_anchor_quat=False)
        (
            root_pos,
            root_quat,
            q,
            root_v,
            root_w,
            qd,
            obj_pos,
            obj_quat,
            obj_v,
            obj_w,
        ) = self.unpack_state(s_flat)

        R_h_inv = heading_inv_rotmat(root_quat)         # (B, 3, 3)
        R_root = fk_res.root_rotmat_w if fk_res.root_rotmat_w is not None else quat_to_rotmat(root_quat)
        R_obj = obj_rotmat_w if obj_rotmat_w is not None else quat_to_rotmat(obj_quat)  # (B, 3, 3)

        # Robot features (71-D)
        z_root = root_pos[:, 2:3]
        rot6d_root = rot6d_col(mat_mul(R_h_inv, R_root))
        v_h = mat_vec(R_h_inv, root_v)
        w_h = mat_vec(R_h_inv, root_w)

        # Object features in robot heading frame + ground height (16-D)
        root_xy0 = torch.cat([root_pos[:, :2], torch.zeros_like(z_root)], dim=-1)
        obj_pos_h = mat_vec(R_h_inv, obj_pos - root_xy0)
        obj_rel_z = obj_pos[:, 2:3] - z_root
        rot6d_obj = rot6d_col(mat_mul(R_h_inv, R_obj))
        obj_v_h = mat_vec(R_h_inv, obj_v)
        obj_w_h = mat_vec(R_h_inv, obj_w)

        # 7 contact links + 5 torso/elbow/wrist anti-collision links expressed in object frame (21 + 15 = 36-D)
        anticol_pos_w = fk_res.tracked_pos_w[:, _WM_ANTICOL_TRACKED_INDICES]
        pts_w = torch.cat([fk_res.contact_pos_w, anticol_pos_w], dim=1)     # (B, 12, 3)
        rel_pts_w = pts_w - obj_pos.unsqueeze(1)
        rel_pts_obj = mat_t_vec(R_obj.unsqueeze(1), rel_pts_w).reshape(s_flat.shape[0], -1)

        parts = [
            z_root,
            rot6d_root,
            q,
            v_h,
            w_h,
            qd,
            obj_pos_h,
            obj_rel_z,
            rot6d_obj,
            obj_v_h,
            obj_w_h,
            rel_pts_obj,
        ]
        if self.use_box_sdf:
            parts.append(self._compute_box_contact_sdf(fk_res, obj_pos, R_obj, R_h_inv))
        return torch.cat(parts, dim=-1)

    @staticmethod
    def compute_state_delta(
        s_prev: Tensor, s_next: Tensor, dt: float = 0.02, drift_w: float = SUBSTEP_DRIFT_W
    ) -> Tensor:
        """Exact inverse of 4-substep trapezoidal semi-implicit `apply_delta` (`drift_w = 0.625`).

        Velocity residuals live in SE(2)/SO(3)-invariant frames (heading frame for linear velocity,
        body-local frame for angular velocity). Position and orientation residuals capture only the
        post-integration correction beyond `dt * ((1 - w) * v_prev + w * v_next)`, so zero output
        corresponds to exact first-order constant-velocity rigid-body + joint kinematics extrapolation.
        """
        lead_shape = s_prev.shape[:-1]
        sp = s_prev.reshape(-1, SDIM)
        sn = s_next.reshape(-1, SDIM)
        (
            p0, q0, j0, v0, w0, jd0,
            op0, oq0, ov0, ow0,
        ) = SugarHOITask.unpack_state(sp)
        (
            p1, q1, j1, v1, w1, jd1,
            op1, oq1, ov1, ow1,
        ) = SugarHOITask.unpack_state(sn)

        R_h_inv = heading_inv_rotmat(q0)
        R_r0 = quat_to_rotmat(q0)
        R_o0 = quat_to_rotmat(oq0)

        dv_h = mat_vec(R_h_inv, v1 - v0)
        w_r_b0 = mat_t_vec(R_r0, w0)
        w_r_b1 = mat_t_vec(R_r0, w1)
        dw_b = w_r_b1 - w_r_b0
        dqd = jd1 - jd0

        dobj_v_h = mat_vec(R_h_inv, ov1 - ov0)
        w_o_b0 = mat_t_vec(R_o0, ow0)
        w_o_b1 = mat_t_vec(R_o0, ow1)
        dobj_w_b = w_o_b1 - w_o_b0

        w0_c = 1.0 - drift_w
        v_drift = w0_c * v0 + drift_w * v1
        w_r_drift = w0_c * w_r_b0 + drift_w * w_r_b1
        jd_drift = w0_c * jd0 + drift_w * jd1
        ov_drift = w0_c * ov0 + drift_w * ov1
        w_o_drift = w0_c * w_o_b0 + drift_w * w_o_b1

        dp_h = mat_vec(R_h_inv, p1 - p0 - dt * v_drift)
        dtheta_b = quat_to_axis_angle(quat_mul(quat_conj(q0), q1)) - dt * w_r_drift
        dq = j1 - j0 - dt * jd_drift

        dobj_p_h = mat_vec(R_h_inv, op1 - op0 - dt * ov_drift)
        dobj_theta_b = quat_to_axis_angle(quat_mul(quat_conj(oq0), oq1)) - dt * w_o_drift

        delta = torch.cat(
            [dp_h, dtheta_b, dq, dv_h, dw_b, dqd, dobj_p_h, dobj_theta_b, dobj_v_h, dobj_w_b],
            dim=-1,
        )
        return delta.reshape(*lead_shape, DELTA_DIM)

    @staticmethod
    def apply_delta(
        s_flat: Tensor, delta: Tensor, dt: float = 0.02, drift_w: float = SUBSTEP_DRIFT_W
    ) -> Tensor:
        """4-substep trapezoidal semi-implicit integration (`0.375*v_0 + 0.625*v_1`) into next 84-D state."""
        lead_shape = s_flat.shape[:-1]
        sf = s_flat.reshape(-1, SDIM)
        df = delta.reshape(-1, DELTA_DIM)
        (
            root_pos,
            root_quat,
            q,
            root_v,
            root_w,
            qd,
            obj_pos,
            obj_quat,
            obj_v,
            obj_w,
        ) = SugarHOITask.unpack_state(sf)

        R_h = heading_rotmat(root_quat)
        R_r0 = quat_to_rotmat(root_quat)
        R_o0 = quat_to_rotmat(obj_quat)

        dp_h = df[:, 0:3]
        dtheta_b = df[:, 3:6]
        dq = df[:, 6:35]
        dv_h = df[:, 35:38]
        dw_b = df[:, 38:41]
        dqd = df[:, 41:70]

        dobj_p_h = df[:, 70:73]
        dobj_theta_b = df[:, 73:76]
        dobj_v_h = df[:, 76:79]
        dobj_w_b = df[:, 79:82]

        next_root_v = root_v + mat_vec(R_h, dv_h)
        w_r_b0 = mat_t_vec(R_r0, root_w)
        w_r_b1 = w_r_b0 + dw_b
        next_root_w = mat_vec(R_r0, w_r_b1)
        next_qd = qd + dqd

        next_obj_v = obj_v + mat_vec(R_h, dobj_v_h)
        w_o_b0 = mat_t_vec(R_o0, obj_w)
        w_o_b1 = w_o_b0 + dobj_w_b
        next_obj_w = mat_vec(R_o0, w_o_b1)

        w0_c = 1.0 - drift_w
        v_drift = w0_c * root_v + drift_w * next_root_v
        w_r_drift = w0_c * w_r_b0 + drift_w * w_r_b1
        qd_drift = w0_c * qd + drift_w * next_qd
        ov_drift = w0_c * obj_v + drift_w * next_obj_v
        w_o_drift = w0_c * w_o_b0 + drift_w * w_o_b1

        next_root_pos = root_pos + dt * v_drift + mat_vec(R_h, dp_h)
        next_root_quat = quat_normalize(quat_mul(root_quat, axis_angle_to_quat(dt * w_r_drift + dtheta_b)))
        next_q = q + dt * qd_drift + dq

        next_obj_pos = obj_pos + dt * ov_drift + mat_vec(R_h, dobj_p_h)
        next_obj_quat = quat_normalize(quat_mul(obj_quat, axis_angle_to_quat(dt * w_o_drift + dobj_theta_b)))

        out = SugarHOITask.pack_state(
            next_root_pos,
            next_root_quat,
            next_q,
            next_root_v,
            next_root_w,
            next_qd,
            next_obj_pos,
            next_obj_quat,
            next_obj_v,
            next_obj_w,
        )
        return out.reshape(*lead_shape, SDIM)

    @staticmethod
    def compute_state_error(s_pred: Tensor, s_true: Tensor) -> Tensor:
        """Compute 82-D SE(2)-invariant local-frame state error `e(s_pred, s_true)`.

        When evaluated as `compute_state_error(s_next, s_prev)` on real rollouts, this yields the
        nominal per-step change vector whose per-dimension standard deviation `sigma_nom` normalizes
        the dimensionless world-model state MSE loss.
        """
        lead_shape = s_true.shape[:-1]
        sp = s_pred.reshape(-1, SDIM)
        st = s_true.reshape(-1, SDIM)
        (
            p_hat, q_hat_rot, j_hat, v_hat, w_hat, jd_hat,
            op_hat, oq_hat, ov_hat, ow_hat,
        ) = SugarHOITask.unpack_state(sp)
        (
            p_gt, q_gt_rot, j_gt, v_gt, w_gt, jd_gt,
            op_gt, oq_gt, ov_gt, ow_gt,
        ) = SugarHOITask.unpack_state(st)

        R_h_inv = heading_inv_rotmat(q_gt_rot)
        R_r_gt = quat_to_rotmat(q_gt_rot)
        R_o_gt = quat_to_rotmat(oq_gt)

        err_p = mat_vec(R_h_inv, p_hat - p_gt)
        err_rot = quat_to_axis_angle(quat_mul(quat_conj(q_gt_rot), q_hat_rot))
        err_j = j_hat - j_gt
        err_v = mat_vec(R_h_inv, v_hat - v_gt)
        err_w = mat_t_vec(R_r_gt, w_hat - w_gt)
        err_jd = jd_hat - jd_gt

        err_op = mat_vec(R_h_inv, op_hat - op_gt)
        err_orot = quat_to_axis_angle(quat_mul(quat_conj(oq_gt), oq_hat))
        err_ov = mat_vec(R_h_inv, ov_hat - ov_gt)
        err_ow = mat_t_vec(R_o_gt, ow_hat - ow_gt)

        err = torch.cat(
            [err_p, err_rot, err_j, err_v, err_w, err_jd, err_op, err_orot, err_ov, err_ow],
            dim=-1,
        )
        return err.reshape(*lead_shape, DELTA_DIM)

    @staticmethod
    def world_model_normalized_state_loss(
        s_pred: Tensor,
        s_true: Tensor,
        nom_std: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Dimensionless MSE state loss `mean((e(s_pred, s_true) / sigma_nom)^2)` with mask isolation."""
        if mask is not None:
            valid = (mask > 0.5).unsqueeze(-1)
            s_pred_safe = torch.where(valid, s_pred, s_true.detach())
        else:
            s_pred_safe = s_pred

        err = SugarHOITask.compute_state_error(s_pred_safe, s_true)
        scale = nom_std.detach().clamp_min(1e-3).view(*([1] * (err.ndim - 1)), DELTA_DIM)
        sq = (err / scale) ** 2

        per_sample_rob = sq[..., :ROBOT_DELTA_DIM].mean(dim=-1)
        per_sample_obj = sq[..., ROBOT_DELTA_DIM:].mean(dim=-1)
        per_sample_all = sq.mean(dim=-1)

        p_err = (s_pred_safe[..., 0:3] - s_true[..., 0:3]).detach().norm(dim=-1) * 1000.0
        op_err = (s_pred_safe[..., 71:74] - s_true[..., 71:74]).detach().norm(dim=-1) * 1000.0

        if mask is not None:
            m_f = mask.to(dtype=sq.dtype)
            denom = m_f.sum().clamp_min(1.0)
            total = (per_sample_all * m_f).sum() / denom
            loss_rob = (per_sample_rob.detach() * m_f).sum() / denom
            loss_obj = (per_sample_obj.detach() * m_f).sum() / denom
            pos_mm = (p_err * m_f).sum() / denom
            obj_mm = (op_err * m_f).sum() / denom
        else:
            total = per_sample_all.mean()
            loss_rob = per_sample_rob.detach().mean()
            loss_obj = per_sample_obj.detach().mean()
            pos_mm = p_err.mean()
            obj_mm = op_err.mean()

        metrics = {
            "wm/loss_robot": loss_rob,
            "wm/loss_obj": loss_obj,
            "wm/pos_err_mm": pos_mm,
            "wm/obj_err_mm": obj_mm,
        }
        return total, metrics

    @staticmethod
    def world_model_state_loss(
        s_pred: Tensor,
        s_true: Tensor,
        joint_weights: Tensor,
        vel_loss_scale: float = 0.5,
        obj_loss_weight: float = 1.5,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute local-frame Huber loss between predicted and ground-truth joint states."""
        (
            p_hat, q_hat_rot, j_hat, v_hat, w_hat, jd_hat,
            op_hat, oq_hat, ov_hat, ow_hat,
        ) = SugarHOITask.unpack_state(s_pred)
        (
            p_gt, q_gt_rot, j_gt, v_gt, w_gt, jd_gt,
            op_gt, oq_gt, ov_gt, ow_gt,
        ) = SugarHOITask.unpack_state(s_true)

        R_h_inv = heading_inv_rotmat(q_gt_rot)
        jw = joint_weights.view(1, 29)
        jw_sqrt = torch.sqrt(jw)

        # Robot position & geodesic axis-angle error
        err_p = mat_vec(R_h_inv, p_hat - p_gt)
        err_rot = quat_to_axis_angle(quat_mul(quat_conj(q_gt_rot), q_hat_rot))
        err_j = (j_hat - j_gt) * jw_sqrt
        err_v = mat_vec(R_h_inv, v_hat - v_gt) * vel_loss_scale
        err_w = mat_vec(R_h_inv, w_hat - w_gt) * vel_loss_scale
        err_jd = (jd_hat - jd_gt) * jw_sqrt * vel_loss_scale

        # Object position, rotation & velocity errors
        err_op = mat_vec(R_h_inv, op_hat - op_gt)
        err_orot = quat_to_axis_angle(quat_mul(quat_conj(oq_gt), oq_hat))
        err_ov = mat_vec(R_h_inv, ov_hat - ov_gt) * vel_loss_scale
        err_ow = mat_vec(R_h_inv, ow_hat - ow_gt) * vel_loss_scale

        rob_vec = torch.cat([err_p, err_rot, err_j, err_v, err_w, err_jd], dim=-1)
        obj_vec = torch.cat([err_op, err_orot, err_ov, err_ow], dim=-1)

        loss_rob = F.smooth_l1_loss(rob_vec, torch.zeros_like(rob_vec), beta=0.05)
        loss_obj = F.smooth_l1_loss(obj_vec, torch.zeros_like(obj_vec), beta=0.05)
        total = loss_rob + obj_loss_weight * loss_obj

        metrics = {
            "wm/loss_robot": loss_rob.detach(),
            "wm/loss_obj": loss_obj.detach(),
            "wm/pos_err_mm": (p_hat - p_gt).detach().norm(dim=-1).mean() * 1000.0,
            "wm/obj_err_mm": (op_hat - op_gt).detach().norm(dim=-1).mean() * 1000.0,
        }
        return total, metrics

    # ------------------------------------------------------------------
    # 3. Differentiable Observation Builders (100% aligned with SUGAR)
    # ------------------------------------------------------------------

    def build_privileged_obs(
        self,
        s_flat: Tensor,
        last_action: Tensor,
        ref_future: RefFutureWindow,
        fk_res: FKResult | None = None,
        xi: Tensor | None = None,
        obj_rotmat_w: Tensor | None = None,
    ) -> Tensor:
        """Construct 890-D `PrivilegedCfg` / `TeacherCfg` observation vector.

        Matches every single term and reshape layout in `sugar_rl/tasks/locomanip/mdp/observations.py`.
        """
        if fk_res is None:
            fk_res = self.run_fk(s_flat, with_quat=False, with_anchor_quat=False)
        (
            _,
            root_quat,
            q,
            root_v,
            root_w,
            qd,
            obj_pos_w,
            obj_quat_w,
            obj_v_w,
            obj_w_w,
        ) = self.unpack_state(s_flat)

        B = s_flat.shape[0]

        anchor_pos_w = fk_res.anchor_pos_w        # (B, 3)
        anchor_rotmat_w = fk_res.anchor_rotmat_w  # (B, 3, 3)
        R_obj_w = obj_rotmat_w if obj_rotmat_w is not None else quat_to_rotmat(obj_quat_w)

        # 1. joint_pos_vel_future: (B, 8, 58) -> (B, 464)
        joint_pos_vel_fut = torch.cat([ref_future.joint_pos, ref_future.joint_vel], dim=-1).reshape(B, -1)

        # 2 & 3. motion_anchor_pos_b_future (24) & motion_anchor_ori_b_future (48) -- direct matrix path
        fut_anc_rot = (
            ref_future.anchor_rotmat_w
            if ref_future.anchor_rotmat_w is not None
            else quat_to_rotmat(ref_future.anchor_quat_w)
        )
        motion_anchor_pos_b_fut = mat_t_vec(
            anchor_rotmat_w.unsqueeze(1), ref_future.anchor_pos_w - anchor_pos_w.unsqueeze(1)
        ).reshape(B, -1)
        motion_anchor_ori_b_fut = sugar_rot6d_from_mat(
            mat_t_mul(anchor_rotmat_w.unsqueeze(1), fut_anc_rot)
        ).reshape(B, -1)

        # 4 & 5. ref_obj_pos_b_future (24) & ref_obj_ori_b_future (48) -- in CURRENT OBJECT frame!
        fut_obj_rot = (
            ref_future.obj_rotmat_w
            if ref_future.obj_rotmat_w is not None
            else quat_to_rotmat(ref_future.obj_quat_w)
        )
        ref_obj_pos_fut = mat_t_vec(
            R_obj_w.unsqueeze(1), ref_future.obj_pos_w - obj_pos_w.unsqueeze(1)
        ).reshape(B, -1)
        ref_obj_ori_fut = sugar_rot6d_from_mat(
            mat_t_mul(R_obj_w.unsqueeze(1), fut_obj_rot)
        ).reshape(B, -1)

        # 6 & 7. ref_obj_lin_vel_b_future (24) & ref_obj_ang_vel_b_future (24)
        R_anc_vel = sugar_anchor_vel_rotmat_from_mat(anchor_rotmat_w)  # (B, 3, 3), exact D @ R_anc^T @ D
        ref_obj_v_fut = mat_vec(R_anc_vel.unsqueeze(1), ref_future.obj_lin_vel_w).reshape(B, -1)
        ref_obj_w_fut = mat_vec(R_anc_vel.unsqueeze(1), ref_future.obj_ang_vel_w).reshape(B, -1)

        # 8 & 9. robot_body_pos_b (42) & robot_body_ori_b (84) directly from FK rotation matrices
        body_pos_b = mat_t_vec(anchor_rotmat_w.unsqueeze(1), fk_res.tracked_pos_w - anchor_pos_w.unsqueeze(1))
        body_rot_b = mat_t_mul(anchor_rotmat_w.unsqueeze(1), fk_res.tracked_rotmat_w)
        obs_body_pos = body_pos_b.reshape(B, -1)
        obs_body_ori = sugar_rot6d_from_mat(body_rot_b).reshape(B, -1)

        # 10 & 11. base_lin_vel (3) & base_ang_vel (3) in pelvis frame
        R_root = fk_res.root_rotmat_w if fk_res.root_rotmat_w is not None else quat_to_rotmat(root_quat)
        base_lin_vel = mat_t_vec(R_root, root_v)
        base_ang_vel = mat_t_vec(R_root, root_w)

        # 12, 13, 14. joint_pos_rel (29), joint_vel_rel (29), last_action (29)
        joint_pos_rel = q - self.effective_default_joint_pos(xi)
        joint_vel_rel = qd

        # 15, 16, 17, 18. current object pose & velocity in anchor frame
        cur_obj_pos_b = mat_t_vec(anchor_rotmat_w, obj_pos_w - anchor_pos_w)
        cur_obj_ori_b = sugar_rot6d_from_mat(mat_t_mul(anchor_rotmat_w, R_obj_w))
        cur_obj_v_b = mat_vec(R_anc_vel, obj_v_w)
        cur_obj_w_b = mat_vec(R_anc_vel, obj_w_w)

        return torch.cat(
            [
                joint_pos_vel_fut,
                motion_anchor_pos_b_fut,
                motion_anchor_ori_b_fut,
                ref_obj_pos_fut,
                ref_obj_ori_fut,
                ref_obj_v_fut,
                ref_obj_w_fut,
                obs_body_pos,
                obs_body_ori,
                base_lin_vel,
                base_ang_vel,
                joint_pos_rel,
                joint_vel_rel,
                last_action,
                cur_obj_pos_b,
                cur_obj_ori_b,
                cur_obj_v_b,
                cur_obj_w_b,
            ],
            dim=-1,
        )

    @staticmethod
    def _uniform_noise(x: Tensor, lim: float) -> Tensor:
        return x + (torch.rand_like(x) * 2.0 - 1.0) * lim

    @classmethod
    def _corrupt_proprio(
        cls,
        ang_w: Tensor,
        q_rel: Tensor,
        qd_rel: Tensor,
        p_grav: Tensor,
        grav_bias: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Apply IsaacLab `TrackerCfg` proprioception sensor noise (plus optional episodic IMU tilt bias)."""
        if grav_bias is not None:
            p_grav_noisy = cls._uniform_noise(p_grav + grav_bias, 0.06)
        else:
            p_grav_noisy = cls._uniform_noise(p_grav, 0.08)
        return (
            cls._uniform_noise(ang_w, 0.20),
            cls._uniform_noise(q_rel, 0.01),
            cls._uniform_noise(qd_rel, 0.50),
            p_grav_noisy,
        )

    def estimate_box_pose_b_from_palms(self, fk_res: FKResult) -> tuple[Tensor, Tensor]:
        """Zero-blindspot onboard fallback: estimate `(obj_pos_b, obj_ori_6d)` from bilateral palm FK when box is held close to chest."""
        palm_off = self._palm_local_offset_from_wrist.unsqueeze(0)
        R_wrists = fk_res.tracked_rotmat_w[:, [10, 13]]
        palm_w = fk_res.tracked_pos_w[:, [10, 13]] + mat_vec(R_wrists, palm_off)
        p_mid_w = 0.5 * (palm_w[:, 0] + palm_w[:, 1])
        y_axis = palm_w[:, 0] - palm_w[:, 1]
        y_axis = y_axis / y_axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        f_mid = 0.5 * (R_wrists[:, 0, :, 0] + R_wrists[:, 1, :, 0])
        z_axis = torch.linalg.cross(f_mid, y_axis, dim=-1)
        z_axis = z_axis / z_axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x_axis = torch.linalg.cross(y_axis, z_axis, dim=-1)
        R_box_est_w = torch.stack([x_axis, y_axis, z_axis], dim=-1)
        p_box_est_w = p_mid_w + mat_vec(R_box_est_w, self._box_center_from_palm_mid.unsqueeze(0))
        pos_b = mat_t_vec(fk_res.anchor_rotmat_w, p_box_est_w - fk_res.anchor_pos_w)
        ori_6d = sugar_rot6d_from_mat(mat_t_mul(fk_res.anchor_rotmat_w, R_box_est_w))
        return pos_b, ori_6d

    def raw_camera_obj_9(
        self,
        s_flat: Tensor,
        fk_res: FKResult | None = None,
        obj_rotmat_w: Tensor | None = None,
        cam_bias_9: Tensor | None = None,
        add_jitter: bool = True,
    ) -> Tensor:
        """Compute 9-D `[obj_pos_b(3), obj_ori_6d(6)]` camera reading with optional extrinsic bias & frame jitter."""
        if fk_res is None:
            fk_res = self.run_fk(s_flat, with_quat=False, with_anchor_quat=False)
        obj_pos_w = s_flat[..., 71:74]
        R_obj_w = (
            obj_rotmat_w
            if obj_rotmat_w is not None
            else quat_to_rotmat(quat_normalize(s_flat[..., 74:78]))
        )
        pos_b = mat_t_vec(fk_res.anchor_rotmat_w, obj_pos_w - fk_res.anchor_pos_w)
        ori_6d = sugar_rot6d_from_mat(mat_t_mul(fk_res.anchor_rotmat_w, R_obj_w))
        if add_jitter:
            pos_b = self._uniform_noise(pos_b, 0.015)
            ori_6d = self._uniform_noise(ori_6d, 0.04)
        obs_9 = torch.cat([pos_b, ori_6d], dim=-1)
        if cam_bias_9 is not None:
            obs_9 = obs_9 + cam_bias_9
        return obs_9

    def single_step_proprio(
        self,
        s_flat: Tensor,
        last_action: Tensor,
        xi: Tensor | None = None,
        root_rotmat_w: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute current-step proprioceptive terms for `TrackerHistoryState`."""
        _, root_quat, q, _, root_w, qd, _, _, _, _ = self.unpack_state(s_flat)
        R_root = root_rotmat_w if root_rotmat_w is not None else quat_to_rotmat(root_quat)
        base_ang_vel = mat_t_vec(R_root, root_w)
        joint_pos_rel = q - self.effective_default_joint_pos(xi)
        joint_vel_rel = qd
        proj_grav = -R_root[:, 2, :]
        return base_ang_vel, joint_pos_rel, joint_vel_rel, last_action, proj_grav

    def init_tracker_history_from_states(
        self,
        s_seq: Tensor,
        last_action_seq: Tensor,
        xi: Tensor | None = None,
        add_noise: bool = False,
        grav_bias: Tensor | None = None,
    ) -> TrackerHistoryState:
        """Build L-frame `TrackerHistoryState` from state history `(B, L, 84)` and actions `(B, L, 29)`."""
        B, L, _ = s_seq.shape
        assert L >= 1
        xi_flat = (
            xi.unsqueeze(1).expand(-1, L, -1).reshape(B * L, xi.shape[-1])
            if xi is not None
            else None
        )
        ang_w, q_rel, qd_rel, act_h, p_grav = self.single_step_proprio(
            s_seq.reshape(B * L, SDIM), last_action_seq.reshape(B * L, 29), xi=xi_flat
        )
        if add_noise:
            gb_flat = (
                grav_bias.unsqueeze(1).expand(-1, L, -1).reshape(B * L, 3)
                if grav_bias is not None
                else None
            )
            ang_w, q_rel, qd_rel, p_grav = self._corrupt_proprio(
                ang_w, q_rel, qd_rel, p_grav, grav_bias=gb_flat
            )
        return TrackerHistoryState(
            base_ang_vel=ang_w.reshape(B, L, 3),
            joint_pos_rel=q_rel.reshape(B, L, 29),
            joint_vel_rel=qd_rel.reshape(B, L, 29),
            actions=act_h.reshape(B, L, 29),
            project_gravity=p_grav.reshape(B, L, 3),
            is_noisy=bool(add_noise),
        )

    def build_pure_proprio_history(
        self,
        hist: TrackerHistoryState,
        add_noise: bool = False,
    ) -> Tensor:
        """Construct pure proprioceptive history `(B, L * 93)` WITHOUT any explicit object pose."""
        B = hist.base_ang_vel.shape[0]
        b_ang = hist.base_ang_vel.reshape(B, -1)
        j_pos = hist.joint_pos_rel.reshape(B, -1)
        j_vel = hist.joint_vel_rel.reshape(B, -1)
        acts = hist.actions.reshape(B, -1)
        p_grav = hist.project_gravity.reshape(B, -1)
        if add_noise and not hist.is_noisy:
            _u = self._uniform_noise
            b_ang = _u(b_ang, 0.20)
            j_pos = _u(j_pos, 0.01)
            j_vel = _u(j_vel, 0.50)
            p_grav = _u(p_grav, 0.08)
        return torch.cat([b_ang, j_pos, j_vel, acts, p_grav], dim=-1)

    def advance_tracker_history(
        self,
        hist: TrackerHistoryState,
        s_next: Tensor,
        action_taken: Tensor,
        xi: Tensor | None = None,
        root_rotmat_w: Tensor | None = None,
        add_noise: bool = False,
        grav_bias: Tensor | None = None,
    ) -> TrackerHistoryState:
        """Differentiably shift 5-step history left and append new state `s_next` + `action_taken`."""
        ang_w, q_rel, qd_rel, act_t, p_grav = self.single_step_proprio(
            s_next, action_taken, xi=xi, root_rotmat_w=root_rotmat_w
        )
        if add_noise:
            ang_w, q_rel, qd_rel, p_grav = self._corrupt_proprio(
                ang_w, q_rel, qd_rel, p_grav, grav_bias=grav_bias
            )
        return TrackerHistoryState(
            base_ang_vel=torch.cat([hist.base_ang_vel[:, 1:], ang_w.unsqueeze(1)], dim=1),
            joint_pos_rel=torch.cat([hist.joint_pos_rel[:, 1:], q_rel.unsqueeze(1)], dim=1),
            joint_vel_rel=torch.cat([hist.joint_vel_rel[:, 1:], qd_rel.unsqueeze(1)], dim=1),
            actions=torch.cat([hist.actions[:, 1:], act_t.unsqueeze(1)], dim=1),
            project_gravity=torch.cat([hist.project_gravity[:, 1:], p_grav.unsqueeze(1)], dim=1),
            is_noisy=bool(add_noise or hist.is_noisy),
        )

    def corrupt_tracker_cmd(self, ref_cmd_36: Tensor, add_noise: bool = False) -> Tensor:
        """Apply Tracker 36-D command observation noise (supports arbitrary `(..., 36)` batch shapes)."""
        if not add_noise:
            return ref_cmd_36
        _u = self._uniform_noise
        c_scale = self.cmd_noise_scale
        return torch.cat(
            [
                _u(ref_cmd_36[..., 0:29], 0.01 * c_scale),
                _u(ref_cmd_36[..., 29:32], 0.05 * c_scale),
                _u(ref_cmd_36[..., 32:35], 0.10 * c_scale),
                ref_cmd_36[..., 35:36],
            ],
            dim=-1,
        )

    def build_tracker_state_obs(
        self,
        s_flat: Tensor,
        hist: TrackerHistoryState,
        fk_res: FKResult | None = None,
        add_noise: bool = False,
        obj_rotmat_w: Tensor | None = None,
        override_obj_9: Tensor | None = None,
    ) -> Tensor:
        """Construct the 474-D state suffix `[proprio_hist(465) || obj_in_anchor(9)]` of `TrackerCfg`."""
        B = s_flat.shape[0]
        b_ang = hist.base_ang_vel.reshape(B, -1)
        j_pos = hist.joint_pos_rel.reshape(B, -1)
        j_vel = hist.joint_vel_rel.reshape(B, -1)
        acts = hist.actions.reshape(B, -1)
        p_grav = hist.project_gravity.reshape(B, -1)

        if override_obj_9 is not None:
            if add_noise and not hist.is_noisy:
                _u = self._uniform_noise
                b_ang = _u(b_ang, 0.20)
                j_pos = _u(j_pos, 0.01)
                j_vel = _u(j_vel, 0.50)
                p_grav = _u(p_grav, 0.08)
            return torch.cat([b_ang, j_pos, j_vel, acts, p_grav, override_obj_9], dim=-1)

        if fk_res is None:
            fk_res = self.run_fk(s_flat, with_quat=False, with_anchor_quat=False)
        obj_pos_w = s_flat[..., 71:74]
        R_obj_w = (
            obj_rotmat_w
            if obj_rotmat_w is not None
            else quat_to_rotmat(quat_normalize(s_flat[..., 74:78]))
        )

        cur_obj_pos_b = mat_t_vec(fk_res.anchor_rotmat_w, obj_pos_w - fk_res.anchor_pos_w)
        cur_obj_ori_b = sugar_rot6d_from_mat(mat_t_mul(fk_res.anchor_rotmat_w, R_obj_w))

        if add_noise:
            _u = self._uniform_noise
            if not hist.is_noisy:
                b_ang = _u(b_ang, 0.20)
                j_pos = _u(j_pos, 0.01)
                j_vel = _u(j_vel, 0.50)
                p_grav = _u(p_grav, 0.08)
            cur_obj_pos_b = _u(cur_obj_pos_b, 0.04)
            cur_obj_ori_b = _u(cur_obj_ori_b, 0.08)

        return torch.cat([b_ang, j_pos, j_vel, acts, p_grav, cur_obj_pos_b, cur_obj_ori_b], dim=-1)

    def build_tracker_obs(
        self,
        s_flat: Tensor,
        ref_cmd_36: Tensor,
        hist: TrackerHistoryState,
        fk_res: FKResult | None = None,
        add_noise: bool = False,
        obj_rotmat_w: Tensor | None = None,
        override_obj_9: Tensor | None = None,
    ) -> Tensor:
        """Construct 510-D `TrackerCfg` observation vector matching SUGAR Tracker & Inference."""
        cmd = self.corrupt_tracker_cmd(ref_cmd_36, add_noise=add_noise)
        state_474 = self.build_tracker_state_obs(
            s_flat,
            hist,
            fk_res=fk_res,
            add_noise=add_noise,
            obj_rotmat_w=obj_rotmat_w,
            override_obj_9=override_obj_9,
        )
        return torch.cat([cmd, state_474], dim=-1)

    # ------------------------------------------------------------------
    # 4. Differentiable SUGAR Rewards & Soft Terminations
    # ------------------------------------------------------------------

    @staticmethod
    def _seg_seg_closest_diff(p0: Tensor, p1: Tensor, q0: Tensor, q1: Tensor) -> Tensor:
        """Exact branchless differentiable 3D vector `C_p - C_q` between closest points on segments (Ericson §5.1.9)."""
        d1 = p1 - p0
        d2 = q1 - q0
        r = p0 - q0
        a = (d1 * d1).sum(dim=-1)
        e = (d2 * d2).sum(dim=-1)
        f = (d2 * r).sum(dim=-1)
        b = (d1 * d2).sum(dim=-1)
        c = (d1 * r).sum(dim=-1)
        denom = a * e - b * b
        a_safe = a.clamp_min(1e-8)
        e_safe = e.clamp_min(1e-8)
        denom_safe = denom.clamp_min(1e-8)
        s0 = torch.where(
            denom > 1e-8,
            ((b * f - c * e) / denom_safe).clamp(0.0, 1.0),
            torch.zeros_like(denom),
        )
        t = (b * s0 + f) / e_safe
        s = torch.where(
            t < 0.0,
            (-c / a_safe).clamp(0.0, 1.0),
            torch.where(t > 1.0, ((b - c) / a_safe).clamp(0.0, 1.0), s0),
        )
        t = t.clamp(0.0, 1.0)
        return (p0 + s.unsqueeze(-1) * d1) - (q0 + t.unsqueeze(-1) * d2)

    def compute_leg_clearance_gaps(self, fk_res: FKResult) -> Tensor:
        """Compute exact STL-calibrated signed 3x3 left-vs-right leg capsule gaps `(B, 9)` in meters.

        Segments per leg:
          0: thigh (`0.85 * hip_roll + 0.15 * knee` -> `knee`, r=0.052 m)
          1: shin  (`knee` -> `ankle_roll`, r=0.042 m)
          2: foot  (`heel` -> `toe` in `ankle_roll` frame, r=0.038 m)
        Uses pelvis-frame signed lateral continuation when `dy < 0` (left leg crossed right of right leg)
        so there is NO tunnel-through saddle point: uncrossing gradient always pushes left leg +Y and right leg -Y.
        SE(3)-invariant, XZ-mirror symmetric, zero extra FK, zero external weight files.
        """
        tp = fk_res.tracked_pos_w
        tm = fk_res.tracked_rotmat_w
        B = tp.shape[0]
        heel_off = self._leg_heel_local_offset.view(1, 3).expand(B, 3)
        toe_off = self._leg_toe_local_offset.view(1, 3).expand(B, 3)
        l_heel = tp[:, 3] + mat_vec(tm[:, 3], heel_off)
        l_toe = tp[:, 3] + mat_vec(tm[:, 3], toe_off)
        r_heel = tp[:, 6] + mat_vec(tm[:, 6], heel_off)
        r_toe = tp[:, 6] + mat_vec(tm[:, 6], toe_off)
        l_th0 = 0.85 * tp[:, 1] + 0.15 * tp[:, 2]
        r_th0 = 0.85 * tp[:, 4] + 0.15 * tp[:, 5]

        p0 = torch.stack([l_th0, tp[:, 2], l_heel], dim=1)  # (B, 3, 3)
        p1 = torch.stack([tp[:, 2], tp[:, 3], l_toe], dim=1)
        q0 = torch.stack([r_th0, tp[:, 5], r_heel], dim=1)
        q1 = torch.stack([tp[:, 5], tp[:, 6], r_toe], dim=1)
        diff_w = self._seg_seg_closest_diff(
            p0[:, :, None, :].expand(B, 3, 3, 3),
            p1[:, :, None, :].expand(B, 3, 3, 3),
            q0[:, None, :, :].expand(B, 3, 3, 3),
            q1[:, None, :, :].expand(B, 3, 3, 3),
        ).reshape(B, 9, 3)
        # Express `C_L - C_R` in pelvis frame (+Y = left) so crossing past midline (`dy < 0`) stays signed negative
        diff_pel = mat_t_vec(tm[:, 0:1].expand(B, 9, 3, 3), diff_w)
        dx, dy, dz = diff_pel[..., 0], diff_pel[..., 1], diff_pel[..., 2]
        dist_3d = torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-10)
        dist_xz = torch.sqrt(dx * dx + dz * dz + 1e-10)
        signed_dist = torch.where(dy >= 0.0, dist_3d, dist_xz + dy)
        return signed_dist - self._leg_capsule_r_sum.unsqueeze(0)

    def compute_leg_corridor_metrics(self, fk_res: FKResult) -> dict[str, Tensor]:
        """Compute pelvis-frame lateral foot/knee separations and bilateral relative toe-in (zero extra FK).

        Pelvis +Y points left, so healthy non-crossing stances satisfy `dy_foot > 0` and `dy_knee > 0`
        regardless of fore-aft stride stagger `dx`. Under XZ-plane reflection (Y -> -Y, L <-> R),
        every returned scalar is strictly invariant.
        """
        tp = fk_res.tracked_pos_w
        tm = fk_res.tracked_rotmat_w
        B = tp.shape[0]
        R_pel = tm[:, 0]  # (B, 3, 3) world <- pelvis
        heel_off = self._leg_heel_local_offset.view(1, 3).expand(B, 3)
        toe_off = self._leg_toe_local_offset.view(1, 3).expand(B, 3)
        l_heel = tp[:, 3] + mat_vec(tm[:, 3], heel_off)
        l_toe = tp[:, 3] + mat_vec(tm[:, 3], toe_off)
        r_heel = tp[:, 6] + mat_vec(tm[:, 6], heel_off)
        r_toe = tp[:, 6] + mat_vec(tm[:, 6], toe_off)

        dy_heel = mat_t_vec(R_pel, l_heel - r_heel)[:, 1]
        dy_ankle = mat_t_vec(R_pel, tp[:, 3] - tp[:, 6])[:, 1]
        dy_toe = mat_t_vec(R_pel, l_toe - r_toe)[:, 1]
        dy_knee = mat_t_vec(R_pel, tp[:, 2] - tp[:, 5])[:, 1]

        # Relative toe-in convergence: `r_fwd_y - l_fwd_y` in pelvis frame.
        # Strictly <= 0 for parallel turns (both feet turning left/right together) and natural toe-out;
        # positive ONLY when left/right toes point inward toward each other (pigeon-toeing).
        l_fwd_y = mat_t_vec(R_pel, tm[:, 3, :, 0])[:, 1]
        r_fwd_y = mat_t_vec(R_pel, tm[:, 6, :, 0])[:, 1]
        rel_toe_in = r_fwd_y - l_fwd_y

        return {
            "dy_heel": dy_heel,
            "dy_ankle": dy_ankle,
            "dy_toe": dy_toe,
            "dy_knee": dy_knee,
            "rel_toe_in": rel_toe_in,
        }

    def compute_leg_safety_penalty(
        self,
        fk_res: FKResult,
        root_ang_vel_w: Tensor | None = None,
        *,
        cap_weight: float | None = None,
        cap_margin: float | None = None,
        lat_weight: float | None = None,
        foot_margin: float | None = None,
        knee_margin: float | None = None,
        turn_boost: float | None = None,
        toe_in_weight: float | None = None,
        toe_in_tol: float = 0.14,
    ) -> Tensor:
        """Unified V2.3 differentiable anti-scissoring & safe-turn penalty (3D capsules + lateral corridor + toe-in).

        - Strictly 0.0 on healthy walking / turning stances (`dy_foot >= 14 cm`, `dy_knee >= 13 cm`, `cap_gap >= margin`).
        - Closes the fore-aft staggered crossover blindspot of pure 3D capsule distance.
        - Smoothly boosts penalty up to `(1 + turn_boost)` during active turning (`|yaw_vel| > 0.15 rad/s`).
        - Reduces identically to V2.2 3D capsule barrier when `lat_weight == 0`, `turn_boost == 0`, `toe_in_weight == 0`.
        """
        w_cap = self.leg_clearance_weight if cap_weight is None else float(cap_weight)
        m_cap = self.leg_clearance_margin if cap_margin is None else float(cap_margin)
        w_lat = self.leg_lat_corridor_weight if lat_weight is None else float(lat_weight)
        m_foot = self.leg_lat_foot_margin if foot_margin is None else float(foot_margin)
        m_knee = self.leg_lat_knee_margin if knee_margin is None else float(knee_margin)
        t_boost = self.leg_turn_boost if turn_boost is None else float(turn_boost)
        w_toe = self.leg_toe_in_weight if toe_in_weight is None else float(toe_in_weight)

        B = fk_res.tracked_pos_w.shape[0]
        dev = fk_res.tracked_pos_w.device
        dtype = fk_res.tracked_pos_w.dtype
        total_pen = torch.zeros((B,), dtype=dtype, device=dev)

        def _huber_hinge(u: Tensor) -> Tensor:
            uc = u.clamp(0.0, 4.0)
            return torch.where(uc <= 1.0, 0.5 * (uc * uc), uc - 0.5)

        if t_boost > 0.0 and root_ang_vel_w is not None:
            w_pel_z = mat_t_vec(fk_res.tracked_rotmat_w[:, 0], root_ang_vel_w)[:, 2].abs()
            turn_mult = 1.0 + t_boost * ((w_pel_z - 0.15) / 0.45).clamp(0.0, 1.0)
        else:
            turn_mult = 1.0

        if w_cap > 0.0:
            leg_gaps = self.compute_leg_clearance_gaps(fk_res)  # (B, 9) [m]
            m_leg = max(1e-3, m_cap)
            pen_cap = _huber_hinge((m_leg - leg_gaps) / m_leg).sum(dim=-1)
            total_pen = total_pen + w_cap * turn_mult * pen_cap

        if w_lat > 0.0 or w_toe > 0.0:
            cm = self.compute_leg_corridor_metrics(fk_res)
            if w_lat > 0.0:
                mf = max(1e-3, m_foot)
                mk = max(1e-3, m_knee)
                pen_foot = (
                    _huber_hinge((mf - cm["dy_heel"]) / mf)
                    + _huber_hinge((mf - cm["dy_ankle"]) / mf)
                    + _huber_hinge((mf - cm["dy_toe"]) / mf)
                ) / 3.0
                pen_knee = _huber_hinge((mk - cm["dy_knee"]) / mk)
                total_pen = total_pen + w_lat * turn_mult * (1.25 * pen_foot + 1.0 * pen_knee)
            if w_toe > 0.0:
                u_toe = (cm["rel_toe_in"] - float(toe_in_tol)) / 0.25
                total_pen = total_pen + w_toe * turn_mult * _huber_hinge(u_toe)

        return total_pen

    def apply_imag_loco_noise(
        self,
        a_exec: Tensor,
        ref_pelvis_z: Tensor,
        noise_std: float,
    ) -> Tensor:
        """Apply posture-gated reparameterized leg-only execution noise during BPTT imagination.

        Strictly zero on all 17 upper-body joints (arms, wrists, waist) to preserve stable
        bilateral box grasp; full `noise_std` during upright locomotion (`ref_pelvis_z >= 0.66 m`)
        and smoothly attenuated to 25% in deep crouch (`<= 0.50 m`) to protect low-squat margins.
        """
        std = float(noise_std)
        if std <= 0.0:
            return a_exec
        upright_g = ((ref_pelvis_z - 0.50) / 0.16).clamp(0.0, 1.0)
        noise_gate = (0.25 + 0.75 * upright_g).unsqueeze(-1)
        return a_exec + torch.randn_like(a_exec) * (std * self._loco_noise_mask * noise_gate)

    def _compute_relative_ref_bodies_mat(
        self, fk_res: FKResult, ref: RefFrame
    ) -> tuple[Tensor, Tensor]:
        """Fast rotation-matrix version of `_compute_relative_ref_bodies` (`body_pos_rel_w`, `body_rotmat_rel_w`)."""
        nb = len(SUGAR_TRACKED_BODY_NAMES)
        ref_anc_pos = ref.body_pos_w[:, self.anchor_idx]      # (B, 3)
        R_ref_b = ref.body_rotmat_w if ref.body_rotmat_w is not None else quat_to_rotmat(ref.body_quat_w)
        ref_anc_rot = R_ref_b[:, self.anchor_idx]             # (B, 3, 3)

        rob_anc_pos = fk_res.anchor_pos_w                     # (B, 3)
        rob_anc_rot = fk_res.anchor_rotmat_w                  # (B, 3, 3)

        delta_pos_w = torch.cat([rob_anc_pos[:, :2], ref_anc_pos[:, 2:3]], dim=-1).unsqueeze(1).expand(-1, nb, -1)
        R_rel_anc = mat_mul_t(rob_anc_rot, ref_anc_rot)
        R_delta = yaw_rotmat_from_mat(R_rel_anc).unsqueeze(1)

        body_rotmat_rel_w = mat_mul(R_delta, R_ref_b)
        body_pos_rel_w = delta_pos_w + mat_vec(R_delta, ref.body_pos_w - ref_anc_pos.unsqueeze(1))
        return body_pos_rel_w, body_rotmat_rel_w

    def _compute_relative_ref_bodies(
        self, fk_res: FKResult, ref: RefFrame
    ) -> tuple[Tensor, Tensor]:
        """Reproduce `commands.py` lines 1381-1390 (`body_pos_relative_w`, `body_quat_relative_w`) out-of-place."""
        nb = len(SUGAR_TRACKED_BODY_NAMES)
        ref_anc_pos = ref.body_pos_w[:, self.anchor_idx]      # (B, 3)
        ref_anc_quat = ref.body_quat_w[:, self.anchor_idx]    # (B, 4)

        rob_anc_pos = fk_res.anchor_pos_w                     # (B, 3)
        rob_anc_quat = fk_res.anchor_quat_w                   # (B, 4)

        # delta_pos_w: robot (x, y) + reference anchor z
        delta_pos_w = torch.cat([rob_anc_pos[:, :2], ref_anc_pos[:, 2:3]], dim=-1).unsqueeze(1).expand(-1, nb, -1)
        delta_ori_single = yaw_quat(quat_mul(rob_anc_quat, quat_conj(ref_anc_quat)))
        R_delta = quat_to_rotmat(delta_ori_single).unsqueeze(1)
        delta_ori_w = delta_ori_single.unsqueeze(1).expand(-1, nb, -1)

        body_quat_rel_w = quat_mul(delta_ori_w, ref.body_quat_w)
        body_pos_rel_w = delta_pos_w + mat_vec(R_delta, ref.body_pos_w - ref_anc_pos.unsqueeze(1))
        return body_pos_rel_w, body_quat_rel_w

    def compute_reward_and_termination(
        self,
        s_prev: Tensor,
        s_next: Tensor,
        raw_action: Tensor,
        prev_raw_action: Tensor,
        ref_cur: RefFrame | None = None,
        contact_logits: Tensor | None = None,
        fk_next: FKResult | None = None,
        xi: Tensor | None = None,
        feet_air_time: Tensor | None = None,
        prev_feet_gnd: Tensor | None = None,
        time_steps: Tensor | None = None,
        *,
        ref_next: RefFrame | None = None,
        imagination_shaping: bool = False,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Compute step reward (scaled by `step_dt=0.02`) and smooth termination probability in [0, 1].

        Note on SUGAR / IsaacLab step ordering:
        In `ManagerBasedRLEnv.step()`, `termination_manager.compute()` and `reward_manager.compute(dt)`
        execute AFTER physics advances to `s_next`, but BEFORE `command_manager.compute()` increments
        `MotionCommand.time_steps`. Therefore, `s_next` is evaluated against `ref_cur = ref[t_cur]`
        (the exact same reference index observed when choosing `raw_action`).
        """
        ref_target = ref_cur if ref_cur is not None else ref_next
        if ref_target is None:
            raise ValueError("`ref_cur` (current step reference frame) must be provided.")

        if fk_next is None:
            fk_next = self.run_fk(s_next, with_quat=False, with_anchor_quat=False)

        _, _, q_prev, _, _, qd_prev, _, _, obj_v_prev, _ = self.unpack_state(s_prev)
        _, _, q_next, _, root_w_next, qd_next, obj_pos_w, obj_quat_w, obj_v_w, obj_w_w = self.unpack_state(s_next)

        ref_anc_pos = ref_target.body_pos_w[:, self.anchor_idx]
        ref_anc_quat = ref_target.body_quat_w[:, self.anchor_idx]
        ref_anc_rotmat = (
            ref_target.body_rotmat_w[:, self.anchor_idx]
            if ref_target.body_rotmat_w is not None
            else quat_to_rotmat(ref_anc_quat)
        )
        body_pos_rel_w, body_rotmat_rel_w = self._compute_relative_ref_bodies_mat(fk_next, ref_target)

        # ---- A. Tracking rewards (exact weights & stds from BaseRewardsCfg) ----
        err_jpos = ((ref_target.joint_pos - q_next) ** 2).sum(dim=-1)
        r_joint_pos = 0.20 * torch.exp(-err_jpos / (0.6**2))

        err_anc_p = ((ref_anc_pos - fk_next.anchor_pos_w) ** 2).sum(dim=-1)
        r_anc_pos = 0.45 * torch.exp(-err_anc_p / (0.3**2))

        err_anc_q = rotmat_error_magnitude(ref_anc_rotmat, fk_next.anchor_rotmat_w) ** 2
        r_anc_ori = 0.25 * torch.exp(-err_anc_q / (0.4**2))

        err_bpos = ((body_pos_rel_w - fk_next.tracked_pos_w) ** 2).sum(dim=-1).mean(dim=-1)
        r_body_pos = 0.45 * torch.exp(-err_bpos / (0.3**2))

        err_bori = (rotmat_error_magnitude(body_rotmat_rel_w, fk_next.tracked_rotmat_w) ** 2).mean(dim=-1)
        r_body_ori = 0.25 * torch.exp(-err_bori / (0.4**2))

        err_bv = ((ref_target.body_lin_vel_w - fk_next.tracked_lin_vel_w) ** 2).sum(dim=-1).mean(dim=-1)
        r_body_vel = 0.25 * torch.exp(-err_bv / (1.0**2))

        err_bw = ((ref_target.body_ang_vel_w - fk_next.tracked_ang_vel_w) ** 2).sum(dim=-1).mean(dim=-1)
        r_body_ang = 0.25 * torch.exp(-err_bw / (3.14**2))

        # ---- B. Object global tracking rewards ----
        R_obj_w = quat_to_rotmat(obj_quat_w)
        R_ref_obj_w = (
            ref_target.obj_rotmat_w
            if ref_target.obj_rotmat_w is not None
            else quat_to_rotmat(ref_target.obj_quat_w)
        )
        err_op = ((obj_pos_w - ref_target.obj_pos_w) ** 2).sum(dim=-1)
        r_obj_pos = 0.5 * torch.exp(-err_op / (0.3**2))

        err_oq = rotmat_error_magnitude(R_obj_w, R_ref_obj_w) ** 2
        r_obj_ori = 0.5 * torch.exp(-err_oq / (0.4**2))

        err_ov = ((obj_v_w - ref_target.obj_lin_vel_w) ** 2).sum(dim=-1)
        r_obj_vel = 0.5 * torch.exp(-err_ov / (1.0**2))

        err_ow = ((obj_w_w - ref_target.obj_ang_vel_w) ** 2).sum(dim=-1)
        r_obj_ang = 0.5 * torch.exp(-err_ow / (3.14**2))

        # ---- C. Human-object relative interaction rewards (`obj2body_pos`, `obj2body_ori`) ----
        o2b_p = mat_t_vec(fk_next.tracked_rotmat_w, obj_pos_w.unsqueeze(1) - fk_next.tracked_pos_w)
        o2b_R = mat_t_mul(fk_next.tracked_rotmat_w, R_obj_w.unsqueeze(1))
        if ref_target.o2b_pos_ref is not None and ref_target.o2b_rotmat_ref is not None:
            ref_o2b_p = ref_target.o2b_pos_ref
            ref_o2b_R = ref_target.o2b_rotmat_ref
        else:
            R_ref_b = (
                ref_target.body_rotmat_w
                if ref_target.body_rotmat_w is not None
                else quat_to_rotmat(ref_target.body_quat_w)
            )
            ref_o2b_p = mat_t_vec(R_ref_b, ref_target.obj_pos_w.unsqueeze(1) - ref_target.body_pos_w)
            ref_o2b_R = mat_t_mul(R_ref_b, R_ref_obj_w.unsqueeze(1))
        err_o2b_p = ((o2b_p - ref_o2b_p) ** 2).sum(dim=-1).mean(dim=-1)
        r_o2b_pos = 0.25 * torch.exp(-err_o2b_p / (0.3**2))

        err_o2b_q = (rotmat_error_magnitude(o2b_R, ref_o2b_R) ** 2).mean(dim=-1)
        r_o2b_ori = 0.25 * torch.exp(-err_o2b_q / (0.4**2))

        # ---- D. Expected contact rewards (WM head + smooth kinematic proximity) ----
        c_label = ref_target.contact_label.float().reshape(-1)
        if contact_logits is not None:
            probs = torch.sigmoid(contact_logits)
            p_hoi = probs[:, 0]
            p_feet_obj = probs[:, 1]
            p_lf_gnd = probs[:, 2]
            p_rf_gnd = probs[:, 3]
            # Head 4 predicts fraction of undesired bodies in contact -> multiply by body count!
            expected_undesired_count = float(self.profile.num_undesired_bodies) * probs[:, 4]
        else:
            # Kinematic proximity fallback when evaluated without world model logits
            # SUGAR_CONTACT_BODY_NAMES: [lh(0), rh(1), lf(2), rf(3), lhip(4), rhip(5), pelv(6)]
            d_obj = (fk_next.contact_pos_w - obj_pos_w.unsqueeze(1)).norm(dim=-1)
            if self.profile.hoi_mode == "hands":
                p_hoi = torch.sigmoid((0.25 - d_obj[:, 0]) * 15.0) * torch.sigmoid((0.25 - d_obj[:, 1]) * 15.0)
            elif self.profile.hoi_mode == "feet":
                p_hoi = torch.max(
                    torch.sigmoid((0.30 - d_obj[:, 2]) * 15.0),
                    torch.sigmoid((0.30 - d_obj[:, 3]) * 15.0),
                )
            else:
                p_hoi = torch.sigmoid((0.35 - d_obj[:, 6]) * 15.0)
            p_feet_obj = torch.max(
                torch.sigmoid((0.25 - d_obj[:, 2]) * 15.0),
                torch.sigmoid((0.25 - d_obj[:, 3]) * 15.0),
            )
            p_lf_gnd = torch.sigmoid((0.06 - fk_next.contact_pos_w[:, 2, 2]) * 40.0)
            p_rf_gnd = torch.sigmoid((0.06 - fk_next.contact_pos_w[:, 3, 2]) * 40.0)
            expected_undesired_count = torch.zeros_like(c_label)

        r_hoi_contact = self.profile.hoi_weight * (c_label * p_hoi + (1.0 - c_label) * (1.0 - p_hoi))
        r_avoid_feet = self.profile.avoid_feet_obj_weight * (1.0 - p_feet_obj)
        r_undesired = self.profile.undesired_weight * expected_undesired_count

        # Feet horizontal slide penalty (`contact_pos_w[:, 2:4]` are left/right ankle_roll_link)
        v_lf_xy = torch.sqrt((fk_next.contact_lin_vel_w[:, 2, :2] ** 2).sum(dim=-1) + 1e-8)
        v_rf_xy = torch.sqrt((fk_next.contact_lin_vel_w[:, 3, :2] ** 2).sum(dim=-1) + 1e-8)
        r_feet_slide = self.profile.feet_slide_weight * (v_lf_xy * p_lf_gnd + v_rf_xy * p_rf_gnd)

        # Differentiable `feet_air_time_min_penalty` (gated by reference foot XY motion so stand/bend never taps feet)
        curr_feet_gnd = torch.stack([p_lf_gnd, p_rf_gnd], dim=-1)  # (B, 2)
        if feet_air_time is not None and self.profile.feet_air_time_weight != 0.0:
            if prev_feet_gnd is None:
                prev_feet_gnd = (feet_air_time <= 1e-4).float()
            # Detach `prev_feet_gnd` so 1st-order BPTT cannot exploit "stay permanently glued to floor"
            p_first_contact = (1.0 - prev_feet_gnd.detach()) * curr_feet_gnd
            air_before = feet_air_time + self.step_dt
            air_pen = (air_before - self.profile.feet_air_time_threshold).clamp_max(0.0) * p_first_contact
            ready_mask = (time_steps > 50).float() if time_steps is not None else 1.0
            ref_feet_vxy = torch.sqrt(
                (ref_target.body_lin_vel_w[:, [3, 6], :2] ** 2).sum(dim=-1) + 1e-8
            ).max(dim=-1)[0]
            walk_gate = ((ref_feet_vxy - 0.04) / 0.05).clamp(0.0, 1.0)
            r_feet_air_time = self.profile.feet_air_time_weight * air_pen.sum(dim=-1) * ready_mask * walk_gate
            next_feet_air_time = air_before * (1.0 - curr_feet_gnd)
        else:
            r_feet_air_time = torch.zeros_like(c_label)
            next_feet_air_time = (
                (feet_air_time + self.step_dt) * (1.0 - curr_feet_gnd)
                if feet_air_time is not None
                else (1.0 - curr_feet_gnd) * self.step_dt
            )

        # ---- E. Regularization rewards (action rate, joint limits, joint acc, PD torque) ----
        if imagination_shaping:
            # PartyMimic `rate_ref`: only penalize setpoint changes BEYOND the reference joint velocity!
            act_scale_safe = self.fk.action_scale.clamp_min(1e-4).unsqueeze(0)
            ref_da = (ref_target.joint_vel * self.step_dt) / act_scale_safe
            r_act_rate = -0.18 * (((raw_action - prev_raw_action) - ref_da) ** 2).sum(dim=-1)
        else:
            r_act_rate = -0.18 * ((raw_action - prev_raw_action) ** 2).sum(dim=-1)

        out_low = (self.fk.soft_joint_lower.unsqueeze(0) - q_next).clamp_min(0.0)
        out_high = (q_next - self.fk.soft_joint_upper.unsqueeze(0)).clamp_min(0.0)
        r_jlimit = -10.0 * (out_low + out_high).sum(dim=-1)

        qdd_approx = (qd_next - qd_prev) / self.step_dt
        r_jacc = -1.0e-6 * (qdd_approx**2).sum(dim=-1)

        q_sp = self.raw_action_to_setpoint(raw_action, xi=xi)
        tau_pd = (
            self.fk.stiffness.unsqueeze(0) * (q_sp - q_next)
            - self.fk.damping.unsqueeze(0) * qd_next
        ).clamp(-self.fk.effort_limit.unsqueeze(0), self.fk.effort_limit.unsqueeze(0))
        r_jtorque = -1.0e-5 * (tau_pd**2).sum(dim=-1)

        unscaled_reward = (
            r_joint_pos
            + r_anc_pos
            + r_anc_ori
            + r_body_pos
            + r_body_ori
            + r_body_vel
            + r_body_ang
            + r_obj_pos
            + r_obj_ori
            + r_obj_vel
            + r_obj_ang
            + r_o2b_pos
            + r_o2b_ori
            + r_hoi_contact
            + r_avoid_feet
            + r_undesired
            + r_feet_slide
            + r_feet_air_time
            + r_act_rate
            + r_jlimit
            + r_jacc
            + r_jtorque
        )
        if imagination_shaping:
            # Sim2Real actuator protection on G1 parallel `ankle_roll` & 5 N*m `4010` wrist pitch/yaw motors
            act_scale_safe = self.fk.action_scale.clamp_min(1e-4).unsqueeze(0)
            ref_da_sh = (ref_target.joint_vel * self.step_dt) / act_scale_safe
            extra_tau_pen = -1.0e-5 * (self._extra_torque_weights * (tau_pd**2)).sum(dim=-1)
            extra_rate_pen = -0.18 * (self._extra_rate_weights * (((raw_action - prev_raw_action) - ref_da_sh) ** 2)).sum(dim=-1)
            unscaled_reward = unscaled_reward + extra_tau_pen + extra_rate_pen

            # Fine-grained ankle clearance Z tracking (indices [3, 6] = left/right ankle_roll_link)
            err_fz = ((body_pos_rel_w[:, [3, 6], 2] - fk_next.tracked_pos_w[:, [3, 6], 2]) ** 2).sum(dim=-1)
            unscaled_reward = unscaled_reward + 0.25 * torch.exp(-err_fz / (0.06**2))
            if self.torso_sway_weight > 0.0:
                # Penalize excess torso local roll/pitch sway relative to reference (preserves deliberate bending & yaw)
                w_anc_loc = mat_t_vec(fk_next.anchor_rotmat_w, fk_next.anchor_ang_vel_w)
                w_ref_loc = mat_t_vec(ref_anc_rotmat, ref_target.body_ang_vel_w[:, self.anchor_idx])
                err_sway_xy = ((w_anc_loc[:, :2] - w_ref_loc[:, :2]) ** 2).sum(dim=-1)
                unscaled_reward = unscaled_reward - self.torso_sway_weight * err_sway_xy
            if self.flat_feet_weight > 0.0:
                # Match stance foot sole gravity projection (roll/pitch) against reference (preserves natural heel/toe gait)
                R_ref_feet = (
                    ref_target.body_rotmat_w[:, [3, 6]]
                    if ref_target.body_rotmat_w is not None
                    else quat_to_rotmat(ref_target.body_quat_w[:, [3, 6]])
                )
                g_foot_xy = fk_next.tracked_rotmat_w[:, [3, 6], 2, :2]
                g_ref_foot_xy = R_ref_feet[:, :, 2, :2]
                err_flat = ((g_foot_xy - g_ref_foot_xy) ** 2).sum(dim=-1)
                pen_stance_flat = (err_flat * curr_feet_gnd.detach()).sum(dim=-1)
                unscaled_reward = unscaled_reward - self.flat_feet_weight * pen_stance_flat
            if self.stand_still_weight > 0.0:
                # Anti-tiptoe static stance constraint: active ONLY when reference feet & joints are stationary
                # AND reference pelvis is upright (keeps low-crouch box placement free for small recovery steps)
                ref_f_vxy = torch.sqrt(
                    (ref_target.body_lin_vel_w[:, [3, 6], :2] ** 2).sum(dim=-1) + 1e-8
                ).max(dim=-1)[0]
                ref_q_vel = torch.sqrt((ref_target.joint_vel ** 2).sum(dim=-1) + 1e-8)
                ref_pel_z = ref_target.body_pos_w[:, 0, 2]
                upright_gate = ((ref_pel_z - 0.58) / 0.08).clamp(0.0, 1.0)
                still_gate = (
                    (1.0 - ((ref_f_vxy - 0.02) / 0.04).clamp(0.0, 1.0))
                    * (1.0 - ((ref_q_vel - 0.15) / 0.25).clamp(0.0, 1.0))
                    * upright_gate
                )
                ankle_lift = (fk_next.contact_pos_w[:, 2:4, 2] - 0.036).clamp_min(0.0)
                pen_lift = (1.0 - p_lf_gnd) + (1.0 - p_rf_gnd) + (ankle_lift * 20.0).pow(2).sum(dim=-1)
                # Close the tilted toe-tip loophole (e.g. 8-deg tilt with p_gnd=1 & ankle_z=3.86cm)
                pen_flat = 25.0 * (fk_next.tracked_rotmat_w[:, [3, 6], 2, :2] ** 2).sum(dim=(-1, -2))
                pen_fvel = (fk_next.contact_lin_vel_w[:, 2:4] ** 2).sum(dim=(-1, -2))
                pen_qd = 0.02 * (qd_next ** 2).sum(dim=-1)
                unscaled_reward = unscaled_reward - self.stand_still_weight * still_gate * (
                    1.2 * pen_lift + pen_flat + 1.5 * pen_fvel + pen_qd
                )
            if self.profile.hoi_mode == "hands":
                # PartyMimic pelvis-frame 5cm wrist kernel + 0.30rad orientation kernel (decouples leg/root errors from hands)
                R_ref_pelvis = (
                    ref_target.body_rotmat_w[:, 0]
                    if ref_target.body_rotmat_w is not None
                    else quat_to_rotmat(ref_target.body_quat_w[:, 0])
                )
                R_ref_wrists = (
                    ref_target.body_rotmat_w[:, [10, 13]]
                    if ref_target.body_rotmat_w is not None
                    else quat_to_rotmat(ref_target.body_quat_w[:, [10, 13]])
                )
                R_rob_pelvis = fk_next.tracked_rotmat_w[:, 0]
                wp_rob_pel = mat_t_vec(
                    R_rob_pelvis.unsqueeze(1),
                    fk_next.tracked_pos_w[:, [10, 13]] - fk_next.tracked_pos_w[:, 0:1],
                )
                wp_ref_pel = mat_t_vec(
                    R_ref_pelvis.unsqueeze(1),
                    ref_target.body_pos_w[:, [10, 13]] - ref_target.body_pos_w[:, 0:1],
                )
                wR_rob_pel = mat_t_mul(R_rob_pelvis.unsqueeze(1), fk_next.tracked_rotmat_w[:, [10, 13]])
                wR_ref_pel = mat_t_mul(R_ref_pelvis.unsqueeze(1), R_ref_wrists)
                err_wrist_pel_p = ((wp_rob_pel - wp_ref_pel) ** 2).sum(dim=-1).mean(dim=-1)
                err_wrist_pel_q = (rotmat_error_magnitude(wR_rob_pel, wR_ref_pel) ** 2).mean(dim=-1)
                unscaled_reward = unscaled_reward + (
                    0.30 * torch.exp(-err_wrist_pel_p / (0.05**2))
                    + 0.15 * torch.exp(-err_wrist_pel_q / (0.30**2))
                )

                # Focused inner rubber-palm position, orientation & zero-slip locking in object frame during contact
                palm_off = self._palm_local_offset_from_wrist.unsqueeze(0)
                wrist_r_w = mat_vec(fk_next.tracked_rotmat_w[:, [10, 13]], palm_off)
                palm_w = fk_next.tracked_pos_w[:, [10, 13]] + wrist_r_w
                ref_palm_w = ref_target.body_pos_w[:, [10, 13]] + mat_vec(R_ref_wrists, palm_off)
                palm_in_obj = mat_t_vec(R_obj_w.unsqueeze(1), palm_w - obj_pos_w.unsqueeze(1))
                ref_palm_in_obj = mat_t_vec(R_ref_obj_w.unsqueeze(1), ref_palm_w - ref_target.obj_pos_w.unsqueeze(1))
                err_palm_p = ((palm_in_obj - ref_palm_in_obj) ** 2).sum(dim=-1).mean(dim=-1)
                err_palm_q = (rotmat_error_magnitude(o2b_R[:, [10, 13]], ref_o2b_R[:, [10, 13]]) ** 2).mean(dim=-1)
                unscaled_reward = unscaled_reward + c_label * (
                    0.65 * torch.exp(-err_palm_p / (0.045**2)) + 0.25 * torch.exp(-err_palm_q / (0.32**2))
                )
                if self.palm_slip_weight > 0.0:
                    # Penalize tangential palm-on-box slip velocity (especially vertical Z slip/re-grasping chatter!)
                    v_palm_w = fk_next.tracked_lin_vel_w[:, [10, 13]] + torch.linalg.cross(
                        fk_next.tracked_ang_vel_w[:, [10, 13]], wrist_r_w, dim=-1
                    )
                    v_box_pt_w = obj_v_w.unsqueeze(1) + torch.linalg.cross(
                        obj_w_w.unsqueeze(1), palm_w - obj_pos_w.unsqueeze(1), dim=-1
                    )
                    v_slip_obj = mat_t_vec(R_obj_w.unsqueeze(1), v_palm_w - v_box_pt_w)
                    slip_xz_sq = (v_slip_obj[..., 0] ** 2 + 1.5 * (v_slip_obj[..., 2] ** 2)).mean(dim=-1)
                    unscaled_reward = unscaled_reward - self.palm_slip_weight * c_label * slip_xz_sq
                if self.palm_sym_weight > 0.0:
                    # M3: Bilateral palm-sync & equal-height symmetry (active in 0.6s pre-grasp close & full contact!)
                    h_box = self._box_half.to(palm_in_obj.device).view(1, 1, 3)
                    ref_palm_clear = (
                        (ref_palm_in_obj.abs() - h_box).clamp_min(0.0).pow(2).sum(dim=-1).add(1e-10).sqrt().max(dim=-1).values
                    )
                    near_box_gate = (1.0 - (ref_palm_clear / 0.14)).clamp(0.0, 1.0)
                    grasp_sym_gate = torch.maximum(c_label, near_box_gate)
                    sym_y = (palm_in_obj[:, 0, 1] + palm_in_obj[:, 1, 1]) - (
                        ref_palm_in_obj[:, 0, 1] + ref_palm_in_obj[:, 1, 1]
                    )
                    sym_z = (palm_in_obj[:, 0, 2] - palm_in_obj[:, 1, 2]) - (
                        ref_palm_in_obj[:, 0, 2] - ref_palm_in_obj[:, 1, 2]
                    )
                    sym_x = (palm_in_obj[:, 0, 0] - palm_in_obj[:, 1, 0]) - (
                        ref_palm_in_obj[:, 0, 0] - ref_palm_in_obj[:, 1, 0]
                    )
                    pen_palm_sym = 0.25 * torch.tanh((sym_y ** 2 + 2.0 * (sym_z ** 2) + sym_x ** 2) / 0.25)
                    unscaled_reward = unscaled_reward - self.palm_sym_weight * grasp_sym_gate * pen_palm_sym
            # M2: World-frame active box load-stability & gait-arm-box resonance suppression (SteadyTray-in-BPTT)
            if self.load_acc_weight > 0.0:
                a_obj_w = (obj_v_w - obj_v_prev) / self.step_dt
                a_obj_sq = 100.0 * torch.tanh((a_obj_w ** 2).sum(dim=-1) / 100.0)
                unscaled_reward = unscaled_reward - self.load_acc_weight * c_label * a_obj_sq
            if self.load_vz_weight > 0.0:
                err_ov_z = 25.0 * torch.tanh(((obj_v_w[:, 2] - ref_target.obj_lin_vel_w[:, 2]) ** 2) / 25.0)
                unscaled_reward = unscaled_reward - self.load_vz_weight * c_label * err_ov_z
            if self.load_tilt_weight > 0.0:
                w_obj_loc = mat_t_vec(R_obj_w, obj_w_w)
                w_ref_obj_loc = mat_t_vec(R_ref_obj_w, ref_target.obj_ang_vel_w)
                err_obj_rp = 25.0 * torch.tanh(((w_obj_loc[:, :2] - w_ref_obj_loc[:, :2]) ** 2).sum(dim=-1) / 25.0)
                unscaled_reward = unscaled_reward - self.load_tilt_weight * c_label * err_obj_rp
            # M3: 5 N*m 4010 wrist pitch/yaw soft saturation guard (stays below +-10 WM clamp)
            if self.wrist_sat_weight > 0.0:
                pen_wsat = ((raw_action.abs() - 6.0).clamp_min(0.0).pow(2) * self._wrist_4010_mask).sum(dim=-1)
                unscaled_reward = unscaled_reward - self.wrist_sat_weight * pen_wsat
            # V2.2: Non-saturating upper-body + torso posture fidelity (blocks excessive backward-lean + straight-arm exploit
            # while remaining quadratic-gentle for +-3..5 deg heavy-load / +-15% box-size compliance; legs & wrists untouched!)
            if self.upper_posture_weight > 0.0 or self.lower_posture_weight > 0.0:
                R_ref_pel_p = (
                    ref_target.body_rotmat_w[:, 0]
                    if ref_target.body_rotmat_w is not None
                    else quat_to_rotmat(ref_target.body_quat_w[:, 0])
                )
                pen_posture = self.compute_posture_penalty(
                    q_next=q_next,
                    ref_q=ref_target.joint_pos,
                    pel_rotmat_w=fk_next.tracked_rotmat_w[:, 0],
                    ref_pel_rotmat_w=R_ref_pel_p,
                    anc_rotmat_w=fk_next.anchor_rotmat_w,
                    ref_anc_rotmat_w=ref_anc_rotmat,
                )
                unscaled_reward = unscaled_reward - pen_posture
            if self.elbow_pos_weight > 0.0:
                # Bilateral `elbow_link` (indices [9, 12]) position in `torso_link` local frame (SE(2)- & root-drift-invariant)
                elb_rob_tor = mat_t_vec(
                    fk_next.anchor_rotmat_w.unsqueeze(1),
                    fk_next.tracked_pos_w[:, [9, 12]] - fk_next.anchor_pos_w.unsqueeze(1),
                )
                elb_ref_tor = mat_t_vec(
                    ref_anc_rotmat.unsqueeze(1),
                    ref_target.body_pos_w[:, [9, 12]] - ref_anc_pos.unsqueeze(1),
                )
                err_elb_sq = ((elb_rob_tor - elb_ref_tor) ** 2).sum(dim=-1)  # (B, 2)
                delta_e = 0.08  # 8 cm Pseudo-Huber knee
                pen_elb_pos = ((delta_e ** 2) * (torch.sqrt(1.0 + err_elb_sq / (delta_e ** 2)) - 1.0)).sum(dim=-1)
                unscaled_reward = unscaled_reward - self.elbow_pos_weight * pen_elb_pos
            if (
                self.leg_clearance_weight > 0.0
                or self.leg_lat_corridor_weight > 0.0
                or self.leg_toe_in_weight > 0.0
            ):
                # V2.2/V2.3 Analytical 3x3 inter-leg capsule barrier + pelvis-frame lateral no-cross corridor + toe-in guard
                pen_leg_safety = self.compute_leg_safety_penalty(fk_next, root_ang_vel_w=root_w_next)
                unscaled_reward = unscaled_reward - pen_leg_safety
        step_reward = unscaled_reward * self.step_dt

        # ---- F. Smooth Sigmoid Soft Terminations (5 terms from BaseTerminationsCfg) ----
        # 1. bad_anchor_pos (threshold = 0.3m)
        d_anc_pos = torch.sqrt(err_anc_p + 1e-10)
        surv_anc_pos = torch.sigmoid((0.30 - d_anc_pos) / self.pos_term_temp)

        # 2. bad_anchor_ori (|proj_grav_z_ref - proj_grav_z_rob| > 0.8)
        if ref_target.anc_pg_z_ref is not None:
            pg_ref_z = ref_target.anc_pg_z_ref
        else:
            q_anc_n = quat_normalize(ref_anc_quat)
            pg_ref_z = 2.0 * (q_anc_n[:, 1] ** 2 + q_anc_n[:, 2] ** 2) - 1.0
        pg_rob_z = -fk_next.anchor_rotmat_w[:, 2, 2]
        d_anc_ori = torch.sqrt((pg_ref_z - pg_rob_z) ** 2 + 1e-10)
        surv_anc_ori = torch.sigmoid((0.80 - d_anc_ori) / self.ori_term_temp)

        # 3. ee_body_pos (any of 4 limbs relative error > 0.3m)
        ee_err = torch.sqrt(
            ((body_pos_rel_w[:, self.ee_indices] - fk_next.tracked_pos_w[:, self.ee_indices]) ** 2).sum(dim=-1)
            + 1e-10
        )  # (B, 4)
        surv_ee = torch.sigmoid((0.30 - ee_err) / self.pos_term_temp).prod(dim=-1)

        # 4. bad_obj_pos (threshold = 0.3m)
        d_obj_pos = torch.sqrt(err_op + 1e-10)
        surv_obj_pos = torch.sigmoid((0.30 - d_obj_pos) / self.pos_term_temp)

        # 5. bad_obj_ori (threshold = 0.8 rad)
        d_obj_ori = torch.sqrt(err_oq + 1e-10)
        surv_obj_ori = torch.sigmoid((0.80 - d_obj_ori) / self.ori_term_temp)

        p_survive = surv_anc_pos * surv_anc_ori * surv_ee * surv_obj_pos * surv_obj_ori
        p_term = (1.0 - p_survive).clamp(0.0, 1.0)

        info = {
            "rew/tracking_human": (r_joint_pos + r_anc_pos + r_anc_ori + r_body_pos + r_body_ori).detach(),
            "rew/tracking_obj": (r_obj_pos + r_obj_ori + r_obj_vel + r_obj_ang).detach(),
            "rew/interaction": (r_o2b_pos + r_o2b_ori + r_hoi_contact).detach(),
            "rew/feet_air_time": r_feet_air_time.detach(),
            "rew/reg": (r_act_rate + r_jlimit + r_jacc + r_jtorque + r_feet_slide + r_feet_air_time + r_undesired).detach(),
            "err/anchor_pos": d_anc_pos.detach(),
            "err/obj_pos": d_obj_pos.detach(),
            "term/p_term": p_term.detach(),
            "next_feet_air_time": next_feet_air_time,
            "curr_feet_gnd": curr_feet_gnd,
        }
        return step_reward, p_term, info

    def compute_termination_features(
        self,
        s_next: Tensor,
        ref_cur: RefFrame,
        fk_next: FKResult | None = None,
        obj_rotmat_w: Tensor | None = None,
    ) -> Tensor:
        """Compute 9-D analytical geometric termination features for `JointWorldModel.term_head`.

        Layout: `[d_anc_pos(1), d_anc_ori(1), ee_err(4), d_obj_pos(1), d_obj_ori(1), ref_anc_z(1)]`,
        matching all 5 criteria in SUGAR's `BaseTerminationsCfg`.
        """
        if fk_next is None:
            fk_next = self.run_fk(s_next, with_quat=False, with_anchor_quat=False)
        obj_pos_w = s_next[:, 71:74]
        R_obj_w = (
            obj_rotmat_w
            if obj_rotmat_w is not None
            else quat_to_rotmat(quat_normalize(s_next[:, 74:78]))
        )

        ref_anc_pos = ref_cur.body_pos_w[:, self.anchor_idx]
        ref_anc_quat = ref_cur.body_quat_w[:, self.anchor_idx]
        R_ref_obj_w = (
            ref_cur.obj_rotmat_w
            if ref_cur.obj_rotmat_w is not None
            else quat_to_rotmat(ref_cur.obj_quat_w)
        )
        body_pos_rel_w, _ = self._compute_relative_ref_bodies_mat(fk_next, ref_cur)

        d_anc_pos = torch.sqrt(((ref_anc_pos - fk_next.anchor_pos_w) ** 2).sum(dim=-1, keepdim=True) + 1e-10)
        if ref_cur.anc_pg_z_ref is not None:
            pg_ref_z = ref_cur.anc_pg_z_ref
        else:
            q_anc_n = quat_normalize(ref_anc_quat)
            pg_ref_z = 2.0 * (q_anc_n[:, 1] ** 2 + q_anc_n[:, 2] ** 2) - 1.0
        pg_rob_z = -fk_next.anchor_rotmat_w[:, 2, 2]
        d_anc_ori = torch.sqrt((pg_ref_z - pg_rob_z) ** 2 + 1e-10).unsqueeze(-1)

        ee_err = torch.sqrt(
            ((body_pos_rel_w[:, self.ee_indices] - fk_next.tracked_pos_w[:, self.ee_indices]) ** 2).sum(dim=-1)
            + 1e-10
        )  # (B, 4)

        d_obj_pos = torch.sqrt(((ref_cur.obj_pos_w - obj_pos_w) ** 2).sum(dim=-1, keepdim=True) + 1e-10)
        d_obj_ori = rotmat_error_magnitude(R_ref_obj_w, R_obj_w).unsqueeze(-1)
        ref_anc_z = ref_anc_pos[:, 2:3]

        return torch.cat([d_anc_pos, d_anc_ori, ee_err, d_obj_pos, d_obj_ori, ref_anc_z], dim=-1)

    def compute_hard_termination(
        self,
        s_next: Tensor,
        ref_cur: RefFrame,
        fk_next: FKResult | None = None,
        obj_rotmat_w: Tensor | None = None,
    ) -> Tensor:
        """Exact boolean reproduction of SUGAR's 5 `BaseTerminationsCfg` failure checks."""
        tf = self.compute_termination_features(s_next, ref_cur, fk_next=fk_next, obj_rotmat_w=obj_rotmat_w)
        bad_anc_pos = tf[:, 0] > 0.30
        bad_anc_ori = tf[:, 1] > 0.80
        bad_ee = (tf[:, 2:6] > 0.30).any(dim=-1)
        bad_obj_pos = tf[:, 6] > 0.30
        bad_obj_ori = tf[:, 7] > 0.80
        return bad_anc_pos | bad_anc_ori | bad_ee | bad_obj_pos | bad_obj_ori
