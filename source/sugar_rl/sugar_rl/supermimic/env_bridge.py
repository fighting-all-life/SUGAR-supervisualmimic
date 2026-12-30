"""Bridge between IsaacLab `ManagerBasedRLEnv` (SUGAR tasks) and SuperMimic differentiable HOI engine.

Responsibilities:
1. Extract 84-D env-origin-normalized human-object state `(s_robot, s_obj)` from IsaacLab scene.
2. Extract 37-D physical domain randomization vector `xi` per environment at startup
   (foot collision-shape friction, object friction/mass scale, joint default offsets, zero-mean torso COM offset).
3. Extract 5-D ground-truth contact vector `[hoi_obj, feet_obj, lf_gnd, rf_gnd, undesired_body_fraction]`
   and 2-D `feet_air_time` from IsaacLab `ContactSensor` instances.
4. Intercept `interval` velocity-push perturbations (`push_robot`, `push_object`, `push_robot_sit`)
   with exact `contact_label` filtering for `on_contact` pushes.
5. Pre-cache `MotionLoader` tensors once on GPU to avoid repeated 35->14 body advanced-indexing copies,
   and run a strict per-slice startup alignment assertion on `PrivilegedCfg` (& `TeacherCfg`).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import re
from typing import Any

import torch
from torch import Tensor

from .hoi_task import (
    CONTACT_DIM,
    FUTURE_FRAMES,
    HISTORY_LEN,
    PRIVILEGED_OBS_DIM,
    PRIVILEGED_OBS_SLICES,
    RefFrame,
    RefFutureWindow,
    SDIM,
    SugarHOITask,
    TRACKER_OBS_DIM,
    XI_DELAY_DIM,
    XI_DIM,
    resolve_task_profile,
)
from .rotations import mat_t_mul, mat_t_vec, quat_normalize, quat_to_rotmat
from .urdf_kinematics import FastTreeKinematics


def _resolve_undesired_body_ids(
    cf_names: list[str],
    task_name: str,
    hoi_mode: str,
    rew_mgr: Any = None,
) -> list[int]:
    """Resolve `undesired_contacts` body indices dynamically from `env.reward_manager` when present.

    Matches IsaacLab's `SceneEntityCfg.resolve()` / `find_bodies()` regex semantics, while falling
    back cleanly to task defaults in Inference / unit-test contexts without a live `reward_manager`.
    """
    if rew_mgr is not None:
        term_names = getattr(rew_mgr, "_term_names", [])
        term_cfgs = getattr(rew_mgr, "_term_cfgs", [])
        cfg_map = dict(zip(term_names, term_cfgs))
        if "undesired_contacts" in cfg_map:
            uc_params = getattr(cfg_map["undesired_contacts"], "params", None) or {}
            s_cfg = uc_params.get("sensor_cfg")
            if s_cfg is not None:
                b_ids = getattr(s_cfg, "body_ids", None)
                if isinstance(b_ids, Tensor):
                    return [int(x) for x in b_ids.detach().cpu().tolist()]
                if isinstance(b_ids, (list, tuple)):
                    return [int(x) for x in b_ids]
                b_names = getattr(s_cfg, "body_names", None)
                if b_names:
                    pats = [b_names] if isinstance(b_names, str) else list(b_names)
                    matched = [
                        i
                        for i, n in enumerate(cf_names)
                        if any(re.fullmatch(p, n) for p in pats)
                    ]
                    if matched:
                        return matched
                if isinstance(b_ids, slice) and b_ids == slice(None):
                    return list(range(len(cf_names)))

    allowed = {"left_ankle_roll_link", "right_ankle_roll_link"}
    if hoi_mode == "hands":
        allowed.update({"left_rubber_hand", "right_rubber_hand"})
        if task_name == "CarryBox":
            allowed.update({"left_wrist_yaw_link", "right_wrist_yaw_link"})
        elif task_name == "StandBottle":
            allowed.update({"left_knee_link", "right_knee_link"})
    elif hoi_mode == "sit":
        for n in cf_names:
            if "hip" in n or "pelvis" in n:
                allowed.add(n)

    return [i for i, n in enumerate(cf_names) if n not in allowed]


def scale_physx_cfg_for_num_envs(env_cfg: Any) -> None:
    """Scale PhysX GPU collision buffer capacities proportionally when `num_envs > 4096`."""
    num_envs = int(getattr(getattr(env_cfg, "scene", None), "num_envs", 0))
    physx = getattr(getattr(env_cfg, "sim", None), "physx", None)
    if num_envs > 4096 and physx is not None:
        scale = (num_envs + 4095) // 4096
        cur_patch = int(getattr(physx, "gpu_max_rigid_patch_count", 10 * 2**15))
        physx.gpu_max_rigid_patch_count = max(cur_patch, scale * 10 * 2**15)
        cur_contact = int(getattr(physx, "gpu_max_rigid_contact_count", 2**23))
        physx.gpu_max_rigid_contact_count = max(cur_contact, scale * 2**22)
        if hasattr(physx, "gpu_found_lost_pairs_capacity"):
            cur_fl = int(getattr(physx, "gpu_found_lost_pairs_capacity", 2**21))
            physx.gpu_found_lost_pairs_capacity = max(cur_fl, scale * 2**20)
        if hasattr(physx, "gpu_total_aggregate_pairs_capacity"):
            cur_agg = int(getattr(physx, "gpu_total_aggregate_pairs_capacity", 2**21))
            physx.gpu_total_aggregate_pairs_capacity = max(cur_agg, scale * 2**20)


def assert_privileged_obs_aligned(
    obs_analytic: Tensor,
    obs_sim: Tensor,
    atol: float = 5e-3,
    label: str = "critic",
) -> tuple[float, str]:
    """Compare analytical vs simulator 890-D privileged observations across all 18 terms; raise on mismatch."""
    if obs_analytic.shape != obs_sim.shape:
        raise AssertionError(
            f"[{label}] Privileged obs shape mismatch: analytic={tuple(obs_analytic.shape)} vs sim={tuple(obs_sim.shape)}"
        )
    if not torch.isfinite(obs_analytic).all() or not torch.isfinite(obs_sim).all():
        raise AssertionError(f"[{label}] Non-finite values detected during startup observation alignment check!")

    diff = (obs_analytic - obs_sim).abs()
    worst_err = -1.0
    worst_name = "none"
    failing: list[str] = []

    for name, start, end in PRIVILEGED_OBS_SLICES:
        seg_err = float(diff[:, start:end].max().item())
        if seg_err > worst_err:
            worst_err = seg_err
            worst_name = f"{name}[{start}:{end}]"
        if seg_err > atol:
            failing.append(f"{name}[{start}:{end}]={seg_err:.6f}")

    if failing:
        raise AssertionError(
            f"[{label}] Privileged observation alignment failed (atol={atol:.1e}, worst={worst_name} @ {worst_err:.6f}). "
            f"Failing slices: {', '.join(failing)}"
        )
    return worst_err, worst_name


@dataclass
class MotionImaginationSlice:
    """Pre-sliced reference tensors over an entire H-step imagination horizon (+K lookahead)."""

    fut_joint_pos: Tensor         # (B, H+K, 29)
    fut_joint_vel: Tensor         # (B, H+K, 29)
    fut_anchor_pos_w: Tensor      # (B, H+K, 3)
    fut_anchor_quat_w: Tensor     # (B, H+K, 4)
    fut_obj_pos_w: Tensor         # (B, H+K, 3)
    fut_obj_quat_w: Tensor        # (B, H+K, 4)
    fut_obj_lin_vel_w: Tensor     # (B, H+K, 3)
    fut_obj_ang_vel_w: Tensor     # (B, H+K, 3)
    fut_anchor_rotmat_w: Tensor | None = None  # (B, H+K, 3, 3)
    fut_obj_rotmat_w: Tensor | None = None     # (B, H+K, 3, 3)

    body_pos_w: Tensor | None = None        # (B, H, 14, 3)
    body_quat_w: Tensor | None = None       # (B, H, 14, 4)
    body_rotmat_w: Tensor | None = None     # (B, H, 14, 3, 3)
    body_lin_vel_w: Tensor | None = None    # (B, H, 14, 3)
    body_ang_vel_w: Tensor | None = None    # (B, H, 14, 3)
    contact_label: Tensor | None = None     # (B, H)
    o2b_pos_ref: Tensor | None = None       # (B, H, 14, 3)
    o2b_rotmat_ref: Tensor | None = None    # (B, H, 14, 3, 3)
    anc_pg_z_ref: Tensor | None = None      # (B, H)
    traj_done: Tensor | None = None         # (B, H) bool


class MotionReferenceAdapter:
    """Fast batched slicer over SUGAR's `MotionLoader` tensors with one-time GPU tensor caching."""

    MAX_PRECOMPUTE_FRAMES: int = 1_500_000
    PRECOMPUTE_MOTION_CHUNK: int = 64

    def __init__(
        self,
        motion_loader: Any,
        anchor_body_idx: int = 7,
        future_frames: int = FUTURE_FRAMES,
        anchor_only: bool = False,
        max_precompute_frames: int | None = None,
    ) -> None:
        self.motion = motion_loader
        self.anchor_body_idx = anchor_body_idx
        self.future_frames = future_frames
        self.anchor_only = anchor_only
        frame_limit = self.MAX_PRECOMPUTE_FRAMES if max_precompute_frames is None else int(max_precompute_frames)

        self.lengths: Tensor = motion_loader.time_step_total_permotion.long()
        self.num_motions: int = int(motion_loader.num_motion)
        self.device = self.lengths.device

        # Cache direct tensor references once so `get_frame` / `get_future_window` never trigger
        # `MotionLoader.body_*_w` property copies (`_body_pos_w[:, :, _body_indexes]`) every step!
        self.joint_pos: Tensor = motion_loader.joint_pos
        self.joint_vel: Tensor = motion_loader.joint_vel
        self.obj_pos: Tensor = motion_loader.obj_pos
        self.obj_quat: Tensor = motion_loader.obj_quat
        self.obj_lin_vel: Tensor = motion_loader.obj_lin_vel
        self.obj_ang_vel: Tensor = motion_loader.obj_ang_vel
        self.contact_label: Tensor = motion_loader.contact_label

        self.body_rotmat_w: Tensor | None = None
        self.anchor_rotmat_w: Tensor | None = None
        self.obj_rotmat: Tensor | None = None
        self.o2b_pos_ref: Tensor | None = None
        self.o2b_rotmat_ref: Tensor | None = None
        self.anc_pg_z_ref: Tensor | None = None

        if anchor_only and hasattr(motion_loader, "_body_pos_w") and hasattr(motion_loader, "_body_indexes"):
            raw_anc_idx = int(motion_loader._body_indexes[anchor_body_idx])
            self.body_pos_w: Tensor | None = None
            self.body_quat_w: Tensor | None = None
            self.body_lin_vel_w: Tensor | None = None
            self.body_ang_vel_w: Tensor | None = None
            self.anchor_pos_w: Tensor = motion_loader._body_pos_w[:, :, raw_anc_idx].contiguous()
            self.anchor_quat_w: Tensor = motion_loader._body_quat_w[:, :, raw_anc_idx].contiguous()

            total_frames = int(self.anchor_pos_w.shape[0] * self.anchor_pos_w.shape[1])
            if total_frames <= frame_limit:
                M, T = self.anchor_pos_w.shape[:2]
                chunk = max(1, self.PRECOMPUTE_MOTION_CHUNK)
                with torch.no_grad():
                    anc_rot_buf = torch.empty((M, T, 3, 3), dtype=torch.float32, device=self.device)
                    obj_rot_buf = torch.empty((M, T, 3, 3), dtype=torch.float32, device=self.device)
                    for s in range(0, M, chunk):
                        e = min(M, s + chunk)
                        anc_rot_buf[s:e] = quat_to_rotmat(self.anchor_quat_w[s:e])
                        obj_rot_buf[s:e] = quat_to_rotmat(self.obj_quat[s:e])
                    self.anchor_rotmat_w = anc_rot_buf
                    self.obj_rotmat = obj_rot_buf
        else:
            self.body_pos_w = motion_loader.body_pos_w.contiguous()
            self.body_quat_w = motion_loader.body_quat_w.contiguous()
            self.body_lin_vel_w = motion_loader.body_lin_vel_w.contiguous()
            self.body_ang_vel_w = motion_loader.body_ang_vel_w.contiguous()
            self.anchor_pos_w = self.body_pos_w[:, :, anchor_body_idx]
            self.anchor_quat_w = self.body_quat_w[:, :, anchor_body_idx]

            # Precompute static object-to-body transforms & rotation matrices in chunks so Stage 3 Tracker
            # (~350k+ refined frames) stays on the cached fast path without transient multi-GB allocations.
            M, T, nb = self.body_pos_w.shape[:3]
            total_frames = int(M * T)
            if total_frames <= frame_limit:
                chunk = max(1, self.PRECOMPUTE_MOTION_CHUNK)
                with torch.no_grad():
                    body_rot_buf = torch.empty((M, T, nb, 3, 3), dtype=torch.float32, device=self.device)
                    obj_rot_buf = torch.empty((M, T, 3, 3), dtype=torch.float32, device=self.device)
                    o2b_p_buf = torch.empty((M, T, nb, 3), dtype=torch.float32, device=self.device)
                    o2b_r_buf = torch.empty((M, T, nb, 3, 3), dtype=torch.float32, device=self.device)
                    for s in range(0, M, chunk):
                        e = min(M, s + chunk)
                        b_rot_c = quat_to_rotmat(self.body_quat_w[s:e])
                        o_rot_c = quat_to_rotmat(self.obj_quat[s:e])
                        body_rot_buf[s:e] = b_rot_c
                        obj_rot_buf[s:e] = o_rot_c
                        o2b_p_buf[s:e] = mat_t_vec(
                            b_rot_c, self.obj_pos[s:e].unsqueeze(2) - self.body_pos_w[s:e]
                        )
                        o2b_r_buf[s:e] = mat_t_mul(b_rot_c, o_rot_c.unsqueeze(2))
                    self.body_rotmat_w = body_rot_buf
                    self.anchor_rotmat_w = body_rot_buf[:, :, anchor_body_idx]
                    self.obj_rotmat = obj_rot_buf
                    self.o2b_pos_ref = o2b_p_buf
                    self.o2b_rotmat_ref = o2b_r_buf
                    self.anc_pg_z_ref = -self.anchor_rotmat_w[..., 2, 2].contiguous()

    def clamp_timesteps(self, motion_ids: Tensor, time_steps: Tensor) -> Tensor:
        max_t = (self.lengths[motion_ids] - 1).clamp_min(0)
        return time_steps.clamp(min=0).minimum(max_t)

    def is_done(self, motion_ids: Tensor, time_steps: Tensor) -> Tensor:
        return time_steps >= self.lengths[motion_ids]

    def get_frame(self, motion_ids: Tensor, time_steps: Tensor) -> RefFrame:
        if self.body_pos_w is None or self.body_quat_w is None or self.body_lin_vel_w is None or self.body_ang_vel_w is None:
            raise RuntimeError("`get_frame` called on an `anchor_only=True` MotionReferenceAdapter.")
        t = self.clamp_timesteps(motion_ids, time_steps)
        return RefFrame(
            joint_pos=self.joint_pos[motion_ids, t],
            joint_vel=self.joint_vel[motion_ids, t],
            body_pos_w=self.body_pos_w[motion_ids, t],
            body_quat_w=self.body_quat_w[motion_ids, t],
            body_lin_vel_w=self.body_lin_vel_w[motion_ids, t],
            body_ang_vel_w=self.body_ang_vel_w[motion_ids, t],
            obj_pos_w=self.obj_pos[motion_ids, t],
            obj_quat_w=self.obj_quat[motion_ids, t],
            obj_lin_vel_w=self.obj_lin_vel[motion_ids, t],
            obj_ang_vel_w=self.obj_ang_vel[motion_ids, t],
            contact_label=self.contact_label[motion_ids, t].float(),
            body_rotmat_w=self.body_rotmat_w[motion_ids, t] if self.body_rotmat_w is not None else None,
            obj_rotmat_w=self.obj_rotmat[motion_ids, t] if self.obj_rotmat is not None else None,
            o2b_pos_ref=self.o2b_pos_ref[motion_ids, t] if self.o2b_pos_ref is not None else None,
            o2b_rotmat_ref=self.o2b_rotmat_ref[motion_ids, t] if self.o2b_rotmat_ref is not None else None,
            anc_pg_z_ref=self.anc_pg_z_ref[motion_ids, t] if self.anc_pg_z_ref is not None else None,
        )

    def get_future_window(self, motion_ids: Tensor, time_steps: Tensor) -> RefFutureWindow:
        K = self.future_frames
        offsets = torch.arange(K, device=self.device, dtype=torch.long).unsqueeze(0)  # (1, K)
        max_t = (self.lengths[motion_ids] - 1).clamp_min(0).unsqueeze(1)              # (B, 1)
        fut_t = (time_steps.unsqueeze(1) + offsets).clamp(min=0).minimum(max_t)       # (B, K)
        m_ids = motion_ids.unsqueeze(1).expand(-1, K)                                 # (B, K)

        return RefFutureWindow(
            joint_pos=self.joint_pos[m_ids, fut_t],
            joint_vel=self.joint_vel[m_ids, fut_t],
            anchor_pos_w=self.anchor_pos_w[m_ids, fut_t],
            anchor_quat_w=self.anchor_quat_w[m_ids, fut_t],
            obj_pos_w=self.obj_pos[m_ids, fut_t],
            obj_quat_w=self.obj_quat[m_ids, fut_t],
            obj_lin_vel_w=self.obj_lin_vel[m_ids, fut_t],
            obj_ang_vel_w=self.obj_ang_vel[m_ids, fut_t],
            anchor_rotmat_w=self.anchor_rotmat_w[m_ids, fut_t] if self.anchor_rotmat_w is not None else None,
            obj_rotmat_w=self.obj_rotmat[m_ids, fut_t] if self.obj_rotmat is not None else None,
        )

    @torch.no_grad()
    def get_imagination_slice(
        self, motion_ids: Tensor, t_0: Tensor, horizon: int, need_ref_cur: bool = True
    ) -> MotionImaginationSlice:
        """Gather all horizon (+ lookahead) reference tensors in one batched GPU lookup."""
        L_fut = horizon + self.future_frames
        offsets = torch.arange(L_fut, device=self.device, dtype=torch.long).unsqueeze(0)
        lens = self.lengths[motion_ids].unsqueeze(1)
        max_t = (lens - 1).clamp_min(0)
        raw_t = t_0.unsqueeze(1) + offsets
        fut_t = raw_t.clamp(min=0).minimum(max_t)
        m_fut = motion_ids.unsqueeze(1).expand(-1, L_fut)

        out = MotionImaginationSlice(
            fut_joint_pos=self.joint_pos[m_fut, fut_t],
            fut_joint_vel=self.joint_vel[m_fut, fut_t],
            fut_anchor_pos_w=self.anchor_pos_w[m_fut, fut_t],
            fut_anchor_quat_w=self.anchor_quat_w[m_fut, fut_t],
            fut_obj_pos_w=self.obj_pos[m_fut, fut_t],
            fut_obj_quat_w=self.obj_quat[m_fut, fut_t],
            fut_obj_lin_vel_w=self.obj_lin_vel[m_fut, fut_t],
            fut_obj_ang_vel_w=self.obj_ang_vel[m_fut, fut_t],
            fut_anchor_rotmat_w=self.anchor_rotmat_w[m_fut, fut_t] if self.anchor_rotmat_w is not None else None,
            fut_obj_rotmat_w=self.obj_rotmat[m_fut, fut_t] if self.obj_rotmat is not None else None,
        )
        if need_ref_cur:
            if self.body_pos_w is None:
                raise RuntimeError("`need_ref_cur=True` on an `anchor_only=True` MotionReferenceAdapter.")
            cur_t = fut_t[:, :horizon]
            m_cur = m_fut[:, :horizon]
            out.body_pos_w = self.body_pos_w[m_cur, cur_t]
            out.body_quat_w = self.body_quat_w[m_cur, cur_t]
            out.body_lin_vel_w = self.body_lin_vel_w[m_cur, cur_t]
            out.body_ang_vel_w = self.body_ang_vel_w[m_cur, cur_t]
            out.contact_label = self.contact_label[m_cur, cur_t].float()
            out.body_rotmat_w = self.body_rotmat_w[m_cur, cur_t] if self.body_rotmat_w is not None else None
            out.o2b_pos_ref = self.o2b_pos_ref[m_cur, cur_t] if self.o2b_pos_ref is not None else None
            out.o2b_rotmat_ref = self.o2b_rotmat_ref[m_cur, cur_t] if self.o2b_rotmat_ref is not None else None
            out.anc_pg_z_ref = self.anc_pg_z_ref[m_cur, cur_t] if self.anc_pg_z_ref is not None else None
            out.traj_done = (t_0.unsqueeze(1) + 1 + offsets[:, :horizon]) >= lens
        return out

    @torch.no_grad()
    def clone_to(self, target_device: torch.device | str) -> "MotionReferenceAdapter":
        """Clone pre-cached reference tensors onto `target_device` (e.g. `cuda:1` Learner GPU) without recomputing."""
        dst = torch.device(target_device)
        if dst == self.device:
            return self
        clone = object.__new__(MotionReferenceAdapter)
        clone.motion = None
        clone.anchor_body_idx = self.anchor_body_idx
        clone.future_frames = self.future_frames
        clone.anchor_only = self.anchor_only
        clone.num_motions = self.num_motions
        clone.device = dst
        for attr in (
            "lengths",
            "joint_pos",
            "joint_vel",
            "obj_pos",
            "obj_quat",
            "obj_lin_vel",
            "obj_ang_vel",
            "contact_label",
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
            "anchor_pos_w",
            "anchor_quat_w",
            "body_rotmat_w",
            "anchor_rotmat_w",
            "obj_rotmat",
            "o2b_pos_ref",
            "o2b_rotmat_ref",
            "anc_pg_z_ref",
        ):
            val = getattr(self, attr, None)
            setattr(clone, attr, val.to(dst) if isinstance(val, Tensor) else val)
        return clone


class SugarEnvBridge:
    """Adapter around IsaacLab `ManagerBasedRLEnv` for SuperMimic training & verification."""

    def __init__(
        self,
        env: Any,
        task_name_or_id: str,
        urdf_path: str | None = None,
        verify_obs_on_init: bool = True,
        obs_verify_atol: float = 5e-3,
        verify_reward_on_init: bool = True,
        rew_verify_atol: float = 2.5e-2,
        use_box_sdf: bool = False,
        box_sdf_probes: int = 15,
        history_len: int = HISTORY_LEN,
        use_delay_xi: bool = False,
    ) -> None:
        self._use_delay_xi = bool(use_delay_xi)
        # Unwrap gym wrappers (e.g. RecordVideo) to reach ManagerBasedRLEnv
        self.wrapped_env = env
        self.env = env.unwrapped
        self.device: torch.device = torch.device(self.env.device)
        self.num_envs: int = int(self.env.num_envs)
        self.step_dt: float = float(self.env.step_dt)

        self.robot = self.env.scene["robot"]
        self.obj = self.env.scene["obj"]
        self.motion_cmd = self.env.command_manager.get_term("motion")

        # Build differentiable kinematics & sync nominal joint defaults, COM offsets, and PD gains
        self.fk = FastTreeKinematics(
            urdf_or_xml_path=urdf_path,
            env_joint_names=list(self.robot.joint_names),
            device=self.device,
        )
        live_scale = None
        for term_name in ("JointPositionAction", "joint_pos"):
            try:
                jpos_term = self.env.action_manager.get_term(term_name)
                scale_attr = getattr(jpos_term, "_scale", None)
                if isinstance(scale_attr, Tensor):
                    live_scale = scale_attr[0] if scale_attr.ndim == 2 else scale_attr
                    break
                if isinstance(scale_attr, (int, float)):
                    live_scale = torch.full(
                        (len(self.robot.joint_names),), float(scale_attr), dtype=torch.float32, device=self.device
                    )
                    break
            except Exception:
                continue
        self.fk.sync_from_isaaclab_robot(self.robot, action_scale=live_scale)
        self.task = SugarHOITask(
            self.fk,
            task_name_or_id=task_name_or_id,
            step_dt=self.step_dt,
            use_box_sdf=use_box_sdf,
            box_sdf_probes=box_sdf_probes,
            history_len=history_len,
        )
        self.profile = self.task.profile

        # Reference motion adapters (Teacher adapter only needs anchor poses -> 14x less VRAM)
        self.motion_ref = MotionReferenceAdapter(
            self.motion_cmd.motion, anchor_body_idx=self.fk.anchor_tracked_idx, anchor_only=False
        )
        self.teacher_motion_ref = (
            MotionReferenceAdapter(
                self.motion_cmd.teacher_motion, anchor_body_idx=self.fk.anchor_tracked_idx, anchor_only=True
            )
            if getattr(self.motion_cmd, "teacher_motion", None) is not None
            else None
        )

        # Track interval velocity pushes per step
        self._pushed_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._install_push_hooks()

        # Cache sensor body indices & sync live reward parameters (undesired body count / thresholds)
        self._setup_contact_indices()
        self._sync_live_reward_params()

        # Pre-reset terminal state & contact capture buffers (eliminates auto-reset survivorship bias)
        self._capture_pre_reset_enabled: bool = False
        self._orig_reset_idx: Any = None
        self._reset_in_step = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._captured_pre_reset_state = torch.zeros((self.num_envs, SDIM), dtype=torch.float32, device=self.device)
        self._captured_pre_reset_contacts = torch.zeros(
            (self.num_envs, CONTACT_DIM), dtype=torch.float32, device=self.device
        )
        self._pre_reset_state = torch.zeros_like(self._captured_pre_reset_state)
        self._pre_reset_contacts = torch.zeros_like(self._captured_pre_reset_contacts)
        self._last_terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._install_reset_hook()

        try:
            sensors = self.env.scene.sensors
            obj_nb = int(getattr(self.obj, "num_bodies", 1))
            obj_m0 = float(self.obj.data.default_mass[0].sum().item())
            lh_nb = len(sensors["left_hand_forces"].body_names)
            rh_nb = len(sensors["right_hand_forces"].body_names)
            lh_shp = tuple(sensors["left_hand_forces"].data.force_matrix_w_history.shape)
            print(
                f"[SuperMimic Bridge] Scene & Contact verified "
                f"(obj_bodies={obj_nb}, obj_default_mass={obj_m0:.3f}kg, "
                f"lh_bodies={lh_nb}, rh_bodies={rh_nb}, lh_force_hist_shape={lh_shp}, "
                f"undesired_bodies={int(self._undesired_body_ids.numel())}, "
                f"undesired_w={self.profile.undesired_weight}, undesired_thresh={self._undesired_thresh}N)"
            )
        except Exception:
            pass

        # Cache static startup domain randomization vector `xi` & ground-truth box load `[log(m/0.75), com_xyz/0.04]`
        self.env_xi: Tensor = self.extract_xi()
        self.env_obj_load_gt: Tensor = self.extract_obj_load_gt()

        # Reset env once to initialize buffers cleanly
        obs_dict, _ = self.wrapped_env.reset()
        self.current_obs_dict: dict[str, Tensor] = obs_dict

        if verify_obs_on_init:
            self._verify_privileged_obs_alignment(
                atol=obs_verify_atol,
                verify_reward=verify_reward_on_init,
                rew_atol=rew_verify_atol,
            )

        self._pre_reset_state = self.get_joint_state()
        self._pre_reset_contacts = self.get_ground_truth_contacts()
        self._last_terminated.zero_()

        # Desynchronize episode timeout counters in training mode (matches RSL-RL `init_at_random_ep_len=True`)
        m_cfg = getattr(self.motion_cmd, "cfg", None)
        is_eval_or_rollout = bool(getattr(m_cfg, "rollout_traj", False) or getattr(m_cfg, "eval_mode", False))
        max_ep_len = int(getattr(self.env, "max_episode_length", 0))
        if (not is_eval_or_rollout) and max_ep_len > 1 and hasattr(self.env, "episode_length_buf"):
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=max_ep_len)

    def _install_reset_hook(self) -> None:
        """Hook `env._reset_idx(env_ids)` to snapshot pre-reset terminal states & contacts before overwrite."""
        orig_reset_idx = getattr(self.env, "_reset_idx", None)
        if not callable(orig_reset_idx):
            return
        self._orig_reset_idx = orig_reset_idx

        @functools.wraps(orig_reset_idx)
        def _hooked_reset_idx(env_ids, *args, **kwargs):
            if self._capture_pre_reset_enabled and env_ids is not None and len(env_ids) > 0:
                self._captured_pre_reset_state[env_ids] = self._read_joint_state_subset(env_ids)
                self._captured_pre_reset_contacts[env_ids] = self.get_ground_truth_contacts()[env_ids]
                self._reset_in_step[env_ids] = True
            return orig_reset_idx(env_ids, *args, **kwargs)

        self.env._reset_idx = _hooked_reset_idx

    @torch.no_grad()
    def _read_joint_state_subset(self, env_ids: Any) -> Tensor:
        origins = self.env.scene.env_origins[env_ids]
        r_data = self.robot.data
        o_data = self.obj.data
        return SugarHOITask.pack_state(
            root_pos=r_data.root_pos_w[env_ids] - origins,
            root_quat=r_data.root_quat_w[env_ids],
            q=r_data.joint_pos[env_ids],
            root_lin_vel=r_data.root_lin_vel_w[env_ids],
            root_ang_vel=r_data.root_ang_vel_w[env_ids],
            qd=r_data.joint_vel[env_ids],
            obj_pos=o_data.root_pos_w[env_ids] - origins,
            obj_quat=o_data.root_quat_w[env_ids],
            obj_lin_vel=o_data.root_lin_vel_w[env_ids],
            obj_ang_vel=o_data.root_ang_vel_w[env_ids],
        )

    def _install_push_hooks(self) -> None:
        """Wrap interval push event functions so `_pushed_mask` records exact pushed env_ids."""
        ev_mgr = getattr(self.env, "event_manager", None)
        if ev_mgr is None:
            return
        interval_cfgs = getattr(ev_mgr, "_mode_term_cfgs", {}).get("interval", [])
        interval_names = getattr(ev_mgr, "_mode_term_names", {}).get("interval", [])
        for name, term_cfg in zip(interval_names, interval_cfgs):
            if "push" in str(name).lower() and callable(getattr(term_cfg, "func", None)):
                orig_fn = term_cfg.func
                is_on_contact = "on_contact" in getattr(orig_fn, "__name__", "")

                @functools.wraps(orig_fn)
                def _hooked_fn(env_arg, env_ids, *args, _orig=orig_fn, _on_c=is_on_contact, **kwargs):
                    if env_ids is not None and len(env_ids) > 0:
                        if _on_c:
                            c_mask = self.motion_cmd.contact_label[env_ids].bool()
                            if c_mask.any():
                                self._pushed_mask[env_ids[c_mask]] = True
                        else:
                            self._pushed_mask[env_ids] = True
                    return _orig(env_arg, env_ids, *args, **kwargs)

                term_cfg.func = _hooked_fn

    def _setup_contact_indices(self) -> None:
        sensors = self.env.scene.sensors
        cf_sensor = sensors["contact_forces"]
        cf_names = list(cf_sensor.body_names)

        self._lf_idx = cf_names.index("left_ankle_roll_link")
        self._rf_idx = cf_names.index("right_ankle_roll_link")

        rew_mgr = getattr(self.env, "reward_manager", None)
        undesired_ids = _resolve_undesired_body_ids(
            cf_names=cf_names,
            task_name=self.profile.task_name,
            hoi_mode=self.profile.hoi_mode,
            rew_mgr=rew_mgr,
        )
        self._undesired_body_ids = torch.tensor(undesired_ids, dtype=torch.long, device=self.device)
        self._undesired_thresh = self.profile.undesired_threshold
        self.profile.num_undesired_bodies = max(1, len(undesired_ids))

    def _sync_live_reward_params(self) -> None:
        """Synchronize exact reward weights/thresholds from live `env.reward_manager` when present."""
        rew_mgr = getattr(self.env, "reward_manager", None)
        if rew_mgr is None:
            return
        term_names = getattr(rew_mgr, "_term_names", [])
        term_cfgs = getattr(rew_mgr, "_term_cfgs", [])
        cfg_map = dict(zip(term_names, term_cfgs))

        if "undesired_contacts" in cfg_map:
            uc = cfg_map["undesired_contacts"]
            self.profile.undesired_weight = float(uc.weight)
            if isinstance(getattr(uc, "params", None), dict) and "threshold" in uc.params:
                self._undesired_thresh = float(uc.params["threshold"])
                self.profile.undesired_threshold = self._undesired_thresh
        if "feet_slide" in cfg_map:
            self.profile.feet_slide_weight = float(cfg_map["feet_slide"].weight)
        elif term_names and "feet_slide" not in cfg_map:
            self.profile.feet_slide_weight = 0.0
        if "feet_air_time" in cfg_map:
            fa = cfg_map["feet_air_time"]
            self.profile.feet_air_time_weight = float(fa.weight)
            if isinstance(getattr(fa, "params", None), dict) and "threshold" in fa.params:
                self.profile.feet_air_time_threshold = float(fa.params["threshold"])
        elif term_names and "feet_air_time" not in cfg_map:
            self.profile.feet_air_time_weight = 0.0

    def _resolve_foot_shape_indices(self, total_shapes: int) -> list[int]:
        """Locate PhysX collision shape indices belonging to left/right `ankle_roll_link`."""
        shapes_per_body = getattr(self.robot, "_num_shapes_per_body", None)
        if shapes_per_body is not None and sum(shapes_per_body) == total_shapes:
            foot_indices: list[int] = []
            cursor = 0
            for b_name, count in zip(self.robot.body_names, shapes_per_body):
                if "ankle_roll" in b_name and count > 0:
                    foot_indices.extend(range(cursor, cursor + count))
                cursor += count
            if foot_indices:
                return foot_indices
        return list(range(total_shapes))

    @torch.no_grad()
    def extract_xi(self) -> Tensor:
        """Extract 37-D domain randomization parameter vector `xi` for all environments."""
        if hasattr(self, "env_xi"):
            return self.env_xi.clone()

        xi = torch.zeros((self.num_envs, XI_DIM), dtype=torch.float32, device=self.device)
        xi[:, 0] = 1.0  # default robot static friction
        xi[:, 1] = 1.0  # default robot dynamic friction
        xi[:, 2] = 0.5  # default obj static friction
        xi[:, 3] = 0.5  # default obj dynamic friction
        xi[:, 4] = 1.0  # default obj mass scale

        try:
            rob_mat = self.robot.root_physx_view.get_material_properties().to(self.device)
            foot_shapes = self._resolve_foot_shape_indices(int(rob_mat.shape[1]))
            xi[:, 0] = rob_mat[:, foot_shapes, 0].mean(dim=1)
            xi[:, 1] = rob_mat[:, foot_shapes, 1].mean(dim=1)
        except Exception:
            pass

        try:
            obj_mat = self.obj.root_physx_view.get_material_properties().to(self.device)
            xi[:, 2] = obj_mat[:, :, 0].mean(dim=1)
            xi[:, 3] = obj_mat[:, :, 1].mean(dim=1)
        except Exception:
            pass

        try:
            masses = self.obj.root_physx_view.get_masses().to(self.device).squeeze(-1)
            def_mass = self.obj.data.default_mass.to(self.device).squeeze(-1).clamp_min(1e-4)
            xi[:, 4] = masses / def_mass
        except Exception:
            pass

        nominal_jpos = getattr(self.robot.data, "default_joint_pos_nominal", None)
        if nominal_jpos is not None:
            nom = nominal_jpos.to(self.device).reshape(1, -1)
            xi[:, 5:34] = self.robot.data.default_joint_pos - nom

        try:
            torso_idx = self.robot.body_names.index("torso_link")
            coms = self.robot.root_physx_view.get_coms()[:, torso_idx, :3].to(self.device)
            if hasattr(self.robot.data, "default_com"):
                coms = coms - self.robot.data.default_com[:, torso_idx, :3].to(self.device)
            elif hasattr(self.robot.data, "default_com_pos"):
                coms = coms - self.robot.data.default_com_pos[:, torso_idx, :3].to(self.device)
            elif self.num_envs >= 2:
                # `randomize_rigid_body_com` samples zero-mean symmetric uniform offsets across envs
                coms = coms - coms.mean(dim=0, keepdim=True)
            else:
                coms = torch.zeros_like(coms)
            xi[:, 34:37] = coms
        except Exception:
            pass

        if getattr(self, "_use_delay_xi", False):
            delay_col = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)
            xi = torch.cat([xi, delay_col], dim=-1)
        return xi

    @torch.no_grad()
    def extract_obj_load_gt(
        self,
        nominal_mass_kg: float = 0.75,
        com_norm_m: float = 0.04,
    ) -> Tensor:
        """Extract 4-D ground-truth box load vector `[log(mass / nominal_mass_kg), com_xyz / com_norm_m]`.

        Used exclusively for V2.2 training-time `aux_load_head` supervision on `z_depth` (dropped at deploy).
        Safely handles both PhysX `RigidObject` 2-D `(N, 7)` and 3-D `(N, 1, 7)` CoM tensors.
        """
        if hasattr(self, "env_obj_load_gt"):
            return self.env_obj_load_gt.clone()

        out = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        try:
            masses = self.obj.root_physx_view.get_masses().to(self.device).float()
            if masses.ndim > 1:
                masses = masses.sum(dim=tuple(range(1, masses.ndim)))
            masses = masses.reshape(self.num_envs)
            out[:, 0] = torch.log((masses / max(1e-4, float(nominal_mass_kg))).clamp(0.1, 20.0))
        except Exception:
            pass

        try:
            cached_off = getattr(self.obj, "_sugar_com_offset_cpu", None)
            if isinstance(cached_off, Tensor) and cached_off.shape[0] == self.num_envs:
                com_off = cached_off[:, :3].to(device=self.device, dtype=torch.float32)
            else:
                coms_raw = self.obj.root_physx_view.get_coms().to(device=self.device, dtype=torch.float32)
                if coms_raw.ndim == 3:
                    com_xyz = coms_raw[:, 0, :3]
                else:
                    com_xyz = coms_raw[:, :3]
                if hasattr(self.obj.data, "default_com"):
                    d_com = self.obj.data.default_com.to(device=self.device, dtype=torch.float32)
                    d_xyz = d_com[:, 0, :3] if d_com.ndim == 3 else d_com[:, :3]
                    com_off = com_xyz - d_xyz
                elif hasattr(self.obj.data, "default_com_pos"):
                    d_com = self.obj.data.default_com_pos.to(device=self.device, dtype=torch.float32)
                    d_xyz = d_com[:, 0, :3] if d_com.ndim == 3 else d_com[:, :3]
                    com_off = com_xyz - d_xyz
                elif self.num_envs >= 2:
                    com_off = com_xyz - com_xyz.mean(dim=0, keepdim=True)
                else:
                    com_off = torch.zeros_like(com_xyz)
            out[:, 1:4] = (com_off / max(1e-4, float(com_norm_m))).clamp(-5.0, 5.0)
        except Exception:
            pass
        return out

    @torch.no_grad()
    def get_joint_state(self) -> Tensor:
        """Read current 84-D env-origin-normalized human-object state."""
        origins = self.env.scene.env_origins
        r_data = self.robot.data
        o_data = self.obj.data
        return SugarHOITask.pack_state(
            root_pos=r_data.root_pos_w - origins,
            root_quat=r_data.root_quat_w,
            q=r_data.joint_pos,
            root_lin_vel=r_data.root_lin_vel_w,
            root_ang_vel=r_data.root_ang_vel_w,
            qd=r_data.joint_vel,
            obj_pos=o_data.root_pos_w - origins,
            obj_quat=o_data.root_quat_w,
            obj_lin_vel=o_data.root_lin_vel_w,
            obj_ang_vel=o_data.root_ang_vel_w,
        )

    @torch.no_grad()
    def get_motion_cursor(self) -> tuple[Tensor, Tensor]:
        return self.motion_cmd.motion_id.clone(), self.motion_cmd.time_steps.clone()

    @torch.no_grad()
    def get_last_action(self) -> Tensor:
        return self.env.action_manager.action.clone()

    @torch.no_grad()
    def get_feet_air_time(self) -> Tensor:
        """Read current air time `(num_envs, 2)` for `[left_ankle_roll_link, right_ankle_roll_link]`."""
        cf_data = self.env.scene.sensors["contact_forces"].data
        air_t = getattr(cf_data, "current_air_time", None)
        if air_t is None:
            return torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        return air_t[:, [self._lf_idx, self._rf_idx]].float()

    @torch.no_grad()
    def get_ground_truth_contacts(self) -> Tensor:
        """Read 5-D contact targets `[hoi_obj, feet_obj, lf_gnd, rf_gnd, undesired_fraction]` in [0, 1]."""
        sensors = self.env.scene.sensors
        out = torch.zeros((self.num_envs, CONTACT_DIM), dtype=torch.float32, device=self.device)

        def _obj_force_active(sensor_name: str, thresh: float = 0.1) -> Tensor:
            f_hist = sensors[sensor_name].data.force_matrix_w_history  # [N, H, B, 1, 3]
            return f_hist[:, :, :, 0, :].norm(dim=-1).sum(dim=2).max(dim=1)[0] > thresh

        lh = _obj_force_active("left_hand_forces")
        rh = _obj_force_active("right_hand_forces")
        lf_obj = _obj_force_active("left_foot_forces")
        rf_obj = _obj_force_active("right_foot_forces")

        if self.profile.hoi_mode == "hands":
            hoi_c = lh & rh
        elif self.profile.hoi_mode == "feet":
            hoi_c = lf_obj | rf_obj
        else:
            lhip = _obj_force_active("left_hip_forces")
            rhip = _obj_force_active("right_hip_forces")
            pelv = _obj_force_active("pelvis_forces")
            hoi_c = lhip | rhip | pelv

        cf_net = sensors["contact_forces"].data.net_forces_w_history.norm(dim=-1).max(dim=1)[0]  # [N, B]
        lf_gnd = cf_net[:, self._lf_idx] > 1.0
        rf_gnd = cf_net[:, self._rf_idx] > 1.0
        if self._undesired_body_ids.numel() > 0:
            undes_count = (cf_net[:, self._undesired_body_ids] > self._undesired_thresh).float().sum(dim=-1)
            undes_frac = undes_count / float(self._undesired_body_ids.numel())
        else:
            undes_frac = torch.zeros_like(lf_gnd, dtype=torch.float32)

        out[:, 0] = hoi_c.float()
        out[:, 1] = (lf_obj | rf_obj).float()
        out[:, 2] = lf_gnd.float()
        out[:, 3] = rf_gnd.float()
        out[:, 4] = undes_frac.clamp(0.0, 1.0)
        return out

    @torch.no_grad()
    def get_pre_reset_state(self) -> Tensor:
        """Return true post-physics `s_{t+1}` BEFORE auto-reset overwrote terminated/truncated envs."""
        return self._pre_reset_state.clone()

    @torch.no_grad()
    def get_pre_reset_contacts(self) -> Tensor:
        """Return 5-D contact truth at `s_{t+1}` BEFORE auto-reset."""
        return self._pre_reset_contacts.clone()

    @torch.no_grad()
    def get_last_terminated(self) -> Tensor:
        """Return true failure termination flags (excluding clean episode/trajectory timeouts)."""
        return self._last_terminated.clone()

    @torch.no_grad()
    def _verify_privileged_obs_alignment(
        self,
        atol: float = 5e-3,
        verify_reward: bool = True,
        rew_atol: float = 2.5e-2,
    ) -> None:
        """Step physics to flush derived link poses, assert obs + reward/termination parity, then reset cleanly."""
        if "critic" not in self.current_obs_dict:
            return

        # Step unwrapped env twice with reference-tracking PD action so `body_pos_w` is freshly synced
        obs_dict = self.current_obs_dict
        valid = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        s_before = self.get_joint_state()
        m_before, t_before = self.get_motion_cursor()
        prev_act_before = self.get_last_action()
        air_before = self.get_feet_air_time()
        act_hold = prev_act_before
        sim_rew = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        sim_terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        for _ in range(2):
            self._pushed_mask.zero_()
            self._reset_in_step.zero_()
            s_before = self.get_joint_state()
            m_before, t_before = self.get_motion_cursor()
            prev_act_before = self.get_last_action()
            air_before = self.get_feet_air_time()
            q_ref_now = self.motion_cmd.joint_pos
            q_def_env = self.task.effective_default_joint_pos(self.env_xi)
            act_hold = (q_ref_now - q_def_env) / self.fk.action_scale.clamp_min(1e-6)
            self._capture_pre_reset_enabled = True
            try:
                obs_dict, sim_rew, terminated, truncated, _ = self.env.step(act_hold)
            finally:
                self._capture_pre_reset_enabled = False
            term_mgr = getattr(self.env, "termination_manager", None)
            if term_mgr is not None and hasattr(term_mgr, "terminated"):
                sim_terminated = term_mgr.terminated.bool().clone()
            else:
                sim_terminated = (terminated.bool() & ~truncated.bool()).clone()
            valid = ~(terminated | truncated)

        # Verify hard termination & analytical reward parity on the captured pre-reset step
        if verify_reward:
            post_s = self.get_joint_state()
            post_c = self.get_ground_truth_contacts()
            if self._reset_in_step.any():
                rst_col = self._reset_in_step.unsqueeze(-1)
                s_step_next = torch.where(rst_col, self._captured_pre_reset_state, post_s)
                c_step_next = torch.where(rst_col, self._captured_pre_reset_contacts, post_c)
            else:
                s_step_next = post_s
                c_step_next = post_c

            ref_step = self.motion_ref.get_frame(m_before, t_before)
            fk_step = self.task.run_fk(s_step_next)
            analytic_term = self.task.compute_hard_termination(s_step_next, ref_step, fk_next=fk_step)
            term_mismatch = int((analytic_term != sim_terminated).sum().item())
            term_mismatch_rate = float(term_mismatch) / float(max(1, self.num_envs))
            # Note: simulator `bad_motion_body_pos` uses `body_pos_relative_w` cached from `s_before`'s anchor
            # (1-step 20ms anchor lag before `_update_command`), whereas `compute_hard_termination` uses `s_step_next`.
            # Envs initialized right on the 0.30m EE boundary via +-0.1 rad reset noise can straddle the threshold.
            if term_mismatch_rate > 0.10:
                raise AssertionError(
                    f"[parity] Analytical hard termination disagrees with simulator on {term_mismatch}/{self.num_envs} "
                    f"envs ({term_mismatch_rate:.1%} > 10% safety bound)!"
                )
            elif term_mismatch > 0:
                print(
                    f"[SuperMimic Bridge] WARNING: {term_mismatch}/{self.num_envs} ({term_mismatch_rate:.2%}) boundary "
                    "envs differed in hard termination check (expected 1-step anchor cache lag near 0.30m threshold)."
                )

            unpushed = ~self._pushed_mask
            if unpushed.any() and getattr(self.env, "reward_manager", None) is not None:
                c_logits_gt = torch.logit(c_step_next.clamp(1e-6, 1.0 - 1e-6))
                analytic_rew, _, _ = self.task.compute_reward_and_termination(
                    s_before,
                    s_step_next,
                    act_hold,
                    prev_act_before,
                    ref_cur=ref_step,
                    contact_logits=c_logits_gt,
                    fk_next=fk_step,
                    xi=self.env_xi,
                    feet_air_time=air_before,
                    imagination_shaping=False,
                )
                abs_diffs = (analytic_rew[unpushed] - sim_rew.float()[unpushed]).abs()
                rew_max_diff = float(abs_diffs.max().item())
                rew_p95_diff = float(torch.quantile(abs_diffs, 0.95).item()) if abs_diffs.numel() > 1 else rew_max_diff
                hard_p95_limit = max(rew_atol * 2.0, 0.05)
                if rew_p95_diff > hard_p95_limit:
                    raise AssertionError(
                        f"[parity] Analytical step reward systematically diverges from simulator: "
                        f"p95_diff={rew_p95_diff:.6f} > {hard_p95_limit:.3f} (max_diff={rew_max_diff:.6f})"
                    )
                if rew_max_diff > rew_atol:
                    print(
                        f"[SuperMimic Bridge] WARNING: Reward parity p95_diff={rew_p95_diff:.6f} OK, "
                        f"tail max_diff={rew_max_diff:.6f} > {rew_atol:.3f} (substep joint_acc / 1-step anchor cache)."
                    )
                else:
                    print(
                        f"[SuperMimic Bridge] Reward & termination parity verified "
                        f"(term_mismatch={term_mismatch}, p95_rew_diff={rew_p95_diff:.6f}, max_rew_diff={rew_max_diff:.6f})"
                    )

        if not valid.any():
            valid = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        s_now = self.get_joint_state()[valid]
        m_ids, t_steps = self.get_motion_cursor()
        m_ids_v = m_ids[valid]
        t_steps_v = t_steps[valid]
        last_act_v = self.get_last_action()[valid]
        xi_v = self.env_xi[valid]
        fk_v = self.task.run_fk(s_now)

        ref_fut = self.motion_ref.get_future_window(m_ids_v, t_steps_v)
        obs_analytic = self.task.build_privileged_obs(
            s_now, last_act_v, ref_fut, fk_res=fk_v, xi=xi_v
        )
        obs_sim = obs_dict["critic"][valid]
        max_diff, worst_term = assert_privileged_obs_aligned(
            obs_analytic, obs_sim, atol=atol, label="critic"
        )

        # In Stage 2 Tracker mode, also assert `TeacherCfg` (890-D) & noise-free action history slot!
        if "teacher" in obs_dict and self.teacher_motion_ref is not None:
            t_fut = self.teacher_motion_ref.get_future_window(m_ids_v, t_steps_v)
            obs_t_analytic = self.task.build_privileged_obs(
                s_now, last_act_v, t_fut, fk_res=fk_v, xi=xi_v
            )
            t_diff, t_worst = assert_privileged_obs_aligned(
                obs_t_analytic, obs_dict["teacher"][valid], atol=atol, label="teacher"
            )
            if t_diff > max_diff:
                max_diff, worst_term = t_diff, f"teacher:{t_worst}"

        if "policy" in obs_dict and int(obs_dict["policy"].shape[-1]) == TRACKER_OBS_DIM:
            # Slice 457:486 is the newest slot of `actions_history` (uncorrupted by sensor noise)
            act_hist_err = float((obs_dict["policy"][valid, 457:486] - last_act_v).abs().max().item())
            if act_hist_err > atol:
                raise AssertionError(
                    f"[tracker] Latest action history slice [457:486] mismatch: {act_hist_err:.6f} > {atol:.1e}"
                )

        print(
            f"[SuperMimic Bridge] Privileged obs alignment verified "
            f"(valid_envs={int(valid.sum().item())}/{self.num_envs}, max_diff={max_diff:.6f}, worst={worst_term})"
        )

        # Restore clean initial episode state before training begins
        self._pushed_mask.zero_()
        reset_obs, _ = self.wrapped_env.reset()
        self.current_obs_dict = reset_obs

    @torch.no_grad()
    def step(self, raw_action: Tensor) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor, Tensor, dict[str, Any]]:
        """Step IsaacLab environment, capture pre-reset terminal states, and separate `terminated` vs `timeouts`."""
        self._pushed_mask.zero_()
        self._reset_in_step.zero_()
        self._capture_pre_reset_enabled = True
        try:
            obs_dict, rew, terminated, truncated, extras = self.wrapped_env.step(raw_action)
        finally:
            self._capture_pre_reset_enabled = False
        self.current_obs_dict = obs_dict

        term_mgr = getattr(self.env, "termination_manager", None)
        raw_timeouts = extras.get("time_outs", truncated).bool()
        if term_mgr is not None and hasattr(term_mgr, "terminated"):
            true_terminated = term_mgr.terminated.bool().clone()
        else:
            true_terminated = (terminated.bool() & ~raw_timeouts).clone()

        clean_timeouts = (raw_timeouts & ~true_terminated).clone()
        dones = (true_terminated | clean_timeouts).bool()
        pushed = self._pushed_mask.clone()

        post_state = self.get_joint_state()
        post_contacts = self.get_ground_truth_contacts()
        if self._reset_in_step.any():
            rst_col = self._reset_in_step.unsqueeze(-1)
            self._pre_reset_state = torch.where(rst_col, self._captured_pre_reset_state, post_state)
            self._pre_reset_contacts = torch.where(rst_col, self._captured_pre_reset_contacts, post_contacts)
        else:
            self._pre_reset_state = post_state
            self._pre_reset_contacts = post_contacts
        self._last_terminated = true_terminated

        return obs_dict, rew.float(), dones, clean_timeouts, pushed, extras

    def close(self) -> None:
        if self._orig_reset_idx is not None and hasattr(self, "env"):
            self.env._reset_idx = self._orig_reset_idx
            self._orig_reset_idx = None
        self.wrapped_env.close()
