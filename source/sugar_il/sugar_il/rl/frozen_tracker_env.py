"""Vectorized GPU High-Level CarryBox RL Environment with Frozen 50 Hz Depth Tracker (PASSAGE Paradigm).

Runs parallel IsaacLab PhysX environments (`N = 64..512`) where:
- Low-level (`50 Hz`): A **frozen** `StandaloneDepthTrackerPolicy` (`C=1, L=10` V2.1 OR `C=3, L=16` V2.2)
  tracks 36-D reference commands using GPU-rendered `58x87` analytical D435i depth + proprio history.
- High-level (`2.5 Hz`, `generator_call_interval=20`): The Flow Matching `Generator` outputs a 10 Hz
  `(N, 8, 36)` action chunk, interpolated to 50 Hz `(N, 36, 36)` with 4-step smooth crossfade on `[:35]`.
- Active Disturbances: Mid-episode box position/yaw perturbations during approach & carry directly train
  closed-loop visual replanning via ReinFlow PPO.
- Asymmetric Observations:
  - Actor (`gen_obs_dict`): 100% onboard-deployable (`depth_img`, `last_action`, `target_obj_pos_b`,
    `target_obj_ori_b`, `joint_pos`, `project_gravity`).
  - Critic (`priv_obs`, 144-D): Privileged GT box 6-DoF/vel/mass/CoM, goal errors, palm distances & contacts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from sugar_rl.supermimic.depth_camera import (
    DepthNoiseCfg,
    DepthPoseRing,
    DynamicBoxDepthCamera,
    G1DepthCameraCfg,
)
from sugar_rl.supermimic.hoi_task import SugarHOITask
from sugar_rl.supermimic.networks import MultiEncoderDepthPolicy, StandaloneDepthTrackerPolicy
from sugar_rl.supermimic.rotations import (
    axis_angle_to_quat,
    heading_inv_rotmat,
    mat_t_mul,
    mat_t_vec,
    mat_vec,
    quat_normalize,
    quat_to_rotmat,
    sugar_rot6d_from_mat,
)
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics


PRIV_OBS_DIM = 144
DOWNSAMPLE_RATE = 5


@dataclass
class FrozenTrackerRLEnvCfg:
    generator_call_interval: int = 20     # 2.5 Hz (0.40 s per high-level step)
    cmd_lag_steps: int = 5                # Executed-command lag FIFO (matches PolicyRuntime)
    crossfade_steps: int = 4              # Block-boundary continuous crossfade on [:35]
    max_hl_steps: int = 50                # 50 * 0.40 s = 20.0 s max episode
    rest_obj_z: float = 0.14              # Half height of [0.34, 0.30, 0.28] m box
    box_init_x_range: tuple[float, float] = (0.65, 1.45)
    box_init_y_range: tuple[float, float] = (-0.40, 0.40)
    box_init_yaw_deg: float = 35.0
    goal_dx_range: tuple[float, float] = (0.65, 1.75)
    goal_y_range: tuple[float, float] = (-0.70, 0.70)
    goal_yaw_deg: float = 45.0
    # Active mid-episode box disturbance curriculum (forces closed-loop visual replanning!)
    box_disturb_prob: float = 0.45        # Probability an episode receives a mid-approach box shove/rotate
    box_disturb_hl_range: tuple[int, int] = (2, 10)  # High-level step window (0.8s..4.0s)
    box_disturb_xy_m: float = 0.22        # Max XY shift (meters)
    box_disturb_yaw_deg: float = 35.0     # Max yaw rotation (degrees)
    # Frozen Tracker Sim2Real sensor/actuator fidelity
    action_delay_prob: float = 0.35
    depth_lag_min: int = 2
    depth_lag_max: int = 3
    depth_zoh_period: int = 2
    depth_bg_boxes: int = 2
    depth_box_size_rand: float = 0.10
    depth_noise_enabled: bool = True
    use_depth_gen: bool = True
    use_target: bool = True
    use_proprio: bool = True
    use_last_action: bool = True
    # Reward weights (high-level 2.5 Hz carry-box task objective)
    w_approach_prog: float = 4.0
    w_approach_face: float = 0.25
    w_palm_near: float = 0.40
    w_hand_contact: float = 0.60
    w_lift_height: float = 1.50
    w_lift_bonus: float = 2.00
    w_carry_prog: float = 6.00
    w_box_upright: float = 0.25
    w_place_close: float = 1.50
    w_success_bonus: float = 10.0
    w_drop_penalty: float = -2.0
    w_fall_penalty: float = -8.0
    w_chunk_jump: float = -0.15
    w_leg_corridor_pen: float = 0.25      # V2.3 high-level safe-turn leg corridor & anti-scissoring regularization
    leg_clearance_margin: float = 0.065   # 6.5 cm 3D leg capsule margin
    leg_lat_foot_margin: float = 0.14     # 14 cm pelvis-Y foot separation corridor
    leg_lat_knee_margin: float = 0.13     # 13 cm pelvis-Y knee separation corridor
    leg_turn_boost: float = 0.8           # Up to 1.8x during active turning
    w_alive: float = 0.05


class FrozenTrackerCarryBoxRLEnv:
    """High-level 2.5 Hz CarryBox RL environment powered by a frozen 50 Hz Depth Tracker inside IsaacLab."""

    def __init__(
        self,
        isaac_env,
        frozen_tracker: StandaloneDepthTrackerPolicy | MultiEncoderDepthPolicy,
        cfg: FrozenTrackerRLEnvCfg,
        *,
        box_dims_xyz: tuple[float, float, float] = (0.34, 0.30, 0.28),
    ) -> None:
        self.wrapped_env = isaac_env
        self.env = isaac_env.unwrapped
        self.cfg = cfg
        self.device = torch.device(self.env.device)
        self.num_envs = int(self.env.num_envs)
        self.robot = self.env.scene["robot"]
        self.obj = self.env.scene["obj"]

        # Freeze low-level 50 Hz Depth Tracker completely
        self.tracker = frozen_tracker.to(self.device).eval()
        for p in self.tracker.parameters():
            p.requires_grad_(False)
        self.is_multi_enc = isinstance(self.tracker, MultiEncoderDepthPolicy)
        self.trk_history_len = int(getattr(self.tracker, "history_len", 10))
        self.trk_depth_ch = max(1, int(getattr(self.tracker, "depth_in_channels", 1)))
        self.trk_depth_stride = max(1, int(getattr(self.tracker, "depth_stack_stride", 4)))

        # Build joint permutations between IsaacLab env order (BFS) and Tracker joint order
        env_jnames = list(self.robot.joint_names)
        trk_jnames = list(getattr(self.tracker, "joint_names", env_jnames))
        env_map = {n: i for i, n in enumerate(env_jnames)}
        trk_map = {n: i for i, n in enumerate(trk_jnames)}
        self.env_to_trk = torch.tensor([env_map[n] for n in trk_jnames], dtype=torch.long, device=self.device)
        self.trk_to_env = torch.tensor([trk_map[n] for n in env_jnames], dtype=torch.long, device=self.device)
        self.same_joint_order = (env_jnames == trk_jnames)

        # Differentiable FK & SugarHOITask (used strictly for exact proprio history & palm/torso frames)
        self.fk = FastTreeKinematics(env_joint_names=env_jnames, device=self.device)
        self.fk.sync_from_isaaclab_robot(self.robot)
        self.task = SugarHOITask(self.fk, task_name_or_id="CarryBox", history_len=self.trk_history_len)

        # Nominal robot defaults for clean upright reset
        nom_q = getattr(self.robot.data, "default_joint_pos_nominal", None)
        if nom_q is not None:
            self.nominal_default_q = nom_q.to(self.device).reshape(29).clone()
        else:
            self.nominal_default_q = self.robot.data.default_joint_pos[0].to(self.device).reshape(29).clone()

        # Static per-env box load GT `[log(m/0.75), com_xyz/0.04]` for Asymmetric Privileged Critic
        self.obj_load_gt = self._extract_obj_load_gt()
        # Static per-env joint_default_pos offset for exact `joint_pos_rel` alignment with IsaacLab
        self.xi_jpos = torch.zeros((self.num_envs, 37), dtype=torch.float32, device=self.device)
        self.xi_jpos[:, 5:34] = self.robot.data.default_joint_pos.to(self.device) - self.nominal_default_q.unsqueeze(0)

        # GPU Vectorized D435i Analytical Depth Camera + Lag/Stack Ring
        cam_cfg = G1DepthCameraCfg(
            nominal_box_size_xyz=box_dims_xyz,
            sees_robot=True,
            num_bg_boxes=int(cfg.depth_bg_boxes),
            box_size_rand_scale=float(cfg.depth_box_size_rand),
            noise=DepthNoiseCfg(enabled=bool(cfg.depth_noise_enabled)),
        )
        self.depth_cam = DynamicBoxDepthCamera(cam_cfg, compile_kernels=False).to(self.device)
        self.depth_ring = DepthPoseRing(
            self.num_envs,
            self.depth_cam,
            lag_min=int(cfg.depth_lag_min),
            lag_max=int(cfg.depth_lag_max),
            zoh_period=int(cfg.depth_zoh_period),
            stack_frames=self.trk_depth_ch,
            stack_stride=self.trk_depth_stride,
            device=self.device,
        )
        self.depth_ctx = self.depth_cam.sample_episode_context(
            self.num_envs,
            torch.zeros((self.num_envs, 3), device=self.device),
            torch.tensor([[1.0, 0.0, cfg.rest_obj_z]], device=self.device).expand(self.num_envs, 3),
            randomize_box_size=(cfg.depth_box_size_rand > 0.0),
            include_bg=(cfg.depth_bg_boxes > 0),
            device=self.device,
        )

        # State & command rolling buffers
        self.hist_states = torch.zeros((self.num_envs, self.trk_history_len, 84), dtype=torch.float32, device=self.device)
        self.hist_actions = torch.zeros((self.num_envs, self.trk_history_len, 29), dtype=torch.float32, device=self.device)
        self.cmd_exec_hist = torch.zeros((self.num_envs, max(1, int(cfg.cmd_lag_steps)), 36), dtype=torch.float32, device=self.device)
        self.prev_chunk_tail = torch.zeros((self.num_envs, max(1, int(cfg.crossfade_steps)), 36), dtype=torch.float32, device=self.device)
        self.has_prev_chunk = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.last_depth_1ch = torch.full((self.num_envs, 1, 58, 87), 0.5, dtype=torch.float32, device=self.device)

        # Action delay buffers (1-step 20ms motor lag DR)
        self.prev_act = torch.zeros((self.num_envs, 29), dtype=torch.float32, device=self.device)
        self.last_exec_act = torch.zeros((self.num_envs, 29), dtype=torch.float32, device=self.device)
        self.delay1_mask = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)

        # Episode task state
        self.target_pos_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.target_quat_w = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self.target_quat_w[:, 0] = 1.0
        self.hl_step = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self.has_lifted = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.ever_lifted = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.prev_approach_dist = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.prev_goal_dist = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.disturb_step = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.disturb_done = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.settle_streak = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)

        # Initial IsaacLab reset
        self.wrapped_env.reset()

    @torch.no_grad()
    def _extract_obj_load_gt(self) -> Tensor:
        out = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        try:
            masses = self.obj.root_physx_view.get_masses().to(self.device).float().reshape(self.num_envs, -1).sum(dim=-1)
            out[:, 0] = torch.log((masses / 0.75).clamp(0.1, 20.0))
        except Exception:
            pass
        try:
            cached = getattr(self.obj, "_sugar_com_offset_cpu", None)
            if isinstance(cached, Tensor) and cached.shape[0] == self.num_envs:
                out[:, 1:4] = (cached[:, :3].to(self.device).float() / 0.04).clamp(-5.0, 5.0)
        except Exception:
            pass
        return out

    @torch.no_grad()
    def _read_joint_state(self) -> Tensor:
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
    def _read_hand_box_contacts(self) -> tuple[Tensor, Tensor]:
        sensors = self.env.scene.sensors
        lh = sensors["left_hand_forces"].data.force_matrix_w_history[:, :, :, 0, :].norm(dim=-1).sum(dim=2).max(dim=1)[0] > 0.1
        rh = sensors["right_hand_forces"].data.force_matrix_w_history[:, :, :, 0, :].norm(dim=-1).sum(dim=2).max(dim=1)[0] > 0.1
        return lh.float(), rh.float()

    @torch.no_grad()
    def _build_stand_cmd_bfs(self, q_bfs: Tensor) -> Tensor:
        cmd = torch.zeros((q_bfs.shape[0], 36), dtype=torch.float32, device=self.device)
        cmd[:, :29] = q_bfs
        return cmd

    @torch.no_grad()
    def reset(self) -> tuple[Dict[str, Tensor], Tensor]:
        all_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self._reset_envs(all_ids)
        return self._get_observations()

    @torch.no_grad()
    def _reset_envs(self, env_ids: Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        cfg = self.cfg
        origins = self.env.scene.env_origins[env_ids]

        # 1. Upright standing robot at local origin (0, 0, 0.793) with small joint jitter
        r_pose = torch.zeros((n, 7), dtype=torch.float32, device=self.device)
        r_pose[:, 0:3] = origins + torch.tensor([0.0, 0.0, 0.793], device=self.device)
        r_pose[:, 3] = 1.0  # wxyz identity
        r_vel = torch.zeros((n, 6), dtype=torch.float32, device=self.device)
        q_init = self.nominal_default_q.unsqueeze(0).expand(n, 29) + (torch.rand((n, 29), device=self.device) * 2.0 - 1.0) * 0.025
        qd_init = torch.zeros((n, 29), dtype=torch.float32, device=self.device)
        self.robot.write_root_pose_to_sim(r_pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(r_vel, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q_init, qd_init, env_ids=env_ids)

        # 2. Random box pose in front workspace
        bx = cfg.box_init_x_range[0] + torch.rand(n, device=self.device) * (cfg.box_init_x_range[1] - cfg.box_init_x_range[0])
        by = cfg.box_init_y_range[0] + torch.rand(n, device=self.device) * (cfg.box_init_y_range[1] - cfg.box_init_y_range[0])
        bz = torch.full((n,), float(cfg.rest_obj_z), device=self.device)
        byaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.radians(cfg.box_init_yaw_deg)
        bquat = axis_angle_to_quat(torch.stack([torch.zeros_like(byaw), torch.zeros_like(byaw), byaw], dim=-1))
        o_pose = torch.cat([origins + torch.stack([bx, by, bz], dim=-1), bquat], dim=-1)
        o_vel = torch.zeros((n, 6), dtype=torch.float32, device=self.device)
        self.obj.write_root_pose_to_sim(o_pose, env_ids=env_ids)
        self.obj.write_root_velocity_to_sim(o_vel, env_ids=env_ids)

        # 3. Random target placement pose in front hemisphere
        dx = cfg.goal_dx_range[0] + torch.rand(n, device=self.device) * (cfg.goal_dx_range[1] - cfg.goal_dx_range[0])
        tx = bx + dx
        ty = cfg.goal_y_range[0] + torch.rand(n, device=self.device) * (cfg.goal_y_range[1] - cfg.goal_y_range[0])
        tz = torch.full((n,), float(cfg.rest_obj_z), device=self.device)
        tyaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.radians(cfg.goal_yaw_deg)
        tquat = axis_angle_to_quat(torch.stack([torch.zeros_like(tyaw), torch.zeros_like(tyaw), tyaw], dim=-1))
        self.target_pos_w[env_ids] = torch.stack([tx, ty, tz], dim=-1)
        self.target_quat_w[env_ids] = tquat

        # Flush PhysX state buffers so `robot.data` and `obj.data` reflect new poses immediately
        if hasattr(self.env, "command_manager"):
            try:
                _mt = self.env.command_manager.get_term("motion")
                if _mt is not None and hasattr(_mt, "time_steps"):
                    _mt.time_steps[env_ids] = 0
            except Exception:
                pass
        if hasattr(self.env.scene, "write_data_to_sim"):
            self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        self.env.scene.update(dt=0.0)

        s_now = self._read_joint_state()
        fk_now = self.task.run_fk(s_now, with_quat=False, with_anchor_quat=False)
        R_obj_now = quat_to_rotmat(s_now[:, 74:78])

        # 4. Seed rolling history, depth camera context, depth ring, and command FIFO
        self.hist_states[env_ids] = s_now[env_ids].unsqueeze(1)
        self.hist_actions[env_ids] = 0.0
        self.prev_act[env_ids] = 0.0
        self.last_exec_act[env_ids] = 0.0
        self.delay1_mask[env_ids] = (torch.rand((n, 1), device=self.device) < float(cfg.action_delay_prob)).float()
        stand_cmd = self._build_stand_cmd_bfs(s_now[env_ids, 7:36])
        self.cmd_exec_hist[env_ids] = stand_cmd.unsqueeze(1)
        self.prev_chunk_tail[env_ids] = stand_cmd.unsqueeze(1)
        self.has_prev_chunk[env_ids] = False

        sub_ctx = self.depth_cam.sample_episode_context(
            n,
            fk_now.anchor_pos_w[env_ids],
            s_now[env_ids, 71:74],
            randomize_box_size=(cfg.depth_box_size_rand > 0.0),
            include_bg=(cfg.depth_bg_boxes > 0),
            device=self.device,
        )
        self.depth_ctx.copy_from_(env_ids, sub_ctx)
        self.depth_ring.reset_envs(env_ids, fk_now, s_now[:, 71:74], R_obj_now, self.depth_ctx)
        dep_init = self.depth_ring.step_and_render(fk_now, s_now[:, 71:74], R_obj_now, self.depth_ctx)
        self.last_depth_1ch[env_ids] = dep_init[env_ids, -1:]

        # 5. Reset episode trackers & schedule optional mid-approach box disturbance
        self.hl_step[env_ids] = 0
        self.has_lifted[env_ids] = False
        self.ever_lifted[env_ids] = False
        self.settle_streak[env_ids] = 0
        self.disturb_done[env_ids] = False
        do_dist = torch.rand(n, device=self.device) < float(cfg.box_disturb_prob)
        lo_s, hi_s = int(cfg.box_disturb_hl_range[0]), int(cfg.box_disturb_hl_range[1])
        d_steps = torch.randint(lo_s, max(lo_s + 1, hi_s + 1), (n,), device=self.device)
        self.disturb_step[env_ids] = torch.where(do_dist, d_steps, torch.full_like(d_steps, -1))

        # Initial progress distances
        obj_xy = s_now[env_ids, 71:73]
        anc_xy = fk_now.anchor_pos_w[env_ids, :2]
        self.prev_approach_dist[env_ids] = (obj_xy - anc_xy).norm(dim=-1)
        self.prev_goal_dist[env_ids] = (obj_xy - self.target_pos_w[env_ids, :2]).norm(dim=-1)

    @torch.no_grad()
    def _maybe_inject_box_disturbance(self, s_now: Tensor) -> Tensor:
        """Randomly shove/rotate the box during approach to train closed-loop visual replanning."""
        trig = (
            (self.disturb_step >= 0)
            & (~self.disturb_done)
            & (~self.has_lifted)
            & (self.hl_step == self.disturb_step)
        )
        if not bool(trig.any().item()):
            return trig
        ids = torch.nonzero(trig, as_tuple=False).squeeze(-1)
        m = int(ids.numel())
        cfg = self.cfg
        origins = self.env.scene.env_origins[ids]
        cur_p = s_now[ids, 71:74].clone()
        cur_q = s_now[ids, 74:78].clone()

        # Perturb XY within workspace bounds and rotate yaw
        dxy = (torch.rand((m, 2), device=self.device) * 2.0 - 1.0) * float(cfg.box_disturb_xy_m)
        new_p = cur_p.clone()
        new_p[:, :2] = (cur_p[:, :2] + dxy).clamp(min=-2.0, max=2.5)
        new_p[:, 2] = float(cfg.rest_obj_z)
        dyaw = (torch.rand(m, device=self.device) * 2.0 - 1.0) * math.radians(cfg.box_disturb_yaw_deg)
        q_delta = axis_angle_to_quat(torch.stack([torch.zeros_like(dyaw), torch.zeros_like(dyaw), dyaw], dim=-1))
        # Quaternion multiply `q_delta * cur_q`
        w1, x1, y1, z1 = q_delta.unbind(-1)
        w2, x2, y2, z2 = cur_q.unbind(-1)
        new_q = quat_normalize(
            torch.stack(
                [
                    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                ],
                dim=-1,
            )
        )
        o_pose = torch.cat([origins + new_p, new_q], dim=-1)
        o_vel = torch.zeros((m, 6), dtype=torch.float32, device=self.device)
        self.obj.write_root_pose_to_sim(o_pose, env_ids=ids)
        self.obj.write_root_velocity_to_sim(o_vel, env_ids=ids)
        self.disturb_done[ids] = True

        # Re-baseline progress distance so a disturbance isn't spuriously punished as bad policy action
        fk_now = self.task.run_fk(s_now, with_quat=False, with_anchor_quat=False)
        self.prev_approach_dist[ids] = (new_p[:, :2] - fk_now.anchor_pos_w[ids, :2]).norm(dim=-1)
        self.prev_goal_dist[ids] = (new_p[:, :2] - self.target_pos_w[ids, :2]).norm(dim=-1)
        return trig

    @torch.no_grad()
    def _get_observations(self) -> tuple[Dict[str, Tensor], Tensor]:
        """Build 100% deployable Generator `obs_dict` and 144-D Asymmetric Privileged Critic `priv_obs`."""
        s_now = self._read_joint_state()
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
        ) = SugarHOITask.unpack_state(s_now)
        fk_now = self.task.run_fk(s_now, with_quat=False, with_anchor_quat=False)
        R_root = fk_now.root_rotmat_w if fk_now.root_rotmat_w is not None else quat_to_rotmat(root_quat)
        R_anc = fk_now.anchor_rotmat_w
        p_anc = fk_now.anchor_pos_w
        R_obj = quat_to_rotmat(obj_quat)
        R_tgt = quat_to_rotmat(self.target_quat_w)

        proj_grav = -R_root[:, 2, :]  # (N, 3) in pelvis frame
        t_pos_b = mat_t_vec(R_anc, self.target_pos_w - p_anc)
        t_ori_6d = sugar_rot6d_from_mat(mat_t_mul(R_anc, R_tgt))
        obj_pos_b = mat_t_vec(R_anc, obj_pos - p_anc)
        obj_ori_6d = sugar_rot6d_from_mat(mat_t_mul(R_anc, R_obj))
        last_cmd_lagged = self.cmd_exec_hist[:, 0, :]  # (N, 36)

        # 1. Pure deployable Generator `obs_dict` (shape `(N, 1, ...)`, matching `n_obs_steps=1`)
        obs_dict: Dict[str, Tensor] = {}
        if self.cfg.use_depth_gen:
            obs_dict["depth_img"] = self.last_depth_1ch.unsqueeze(1).clone()  # (N, 1, 1, 58, 87)
        else:
            obs_dict["obj_pos_b"] = obj_pos_b.unsqueeze(1)
            obs_dict["obj_ori_b"] = obj_ori_6d.unsqueeze(1)
        if self.cfg.use_last_action:
            obs_dict["last_action"] = last_cmd_lagged.unsqueeze(1)
        if self.cfg.use_target:
            obs_dict["target_obj_pos_b"] = t_pos_b.unsqueeze(1)
            obs_dict["target_obj_ori_b"] = t_ori_6d.unsqueeze(1)
        if (not self.cfg.use_last_action) or self.cfg.use_proprio:
            obs_dict["joint_pos"] = q.unsqueeze(1)
            obs_dict["project_gravity"] = proj_grav.unsqueeze(1)

        # 2. Asymmetric Privileged Critic observation (144-D)
        base_lin_b = mat_t_vec(R_root, root_v)
        base_ang_b = mat_t_vec(R_root, root_w)
        q_rel = q - self.robot.data.default_joint_pos.to(self.device)
        obj_v_b = mat_t_vec(R_anc, obj_v)
        obj_w_b = mat_t_vec(R_anc, obj_w)

        R_h_inv = heading_inv_rotmat(root_quat)
        goal_err_h = mat_vec(R_h_inv, self.target_pos_w - obj_pos)
        goal_xy_dist = (self.target_pos_w[:, :2] - obj_pos[:, :2]).norm(dim=-1, keepdim=True)
        # Yaw error between object forward X and target forward X
        obj_fwd_xy = F.normalize(R_obj[:, :2, 0], dim=-1, eps=1e-6)
        tgt_fwd_xy = F.normalize(R_tgt[:, :2, 0], dim=-1, eps=1e-6)
        yaw_cos = (obj_fwd_xy * tgt_fwd_xy).sum(dim=-1, keepdim=True)
        yaw_sin = (obj_fwd_xy[:, 0:1] * tgt_fwd_xy[:, 1:2] - obj_fwd_xy[:, 1:2] * tgt_fwd_xy[:, 0:1])

        palm_off = self.task._palm_local_offset_from_wrist.unsqueeze(0)
        R_wr = fk_now.tracked_rotmat_w[:, [10, 13]]
        palm_w = fk_now.tracked_pos_w[:, [10, 13]] + mat_vec(R_wr, palm_off)
        palm_dists = (palm_w - obj_pos.unsqueeze(1)).norm(dim=-1)  # (N, 2)
        lh_c, rh_c = self._read_hand_box_contacts()

        priv_obs = torch.cat(
            [
                root_pos[:, 2:3],                 # 1
                proj_grav,                        # 3
                base_lin_b,                       # 3
                base_ang_b,                       # 3
                q_rel,                            # 29
                qd,                               # 29  -> 68
                obj_pos_b,                        # 3
                obj_ori_6d,                       # 6
                obj_v_b,                          # 3
                obj_w_b,                          # 3
                obj_pos[:, 2:3],                  # 1
                self.obj_load_gt,                 # 4   -> 88
                t_pos_b,                          # 3
                t_ori_6d,                         # 6   -> 97
                goal_err_h,                       # 3
                goal_xy_dist,                     # 1
                yaw_cos,                          # 1
                yaw_sin,                          # 1   -> 103
                palm_dists,                       # 2
                lh_c.unsqueeze(-1),               # 1
                rh_c.unsqueeze(-1),               # 1
                self.has_lifted.float().unsqueeze(-1),  # 1 -> 108
                last_cmd_lagged,                  # 36  -> 144
            ],
            dim=-1,
        )
        assert priv_obs.shape == (self.num_envs, PRIV_OBS_DIM), f"Unexpected priv_obs shape {priv_obs.shape}"
        return obs_dict, priv_obs

    @staticmethod
    def _interpolate_chunk_10hz_to_50hz(chunk_10hz: Tensor) -> Tensor:
        """Exact replica of `GeneratorWrapper._parse_action` (`(N, 8, 36) -> (N, 36, 36)` at 50 Hz)."""
        na = int(chunk_10hz.shape[1])
        out_len = (na - 1) * DOWNSAMPLE_RATE + 1
        return F.interpolate(
            chunk_10hz.transpose(1, 2),
            size=out_len,
            mode="linear",
            align_corners=True,
        ).transpose(1, 2)

    @torch.no_grad()
    def step_chunk(self, chunk_10hz_bfs: Tensor) -> tuple[Dict[str, Tensor], Tensor, Tensor, Tensor, dict[str, float]]:
        """Execute one 2.5 Hz Generator chunk (`20` frozen-Tracker 50 Hz control steps) in IsaacLab PhysX."""
        cfg = self.cfg
        K_low = int(cfg.generator_call_interval)
        chunk_50 = self._interpolate_chunk_10hz_to_50hz(chunk_10hz_bfs.to(device=self.device, dtype=torch.float32))
        chunk_50 = torch.nan_to_num(chunk_50, nan=0.0, posinf=0.0, neginf=0.0)
        chunk_50[..., :35] = chunk_50[..., :35].clamp(-10.0, 10.0)
        chunk_50[..., 35:] = chunk_50[..., 35:].clamp(0.0, 1.0)

        # Measure boundary jump before crossfade (for smoothness penalty)
        last_exec = self.cmd_exec_hist[:, -1, :]
        chunk_jump = (chunk_50[:, 0, :35] - last_exec[:, :35]).pow(2).mean(dim=-1)

        # Apply PolicyRuntime-identical 4-step smooth crossfade on continuous dims [:35]
        cf = min(int(cfg.crossfade_steps), chunk_50.shape[1], self.prev_chunk_tail.shape[1])
        if cf > 0 and bool(self.has_prev_chunk.any().item()):
            alpha = torch.linspace(1.0 / (cf + 1), cf / (cf + 1), cf, device=self.device).view(1, cf, 1)
            mask_cf = self.has_prev_chunk.view(-1, 1, 1)
            blended = (1.0 - alpha) * self.prev_chunk_tail[:, :cf, :35] + alpha * chunk_50[:, :cf, :35]
            chunk_50[:, :cf, :35] = torch.where(mask_cf, blended, chunk_50[:, :cf, :35])

        # Save remaining tail `[K_low : K_low + cf]` for next chunk's crossfade
        if cf > 0 and chunk_50.shape[1] >= K_low + cf:
            self.prev_chunk_tail = chunk_50[:, K_low : K_low + cf, :].clone()
            self.has_prev_chunk.fill_(True)

        # Active mid-approach box disturbance (at start of scheduled high-level step)
        s_start = self._read_joint_state()
        self._maybe_inject_box_disturbance(s_start)

        fell_any = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        both_contact_steps = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        max_obj_z_in_chunk = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        leg_corridor_pen_sum = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)

        # Keep underlying IsaacLab MotionCommand time_steps pinned to 0 so disabled offline terminations
        # never cause `motion.joint_pos[time_steps]` CUDA IndexKernel out-of-bounds asserts on long rollouts.
        if hasattr(self.env, "command_manager"):
            try:
                _mt = self.env.command_manager.get_term("motion")
                if _mt is not None and hasattr(_mt, "time_steps"):
                    _mt.time_steps.zero_()
            except Exception:
                pass

        for k in range(K_low):
            cmd_bfs = chunk_50[:, min(k, chunk_50.shape[1] - 1), :]  # (N, 36)
            # Shift executed-command lag FIFO
            if self.cmd_exec_hist.shape[1] > 1:
                self.cmd_exec_hist[:, :-1] = self.cmd_exec_hist[:, 1:].clone()
            self.cmd_exec_hist[:, -1] = cmd_bfs

            s_cur = self._read_joint_state()
            last_a = self.last_exec_act
            fk_cur = self.task.run_fk(s_cur, with_quat=False, with_anchor_quat=False)
            R_obj_cur = quat_to_rotmat(s_cur[:, 74:78])

            # Advance proprio history & depth ring by 1 exact 50 Hz tick
            if self.trk_history_len > 1:
                self.hist_states[:, :-1] = self.hist_states[:, 1:].clone()
                self.hist_actions[:, :-1] = self.hist_actions[:, 1:].clone()
            self.hist_states[:, -1] = s_cur
            self.hist_actions[:, -1] = last_a

            depth_trk = self.depth_ring.step_and_render(fk_cur, s_cur[:, 71:74], R_obj_cur, self.depth_ctx)
            self.last_depth_1ch = depth_trk[:, -1:]

            h_obj = self.task.init_tracker_history_from_states(
                self.hist_states, self.hist_actions, xi=self.xi_jpos, add_noise=False
            )
            prop_hist = self.task.build_pure_proprio_history(h_obj, add_noise=False)

            if self.same_joint_order:
                cmd_trk = cmd_bfs
            else:
                cmd_trk = torch.cat([cmd_bfs[:, self.env_to_trk], cmd_bfs[:, 29:36]], dim=-1)

            if self.is_multi_enc:
                act_trk = self.tracker.act_inference_depth(depth_trk, cmd_trk, prop_hist)
            else:
                act_trk = self.tracker.act_inference(depth_trk, cmd_trk, prop_hist)

            act_env = act_trk if self.same_joint_order else act_trk[:, self.trk_to_env]
            act_env = torch.nan_to_num(act_env, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)
            exec_act = (1.0 - self.delay1_mask) * act_env + self.delay1_mask * self.prev_act
            self.prev_act = act_env.clone()
            self.last_exec_act = exec_act.clone()

            if float(cfg.w_leg_corridor_pen) > 0.0:
                leg_corridor_pen_sum += self.task.compute_leg_safety_penalty(
                    fk_cur,
                    root_ang_vel_w=s_cur[:, 39:42],
                    cap_weight=0.6,
                    cap_margin=float(cfg.leg_clearance_margin),
                    lat_weight=1.0,
                    foot_margin=float(cfg.leg_lat_foot_margin),
                    knee_margin=float(cfg.leg_lat_knee_margin),
                    turn_boost=float(cfg.leg_turn_boost),
                    toe_in_weight=0.4,
                )

            self.wrapped_env.step(exec_act)

            # Accumulate low-level safety & contact telemetry
            s_post = self._read_joint_state()
            pel_z = s_post[:, 2]
            R_r = quat_to_rotmat(s_post[:, 3:7])
            upright_cos = R_r[:, 2, 2]  # cos(tilt), < 0.37 => > 68 deg tilt
            fell_any |= (pel_z < 0.34) | (upright_cos < 0.37)

            lh_c, rh_c = self._read_hand_box_contacts()
            both_contact_steps += lh_c * rh_c
            max_obj_z_in_chunk = torch.maximum(max_obj_z_in_chunk, s_post[:, 73])

        # ---- High-level (2.5 Hz) dense + terminal CarryBox reward ----
        self.hl_step += 1
        s_end = self._read_joint_state()
        fk_end = self.task.run_fk(s_end, with_quat=False, with_anchor_quat=False)
        obj_p = s_end[:, 71:74]
        obj_v = s_end[:, 78:81]
        R_obj = quat_to_rotmat(s_end[:, 74:78])
        R_anc = fk_end.anchor_rotmat_w
        anc_p = fk_end.anchor_pos_w

        approach_dist = (obj_p[:, :2] - anc_p[:, :2]).norm(dim=-1)
        goal_dist = (obj_p[:, :2] - self.target_pos_w[:, :2]).norm(dim=-1)
        obj_speed = obj_v.norm(dim=-1)
        contact_frac = both_contact_steps / float(max(1, K_low))

        # Detect lift & drop transitions
        lifted_now = (max_obj_z_in_chunk > float(cfg.rest_obj_z) + 0.16) & (contact_frac > 0.20)
        first_lift = lifted_now & (~self.ever_lifted)
        self.ever_lifted |= lifted_now
        self.has_lifted = self.has_lifted | lifted_now

        # Box dropped far from goal after being lifted
        dropped_far = self.has_lifted & (obj_p[:, 2] < float(cfg.rest_obj_z) + 0.04) & (goal_dist > 0.35) & (contact_frac < 0.10)
        self.has_lifted = self.has_lifted & (~dropped_far)

        # 1. Approach shaping (active before lifting)
        not_lifted_f = (~self.has_lifted).float()
        r_approach = cfg.w_approach_prog * not_lifted_f * (self.prev_approach_dist - approach_dist).clamp(-0.35, 0.35)
        to_box_dir = F.normalize(obj_p[:, :2] - anc_p[:, :2], dim=-1, eps=1e-4)
        torso_fwd = F.normalize(R_anc[:, :2, 0], dim=-1, eps=1e-4)
        r_face = cfg.w_approach_face * not_lifted_f * (to_box_dir * torso_fwd).sum(dim=-1).clamp_min(0.0)

        # 2. Palm proximity & bilateral grasp + lift height
        palm_off = self.task._palm_local_offset_from_wrist.unsqueeze(0)
        R_wr = fk_end.tracked_rotmat_w[:, [10, 13]]
        palm_w = fk_end.tracked_pos_w[:, [10, 13]] + mat_vec(R_wr, palm_off)
        mean_palm_d = (palm_w - obj_p.unsqueeze(1)).norm(dim=-1).mean(dim=-1)
        r_palm = cfg.w_palm_near * not_lifted_f * torch.exp(-((mean_palm_d - 0.18).clamp_min(0.0) ** 2) / (0.25**2))
        r_contact = cfg.w_hand_contact * contact_frac
        lift_h = (obj_p[:, 2] - float(cfg.rest_obj_z)).clamp(0.0, 0.55)
        r_lift = cfg.w_lift_height * lift_h * (contact_frac > 0.10).float() + cfg.w_lift_bonus * first_lift.float()

        # 3. Carry progress toward target + box uprightness
        lifted_f = self.has_lifted.float()
        r_carry = cfg.w_carry_prog * lifted_f * (self.prev_goal_dist - goal_dist).clamp(-0.40, 0.40)
        box_up = R_obj[:, 2, 2].clamp(0.0, 1.0)
        r_upright = cfg.w_box_upright * lifted_f * box_up

        # 4. Placement proximity & settle success
        near_goal = self.ever_lifted & (goal_dist < 0.30)
        r_place = cfg.w_place_close * near_goal.float() * torch.exp(-(goal_dist**2) / (0.20**2))
        pel_z_end = s_end[:, 2]
        settled_now = (
            self.ever_lifted
            & (~fell_any)
            & (goal_dist < 0.22)
            & (obj_p[:, 2] < float(cfg.rest_obj_z) + 0.045)
            & (obj_speed < 0.15)
            & (pel_z_end > 0.56)
        )
        self.settle_streak = torch.where(settled_now, self.settle_streak + 1, torch.zeros_like(self.settle_streak))
        success = self.settle_streak >= 2

        # 5. Penalties & termination
        oob = (obj_p[:, :2].norm(dim=-1) > 4.5) | (anc_p[:, :2].norm(dim=-1) > 4.5)
        failed = fell_any | oob
        timeout = self.hl_step >= int(cfg.max_hl_steps)
        dones = failed | success | timeout

        rewards = (
            r_approach
            + r_face
            + r_palm
            + r_contact
            + r_lift
            + r_carry
            + r_upright
            + r_place
            + cfg.w_success_bonus * success.float()
            + cfg.w_drop_penalty * dropped_far.float()
            + cfg.w_fall_penalty * failed.float()
            + cfg.w_chunk_jump * chunk_jump.clamp_max(4.0)
            - float(cfg.w_leg_corridor_pen) * (leg_corridor_pen_sum / float(max(1, K_low))).clamp(0.0, 10.0)
            + cfg.w_alive * (~failed).float()
        )

        # Update progress trackers for surviving envs
        self.prev_approach_dist = approach_dist
        self.prev_goal_dist = goal_dist

        info = {
            "reward_mean": float(rewards.mean().item()),
            "lift_rate": float(self.ever_lifted.float().mean().item()),
            "success_rate": float(success.float().mean().item()),
            "fall_rate": float(failed.float().mean().item()),
            "goal_dist_mean": float(goal_dist.mean().item()),
            "contact_frac": float(contact_frac.mean().item()),
            "chunk_jump": float(chunk_jump.sqrt().mean().item()),
            "leg_corridor_pen": float((leg_corridor_pen_sum / float(max(1, K_low))).mean().item()),
        }

        # Auto-reset finished environments before returning next high-level observation
        if bool(dones.any().item()):
            rst_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            self._reset_envs(rst_ids)

        next_obs, next_priv = self._get_observations()
        return next_obs, next_priv, rewards, dones, info
