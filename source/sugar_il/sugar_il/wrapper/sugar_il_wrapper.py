from __future__ import annotations

import math
import sys
import pathlib
from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
import numpy as np
import torch.nn.functional as F
import dill
from omegaconf import OmegaConf
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

# Import model classes from local planner directory
from sugar_il.policy.generator import Generator
from sugar_il.model.encoder.generator_state_encoder import GeneratorStateObsEncoder

DOWNSAMPLE_RATE = 5

@dataclass
class GeneratorObs:

    obj_pos_b: Optional[torch.Tensor] = None       # (num_envs, T, 3) (unused when use_depth=True)
    obj_ori_b: Optional[torch.Tensor] = None       # (num_envs, T, 4) quaternion wxyz (unused when use_depth=True)
    joint_pos: Optional[torch.Tensor] = None       # (num_envs, T, 29)
    project_gravity: Optional[torch.Tensor] = None # (num_envs, T, 3)
    target_obj_pos_b: Optional[torch.Tensor] = None # (num_envs, T, 3)
    target_obj_ori_b: Optional[torch.Tensor] = None # (num_envs, T, 4) quaternion wxyz
    last_command: Optional[torch.Tensor] = None     # (num_envs, T, 36)
    depth_img: Optional[torch.Tensor] = None        # (num_envs, T, 1, 58, 87) when use_depth=True


class GeneratorWrapper:

    
    NB = 14  # Number of bodies
    
    def __init__(self, policy, cfg,
                use_last_action: bool,
                use_target: bool,
                use_proprio: bool = False,
                use_depth: bool = False,
                depth_in_channels: int = 1,
                obs_goal_clip_m: float = 0.0,
                cmd_env_min: Optional[torch.Tensor] = None,
                cmd_env_max: Optional[torch.Tensor] = None,
                device: str = "cuda"):

        self.policy = policy
        self.cfg = cfg
        self.device = device
        self.n_action_steps = cfg.n_action_steps
        self.n_obs_steps = cfg.n_obs_steps
        self.horizon = self.n_obs_steps + self.n_action_steps - 1
        self.action_dim = policy.action_dim
        self.use_last_action = use_last_action
        self.use_target = use_target
        self.use_proprio = bool(use_proprio)
        self.use_depth = bool(use_depth)
        self.depth_in_channels = max(1, int(depth_in_channels))
        self.obs_goal_clip_m = max(0.0, float(obs_goal_clip_m))
        self.cmd_env_min = (
            cmd_env_min.to(device=device, dtype=torch.float32).reshape(1, 1, -1)
            if cmd_env_min is not None
            else None
        )
        self.cmd_env_max = (
            cmd_env_max.to(device=device, dtype=torch.float32).reshape(1, 1, -1)
            if cmd_env_max is not None
            else None
        )

    
    @classmethod
    def load(
            cls,
            checkpoint_path: str,
            device: str = "cuda",
            ) -> "GeneratorWrapper":

        
        # Register resolvers (`now` is required when resolving Hydra configs saved by `sugar_il/train.py`)
        from datetime import datetime
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        OmegaConf.register_new_resolver("now", lambda fmt: datetime.now().strftime(fmt), replace=True)
        
        print(f"[Generator] Loading checkpoint from: {checkpoint_path}")
        
        # Load checkpoint
        with open(checkpoint_path, 'rb') as f:
            payload = torch.load(f, pickle_module=dill, map_location='cpu')
        
        cfg = payload['cfg']
        use_target = cfg.use_target
        use_last_action = cfg.use_last_action
        OmegaConf.resolve(cfg)
        
        # Extract policy config
        policy_cfg = cfg.policy
        use_proprio = bool(cfg.get("use_proprio", policy_cfg.get("use_proprio", False)))
        use_depth = bool(cfg.get("use_depth", policy_cfg.obs_encoder.get("use_depth", False)))
        depth_in_channels = max(
            1, int(policy_cfg.obs_encoder.get("depth_in_channels", cfg.get("depth_in_channels", 1)))
        )
        last_action_drop_prob = policy_cfg.get("last_action_drop_prob", None)
        
        # Build shape_meta (需要包含obs和action)
        shape_meta = {
            'obs': {
                'n_obs_steps': cfg.n_obs_steps
            },
            'action': {
                'shape': [policy_cfg.shape_meta.action.shape[0]],
                'horizon': cfg.n_obs_steps + cfg.n_action_steps - 1  # 总horizon
            }
        }

        obs_encoder = GeneratorStateObsEncoder(
            shape_meta=shape_meta,
            feature_dim=policy_cfg.obs_encoder.feature_dim,
            use_last_action=use_last_action,
            use_target=use_target,
            use_proprio=use_proprio,
            use_depth=use_depth,
            depth_in_channels=depth_in_channels,
        )
        
        # Create noise scheduler matching training config (DDIMScheduler by default; backward-compatible with DDPMScheduler)
        sched_cfg = policy_cfg.noise_scheduler
        sched_target = str(sched_cfg.get("_target_", "diffusers.DDIMScheduler"))
        if "DDPMScheduler" in sched_target:
            noise_scheduler = DDPMScheduler(
                num_train_timesteps=sched_cfg.num_train_timesteps,
                beta_start=sched_cfg.beta_start,
                beta_end=sched_cfg.beta_end,
                beta_schedule=sched_cfg.beta_schedule,
                clip_sample=sched_cfg.clip_sample,
                prediction_type=sched_cfg.prediction_type,
            )
        else:
            noise_scheduler = DDIMScheduler(
                num_train_timesteps=sched_cfg.num_train_timesteps,
                beta_start=sched_cfg.beta_start,
                beta_end=sched_cfg.beta_end,
                beta_schedule=sched_cfg.beta_schedule,
                clip_sample=sched_cfg.clip_sample,
                set_alpha_to_one=sched_cfg.get("set_alpha_to_one", True),
                steps_offset=sched_cfg.get("steps_offset", 0),
                prediction_type=sched_cfg.prediction_type,
                timestep_spacing=sched_cfg.get("timestep_spacing", "leading"),
            )
        
        # Create policy
        gen_mode = str(policy_cfg.get("gen_mode", "diffusion"))
        flow_time_scale = float(policy_cfg.get("flow_time_scale", 100.0))
        policy = Generator(
            shape_meta=shape_meta,
            noise_scheduler=noise_scheduler,
            obs_encoder=obs_encoder,
            num_inference_steps=policy_cfg.num_inference_steps,
            n_layer=policy_cfg.n_layer,
            n_head=policy_cfg.n_head,
            p_drop_attn=policy_cfg.p_drop_attn,
            use_attn_mask=policy_cfg.use_attn_mask,
            use_proprio=use_proprio,
            last_action_drop_prob=last_action_drop_prob,
            gen_mode=gen_mode,
            flow_time_scale=flow_time_scale,
        )
        
        # Load model state dict (prefer EMA weights when trained with `use_ema=True`)
        state_dicts = payload['state_dicts']
        use_ema_ckpt = bool(cfg.get("training", {}).get("use_ema", False)) and ("ema_model" in state_dicts)
        policy.load_state_dict(state_dicts['ema_model'] if use_ema_ckpt else state_dicts['model'])
        
        policy.eval()
        policy.to(device)
        
        print(f"[Generator] Model loaded successfully!")
        print(f"  n_obs_steps: {cfg.n_obs_steps}")
        print(f"  n_action_steps: {cfg.n_action_steps}")
        print(f"  horizon: {cfg.n_obs_steps + cfg.n_action_steps - 1}")
        print(
            f"  action_dim: {policy.action_dim} | gen_mode: {gen_mode} ({policy.num_inference_steps} steps) | "
            f"use_proprio: {use_proprio} | use_depth: {use_depth} | ema: {use_ema_ckpt}"
        )
        
        # Optional V3.0 HLO-AMP deployment alignment (goal clipping & empirical LL dataset envelope)
        v3_iface = payload.get("pickles", {}).get("rl_posttrain", {}).get("v3_interface", {}) or {}
        obs_goal_clip_m = float(v3_iface.get("obs_goal_clip_m", 0.0) or 0.0)
        cmd_env_min = (
            torch.as_tensor(v3_iface["cmd_env_min"], dtype=torch.float32)
            if v3_iface.get("cmd_env_min") is not None
            else None
        )
        cmd_env_max = (
            torch.as_tensor(v3_iface["cmd_env_max"], dtype=torch.float32)
            if v3_iface.get("cmd_env_max") is not None
            else None
        )
        if obs_goal_clip_m > 0.0 or cmd_env_min is not None:
            print(
                f"  [V3.0 HLO-AMP Interface] obs_goal_clip_m={obs_goal_clip_m:.2f}m | "
                f"cmd_envelope_clip={cmd_env_min is not None}"
            )

        return cls(policy, cfg, 
                   use_last_action=use_last_action,
                   use_target=use_target,
                   use_proprio=use_proprio,
                   use_depth=use_depth,
                   depth_in_channels=depth_in_channels,
                   obs_goal_clip_m=obs_goal_clip_m,
                   cmd_env_min=cmd_env_min,
                   cmd_env_max=cmd_env_max,
                   device = device)
    
    @staticmethod
    def quat_to_6d_rotation_row(quat: torch.Tensor) -> torch.Tensor:
        """
        Convert quaternion (wxyz) to 6D rotation representation.
        
        Args:
            quat: (..., 4) quaternion in wxyz format (torch.Tensor)
        
        Returns:
            (..., 6) first two rows of rotation matrix
        """

        w = quat[..., 0]
        x = quat[..., 1]
        y = quat[..., 2]
        z = quat[..., 3]
        
        # First row of rotation matrix
        r00 = 1 - 2*(y*y + z*z)
        r01 = 2*(x*y - z*w)
        r02 = 2*(x*z + y*w)
        
        # Second row of rotation matrix
        r10 = 2*(x*y + z*w)
        r11 = 1 - 2*(x*x + z*z)
        r12 = 2*(y*z - x*w)
        
        return torch.stack([r00, r01, r02, r10, r11, r12], dim=-1)
        
    @staticmethod
    def rot6drow_to_quaternion(rot_6d: torch.Tensor) -> torch.Tensor:
        """
        Convert 6D rotation representation to quaternion (wxyz).
        Args:
            rot_6d: (..., 6) tensor, first two rows of rotation matrix
        Returns:
            (..., 4) quaternion in (w, x, y, z) format
        """
        a1 = rot_6d[..., 0:3]
        a2 = rot_6d[..., 3:6]

        b1 = F.normalize(a1, dim=-1)
        b2 = F.normalize(a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)

        R = torch.stack((b1, b2, b3), dim=-2)  # (..., 3, 3)
        """
        Convert rotation matrix to quaternion (wxyz).
        """
        trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]

        qw = torch.sqrt(torch.clamp(trace + 1.0, min=1e-8)) / 2.0
        qx = (R[..., 2, 1] - R[..., 1, 2]) / (4.0 * qw)
        qy = (R[..., 0, 2] - R[..., 2, 0]) / (4.0 * qw)
        qz = (R[..., 1, 0] - R[..., 0, 1]) / (4.0 * qw)

        quat = torch.stack((qw, qx, qy, qz), dim=-1)
        return F.normalize(quat, dim=-1)
    
    @staticmethod
    def quat_to_6d_rotation_col(quat: torch.Tensor) -> torch.Tensor:
        """
        
        Args:
            quat: (..., 4) , wxyz
        
        Returns:
            (..., 6) 
        """
        w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]

        r00 = 1 - 2 * (y**2 + z**2)
        r10 = 2 * (x * y + z * w)
        r20 = 2 * (x * z - y * w)

        r01 = 2 * (x * y - z * w)
        r11 = 1 - 2 * (x**2 + z**2)
        r21 = 2 * (y * z + x * w)


        return torch.stack([r00, r01, r10, r11, r20, r21], dim=-1)


    
    def _prepare_obs_dict(self, obs: GeneratorObs) -> Dict[str, torch.Tensor]:
        """Convert GeneratorObs to model input format (supports both legacy state-pose and end-to-end depth)."""
        def _ds(x: torch.Tensor) -> torch.Tensor:
            if x.shape[1] == self.n_obs_steps:
                return x
            return x[:, ::DOWNSAMPLE_RATE]

        obs_dict: Dict[str, torch.Tensor] = {}
        if self.use_depth:
            assert obs.depth_img is not None, "Depth Generator requires `GeneratorObs.depth_img`!"
            obs_dict['depth_img'] = _ds(obs.depth_img)
        else:
            assert obs.obj_pos_b is not None and obs.obj_ori_b is not None
            obj_ori_6d = self.quat_to_6d_rotation_col(obs.obj_ori_b)
            obs_dict['obj_pos_b'] = _ds(obs.obj_pos_b)
            obs_dict['obj_ori_b'] = _ds(obj_ori_6d)

        if self.use_target:
            assert obs.target_obj_pos_b is not None and obs.target_obj_ori_b is not None
            target_obj_ori_6d = self.quat_to_6d_rotation_col(obs.target_obj_ori_b)
            t_pos = _ds(obs.target_obj_pos_b)
            if self.obs_goal_clip_m > 0.0:
                t_pos = t_pos.clamp(-self.obs_goal_clip_m, self.obs_goal_clip_m)
            obs_dict['target_obj_pos_b'] = t_pos
            obs_dict['target_obj_ori_b'] = _ds(target_obj_ori_6d)

        if self.use_last_action:
            assert obs.last_command is not None
            obs_dict['last_action'] = _ds(obs.last_command)
            if self.use_proprio:
                assert obs.joint_pos is not None and obs.project_gravity is not None
                obs_dict['joint_pos'] = _ds(obs.joint_pos)
                obs_dict['project_gravity'] = _ds(obs.project_gravity)
        else:
            assert obs.joint_pos is not None and obs.project_gravity is not None
            obs_dict['joint_pos'] = _ds(obs.joint_pos)
            obs_dict['project_gravity'] = _ds(obs.project_gravity)

        return obs_dict
    
    def _parse_action(self, action: torch.Tensor):
        """
        Parse raw action tensor into structured output.
        
        Model outputs action of shape (B, horizon, action_dim) where horizon = n_obs_steps + n_action_steps - 1.
        We only return the last n_action_steps.
        
        New action structure (action_dim = 36):
            - ref_joint_pos: 29
            - ref_anchor_lin_vel_b: 3
            - ref_anchor_ang_vel_b: 3
            - contact_label: 1
        
        Args:
            action: (num_envs, horizon, action_dim) full action output
        
        Returns:
            GeneratorOutput with parsed components (only last n_action_steps)
        """
        B, horizon, dim = action.shape
        
        # Only take the last n_action_steps
        # horizon = n_obs_steps + n_action_steps - 1
        # we want indices [n_obs_steps-1, horizon) which is the last n_action_steps
        action = action[:, self.n_obs_steps - 1:, :]  # (B, n_action_steps, action_dim)
        if self.cmd_env_min is not None and self.cmd_env_max is not None:
            action = torch.clamp(action, self.cmd_env_min.to(action.device), self.cmd_env_max.to(action.device))
        na = action.shape[1]
        
        # idx = 0
        
        action_interp = F.interpolate(
            action.transpose(1, 2), 
            size=(na-1) * DOWNSAMPLE_RATE+1,  
            mode='linear', 
            align_corners=True
        ).transpose(1, 2)

        return action_interp
    
    @torch.no_grad()
    def predict(self, obs: GeneratorObs):
        """
        Run planner inference.
        
        Args:
            obs: GeneratorObs containing observation tensors with shape (num_envs, n_obs_steps, dim)
        
        Returns:
            GeneratorOutput with predicted actions (only last n_action_steps)
        """
        obs_dict = self._prepare_obs_dict(obs)
        action = self.policy.predict_action(obs_dict)  # (B, horizon, action_dim)
        return self._parse_action(action)

    def _build_prev_chunk_10hz_norm(
        self,
        prev_chunk_50hz: torch.Tensor,
        exec_advance_50hz: int,
    ) -> torch.Tensor:
        """Align the remaining unexecuted tail of a 50 Hz chunk onto the 10 Hz `horizon` grid and normalize."""
        B = prev_chunk_50hz.shape[0]
        L_50 = prev_chunk_50hz.shape[1]
        adv = max(0, min(int(exec_advance_50hz), L_50 - 1))
        tail_50 = prev_chunk_50hz[:, adv:, :]  # (B, rem_50, action_dim)
        # Downsample remaining 50 Hz tail at 5-step stride (10 Hz); hold last frame for padded suffix (where W=0)
        tail_10 = tail_50[:, ::DOWNSAMPLE_RATE, :]  # (B, rem_10, action_dim)
        H = self.horizon
        off = self.n_obs_steps - 1
        chunk_10 = torch.zeros((B, H, self.action_dim), dtype=prev_chunk_50hz.dtype, device=prev_chunk_50hz.device)
        if off > 0:
            chunk_10[:, :off, :] = prev_chunk_50hz[:, max(0, adv - off * DOWNSAMPLE_RATE) : adv : DOWNSAMPLE_RATE, :][:, :off, :]
        n_copy = min(H - off, tail_10.shape[1])
        chunk_10[:, off : off + n_copy, :] = tail_10[:, :n_copy, :]
        if off + n_copy < H:
            chunk_10[:, off + n_copy :, :] = tail_10[:, -1:, :].expand(-1, H - off - n_copy, -1)
        return self.policy.normalizer['action'].normalize(chunk_10)

    def predict_rtc(
        self,
        obs: GeneratorObs,
        prev_chunk_50hz: Optional[torch.Tensor] = None,
        *,
        exec_advance_50hz: int = 20,
        rtc_mode: str = "inpaint",
        rtc_delay_steps: int = 0,
        rtc_delay_50hz: int = 0,
        rtc_overlap_steps: int = 4,
        rtc_guidance_weight: float = 1.0,
        rtc_max_guidance_weight: float = 5.0,
    ) -> torch.Tensor:
        """Run V2.2 async-delay-aware VLA-RTC guided planner inference returning 50 Hz `(B, L_50, 36)`.

        When `rtc_delay_50hz > 0` (e.g. `3` steps = 60 ms real-hardware async Generator latency):
        1. Elevates 10 Hz hard-locked DDIM prefix `d_10hz = max(rtc_delay_steps, ceil(rtc_delay_50hz / DOWNSAMPLE_RATE))`
           so both 10 Hz knots bracketing `delta_k = rtc_delay_50hz` are guided cleanly inside diffusion space.
        2. Exact 50 Hz sub-step prefix lock on `[0 .. rtc_delay_50hz]` continuous dims `[:35]` (and committed
           `[0 .. rtc_delay_50hz)` contact bit `[35]`), eliminating chunk-seam jump at `arrival_step = trigger + d50`.
        """
        obs_dict = self._prepare_obs_dict(obs)
        if prev_chunk_50hz is None or rtc_mode == "off":
            with torch.no_grad():
                action = self.policy.predict_action(obs_dict)
                return self._parse_action(action)
        prev_50_dev = prev_chunk_50hz.to(device=self.device, dtype=torch.float32)
        prev_norm = self._build_prev_chunk_10hz_norm(
            prev_50_dev,
            exec_advance_50hz=exec_advance_50hz,
        )
        d50 = max(0, int(rtc_delay_50hz))
        eff_delay_10hz = max(
            max(0, int(rtc_delay_steps)),
            int(math.ceil(float(d50) / float(DOWNSAMPLE_RATE))) if d50 > 0 else 0,
        )
        # Note: `vjp` needs autograd inside `conditional_sample_rtc` (handled via torch.enable_grad())
        with torch.no_grad():
            action = self.policy.predict_action(
                obs_dict,
                prev_action_chunk_norm=prev_norm,
                rtc_mode=rtc_mode,
                rtc_delay_steps=eff_delay_10hz,
                rtc_overlap_steps=rtc_overlap_steps,
                rtc_prefix_offset=self.n_obs_steps - 1,
                rtc_guidance_weight=rtc_guidance_weight,
                rtc_max_guidance_weight=rtc_max_guidance_weight,
            )
            out_50 = self._parse_action(action)
            if d50 > 0:
                adv = max(0, min(int(exec_advance_50hz), prev_50_dev.shape[1] - 1))
                tail_50 = prev_50_dev[:, adv:, :]
                n_lock_cont = min(d50 + 1, out_50.shape[1], tail_50.shape[1])
                if n_lock_cont > 0:
                    out_50 = out_50.clone()
                    out_50[:, :n_lock_cont, :35] = tail_50[:, :n_lock_cont, :35]
                    # Lock contact bit ONLY on already-executed `[0..d50)` so arrival step `d50` stays sharp & reactive
                    n_lock_c = min(d50, n_lock_cont)
                    if n_lock_c > 0 and out_50.shape[-1] > 35:
                        out_50[:, :n_lock_c, 35] = tail_50[:, :n_lock_c, 35]
                    # 2-step gentle C1 residual stitch immediately after `d50` so slope is smooth too
                    stitch_rem = min(2, out_50.shape[1] - n_lock_cont, tail_50.shape[1] - n_lock_cont)
                    if stitch_rem > 0:
                        for s_i in range(stitch_rem):
                            w_old = float(stitch_rem - s_i) / float(stitch_rem + 1)
                            idx_s = n_lock_cont + s_i
                            out_50[:, idx_s, :35] = (
                                w_old * tail_50[:, idx_s, :35] + (1.0 - w_old) * out_50[:, idx_s, :35]
                            )
            return out_50
    
