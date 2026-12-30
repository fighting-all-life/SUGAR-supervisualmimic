from typing import Dict, Tuple, Union
import torch
import torch.nn.functional as F
import numpy as np
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
import inspect
from sugar_il.model.common.normalizer import LinearNormalizer
from sugar_il.model.common.module_attr_mixin import ModuleAttrMixin
from sugar_il.model.diffusion.transformer_for_action_diffusion import TransformerForActionDiffusion
from sugar_il.model.encoder.generator_state_encoder import *
import pickle


class Generator(ModuleAttrMixin):
    def __init__(self, 
            shape_meta: dict,
            noise_scheduler: Union[DDPMScheduler, DDIMScheduler],
            obs_encoder,
            num_inference_steps=None,
            # arch
            n_layer=7,
            n_head=8,
            p_drop_attn=0.1,
            use_attn_mask=False,
            use_proprio: bool = False,
            last_action_drop_prob: float = None,
            last_action_noise_std: float = 0.0,
            vel_loss_weight: float = 0.0,
            acc_loss_weight: float = 0.0,
            gen_mode: str = "diffusion",
            flow_time_scale: float = 100.0,
            start_ckpt_path=None,
            # parameters passed to step
            **kwargs):
        super().__init__()

        # parse shapes
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        action_horizon = shape_meta['action']['horizon']
        
        obs_shape, obs_part_length = obs_encoder.output_shape()
        n_emb = obs_shape[-1]
        obs_tokens = obs_shape[-2]
        eff_drop_prob = (
            float(last_action_drop_prob)
            if last_action_drop_prob is not None
            else (0.25 if bool(use_proprio) else 0.1)
        )
        
        model = TransformerForActionDiffusion(
            input_dim=action_dim,
            output_dim=action_dim,
            action_horizon=action_horizon,
            n_layer=n_layer,
            n_head=n_head,
            n_emb=n_emb,
            max_cond_tokens=obs_tokens+1, # obs tokens + 1 token for time
            p_drop_attn=p_drop_attn,
            obs_part_length=obs_part_length,
            use_attn_mask=use_attn_mask,
            last_action_drop_prob=eff_drop_prob,
        )

        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.use_proprio = bool(use_proprio)
        self.use_depth = bool(getattr(obs_encoder, 'use_depth', False))
        self.last_action_noise_std = float(last_action_noise_std)
        self.vel_loss_weight = float(vel_loss_weight)
        self.acc_loss_weight = float(acc_loss_weight)
        self.gen_mode = str(gen_mode).lower().strip()
        if self.gen_mode not in ("diffusion", "flow_matching"):
            raise ValueError(f"Unsupported gen_mode='{gen_mode}'. Expected 'diffusion' or 'flow_matching'.")
        self.flow_time_scale = float(flow_time_scale)
        self.start_ckpt_path = start_ckpt_path
        self.kwargs = kwargs
        # Plain non-Module cache so GPU depth renderer never enters `state_dict()`
        self._depth_synth_cache: Dict[str, object] = {}

        if num_inference_steps is None:
            num_inference_steps = 4 if self.gen_mode == "flow_matching" else noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = int(num_inference_steps)

    @torch.no_grad()
    def _synthesize_depth_from_geom(self, geom: Dict[str, torch.Tensor], training: bool) -> torch.Tensor:
        """Synthesize `(B, T, 1, 58, 87)` normalized D435i depth on GPU from 17-float Zarr geometry."""
        dev = geom['root_pos_w'].device
        dev_key = str(dev)
        if dev_key not in self._depth_synth_cache:
            from collections import deque
            from sugar_rl.supermimic.depth_camera import (
                DepthNoiseCfg,
                DynamicBoxDepthCamera,
                G1DepthCameraCfg,
            )
            from sugar_rl.supermimic.urdf_kinematics import (
                FastTreeKinematics,
                _BUILTIN_G1_29DOF_TREE,
            )

            children: dict = {}
            for row in _BUILTIN_G1_29DOF_TREE:
                children.setdefault(row[0], []).append(row)
            bfs_names: list[str] = []
            q_bfs: deque = deque([None])
            while q_bfs:
                parent = q_bfs.popleft()
                for row in children.get(parent, []):
                    if row[2] is not None:
                        bfs_names.append(row[2])
                    q_bfs.append(row[1])

            fk = FastTreeKinematics(env_joint_names=bfs_names, device=dev)
            cam_train = DynamicBoxDepthCamera(
                G1DepthCameraCfg(
                    sees_robot=True,
                    num_bg_boxes=3,
                    box_size_rand_scale=0.15,
                    noise=DepthNoiseCfg(enabled=True),
                ),
                compile_kernels=False,
            ).to(dev)
            cam_val = DynamicBoxDepthCamera(
                G1DepthCameraCfg(
                    sees_robot=True,
                    num_bg_boxes=0,
                    box_size_rand_scale=0.0,
                    noise=DepthNoiseCfg(enabled=False),
                ),
                compile_kernels=False,
            ).to(dev)
            self._depth_synth_cache[dev_key] = (fk, cam_train, cam_val)

        from sugar_rl.supermimic.rotations import quat_normalize, quat_to_rotmat

        fk, cam_train, cam_val = self._depth_synth_cache[dev_key]  # type: ignore[misc]
        cam = cam_train if training else cam_val
        rp = geom['root_pos_w'].float()
        rq = quat_normalize(geom['root_quat_w'].float())
        jp = geom['joint_pos'].float()
        op = geom['obj_pos_w'].float()
        oq = quat_normalize(geom['obj_quat_w'].float())
        bsz = geom['box_size'].float()

        B, T = rp.shape[:2]
        BT = B * T
        z3 = torch.zeros((BT, 3), dtype=torch.float32, device=dev)
        z29 = torch.zeros((BT, 29), dtype=torch.float32, device=dev)
        fk_res = fk(
            rp.reshape(BT, 3),
            rq.reshape(BT, 4),
            jp.reshape(BT, 29),
            z3,
            z3,
            z29,
            with_quat=False,
            with_anchor_quat=False,
        )
        Ro = quat_to_rotmat(oq.reshape(BT, 4))
        op_f = op.reshape(BT, 3)
        ctx = cam.sample_episode_context(
            BT,
            fk_res.anchor_pos_w,
            op_f,
            randomize_box_size=training,
            include_bg=training,
            device=dev,
        )
        if not training:
            ctx.target_box_half = 0.5 * bsz.reshape(BT, 3)
        else:
            # Apply +-15% randomization around the sample's actual recorded box size
            scale = ctx.target_box_half / cam._nom_box_half.to(dev).unsqueeze(0).clamp_min(1e-4)
            ctx.target_box_half = (0.5 * bsz.reshape(BT, 3)) * scale

        img = cam.render_from_fk(fk_res, op_f, Ro, ctx, apply_noise=training)  # (BT, 1, H, W)
        H_img, W_img = img.shape[-2], img.shape[-1]
        return img.reshape(B, T, 1, H_img, W_img)

    def _normalize_obs_preserving_depth(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if 'depth_img' not in obs_dict:
            return self.normalizer.normalize(obs_dict)
        lowdim = {k: v for k, v in obs_dict.items() if k != 'depth_img'}
        nobs = self.normalizer.normalize(lowdim) if lowdim else {}
        nobs['depth_img'] = obs_dict['depth_img']
        return nobs
    
    # ========= V2.0 VLA-style Real-Time Chunking (RTC, Black et al. 2025) helpers ============
    @staticmethod
    def build_rtc_mask(
        horizon: int,
        action_dim: int,
        delay_steps: int = 0,
        overlap_steps: int = 4,
        prefix_offset: int = 0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        contact_dim: int | None = 35,
    ) -> torch.Tensor:
        """Build RTC soft-guidance mask `(1, horizon, action_dim)` (Black et al. 2025 Eq. 5).

        - `i < prefix_offset + d`: `W_i = 1.0` (hard lock on already-committed latency prefix)
        - `prefix_offset + d <= i < prefix_offset + d + s`: exponential decay `c_i * (exp(c_i) - 1) / (e - 1)`
        - `i >= prefix_offset + d + s`: `W_i = 0.0` (100% free reactive replanning for disturbances)
        - Discrete `contact_dim` (idx 35) is locked ONLY on `< prefix_offset + d` and `0.0` afterwards.
        """
        import math
        d = max(0, int(delay_steps))
        s = max(0, int(overlap_steps))
        off = max(0, int(prefix_offset))
        e_minus_1 = math.e - 1.0

        w_t = torch.zeros((horizon,), dtype=dtype, device=device)
        w_contact = torch.zeros((horizon,), dtype=dtype, device=device)
        for i in range(horizon):
            rel = i - off
            if rel < d:
                w_t[i] = 1.0
                w_contact[i] = 1.0
            elif s > 0 and rel < d + s:
                c_i = float(d + s - rel) / float(s)
                w_t[i] = c_i * (math.exp(c_i) - 1.0) / e_minus_1
                w_contact[i] = 0.0
            else:
                w_t[i] = 0.0
                w_contact[i] = 0.0

        W = w_t.view(1, horizon, 1).expand(1, horizon, action_dim).clone()
        if contact_dim is not None and 0 <= contact_dim < action_dim:
            W[:, :, contact_dim] = w_contact.view(1, horizon)
        return W

    def _predict_x0_from_output(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        alpha_prod_t: torch.Tensor,
    ) -> torch.Tensor:
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "sample":
            x0 = model_output
        elif pred_type == "epsilon":
            beta_prod_t = (1.0 - alpha_prod_t).clamp_min(1e-8)
            x0 = (sample - beta_prod_t.sqrt() * model_output) / alpha_prod_t.clamp_min(1e-8).sqrt()
        else:
            raise ValueError(f"Unsupported prediction_type: {pred_type}")
        if bool(getattr(self.noise_scheduler.config, "clip_sample", False)):
            clip_r = float(getattr(self.noise_scheduler.config, "clip_sample_range", 1.0))
            x0 = x0.clamp(-clip_r, clip_r)
        return x0

    def conditional_sample_rtc(
        self,
        cond: torch.Tensor,
        prev_action_chunk_norm: torch.Tensor,
        *,
        rtc_mode: str = "inpaint",
        rtc_delay_steps: int = 0,
        rtc_overlap_steps: int = 4,
        rtc_prefix_offset: int = 0,
        rtc_guidance_weight: float = 1.0,
        rtc_max_guidance_weight: float = 5.0,
        gen_attn_map: bool = False,
        **kwargs,
    ):
        """VLA Real-Time Chunking (RTC) soft-masked guided DDIM/DDPM denoising.

        Args:
            cond: `(B, N_tok, D)` observation conditioning tokens.
            prev_action_chunk_norm: `(B, horizon, action_dim)` previous chunk tail aligned to current step, in normalized space.
            rtc_mode:
                - `"inpaint"`: ultra-fast manifold soft projection (`< 0.2 ms`, zero backprop, Orin 10 Hz ready).
                - `"vjp"`: exact RTC PiGDM pseudoinverse Jacobian gradient guidance (Black et al. 2025 Alg. 1).
        """
        if rtc_mode not in ("inpaint", "vjp"):
            raise ValueError(f"Unsupported rtc_mode='{rtc_mode}'. Expected 'inpaint' or 'vjp'.")
        if self.gen_mode == "flow_matching":
            return self._conditional_sample_flow_rtc(
                cond=cond,
                prev_action_chunk_norm=prev_action_chunk_norm,
                rtc_mode=rtc_mode,
                rtc_delay_steps=rtc_delay_steps,
                rtc_overlap_steps=rtc_overlap_steps,
                rtc_prefix_offset=rtc_prefix_offset,
                rtc_guidance_weight=rtc_guidance_weight,
                rtc_max_guidance_weight=rtc_max_guidance_weight,
                gen_attn_map=gen_attn_map,
            )
        model = self.model
        scheduler = self.noise_scheduler
        B = cond.shape[0]
        target_prev = prev_action_chunk_norm.to(device=self.device, dtype=self.dtype)
        assert target_prev.shape == (B, self.action_horizon, self.action_dim), (
            f"Expected prev_action_chunk_norm shape {(B, self.action_horizon, self.action_dim)}, got {tuple(target_prev.shape)}"
        )

        contact_idx = 35 if self.action_dim == 36 else None
        W = self.build_rtc_mask(
            horizon=self.action_horizon,
            action_dim=self.action_dim,
            delay_steps=rtc_delay_steps,
            overlap_steps=rtc_overlap_steps,
            prefix_offset=rtc_prefix_offset,
            device=self.device,
            dtype=self.dtype,
            contact_dim=contact_idx,
        )  # (1, H, D)

        trajectory = torch.randn(
            size=(B, self.action_horizon, self.action_dim),
            dtype=self.dtype,
            device=self.device,
        )
        scheduler.set_timesteps(self.num_inference_steps)
        timesteps_cpu = scheduler.timesteps
        timesteps_gpu = timesteps_cpu.to(device=self.device, dtype=torch.long)
        alphas_cumprod = scheduler.alphas_cumprod.to(device=self.device, dtype=self.dtype)
        pred_type = scheduler.config.prediction_type
        gamma_cfg = float(rtc_guidance_weight)
        max_beta = float(rtc_max_guidance_weight)
        clip_sample = bool(getattr(scheduler.config, "clip_sample", False))
        clip_r = float(getattr(scheduler.config, "clip_sample_range", 1.0))

        all_timestep_attention_maps = {}
        for step_idx, t in enumerate(timesteps_cpu):
            t_int = int(t)
            alpha_t = alphas_cumprod[t_int]
            beta_t = (1.0 - alpha_t).clamp_min(1e-8)
            sqrt_a = alpha_t.clamp_min(1e-8).sqrt()
            sqrt_b = beta_t.sqrt()

            if rtc_mode == "vjp":
                with torch.enable_grad():
                    x_in = trajectory.detach().requires_grad_(True)
                    model_output, attention_maps = model(
                        x_in,
                        timesteps_gpu[step_idx : step_idx + 1],
                        cond.detach(),
                        training=False,
                        gen_attn_map=gen_attn_map,
                    )
                    x0_hat = self._predict_x0_from_output(model_output, x_in, alpha_t)
                    err = (target_prev - x0_hat) * W
                    # PiGDM Gauss-Newton VJP: cotangent = err.detach() (Black et al. 2025 Alg. 1)
                    grad_x = torch.autograd.grad(
                        outputs=x0_hat,
                        inputs=x_in,
                        grad_outputs=err.detach(),
                        retain_graph=False,
                        create_graph=False,
                    )[0]
                eta = min(max_beta, gamma_cfg * float((sqrt_a / sqrt_b).item()))
                # Update x0_guided along VJP direction + soft hard-lock on delay prefix
                x0_guided = x0_hat.detach() + (eta * grad_x.detach()).clamp(-0.5, 0.5)
                if rtc_delay_steps > 0:
                    hard_w = (W >= 0.999).to(dtype=self.dtype)
                    x0_guided = x0_guided + hard_w * (target_prev - x0_guided)
                if clip_sample:
                    x0_guided = x0_guided.clamp(-clip_r, clip_r)
            else:
                model_output, attention_maps = model(
                    trajectory,
                    timesteps_gpu[step_idx : step_idx + 1],
                    cond,
                    training=False,
                    gen_attn_map=gen_attn_map,
                )
                x0_hat = self._predict_x0_from_output(model_output, trajectory, alpha_t)
                gamma_eff = min(1.0, max(0.0, gamma_cfg))
                x0_guided = x0_hat + gamma_eff * W * (target_prev - x0_hat)
                if clip_sample:
                    x0_guided = x0_guided.clamp(-clip_r, clip_r)

            if gen_attn_map:
                all_timestep_attention_maps[t_int] = attention_maps

            if pred_type == "epsilon":
                guided_output = (trajectory - sqrt_a * x0_guided) / sqrt_b
            else:
                guided_output = x0_guided

            trajectory = scheduler.step(
                guided_output, t, trajectory,
                **kwargs
            ).prev_sample

        return trajectory, all_timestep_attention_maps

    def _conditional_sample_flow_rtc(
        self,
        cond: torch.Tensor,
        prev_action_chunk_norm: torch.Tensor,
        *,
        rtc_mode: str = "inpaint",
        rtc_delay_steps: int = 0,
        rtc_overlap_steps: int = 4,
        rtc_prefix_offset: int = 0,
        rtc_guidance_weight: float = 1.0,
        rtc_max_guidance_weight: float = 5.0,
        gen_attn_map: bool = False,
        initial_noise: torch.Tensor = None,
    ):
        """PASSAGE Rectified Flow Matching + VLA Real-Time Chunking (RTC) guided ODE integration."""
        B = cond.shape[0]
        target_prev = prev_action_chunk_norm.to(device=self.device, dtype=self.dtype)
        assert target_prev.shape == (B, self.action_horizon, self.action_dim)

        contact_idx = 35 if self.action_dim == 36 else None
        W = self.build_rtc_mask(
            horizon=self.action_horizon,
            action_dim=self.action_dim,
            delay_steps=rtc_delay_steps,
            overlap_steps=rtc_overlap_steps,
            prefix_offset=rtc_prefix_offset,
            device=self.device,
            dtype=self.dtype,
            contact_dim=contact_idx,
        )
        if initial_noise is not None:
            trajectory = initial_noise.to(device=self.device, dtype=self.dtype).clone()
        else:
            trajectory = torch.randn(
                size=(B, self.action_horizon, self.action_dim),
                dtype=self.dtype,
                device=self.device,
            )

        K = max(1, int(self.num_inference_steps))
        dt = 1.0 / float(K)
        gamma_cfg = float(rtc_guidance_weight)
        max_beta = float(rtc_max_guidance_weight)
        clip_sample = bool(getattr(self.noise_scheduler.config, "clip_sample", True))
        clip_r = float(getattr(self.noise_scheduler.config, "clip_sample_range", 1.0))

        all_timestep_attention_maps = {}
        for k in range(K):
            t_val = float(k) / float(K)
            rem = max(1e-4, 1.0 - t_val)
            t_scaled = torch.full((B,), t_val * self.flow_time_scale, dtype=torch.float32, device=self.device)

            if rtc_mode == "vjp":
                with torch.enable_grad():
                    x_in = trajectory.detach().requires_grad_(True)
                    v_pred, attention_maps = self.model(
                        x_in, t_scaled, cond.detach(), training=False, gen_attn_map=gen_attn_map
                    )
                    x1_hat = x_in + rem * v_pred
                    if clip_sample:
                        x1_hat = x1_hat.clamp(-clip_r, clip_r)
                    err = (target_prev - x1_hat) * W
                    grad_x = torch.autograd.grad(
                        outputs=x1_hat,
                        inputs=x_in,
                        grad_outputs=err.detach(),
                        retain_graph=False,
                        create_graph=False,
                    )[0]
                eta = min(max_beta, gamma_cfg * (t_val / max(rem, 0.05) + 0.5))
                x1_guided = x1_hat.detach() + (eta * grad_x.detach()).clamp(-0.5, 0.5)
                if rtc_delay_steps > 0:
                    hard_w = (W >= 0.999).to(dtype=self.dtype)
                    x1_guided = x1_guided + hard_w * (target_prev - x1_guided)
                if clip_sample:
                    x1_guided = x1_guided.clamp(-clip_r, clip_r)
            else:
                v_pred, attention_maps = self.model(
                    trajectory, t_scaled, cond, training=False, gen_attn_map=gen_attn_map
                )
                x1_hat = trajectory + rem * v_pred
                if clip_sample:
                    x1_hat = x1_hat.clamp(-clip_r, clip_r)
                gamma_eff = min(1.0, max(0.0, gamma_cfg))
                x1_guided = x1_hat + gamma_eff * W * (target_prev - x1_hat)
                if clip_sample:
                    x1_guided = x1_guided.clamp(-clip_r, clip_r)

            if gen_attn_map:
                all_timestep_attention_maps[k] = attention_maps

            v_guided = (x1_guided - trajectory) / rem
            trajectory = trajectory + dt * v_guided

        if clip_sample:
            trajectory = trajectory.clamp(-clip_r, clip_r)
        return trajectory, all_timestep_attention_maps

    def _conditional_sample_flow(
        self,
        cond: torch.Tensor,
        gen_attn_map: bool = False,
        initial_noise: torch.Tensor = None,
    ):
        """Clean deterministic K-step Rectified Flow Matching Euler ODE sampling (`x0 ~ N(0,I) -> x1`)."""
        B = cond.shape[0]
        if initial_noise is not None:
            trajectory = initial_noise.to(device=self.device, dtype=self.dtype).clone()
        else:
            trajectory = torch.randn(
                size=(B, self.action_horizon, self.action_dim),
                dtype=self.dtype,
                device=self.device,
            )
        K = max(1, int(self.num_inference_steps))
        dt = 1.0 / float(K)
        clip_sample = bool(getattr(self.noise_scheduler.config, "clip_sample", True))
        clip_r = float(getattr(self.noise_scheduler.config, "clip_sample_range", 1.0))
        all_timestep_attention_maps = {}

        for k in range(K):
            t_val = float(k) / float(K)
            t_scaled = torch.full((B,), t_val * self.flow_time_scale, dtype=torch.float32, device=self.device)
            v_pred, attention_maps = self.model(
                trajectory,
                t_scaled,
                cond,
                training=False,
                gen_attn_map=gen_attn_map,
            )
            if gen_attn_map:
                all_timestep_attention_maps[k] = attention_maps
            trajectory = trajectory + dt * v_pred

        if clip_sample:
            trajectory = trajectory.clamp(-clip_r, clip_r)
        return trajectory, all_timestep_attention_maps

    # ========= inference  ============
    def conditional_sample(self, cond=None, gen_attn_map=True, **kwargs):
        if self.gen_mode == "flow_matching":
            return self._conditional_sample_flow(
                cond=cond,
                gen_attn_map=gen_attn_map,
                initial_noise=kwargs.get("initial_noise", None),
            )
        model = self.model
        scheduler = self.noise_scheduler
        B = cond.shape[0]

        trajectory = torch.randn(
            size=(B, self.action_horizon, self.action_dim), 
            dtype=self.dtype,
            device=self.device)
    
        # set step values (keep scheduler.timesteps on CPU for safe alphas_cumprod[t] indexing;
        # transfer once to GPU so model forward avoids 16 per-step CPU->GPU scalar copies)
        scheduler.set_timesteps(self.num_inference_steps)
        timesteps_cpu = scheduler.timesteps
        timesteps_gpu = timesteps_cpu.to(device=self.device, dtype=torch.long)
        
        # Store attention maps for all timesteps
        all_timestep_attention_maps = {}

        for step_idx, t in enumerate(timesteps_cpu):
            # 1. predict model output
            model_output, attention_maps = model(
                trajectory,
                timesteps_gpu[step_idx : step_idx + 1],
                cond,
                training=False,
                gen_attn_map=gen_attn_map,
            )
            if gen_attn_map:
                all_timestep_attention_maps[int(t)] = attention_maps

            # 2. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory,
                **kwargs
                ).prev_sample

        return trajectory, all_timestep_attention_maps

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        output_path: str = None,
        *,
        prev_action_chunk_norm: torch.Tensor = None,
        rtc_mode: str = "off",
        rtc_delay_steps: int = 0,
        rtc_overlap_steps: int = 4,
        rtc_prefix_offset: int = 0,
        rtc_guidance_weight: float = 1.0,
        rtc_max_guidance_weight: float = 5.0,
    ) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        action_pred: predicted action (supports optional VLA RTC guided denoising when `rtc_mode in ('inpaint','vjp')`)
        """
        assert 'past_action' not in obs_dict # not implemented yet
        # normalize input (depth_img is already normalized to [-0.5, +0.5])
        nobs = self._normalize_obs_preserving_depth(obs_dict)
        B = next(iter(nobs.values())).shape[0]
        
        # process input
        obs_tokens = self.obs_encoder(nobs, training=False)
        # (B, N, n_emb)
        
        # run sampling (standard unguided OR V2.0 RTC soft-masked prefix guidance)
        if prev_action_chunk_norm is not None and rtc_mode in ("inpaint", "vjp"):
            nsample, all_timestep_attention_maps = self.conditional_sample_rtc(
                cond=obs_tokens,
                prev_action_chunk_norm=prev_action_chunk_norm,
                rtc_mode=rtc_mode,
                rtc_delay_steps=rtc_delay_steps,
                rtc_overlap_steps=rtc_overlap_steps,
                rtc_prefix_offset=rtc_prefix_offset,
                rtc_guidance_weight=rtc_guidance_weight,
                rtc_max_guidance_weight=rtc_max_guidance_weight,
                gen_attn_map=True if output_path is not None else False,
                **self.kwargs,
            )
        else:
            nsample, all_timestep_attention_maps = self.conditional_sample(
                cond=obs_tokens,
                gen_attn_map=True if output_path is not None else False,
                **self.kwargs,
            )

        # unnormalize prediction
        assert nsample.shape == (B, self.action_horizon, self.action_dim)
        action_pred = self.normalizer['action'].unnormalize(nsample)

        if output_path is not None:
            # Convert tensors in obs_dict to numpy arrays
            obs_dict_numpy = {}
            for k, v in obs_dict.items():
                if k in ['rgbm', 'right_cam_img']:
                    obs_dict_numpy[k] = np.clip(v.detach().cpu().numpy() * 255, 0, 255).astype(np.uint8)
                else:
                    obs_dict_numpy[k] = v.detach().cpu().numpy()
                obs_dict_numpy[k] = obs_dict_numpy[k][:2]

            save_dict = {
                'attention_maps': all_timestep_attention_maps,
                'obs_dict': obs_dict_numpy
            }

            with open(output_path, 'wb') as f:
                pickle.dump(save_dict, f)

        return action_pred

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())
        try:
            dev = next(self.parameters()).device
            self.normalizer.to(dev)
        except StopIteration:
            pass

    def get_optimizer(
            self,
            lr: float,
            weight_decay: float,
            betas: Tuple[float, float],
        ) -> torch.optim.Optimizer:

        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")

        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        print(f"Fused AdamW available: {fused_available}")
        optimizer = torch.optim.AdamW(
            optim_groups, lr=lr, betas=betas, fused=fused_available
        )
        return optimizer

    def compute_loss(self, batch, training=True):
        # normalize input
        assert 'valid_mask' not in batch
        obs_in = batch['obs']
        if self.use_depth and 'depth_img' not in obs_in:
            assert 'geom' in batch, "Depth Generator requires either `obs['depth_img']` or `batch['geom']`!"
            obs_in = dict(obs_in)
            obs_in['depth_img'] = self._synthesize_depth_from_geom(batch['geom'], training=training)
        nobs = self._normalize_obs_preserving_depth(obs_in)
        if training and self.last_action_noise_std > 0.0 and 'last_action' in nobs:
            nobs = dict(nobs)
            nobs['last_action'] = nobs['last_action'] + torch.randn_like(nobs['last_action']) * self.last_action_noise_std
        # nobs = batch['obs']
        nactions = self.normalizer['action'].normalize(batch['action'])
        trajectory = nactions

        # process input
        obs_tokens = self.obs_encoder(nobs, training)
        # (B, N, n_emb)

        if self.gen_mode == "flow_matching":
            # PASSAGE Rectified Flow Matching (`x0 ~ N(0,I)`, `x1 = trajectory`, `x_t = (1-t)*x0 + t*x1`, `u = x1 - x0`)
            x0 = torch.randn_like(trajectory)
            t = torch.rand((trajectory.shape[0],), device=trajectory.device, dtype=trajectory.dtype)
            t_view = t.view(-1, 1, 1)
            x_t = (1.0 - t_view) * x0 + t_view * trajectory
            target_vel = trajectory - x0
            t_scaled = t * self.flow_time_scale

            pred_vel, _ = self.model(
                x_t,
                t_scaled,
                cond=obs_tokens,
                training=training,
                gen_attn_map=False,
            )
            loss = F.mse_loss(pred_vel, target_vel)

            # V2.0 M4 C1/C2 smoothness on reconstructed x1_hat = x_t + (1-t)*pred_vel weighted by t^2
            if (self.vel_loss_weight > 0.0 or self.acc_loss_weight > 0.0) and trajectory.shape[1] >= 3:
                pred_x1 = x_t + (1.0 - t_view) * pred_vel
                w_snr = (t_view ** 2).detach()
                c_dim = 35 if trajectory.shape[-1] == 36 else trajectory.shape[-1]
                d1_pred = pred_x1[:, 1:, :c_dim] - pred_x1[:, :-1, :c_dim]
                d1_gt = trajectory[:, 1:, :c_dim] - trajectory[:, :-1, :c_dim]
                if self.vel_loss_weight > 0.0:
                    loss = loss + self.vel_loss_weight * (w_snr * (d1_pred - d1_gt).pow(2)).mean()
                if self.acc_loss_weight > 0.0 and trajectory.shape[1] >= 3:
                    d2_pred = d1_pred[:, 1:, :] - d1_pred[:, :-1, :]
                    d2_gt = d1_gt[:, 1:, :] - d1_gt[:, :-1, :]
                    loss = loss + self.acc_loss_weight * (w_snr * (d2_pred - d2_gt).pow(2)).mean()
            return loss

        # Sample independent Gaussian noise matching the inference prior p(eps | c) = N(0, I)
        noise = torch.randn_like(trajectory)

        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, 
            (nactions.shape[0],), device=trajectory.device
        ).long()

        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise, timesteps)

        # Predict the noise residual
        pred, _ = self.model(
            noisy_trajectory,
            timesteps, 
            cond=obs_tokens,
            training=training,
            gen_attn_map=False
        )

        pred_type = self.noise_scheduler.config.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target)

        # V2.0 M4: C1/C2 intra-chunk velocity & acceleration smoothness loss on continuous channels `[:35]`
        # Weighted by SNR `alpha_bar_t` so x0 reconstruction stays numerically rock-solid across all timesteps!
        if (self.vel_loss_weight > 0.0 or self.acc_loss_weight > 0.0) and trajectory.shape[1] >= 3:
            alphas_bar = self.noise_scheduler.alphas_cumprod.to(device=trajectory.device, dtype=trajectory.dtype)
            alpha_t = alphas_bar[timesteps].view(-1, 1, 1)
            if pred_type == 'sample':
                pred_x0 = pred
                w_snr = torch.ones_like(alpha_t)
            else:
                beta_t = (1.0 - alpha_t).clamp_min(1e-8)
                pred_x0 = (noisy_trajectory - beta_t.sqrt() * pred) / alpha_t.clamp_min(1e-2).sqrt()
                w_snr = alpha_t.detach()
            c_dim = 35 if trajectory.shape[-1] == 36 else trajectory.shape[-1]
            d1_pred = pred_x0[:, 1:, :c_dim] - pred_x0[:, :-1, :c_dim]
            d1_gt = trajectory[:, 1:, :c_dim] - trajectory[:, :-1, :c_dim]
            if self.vel_loss_weight > 0.0:
                loss = loss + self.vel_loss_weight * (w_snr * (d1_pred - d1_gt).pow(2)).mean()
            if self.acc_loss_weight > 0.0 and trajectory.shape[1] >= 3:
                d2_pred = d1_pred[:, 1:, :] - d1_pred[:, :-1, :]
                d2_gt = d1_gt[:, 1:, :] - d1_gt[:, :-1, :]
                loss = loss + self.acc_loss_weight * (w_snr * (d2_pred - d2_gt).pow(2)).mean()

        return loss

    def forward(self, batch, training=True):
        return self.compute_loss(batch, training)
