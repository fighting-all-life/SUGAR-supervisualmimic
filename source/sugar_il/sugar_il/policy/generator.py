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
        self.start_ckpt_path = start_ckpt_path
        self.kwargs = kwargs
        # Plain non-Module cache so GPU depth renderer never enters `state_dict()`
        self._depth_synth_cache: Dict[str, object] = {}

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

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
    
    # ========= inference  ============
    def conditional_sample(self, cond=None, gen_attn_map=True, **kwargs):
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

    def predict_action(self, obs_dict: Dict[str, torch.Tensor], output_path: str = None) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        action_pred: predicted action
        """
        assert 'past_action' not in obs_dict # not implemented yet
        # normalize input (depth_img is already normalized to [-0.5, +0.5])
        nobs = self._normalize_obs_preserving_depth(obs_dict)
        B = next(iter(nobs.values())).shape[0]
        
        # process input
        obs_tokens = self.obs_encoder(nobs, training=False)
        # (B, N, n_emb)
        
        # run sampling
        nsample, all_timestep_attention_maps = self.conditional_sample(
            cond=obs_tokens,
            gen_attn_map=True if output_path is not None else False,
            **self.kwargs)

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

        return loss

    def forward(self, batch, training=True):
        return self.compute_loss(batch, training)
