"""Neural network modules for SuperMimic x SUGAR:
- `RunningMeanStd`: Differentiable observation/context normalizer
- `JointWorldModel`: Autoregressive human-object dynamics + auxiliary contact predictor
- `SuperMimicPolicy`: Unified Actor for Stage 1 Refiner (890-D) & Stage 2 Tracker (510-D)
- `SuperMimicCritic`: Multi-head ensemble value network for 32-step BPTT bootstrap
"""

from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Sequence
import torch
import torch.nn as nn
from torch import Tensor

_CUDA_BF16_SUPPORTED: bool = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def _autocast_ctx(x: Tensor):
    """Enable CUDA bfloat16 autocast inside MLP trunks while keeping FK/rotations in fp32."""
    if x.is_cuda and _CUDA_BF16_SUPPORTED:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def build_residual_mask(
    joint_names: Sequence[str] | None,
    action_dim: int = 29,
    legs_use_residual: bool = False,
) -> Tensor:
    """Build 29-D mask: legs (`hip/knee/ankle`) = 0.0 (free balance), waist/arms = 1.0 (ref-guided)."""
    if legs_use_residual or joint_names is None:
        return torch.ones(action_dim, dtype=torch.float32)
    assert len(joint_names) == action_dim, f"Expected {action_dim} joint names, got {len(joint_names)}"
    mask = [0.0 if any(tok in n for tok in ("hip_", "knee_", "ankle_")) else 1.0 for n in joint_names]
    return torch.tensor(mask, dtype=torch.float32)

from .hoi_task import (
    CONTACT_DIM,
    DELTA_DIM,
    PRIVILEGED_OBS_DIM,
    PROPRIO_STEP_DIM,
    RefFrame,
    SugarHOITask,
    TERM_FEAT_DIM,
    TRACKER_CMD_DIM,
    TRACKER_OBS_DIM,
    WM_STATE_FEAT_DIM,
    XI_DIM,
)
from .urdf_kinematics import FKResult


def infer_policy_goal_dim(obs_dim: int) -> int:
    """Infer goal/command prefix slice length for dual-stream `EncDecSuperMimicPolicy`."""
    if obs_dim == PRIVILEGED_OBS_DIM:
        return 656  # Exact 8-frame human+object future reference window prefix in 890-D PrivilegedCfg
    if obs_dim == TRACKER_OBS_DIM:
        return TRACKER_CMD_DIM  # Exact 36-D tracker command prefix in 510-D TrackerCfg
    return min(TRACKER_CMD_DIM, max(1, obs_dim // 2))


class RunningMeanStd(nn.Module):
    """Online running mean/variance normalizer (differentiable w.r.t. input `x`)."""

    def __init__(self, shape: int | Sequence[int], eps: float = 1e-5, clip: float = 10.0) -> None:
        super().__init__()
        if isinstance(shape, int):
            shape = (shape,)
        self.eps = eps
        self.clip = clip
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        flat = x.detach().reshape(-1, self.mean.shape[-1]).float()
        if flat.shape[0] < 2:
            return
        finite_rows = torch.isfinite(flat).all(dim=-1)
        if not bool(finite_rows.all()):
            flat = flat[finite_rows]
            if flat.shape[0] < 2:
                return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(flat.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * (batch_count / tot_count.float())
        m_a = self.var * self.count.float()
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta * delta) * (self.count.float() * batch_count / tot_count.float())
        new_var = (m2 / tot_count.float()).clamp_min(1e-6)

        self.mean.copy_(new_mean)
        self.var.copy_(new_var)
        self.count.copy_(tot_count)

    def forward(self, x: Tensor) -> Tensor:
        x_safe = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        std = torch.sqrt(self.var + self.eps)
        return ((x_safe - self.mean) / std).clamp(-self.clip, self.clip)


def _build_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int | None = None,
    out_gain: float = 1.0,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        lin = nn.Linear(prev, h)
        nn.init.orthogonal_(lin.weight, gain=1.414)
        nn.init.zeros_(lin.bias)
        layers.extend([lin, nn.LayerNorm(h), nn.SiLU()])
        prev = h
    if out_dim is not None:
        head = nn.Linear(prev, out_dim)
        nn.init.orthogonal_(head.weight, gain=out_gain)
        nn.init.zeros_(head.bias)
        layers.append(head)
    return nn.Sequential(*layers)


class JointWorldModel(nn.Module):
    """Differentiable semi-implicit Euler world model with zero-init residual, `nom_rms` & learned `term_head`."""

    def __init__(
        self,
        state_feat_dim: int = WM_STATE_FEAT_DIM,
        action_dim: int = 29,
        xi_dim: int = XI_DIM,
        delta_dim: int = DELTA_DIM,
        contact_dim: int = CONTACT_DIM,
        term_feat_dim: int = TERM_FEAT_DIM,
        hidden_dims: Sequence[int] = (1024, 1024, 1024),
        term_hidden_dims: Sequence[int] = (256, 128),
        include_prev_action: bool = True,
    ) -> None:
        super().__init__()
        self.state_feat_dim = state_feat_dim
        self.action_dim = action_dim
        self.xi_dim = xi_dim
        self.term_feat_dim = term_feat_dim
        self.hidden_dims = tuple(hidden_dims)
        self.term_hidden_dims = tuple(term_hidden_dims)
        self.include_prev_action = bool(include_prev_action)
        act_mult = 3 if self.include_prev_action else 2
        self.in_dim = state_feat_dim + action_dim * act_mult + xi_dim

        self.feat_rms = RunningMeanStd(state_feat_dim)
        self.xi_rms = RunningMeanStd(xi_dim)
        # `delta_rms` tracks output residual std `sigma_out` (zero-centered scaling preserves constant-velocity prior)
        self.delta_rms = RunningMeanStd(delta_dim, eps=1e-8)
        # `nom_rms` tracks nominal 1-step state change std `sigma_nom` for dimensionless state MSE loss
        self.nom_rms = RunningMeanStd(delta_dim, eps=1e-8)
        self.register_buffer("normalizers_frozen_buf", torch.tensor(False, dtype=torch.bool))
        self.normalizers_frozen: bool = False

        self.trunk = _build_mlp(self.in_dim, hidden_dims, out_dim=None)
        last_h = hidden_dims[-1]

        # Zero-initialized residual head: initial output == 0 -> exact 1st-order constant-velocity kinematics
        self.delta_head = nn.Linear(last_h, delta_dim)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        self.contact_head = nn.Linear(last_h, contact_dim)
        nn.init.orthogonal_(self.contact_head.weight, gain=0.1)
        nn.init.zeros_(self.contact_head.bias)

        term_layers: list[nn.Module] = []
        t_prev = state_feat_dim + term_feat_dim
        for th in term_hidden_dims:
            t_lin = nn.Linear(t_prev, th)
            nn.init.orthogonal_(t_lin.weight, gain=1.414)
            nn.init.zeros_(t_lin.bias)
            term_layers.extend([t_lin, nn.ELU()])
            t_prev = th
        t_out = nn.Linear(t_prev, 1)
        nn.init.orthogonal_(t_out.weight, gain=0.01)
        nn.init.constant_(t_out.bias, math.log(0.01 / 0.99))
        term_layers.append(t_out)
        self.term_head = nn.Sequential(*term_layers)

        self._core_fn = self._core_forward

    def set_normalizers_frozen(self, frozen: bool = True) -> None:
        self.normalizers_frozen = bool(frozen)
        self.normalizers_frozen_buf.fill_(bool(frozen))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self.normalizers_frozen = bool(self.normalizers_frozen_buf.item())

    def out_std(self) -> Tensor:
        return torch.sqrt(self.delta_rms.var + 1e-8).clamp_min(1e-4)

    def nom_std(self) -> Tensor:
        return torch.sqrt(self.nom_rms.var + 1e-8).clamp_min(1e-3)

    @torch.no_grad()
    def update_normalizers(
        self,
        task: SugarHOITask,
        s_prev: Tensor,
        s_next: Tensor,
        xi: Tensor,
    ) -> None:
        """Update `feat_rms`, `xi_rms`, `delta_rms` (`sigma_out`) & `nom_rms` (`sigma_nom`) once per real step."""
        if self.normalizers_frozen or s_prev.shape[0] < 2:
            return
        s_feat = task.state_features(s_prev)
        true_delta = task.compute_state_delta(s_prev, s_next, dt=task.step_dt)
        nom_change = task.compute_state_error(s_next, s_prev)
        self.feat_rms.update(s_feat)
        self.xi_rms.update(xi)
        self.delta_rms.update(true_delta)
        self.nom_rms.update(nom_change)

    def _core_forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        with _autocast_ctx(x):
            h = self.trunk(x)
        h_fp32 = h.float()
        raw_delta = self.delta_head(h_fp32)
        c_logits = self.contact_head(h_fp32)
        return raw_delta, c_logits

    def enable_compile(self, **compile_kwargs) -> None:
        """Compile inner tensor MLP + dual heads without wrapping outer `nn.Module` state_dict keys."""
        if hasattr(torch, "compile"):
            self._core_fn = torch.compile(self._core_forward, **compile_kwargs)

    def forward_delta(
        self,
        state_feat: Tensor,
        raw_action: Tensor,
        pd_error: Tensor,
        xi: Tensor,
        update_rms: bool = False,
        prev_raw_action: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if update_rms and not self.normalizers_frozen:
            self.feat_rms.update(state_feat)
            self.xi_rms.update(xi)
        f_norm = self.feat_rms(state_feat)
        xi_norm = self.xi_rms(xi)
        a_clamped = raw_action.clamp(-10.0, 10.0)
        pd_clamped = pd_error.clamp(-5.0, 5.0)
        if self.include_prev_action:
            prev_a = a_clamped if prev_raw_action is None else prev_raw_action.clamp(-10.0, 10.0)
            x = torch.cat([f_norm, a_clamped, prev_a, pd_clamped, xi_norm], dim=-1)
        else:
            x = torch.cat([f_norm, a_clamped, pd_clamped, xi_norm], dim=-1)
        raw_delta, contact_logits = self._core_fn(x)
        delta = raw_delta * self.out_std()
        return delta, contact_logits

    def predict_termination_logit(
        self,
        task: SugarHOITask,
        s_next: Tensor,
        ref_cur: RefFrame,
        fk_next: FKResult | None = None,
        obj_rotmat_w: Tensor | None = None,
    ) -> Tensor:
        """Predict smooth termination logit `(B,)` from normalized post-step features + 9-D geometric errors."""
        if fk_next is None:
            fk_next = task.run_fk(s_next, with_quat=False, with_anchor_quat=False)
        feat_next = task.state_features(s_next, fk_res=fk_next, obj_rotmat_w=obj_rotmat_w)
        f_norm = self.feat_rms(feat_next)
        t_feat = task.compute_termination_features(s_next, ref_cur, fk_next=fk_next, obj_rotmat_w=obj_rotmat_w)
        x_term = torch.cat([f_norm, t_feat], dim=-1)
        with _autocast_ctx(x_term):
            logit = self.term_head(x_term).squeeze(-1)
        return logit.float()

    def step(
        self,
        task: SugarHOITask,
        s_flat: Tensor,
        raw_action: Tensor,
        xi: Tensor,
        fk_res: FKResult | None = None,
        obj_rotmat_w: Tensor | None = None,
        update_rms: bool = False,
        prev_raw_action: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Predict one 50Hz control step `(s_t, a_t, a_{t-1}, xi) -> (s_{t+1}, contact_logits)`."""
        state_feat = task.state_features(s_flat, fk_res=fk_res, obj_rotmat_w=obj_rotmat_w)
        q_cur = s_flat[..., 7:36]
        q_sp = task.raw_action_to_setpoint(raw_action, xi=xi)
        pd_err = q_sp - q_cur
        delta, contact_logits = self.forward_delta(
            state_feat, raw_action, pd_err, xi, update_rms=update_rms, prev_raw_action=prev_raw_action
        )
        s_next = task.apply_delta(s_flat, delta, dt=task.step_dt)
        return s_next, contact_logits


class SuperMimicPolicy(nn.Module):
    """Unified Actor network supporting both Stage 1 Refiner (890-D) and Stage 2 Tracker (510-D).

    Self-contained for standalone deployment in `play.py` / `Inference`:
    stores `obs_rms`, `default_joint_pos`, and `action_scale` inside its `state_dict`.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 29,
        hidden_dims: Sequence[int] = (512, 256, 128),
        default_joint_pos: Tensor | None = None,
        action_scale: Tensor | None = None,
        use_ref_residual: bool = True,
        joint_names: Sequence[str] | None = None,
        legs_use_residual: bool = False,
        init_std: float = 0.20,
        min_std: float = 0.02,
        max_std: float = 1.0,
        action_limit: float = 8.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dims = tuple(hidden_dims)
        self.use_ref_residual = use_ref_residual
        self.joint_names = list(joint_names) if joint_names is not None else None
        self.legs_use_residual = bool(legs_use_residual)
        self.min_std = min_std
        self.max_std = max_std
        self.action_limit = action_limit

        self.obs_rms = RunningMeanStd(obs_dim)
        self.backbone = _build_mlp(obs_dim, hidden_dims, out_dim=action_dim, out_gain=0.01)

        init_log_std = float(torch.tensor(init_std).log().item())
        self.log_std = nn.Parameter(torch.full((action_dim,), init_log_std, dtype=torch.float32))

        if default_joint_pos is None:
            default_joint_pos = torch.zeros(action_dim, dtype=torch.float32)
        if action_scale is None:
            action_scale = torch.ones(action_dim, dtype=torch.float32)
        self.register_buffer("default_joint_pos", default_joint_pos.clone().float())
        self.register_buffer("action_scale", action_scale.clone().float())
        self.register_buffer(
            "residual_mask",
            build_residual_mask(joint_names, action_dim=action_dim, legs_use_residual=legs_use_residual),
        )
        self._core_fn = self._core_forward

    def _core_forward(self, obs_n: Tensor) -> Tensor:
        with _autocast_ctx(obs_n):
            h = self.backbone[:-1](obs_n)
        residual = self.backbone[-1](h.float())
        return self.action_limit * torch.tanh(residual / self.action_limit)

    def enable_compile(self, **compile_kwargs) -> None:
        """Compile inner actor MLP without polluting outer `nn.Module` state_dict keys."""
        if hasattr(torch, "compile"):
            self._core_fn = torch.compile(self._core_forward, **compile_kwargs)

    def sync_actuator_buffers(self, default_joint_pos: Tensor, action_scale: Tensor) -> None:
        self.default_joint_pos.copy_(default_joint_pos.to(self.default_joint_pos.device))
        self.action_scale.copy_(action_scale.to(self.action_scale.device))

    def std(self) -> Tensor:
        return self.log_std.exp().clamp(self.min_std, self.max_std)

    @torch.no_grad()
    def update_obs_rms(self, obs_raw: Tensor) -> None:
        self.obs_rms.update(obs_raw)

    def forward_mean_and_residual(
        self, obs_raw: Tensor, update_rms: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Return `(policy_mean_action, bounded_network_residual)`."""
        if update_rms:
            self.obs_rms.update(obs_raw)
        obs_n = self.obs_rms(obs_raw)
        # Smooth bound on residual to keep exploration and BPTT well-conditioned
        residual = self._core_fn(obs_n)
        if self.use_ref_residual:
            # In both PrivilegedCfg and TrackerCfg/Inference, obs_raw[:, 0:29] is current ref_joint_pos!
            q_ref = obs_raw[..., 0 : self.action_dim]
            ref_bias = (q_ref - self.default_joint_pos) / self.action_scale.clamp_min(1e-6)
            return ref_bias * self.residual_mask + residual, residual
        return residual, residual

    def forward_mean(self, obs_raw: Tensor, update_rms: bool = False) -> Tensor:
        return self.forward_mean_and_residual(obs_raw, update_rms=update_rms)[0]

    def act(
        self, obs_raw: Tensor, deterministic: bool = False, update_rms: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Return `(sampled_or_det_action, mean_action)` with reparameterized gradients."""
        mean = self.forward_mean(obs_raw, update_rms=update_rms)
        if deterministic:
            return mean, mean
        std = self.std()
        noise = torch.randn_like(mean)
        return mean + std * noise, mean

    @torch.no_grad()
    def act_inference(self, obs_raw: Tensor) -> Tensor:
        """Deterministic inference entry point compatible with RSL-RL `play.py` loop."""
        return self.forward_mean(obs_raw, update_rms=False)


class EncDecSuperMimicPolicy(nn.Module):
    """Paper-scale Dual-Stream Actor (`MotionEncoder` -> `32-D tanh latent` + `Decoder` -> linear head).

    Splits flat `obs_raw` cleanly into `[goal_prefix || proprio_history_state_suffix]`:
    - Stage 1 Refiner (`890-D`): `goal_dim = 656` (8-frame future reference window), `state_dim = 234`
    - Stage 3 Tracker (`510-D`): `goal_dim = 36` (current tracker command), `state_dim = 474`

    Exposes the exact same inference & training API as `SuperMimicPolicy` (`act_inference`, `act`,
    `forward_mean`, `forward_mean_and_residual`, `update_obs_rms`) so all Sim2Sim / IsaacLab runners
    and ONNX exporters work transparently without interface changes.
    """

    policy_arch: str = "enc_dec"

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 29,
        goal_dim: int | None = None,
        latent_dim: int = 32,
        enc_hidden_dims: Sequence[int] = (2048, 1024, 512, 256),
        dec_hidden_dims: Sequence[int] = (2048, 1024, 512, 256),
        default_joint_pos: Tensor | None = None,
        action_scale: Tensor | None = None,
        use_ref_residual: bool = False,
        joint_names: Sequence[str] | None = None,
        legs_use_residual: bool = False,
        init_std: float = 0.20,
        min_std: float = 0.02,
        max_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.goal_dim = int(goal_dim) if goal_dim is not None else infer_policy_goal_dim(self.obs_dim)
        if not (0 < self.goal_dim < self.obs_dim):
            raise ValueError(f"Invalid goal_dim={self.goal_dim} for obs_dim={self.obs_dim}")
        self.state_dim = self.obs_dim - self.goal_dim
        self.latent_dim = int(latent_dim)
        self.enc_hidden_dims = tuple(int(h) for h in enc_hidden_dims)
        self.dec_hidden_dims = tuple(int(h) for h in dec_hidden_dims)
        self.hidden_dims = self.dec_hidden_dims  # Alias for metadata inspection compatibility
        self.use_ref_residual = bool(use_ref_residual)
        self.joint_names = list(joint_names) if joint_names is not None else None
        self.legs_use_residual = bool(legs_use_residual)
        self.min_std = float(min_std)
        self.max_std = float(max_std)

        self.goal_rms = RunningMeanStd(self.goal_dim)
        self.state_rms = RunningMeanStd(self.state_dim)

        self.encoder = _build_mlp(self.goal_dim, self.enc_hidden_dims, out_dim=self.latent_dim, out_gain=1.0)
        self.decoder = _build_mlp(
            self.latent_dim + self.state_dim, self.dec_hidden_dims, out_dim=self.action_dim, out_gain=0.01
        )
        # Small-scale linear output head (no tanh saturation clamp) matching SuperMimic paper & smtrack-carry
        last_lin = self.decoder[-1]
        assert isinstance(last_lin, nn.Linear)
        with torch.no_grad():
            last_lin.bias.mul_(0.01)

        init_log_std = float(torch.tensor(init_std).log().item())
        self.log_std = nn.Parameter(torch.full((action_dim,), init_log_std, dtype=torch.float32))

        if default_joint_pos is None:
            default_joint_pos = torch.zeros(action_dim, dtype=torch.float32)
        if action_scale is None:
            action_scale = torch.ones(action_dim, dtype=torch.float32)
        self.register_buffer("default_joint_pos", default_joint_pos.clone().float())
        self.register_buffer("action_scale", action_scale.clone().float())
        self.register_buffer(
            "residual_mask",
            build_residual_mask(joint_names, action_dim=action_dim, legs_use_residual=legs_use_residual),
        )
        self._core_fn = self._core_forward

    def _decode_normalized(self, z: Tensor, state_n: Tensor) -> Tensor:
        dec_in = torch.cat([z, state_n], dim=-1)
        with _autocast_ctx(dec_in):
            h = self.decoder[:-1](dec_in)
        return self.decoder[-1](h.float())

    def _core_forward(self, goal_n: Tensor, state_n: Tensor) -> Tensor:
        with _autocast_ctx(goal_n):
            z = torch.tanh(self.encoder(goal_n))
        return self._decode_normalized(z.float(), state_n)

    def enable_compile(self, **compile_kwargs) -> None:
        if hasattr(torch, "compile"):
            self._core_fn = torch.compile(self._core_forward, **compile_kwargs)

    def sync_actuator_buffers(self, default_joint_pos: Tensor, action_scale: Tensor) -> None:
        self.default_joint_pos.copy_(default_joint_pos.to(self.default_joint_pos.device))
        self.action_scale.copy_(action_scale.to(self.action_scale.device))

    def std(self) -> Tensor:
        return self.log_std.exp().clamp(self.min_std, self.max_std)

    @torch.no_grad()
    def update_obs_rms(self, obs_raw: Tensor) -> None:
        self.goal_rms.update(obs_raw[..., : self.goal_dim])
        self.state_rms.update(obs_raw[..., self.goal_dim :])

    def encode_goal(self, goal_or_obs_raw: Tensor) -> Tensor:
        """Encode goal prefix `(..., goal_dim)` or full obs `(..., obs_dim)` into `32-D` tanh latent `z`."""
        goal_raw = (
            goal_or_obs_raw[..., : self.goal_dim]
            if goal_or_obs_raw.shape[-1] > self.goal_dim
            else goal_or_obs_raw
        )
        goal_n = self.goal_rms(goal_raw)
        with _autocast_ctx(goal_n):
            return torch.tanh(self.encoder(goal_n)).float()

    def forward_from_latent(
        self, z: Tensor, state_raw: Tensor, q_ref: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Decode pre-encoded motion latent `z` + current `state_raw` without re-running `MotionEncoder`."""
        state_n = self.state_rms(state_raw)
        raw_out = self._decode_normalized(z, state_n)
        if self.use_ref_residual and q_ref is not None:
            ref_bias = (q_ref - self.default_joint_pos) / self.action_scale.clamp_min(1e-6)
            return ref_bias * self.residual_mask + raw_out, raw_out
        return raw_out, raw_out

    def forward_mean_and_residual(
        self, obs_raw: Tensor, update_rms: bool = False
    ) -> tuple[Tensor, Tensor]:
        if update_rms:
            self.update_obs_rms(obs_raw)
        goal_n = self.goal_rms(obs_raw[..., : self.goal_dim])
        state_n = self.state_rms(obs_raw[..., self.goal_dim :])
        raw_out = self._core_fn(goal_n, state_n)
        if self.use_ref_residual:
            q_ref = obs_raw[..., 0 : self.action_dim]
            ref_bias = (q_ref - self.default_joint_pos) / self.action_scale.clamp_min(1e-6)
            return ref_bias * self.residual_mask + raw_out, raw_out
        return raw_out, raw_out

    def forward_mean(self, obs_raw: Tensor, update_rms: bool = False) -> Tensor:
        return self.forward_mean_and_residual(obs_raw, update_rms=update_rms)[0]

    def act(
        self, obs_raw: Tensor, deterministic: bool = False, update_rms: bool = False
    ) -> tuple[Tensor, Tensor]:
        mean = self.forward_mean(obs_raw, update_rms=update_rms)
        if deterministic:
            return mean, mean
        std = self.std()
        noise = torch.randn_like(mean)
        return mean + std * noise, mean

    @torch.no_grad()
    def act_inference(self, obs_raw: Tensor) -> Tensor:
        return self.forward_mean(obs_raw, update_rms=False)


class DepthGoalEncoder(nn.Module):
    """Strided CNN (`(C, 58, 87)` depth stack -> `128-D`) + MLP (`[128 || cmd_36 || proprio_hist]` -> `32-D` tanh latent)."""

    def __init__(
        self,
        cmd_dim: int = TRACKER_CMD_DIM,
        proprio_dim: int = 10 * PROPRIO_STEP_DIM,
        depth_shape: tuple[int, int] = (58, 87),
        depth_in_channels: int = 1,
        depth_feat_dim: int = 128,
        hidden_dims: Sequence[int] = (1024, 512, 256),
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.cmd_dim = int(cmd_dim)
        self.proprio_dim = int(proprio_dim)
        self.depth_shape = (int(depth_shape[0]), int(depth_shape[1]))
        self.depth_in_channels = max(1, int(depth_in_channels))
        self.depth_feat_dim = int(depth_feat_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.latent_dim = int(latent_dim)

        self.cnn = nn.Sequential(
            nn.Conv2d(self.depth_in_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(1),
        )
        with torch.no_grad():
            dummy = torch.zeros((1, self.depth_in_channels, self.depth_shape[0], self.depth_shape[1]))
            flat_dim = int(self.cnn(dummy).shape[-1])
        proj_lin = nn.Linear(flat_dim, self.depth_feat_dim)
        nn.init.orthogonal_(proj_lin.weight, gain=1.414)
        nn.init.zeros_(proj_lin.bias)
        self.depth_proj = nn.Sequential(proj_lin, nn.LayerNorm(self.depth_feat_dim), nn.SiLU())

        self.mlp = _build_mlp(
            self.depth_feat_dim + self.cmd_dim + self.proprio_dim,
            self.hidden_dims,
            out_dim=self.latent_dim,
            out_gain=1.0,
        )

    def embed_depth(self, depth_img: Tensor) -> Tensor:
        """Encode `(B, C, H, W)` normalized depth stack into `(B, depth_feat_dim)`."""
        if depth_img.ndim == 3:
            depth_img = depth_img.unsqueeze(1)
        if not torch.jit.is_tracing() and self.depth_in_channels > 1 and depth_img.shape[1] == 1:
            depth_img = depth_img.expand(-1, self.depth_in_channels, -1, -1)
        with _autocast_ctx(depth_img):
            h = self.cnn(depth_img)
            emb = self.depth_proj(h)
        return emb.float()

    def head(self, depth_emb: Tensor, cmd_n: Tensor, proprio_n: Tensor) -> Tensor:
        """Fuse depth embedding + normalized command + normalized proprio history into `32-D` tanh latent."""
        x = torch.cat([depth_emb, cmd_n, proprio_n], dim=-1)
        with _autocast_ctx(x):
            z = torch.tanh(self.mlp(x))
        return z.float()

    def forward(self, depth_img: Tensor, cmd_n: Tensor, proprio_n: Tensor) -> Tensor:
        return self.head(self.embed_depth(depth_img), cmd_n, proprio_n)


class MultiEncoderDepthPolicy(nn.Module):
    """SuperVisualMimic-style All-in-One Policy (`AnchorEncoder` + `DepthGoalEncoder` -> `SharedDecoder`).

    Merges Stage 1 Refiner (`anchor_encoder` reading 890-D privileged state/future) and Stage 3
    End-to-End Depth Tracker (`depth_encoder` reading `58x87` depth + 36-D cmd + L-step pure proprio)
    onto a single shared motor `shared_decoder([z(32) || pure_proprio_hist(L*93)] -> 29-D action)`.
    """

    policy_arch: str = "multi_enc_depth"

    def __init__(
        self,
        priv_obs_dim: int = PRIVILEGED_OBS_DIM,
        cmd_dim: int = TRACKER_CMD_DIM,
        history_len: int = 10,
        action_dim: int = 29,
        depth_shape: tuple[int, int] = (58, 87),
        depth_in_channels: int = 1,
        depth_stack_stride: int = 4,
        depth_feat_dim: int = 128,
        latent_dim: int = 32,
        anchor_hidden_dims: Sequence[int] = (2048, 1024, 512, 256),
        depth_hidden_dims: Sequence[int] = (1024, 512, 256),
        dec_hidden_dims: Sequence[int] = (2048, 1024, 512, 256),
        default_joint_pos: Tensor | None = None,
        action_scale: Tensor | None = None,
        use_ref_residual: bool = False,
        joint_names: Sequence[str] | None = None,
        legs_use_residual: bool = False,
        init_std: float = 0.20,
        min_std: float = 0.02,
        max_std: float = 1.0,
        use_aux_load_head: bool = False,
        aux_load_dim: int = 4,
    ) -> None:
        super().__init__()
        self.priv_obs_dim = int(priv_obs_dim)
        self.obs_dim = self.priv_obs_dim
        self.cmd_dim = int(cmd_dim)
        self.history_len = max(1, int(history_len))
        self.proprio_dim = self.history_len * PROPRIO_STEP_DIM
        self.action_dim = int(action_dim)
        self.depth_shape = (int(depth_shape[0]), int(depth_shape[1]))
        self.depth_in_channels = max(1, int(depth_in_channels))
        self.depth_stack_stride = max(1, int(depth_stack_stride))
        self.depth_feat_dim = int(depth_feat_dim)
        self.latent_dim = int(latent_dim)
        self.anchor_hidden_dims = tuple(int(h) for h in anchor_hidden_dims)
        self.depth_hidden_dims = tuple(int(h) for h in depth_hidden_dims)
        self.dec_hidden_dims = tuple(int(h) for h in dec_hidden_dims)
        self.hidden_dims = self.dec_hidden_dims
        self.use_ref_residual = bool(use_ref_residual)
        self.joint_names = list(joint_names) if joint_names is not None else None
        self.legs_use_residual = bool(legs_use_residual)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.use_aux_load_head = bool(use_aux_load_head)
        self.aux_load_dim = max(1, int(aux_load_dim))

        self.priv_rms = RunningMeanStd(self.priv_obs_dim)
        self.cmd_rms = RunningMeanStd(self.cmd_dim)
        self.proprio_rms = RunningMeanStd(self.proprio_dim)

        self.anchor_encoder = _build_mlp(
            self.priv_obs_dim, self.anchor_hidden_dims, out_dim=self.latent_dim, out_gain=1.0
        )
        self.depth_encoder = DepthGoalEncoder(
            cmd_dim=self.cmd_dim,
            proprio_dim=self.proprio_dim,
            depth_shape=self.depth_shape,
            depth_in_channels=self.depth_in_channels,
            depth_feat_dim=self.depth_feat_dim,
            hidden_dims=self.depth_hidden_dims,
            latent_dim=self.latent_dim,
        )
        self.shared_decoder = _build_mlp(
            self.latent_dim + self.proprio_dim,
            self.dec_hidden_dims,
            out_dim=self.action_dim,
            out_gain=0.01,
        )
        # Optional V2.2 training-only load-mass & CoM prediction head (automatically dropped at deployment export)
        self.aux_load_head: nn.Sequential | None = (
            _build_mlp(self.latent_dim, (128, 64), out_dim=self.aux_load_dim, out_gain=0.1)
            if self.use_aux_load_head
            else None
        )
        last_lin = self.shared_decoder[-1]
        assert isinstance(last_lin, nn.Linear)
        with torch.no_grad():
            last_lin.bias.mul_(0.01)

        init_log_std = float(torch.tensor(init_std).log().item())
        self.log_std = nn.Parameter(torch.full((self.action_dim,), init_log_std, dtype=torch.float32))

        if default_joint_pos is None:
            default_joint_pos = torch.zeros(self.action_dim, dtype=torch.float32)
        if action_scale is None:
            action_scale = torch.ones(self.action_dim, dtype=torch.float32)
        self.register_buffer("default_joint_pos", default_joint_pos.clone().float())
        self.register_buffer("action_scale", action_scale.clone().float())
        self.register_buffer(
            "residual_mask",
            build_residual_mask(joint_names, action_dim=self.action_dim, legs_use_residual=legs_use_residual),
        )

    def sync_actuator_buffers(self, default_joint_pos: Tensor, action_scale: Tensor) -> None:
        self.default_joint_pos.copy_(default_joint_pos.to(self.default_joint_pos.device))
        self.action_scale.copy_(action_scale.to(self.action_scale.device))

    def std(self) -> Tensor:
        return self.log_std.exp().clamp(self.min_std, self.max_std)

    @torch.no_grad()
    def update_unified_rms(
        self,
        obs_priv: Tensor | None = None,
        cmd_36: Tensor | None = None,
        proprio_hist: Tensor | None = None,
    ) -> None:
        if obs_priv is not None and obs_priv.shape[0] >= 2:
            self.priv_rms.update(obs_priv)
        if cmd_36 is not None and cmd_36.shape[0] >= 2:
            self.cmd_rms.update(cmd_36)
        if proprio_hist is not None and proprio_hist.shape[0] >= 2:
            self.proprio_rms.update(proprio_hist)

    def encode_anchor(self, obs_priv: Tensor) -> Tensor:
        priv_n = self.priv_rms(obs_priv)
        with _autocast_ctx(priv_n):
            z = torch.tanh(self.anchor_encoder(priv_n))
        return z.float()

    def encode_depth(self, depth_img: Tensor, cmd_36: Tensor, proprio_hist: Tensor) -> Tensor:
        cmd_n = self.cmd_rms(cmd_36)
        prop_n = self.proprio_rms(proprio_hist)
        return self.depth_encoder(depth_img, cmd_n, prop_n)

    def decode(self, z: Tensor, proprio_hist: Tensor, q_ref: Tensor | None = None) -> tuple[Tensor, Tensor]:
        prop_n = self.proprio_rms(proprio_hist)
        dec_in = torch.cat([z, prop_n], dim=-1)
        with _autocast_ctx(dec_in):
            h = self.shared_decoder[:-1](dec_in)
        raw_out = self.shared_decoder[-1](h.float())
        if self.use_ref_residual and q_ref is not None:
            ref_bias = (q_ref - self.default_joint_pos) / self.action_scale.clamp_min(1e-6)
            return ref_bias * self.residual_mask + raw_out, raw_out
        return raw_out, raw_out

    def forward_anchor(
        self, obs_priv: Tensor, proprio_hist: Tensor, q_ref: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        z_a = self.encode_anchor(obs_priv)
        a_mean, raw_out = self.decode(z_a, proprio_hist, q_ref=q_ref)
        return a_mean, raw_out, z_a

    def forward_depth(
        self, depth_img: Tensor, cmd_36: Tensor, proprio_hist: Tensor, q_ref: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        z_d = self.encode_depth(depth_img, cmd_36, proprio_hist)
        a_mean, raw_out = self.decode(z_d, proprio_hist, q_ref=q_ref)
        return a_mean, raw_out, z_d

    def predict_aux_load(self, z: Tensor) -> Tensor:
        """Predict normalized box load `[log(mass/0.75), com_xyz/0.04]` from latent `z` (training-only)."""
        if self.aux_load_head is None:
            raise RuntimeError("`predict_aux_load` called when `use_aux_load_head=False`.")
        with _autocast_ctx(z):
            h = self.aux_load_head[:-1](z)
        return self.aux_load_head[-1](h.float())

    def forward_unified(
        self,
        obs_priv: Tensor,
        depth_img_d: Tensor | None,
        cmd_36_d: Tensor | None,
        proprio_hist: Tensor,
        anchor_count: int,
        *,
        q_ref: Tensor | None = None,
        compute_latent_bc: bool = True,
        return_depth_latent: bool = False,
    ) -> tuple[Tensor, ...]:
        """Run `[:anchor_count]` via `AnchorEncoder` and `[anchor_count:]` via `DepthGoalEncoder`
        through ONE batched `SharedDecoder`, plus detached-history Latent BC on the depth slice.
        """
        B = obs_priv.shape[0]
        a_n = max(0, min(B, int(anchor_count)))
        d_n = B - a_n
        latent_bc = torch.zeros(B, dtype=torch.float32, device=obs_priv.device)
        z_d_out: Tensor | None = None

        if d_n == 0:
            z = self.encode_anchor(obs_priv)
        elif a_n == 0:
            assert depth_img_d is not None and cmd_36_d is not None
            d_emb = self.depth_encoder.embed_depth(depth_img_d)
            cmd_n = self.cmd_rms(cmd_36_d)
            prop_n = self.proprio_rms(proprio_hist)
            z = self.depth_encoder.head(d_emb, cmd_n, prop_n)
            z_d_out = z
            if compute_latent_bc:
                with torch.no_grad():
                    z_tgt = self.encode_anchor(obs_priv.detach())
                z_bc = self.depth_encoder.head(d_emb, cmd_n, prop_n.detach())
                latent_bc = ((z_bc - z_tgt) ** 2).mean(dim=-1)
        else:
            assert depth_img_d is not None and cmd_36_d is not None
            z_a = self.encode_anchor(obs_priv[:a_n])
            d_emb = self.depth_encoder.embed_depth(depth_img_d)
            cmd_n_d = self.cmd_rms(cmd_36_d)
            prop_n_d = self.proprio_rms(proprio_hist[a_n:])
            z_d = self.depth_encoder.head(d_emb, cmd_n_d, prop_n_d)
            z_d_out = z_d
            z = torch.cat([z_a, z_d], dim=0)
            if compute_latent_bc:
                with torch.no_grad():
                    z_tgt = self.encode_anchor(obs_priv[a_n:].detach())
                z_d_bc = self.depth_encoder.head(d_emb, cmd_n_d, prop_n_d.detach())
                bc_d = ((z_d_bc - z_tgt) ** 2).mean(dim=-1)
                latent_bc = torch.cat([torch.zeros(a_n, dtype=torch.float32, device=obs_priv.device), bc_d], dim=0)

        a_mean, raw_out = self.decode(z, proprio_hist, q_ref=q_ref)
        if return_depth_latent:
            return a_mean, raw_out, latent_bc, z_d_out
        return a_mean, raw_out, latent_bc

    @torch.no_grad()
    def act_inference_depth(self, depth_img: Tensor, cmd_36: Tensor, proprio_hist: Tensor) -> Tensor:
        return self.forward_depth(depth_img, cmd_36, proprio_hist, q_ref=cmd_36[..., : self.action_dim])[0]

    def export_depth_tracker_state_dict(self) -> dict[str, Tensor]:
        """Extract standalone `StandaloneDepthTrackerPolicy` weights (drops `anchor_encoder` & `priv_rms`)."""
        keep_prefixes = (
            "cmd_rms.",
            "proprio_rms.",
            "depth_encoder.",
            "shared_decoder.",
            "log_std",
            "default_joint_pos",
            "action_scale",
            "residual_mask",
        )
        return {
            k: v.detach().clone()
            for k, v in self.state_dict().items()
            if k.startswith(keep_prefixes)
        }


class StandaloneDepthTrackerPolicy(nn.Module):
    """Deployment-only End-to-End Depth Tracker (`DepthGoalEncoder + SharedDecoder`, zero privileged inputs).

    Clean 3-tensor forward signature `(depth_58x87, cmd_36, proprio_hist) -> action_29` for ONNX/TensorRT.
    """

    policy_arch: str = "depth_tracker"

    def __init__(
        self,
        cmd_dim: int = TRACKER_CMD_DIM,
        history_len: int = 10,
        action_dim: int = 29,
        depth_shape: tuple[int, int] = (58, 87),
        depth_in_channels: int = 1,
        depth_stack_stride: int = 4,
        depth_feat_dim: int = 128,
        latent_dim: int = 32,
        depth_hidden_dims: Sequence[int] = (1024, 512, 256),
        dec_hidden_dims: Sequence[int] = (2048, 1024, 512, 256),
        default_joint_pos: Tensor | None = None,
        action_scale: Tensor | None = None,
        use_ref_residual: bool = False,
        joint_names: Sequence[str] | None = None,
        legs_use_residual: bool = False,
        init_std: float = 0.20,
    ) -> None:
        super().__init__()
        self.cmd_dim = int(cmd_dim)
        self.history_len = max(1, int(history_len))
        self.proprio_dim = self.history_len * PROPRIO_STEP_DIM
        self.obs_dim = self.cmd_dim + self.proprio_dim
        self.action_dim = int(action_dim)
        self.depth_shape = (int(depth_shape[0]), int(depth_shape[1]))
        self.depth_in_channels = max(1, int(depth_in_channels))
        self.depth_stack_stride = max(1, int(depth_stack_stride))
        self.depth_feat_dim = int(depth_feat_dim)
        self.latent_dim = int(latent_dim)
        self.depth_hidden_dims = tuple(int(h) for h in depth_hidden_dims)
        self.dec_hidden_dims = tuple(int(h) for h in dec_hidden_dims)
        self.hidden_dims = self.dec_hidden_dims
        self.use_ref_residual = bool(use_ref_residual)
        self.joint_names = list(joint_names) if joint_names is not None else None
        self.legs_use_residual = bool(legs_use_residual)

        self.cmd_rms = RunningMeanStd(self.cmd_dim)
        self.proprio_rms = RunningMeanStd(self.proprio_dim)
        self.depth_encoder = DepthGoalEncoder(
            cmd_dim=self.cmd_dim,
            proprio_dim=self.proprio_dim,
            depth_shape=self.depth_shape,
            depth_in_channels=self.depth_in_channels,
            depth_feat_dim=self.depth_feat_dim,
            hidden_dims=self.depth_hidden_dims,
            latent_dim=self.latent_dim,
        )
        self.shared_decoder = _build_mlp(
            self.latent_dim + self.proprio_dim,
            self.dec_hidden_dims,
            out_dim=self.action_dim,
            out_gain=0.01,
        )
        init_log_std = float(torch.tensor(init_std).log().item())
        self.log_std = nn.Parameter(torch.full((self.action_dim,), init_log_std, dtype=torch.float32))
        if default_joint_pos is None:
            default_joint_pos = torch.zeros(self.action_dim, dtype=torch.float32)
        if action_scale is None:
            action_scale = torch.ones(self.action_dim, dtype=torch.float32)
        self.register_buffer("default_joint_pos", default_joint_pos.clone().float())
        self.register_buffer("action_scale", action_scale.clone().float())
        self.register_buffer(
            "residual_mask",
            build_residual_mask(joint_names, action_dim=self.action_dim, legs_use_residual=legs_use_residual),
        )

    def forward(self, depth_img: Tensor, cmd_36: Tensor, proprio_hist: Tensor) -> Tensor:
        cmd_n = self.cmd_rms(cmd_36)
        prop_n = self.proprio_rms(proprio_hist)
        z = self.depth_encoder(depth_img, cmd_n, prop_n)
        dec_in = torch.cat([z, prop_n], dim=-1)
        with _autocast_ctx(dec_in):
            h = self.shared_decoder[:-1](dec_in)
        raw_out = self.shared_decoder[-1](h.float())
        if self.use_ref_residual:
            q_ref = cmd_36[..., : self.action_dim]
            ref_bias = (q_ref - self.default_joint_pos) / self.action_scale.clamp_min(1e-6)
            return ref_bias * self.residual_mask + raw_out
        return raw_out

    @torch.no_grad()
    def act_inference(self, depth_img: Tensor, cmd_36: Tensor, proprio_hist: Tensor) -> Tensor:
        return self.forward(depth_img, cmd_36, proprio_hist)


class SuperMimicCritic(nn.Module):
    """Ensemble Privileged Value Network for tail bootstrap in 32-step WM-BPTT."""

    def __init__(
        self,
        obs_dim: int = PRIVILEGED_OBS_DIM,
        hidden_dims: Sequence[int] = (512, 256, 128),
        num_heads: int = 2,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_heads = num_heads
        self.obs_rms = RunningMeanStd(obs_dim)
        self.heads = nn.ModuleList(
            [_build_mlp(obs_dim, hidden_dims, out_dim=1, out_gain=1.0) for _ in range(num_heads)]
        )
        self._core_fn = self._core_forward

    def _core_forward(self, obs_n: Tensor) -> Tensor:
        with _autocast_ctx(obs_n):
            preds = [head(obs_n).squeeze(-1).float() for head in self.heads]
        return torch.stack(preds, dim=0)

    def enable_compile(self, **compile_kwargs) -> None:
        """Compile ensemble value heads without polluting outer `nn.Module` state_dict keys."""
        if hasattr(torch, "compile"):
            self._core_fn = torch.compile(self._core_forward, **compile_kwargs)

    def forward_all(self, obs_raw: Tensor, update_rms: bool = False) -> Tensor:
        """Return all head predictions stacked as `(num_heads, B)`."""
        if update_rms:
            self.obs_rms.update(obs_raw)
        obs_n = self.obs_rms(obs_raw)
        return self._core_fn(obs_n)

    def forward(self, obs_raw: Tensor, update_rms: bool = False, pessimistic: bool = False) -> Tensor:
        """Return scalar value `(B,)`: mean across heads (or min when `pessimistic=True`)."""
        all_v = self.forward_all(obs_raw, update_rms=update_rms)
        if pessimistic and self.num_heads > 1:
            return all_v.min(dim=0).values
        return all_v.mean(dim=0)
