"""Unified SuperMimic Trainer for SUGAR Stage 1 (Refiner) and Stage 2 (Tracker).

Replaces:
- Stage 1 RSL-RL `OnPolicyRunner` (PPO) -> `SuperMimicTrainer` (stage="refiner")
- Stage 2 SUGAR `BCPPO` -> `SuperMimicTrainer` (stage="tracker" + annealed Refiner-Teacher BC in imagination)

Algorithm per iteration:
1. Collect `steps_per_env` (default 24) transitions in IsaacLab (mixed deterministic + exploratory envs),
   pushing transitions into GPU `HOIReplayBuffer` (preserving true `ep_id` while flagging reset/push breaks)
   and building GAE(gamma, lam) targets with exact current-step timeout value bootstrap.
2. Train `JointWorldModel` via `k=8`-step autoregressive rollout (local state Huber loss + contact BCE).
3. Train `SuperMimicCritic` ensemble on real simulator TD(lambda) targets (zero model value bias).
4. Train `SuperMimicPolicy` via `H=32`-step differentiable rollout through frozen `JointWorldModel`
   + analytical SUGAR human-object rewards (aligned with `ref[t_cur]`) + smooth soft terminations
   + value-clipped frozen `SuperMimicCritic` tail bootstrap (+ annealed Teacher BC in Tracker mode).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .depth_camera import (
    DepthNoiseCfg,
    DepthPoseRing,
    DynamicBoxDepthCamera,
    G1DepthCameraCfg,
    extract_g1_capsules_from_fk,
)
from .hoi_task import (
    HISTORY_LEN,
    PRIVILEGED_OBS_DIM,
    RefFrame,
    RefFutureWindow,
    TRACKER_OBS_DIM,
    TrackerHistoryState,
    WM_STATE_FEAT_SDF_DIM,
    XI_DELAY_DIM,
    XI_DIM,
    resolve_task_profile,
)
from .networks import (
    EncDecSuperMimicPolicy,
    JointWorldModel,
    MultiEncoderDepthPolicy,
    StandaloneDepthTrackerPolicy,
    SuperMimicCritic,
    SuperMimicPolicy,
)
from .replay import HOIReplayBuffer
from .rotations import quat_to_rotmat
from .urdf_kinematics import FKResult


@dataclass
class SuperMimicTrainCfg:
    """Hyperparameters for SuperMimic x SUGAR v3 training (PyTorch 2.7 compatible)."""

    stage: str = "auto"                              # "auto" | "refiner" | "tracker"
    steps_per_env: int = 24                          # Matches SUGAR num_steps_per_env=24 for 1:1 iteration parity
    replay_capacity: int = 256                       # Ring buffer length per env on GPU (256 * 2048 ~= 524k steps)
    collect_det_frac: float = 0.25                   # First 25% envs run deterministic actions (protects init_pool)

    # World model settings (4-substep 0.625 trapezoidal integration + zero-init residual + learned term_head)
    wm_hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    wm_seq_len: int = 8                              # Autoregressive unroll horizon k for world model training
    wm_updates_per_iter: int = 16
    wm_batch_size: int = 2048
    wm_lr: float = 1e-3
    wm_contact_loss_weight: float = 0.5
    wm_term_loss_weight: float = 1.0
    wm_obj_loss_weight: float = 1.5                  # Retained for legacy Huber loss helper compatibility
    wm_loss_guard: float = 5.0                       # Skip WM step if loss > guard * running_ema (<=0 disables)
    freeze_wm_norm_iters: int = 1000                 # Freeze WM running stats after N iterations (<=0 disables freeze)
    use_learned_termination: bool = True             # Legacy bool toggle (if False, forces `term_mode="analytic"`)
    term_mode: str = "hybrid"                        # "hybrid" (max(learned, analytic)) | "learned" | "analytic"
    init_wm_from_teacher: bool = True                # Warm-start Stage 3 Tracker WM from Stage 1 Refiner checkpoint
    wm_warmup_iters: int = 8                         # Fit WM & Critic (and pure BC if Tracker) before enabling BPTT

    # Policy BPTT & paper-scale dual-stream (`MotionEncoder + Decoder`) settings
    policy_arch: str = "enc_dec"                     # "enc_dec" (paper dual-stream) | "mlp" (legacy v2 single-trunk)
    actor_latent_dim: int = 32
    actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
    policy_hidden_dims: tuple[int, ...] = (512, 256, 128)  # Used when `policy_arch == "mlp"`
    use_ref_residual: bool = False                   # Unshackle policy from q_ref feed-forward residual by default
    legs_use_residual: bool = False                  # Keep leg balance completely free of reference joint bias
    init_noise_std: float = 0.20
    leg_explore_std_init: float = 0.12
    arm_explore_std_init: float = 0.30
    explore_std_scale: float = 1.0                   # Global multiplier (<1.0 for low-noise fine-tuning)
    explore_std_final_scale: float = 0.05            # Anneal collection noise low to avoid late noise-reliance
    imagination_horizon: int = 32                    # H=32 step differentiable imagination rollout
    imag_microbatches: int = 1                       # Split `policy_batch_size` into M microbatches for VRAM budget
    policy_updates_per_iter: int = 8
    policy_batch_size: int = 2048
    frontier_sample_frac: float = 0.40               # 40% imagination starts prioritize highest reached trajectory steps
    residual_rate_weight: float = 0.05               # Mild 1st-order action smoothness weight (reference-velocity exempt)
    residual_jerk_weight: float = 0.05               # Mild 2nd-order action jerk smoothness weight
    torso_sway_weight: float = 0.0                   # Extra local roll/pitch sway penalty in BPTT imagination
    stand_still_weight: float = 0.0                  # Anti-tiptoe foot-grounding & zero-vel stance penalty during static refs
    flat_feet_weight: float = 0.0                    # Stance foot sole roll/pitch alignment penalty against reference
    action_delay_prob: float = 0.0                   # Per-rollout prob of 1-step (20ms) causal action delay in Tracker BPTT
    action_delay2_prob: float = 0.0                  # Per-rollout prob of 2-step (40ms) causal action delay in Tracker BPTT
    delay_warmup_iters: int = 0                      # Linearly ramp causal delay probs over first N iters (0 = immediate)
    cmd_noise_scale: float = 1.0                     # Tracker 36-D command noise multiplier
    palm_slip_weight: float = 0.35                   # Tangential palm-on-box zero-slip penalty weight during contact
    # V2.0 Gait-Load Anti-Resonance (M2) & Symmetry / Wrist Protection (M3)
    load_acc_weight: float = 0.0                     # World-frame box linear acceleration penalty during contact
    load_jerk_weight: float = 0.0                    # World-frame box step-to-step acceleration delta (jerk*dt) penalty
    load_tilt_weight: float = 0.0                    # Tight box local roll/pitch angular velocity wobble damping
    load_vz_weight: float = 0.0                      # Box vertical velocity oscillation attenuation during carry
    palm_sym_weight: float = 0.0                     # Bilateral palm-sync & equal-height symmetry penalty
    wrist_sat_weight: float = 0.0                    # 4010 wrist pitch/yaw soft saturation guard (|a| > 6)
    upper_smooth_mult: float = 1.0                   # Upper-body+waist (17-DoF) rate/jerk multiplier during contact
    upper_posture_weight: float = 0.0                # V2.2 non-saturating Pseudo-Huber waist/shoulder/elbow + torso-tilt fidelity
    posture_huber_delta: float = 0.45                # V3.1 Plan-2 opt-in Pseudo-Huber knee (rad; default 0.45, tighten to 0.20)
    asym_backlean_scale: float = 1.0                 # V3.1 Plan-2 opt-in asymmetric backward-lean multiplier (default 1.0, fine-tune 2.5)
    asym_backlean_margin_rad: float = 0.069813       # V3.1 Plan-2 backward-lean deadzone in rad (default 4.0 deg)
    lower_posture_weight: float = 0.0                # V3.1 Plan-2 opt-in mild hip_pitch/knee fidelity (default 0.0, fine-tune 0.35)
    elbow_pos_weight: float = 0.0                    # V2.2 non-saturating torso-frame bilateral elbow_link 3D position fidelity
    leg_clearance_weight: float = 0.0                # V2.2 analytical 3x3 inter-leg capsule clearance barrier (thigh/shin/foot)
    leg_clearance_margin: float = 0.05               # V2.2 inter-leg surface clearance safety margin in meters (5 cm)
    leg_lat_corridor_weight: float = 0.0             # V2.3 pelvis-frame lateral no-cross corridor penalty (feet & knees)
    leg_lat_foot_margin: float = 0.14                # V2.3 min pelvis-Y foot separation (heel/ankle/toe) in meters (14 cm)
    leg_lat_knee_margin: float = 0.13                # V2.3 min pelvis-Y knee separation in meters (13 cm)
    leg_turn_boost: float = 0.0                      # V2.3 extra turning multiplier on leg barriers when |yaw_vel| > 0.15 rad/s
    leg_toe_in_weight: float = 0.0                   # V2.3 bilateral relative toe-in (pigeon-toe) convergence penalty weight
    imag_loco_noise_std: float = 0.0                 # V2.2 reparameterized BPTT leg-only execution noise std (0 on arms/wrists/waist)
    mirror_sym_weight: float = 0.0                   # Online BPTT XZ-plane left-right mirror equivariance weight
    mirror_sym_frac: float = 0.25                    # Fraction of depth batch evaluated for online mirror symmetry
    grav_bias_lim: float = 0.03                      # Episodic IMU projected-gravity tilt bias (+-0.03 ~ +-1.7 deg)
    cam_delay2_prob: float = 0.50                    # Per-rollout prob of 2-step (40ms) G1 onboard camera pose delay
    cam_delay3_prob: float = 0.35                    # Per-rollout prob of 3-step (60ms) G1 onboard camera pose delay
    cam_zoh_period: int = 2                          # G1 onboard camera refresh period in 50Hz steps (2 = 25Hz ZOH)
    cam_pos_bias_lim: float = 0.025                  # Episodic camera-to-torso extrinsic position bias (+-2.5 cm)
    cam_ori_bias_lim: float = 0.05                   # Episodic camera-to-torso extrinsic 6D orientation bias (~+-3 deg)
    cam_occlusion_prob: float = 0.25                 # Near-chest blindspot prob (<0.36m in contact) using palm-FK fallback
    optimizer: str = "muon"                          # "muon" (Newton-Schulz hidden 2D + AdamW) | "adamw"
    muon_wd: float = 0.10                            # Decoupled weight decay on orthogonalized hidden 2D matrices
    policy_ema_decay: float = 0.995                  # Polyak EMA weight averaging for eval/rollout/export (<=0 disables)
    policy_lr: float = 3e-4
    lr_min_scale: float = 0.15                       # Cosine LR decay floor multiplier
    bptt_grad_decay: float = 1.0                     # Full unattenuated gradient flow across H=32 semi-implicit Euler steps
    grad_value_clip: float = 0.10                    # Per-element safety clamp applied AFTER global grad-norm clip
    entropy_coef: float = 0.0
    value_clip_range: tuple[float, float] = (-25.0, 25.0)  # Safety bound against extreme critic spikes
    value_clip_raw: bool = True                      # Clip return targets while regressing unclipped Critic output

    # On-manifold imagination TD(lambda) Critic settings (SuperMimic Eq. 3)
    on_manifold_critic: bool = True                  # Train Critic on imagined lambda-returns matching Actor manifold
    critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_heads: int = 2
    critic_epochs: int = 2
    critic_minibatches: int = 4
    critic_lr: float = 5e-4
    critic_loss_guard: float = 5.0                   # Skip Critic step if loss > guard * running_ema (<=0 disables)
    gamma: float = 0.99
    lam: float = 0.95

    # Stage 3 Tracker Teacher-BC distillation settings (anneals completely to 0.0)
    bc_init_coef: float = 1.0
    bc_min_coef: float = 0.0
    bc_anneal_iters: int = 3500                      # Reaches bc_min_coef=0.0 at 70% of standard 5001-iter run

    # SuperVisualMimic-style Unified Single-Stage Depth (`stage="unified_depth"`, `policy_arch="multi_enc_depth"`)
    history_len: int = HISTORY_LEN                   # 5 for legacy Tracker, 10 (V2.1) or 16 (V2.2) for unified_depth
    use_box_sdf: bool = False                        # Append analytical 6-DoF box SDF (15 probes -> 183D, 18 -> 195D)
    box_sdf_probes: int = 15                         # 15 (V2.1 183D) or 18 (V2.2 195D: +pelvis anterior +L/R thighs)
    use_delay_xi: bool = False                       # Append explicit actuator delay level (+1D -> 38D) to WM xi
    depth_feat_dim: int = 128                        # CNN depth embedding dimension
    depth_hidden_dims: tuple[int, ...] = (1024, 512, 256)
    anchor_warmup_iters: int = 450                   # Initial 100% Anchor warmup before 50/50 Anchor+Depth mix
    anchor_mix_frac: float = 0.50                    # Fraction of envs using AnchorEncoder after warmup
    anchor_anneal_start_iter: int = 0                # V2.2 P0-1: iter to begin annealing anchor_frac (<=0 disables)
    anchor_anneal_end_iter: int = 2700               # V2.2 P0-1: iter reaching anchor_final_frac
    anchor_final_frac: float = 0.15                  # V2.2 P0-1: anchor_frac after main annealing stage
    anchor_tail_end_iter: int = 3000                 # V2.2 P0-1: final tail iter reaching anchor_tail_frac
    anchor_tail_frac: float = 0.05                   # V2.2 P0-1: final tail anchor_frac (<= anchor_final_frac)
    latent_bc_weight: float = 0.25                   # ||z_depth - sg(z_anchor)||^2 weight on depth slice
    depth_lag_min: int = 2                           # Minimum D435i transport lag in 50Hz steps (40ms)
    depth_lag_max: int = 3                           # Maximum D435i transport lag in 50Hz steps (60ms)
    depth_zoh_period: int = 2                        # Camera refresh cadence (2 = 25Hz ZOH)
    depth_stack_frames: int = 1                      # V2.2 P0-2: temporal depth frames stacked along channel dim (1 or 3)
    depth_stack_stride: int = 4                      # V2.2 P0-2: 50Hz control steps between stacked depth frames (4 = 0.08s)
    depth_mirror_cam_y: float = 0.0                  # V2.2 P0-3: D435i +Y mount offset (0.01753m) for parallax-exact L_sym
    mirror_sym_stride: int = 0                       # V2.2 P0-3: BPTT step stride for L_sym (0 = auto H//4 or H//8)
    aux_load_weight: float = 0.0                     # V2.2 P1-1: training-only aux load (mass+CoM) Smooth-L1 weight
    depth_bg_boxes: int = 3                          # Random clutter boxes in analytical depth camera
    depth_box_size_rand: float = 0.15                # +-15% target box size randomization in depth camera
    depth_noise_enabled: bool = True                 # Enable realistic D435i Sobel/hole/Gaussian noise
    depth_sees_robot: bool = True                    # Render G1 10-limb self-occlusion capsules in depth
    compile_depth_camera: bool = True                # Compile fused analytical ray-cast + noise kernels

    # Checkpointing, compilation & 2-GPU async Actor-Learner pipeline
    max_grad_norm: float = 1.0
    save_interval: int = 500
    enable_tensorboard: bool = True
    pipeline: bool = False                           # Overlap Actor+WM (cuda:0) with Policy BPTT+Critic (cuda:1)
    learner_device: str | None = None                # Defaults to 'cuda:1' when `pipeline=True`
    compile_models: bool = False                     # Optional torch.compile; False by default for IsaacSim safety
    compile_backend: str = "inductor"                # Backend passed to `torch.compile` when `compile_models=True`
    compile_mode: str = "default"                    # Inductor mode ('default' is safe with IsaacLab/PhysX)


def _has_triton() -> bool:
    try:
        import triton  # noqa: F401
        return True
    except ImportError:
        return False


def _build_adamw(
    params: Iterable[nn.Parameter], lr: float, weight_decay: float, device: torch.device
) -> torch.optim.AdamW:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _zeropower_via_newtonschulz5(G: Tensor, steps: int = 5) -> Tensor:
    """Quintic 5-step Newton-Schulz orthogonalization for 2D hidden matrices (zero extra dependencies)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    use_bf16 = G.is_cuda and torch.cuda.is_bf16_supported()
    X = G.bfloat16() if use_bf16 else G.float()
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.mT
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(dtype=G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid Muon (RMS-matched Newton-Schulz on internal 2D weights) + AdamW (input/output heads, 1D norms/biases)."""

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        adamw_params: list[nn.Parameter],
        *,
        lr: float,
        muon_wd: float = 0.10,
        adamw_wd: float = 1e-5,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        groups: list[dict[str, Any]] = []
        if muon_params:
            groups.append(
                {
                    "params": muon_params,
                    "kind": "muon",
                    "lr": lr,
                    "weight_decay": muon_wd,
                    "momentum": momentum,
                }
            )
        if adamw_params:
            groups.append(
                {
                    "params": adamw_params,
                    "kind": "adamw",
                    "lr": lr,
                    "weight_decay": adamw_wd,
                    "betas": betas,
                    "eps": eps,
                }
            )
        super().__init__(groups, dict(lr=lr))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group.get("kind") == "muon":
                beta = float(group["momentum"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p)
                    buf: Tensor = st["momentum_buffer"]
                    buf.lerp_(g, 1.0 - beta)
                    g_nest = g.lerp(buf, beta)
                    u = _zeropower_via_newtonschulz5(g_nest, steps=5)
                    # Match AdamW per-parameter update RMS (`0.2 * sqrt(max(fan_out, fan_in))`)
                    rms_scale = 0.2 * math.sqrt(float(max(p.size(0), p.size(1))))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    t_s = int(st["step"])
                    exp_avg: Tensor = st["exp_avg"]
                    exp_avg_sq: Tensor = st["exp_avg_sq"]
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg.lerp_(g, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - (beta1 ** t_s)
                    bc2 = 1.0 - (beta2 ** t_s)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-lr / bc1)
        return loss


def _build_optimizer(
    module: nn.Module,
    *,
    lr: float,
    adamw_wd: float,
    device: torch.device,
    opt_kind: str = "muon",
    muon_wd: float = 0.10,
) -> torch.optim.Optimizer:
    kind = str(opt_kind).lower()
    if kind != "muon":
        return _build_adamw(module.parameters(), lr=lr, weight_decay=adamw_wd, device=device)

    # Identify terminal linear output heads so only internal hidden 2D weight matrices use Muon
    excluded_ids: set[int] = set()
    for attr in ("delta_head", "contact_head", "term_head", "aux_load_head"):
        sub = getattr(module, attr, None)
        if isinstance(sub, nn.Module):
            for p in sub.parameters():
                excluded_ids.add(id(p))
    for seq_attr in ("backbone", "encoder", "decoder", "trunk", "anchor_encoder", "shared_decoder"):
        seq = getattr(module, seq_attr, None)
        if isinstance(seq, nn.Sequential) and len(seq) > 0:
            # Exclude first input projection (`seq[0]`) and final linear head if `seq[-1]` is `nn.Linear`
            for p in seq[0].parameters():
                excluded_ids.add(id(p))
            if isinstance(seq[-1], nn.Linear):
                for p in seq[-1].parameters():
                    excluded_ids.add(id(p))
    depth_enc = getattr(module, "depth_encoder", None)
    if depth_enc is not None:
        for sub_name in ("cnn", "depth_proj"):
            sub = getattr(depth_enc, sub_name, None)
            if isinstance(sub, nn.Module):
                for p in sub.parameters():
                    excluded_ids.add(id(p))
        d_mlp = getattr(depth_enc, "mlp", None)
        if isinstance(d_mlp, nn.Sequential) and len(d_mlp) > 0:
            for p in d_mlp[0].parameters():
                excluded_ids.add(id(p))
            if isinstance(d_mlp[-1], nn.Linear):
                for p in d_mlp[-1].parameters():
                    excluded_ids.add(id(p))

    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    for _, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and min(p.shape) >= 64 and id(p) not in excluded_ids:
            muon_params.append(p)
        else:
            adamw_params.append(p)

    if not muon_params:
        return _build_adamw(adamw_params, lr=lr, weight_decay=adamw_wd, device=device)
    return MuonAdamW(muon_params, adamw_params, lr=lr, muon_wd=muon_wd, adamw_wd=adamw_wd)


def _unwrap_compiled(module: nn.Module) -> nn.Module:
    """Return underlying `nn.Module` if wrapped by `torch.compile` (`OptimizedModule`)."""
    return getattr(module, "_orig_mod", module)


def _strip_compiled_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip `_orig_mod.` prefix from state_dict keys so compiled & eager checkpoints interoperate."""
    return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}


def _compat_policy_state_dict(
    state_dict: dict[str, Any], policy: nn.Module | None = None
) -> dict[str, Any]:
    """Normalize policy checkpoint keys while preserving or backfilling `residual_mask`."""
    sd = _strip_compiled_prefix(state_dict)
    if "residual_mask" not in sd and policy is not None and hasattr(policy, "residual_mask"):
        sd["residual_mask"] = policy.residual_mask.clone()
    return sd


def load_supermimic_policy(
    ckpt_path: str | Path, device: torch.device | str = "cuda"
) -> SuperMimicPolicy | EncDecSuperMimicPolicy | MultiEncoderDepthPolicy | StandaloneDepthTrackerPolicy:
    """Load a self-contained v2 (`SuperMimicPolicy`), v3 (`EncDecSuperMimicPolicy`),
    unified (`MultiEncoderDepthPolicy`), or standalone (`StandaloneDepthTrackerPolicy`) checkpoint.
    """
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "policy_state_dict" not in payload:
        raise ValueError(
            f"Checkpoint '{ckpt_path}' is not a SuperMimic checkpoint (missing 'policy_state_dict')."
        )
    clean_sd = _strip_compiled_prefix(payload["policy_state_dict"])
    if any(k.startswith("anchor_encoder.") for k in clean_sd):
        inferred_arch = "multi_enc_depth"
    elif any(k.startswith("depth_encoder.") for k in clean_sd):
        inferred_arch = "depth_tracker"
    elif any(k.startswith("encoder.") for k in clean_sd):
        inferred_arch = "enc_dec"
    else:
        inferred_arch = "mlp"
    arch = str(payload.get("policy_arch", inferred_arch)).lower()
    has_mask = any(k.endswith("residual_mask") for k in clean_sd)
    legs_res = bool(payload.get("legs_use_residual", not has_mask))

    inferred_depth_ch = (
        int(clean_sd["depth_encoder.cnn.0.weight"].shape[1])
        if "depth_encoder.cnn.0.weight" in clean_sd
        else 1
    )
    depth_in_ch = int(payload.get("depth_in_channels", inferred_depth_ch))
    depth_stride = int(payload.get("depth_stack_stride", 4))
    inferred_hist_len = (
        int(clean_sd["proprio_rms.mean"].shape[0]) // 93
        if "proprio_rms.mean" in clean_sd
        else 10
    )

    if arch == "multi_enc_depth":
        use_aux_load = bool(payload.get("use_aux_load_head", any(k.startswith("aux_load_head.") for k in clean_sd)))
        policy: nn.Module = MultiEncoderDepthPolicy(
            priv_obs_dim=int(payload.get("obs_dim", PRIVILEGED_OBS_DIM)),
            cmd_dim=int(payload.get("cmd_dim", 36)),
            history_len=int(payload.get("history_len", inferred_hist_len)),
            action_dim=int(payload.get("action_dim", 29)),
            depth_shape=tuple(payload.get("depth_shape", (58, 87))),
            depth_in_channels=depth_in_ch,
            depth_stack_stride=depth_stride,
            depth_feat_dim=int(payload.get("depth_feat_dim", 128)),
            latent_dim=int(payload.get("latent_dim", 32)),
            anchor_hidden_dims=tuple(payload.get("anchor_hidden_dims", (2048, 1024, 512, 256))),
            depth_hidden_dims=tuple(payload.get("depth_hidden_dims", (1024, 512, 256))),
            dec_hidden_dims=tuple(payload.get("dec_hidden_dims", payload.get("hidden_dims", (2048, 1024, 512, 256)))),
            use_ref_residual=bool(payload.get("use_ref_residual", False)),
            joint_names=payload.get("joint_names"),
            legs_use_residual=legs_res,
            use_aux_load_head=use_aux_load,
            aux_load_dim=int(payload.get("aux_load_dim", 4)),
        ).to(device)
    elif arch == "depth_tracker":
        policy = StandaloneDepthTrackerPolicy(
            cmd_dim=int(payload.get("cmd_dim", 36)),
            history_len=int(payload.get("history_len", inferred_hist_len)),
            action_dim=int(payload.get("action_dim", 29)),
            depth_shape=tuple(payload.get("depth_shape", (58, 87))),
            depth_in_channels=depth_in_ch,
            depth_stack_stride=depth_stride,
            depth_feat_dim=int(payload.get("depth_feat_dim", 128)),
            latent_dim=int(payload.get("latent_dim", 32)),
            depth_hidden_dims=tuple(payload.get("depth_hidden_dims", (1024, 512, 256))),
            dec_hidden_dims=tuple(payload.get("dec_hidden_dims", payload.get("hidden_dims", (2048, 1024, 512, 256)))),
            use_ref_residual=bool(payload.get("use_ref_residual", False)),
            joint_names=payload.get("joint_names"),
            legs_use_residual=legs_res,
        ).to(device)
    elif arch == "enc_dec":
        enc_dims = tuple(payload.get("enc_hidden_dims", payload.get("hidden_dims", (2048, 1024, 512, 256))))
        dec_dims = tuple(payload.get("dec_hidden_dims", payload.get("hidden_dims", (2048, 1024, 512, 256))))
        policy = EncDecSuperMimicPolicy(
            obs_dim=int(payload["obs_dim"]),
            action_dim=int(payload.get("action_dim", 29)),
            goal_dim=payload.get("goal_dim"),
            latent_dim=int(payload.get("latent_dim", 32)),
            enc_hidden_dims=enc_dims,
            dec_hidden_dims=dec_dims,
            use_ref_residual=bool(payload.get("use_ref_residual", False)),
            joint_names=payload.get("joint_names"),
            legs_use_residual=legs_res,
        ).to(device)
    else:
        policy = SuperMimicPolicy(
            obs_dim=int(payload["obs_dim"]),
            action_dim=int(payload.get("action_dim", 29)),
            hidden_dims=tuple(payload.get("hidden_dims", (512, 256, 128))),
            use_ref_residual=bool(payload.get("use_ref_residual", True)),
            joint_names=payload.get("joint_names"),
            legs_use_residual=legs_res,
        ).to(device)

    policy.load_state_dict(_compat_policy_state_dict(clean_sd, policy), strict=True)
    if "joint_names" in payload and payload["joint_names"] is not None:
        policy.joint_names = list(payload["joint_names"])
    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    return policy  # type: ignore[return-value]


def _freeze_params(module: nn.Module, freeze: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(not freeze)


class SuperMimicTrainer:
    """End-to-end Model-Based BPTT trainer for SUGAR Refiner and Tracker stages."""

    def __init__(
        self,
        bridge: Any,
        log_dir: str | Path,
        cfg: SuperMimicTrainCfg | None = None,
        teacher_ckpt: str | Path | None = None,
    ) -> None:
        self.bridge = bridge
        self.task = bridge.task
        self.fk = bridge.fk
        self.device = torch.device(bridge.device)
        self.num_envs = bridge.num_envs
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or SuperMimicTrainCfg()

        self.pipeline_active: bool = bool(self.cfg.pipeline)
        if self.pipeline_active:
            if self.cfg.learner_device is not None:
                ldev = torch.device(self.cfg.learner_device)
                if ldev.type == "cuda" and ldev.index is None:
                    ldev = torch.device("cuda", torch.cuda.current_device())
                self.learner_device = ldev
            else:
                n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
                if self.device.type != "cuda" or n_gpus < 2:
                    raise RuntimeError(
                        f"`--pipeline` requires at least 2 visible CUDA GPUs "
                        f"(e.g. `source /home/airsea/YXM/env.sh 2,3`), but got device={self.device}, "
                        f"torch.cuda.device_count()={n_gpus}."
                    )
                actor_idx = 0 if self.device.index is None else int(self.device.index)
                learner_idx = 1 if actor_idx == 0 else 0
                self.learner_device = torch.device(f"cuda:{learner_idx}")
        else:
            self.learner_device = self.device
        p_d1 = float(self.cfg.action_delay_prob)
        p_d2 = float(self.cfg.action_delay2_prob)
        if p_d1 < 0.0 or p_d2 < 0.0 or (p_d1 + p_d2) > 1.0 + 1e-6:
            raise ValueError(
                f"Invalid action delay probabilities: action_delay_prob={p_d1}, action_delay2_prob={p_d2} "
                "(must satisfy p1 >= 0, p2 >= 0, p1 + p2 <= 1.0)."
            )
        self.task.torso_sway_weight = float(self.cfg.torso_sway_weight)
        self.task.stand_still_weight = float(self.cfg.stand_still_weight)
        self.task.flat_feet_weight = float(self.cfg.flat_feet_weight)
        self.task.cmd_noise_scale = float(self.cfg.cmd_noise_scale)
        self.task.palm_slip_weight = float(self.cfg.palm_slip_weight)
        self.task.load_acc_weight = float(self.cfg.load_acc_weight)
        self.task.load_tilt_weight = float(self.cfg.load_tilt_weight)
        self.task.load_vz_weight = float(self.cfg.load_vz_weight)
        self.task.palm_sym_weight = float(self.cfg.palm_sym_weight)
        self.task.wrist_sat_weight = float(self.cfg.wrist_sat_weight)
        self.task.upper_smooth_mult = float(self.cfg.upper_smooth_mult)
        self.task.upper_posture_weight = float(self.cfg.upper_posture_weight)
        self.task.posture_huber_delta = max(0.05, float(self.cfg.posture_huber_delta))
        self.task.asym_backlean_scale = max(1.0, float(self.cfg.asym_backlean_scale))
        self.task.asym_backlean_margin_rad = max(0.0, float(self.cfg.asym_backlean_margin_rad))
        self.task.lower_posture_weight = max(0.0, float(self.cfg.lower_posture_weight))
        self.task.elbow_pos_weight = float(self.cfg.elbow_pos_weight)
        self.task.leg_clearance_weight = float(self.cfg.leg_clearance_weight)
        self.task.leg_clearance_margin = float(self.cfg.leg_clearance_margin)
        self.task.leg_lat_corridor_weight = float(self.cfg.leg_lat_corridor_weight)
        self.task.leg_lat_foot_margin = float(self.cfg.leg_lat_foot_margin)
        self.task.leg_lat_knee_margin = float(self.cfg.leg_lat_knee_margin)
        self.task.leg_turn_boost = float(self.cfg.leg_turn_boost)
        self.task.leg_toe_in_weight = float(self.cfg.leg_toe_in_weight)
        if self.cfg.use_box_sdf:
            self.task.use_box_sdf = True
            self.task.set_box_sdf_probes(int(self.cfg.box_sdf_probes))
        self.task.history_len = max(1, int(self.cfg.history_len))

        # Auto-detect Refiner vs Tracker vs Unified-Depth
        obs_policy_sample = bridge.current_obs_dict["policy"]
        policy_obs_dim = int(obs_policy_sample.shape[-1])
        if str(self.cfg.policy_arch).lower() == "multi_enc_depth" or self.cfg.stage == "unified_depth":
            self.stage = "unified_depth"
        elif self.cfg.stage == "auto":
            if policy_obs_dim == TRACKER_OBS_DIM:
                self.stage = "tracker"
            elif policy_obs_dim == PRIVILEGED_OBS_DIM:
                self.stage = "refiner"
                if teacher_ckpt is not None:
                    print(
                        f"[SuperMimic Trainer] WARNING: Ignoring `--teacher_ckpt={teacher_ckpt}` "
                        f"because policy obs dim is {policy_obs_dim} (Stage 1 Refiner mode)."
                    )
            else:
                raise ValueError(
                    f"Unsupported policy observation dim {policy_obs_dim}; "
                    f"expected {PRIVILEGED_OBS_DIM} (Refiner) or {TRACKER_OBS_DIM} (Tracker)."
                )
        else:
            self.stage = self.cfg.stage

        # Ensure stage-dependent reward profile nuances (e.g. PushBox Tracker) match even on mock bridges
        if getattr(self.bridge, "env", None) is None or getattr(self.bridge.env, "reward_manager", None) is None:
            stage_prof = resolve_task_profile(self.task.profile.task_name, stage=self.stage)
            self.task.profile.undesired_weight = stage_prof.undesired_weight
            self.task.profile.undesired_threshold = stage_prof.undesired_threshold

        critic_obs_dim = int(bridge.current_obs_dict.get("critic", obs_policy_sample).shape[-1])
        assert (
            critic_obs_dim == PRIVILEGED_OBS_DIM
        ), f"Expected {PRIVILEGED_OBS_DIM}-D critic obs, got {critic_obs_dim}"

        # Joint error-propagation weights from G1 kinematic tree
        self.joint_weights = self.fk.compute_joint_weights().to(self.device)

        # Build World Model on Actor GPU (`self.device`), and Policy + Critic on Learner GPU (`self.learner_device`)
        self._xi_dim = XI_DELAY_DIM if self.cfg.use_delay_xi else XI_DIM
        self._raw_world_model = JointWorldModel(
            state_feat_dim=self.task.wm_state_feat_dim,
            xi_dim=self._xi_dim,
            hidden_dims=self.cfg.wm_hidden_dims,
        ).to(self.device)
        pol_arch = str(self.cfg.policy_arch).lower()
        if self.stage == "unified_depth":
            pol_arch = "multi_enc_depth"
            self.cfg.policy_arch = "multi_enc_depth"
        if pol_arch == "multi_enc_depth":
            self._raw_policy: nn.Module = MultiEncoderDepthPolicy(
                priv_obs_dim=PRIVILEGED_OBS_DIM,
                cmd_dim=36,
                history_len=self.cfg.history_len,
                action_dim=29,
                depth_shape=(58, 87),
                depth_in_channels=max(1, int(self.cfg.depth_stack_frames)),
                depth_stack_stride=max(1, int(self.cfg.depth_stack_stride)),
                depth_feat_dim=self.cfg.depth_feat_dim,
                latent_dim=self.cfg.actor_latent_dim,
                anchor_hidden_dims=self.cfg.actor_hidden_dims,
                depth_hidden_dims=self.cfg.depth_hidden_dims,
                dec_hidden_dims=self.cfg.actor_hidden_dims,
                default_joint_pos=self.fk.default_joint_pos,
                action_scale=self.fk.action_scale,
                use_ref_residual=self.cfg.use_ref_residual,
                joint_names=self.fk.env_joint_names,
                legs_use_residual=self.cfg.legs_use_residual,
                init_std=self.cfg.init_noise_std,
                use_aux_load_head=(float(self.cfg.aux_load_weight) > 0.0),
                aux_load_dim=4,
            ).to(self.learner_device)
        elif pol_arch == "enc_dec":
            self._raw_policy = EncDecSuperMimicPolicy(
                obs_dim=policy_obs_dim,
                action_dim=29,
                latent_dim=self.cfg.actor_latent_dim,
                enc_hidden_dims=self.cfg.actor_hidden_dims,
                dec_hidden_dims=self.cfg.actor_hidden_dims,
                default_joint_pos=self.fk.default_joint_pos,
                action_scale=self.fk.action_scale,
                use_ref_residual=self.cfg.use_ref_residual,
                joint_names=self.fk.env_joint_names,
                legs_use_residual=self.cfg.legs_use_residual,
                init_std=self.cfg.init_noise_std,
            ).to(self.learner_device)
        elif pol_arch == "mlp":
            self._raw_policy = SuperMimicPolicy(
                obs_dim=policy_obs_dim,
                action_dim=29,
                hidden_dims=self.cfg.policy_hidden_dims,
                default_joint_pos=self.fk.default_joint_pos,
                action_scale=self.fk.action_scale,
                use_ref_residual=self.cfg.use_ref_residual,
                joint_names=self.fk.env_joint_names,
                legs_use_residual=self.cfg.legs_use_residual,
                init_std=self.cfg.init_noise_std,
            ).to(self.learner_device)
        else:
            raise ValueError(
                f"Unsupported policy_arch='{self.cfg.policy_arch}' "
                "(expected 'multi_enc_depth', 'enc_dec', or 'mlp')."
            )
        self._raw_critic = SuperMimicCritic(
            obs_dim=critic_obs_dim,
            hidden_dims=self.cfg.critic_hidden_dims,
            num_heads=self.cfg.critic_heads,
        ).to(self.learner_device)

        explore_vec = [
            self.cfg.leg_explore_std_init
            if any(tok in n for tok in ("hip_", "knee_", "ankle_"))
            else self.cfg.arm_explore_std_init
            for n in self.fk.env_joint_names
        ]
        self._explore_std_base = (
            torch.tensor(explore_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
            * float(self.cfg.explore_std_scale)
        )

        self.world_model: nn.Module = self._raw_world_model
        self.policy: nn.Module = self._raw_policy
        self.critic: nn.Module = self._raw_critic

        # Polyak EMA shadow policy (`0.995`) for deterministic eval/rollout/export stability
        self.ema_policy: SuperMimicPolicy | EncDecSuperMimicPolicy | None = None
        if 0.0 < float(self.cfg.policy_ema_decay) < 1.0:
            self.ema_policy = copy.deepcopy(self._raw_policy).to(self.learner_device)
            self.ema_policy.eval()
            _freeze_params(self.ema_policy, True)

            def _sync_ema_on_raw_load(module: nn.Module, _incompatible_keys: Any) -> None:
                with torch.no_grad():
                    if self.ema_policy is not None:
                        for p_e, p_l in zip(self.ema_policy.parameters(), module.parameters()):
                            p_e.copy_(p_l)
                        for b_e, b_l in zip(self.ema_policy.buffers(), module.buffers()):
                            b_e.copy_(b_l)
                    if getattr(self, "pipeline_active", False) and hasattr(self, "_actor_live_policy"):
                        self._pipeline_sync_learner_to_actor(sync_obs_rms=True)

            self._raw_policy.register_load_state_dict_post_hook(_sync_ema_on_raw_load)

        # Running loss spike guards (`wm_loss_guard` & `critic_loss_guard`) against contact outlier explosions
        self._wm_loss_ema: float | None = None
        self._wm_guard_steps: int = 0
        self._wm_consec_skips: int = 0
        self._critic_loss_ema: float | None = None
        self._critic_guard_steps: int = 0
        self._critic_consec_skips: int = 0

        # Optional frozen Refiner Teacher (+ optional Stage 1 -> Stage 3 World Model warm-start)
        self.teacher_policy: SuperMimicPolicy | EncDecSuperMimicPolicy | None = None
        self.wm_warm_started_from_teacher: bool = False
        if self.stage == "tracker" and teacher_ckpt is not None:
            print(f"[SuperMimic Trainer] Loading frozen Refiner Teacher from: {teacher_ckpt}")
            self.teacher_policy = load_supermimic_policy(teacher_ckpt, device=self.learner_device)
            if self.cfg.init_wm_from_teacher:
                try:
                    t_payload = torch.load(str(teacher_ckpt), map_location=self.device, weights_only=False)
                    if isinstance(t_payload, dict) and "world_model_state_dict" in t_payload:
                        wm_sd = _strip_compiled_prefix(t_payload["world_model_state_dict"])
                        self._raw_world_model.load_state_dict(wm_sd, strict=True)
                        self._raw_world_model.set_normalizers_frozen(False)
                        self.wm_warm_started_from_teacher = True
                        print(f"[SuperMimic Trainer] Warm-started Stage 3 JointWorldModel from Teacher: {teacher_ckpt}")
                except Exception as exc:
                    print(
                        f"[SuperMimic Trainer] INFO: Skipping Teacher WM warm-start (architecture mismatch vs legacy teacher: {exc}); "
                        "training fresh v3 JointWorldModel."
                    )

        self._wm_loss_fn = self._wm_window_loss_core
        self._img_step_fn = self._img_step_core
        self._batch_rew_term_fn = self._batch_reward_and_term_core
        self._zero_scalar = torch.zeros((), dtype=torch.float32, device=self.device)
        self._one_scalar = torch.ones((), dtype=torch.float32, device=self.device)
        self._learner_zero_scalar = torch.zeros((), dtype=torch.float32, device=self.learner_device)
        self._learner_one_scalar = torch.ones((), dtype=torch.float32, device=self.learner_device)

        if self.cfg.compile_models and hasattr(torch, "compile"):
            if self.cfg.compile_backend == "inductor" and (
                self.device.type != "cuda" or not _has_triton()
            ):
                print(
                    "[SuperMimic Trainer] WARNING: Triton/CUDA Inductor unavailable on this host; "
                    "running compiled step functions in eager mode."
                )
            else:
                compile_kwargs: dict[str, Any] = {
                    "dynamic": False,
                    "backend": self.cfg.compile_backend,
                }
                if self.cfg.compile_backend == "inductor" and self.cfg.compile_mode:
                    compile_kwargs["mode"] = self.cfg.compile_mode
                self._wm_loss_fn = torch.compile(self._wm_window_loss_core, **compile_kwargs)
                self._img_step_fn = torch.compile(self._img_step_core, **compile_kwargs)
                self._batch_rew_term_fn = torch.compile(self._batch_reward_and_term_core, **compile_kwargs)
                print(
                    f"[SuperMimic Trainer] Whole-step torch.compile enabled "
                    f"(backend={self.cfg.compile_backend}, mode={self.cfg.compile_mode})"
                )

        self.wm_opt = _build_optimizer(
            self._raw_world_model,
            lr=self.cfg.wm_lr,
            adamw_wd=1e-5,
            device=self.device,
            opt_kind=self.cfg.optimizer,
            muon_wd=self.cfg.muon_wd,
        )
        self.policy_opt = _build_optimizer(
            self._raw_policy,
            lr=self.cfg.policy_lr,
            adamw_wd=1e-5,
            device=self.learner_device,
            opt_kind=self.cfg.optimizer,
            muon_wd=self.cfg.muon_wd,
        )
        self.critic_opt = _build_adamw(
            self._raw_critic.parameters(), lr=self.cfg.critic_lr, weight_decay=1e-5, device=self.learner_device
        )

        # GPU Ring Replay Buffer + Domain Randomization Context xi (Actor GPU)
        self.replay = HOIReplayBuffer(
            capacity=self.cfg.replay_capacity,
            num_envs=self.num_envs,
            xi_dim=self._xi_dim,
            device=self.device,
        )
        raw_xi = self.bridge.extract_xi().to(self.device)
        if raw_xi.shape[-1] < self._xi_dim:
            pad = torch.zeros((raw_xi.shape[0], self._xi_dim - raw_xi.shape[-1]), dtype=raw_xi.dtype, device=self.device)
            raw_xi = torch.cat([raw_xi, pad], dim=-1)
        elif raw_xi.shape[-1] > self._xi_dim:
            raw_xi = raw_xi[:, : self._xi_dim]
        self.replay.set_env_xi(raw_xi)
        if hasattr(self.bridge, "extract_obj_load_gt"):
            self._env_obj_load_gt: Tensor = self.bridge.extract_obj_load_gt().to(self.device)
        else:
            self._env_obj_load_gt = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
            if raw_xi.shape[-1] > 4:
                self._env_obj_load_gt[:, 0] = torch.log(raw_xi[:, 4].clamp(0.1, 20.0))
        self._learner_env_obj_load_gt: Tensor = self._env_obj_load_gt.to(self.learner_device)

        # Analytical D435i depth cameras & Actor proprio/depth rings for `unified_depth`
        self._actor_depth_cam: DynamicBoxDepthCamera | None = None
        self._learner_depth_cam: DynamicBoxDepthCamera | None = None
        self._actor_depth_ring: DepthPoseRing | None = None
        self._actor_depth_ctx: Any = None
        self._actor_hist_states: Tensor | None = None
        self._actor_hist_actions: Tensor | None = None
        self._actor_hist_ready: Tensor | None = None
        if self.stage == "unified_depth":
            cam_cfg = G1DepthCameraCfg(
                sees_robot=bool(self.cfg.depth_sees_robot),
                num_bg_boxes=int(self.cfg.depth_bg_boxes),
                box_size_rand_scale=float(self.cfg.depth_box_size_rand),
                noise=DepthNoiseCfg(enabled=bool(self.cfg.depth_noise_enabled)),
            )
            use_comp = bool(self.cfg.compile_depth_camera) and (self.device.type == "cuda") and _has_triton()
            self._actor_depth_cam = DynamicBoxDepthCamera(cam_cfg, compile_kernels=use_comp).to(self.device)
            if self.pipeline_active:
                self._learner_depth_cam = DynamicBoxDepthCamera(cam_cfg, compile_kernels=use_comp).to(
                    self.learner_device
                )
            else:
                self._learner_depth_cam = self._actor_depth_cam
            self._actor_depth_ring = DepthPoseRing(
                self.num_envs,
                self._actor_depth_cam,
                lag_min=self.cfg.depth_lag_min,
                lag_max=self.cfg.depth_lag_max,
                zoh_period=self.cfg.depth_zoh_period,
                stack_frames=self.cfg.depth_stack_frames,
                stack_stride=self.cfg.depth_stack_stride,
                device=self.device,
            )
            self._actor_depth_ctx = self._actor_depth_cam.sample_episode_context(
                self.num_envs, device=self.device
            )
            self._actor_hist_states = torch.zeros(
                (self.num_envs, self.cfg.history_len, 84), dtype=torch.float32, device=self.device
            )
            self._actor_hist_actions = torch.zeros(
                (self.num_envs, self.cfg.history_len, 29), dtype=torch.float32, device=self.device
            )
            self._actor_hist_ready = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)

        # Bind Actor-side (`self.device`) & Learner-side (`self.learner_device`) execution contexts:
        # zero extra allocation when `pipeline=False`; isolated double-buffered replicas when `pipeline=True`.
        if self.pipeline_active:
            self._learner_fk = copy.deepcopy(self.fk).to(self.learner_device)
            self._learner_task = copy.deepcopy(self.task).to(self.learner_device)
            self._learner_task.fk = self._learner_fk
            self._learner_motion_ref = self.bridge.motion_ref.clone_to(self.learner_device)
            t_mref = getattr(self.bridge, "teacher_motion_ref", None)
            if t_mref is None or t_mref is self.bridge.motion_ref:
                self._learner_teacher_motion_ref = self._learner_motion_ref
            elif hasattr(t_mref, "clone_to"):
                self._learner_teacher_motion_ref = t_mref.clone_to(self.learner_device)
            else:
                self._learner_teacher_motion_ref = t_mref

            self._learner_replay = HOIReplayBuffer(
                capacity=self.cfg.replay_capacity,
                num_envs=self.num_envs,
                xi_dim=self._xi_dim,
                device=self.learner_device,
            )
            self._learner_replay.set_env_xi(self.replay.env_xi.to(self.learner_device))

            self._learner_world_model = copy.deepcopy(self._raw_world_model).to(self.learner_device)
            self._learner_world_model.eval()
            _freeze_params(self._learner_world_model, True)

            self._actor_live_policy: SuperMimicPolicy | EncDecSuperMimicPolicy = (
                copy.deepcopy(self._raw_policy).to(self.device)
            )
            self._actor_live_policy.eval()
            _freeze_params(self._actor_live_policy, True)

            self._actor_ema_policy: SuperMimicPolicy | EncDecSuperMimicPolicy | None = (
                copy.deepcopy(self.ema_policy).to(self.device) if self.ema_policy is not None else None
            )
            if self._actor_ema_policy is not None:
                self._actor_ema_policy.eval()
                _freeze_params(self._actor_ema_policy, True)

            self._actor_critic = copy.deepcopy(self._raw_critic).to(self.device)
            self._actor_critic.eval()
            _freeze_params(self._actor_critic, True)

            self._learner_stream = (
                torch.cuda.Stream(device=self.learner_device) if self.learner_device.type == "cuda" else None
            )
            print(
                f"[SuperMimic Pipeline] 2-GPU Async Actor-Learner enabled: "
                f"Actor+WM={self.device} || Policy+Critic={self.learner_device}",
                flush=True,
            )
        else:
            self._learner_fk = self.fk
            self._learner_task = self.task
            self._learner_motion_ref = self.bridge.motion_ref
            self._learner_teacher_motion_ref = getattr(self.bridge, "teacher_motion_ref", None)
            self._learner_replay = self.replay
            self._learner_world_model = self._raw_world_model
            self._actor_live_policy = self._raw_policy
            self._actor_ema_policy = self.ema_policy
            self._actor_critic = self._raw_critic
            self._learner_stream = None

        # Monotonic GPU episode continuity counter per env (zero CPU-GPU syncs)
        self._ep_step_counter: int = 0
        self._env_index_vec = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        self.env_ep_ids = self._env_index_vec.clone()
        self.det_env_count = int(self.num_envs * self.cfg.collect_det_frac)

        # Read-only monitoring counters for deterministic t=0 rollout proxy and env logs
        start_count = getattr(getattr(self.bridge, "motion_cmd", None), "start_init_env_count", self.det_env_count)
        self.proxy_env_count = min(self.det_env_count, int(start_count))
        self._last_log_obj: Any = None

        # Optional TensorBoard writer
        self.tb_writer = None
        if self.cfg.enable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb_writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=10)
                print(f"[SuperMimic Trainer] TensorBoard logging enabled -> {self.log_dir}")
            except Exception as exc:
                print(f"[SuperMimic Trainer] WARNING: TensorBoard disabled ({exc})")
                self.tb_writer = None

        self.current_iter: int = 0

    def _effective_term_mode(self) -> str:
        if not self.cfg.use_learned_termination:
            return "analytic"
        mode = str(self.cfg.term_mode).lower()
        if mode not in ("hybrid", "learned", "analytic"):
            raise ValueError(f"Unsupported term_mode='{self.cfg.term_mode}' (expected hybrid|learned|analytic).")
        return mode

    @torch.no_grad()
    def _sync_ema_buffers(self) -> None:
        """Copy running normalizer & actuator buffers directly from live policy into `ema_policy`."""
        if self.ema_policy is None:
            return
        raw_pol = _unwrap_compiled(self._raw_policy)
        for b_ema, b_live in zip(self.ema_policy.buffers(), raw_pol.buffers()):
            b_ema.copy_(b_live)

    @torch.no_grad()
    def _update_ema_policy(self, decay: float | None = None) -> None:
        """Polyak exponential moving average update `theta_ema <- d * theta_ema + (1 - d) * theta_live`."""
        if self.ema_policy is None:
            return
        d = float(self.cfg.policy_ema_decay if decay is None else decay)
        raw_pol = _unwrap_compiled(self._raw_policy)
        for p_ema, p_live in zip(self.ema_policy.parameters(), raw_pol.parameters()):
            p_ema.lerp_(p_live, 1.0 - d)
        self._sync_ema_buffers()

    def current_anchor_frac(self, iteration: int) -> float:
        """Return fraction of envs/batch driven by `AnchorEncoder`.

        - `it < anchor_warmup_iters`: `1.0` (100% Anchor warmup)
        - `anchor_anneal_start_iter <= 0` or `it <= anchor_anneal_start_iter`: constant `anchor_mix_frac`
        - V2.2 P0-1 two-stage late annealing:
            `anchor_anneal_start_iter -> anchor_anneal_end_iter`: linear `anchor_mix_frac -> anchor_final_frac`
            `anchor_anneal_end_iter   -> anchor_tail_end_iter`:   linear `anchor_final_frac -> anchor_tail_frac`
        """
        if self.stage != "unified_depth":
            return 1.0
        it = int(iteration)
        if it < int(self.cfg.anchor_warmup_iters):
            return 1.0
        base = max(0.0, min(1.0, float(self.cfg.anchor_mix_frac)))
        a_start = int(self.cfg.anchor_anneal_start_iter)
        if a_start <= 0 or it <= a_start:
            return base
        a_end = max(a_start + 1, int(self.cfg.anchor_anneal_end_iter))
        fin = max(0.0, min(base, float(self.cfg.anchor_final_frac)))
        if it <= a_end:
            prog = float(it - a_start) / float(a_end - a_start)
            return float(base + (fin - base) * prog)
        t_end = int(self.cfg.anchor_tail_end_iter)
        tail = max(0.0, min(fin, float(self.cfg.anchor_tail_frac)))
        if t_end <= a_end:
            return fin
        prog2 = min(1.0, float(it - a_end) / float(t_end - a_end))
        return float(fin + (tail - fin) * prog2)

    def current_delay_probs(self, iteration: int) -> tuple[float, float]:
        """Return causal 1-step & 2-step delay probs, with optional linear ramp over `delay_warmup_iters`."""
        if self.stage not in ("tracker", "unified_depth"):
            return 0.0, 0.0
        p1 = float(self.cfg.action_delay_prob)
        p2 = float(self.cfg.action_delay2_prob)
        if self.cfg.delay_warmup_iters > 0 and iteration < self.cfg.delay_warmup_iters:
            ramp = max(0.0, min(1.0, float(iteration) / float(self.cfg.delay_warmup_iters)))
            return p1 * ramp, p2 * ramp
        return p1, p2

    def current_cam_delay_probs(self, iteration: int) -> tuple[float, float, float]:
        """Return `(p_20ms, p_40ms, p_60ms)` G1 onboard camera pose delay probs, ramped over `delay_warmup_iters`."""
        if self.stage != "tracker":
            return 0.0, 0.0, 0.0
        c2 = max(0.0, float(self.cfg.cam_delay2_prob))
        c3 = max(0.0, float(self.cfg.cam_delay3_prob))
        if c2 <= 0.0 and c3 <= 0.0:
            return 0.0, 0.0, 0.0
        if c2 + c3 > 1.0:
            s = c2 + c3
            c2, c3 = c2 / s, c3 / s
        c1 = max(0.0, 1.0 - c2 - c3)
        if self.cfg.delay_warmup_iters > 0 and iteration < self.cfg.delay_warmup_iters:
            ramp = max(0.0, min(1.0, float(iteration) / float(self.cfg.delay_warmup_iters)))
            return c1 * ramp, c2 * ramp, c3 * ramp
        return c1, c2, c3

    def current_bc_coef(self, iteration: int) -> float:
        if self.teacher_policy is None:
            return 0.0
        progress = min(1.0, float(iteration) / max(1, self.cfg.bc_anneal_iters))
        coef = self.cfg.bc_init_coef * (1.0 - progress) + self.cfg.bc_min_coef * progress
        return float(max(self.cfg.bc_min_coef, coef))

    def _iter_progress(self, iteration: int, max_iterations: int) -> float:
        return min(1.0, max(0.0, float(iteration) / float(max(1, max_iterations - 1))))

    def current_explore_std(self, iteration: int, max_iterations: int) -> Tensor:
        progress = self._iter_progress(iteration, max_iterations)
        scale = 1.0 - (1.0 - self.cfg.explore_std_final_scale) * progress
        return self._explore_std_base * scale

    @torch.no_grad()
    def _pipeline_sync_actor_to_learner(self, n_rows: int, sync_critic_rms: bool = False) -> None:
        """Barrier sync: push newest `n_rows` replay transitions, WM weights/stats & Actor obs_rms to Learner GPU."""
        if not self.pipeline_active:
            return
        if n_rows > 0:
            slice_payload = self.replay.export_recent_slice(n_rows)
            self._learner_replay.import_recent_slice(slice_payload)
        use_nb = (self.device.type == "cuda") and (self.learner_device.type == "cuda")
        for p_dst, p_src in zip(self._learner_world_model.parameters(), self._raw_world_model.parameters()):
            p_dst.copy_(p_src, non_blocking=use_nb)
        for b_dst, b_src in zip(self._learner_world_model.buffers(), self._raw_world_model.buffers()):
            b_dst.copy_(b_src, non_blocking=use_nb)
        self._learner_world_model.normalizers_frozen = self._raw_world_model.normalizers_frozen

        raw_pol = _unwrap_compiled(self._raw_policy)
        for b_dst, b_src in zip(raw_pol.buffers(), self._actor_live_policy.buffers()):
            b_dst.copy_(b_src, non_blocking=use_nb)
        self._sync_ema_buffers()
        if sync_critic_rms:
            for b_dst, b_src in zip(self._raw_critic.obs_rms.buffers(), self._actor_critic.obs_rms.buffers()):
                b_dst.copy_(b_src, non_blocking=use_nb)
        if self.learner_device.type == "cuda":
            torch.cuda.synchronize(self.learner_device)

    @torch.no_grad()
    def _pipeline_sync_learner_to_actor(self, sync_obs_rms: bool = False) -> None:
        """Barrier sync: pull updated live/EMA policy weights & Critic weights from Learner GPU back to Actor GPU."""
        if not self.pipeline_active:
            return
        use_nb = (self.device.type == "cuda") and (self.learner_device.type == "cuda")
        raw_pol = _unwrap_compiled(self._raw_policy)
        for p_dst, p_src in zip(self._actor_live_policy.parameters(), raw_pol.parameters()):
            p_dst.copy_(p_src, non_blocking=use_nb)
        if sync_obs_rms:
            for b_dst, b_src in zip(self._actor_live_policy.buffers(), raw_pol.buffers()):
                b_dst.copy_(b_src, non_blocking=use_nb)
        if self.ema_policy is not None and self._actor_ema_policy is not None:
            for p_dst, p_src in zip(self._actor_ema_policy.parameters(), self.ema_policy.parameters()):
                p_dst.copy_(p_src, non_blocking=use_nb)
            for b_dst, b_src in zip(self._actor_ema_policy.buffers(), self._actor_live_policy.buffers()):
                b_dst.copy_(b_src)
        raw_crit = _unwrap_compiled(self._raw_critic)
        for p_dst, p_src in zip(self._actor_critic.parameters(), raw_crit.parameters()):
            p_dst.copy_(p_src, non_blocking=use_nb)
        for b_dst, b_src in zip(self._actor_critic.buffers(), raw_crit.buffers()):
            b_dst.copy_(b_src, non_blocking=use_nb)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _run_learner_job(self, iteration: int) -> tuple[dict[str, float], float]:
        """Background worker entry point executing 32-step BPTT + Teacher + Critic on `self.learner_device`."""
        t_l0 = time.perf_counter()
        if self.learner_device.type == "cuda":
            torch.cuda.set_device(0 if self.learner_device.index is None else self.learner_device.index)
            if self._learner_stream is not None:
                with torch.cuda.stream(self._learner_stream):
                    pol_stats = self.update_policy(iteration)
                self._learner_stream.synchronize()
            else:
                pol_stats = self.update_policy(iteration)
                torch.cuda.synchronize(self.learner_device)
        else:
            pol_stats = self.update_policy(iteration)
        return pol_stats, (time.perf_counter() - t_l0)

    def _compute_lr_scale(self, iteration: int, max_iterations: int) -> float:
        progress = self._iter_progress(iteration, max_iterations)
        lr_min = self.cfg.lr_min_scale
        return float(lr_min + 0.5 * (1.0 - lr_min) * (1.0 + math.cos(math.pi * progress)))

    def _apply_wm_lr(self, iteration: int, max_iterations: int) -> float:
        cos_scale = self._compute_lr_scale(iteration, max_iterations)
        for pg in self.wm_opt.param_groups:
            pg["lr"] = self.cfg.wm_lr * cos_scale
        return cos_scale

    def _apply_learner_lr(self, iteration: int, max_iterations: int) -> float:
        cos_scale = self._compute_lr_scale(iteration, max_iterations)
        for opt, base_lr in ((self.policy_opt, self.cfg.policy_lr), (self.critic_opt, self.cfg.critic_lr)):
            for pg in opt.param_groups:
                pg["lr"] = base_lr * cos_scale
        return cos_scale

    def _apply_lr_schedule(self, iteration: int, max_iterations: int) -> float:
        self._apply_wm_lr(iteration, max_iterations)
        return self._apply_learner_lr(iteration, max_iterations)

    # ------------------------------------------------------------------
    # Phase 1: Real Environment Rollout Collection
    # ------------------------------------------------------------------

    @torch.no_grad()
    def collect_rollout(
        self, iteration: int = 0, max_iterations: int = 1
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        """Collect `steps_per_env` transitions and compute GAE returns for Critic."""
        T = self.cfg.steps_per_env
        N = self.num_envs
        get_air_fn = getattr(self.bridge, "get_feet_air_time", None)
        get_pre_s_fn = getattr(self.bridge, "get_pre_reset_state", None)
        get_pre_c_fn = getattr(self.bridge, "get_pre_reset_contacts", None)
        get_term_fn = getattr(self.bridge, "get_last_terminated", None)
        lengths = self.bridge.motion_ref.lengths
        explore_std_cur = self.current_explore_std(iteration, max_iterations)

        if self.cfg.freeze_wm_norm_iters > 0 and iteration >= self.cfg.freeze_wm_norm_iters:
            if not self._raw_world_model.normalizers_frozen:
                self._raw_world_model.set_normalizers_frozen(True)

        critic_obs_buf = torch.empty((T, N, PRIVILEGED_OBS_DIM), dtype=torch.float32, device=self.device)
        rewards_buf = torch.empty((T, N), dtype=torch.float32, device=self.device)
        dones_buf = torch.empty((T, N), dtype=torch.bool, device=self.device)
        values_buf = torch.empty((T, N), dtype=torch.float32, device=self.device)

        is_unified_depth = self.stage == "unified_depth"
        anchor_frac_cur = self.current_anchor_frac(iteration) if is_unified_depth else 1.0
        anchor_n_cur = int(round(N * anchor_frac_cur)) if is_unified_depth else N
        eff_proxy_count = min(self.proxy_env_count, anchor_n_cur) if is_unified_depth else self.proxy_env_count
        is_proxy = self._env_index_vec < eff_proxy_count
        proxy_done = torch.zeros((), device=self.device)
        proxy_succ = torch.zeros((), device=self.device)
        proxy_prog = torch.zeros((), device=self.device)
        depth_env_mask = (self._env_index_vec >= anchor_n_cur) if (is_unified_depth and anchor_n_cur < N) else None
        depth_det_n = max(1, int(round((N - anchor_n_cur) * self.cfg.collect_det_frac))) if (is_unified_depth and anchor_n_cur < N) else 0
        is_depth_det = (
            (self._env_index_vec >= anchor_n_cur) & (self._env_index_vec < (anchor_n_cur + depth_det_n))
            if depth_det_n > 0
            else None
        )
        depth_proxy_done = torch.zeros((), device=self.device)
        depth_proxy_succ = torch.zeros((), device=self.device)
        log_sums: dict[str, Tensor] = {}
        log_counts: dict[str, int] = {}

        for t in range(T):
            obs_dict = self.bridge.current_obs_dict
            obs_pol = obs_dict["policy"]
            obs_crit = obs_dict.get("critic", obs_pol)

            s_pre = self.bridge.get_joint_state()
            prev_act = self.bridge.get_last_action()
            m_id, t_step = self.bridge.get_motion_cursor()
            feet_air = get_air_fn() if callable(get_air_fn) else None

            det_pol = self._actor_ema_policy if self._actor_ema_policy is not None else self._actor_live_policy
            if is_unified_depth:
                assert (
                    self._actor_hist_states is not None
                    and self._actor_hist_actions is not None
                    and self._actor_hist_ready is not None
                    and self._actor_depth_ring is not None
                    and self._actor_depth_cam is not None
                    and self._actor_depth_ctx is not None
                )
                fk_pre = self.task.run_fk(s_pre, with_quat=False, with_anchor_quat=False)
                R_obj_pre = quat_to_rotmat(s_pre[:, 74:78])
                need_init = ~self._actor_hist_ready
                if bool(need_init.any().item()):
                    init_ids = torch.nonzero(need_init, as_tuple=False).squeeze(-1)
                    self._actor_hist_states[init_ids] = s_pre[init_ids].unsqueeze(1)
                    self._actor_hist_actions[init_ids] = prev_act[init_ids].unsqueeze(1)
                    self._actor_hist_ready[init_ids] = True
                    sub_ctx = self._actor_depth_cam.sample_episode_context(
                        int(init_ids.numel()),
                        fk_pre.anchor_pos_w[init_ids],
                        s_pre[init_ids, 71:74],
                        device=self.device,
                    )
                    self._actor_depth_ctx.copy_from_(init_ids, sub_ctx)
                    self._actor_depth_ring.reset_envs(
                        init_ids,
                        fk_pre,
                        s_pre[:, 71:74],
                        R_obj_pre,
                        self._actor_depth_ctx,
                        render_now=False,
                    )
                cont_mask = ~need_init
                if bool(cont_mask.any().item()):
                    self._actor_hist_states[cont_mask, :-1] = self._actor_hist_states[cont_mask, 1:].clone()
                    self._actor_hist_states[cont_mask, -1] = s_pre[cont_mask]
                    self._actor_hist_actions[cont_mask, :-1] = self._actor_hist_actions[cont_mask, 1:].clone()
                    self._actor_hist_actions[cont_mask, -1] = prev_act[cont_mask]

                hist_actor = self.task.init_tracker_history_from_states(
                    self._actor_hist_states,
                    self._actor_hist_actions,
                    xi=self.replay.env_xi,
                    add_noise=False,
                )
                prop_hist = self.task.build_pure_proprio_history(hist_actor, add_noise=False)
                cmd_36 = self.bridge.motion_ref.get_frame(m_id, t_step).tracker_command_36()
                q_ref_pre = cmd_36[:, :29]

                self._actor_live_policy.update_unified_rms(
                    obs_priv=obs_crit, cmd_36=cmd_36, proprio_hist=prop_hist
                )
                if not self.pipeline_active:
                    self._sync_ema_buffers()
                elif self._actor_ema_policy is not None:
                    for b_e, b_l in zip(self._actor_ema_policy.buffers(), self._actor_live_policy.buffers()):
                        b_e.copy_(b_l)
                update_crit_here = (not self.cfg.on_manifold_critic) or (iteration < self.cfg.wm_warmup_iters)
                v_pred = self._actor_critic(obs_crit, update_rms=update_crit_here, pessimistic=False)

                if anchor_n_cur >= N:
                    if self.det_env_count >= N:
                        action = det_pol.forward_anchor(obs_crit, prop_hist, q_ref=q_ref_pre)[0]
                    elif self.det_env_count > 0:
                        a_det = det_pol.forward_anchor(
                            obs_crit[: self.det_env_count], prop_hist[: self.det_env_count], q_ref=q_ref_pre[: self.det_env_count]
                        )[0]
                        a_exp = self._actor_live_policy.forward_anchor(
                            obs_crit[self.det_env_count :], prop_hist[self.det_env_count :], q_ref=q_ref_pre[self.det_env_count :]
                        )[0]
                        action = torch.cat([a_det, a_exp + torch.randn_like(a_exp) * explore_std_cur], dim=0)
                    else:
                        a_exp = self._actor_live_policy.forward_anchor(obs_crit, prop_hist, q_ref=q_ref_pre)[0]
                        action = a_exp + torch.randn_like(a_exp) * explore_std_cur
                else:
                    # Render lagged + ZOH depth ONLY for depth slice `[anchor_n_cur:]`
                    depth_all = self._actor_depth_ring.step_and_render(
                        fk_pre, s_pre[:, 71:74], R_obj_pre, self._actor_depth_ctx, env_mask=depth_env_mask
                    )
                    action = torch.empty((N, 29), dtype=torch.float32, device=self.device)
                    # 1. Anchor slice `[:anchor_n_cur]`
                    a_det_n = min(self.det_env_count, anchor_n_cur)
                    if a_det_n > 0:
                        action[:a_det_n] = det_pol.forward_anchor(
                            obs_crit[:a_det_n], prop_hist[:a_det_n], q_ref=q_ref_pre[:a_det_n]
                        )[0]
                    if a_det_n < anchor_n_cur:
                        a_exp = self._actor_live_policy.forward_anchor(
                            obs_crit[a_det_n:anchor_n_cur],
                            prop_hist[a_det_n:anchor_n_cur],
                            q_ref=q_ref_pre[a_det_n:anchor_n_cur],
                        )[0]
                        action[a_det_n:anchor_n_cur] = a_exp + torch.randn_like(a_exp) * explore_std_cur
                    # 2. End-to-end Depth slice `[anchor_n_cur:]`
                    d_end_det = anchor_n_cur + depth_det_n
                    if depth_det_n > 0:
                        action[anchor_n_cur:d_end_det] = det_pol.forward_depth(
                            depth_all[anchor_n_cur:d_end_det],
                            cmd_36[anchor_n_cur:d_end_det],
                            prop_hist[anchor_n_cur:d_end_det],
                            q_ref=q_ref_pre[anchor_n_cur:d_end_det],
                        )[0]
                    if d_end_det < N:
                        d_exp = self._actor_live_policy.forward_depth(
                            depth_all[d_end_det:],
                            cmd_36[d_end_det:],
                            prop_hist[d_end_det:],
                            q_ref=q_ref_pre[d_end_det:],
                        )[0]
                        action[d_end_det:] = d_exp + torch.randn_like(d_exp) * explore_std_cur
            else:
                # Update running normalizers with fresh on-policy simulator observations (Actor GPU)
                self._actor_live_policy.update_obs_rms(obs_pol)
                if not self.pipeline_active:
                    self._sync_ema_buffers()
                elif self._actor_ema_policy is not None:
                    for b_e, b_l in zip(self._actor_ema_policy.buffers(), self._actor_live_policy.buffers()):
                        b_e.copy_(b_l)
                update_crit_here = (not self.cfg.on_manifold_critic) or (iteration < self.cfg.wm_warmup_iters)
                v_pred = self._actor_critic(obs_crit, update_rms=update_crit_here, pessimistic=False)

                # Mixed deterministic (first 25% init_pool protectors via smooth EMA policy) + annealed exploration
                if self.det_env_count >= N:
                    action = det_pol.forward_mean(obs_pol, update_rms=False)
                elif self.det_env_count > 0:
                    act_det_head = det_pol.forward_mean(obs_pol[: self.det_env_count], update_rms=False)
                    act_live_tail = self._actor_live_policy.forward_mean(obs_pol[self.det_env_count :], update_rms=False)
                    noise = torch.randn_like(act_live_tail) * explore_std_cur
                    action = torch.cat([act_det_head, act_live_tail + noise], dim=0)
                else:
                    act_live = self._actor_live_policy.forward_mean(obs_pol, update_rms=False)
                    action = act_live + torch.randn_like(act_live) * explore_std_cur

            _, sim_rew, dones, timeouts, pushed, extras = self.bridge.step(action)
            s_post = get_pre_s_fn() if callable(get_pre_s_fn) else self.bridge.get_joint_state()
            contacts = get_pre_c_fn() if callable(get_pre_c_fn) else self.bridge.get_ground_truth_contacts()
            if callable(get_term_fn):
                terminated = get_term_fn()
            else:
                terminated = dones.bool() & (~timeouts.bool())

            # Update WM input, residual (`sigma_out`) & nominal change (`sigma_nom`) stats ONCE per real step
            if not self._raw_world_model.normalizers_frozen:
                if callable(get_pre_s_fn):
                    wm_norm_mask = ~pushed.bool()
                else:
                    # Fallback for legacy synthetic bridges without pre-reset capture
                    wm_norm_mask = ~(dones.bool() | pushed.bool())
                if int(wm_norm_mask.sum().item()) >= 2:
                    self._raw_world_model.update_normalizers(
                        self.task,
                        s_pre[wm_norm_mask],
                        s_post[wm_norm_mask],
                        self.replay.env_xi[wm_norm_mask],
                    )

            # Bootstrap timeout terminations using CURRENT step value `v_pred` (matching RSL-RL;
            # `next_obs_dict` for reset envs already belongs to the newly reset episode!)
            if timeouts.any():
                sim_rew = sim_rew + self.cfg.gamma * v_pred * timeouts.float()

            if callable(get_pre_s_fn):
                self.replay.add(
                    state=s_pre,
                    action=action,
                    prev_action=prev_act,
                    next_state=s_post,
                    contact=contacts,
                    motion_id=m_id,
                    time_step=t_step,
                    ep_id=self.env_ep_ids,
                    feet_air_time=feet_air,
                    terminated=terminated,
                    timeout=timeouts,
                    pushed=pushed,
                )
            else:
                valid_trans = ~(dones | pushed)
                self.replay.add(
                    state=s_pre,
                    action=action,
                    prev_action=prev_act,
                    next_state=s_post,
                    contact=contacts,
                    motion_id=m_id,
                    time_step=t_step,
                    ep_id=self.env_ep_ids,
                    valid_transition=valid_trans,
                    feet_air_time=feet_air,
                )

            # Advance episode IDs ONLY for environments that actually reset (`dones`), with zero GPU-CPU sync
            self._ep_step_counter += N
            self.env_ep_ids = torch.where(dones, self._env_index_vec + self._ep_step_counter, self.env_ep_ids)
            if is_unified_depth and self._actor_hist_ready is not None and bool(dones.any().item()):
                self._actor_hist_ready[dones.bool()] = False

            # Read-only rollout proxy on deterministic t=0 envs:
            # Require clean timeout (not failed termination) AND upright terminal standing when reference ends upright!
            p_done = (dones & is_proxy).float()
            end_ref_idx = (lengths[m_id] - 1).clamp_min(0)
            mref = self.bridge.motion_ref
            if mref.body_pos_w is not None:
                need_upright = mref.body_pos_w[m_id, end_ref_idx, 0, 2] >= 0.62
            else:
                need_upright = mref.anchor_pos_w[m_id, end_ref_idx, 2] >= 0.72
            post_pz = s_post[:, 2]
            post_q = s_post[:, 3:7]
            post_r22 = 1.0 - 2.0 * (post_q[:, 1] * post_q[:, 1] + post_q[:, 2] * post_q[:, 2])
            post_upright_ok = (~need_upright) | ((post_pz >= 0.58) & (post_r22 >= 0.90) & (s_post[:, 38] >= -0.35))
            proxy_done = proxy_done + p_done.sum()
            proxy_succ = proxy_succ + (p_done * timeouts.float() * post_upright_ok.float()).sum()
            prog = ((t_step + 1).float() / lengths[m_id].clamp_min(1).float()).clamp(max=1.0)
            proxy_prog = proxy_prog + (p_done * prog).sum()
            if is_depth_det is not None:
                dp_done = (dones & is_depth_det).float()
                depth_proxy_done = depth_proxy_done + dp_done.sum()
                depth_proxy_succ = depth_proxy_succ + (dp_done * timeouts.float() * post_upright_ok.float()).sum()

            log_obj = extras.get("log") if isinstance(extras, dict) else None
            if isinstance(log_obj, dict) and log_obj is not self._last_log_obj:
                self._last_log_obj = log_obj
                for key, val in log_obj.items():
                    if isinstance(val, (int, float, Tensor)):
                        v_t = torch.as_tensor(val, dtype=torch.float32, device=self.device).reshape(-1).mean()
                        log_sums[key] = log_sums.get(key, torch.zeros((), device=self.device)) + v_t
                        log_counts[key] = log_counts.get(key, 0) + 1

            critic_obs_buf[t].copy_(obs_crit)
            rewards_buf[t].copy_(sim_rew)
            dones_buf[t].copy_(dones)
            values_buf[t].copy_(v_pred)

        # Compute GAE(gamma, lambda) returns for Critic training
        last_obs_crit = self.bridge.current_obs_dict.get("critic", self.bridge.current_obs_dict["policy"])
        next_value = self._actor_critic(last_obs_crit, update_rms=False, pessimistic=False)

        advantages = torch.zeros_like(rewards_buf)
        gae = torch.zeros(N, dtype=torch.float32, device=self.device)
        for t in reversed(range(T)):
            not_done = (~dones_buf[t]).float()
            v_next = next_value if t == T - 1 else values_buf[t + 1]
            delta = rewards_buf[t] + self.cfg.gamma * v_next * not_done - values_buf[t]
            gae = delta + self.cfg.gamma * self.cfg.lam * not_done * gae
            advantages[t] = gae

        returns_buf = advantages + values_buf
        stats = {
            "collect/sim_step_reward": float(rewards_buf.mean().item()),
            "collect/reset_rate": float(dones_buf.float().mean().item()),
            "collect/explore_std": float(explore_std_cur.mean().item()),
        }
        n_done = float(proxy_done.item())
        if n_done > 0:
            stats["rollout_proxy/det_t0_success_rate"] = float(proxy_succ.item()) / n_done
            stats["rollout_proxy/det_t0_progress"] = float(proxy_prog.item()) / n_done
            stats["rollout_proxy/det_t0_episodes"] = n_done
        n_d_done = float(depth_proxy_done.item())
        if n_d_done > 0:
            stats["rollout_proxy/det_depth_success_rate"] = float(depth_proxy_succ.item()) / n_d_done
            stats["rollout_proxy/det_depth_episodes"] = n_d_done
        for key, val in log_sums.items():
            stats[f"env/{key}"] = float((val / log_counts[key]).item())
        return critic_obs_buf.reshape(T * N, -1), returns_buf.reshape(T * N), stats

    # ------------------------------------------------------------------
    # Phase 2: Autoregressive Joint World Model Update
    # ------------------------------------------------------------------

    def _wm_window_loss_core(
        self,
        s_init: Tensor,
        actions: Tensor,
        next_states: Tensor,
        contacts: Tensor,
        xi: Tensor,
        mask: Tensor | None = None,
        terminated: Tensor | None = None,
        ref_jpos: Tensor | None = None,
        ref_jvel: Tensor | None = None,
        ref_bpos: Tensor | None = None,
        ref_bquat: Tensor | None = None,
        ref_brot: Tensor | None = None,
        ref_bv: Tensor | None = None,
        ref_bw: Tensor | None = None,
        ref_opos: Tensor | None = None,
        ref_oquat: Tensor | None = None,
        ref_orot: Tensor | None = None,
        ref_ov: Tensor | None = None,
        ref_ow: Tensor | None = None,
        ref_contact: Tensor | None = None,
        ref_anc_pg_z: Tensor | None = None,
        prev_actions: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure-tensor multi-step 4-substep trapezoidal world-model loss (0 Dynamo graph breaks)."""
        eff_k = int(actions.shape[1])
        s_cur = s_init
        nom_std = self._raw_world_model.nom_std()
        loss_state_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        loss_contact_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        loss_term_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        last_metrics: dict[str, Tensor] = {}
        has_term_sup = (terminated is not None) and (ref_bpos is not None)

        for t in range(eff_k):
            m_t = mask[:, t] if mask is not None else None
            if t == 0:
                prev_a_t = prev_actions[:, 0] if prev_actions is not None else actions[:, 0]
            else:
                prev_a_t = actions[:, t - 1]
            s_pred, c_logits = self._raw_world_model.step(
                self.task,
                s_cur,
                actions[:, t],
                xi,
                update_rms=False,
                prev_raw_action=prev_a_t,
            )
            l_s, last_metrics = self.task.world_model_normalized_state_loss(
                s_pred,
                next_states[:, t],
                nom_std,
                mask=m_t,
            )
            c_bce_raw = F.binary_cross_entropy_with_logits(c_logits, contacts[:, t], reduction="none").mean(dim=-1)
            if m_t is not None:
                m_denom = m_t.sum().clamp_min(1.0)
                l_c = (c_bce_raw * m_t).sum() / m_denom
            else:
                l_c = c_bce_raw.mean()

            if has_term_sup:
                ref_t = RefFrame(
                    joint_pos=ref_jpos[:, t],
                    joint_vel=ref_jvel[:, t],
                    body_pos_w=ref_bpos[:, t],
                    body_quat_w=ref_bquat[:, t],
                    body_lin_vel_w=ref_bv[:, t],
                    body_ang_vel_w=ref_bw[:, t],
                    obj_pos_w=ref_opos[:, t],
                    obj_quat_w=ref_oquat[:, t],
                    obj_lin_vel_w=ref_ov[:, t],
                    obj_ang_vel_w=ref_ow[:, t],
                    contact_label=ref_contact[:, t],
                    body_rotmat_w=ref_brot[:, t] if ref_brot is not None else None,
                    obj_rotmat_w=ref_orot[:, t] if ref_orot is not None else None,
                    anc_pg_z_ref=ref_anc_pg_z[:, t] if ref_anc_pg_z is not None else None,
                )
                # Detach `s_for_term` so binary classification BCE never distorts physical dynamics `delta_head`!
                s_for_term = (
                    torch.where((m_t > 0.5).unsqueeze(-1), s_pred, s_init) if m_t is not None else s_pred
                ).detach()
                t_logit = self._raw_world_model.predict_termination_logit(self.task, s_for_term, ref_t)
                t_bce_raw = F.binary_cross_entropy_with_logits(t_logit, terminated[:, t], reduction="none")
                if m_t is not None:
                    l_t = (t_bce_raw * m_t).sum() / m_t.sum().clamp_min(1.0)
                else:
                    l_t = t_bce_raw.mean()
                loss_term_sum = loss_term_sum + l_t

            loss_state_sum = loss_state_sum + l_s
            loss_contact_sum = loss_contact_sum + l_c
            if m_t is not None:
                s_cur = torch.where((m_t > 0.5).unsqueeze(-1), s_pred, s_init)
            else:
                s_cur = s_pred

        denom_k = float(eff_k)
        total_loss = (
            loss_state_sum
            + self.cfg.wm_term_loss_weight * loss_term_sum
            + self.cfg.wm_contact_loss_weight * loss_contact_sum
        ) / denom_k
        c_avg = (loss_contact_sum / denom_k).detach()
        t_avg = (loss_term_sum / denom_k).detach()
        return (
            total_loss,
            c_avg,
            t_avg,
            last_metrics["wm/loss_robot"],
            last_metrics["wm/loss_obj"],
            last_metrics["wm/pos_err_mm"],
            last_metrics["wm/obj_err_mm"],
        )

    def update_world_model(self) -> dict[str, float]:
        if self.replay.size < 2:
            return {}

        self.world_model.train()
        agg_tensors: dict[str, Tensor] = {}
        k_req = self.cfg.wm_seq_len
        actual_updates = 0

        for _ in range(self.cfg.wm_updates_per_iter):
            batch = self.replay.sample_wm_sequences(self.cfg.wm_batch_size, seq_len=k_req)
            if batch is None:
                continue
            B_w, eff_k = int(batch.actions.shape[0]), int(batch.actions.shape[1])

            with torch.no_grad():
                rc_flat = self.bridge.motion_ref.get_frame(
                    batch.motion_ids.reshape(-1), batch.time_steps.reshape(-1)
                )
                ref_jpos = rc_flat.joint_pos.unflatten(0, (B_w, eff_k))
                ref_jvel = rc_flat.joint_vel.unflatten(0, (B_w, eff_k))
                ref_bpos = rc_flat.body_pos_w.unflatten(0, (B_w, eff_k))
                ref_bquat = rc_flat.body_quat_w.unflatten(0, (B_w, eff_k))
                ref_brot = (
                    rc_flat.body_rotmat_w.unflatten(0, (B_w, eff_k))
                    if rc_flat.body_rotmat_w is not None
                    else None
                )
                ref_bv = rc_flat.body_lin_vel_w.unflatten(0, (B_w, eff_k))
                ref_bw = rc_flat.body_ang_vel_w.unflatten(0, (B_w, eff_k))
                ref_opos = rc_flat.obj_pos_w.unflatten(0, (B_w, eff_k))
                ref_oquat = rc_flat.obj_quat_w.unflatten(0, (B_w, eff_k))
                ref_orot = (
                    rc_flat.obj_rotmat_w.unflatten(0, (B_w, eff_k))
                    if rc_flat.obj_rotmat_w is not None
                    else None
                )
                ref_ov = rc_flat.obj_lin_vel_w.unflatten(0, (B_w, eff_k))
                ref_ow = rc_flat.obj_ang_vel_w.unflatten(0, (B_w, eff_k))
                ref_contact = rc_flat.contact_label.unflatten(0, (B_w, eff_k))
                ref_anc_pg_z = (
                    rc_flat.anc_pg_z_ref.unflatten(0, (B_w, eff_k))
                    if rc_flat.anc_pg_z_ref is not None
                    else None
                )

            loss_fn = self._wm_loss_fn if eff_k == k_req else self._wm_window_loss_core
            total_loss, c_avg, t_avg, l_rob, l_obj, pos_mm, obj_mm = loss_fn(
                batch.s_init,
                batch.actions,
                batch.next_states,
                batch.contacts,
                batch.xi,
                batch.mask,
                batch.terminated,
                ref_jpos,
                ref_jvel,
                ref_bpos,
                ref_bquat,
                ref_brot,
                ref_bv,
                ref_bw,
                ref_opos,
                ref_oquat,
                ref_orot,
                ref_ov,
                ref_ow,
                ref_contact,
                ref_anc_pg_z,
                batch.prev_actions,
            )

            loss_val = float(total_loss.detach().item())
            guard = float(self.cfg.wm_loss_guard)
            wm_ema_floor = 0.05
            is_nonfinite = not math.isfinite(loss_val)
            is_spike = is_nonfinite or (
                guard > 0.0
                and self._wm_loss_ema is not None
                and self._wm_guard_steps >= 20
                and self._wm_consec_skips < 4
                and loss_val > guard * max(self._wm_loss_ema, wm_ema_floor)
            )
            if is_spike:
                self.wm_opt.zero_grad(set_to_none=True)
                if not is_nonfinite:
                    self._wm_consec_skips += 1
                    capped = min(loss_val, 2.0 * max(self._wm_loss_ema or wm_ema_floor, wm_ema_floor))
                    self._wm_loss_ema = 0.95 * float(self._wm_loss_ema) + 0.05 * capped
                agg_tensors["wm/spike_skips"] = agg_tensors.get(
                    "wm/spike_skips", torch.zeros((), device=self.device)
                ) + 1.0
            else:
                self.wm_opt.zero_grad(set_to_none=True)
                total_loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self._raw_world_model.parameters(), self.cfg.max_grad_norm)
                if torch.isfinite(grad_norm):
                    if self.cfg.grad_value_clip > 0.0:
                        nn.utils.clip_grad_value_(self._raw_world_model.parameters(), self.cfg.grad_value_clip)
                    self.wm_opt.step()
                    self._wm_loss_ema = (
                        loss_val if self._wm_loss_ema is None else (0.98 * self._wm_loss_ema + 0.02 * loss_val)
                    )
                    self._wm_guard_steps += 1
                    self._wm_consec_skips = 0
                else:
                    self.wm_opt.zero_grad(set_to_none=True)
                agg_tensors["wm/spike_skips"] = agg_tensors.get(
                    "wm/spike_skips", torch.zeros((), device=self.device)
                )

            actual_updates += 1
            for key, val in (
                ("wm/total_loss", total_loss.detach()),
                ("wm/contact_bce", c_avg),
                ("wm/term_bce", t_avg),
                ("wm/loss_robot", l_rob),
                ("wm/loss_obj", l_obj),
                ("wm/pos_err_mm", pos_mm),
                ("wm/obj_err_mm", obj_mm),
            ):
                agg_tensors[key] = agg_tensors.get(key, torch.zeros_like(val)) + val

        if actual_updates == 0:
            return {}
        denom = float(actual_updates)
        return {key: float((val / denom).item()) for key, val in agg_tensors.items()}

    # ------------------------------------------------------------------
    # Phase 3: Ensemble Critic Update
    # ------------------------------------------------------------------

    def _step_critic_with_guard(self, loss_tensor: Tensor) -> bool:
        """Step `critic_opt` unless `loss_tensor` exceeds `critic_loss_guard * max(ema, 0.15)` (with deadlock escape)."""
        loss_val = float(loss_tensor.detach().item())
        guard = float(self.cfg.critic_loss_guard)
        crit_ema_floor = 0.15
        is_nonfinite = not math.isfinite(loss_val)
        is_spike = is_nonfinite or (
            guard > 0.0
            and self._critic_loss_ema is not None
            and self._critic_guard_steps >= 20
            and self._critic_consec_skips < 4
            and loss_val > guard * max(self._critic_loss_ema, crit_ema_floor)
        )
        if is_spike:
            self.critic_opt.zero_grad(set_to_none=True)
            if not is_nonfinite:
                self._critic_consec_skips += 1
                capped = min(loss_val, 2.0 * max(self._critic_loss_ema or crit_ema_floor, crit_ema_floor))
                self._critic_loss_ema = 0.95 * float(self._critic_loss_ema) + 0.05 * capped
            return False
        self.critic_opt.zero_grad(set_to_none=True)
        loss_tensor.backward()
        grad_norm = nn.utils.clip_grad_norm_(self._raw_critic.parameters(), self.cfg.max_grad_norm)
        if torch.isfinite(grad_norm):
            if self.cfg.grad_value_clip > 0.0:
                nn.utils.clip_grad_value_(self._raw_critic.parameters(), self.cfg.grad_value_clip)
            self.critic_opt.step()
            self._critic_loss_ema = (
                loss_val if self._critic_loss_ema is None else (0.98 * self._critic_loss_ema + 0.02 * loss_val)
            )
            self._critic_guard_steps += 1
            self._critic_consec_skips = 0
            return True
        self.critic_opt.zero_grad(set_to_none=True)
        return False

    def update_critic(self, critic_obs_flat: Tensor, returns_flat: Tensor) -> dict[str, float]:
        ldev = self.learner_device
        use_nb = (ldev.type == "cuda") and (self.device.type == "cuda")
        if critic_obs_flat.device != ldev:
            critic_obs_flat = critic_obs_flat.to(ldev, non_blocking=use_nb)
        if returns_flat.device != ldev:
            returns_flat = returns_flat.to(ldev, non_blocking=use_nb)
        self.critic.train()
        total_samples = critic_obs_flat.shape[0]
        mb_size = max(64, total_samples // self.cfg.critic_minibatches)
        loss_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        n_steps = 0
        spike_skips = 0
        v_min, v_max = self.cfg.value_clip_range
        ret_targets = returns_flat.clamp(v_min, v_max) if self.cfg.value_clip_raw else returns_flat

        for _ in range(self.cfg.critic_epochs):
            perm = torch.randperm(total_samples, device=ldev)
            for start in range(0, total_samples, mb_size):
                idx = perm[start : start + mb_size]
                obs_mb = critic_obs_flat[idx]
                ret_mb = ret_targets[idx]

                # `value_clip_raw`: targets are bounded to [v_min, v_max], raw `preds` stay unclipped for pullback grad
                preds = self._raw_critic.forward_all(obs_mb, update_rms=False)  # (H_heads, B)
                target = ret_mb.unsqueeze(0).expand_as(preds)
                loss = F.smooth_l1_loss(preds, target, beta=1.0)
                if not self._step_critic_with_guard(loss):
                    spike_skips += 1

                loss_accum = loss_accum + loss.detach()
                n_steps += 1

        return {
            "critic/loss": float((loss_accum / float(max(1, n_steps))).item()),
            "critic/spike_skips": float(spike_skips),
        }

    # ------------------------------------------------------------------
    # Phase 4: 32-Step Differentiable World-Model BPTT (+ Tracker BC)
    # ------------------------------------------------------------------

    def _img_step_core(
        self,
        s_cur: Tensor,
        prev_a: Tensor,
        fk_tpos: Tensor,
        fk_tmat: Tensor,
        fk_tvel: Tensor,
        fk_tang: Tensor,
        fk_cpos: Tensor,
        fk_cvel: Tensor,
        fk_rmat: Tensor,
        prev_res: Tensor,
        prev2_res: Tensor,
        step0_flag: Tensor,
        step_ge2_flag: Tensor,
        feet_air_cur: Tensor,
        prev_feet_gnd: Tensor,
        t_cur: Tensor,
        xi: Tensor,
        ref_jpos: Tensor,
        ref_jvel: Tensor,
        ref_bpos: Tensor,
        ref_bquat: Tensor,
        ref_brot: Tensor | None,
        ref_bv: Tensor,
        ref_bw: Tensor,
        ref_opos: Tensor,
        ref_oquat: Tensor,
        ref_ov: Tensor,
        ref_ow: Tensor,
        ref_contact: Tensor,
        ref_o2b_pos: Tensor | None,
        ref_o2b_rot: Tensor | None,
        ref_anc_pg_z: Tensor | None,
        fut_jpos: Tensor,
        fut_jvel: Tensor,
        fut_anc_pos: Tensor,
        fut_anc_quat: Tensor,
        fut_obj_pos: Tensor,
        fut_obj_quat: Tensor,
        fut_obj_v: Tensor,
        fut_obj_w: Tensor,
        hist_ang: Tensor | None = None,
        hist_q: Tensor | None = None,
        hist_qd: Tensor | None = None,
        hist_act: Tensor | None = None,
        hist_grav: Tensor | None = None,
        t_fut_jpos: Tensor | None = None,
        t_fut_jvel: Tensor | None = None,
        t_fut_anc_pos: Tensor | None = None,
        t_fut_anc_quat: Tensor | None = None,
        t_fut_obj_pos: Tensor | None = None,
        t_fut_obj_quat: Tensor | None = None,
        t_fut_obj_v: Tensor | None = None,
        t_fut_obj_w: Tensor | None = None,
        ref_orot: Tensor | None = None,
        fut_anc_rot: Tensor | None = None,
        fut_obj_rot: Tensor | None = None,
        t_fut_anc_rot: Tensor | None = None,
        t_fut_obj_rot: Tensor | None = None,
        action_delay_mask: Tensor | None = None,
        prev2_a: Tensor | None = None,
        action_delay2_mask: Tensor | None = None,
        prev_exec_a: Tensor | None = None,
        pre_z: Tensor | None = None,
        skip_step_reward: bool = False,
        grav_bias: Tensor | None = None,
        cam_delayed_9: Tensor | None = None,
        cam_w0: Tensor | None = None,
        cam_bias_9: Tensor | None = None,
        cam_occ_mask: Tensor | None = None,
    ) -> tuple[Any, ...]:
        """Single branchless 50Hz imagination step (policy + WM + FK + optional reward), ready for torch.compile."""
        l_fk = self._learner_fk
        l_task = self._learner_task
        l_wm = self._learner_world_model
        l_zero = self._learner_zero_scalar
        anc_i = l_fk.anchor_tracked_idx
        fk_cur = FKResult(
            tracked_pos_w=fk_tpos,
            tracked_rotmat_w=fk_tmat,
            tracked_quat_w=None,
            tracked_lin_vel_w=fk_tvel,
            tracked_ang_vel_w=fk_tang,
            contact_pos_w=fk_cpos,
            contact_lin_vel_w=fk_cvel,
            anchor_pos_w=fk_tpos[:, anc_i],
            anchor_quat_w=None,
            anchor_rotmat_w=fk_tmat[:, anc_i],
            anchor_lin_vel_w=fk_tvel[:, anc_i],
            anchor_ang_vel_w=fk_tang[:, anc_i],
            root_rotmat_w=fk_rmat,
        )
        ref_cur = RefFrame(
            joint_pos=ref_jpos,
            joint_vel=ref_jvel,
            body_pos_w=ref_bpos,
            body_quat_w=ref_bquat,
            body_lin_vel_w=ref_bv,
            body_ang_vel_w=ref_bw,
            obj_pos_w=ref_opos,
            obj_quat_w=ref_oquat,
            obj_lin_vel_w=ref_ov,
            obj_ang_vel_w=ref_ow,
            contact_label=ref_contact,
            body_rotmat_w=ref_brot,
            obj_rotmat_w=ref_orot,
            o2b_pos_ref=ref_o2b_pos,
            o2b_rotmat_ref=ref_o2b_rot,
            anc_pg_z_ref=ref_anc_pg_z,
        )
        ref_fut_cur = RefFutureWindow(
            joint_pos=fut_jpos,
            joint_vel=fut_jvel,
            anchor_pos_w=fut_anc_pos,
            anchor_quat_w=fut_anc_quat,
            obj_pos_w=fut_obj_pos,
            obj_quat_w=fut_obj_quat,
            obj_lin_vel_w=fut_obj_v,
            obj_ang_vel_w=fut_obj_w,
            anchor_rotmat_w=fut_anc_rot,
            obj_rotmat_w=fut_obj_rot,
        )

        # Compute current object rotation matrix once and reuse across obs + Teacher + WM features
        R_obj_cur = quat_to_rotmat(s_cur[..., 74:78])

        is_tracker = self.stage == "tracker"
        cam_now_9: Tensor | None = None
        if is_tracker:
            hist_cur = TrackerHistoryState(
                base_ang_vel=hist_ang,
                joint_pos_rel=hist_q,
                joint_vel_rel=hist_qd,
                actions=hist_act,
                project_gravity=hist_grav,
                is_noisy=True,
            )
            with torch.no_grad():
                obs_crit_cur = l_task.build_privileged_obs(
                    s_cur.detach(), prev_a.detach(), ref_fut_cur, fk_res=fk_cur, xi=xi, obj_rotmat_w=R_obj_cur.detach()
                )
            override_obj_9: Tensor | None = None
            if cam_delayed_9 is not None or cam_bias_9 is not None or cam_occ_mask is not None:
                cam_now_9 = l_task.raw_camera_obj_9(
                    s_cur, fk_res=fk_cur, obj_rotmat_w=R_obj_cur, cam_bias_9=cam_bias_9, add_jitter=True
                )
                if cam_delayed_9 is not None:
                    override_obj_9 = (
                        cam_delayed_9
                        if cam_w0 is None
                        else (cam_w0 * cam_now_9 + (1.0 - cam_w0) * cam_delayed_9)
                    )
                else:
                    override_obj_9 = cam_now_9
                if cam_occ_mask is not None:
                    fk_pos_b, fk_ori_6d = l_task.estimate_box_pose_b_from_palms(fk_cur)
                    fk_obj_9 = torch.cat([fk_pos_b, fk_ori_6d], dim=-1)
                    box_dist_b = (s_cur[..., 71:74] - fk_cur.anchor_pos_w).norm(dim=-1, keepdim=True)
                    use_fk_fb = (
                        cam_occ_mask
                        * (ref_contact.float().reshape(-1, 1) > 0.5).float()
                        * (box_dist_b < 0.36).float()
                    )
                    override_obj_9 = use_fk_fb * fk_obj_9 + (1.0 - use_fk_fb) * override_obj_9

            if pre_z is not None and isinstance(self._raw_policy, EncDecSuperMimicPolicy):
                state_474 = l_task.build_tracker_state_obs(
                    s_cur,
                    hist_cur,
                    fk_res=fk_cur,
                    add_noise=True,
                    obj_rotmat_w=R_obj_cur,
                    override_obj_9=override_obj_9,
                )
                a_mean, res_cur = self._raw_policy.forward_from_latent(pre_z, state_474, q_ref=ref_jpos)
            else:
                cmd_36 = ref_cur.tracker_command_36()
                obs_pol = l_task.build_tracker_obs(
                    s_cur,
                    cmd_36,
                    hist_cur,
                    fk_res=fk_cur,
                    add_noise=True,
                    obj_rotmat_w=R_obj_cur,
                    override_obj_9=override_obj_9,
                )
                a_mean, res_cur = self._raw_policy.forward_mean_and_residual(obs_pol, update_rms=False)
        else:
            obs_pol = l_task.build_privileged_obs(
                s_cur, prev_a, ref_fut_cur, fk_res=fk_cur, xi=xi, obj_rotmat_w=R_obj_cur
            )
            obs_crit_cur = obs_pol.detach()
            a_mean, res_cur = self._raw_policy.forward_mean_and_residual(obs_pol, update_rms=False)
        a_cur = a_mean

        if self.teacher_policy is not None:
            t_fut_win = (
                RefFutureWindow(
                    joint_pos=t_fut_jpos,
                    joint_vel=t_fut_jvel,
                    anchor_pos_w=t_fut_anc_pos,
                    anchor_quat_w=t_fut_anc_quat,
                    obj_pos_w=t_fut_obj_pos,
                    obj_quat_w=t_fut_obj_quat,
                    obj_lin_vel_w=t_fut_obj_v,
                    obj_ang_vel_w=t_fut_obj_w,
                    anchor_rotmat_w=t_fut_anc_rot,
                    obj_rotmat_w=t_fut_obj_rot,
                )
                if t_fut_jpos is not None
                else ref_fut_cur
            )
            with torch.no_grad():
                obs_teacher = l_task.build_privileged_obs(
                    s_cur, prev_a, t_fut_win, fk_res=fk_cur, xi=xi, obj_rotmat_w=R_obj_cur
                )
                a_teacher = self.teacher_policy.act_inference(obs_teacher)
            raw_bc = ((a_mean - a_teacher) ** 2).mean(dim=-1)
            if l_task.stand_still_weight > 0.0:
                bc_gate = ((torch.sqrt((ref_jvel ** 2).sum(dim=-1) + 1e-8) - 0.08) / 0.12).clamp(0.0, 1.0)
                step_bc = raw_bc * bc_gate
            else:
                step_bc = raw_bc
            has_d1 = action_delay_mask is not None
            has_d2 = (action_delay2_mask is not None) and (prev2_a is not None)
            if has_d1 or has_d2:
                # Teacher (Refiner) is zero-delay; mask BC on 1/2-step-delayed rollouts so BPTT learns lead compensation
                zero_delay_mask = (
                    (1.0 - action_delay_mask - action_delay2_mask).clamp_min(0.0)
                    if (has_d1 and has_d2)
                    else (1.0 - (action_delay_mask if has_d1 else action_delay2_mask))
                )
                step_bc = step_bc * zero_delay_mask.squeeze(-1)
        else:
            step_bc = l_zero

        if getattr(self._raw_policy, "use_ref_residual", False):
            rate_diff = res_cur - prev_res
        else:
            # PartyMimic `rate_ref`: when policy outputs full action, exempt the reference motion's joint velocity!
            ref_da = (ref_jvel * l_task.step_dt) / l_fk.action_scale.clamp_min(1e-4).unsqueeze(0)
            rate_diff = (res_cur - prev_res) - ref_da
        step_res_rate = (rate_diff ** 2).sum(dim=-1) * (1.0 - step0_flag)
        step_res_jerk = ((res_cur - 2.0 * prev_res + prev2_res) ** 2).sum(dim=-1) * step_ge2_flag
        next_prev2_res = prev_res
        next_prev_res = res_cur * (1.0 - step0_flag) + res_cur.detach() * step0_flag

        # Causal 0/1/2-step (0/20/40ms) actuator delay: WM stays strictly Markovian on executed `a_exec`,
        # while `prev_a` & `prev2_a` stay differentiable so gradients from `s_{t+2}/s_{t+3}` train lead compensation.
        has_d1_exec = action_delay_mask is not None
        has_d2_exec = (action_delay2_mask is not None) and (prev2_a is not None)
        if has_d1_exec and has_d2_exec:
            w0 = (1.0 - action_delay_mask - action_delay2_mask).clamp_min(0.0)
            a_exec = w0 * a_cur + action_delay_mask * prev_a + action_delay2_mask * prev2_a
        elif has_d1_exec:
            a_exec = (1.0 - action_delay_mask) * a_cur + action_delay_mask * prev_a
        elif has_d2_exec:
            a_exec = (1.0 - action_delay2_mask) * a_cur + action_delay2_mask * prev2_a
        else:
            a_exec = a_cur
        if float(self.cfg.imag_loco_noise_std) > 0.0:
            a_exec = l_task.apply_imag_loco_noise(a_exec, ref_bpos[:, 0, 2], self.cfg.imag_loco_noise_std)
        wm_prev_a = prev_a if prev_exec_a is None else prev_exec_a
        s_next, c_logits = l_wm.step(
            l_task,
            s_cur,
            a_exec,
            xi,
            fk_res=fk_cur,
            obj_rotmat_w=R_obj_cur,
            update_rms=False,
            prev_raw_action=wm_prev_a,
        )
        fk_next = l_task.run_fk(s_next, with_quat=False, with_anchor_quat=False)

        if skip_step_reward:
            curr_feet_gnd = torch.sigmoid(c_logits[:, 2:4])
            next_feet_air_time = (feet_air_cur + l_task.step_dt) * (1.0 - curr_feet_gnd)
            r_step = l_zero
            p_term = l_zero
            step_obj_rew = l_zero
        else:
            r_step, p_term_analytic, r_info = l_task.compute_reward_and_termination(
                s_prev=s_cur,
                s_next=s_next,
                raw_action=a_cur,
                prev_raw_action=prev_a,
                ref_cur=ref_cur,
                contact_logits=c_logits,
                fk_next=fk_next,
                xi=xi,
                feet_air_time=feet_air_cur,
                prev_feet_gnd=prev_feet_gnd,
                time_steps=t_cur,
                imagination_shaping=True,
            )
            t_mode = self._effective_term_mode()
            if t_mode == "analytic":
                p_term = p_term_analytic
            else:
                term_logit = l_wm.predict_termination_logit(
                    l_task, s_next, ref_cur, fk_next=fk_next
                )
                p_learned = torch.sigmoid(term_logit)
                p_term = torch.maximum(p_learned, p_term_analytic) if t_mode == "hybrid" else p_learned
            next_feet_air_time = r_info["next_feet_air_time"]
            curr_feet_gnd = r_info["curr_feet_gnd"]
            step_obj_rew = r_info["rew/tracking_obj"].mean()

        if is_tracker:
            hist_next = l_task.advance_tracker_history(
                hist_cur,
                s_next,
                a_cur,
                xi=xi,
                root_rotmat_w=fk_next.root_rotmat_w,
                add_noise=True,
                grav_bias=grav_bias,
            )
            h_ang_n: Tensor | None = hist_next.base_ang_vel
            h_q_n: Tensor | None = hist_next.joint_pos_rel
            h_qd_n: Tensor | None = hist_next.joint_vel_rel
            h_act_n: Tensor | None = hist_next.actions
            h_grav_n: Tensor | None = hist_next.project_gravity
        else:
            h_ang_n = h_q_n = h_qd_n = h_act_n = h_grav_n = None

        alpha = self.cfg.bptt_grad_decay
        if alpha < 1.0 - 1e-6:
            s_next_scaled = s_next * alpha + s_next.detach() * (1.0 - alpha)
            fk_next_scaled = fk_next.scale_grad(alpha, anc_i)
        else:
            s_next_scaled = s_next
            fk_next_scaled = fk_next

        return (
            s_next,
            s_next_scaled,
            fk_next_scaled.tracked_pos_w,
            fk_next_scaled.tracked_rotmat_w,
            fk_next_scaled.tracked_lin_vel_w,
            fk_next_scaled.tracked_ang_vel_w,
            fk_next_scaled.contact_pos_w,
            fk_next_scaled.contact_lin_vel_w,
            fk_next_scaled.root_rotmat_w,
            a_cur,
            next_prev_res,
            next_prev2_res,
            next_feet_air_time,
            curr_feet_gnd,
            r_step,
            p_term,
            step_bc,
            step_res_rate,
            step_res_jerk,
            step_obj_rew,
            h_ang_n,
            h_q_n,
            h_qd_n,
            h_act_n,
            h_grav_n,
            obs_crit_cur,
            a_exec,
            c_logits,
            cam_now_9,
        )

    def _batch_reward_and_term_core(
        self,
        s_prev_hb: Tensor,
        s_next_hb: Tensor,
        a_cur_hb: Tensor,
        prev_a_hb: Tensor,
        c_logits_hb: Tensor,
        fk_tpos_hb: Tensor,
        fk_tmat_hb: Tensor,
        fk_tvel_hb: Tensor,
        fk_tang_hb: Tensor,
        fk_cpos_hb: Tensor,
        fk_cvel_hb: Tensor,
        fk_rmat_hb: Tensor,
        air_before_hb: Tensor,
        pfg_before_hb: Tensor,
        t_cur_hb: Tensor,
        xi_hb: Tensor,
        ref_jpos_hb: Tensor,
        ref_jvel_hb: Tensor,
        ref_bpos_hb: Tensor,
        ref_bquat_hb: Tensor,
        ref_brot_hb: Tensor | None,
        ref_bv_hb: Tensor,
        ref_bw_hb: Tensor,
        ref_opos_hb: Tensor,
        ref_oquat_hb: Tensor,
        ref_orot_hb: Tensor | None,
        ref_ov_hb: Tensor,
        ref_ow_hb: Tensor,
        ref_contact_hb: Tensor,
        ref_o2b_pos_hb: Tensor | None,
        ref_o2b_rot_hb: Tensor | None,
        ref_anc_pg_z_hb: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate all 20+ SUGAR rewards & termination probabilities across `(H * B)` in ONE vectorized call."""
        l_fk = self._learner_fk
        l_task = self._learner_task
        l_wm = self._learner_world_model
        anc_i = l_fk.anchor_tracked_idx
        fk_hb = FKResult(
            tracked_pos_w=fk_tpos_hb,
            tracked_rotmat_w=fk_tmat_hb,
            tracked_quat_w=None,
            tracked_lin_vel_w=fk_tvel_hb,
            tracked_ang_vel_w=fk_tang_hb,
            contact_pos_w=fk_cpos_hb,
            contact_lin_vel_w=fk_cvel_hb,
            anchor_pos_w=fk_tpos_hb[:, anc_i],
            anchor_quat_w=None,
            anchor_rotmat_w=fk_tmat_hb[:, anc_i],
            anchor_lin_vel_w=fk_tvel_hb[:, anc_i],
            anchor_ang_vel_w=fk_tang_hb[:, anc_i],
            root_rotmat_w=fk_rmat_hb,
        )
        ref_hb = RefFrame(
            joint_pos=ref_jpos_hb,
            joint_vel=ref_jvel_hb,
            body_pos_w=ref_bpos_hb,
            body_quat_w=ref_bquat_hb,
            body_lin_vel_w=ref_bv_hb,
            body_ang_vel_w=ref_bw_hb,
            obj_pos_w=ref_opos_hb,
            obj_quat_w=ref_oquat_hb,
            obj_lin_vel_w=ref_ov_hb,
            obj_ang_vel_w=ref_ow_hb,
            contact_label=ref_contact_hb,
            body_rotmat_w=ref_brot_hb,
            obj_rotmat_w=ref_orot_hb,
            o2b_pos_ref=ref_o2b_pos_hb,
            o2b_rotmat_ref=ref_o2b_rot_hb,
            anc_pg_z_ref=ref_anc_pg_z_hb,
        )
        r_hb, p_term_analytic, r_info = l_task.compute_reward_and_termination(
            s_prev=s_prev_hb,
            s_next=s_next_hb,
            raw_action=a_cur_hb,
            prev_raw_action=prev_a_hb,
            ref_cur=ref_hb,
            contact_logits=c_logits_hb,
            fk_next=fk_hb,
            xi=xi_hb,
            feet_air_time=air_before_hb,
            prev_feet_gnd=pfg_before_hb,
            time_steps=t_cur_hb,
            imagination_shaping=True,
        )
        t_mode = self._effective_term_mode()
        if t_mode == "analytic":
            p_term_hb = p_term_analytic
        else:
            term_logit = l_wm.predict_termination_logit(
                l_task, s_next_hb, ref_hb, fk_next=fk_hb
            )
            p_learned = torch.sigmoid(term_logit)
            p_term_hb = torch.maximum(p_learned, p_term_analytic) if t_mode == "hybrid" else p_learned
        return r_hb, p_term_hb, r_info["rew/tracking_obj"].mean()

    def _clip_and_step_opt(self, module: nn.Module, opt: torch.optim.Optimizer) -> Tensor:
        """Direction-preserving gradient clip: global norm clip FIRST, non-finite fuse, value clamp SECOND."""
        grad_norm = nn.utils.clip_grad_norm_(module.parameters(), self.cfg.max_grad_norm)
        if torch.isfinite(grad_norm):
            if self.cfg.grad_value_clip > 0.0:
                nn.utils.clip_grad_value_(module.parameters(), self.cfg.grad_value_clip)
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
        return grad_norm

    def _fit_critic_on_imagined_rollout(
        self,
        crit_obs_seq: Tensor,
        obs_tail: Tensor,
        rew_seq: Tensor,
        p_term_seq: Tensor,
        traj_done_seq: Tensor,
        done_v_seq: Tensor,
    ) -> Tensor:
        """Train Critic on detached H-step imagined trajectory via SuperMimic Eq. 3 lambda-returns."""
        ldev = self.learner_device
        H_steps, B_mb, _ = crit_obs_seq.shape
        with torch.no_grad():
            alive_mask = torch.ones((H_steps, B_mb), dtype=torch.bool, device=ldev)
            cur_alive = torch.ones(B_mb, dtype=torch.bool, device=ldev)
            for tau in range(H_steps):
                alive_mask[tau] = cur_alive
                cur_alive = cur_alive & (~traj_done_seq[tau])

            valid_obs_for_rms = crit_obs_seq[alive_mask]

            v_all = self.critic(
                crit_obs_seq.reshape(H_steps * B_mb, -1), update_rms=False, pessimistic=False
            ).reshape(H_steps, B_mb)
            v_tail = self.critic(obs_tail, update_rms=False, pessimistic=False)

            lam_returns = torch.empty((H_steps, B_mb), dtype=torch.float32, device=ldev)
            R_next = v_tail
            gamma = self.cfg.gamma
            lam = self.cfg.lam
            for tau in range(H_steps - 1, -1, -1):
                v_next = v_tail if tau == H_steps - 1 else v_all[tau + 1]
                cont_target = (1.0 - lam) * v_next + lam * R_next
                boot_target = torch.where(traj_done_seq[tau], done_v_seq[tau], cont_target)
                R_cur = rew_seq[tau] + gamma * (1.0 - p_term_seq[tau]) * boot_target
                lam_returns[tau] = R_cur
                R_next = R_cur

            obs_flat = crit_obs_seq[alive_mask]
            v_min, v_max = self.cfg.value_clip_range
            ret_raw = lam_returns[alive_mask]
            ret_flat = ret_raw.clamp(v_min, v_max) if self.cfg.value_clip_raw else ret_raw

        if obs_flat.shape[0] == 0:
            return self._learner_zero_scalar

        self.critic.train()
        total_n = obs_flat.shape[0]
        mb_sz = max(64, total_n // max(1, self.cfg.critic_minibatches))
        c_loss_sum = torch.zeros((), dtype=torch.float32, device=ldev)
        c_steps = 0
        c_did_step = 0
        for _ in range(max(1, self.cfg.critic_epochs)):
            perm = torch.randperm(total_n, device=ldev)
            for s_i in range(0, total_n, mb_sz):
                idx = perm[s_i : s_i + mb_sz]
                preds = self._raw_critic.forward_all(obs_flat[idx], update_rms=False)
                target = ret_flat[idx].unsqueeze(0).expand_as(preds)
                loss_c = F.smooth_l1_loss(preds, target, beta=1.0)
                if self._step_critic_with_guard(loss_c):
                    c_did_step += 1
                c_loss_sum = c_loss_sum + loss_c.detach()
                c_steps += 1
        # Advance Critic `obs_rms` ONLY when weights actually stepped (prevents RMS drift during guard skips!)
        if c_did_step > 0 and valid_obs_for_rms.shape[0] >= 2:
            with torch.no_grad():
                self._raw_critic.obs_rms.update(valid_obs_for_rms)
        self.critic.eval()
        return c_loss_sum / float(max(1, c_steps))

    def _update_policy_unified_depth(self, iteration: int) -> dict[str, float]:
        """Single-stage SuperVisualMimic-style 32-step WM-BPTT + Latent BC for `MultiEncoderDepthPolicy`."""
        ldev = self.learner_device
        l_fk = self._learner_fk
        l_task = self._learner_task
        l_replay = self._learner_replay
        l_wm = self._learner_world_model
        l_mref = self._learner_motion_ref
        l_cam = self._learner_depth_cam
        assert isinstance(self._raw_policy, MultiEncoderDepthPolicy) and l_cam is not None

        if l_replay.size < 2:
            return {}
        if iteration < self.cfg.wm_warmup_iters:
            return {"policy/warmup_skip": 1.0}

        self.policy.train()
        l_wm.eval()
        self.critic.eval()
        _freeze_params(l_wm, True)
        _freeze_params(self._raw_critic, True)

        H = self.cfg.imagination_horizon
        K = l_mref.future_frames
        v_min, v_max = self.cfg.value_clip_range
        has_slice_api = hasattr(l_mref, "get_imagination_slice")
        num_mb = max(1, int(self.cfg.imag_microbatches))
        mb_batch_size = max(1, self.cfg.policy_batch_size // num_mb)
        anchor_frac = self.current_anchor_frac(iteration)
        lbc_w = float(self.cfg.latent_bc_weight)

        ret_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        lbc_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        surv_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        obj_rew_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        res_jerk_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        sym_loss_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        load_jerk_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        aux_load_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        img_crit_loss_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        img_crit_updates = 0
        aux_load_w = float(self.cfg.aux_load_weight)

        try:
            for _ in range(self.cfg.policy_updates_per_iter):
                self.policy_opt.zero_grad(set_to_none=True)
                cached_rollouts: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] = []
                mb_ret_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_lbc_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_surv_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_obj_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_jerk_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_sym_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_ljerk_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_aux_sum = torch.zeros((), dtype=torch.float32, device=ldev)

                for _mb_i in range(num_mb):
                    starts = l_replay.sample_imagination_starts(
                        mb_batch_size,
                        need_history=True,
                        frontier_frac=self.cfg.frontier_sample_frac,
                        motion_lengths=l_mref.lengths,
                        horizon=H,
                        history_len=self.cfg.history_len,
                    )
                    B = starts.states.shape[0]
                    anchor_n = int(round(B * anchor_frac))
                    depth_n = B - anchor_n

                    s_cur = starts.states
                    prev_a = starts.prev_actions
                    prev2_a = (
                        starts.hist_last_actions[:, -2]
                        if (starts.hist_last_actions is not None and starts.hist_last_actions.shape[1] >= 2)
                        else prev_a
                    )
                    m_ids = starts.motion_ids
                    t_0 = starts.time_steps
                    xi = starts.xi.clone()
                    feet_air_cur = starts.feet_air_time
                    prev_feet_gnd = (feet_air_cur <= 1e-4).float()

                    # Causal 0/1/2-step actuator delay (+ optional explicit delay channel in xi[:, 37])
                    p_d1, p_d2 = self.current_delay_probs(iteration)
                    if p_d1 > 0.0 or p_d2 > 0.0:
                        u_delay = torch.rand((B, 1), device=ldev)
                        d1_mask: Tensor | None = (u_delay < p_d1).float() if p_d1 > 0.0 else None
                        d2_mask: Tensor | None = (
                            ((u_delay >= p_d1) & (u_delay < (p_d1 + p_d2))).float() if p_d2 > 0.0 else None
                        )
                        if self.cfg.use_delay_xi and xi.shape[-1] >= XI_DELAY_DIM:
                            d_lvl = torch.zeros((B, 1), dtype=xi.dtype, device=ldev)
                            if d1_mask is not None:
                                d_lvl = d_lvl + 0.5 * d1_mask
                            if d2_mask is not None:
                                d_lvl = d_lvl + 1.0 * d2_mask
                            xi[:, XI_DELAY_DIM - 1] = d_lvl.squeeze(-1)
                    else:
                        d1_mask = None
                        d2_mask = None

                    grav_bias = (
                        (torch.rand((B, 3), device=ldev) * 2.0 - 1.0) * float(self.cfg.grav_bias_lim)
                        if float(self.cfg.grav_bias_lim) > 0.0
                        else None
                    )
                    hist_cur = l_task.init_tracker_history_from_states(
                        starts.hist_states,
                        starts.hist_last_actions,
                        xi=xi,
                        add_noise=True,
                        grav_bias=grav_bias,
                    )
                    fk_cur = l_task.run_fk(s_cur, with_quat=False, with_anchor_quat=False)

                    # Pre-fill lagged DepthPoseRing (+ temporal depth stack when stack_frames > 1) from true history
                    depth_ring: DepthPoseRing | None = None
                    depth_img_d0: Tensor | None = None
                    d_ctx: Any = None
                    if depth_n > 0:
                        d_ctx = l_cam.sample_episode_context(
                            depth_n,
                            fk_cur.anchor_pos_w[anchor_n:],
                            s_cur[anchor_n:, 71:74],
                            device=ldev,
                        )
                        depth_ring = DepthPoseRing(
                            depth_n,
                            l_cam,
                            lag_min=self.cfg.depth_lag_min,
                            lag_max=self.cfg.depth_lag_max,
                            zoh_period=self.cfg.depth_zoh_period,
                            stack_frames=self.cfg.depth_stack_frames,
                            stack_stride=self.cfg.depth_stack_stride,
                            device=ldev,
                        )
                        sync_ph = (
                            int(torch.randint(0, self.cfg.depth_zoh_period, (1,)).item())
                            if self.cfg.depth_zoh_period > 1
                            else 0
                        )
                        depth_img_d0 = depth_ring.seed_from_state_history(
                            l_task,
                            starts.hist_states[anchor_n:],
                            d_ctx,
                            sync_zoh_phase=sync_ph,
                        )

                    if has_slice_api:
                        ref_slice = l_mref.get_imagination_slice(m_ids, t_0, H, need_ref_cur=True)
                        done_taus = set(
                            torch.nonzero(ref_slice.traj_done.any(dim=0), as_tuple=False).flatten().tolist()
                        )
                    else:
                        ref_slice = None
                        done_taus = set()

                    def _bh_to_hb(t_bh: Tensor | None, slice_h: int) -> Tensor | None:
                        if t_bh is None:
                            return None
                        sub = t_bh[:, :slice_h].transpose(0, 1).contiguous()
                        return sub.reshape(slice_h * B, *sub.shape[2:])

                    if ref_slice is not None:
                        ref_jpos_hb = _bh_to_hb(ref_slice.fut_joint_pos, H)
                        ref_jvel_hb = _bh_to_hb(ref_slice.fut_joint_vel, H)
                        ref_bpos_hb = _bh_to_hb(ref_slice.body_pos_w, H)
                        ref_bquat_hb = _bh_to_hb(ref_slice.body_quat_w, H)
                        ref_brot_hb = _bh_to_hb(ref_slice.body_rotmat_w, H)
                        ref_bv_hb = _bh_to_hb(ref_slice.body_lin_vel_w, H)
                        ref_bw_hb = _bh_to_hb(ref_slice.body_ang_vel_w, H)
                        ref_opos_hb = _bh_to_hb(ref_slice.fut_obj_pos_w, H)
                        ref_oquat_hb = _bh_to_hb(ref_slice.fut_obj_quat_w, H)
                        ref_orot_hb = _bh_to_hb(ref_slice.fut_obj_rotmat_w, H)
                        ref_ov_hb = _bh_to_hb(ref_slice.fut_obj_lin_vel_w, H)
                        ref_ow_hb = _bh_to_hb(ref_slice.fut_obj_ang_vel_w, H)
                        ref_contact_hb = _bh_to_hb(ref_slice.contact_label, H)
                        ref_o2b_pos_hb = _bh_to_hb(ref_slice.o2b_pos_ref, H)
                        ref_o2b_rot_hb = _bh_to_hb(ref_slice.o2b_rotmat_ref, H)
                        ref_anc_pg_z_hb = _bh_to_hb(ref_slice.anc_pg_z_ref, H)
                    else:
                        tau_offs = torch.arange(H, device=ldev, dtype=t_0.dtype).unsqueeze(1)
                        t_hb_grid = (t_0.unsqueeze(0) + tau_offs).reshape(H * B)
                        m_hb_grid = m_ids.unsqueeze(0).expand(H, B).reshape(H * B)
                        rc_hb = l_mref.get_frame(m_hb_grid, t_hb_grid)
                        ref_jpos_hb, ref_jvel_hb = rc_hb.joint_pos, rc_hb.joint_vel
                        ref_bpos_hb, ref_bquat_hb, ref_brot_hb = rc_hb.body_pos_w, rc_hb.body_quat_w, rc_hb.body_rotmat_w
                        ref_bv_hb, ref_bw_hb = rc_hb.body_lin_vel_w, rc_hb.body_ang_vel_w
                        ref_opos_hb, ref_oquat_hb, ref_orot_hb = rc_hb.obj_pos_w, rc_hb.obj_quat_w, rc_hb.obj_rotmat_w
                        ref_ov_hb, ref_ow_hb = rc_hb.obj_lin_vel_w, rc_hb.obj_ang_vel_w
                        ref_contact_hb = rc_hb.contact_label
                        ref_o2b_pos_hb, ref_o2b_rot_hb, ref_anc_pg_z_hb = (
                            rc_hb.o2b_pos_ref, rc_hb.o2b_rotmat_ref, rc_hb.anc_pg_z_ref
                        )

                    if self.cfg.on_manifold_critic:
                        crit_obs_seq = torch.empty((H, B, PRIVILEGED_OBS_DIM), dtype=torch.float32, device=ldev)
                        rew_seq = torch.empty((H, B), dtype=torch.float32, device=ldev)
                        p_term_seq = torch.empty((H, B), dtype=torch.float32, device=ldev)
                        traj_done_seq = torch.zeros((H, B), dtype=torch.bool, device=ldev)
                        done_v_seq = torch.zeros((H, B), dtype=torch.float32, device=ldev)
                    else:
                        crit_obs_seq = rew_seq = p_term_seq = traj_done_seq = done_v_seq = None

                    prev_res = torch.zeros_like(prev_a)
                    prev2_res = torch.zeros_like(prev_a)
                    prev_exec_a = (
                        prev_a
                        if d2_mask is None
                        else ((1.0 - d2_mask) * prev_a + d2_mask * prev2_a)
                    )
                    anc_i = l_fk.anchor_tracked_idx
                    alpha = self.cfg.bptt_grad_decay

                    s_prev_list: list[Tensor] = []
                    s_next_list: list[Tensor] = []
                    a_cur_list: list[Tensor] = []
                    prev_a_list: list[Tensor] = []
                    c_logits_list: list[Tensor] = []
                    air_before_list: list[Tensor] = []
                    pfg_before_list: list[Tensor] = []
                    t_cur_list: list[Tensor] = []
                    fk_tpos_list: list[Tensor] = []
                    fk_tmat_list: list[Tensor] = []
                    fk_tvel_list: list[Tensor] = []
                    fk_tang_list: list[Tensor] = []
                    fk_cpos_list: list[Tensor] = []
                    fk_cvel_list: list[Tensor] = []
                    fk_rmat_list: list[Tensor] = []
                    step_lbc_list: list[Tensor] = []
                    step_rate_list: list[Tensor] = []
                    step_jerk_list: list[Tensor] = []
                    sym_loss_terms: list[Tensor] = []
                    aux_load_terms: list[Tensor] = []
                    sym_w_cfg = float(self.cfg.mirror_sym_weight)
                    if int(self.cfg.mirror_sym_stride) > 0:
                        sym_stride = max(1, int(self.cfg.mirror_sym_stride))
                    else:
                        sym_stride = max(1, H // 8) if float(self.cfg.mirror_sym_frac) >= 0.40 else max(1, H // 4)
                    cam_y_mir = float(self.cfg.depth_mirror_cam_y)
                    use_aux_load = (
                        aux_load_w > 0.0
                        and bool(getattr(self._raw_policy, "use_aux_load_head", False))
                        and depth_n > 0
                        and starts.env_ids is not None
                    )
                    load_gt_d = (
                        self._learner_env_obj_load_gt[starts.env_ids[anchor_n:]]
                        if use_aux_load
                        else None
                    )
                    upper_mult = float(self.cfg.upper_smooth_mult)

                    for tau in range(H):
                        t_cur = t_0 + tau
                        if ref_slice is not None:
                            ref_jpos = ref_slice.fut_joint_pos[:, tau]
                            ref_jvel = ref_slice.fut_joint_vel[:, tau]
                            ref_cur = RefFrame(
                                joint_pos=ref_jpos,
                                joint_vel=ref_jvel,
                                body_pos_w=ref_slice.body_pos_w[:, tau],
                                body_quat_w=ref_slice.body_quat_w[:, tau],
                                body_lin_vel_w=ref_slice.body_lin_vel_w[:, tau],
                                body_ang_vel_w=ref_slice.body_ang_vel_w[:, tau],
                                obj_pos_w=ref_slice.fut_obj_pos_w[:, tau],
                                obj_quat_w=ref_slice.fut_obj_quat_w[:, tau],
                                obj_lin_vel_w=ref_slice.fut_obj_lin_vel_w[:, tau],
                                obj_ang_vel_w=ref_slice.fut_obj_ang_vel_w[:, tau],
                                contact_label=ref_slice.contact_label[:, tau],
                                body_rotmat_w=(
                                    ref_slice.body_rotmat_w[:, tau] if ref_slice.body_rotmat_w is not None else None
                                ),
                                obj_rotmat_w=(
                                    ref_slice.fut_obj_rotmat_w[:, tau] if ref_slice.fut_obj_rotmat_w is not None else None
                                ),
                            )
                            ref_fut_cur = RefFutureWindow(
                                joint_pos=ref_slice.fut_joint_pos[:, tau : tau + K],
                                joint_vel=ref_slice.fut_joint_vel[:, tau : tau + K],
                                anchor_pos_w=ref_slice.fut_anchor_pos_w[:, tau : tau + K],
                                anchor_quat_w=ref_slice.fut_anchor_quat_w[:, tau : tau + K],
                                obj_pos_w=ref_slice.fut_obj_pos_w[:, tau : tau + K],
                                obj_quat_w=ref_slice.fut_obj_quat_w[:, tau : tau + K],
                                obj_lin_vel_w=ref_slice.fut_obj_lin_vel_w[:, tau : tau + K],
                                obj_ang_vel_w=ref_slice.fut_obj_ang_vel_w[:, tau : tau + K],
                                anchor_rotmat_w=(
                                    ref_slice.fut_anchor_rotmat_w[:, tau : tau + K]
                                    if ref_slice.fut_anchor_rotmat_w is not None
                                    else None
                                ),
                                obj_rotmat_w=(
                                    ref_slice.fut_obj_rotmat_w[:, tau : tau + K]
                                    if ref_slice.fut_obj_rotmat_w is not None
                                    else None
                                ),
                            )
                        else:
                            ref_cur = l_mref.get_frame(m_ids, t_cur)
                            ref_fut_cur = l_mref.get_future_window(m_ids, t_cur)
                            ref_jpos, ref_jvel = ref_cur.joint_pos, ref_cur.joint_vel

                        R_obj_cur = quat_to_rotmat(s_cur[..., 74:78])
                        obs_priv_cur = l_task.build_privileged_obs(
                            s_cur, prev_a, ref_fut_cur, fk_res=fk_cur, xi=xi, obj_rotmat_w=R_obj_cur
                        )
                        prop_hist_cur = l_task.build_pure_proprio_history(hist_cur, add_noise=True)

                        if depth_n > 0 and depth_ring is not None:
                            if tau == 0:
                                depth_img_d: Tensor | None = depth_img_d0
                            else:
                                fk_d = FKResult(
                                    tracked_pos_w=fk_cur.tracked_pos_w[anchor_n:].detach(),
                                    tracked_rotmat_w=fk_cur.tracked_rotmat_w[anchor_n:].detach(),
                                    tracked_quat_w=None,
                                    tracked_lin_vel_w=fk_cur.tracked_lin_vel_w[anchor_n:].detach(),
                                    tracked_ang_vel_w=fk_cur.tracked_ang_vel_w[anchor_n:].detach(),
                                    contact_pos_w=fk_cur.contact_pos_w[anchor_n:].detach(),
                                    contact_lin_vel_w=fk_cur.contact_lin_vel_w[anchor_n:].detach(),
                                    anchor_pos_w=fk_cur.anchor_pos_w[anchor_n:].detach(),
                                    anchor_quat_w=None,
                                    anchor_rotmat_w=fk_cur.anchor_rotmat_w[anchor_n:].detach(),
                                    anchor_lin_vel_w=fk_cur.anchor_lin_vel_w[anchor_n:].detach(),
                                    anchor_ang_vel_w=fk_cur.anchor_ang_vel_w[anchor_n:].detach(),
                                    root_rotmat_w=fk_cur.root_rotmat_w[anchor_n:].detach(),
                                )
                                depth_img_d = depth_ring.step_and_render(
                                    fk_d,
                                    s_cur[anchor_n:, 71:74].detach(),
                                    R_obj_cur[anchor_n:].detach(),
                                    d_ctx,
                                    batch_sync_zoh=True,
                                )
                            cmd_36_d: Tensor | None = l_task.corrupt_tracker_cmd(
                                ref_cur.tracker_command_36()[anchor_n:], add_noise=True
                            )
                        else:
                            depth_img_d = None
                            cmd_36_d = None

                        if use_aux_load:
                            a_cur, res_cur, step_lbc, z_d_cur = self._raw_policy.forward_unified(
                                obs_priv_cur,
                                depth_img_d,
                                cmd_36_d,
                                prop_hist_cur,
                                anchor_count=anchor_n,
                                q_ref=ref_jpos,
                                compute_latent_bc=(depth_n > 0),
                                return_depth_latent=True,
                            )
                            if z_d_cur is not None and load_gt_d is not None:
                                c_d_tau = ref_cur.contact_label[anchor_n:].float()
                                c_sum = c_d_tau.sum()
                                if float(c_sum.item()) > 0.5:
                                    pred_load = self._raw_policy.predict_aux_load(z_d_cur)
                                    per_env_load = F.smooth_l1_loss(
                                        pred_load, load_gt_d, beta=0.5, reduction="none"
                                    ).mean(dim=-1)
                                    aux_load_terms.append((per_env_load * c_d_tau).sum() / c_sum.clamp_min(1.0))
                        else:
                            a_cur, res_cur, step_lbc = self._raw_policy.forward_unified(
                                obs_priv_cur,
                                depth_img_d,
                                cmd_36_d,
                                prop_hist_cur,
                                anchor_count=anchor_n,
                                q_ref=ref_jpos,
                                compute_latent_bc=(depth_n > 0),
                            )

                        step0_f = 1.0 if tau == 0 else 0.0
                        step_ge2_f = 1.0 if tau >= 2 else 0.0
                        if self._raw_policy.use_ref_residual:
                            rate_diff = res_cur - prev_res
                        else:
                            ref_da = (ref_jvel * l_task.step_dt) / l_fk.action_scale.clamp_min(1e-4).unsqueeze(0)
                            rate_diff = (res_cur - prev_res) - ref_da
                        if upper_mult > 1.0 + 1e-6:
                            c_tau_u = ref_cur.contact_label.float().unsqueeze(-1)
                            j_smooth_w = 1.0 + (upper_mult - 1.0) * c_tau_u * l_task._upper_joint_mask
                            step_res_rate = (j_smooth_w * (rate_diff ** 2)).sum(dim=-1) * (1.0 - step0_f)
                            step_res_jerk = (
                                j_smooth_w * ((res_cur - 2.0 * prev_res + prev2_res) ** 2)
                            ).sum(dim=-1) * step_ge2_f
                        else:
                            step_res_rate = (rate_diff ** 2).sum(dim=-1) * (1.0 - step0_f)
                            step_res_jerk = ((res_cur - 2.0 * prev_res + prev2_res) ** 2).sum(dim=-1) * step_ge2_f
                        prev2_res = prev_res
                        prev_res = res_cur.detach() if tau == 0 else res_cur

                        # M3: Online XZ-plane left-right mirror equivariance on depth policy slice (~1.5% compute)
                        if (
                            sym_w_cfg > 0.0
                            and depth_n > 0
                            and depth_img_d is not None
                            and cmd_36_d is not None
                            and (tau % sym_stride == 0)
                        ):
                            sym_n = max(1, min(depth_n, int(round(depth_n * float(self.cfg.mirror_sym_frac)))))
                            d_mir = l_task.mirror_depth_img(
                                depth_img_d[:sym_n].detach(),
                                cam_y_offset=cam_y_mir,
                            )
                            c_mir = l_task.mirror_cmd_36(cmd_36_d[:sym_n].detach())
                            p_mir = l_task.mirror_pure_proprio_history(
                                prop_hist_cur[anchor_n : anchor_n + sym_n].detach(),
                                history_len=self.cfg.history_len,
                            )
                            a_mir, _, _ = self._raw_policy.forward_depth(
                                d_mir, c_mir, p_mir, q_ref=c_mir[:, :29]
                            )
                            a_orig_mir_tgt = l_task.mirror_action(a_cur[anchor_n : anchor_n + sym_n])
                            sym_loss_terms.append(0.5 * ((a_mir - a_orig_mir_tgt) ** 2).mean())

                        if d1_mask is not None and d2_mask is not None:
                            w0 = (1.0 - d1_mask - d2_mask).clamp_min(0.0)
                            a_exec = w0 * a_cur + d1_mask * prev_a + d2_mask * prev2_a
                        elif d1_mask is not None:
                            a_exec = (1.0 - d1_mask) * a_cur + d1_mask * prev_a
                        elif d2_mask is not None:
                            a_exec = (1.0 - d2_mask) * a_cur + d2_mask * prev2_a
                        else:
                            a_exec = a_cur

                        if float(self.cfg.imag_loco_noise_std) > 0.0:
                            a_exec = l_task.apply_imag_loco_noise(
                                a_exec, ref_cur.body_pos_w[:, 0, 2], self.cfg.imag_loco_noise_std
                            )

                        s_next_raw, c_logits_cur = l_wm.step(
                            l_task,
                            s_cur,
                            a_exec,
                            xi,
                            fk_res=fk_cur,
                            obj_rotmat_w=R_obj_cur,
                            update_rms=False,
                            prev_raw_action=prev_exec_a,
                        )
                        fk_next = l_task.run_fk(s_next_raw, with_quat=False, with_anchor_quat=False)
                        curr_feet_gnd = torch.sigmoid(c_logits_cur[:, 2:4])
                        next_feet_air = (feet_air_cur + l_task.step_dt) * (1.0 - curr_feet_gnd)

                        s_prev_list.append(s_cur)
                        s_next_list.append(s_next_raw)
                        a_cur_list.append(a_cur)
                        prev_a_list.append(prev_a)
                        c_logits_list.append(c_logits_cur)
                        air_before_list.append(feet_air_cur)
                        pfg_before_list.append(prev_feet_gnd)
                        t_cur_list.append(t_cur)
                        fk_tpos_list.append(fk_next.tracked_pos_w)
                        fk_tmat_list.append(fk_next.tracked_rotmat_w)
                        fk_tvel_list.append(fk_next.tracked_lin_vel_w)
                        fk_tang_list.append(fk_next.tracked_ang_vel_w)
                        fk_cpos_list.append(fk_next.contact_pos_w)
                        fk_cvel_list.append(fk_next.contact_lin_vel_w)
                        fk_rmat_list.append(fk_next.root_rotmat_w)
                        step_lbc_list.append(step_lbc)
                        step_rate_list.append(step_res_rate)
                        step_jerk_list.append(step_res_jerk)
                        if crit_obs_seq is not None:
                            crit_obs_seq[tau].copy_(obs_priv_cur.detach())

                        hist_cur = l_task.advance_tracker_history(
                            hist_cur,
                            s_next_raw,
                            a_cur,
                            xi=xi,
                            root_rotmat_w=fk_next.root_rotmat_w,
                            add_noise=True,
                            grav_bias=grav_bias,
                        )
                        prev2_a = prev_a
                        prev_a = a_cur
                        prev_exec_a = a_exec
                        feet_air_cur = next_feet_air
                        prev_feet_gnd = curr_feet_gnd
                        if alpha < 1.0 - 1e-6:
                            s_cur = s_next_raw * alpha + s_next_raw.detach() * (1.0 - alpha)
                            fk_cur = fk_next.scale_grad(alpha, anc_i)
                        else:
                            s_cur = s_next_raw
                            fk_cur = fk_next

                    # Single vectorized `(H * B)` reward & termination pass
                    s_next_hb = torch.cat(s_next_list, dim=0)
                    xi_hb = xi.unsqueeze(0).expand(H, B, -1).reshape(H * B, -1)
                    r_hb, p_term_hb, mean_obj_rew = self._batch_rew_term_fn(
                        torch.cat(s_prev_list, dim=0),
                        s_next_hb,
                        torch.cat(a_cur_list, dim=0),
                        torch.cat(prev_a_list, dim=0),
                        torch.cat(c_logits_list, dim=0),
                        torch.cat(fk_tpos_list, dim=0),
                        torch.cat(fk_tmat_list, dim=0),
                        torch.cat(fk_tvel_list, dim=0),
                        torch.cat(fk_tang_list, dim=0),
                        torch.cat(fk_cpos_list, dim=0),
                        torch.cat(fk_cvel_list, dim=0),
                        torch.cat(fk_rmat_list, dim=0),
                        torch.cat(air_before_list, dim=0),
                        torch.cat(pfg_before_list, dim=0),
                        torch.cat(t_cur_list, dim=0),
                        xi_hb,
                        ref_jpos_hb,
                        ref_jvel_hb,
                        ref_bpos_hb,
                        ref_bquat_hb,
                        ref_brot_hb,
                        ref_bv_hb,
                        ref_bw_hb,
                        ref_opos_hb,
                        ref_oquat_hb,
                        ref_orot_hb,
                        ref_ov_hb,
                        ref_ow_hb,
                        ref_contact_hb,
                        ref_o2b_pos_hb,
                        ref_o2b_rot_hb,
                        ref_anc_pg_z_hb,
                    )
                    r_seq_grad = r_hb.reshape(H, B)
                    p_term_seq_grad = p_term_hb.reshape(H, B)
                    step_obj_rew_sum = mean_obj_rew * float(H)
                    if rew_seq is not None and p_term_seq is not None:
                        rew_seq.copy_(r_seq_grad.detach())
                        p_term_seq.copy_(p_term_seq_grad.detach())

                    imagined_return = torch.zeros(B, dtype=torch.float32, device=ldev)
                    lbc_loss_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                    res_smooth_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                    res_jerk_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                    discount_weight = torch.ones(B, dtype=torch.float32, device=ldev)

                    for tau in range(H):
                        r_step = r_seq_grad[tau]
                        p_term = p_term_seq_grad[tau]
                        s_next_raw = s_next_list[tau]
                        a_at_tau = a_cur_list[tau]
                        t_cur = t_cur_list[tau]

                        if depth_n > 0:
                            lbc_loss_sum = lbc_loss_sum + (
                                discount_weight[anchor_n:].detach() * step_lbc_list[tau][anchor_n:]
                            ).mean()
                        res_smooth_sum = res_smooth_sum + (discount_weight.detach() * step_rate_list[tau]).mean()
                        res_jerk_sum = res_jerk_sum + (discount_weight.detach() * step_jerk_list[tau]).mean()
                        imagined_return = imagined_return + discount_weight * r_step

                        if ref_slice is not None:
                            if tau in done_taus:
                                traj_done = ref_slice.traj_done[:, tau]
                                ref_fut_done = RefFutureWindow(
                                    joint_pos=ref_slice.fut_joint_pos[:, tau + 1 : tau + 1 + K],
                                    joint_vel=ref_slice.fut_joint_vel[:, tau + 1 : tau + 1 + K],
                                    anchor_pos_w=ref_slice.fut_anchor_pos_w[:, tau + 1 : tau + 1 + K],
                                    anchor_quat_w=ref_slice.fut_anchor_quat_w[:, tau + 1 : tau + 1 + K],
                                    obj_pos_w=ref_slice.fut_obj_pos_w[:, tau + 1 : tau + 1 + K],
                                    obj_quat_w=ref_slice.fut_obj_quat_w[:, tau + 1 : tau + 1 + K],
                                    obj_lin_vel_w=ref_slice.fut_obj_lin_vel_w[:, tau + 1 : tau + 1 + K],
                                    obj_ang_vel_w=ref_slice.fut_obj_ang_vel_w[:, tau + 1 : tau + 1 + K],
                                    anchor_rotmat_w=(
                                        ref_slice.fut_anchor_rotmat_w[:, tau + 1 : tau + 1 + K]
                                        if ref_slice.fut_anchor_rotmat_w is not None
                                        else None
                                    ),
                                    obj_rotmat_w=(
                                        ref_slice.fut_obj_rotmat_w[:, tau + 1 : tau + 1 + K]
                                        if ref_slice.fut_obj_rotmat_w is not None
                                        else None
                                    ),
                                )
                                fk_done = l_task.run_fk(s_next_raw, with_quat=False, with_anchor_quat=False)
                                obs_crit_done = l_task.build_privileged_obs(
                                    s_next_raw, a_at_tau, ref_fut_done, fk_res=fk_done, xi=xi
                                )
                                v_done_heads = self._raw_critic.forward_all(obs_crit_done, update_rms=False)
                                v_done = v_done_heads.min(dim=0).values.clamp(v_min, v_max)
                                if traj_done_seq is not None:
                                    v_done_critic = v_done_heads.mean(dim=0).clamp(v_min, v_max)
                                    traj_done_seq[tau].copy_(traj_done)
                                    done_v_seq[tau].copy_(v_done_critic.detach())
                                imagined_return = (
                                    imagined_return
                                    + discount_weight * self.cfg.gamma * (1.0 - p_term) * v_done * traj_done.float()
                                )
                                discount_weight = (
                                    discount_weight * self.cfg.gamma * (1.0 - p_term) * (~traj_done).float()
                                )
                            else:
                                discount_weight = discount_weight * self.cfg.gamma * (1.0 - p_term)
                        else:
                            t_next = t_cur + 1
                            traj_done = l_mref.is_done(m_ids, t_next)
                            if traj_done.any():
                                ref_fut_done = l_mref.get_future_window(m_ids, t_next)
                                fk_done = l_task.run_fk(s_next_raw, with_quat=False, with_anchor_quat=False)
                                obs_crit_done = l_task.build_privileged_obs(
                                    s_next_raw, a_at_tau, ref_fut_done, fk_res=fk_done, xi=xi
                                )
                                v_done_heads = self._raw_critic.forward_all(obs_crit_done, update_rms=False)
                                v_done = v_done_heads.min(dim=0).values.clamp(v_min, v_max)
                                if traj_done_seq is not None:
                                    v_done_critic = v_done_heads.mean(dim=0).clamp(v_min, v_max)
                                    traj_done_seq[tau].copy_(traj_done)
                                    done_v_seq[tau].copy_(v_done_critic.detach())
                                imagined_return = (
                                    imagined_return
                                    + discount_weight * self.cfg.gamma * (1.0 - p_term) * v_done * traj_done.float()
                                )
                            discount_weight = (
                                discount_weight * self.cfg.gamma * (1.0 - p_term) * (~traj_done).float()
                            )

                    if ref_slice is not None:
                        ref_fut_tail = RefFutureWindow(
                            joint_pos=ref_slice.fut_joint_pos[:, H : H + K],
                            joint_vel=ref_slice.fut_joint_vel[:, H : H + K],
                            anchor_pos_w=ref_slice.fut_anchor_pos_w[:, H : H + K],
                            anchor_quat_w=ref_slice.fut_anchor_quat_w[:, H : H + K],
                            obj_pos_w=ref_slice.fut_obj_pos_w[:, H : H + K],
                            obj_quat_w=ref_slice.fut_obj_quat_w[:, H : H + K],
                            obj_lin_vel_w=ref_slice.fut_obj_lin_vel_w[:, H : H + K],
                            obj_ang_vel_w=ref_slice.fut_obj_ang_vel_w[:, H : H + K],
                            anchor_rotmat_w=(
                                ref_slice.fut_anchor_rotmat_w[:, H : H + K]
                                if ref_slice.fut_anchor_rotmat_w is not None
                                else None
                            ),
                            obj_rotmat_w=(
                                ref_slice.fut_obj_rotmat_w[:, H : H + K]
                                if ref_slice.fut_obj_rotmat_w is not None
                                else None
                            ),
                        )
                    else:
                        ref_fut_tail = l_mref.get_future_window(m_ids, t_0 + H)
                    obs_tail = l_task.build_privileged_obs(s_cur, prev_a, ref_fut_tail, fk_res=fk_cur, xi=xi)
                    v_tail = self.critic(obs_tail, update_rms=False, pessimistic=True).clamp(v_min, v_max)
                    imagined_return = imagined_return + discount_weight * v_tail

                    denom_h = float(max(1, H))
                    lbc_term = lbc_loss_sum / denom_h
                    res_rate_loss = (self.cfg.residual_rate_weight * l_task.step_dt * res_smooth_sum) / denom_h
                    res_jerk_loss = (self.cfg.residual_jerk_weight * l_task.step_dt * res_jerk_sum) / denom_h
                    # M2: World-frame box jerk (step-to-step acceleration delta) penalty during sustained contact
                    ljerk_w = float(self.cfg.load_jerk_weight)
                    if ljerk_w > 0.0 and H >= 3:
                        obj_v_seq = torch.stack([s[:, 78:81] for s in s_next_list], dim=0)  # (H, B, 3)
                        obj_a_seq = (obj_v_seq[1:] - obj_v_seq[:-1]) / l_task.step_dt      # (H-1, B, 3)
                        obj_da_seq = obj_a_seq[1:] - obj_a_seq[:-1]                        # (H-2, B, 3)
                        c_seq_j = ref_contact_hb.reshape(H, B).float()
                        c_j_mask = c_seq_j[2:] * c_seq_j[1:-1] * c_seq_j[:-2]
                        load_jerk_raw = (c_j_mask * (100.0 * torch.tanh((obj_da_seq ** 2).sum(dim=-1) / 100.0))).mean()
                        load_jerk_loss = ljerk_w * load_jerk_raw
                    else:
                        load_jerk_raw = torch.zeros((), dtype=torch.float32, device=ldev)
                        load_jerk_loss = load_jerk_raw

                    # M3: Online mirror equivariance loss (V2.2 parallax-corrected)
                    if sym_loss_terms:
                        sym_loss_raw = torch.stack(sym_loss_terms).mean()
                        sym_loss_term = sym_w_cfg * sym_loss_raw
                    else:
                        sym_loss_raw = torch.zeros((), dtype=torch.float32, device=ldev)
                        sym_loss_term = sym_loss_raw

                    # P1-1: Training-only contact-gated auxiliary load (mass + CoM) prediction loss
                    if aux_load_terms:
                        aux_load_raw = torch.stack(aux_load_terms).mean()
                        aux_load_term = aux_load_w * aux_load_raw
                    else:
                        aux_load_raw = torch.zeros((), dtype=torch.float32, device=ldev)
                        aux_load_term = aux_load_raw

                    actor_obj = -imagined_return.mean() / denom_h
                    policy_loss = (
                        actor_obj
                        + lbc_w * lbc_term
                        + res_rate_loss
                        + res_jerk_loss
                        + load_jerk_loss
                        + sym_loss_term
                        + aux_load_term
                    ) / float(num_mb)
                    policy_loss.backward()

                    if crit_obs_seq is not None:
                        cached_rollouts.append(
                            (crit_obs_seq, obs_tail.detach(), rew_seq, p_term_seq, traj_done_seq, done_v_seq)
                        )

                    mb_ret_sum = mb_ret_sum + imagined_return.mean().detach()
                    mb_lbc_sum = mb_lbc_sum + lbc_term.detach()
                    mb_surv_sum = mb_surv_sum + discount_weight.mean().detach()
                    mb_obj_sum = mb_obj_sum + (step_obj_rew_sum / denom_h).detach()
                    mb_jerk_sum = mb_jerk_sum + (res_jerk_sum / denom_h).detach()
                    mb_sym_sum = mb_sym_sum + sym_loss_raw.detach()
                    mb_ljerk_sum = mb_ljerk_sum + load_jerk_raw.detach()
                    mb_aux_sum = mb_aux_sum + aux_load_raw.detach()

                gn_pol = self._clip_and_step_opt(self._raw_policy, self.policy_opt)
                if torch.isfinite(gn_pol):
                    self._update_ema_policy()

                if self.cfg.on_manifold_critic and cached_rollouts:
                    _freeze_params(self._raw_critic, False)
                    try:
                        c_obs_cat = torch.cat([x[0] for x in cached_rollouts], dim=1)
                        o_tail_cat = torch.cat([x[1] for x in cached_rollouts], dim=0)
                        r_cat = torch.cat([x[2] for x in cached_rollouts], dim=1)
                        pt_cat = torch.cat([x[3] for x in cached_rollouts], dim=1)
                        td_cat = torch.cat([x[4] for x in cached_rollouts], dim=1)
                        dv_cat = torch.cat([x[5] for x in cached_rollouts], dim=1)
                        c_loss = self._fit_critic_on_imagined_rollout(
                            c_obs_cat, o_tail_cat, r_cat, pt_cat, td_cat, dv_cat
                        )
                        img_crit_loss_accum = img_crit_loss_accum + c_loss
                        img_crit_updates += 1
                    finally:
                        _freeze_params(self._raw_critic, True)

                inv_mb = 1.0 / float(num_mb)
                ret_accum = ret_accum + mb_ret_sum * inv_mb
                lbc_accum = lbc_accum + mb_lbc_sum * inv_mb
                surv_accum = surv_accum + mb_surv_sum * inv_mb
                obj_rew_accum = obj_rew_accum + mb_obj_sum * inv_mb
                res_jerk_accum = res_jerk_accum + mb_jerk_sum * inv_mb
                sym_loss_accum = sym_loss_accum + mb_sym_sum * inv_mb
                load_jerk_accum = load_jerk_accum + mb_ljerk_sum * inv_mb
                aux_load_accum = aux_load_accum + mb_aux_sum * inv_mb
        finally:
            if not self.pipeline_active:
                _freeze_params(l_wm, False)
            _freeze_params(self._raw_critic, False)

        denom = float(max(1, self.cfg.policy_updates_per_iter))
        metrics = {
            "policy/imagined_return": float((ret_accum / denom).item()),
            "policy/tail_survival_weight": float((surv_accum / denom).item()),
            "policy/imagined_obj_rew": float((obj_rew_accum / denom).item()),
            "policy/res_jerk": float((res_jerk_accum / denom).item()),
            "policy/mirror_sym": float((sym_loss_accum / denom).item()),
            "policy/load_jerk": float((load_jerk_accum / denom).item()),
            "policy/aux_load": float((aux_load_accum / denom).item()),
            "policy/action_std": float(self._raw_policy.std().mean().detach().item()),
            "policy/latent_bc": float((lbc_accum / denom).item()),
            "policy/anchor_frac": float(anchor_frac),
        }
        if img_crit_updates > 0:
            metrics["critic/imagined_loss"] = float((img_crit_loss_accum / float(img_crit_updates)).item())
        return metrics

    def update_policy(self, iteration: int) -> dict[str, float]:
        if self.stage == "unified_depth":
            return self._update_policy_unified_depth(iteration)
        ldev = self.learner_device
        l_fk = self._learner_fk
        l_task = self._learner_task
        l_replay = self._learner_replay
        l_wm = self._learner_world_model
        l_mref = self._learner_motion_ref
        l_tmref = self._learner_teacher_motion_ref or l_mref

        if l_replay.size < 2:
            return {}

        warmup_only = iteration < self.cfg.wm_warmup_iters
        if warmup_only and self.teacher_policy is None:
            return {"policy/warmup_skip": 1.0}

        self.policy.train()
        l_wm.eval()
        self.critic.eval()
        _freeze_params(l_wm, True)
        _freeze_params(self._raw_critic, True)

        is_tracker = self.stage == "tracker"
        bc_coef = self.current_bc_coef(iteration)
        H = self.cfg.imagination_horizon
        K = l_mref.future_frames
        v_min, v_max = self.cfg.value_clip_range
        has_slice_api = hasattr(l_mref, "get_imagination_slice")
        num_mb = max(1, int(self.cfg.imag_microbatches))
        mb_batch_size = max(1, self.cfg.policy_batch_size // num_mb)

        ret_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        bc_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        surv_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        obj_rew_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        res_jerk_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        img_crit_loss_accum = torch.zeros((), dtype=torch.float32, device=ldev)
        img_crit_updates = 0

        try:
            for _ in range(self.cfg.policy_updates_per_iter):
                if warmup_only:
                    starts = l_replay.sample_imagination_starts(
                        self.cfg.policy_batch_size,
                        need_history=is_tracker,
                        frontier_frac=self.cfg.frontier_sample_frac,
                        motion_lengths=l_mref.lengths,
                        horizon=H,
                    )
                    s_cur = starts.states
                    prev_a = starts.prev_actions
                    m_ids = starts.motion_ids
                    t_0 = starts.time_steps
                    xi = starts.xi
                    grav_bias = (
                        (torch.rand((s_cur.shape[0], 3), device=ldev) * 2.0 - 1.0) * float(self.cfg.grav_bias_lim)
                        if (is_tracker and float(self.cfg.grav_bias_lim) > 0.0)
                        else None
                    )
                    hist_cur = (
                        l_task.init_tracker_history_from_states(
                            starts.hist_states,
                            starts.hist_last_actions,
                            xi=xi,
                            add_noise=True,
                            grav_bias=grav_bias,
                        )
                        if is_tracker
                        else None
                    )
                    fk_cur = l_task.run_fk(s_cur, with_quat=False, with_anchor_quat=False)
                    R_obj_w0 = quat_to_rotmat(s_cur[..., 74:78])
                    ref0 = l_mref.get_frame(m_ids, t_0)
                    obs_pol = l_task.build_tracker_obs(
                        s_cur, ref0.tracker_command_36(), hist_cur, fk_res=fk_cur, add_noise=True, obj_rotmat_w=R_obj_w0
                    )
                    a_mean, _ = self._raw_policy.forward_mean_and_residual(obs_pol, update_rms=False)
                    t_fut = l_tmref.get_future_window(m_ids, t_0)
                    with torch.no_grad():
                        obs_teacher = l_task.build_privileged_obs(
                            s_cur, prev_a, t_fut, fk_res=fk_cur, xi=xi, obj_rotmat_w=R_obj_w0
                        )
                        a_teacher = self.teacher_policy.act_inference(obs_teacher)
                    raw_bc0 = ((a_mean - a_teacher) ** 2).mean(dim=-1)
                    if l_task.stand_still_weight > 0.0:
                        bc_gate0 = ((torch.sqrt((ref0.joint_vel ** 2).sum(dim=-1) + 1e-8) - 0.08) / 0.12).clamp(0.0, 1.0)
                        bc_term = (raw_bc0 * bc_gate0).mean()
                    else:
                        bc_term = raw_bc0.mean()
                    self.policy_opt.zero_grad(set_to_none=True)
                    bc_term.backward()
                    gn_w = self._clip_and_step_opt(self._raw_policy, self.policy_opt)
                    if torch.isfinite(gn_w):
                        self._update_ema_policy()
                    bc_accum = bc_accum + bc_term.detach()
                    surv_accum = surv_accum + 1.0
                    continue

                self.policy_opt.zero_grad(set_to_none=True)
                cached_rollouts: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] = []
                mb_ret_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_bc_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_surv_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_obj_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                mb_jerk_sum = torch.zeros((), dtype=torch.float32, device=ldev)

                for _mb_i in range(num_mb):
                    starts = l_replay.sample_imagination_starts(
                        mb_batch_size,
                        need_history=is_tracker,
                        frontier_frac=self.cfg.frontier_sample_frac,
                        motion_lengths=l_mref.lengths,
                        horizon=H,
                    )
                    B = starts.states.shape[0]
                    s_cur = starts.states
                    prev_a = starts.prev_actions
                    prev2_a = (
                        starts.hist_last_actions[:, -2]
                        if (starts.hist_last_actions is not None and starts.hist_last_actions.shape[1] >= 2)
                        else prev_a
                    )
                    m_ids = starts.motion_ids
                    t_0 = starts.time_steps
                    xi = starts.xi
                    feet_air_cur = starts.feet_air_time
                    prev_feet_gnd = (feet_air_cur <= 1e-4).float()

                    grav_bias = (
                        (torch.rand((s_cur.shape[0], 3), device=ldev) * 2.0 - 1.0) * float(self.cfg.grav_bias_lim)
                        if (is_tracker and float(self.cfg.grav_bias_lim) > 0.0)
                        else None
                    )
                    hist_cur = (
                        l_task.init_tracker_history_from_states(
                            starts.hist_states,
                            starts.hist_last_actions,
                            xi=xi,
                            add_noise=True,
                            grav_bias=grav_bias,
                        )
                        if is_tracker
                        else None
                    )
                    fk_cur = l_task.run_fk(s_cur, with_quat=False, with_anchor_quat=False)

                    if has_slice_api:
                        ref_slice = l_mref.get_imagination_slice(
                            m_ids, t_0, H, need_ref_cur=True
                        )
                        done_taus = set(
                            torch.nonzero(ref_slice.traj_done.any(dim=0), as_tuple=False).flatten().tolist()
                        )
                        t_slice = None
                        if self.teacher_policy is not None and l_tmref is not l_mref:
                            t_slice = l_tmref.get_imagination_slice(
                                m_ids, t_0, H, need_ref_cur=False
                            )
                    else:
                        ref_slice = None
                        t_slice = None
                        done_taus = set()

                    imagined_return = torch.zeros(B, dtype=torch.float32, device=ldev)
                    bc_loss_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                    res_smooth_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                    res_jerk_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                    discount_weight = torch.ones(B, dtype=torch.float32, device=ldev)
                    step_obj_rew_sum = torch.zeros((), dtype=torch.float32, device=ldev)
                    prev_res = torch.zeros_like(prev_a)
                    prev2_res = torch.zeros_like(prev_a)

                    if self.cfg.on_manifold_critic:
                        crit_obs_seq = torch.empty((H, B, PRIVILEGED_OBS_DIM), dtype=torch.float32, device=ldev)
                        rew_seq = torch.empty((H, B), dtype=torch.float32, device=ldev)
                        p_term_seq = torch.empty((H, B), dtype=torch.float32, device=ldev)
                        traj_done_seq = torch.zeros((H, B), dtype=torch.bool, device=ldev)
                        done_v_seq = torch.zeros((H, B), dtype=torch.float32, device=ldev)
                    else:
                        crit_obs_seq = rew_seq = p_term_seq = traj_done_seq = done_v_seq = None

                    fk_tpos = fk_cur.tracked_pos_w
                    fk_tmat = fk_cur.tracked_rotmat_w
                    fk_tvel = fk_cur.tracked_lin_vel_w
                    fk_tang = fk_cur.tracked_ang_vel_w
                    fk_cpos = fk_cur.contact_pos_w
                    fk_cvel = fk_cur.contact_lin_vel_w
                    fk_rmat = fk_cur.root_rotmat_w

                    h_ang = hist_cur.base_ang_vel if hist_cur is not None else None
                    h_q = hist_cur.joint_pos_rel if hist_cur is not None else None
                    h_qd = hist_cur.joint_vel_rel if hist_cur is not None else None
                    h_act = hist_cur.actions if hist_cur is not None else None
                    h_grav = hist_cur.project_gravity if hist_cur is not None else None
                    p_d1, p_d2 = self.current_delay_probs(iteration)
                    if p_d1 > 0.0 or p_d2 > 0.0:
                        u_delay = torch.rand((B, 1), device=ldev)
                        action_delay_mask = (u_delay < p_d1).float() if p_d1 > 0.0 else None
                        action_delay2_mask = (
                            ((u_delay >= p_d1) & (u_delay < (p_d1 + p_d2))).float() if p_d2 > 0.0 else None
                        )
                    else:
                        action_delay_mask = None
                        action_delay2_mask = None

                    # G1 onboard camera observation simulation (20/40/60ms async lag + 25Hz ZOH + extrinsic bias + palm-FK blindspot)
                    p_c1, p_c2, p_c3 = self.current_cam_delay_probs(iteration)
                    zoh_p = max(1, int(self.cfg.cam_zoh_period))
                    use_cam_sim = is_tracker and (
                        (p_c1 + p_c2 + p_c3 > 0.0)
                        or (float(self.cfg.cam_pos_bias_lim) > 0.0)
                        or (float(self.cfg.cam_ori_bias_lim) > 0.0)
                        or (float(self.cfg.cam_occlusion_prob) > 0.0)
                    )
                    if use_cam_sim:
                        cb_pos = (torch.rand((B, 3), device=ldev) * 2.0 - 1.0) * float(self.cfg.cam_pos_bias_lim)
                        cb_ori = (torch.rand((B, 6), device=ldev) * 2.0 - 1.0) * float(self.cfg.cam_ori_bias_lim)
                        cam_bias_9: Tensor | None = torch.cat([cb_pos, cb_ori], dim=-1)
                        u_cam = torch.rand((B, 1), device=ldev)
                        cam_w3 = (u_cam < p_c3).float()
                        cam_w2 = ((u_cam >= p_c3) & (u_cam < (p_c3 + p_c2))).float()
                        cam_w1 = ((u_cam >= (p_c3 + p_c2)) & (u_cam < (p_c3 + p_c2 + p_c1))).float()
                        cam_w0: Tensor | None = (1.0 - cam_w1 - cam_w2 - cam_w3).clamp_min(0.0)
                        if starts.hist_states is not None and starts.hist_states.shape[1] >= 3:
                            cam_q3 = l_task.raw_camera_obj_9(starts.hist_states[:, -3], cam_bias_9=cam_bias_9)
                            cam_q2 = l_task.raw_camera_obj_9(starts.hist_states[:, -2], cam_bias_9=cam_bias_9)
                            cam_q1 = l_task.raw_camera_obj_9(starts.hist_states[:, -1], cam_bias_9=cam_bias_9)
                        else:
                            cam_q1 = l_task.raw_camera_obj_9(s_cur, fk_res=fk_cur, cam_bias_9=cam_bias_9)
                            cam_q2 = cam_q1
                            cam_q3 = cam_q1
                        cam_latched_9: Tensor | None = cam_w1 * cam_q1 + cam_w2 * cam_q2 + cam_w3 * cam_q3
                        cam_phase = torch.randint(0, zoh_p, (B, 1), device=ldev) if zoh_p > 1 else None
                        p_occ = max(0.0, min(1.0, float(self.cfg.cam_occlusion_prob)))
                        if self.cfg.delay_warmup_iters > 0 and iteration < self.cfg.delay_warmup_iters:
                            p_occ = p_occ * (float(iteration) / float(self.cfg.delay_warmup_iters))
                        cam_occ_mask: Tensor | None = (torch.rand((B, 1), device=ldev) < p_occ).float() if p_occ > 0.0 else None
                    else:
                        cam_bias_9 = cam_w0 = cam_latched_9 = cam_occ_mask = None
                        cam_q1 = cam_q2 = cam_q3 = cam_w1 = cam_w2 = cam_w3 = cam_phase = None

                    # Build `(H, B)` -> `(H * B, ...)` flattened reference batch once before the 32-step loop:
                    # enables (1) loop-external batched `MotionEncoder` in Stage 3 Tracker, and
                    #         (2) loop-external single-shot `(H * B)` vectorized reward + `term_head` evaluation!
                    def _bh_to_hb(t_bh: Tensor | None, slice_h: int) -> Tensor | None:
                        if t_bh is None:
                            return None
                        sub = t_bh[:, :slice_h].transpose(0, 1).contiguous()
                        return sub.reshape(slice_h * B, *sub.shape[2:])

                    if ref_slice is not None:
                        ref_jpos_hb = _bh_to_hb(ref_slice.fut_joint_pos, H)
                        ref_jvel_hb = _bh_to_hb(ref_slice.fut_joint_vel, H)
                        ref_bpos_hb = _bh_to_hb(ref_slice.body_pos_w, H)
                        ref_bquat_hb = _bh_to_hb(ref_slice.body_quat_w, H)
                        ref_brot_hb = _bh_to_hb(ref_slice.body_rotmat_w, H)
                        ref_bv_hb = _bh_to_hb(ref_slice.body_lin_vel_w, H)
                        ref_bw_hb = _bh_to_hb(ref_slice.body_ang_vel_w, H)
                        ref_opos_hb = _bh_to_hb(ref_slice.fut_obj_pos_w, H)
                        ref_oquat_hb = _bh_to_hb(ref_slice.fut_obj_quat_w, H)
                        ref_orot_hb = _bh_to_hb(ref_slice.fut_obj_rotmat_w, H)
                        ref_ov_hb = _bh_to_hb(ref_slice.fut_obj_lin_vel_w, H)
                        ref_ow_hb = _bh_to_hb(ref_slice.fut_obj_ang_vel_w, H)
                        ref_contact_hb = _bh_to_hb(ref_slice.contact_label, H)
                        ref_o2b_pos_hb = _bh_to_hb(ref_slice.o2b_pos_ref, H)
                        ref_o2b_rot_hb = _bh_to_hb(ref_slice.o2b_rotmat_ref, H)
                        ref_anc_pg_z_hb = _bh_to_hb(ref_slice.anc_pg_z_ref, H)
                    else:
                        tau_offs = torch.arange(H, device=ldev, dtype=t_0.dtype).unsqueeze(1)
                        t_hb_grid = (t_0.unsqueeze(0) + tau_offs).reshape(H * B)
                        m_hb_grid = m_ids.unsqueeze(0).expand(H, B).reshape(H * B)
                        rc_hb = l_mref.get_frame(m_hb_grid, t_hb_grid)
                        ref_jpos_hb, ref_jvel_hb = rc_hb.joint_pos, rc_hb.joint_vel
                        ref_bpos_hb, ref_bquat_hb, ref_brot_hb = rc_hb.body_pos_w, rc_hb.body_quat_w, rc_hb.body_rotmat_w
                        ref_bv_hb, ref_bw_hb = rc_hb.body_lin_vel_w, rc_hb.body_ang_vel_w
                        ref_opos_hb, ref_oquat_hb, ref_orot_hb = rc_hb.obj_pos_w, rc_hb.obj_quat_w, rc_hb.obj_rotmat_w
                        ref_ov_hb, ref_ow_hb = rc_hb.obj_lin_vel_w, rc_hb.obj_ang_vel_w
                        ref_contact_hb = rc_hb.contact_label
                        ref_o2b_pos_hb, ref_o2b_rot_hb, ref_anc_pg_z_hb = (
                            rc_hb.o2b_pos_ref,
                            rc_hb.o2b_rotmat_ref,
                            rc_hb.anc_pg_z_ref,
                        )

                    # PartyMimic loop-external `MotionEncoder` pre-computation for Stage 3 Tracker (unless monkeypatched)
                    _pol_unpatched = (
                        isinstance(self._raw_policy, EncDecSuperMimicPolicy)
                        and getattr(self._raw_policy.forward_mean_and_residual, "__func__", None)
                        is EncDecSuperMimicPolicy.forward_mean_and_residual
                    )
                    if is_tracker and _pol_unpatched:
                        ref_cmd_frame_hb = RefFrame(
                            joint_pos=ref_jpos_hb,
                            joint_vel=ref_jvel_hb,
                            body_pos_w=ref_bpos_hb,
                            body_quat_w=ref_bquat_hb,
                            body_lin_vel_w=ref_bv_hb,
                            body_ang_vel_w=ref_bw_hb,
                            obj_pos_w=ref_opos_hb,
                            obj_quat_w=ref_oquat_hb,
                            obj_lin_vel_w=ref_ov_hb,
                            obj_ang_vel_w=ref_ow_hb,
                            contact_label=ref_contact_hb,
                            body_rotmat_w=ref_brot_hb,
                        )
                        noisy_cmd_hb = l_task.corrupt_tracker_cmd(
                            ref_cmd_frame_hb.tracker_command_36(), add_noise=True
                        )
                        z_seq_pre: Tensor | None = self._raw_policy.encode_goal(noisy_cmd_hb).reshape(H, B, -1)
                    else:
                        z_seq_pre = None

                    prev_exec_a = prev_a
                    if action_delay_mask is not None or action_delay2_mask is not None:
                        prev_exec_a = prev_a if action_delay2_mask is None else (
                            (1.0 - action_delay2_mask) * prev_a + action_delay2_mask * prev2_a
                        )

                    s_prev_list: list[Tensor] = []
                    s_next_list: list[Tensor] = []
                    a_cur_list: list[Tensor] = []
                    prev_a_list: list[Tensor] = []
                    c_logits_list: list[Tensor] = []
                    air_before_list: list[Tensor] = []
                    pfg_before_list: list[Tensor] = []
                    t_cur_list: list[Tensor] = []
                    fk_tpos_list: list[Tensor] = []
                    fk_tmat_list: list[Tensor] = []
                    fk_tvel_list: list[Tensor] = []
                    fk_tang_list: list[Tensor] = []
                    fk_cpos_list: list[Tensor] = []
                    fk_cvel_list: list[Tensor] = []
                    fk_rmat_list: list[Tensor] = []
                    step_bc_list: list[Tensor] = []
                    step_rate_list: list[Tensor] = []
                    step_jerk_list: list[Tensor] = []

                    for tau in range(H):
                        t_cur = t_0 + tau
                        if ref_slice is not None:
                            ref_jpos = ref_slice.fut_joint_pos[:, tau]
                            ref_jvel = ref_slice.fut_joint_vel[:, tau]
                            ref_bpos = ref_slice.body_pos_w[:, tau]
                            ref_bquat = ref_slice.body_quat_w[:, tau]
                            ref_brot = ref_slice.body_rotmat_w[:, tau] if ref_slice.body_rotmat_w is not None else None
                            ref_bv = ref_slice.body_lin_vel_w[:, tau]
                            ref_bw = ref_slice.body_ang_vel_w[:, tau]
                            ref_opos = ref_slice.fut_obj_pos_w[:, tau]
                            ref_oquat = ref_slice.fut_obj_quat_w[:, tau]
                            ref_orot = ref_slice.fut_obj_rotmat_w[:, tau] if ref_slice.fut_obj_rotmat_w is not None else None
                            ref_ov = ref_slice.fut_obj_lin_vel_w[:, tau]
                            ref_ow = ref_slice.fut_obj_ang_vel_w[:, tau]
                            ref_contact = ref_slice.contact_label[:, tau]
                            ref_o2b_pos = ref_slice.o2b_pos_ref[:, tau] if ref_slice.o2b_pos_ref is not None else None
                            ref_o2b_rot = ref_slice.o2b_rotmat_ref[:, tau] if ref_slice.o2b_rotmat_ref is not None else None
                            ref_anc_pg_z = ref_slice.anc_pg_z_ref[:, tau] if ref_slice.anc_pg_z_ref is not None else None
                            fut_jpos = ref_slice.fut_joint_pos[:, tau : tau + K]
                            fut_jvel = ref_slice.fut_joint_vel[:, tau : tau + K]
                            fut_anc_pos = ref_slice.fut_anchor_pos_w[:, tau : tau + K]
                            fut_anc_quat = ref_slice.fut_anchor_quat_w[:, tau : tau + K]
                            fut_anc_rot = (
                                ref_slice.fut_anchor_rotmat_w[:, tau : tau + K]
                                if ref_slice.fut_anchor_rotmat_w is not None
                                else None
                            )
                            fut_obj_pos = ref_slice.fut_obj_pos_w[:, tau : tau + K]
                            fut_obj_quat = ref_slice.fut_obj_quat_w[:, tau : tau + K]
                            fut_obj_rot = (
                                ref_slice.fut_obj_rotmat_w[:, tau : tau + K]
                                if ref_slice.fut_obj_rotmat_w is not None
                                else None
                            )
                            fut_obj_v = ref_slice.fut_obj_lin_vel_w[:, tau : tau + K]
                            fut_obj_w = ref_slice.fut_obj_ang_vel_w[:, tau : tau + K]
                        else:
                            rc = l_mref.get_frame(m_ids, t_cur)
                            rf = l_mref.get_future_window(m_ids, t_cur)
                            ref_jpos, ref_jvel = rc.joint_pos, rc.joint_vel
                            ref_bpos, ref_bquat, ref_brot = rc.body_pos_w, rc.body_quat_w, rc.body_rotmat_w
                            ref_bv, ref_bw = rc.body_lin_vel_w, rc.body_ang_vel_w
                            ref_opos, ref_oquat, ref_ov, ref_ow = rc.obj_pos_w, rc.obj_quat_w, rc.obj_lin_vel_w, rc.obj_ang_vel_w
                            ref_orot = rc.obj_rotmat_w
                            ref_contact = rc.contact_label
                            ref_o2b_pos, ref_o2b_rot, ref_anc_pg_z = rc.o2b_pos_ref, rc.o2b_rotmat_ref, rc.anc_pg_z_ref
                            fut_jpos, fut_jvel = rf.joint_pos, rf.joint_vel
                            fut_anc_pos, fut_anc_quat, fut_anc_rot = rf.anchor_pos_w, rf.anchor_quat_w, rf.anchor_rotmat_w
                            fut_obj_pos, fut_obj_quat, fut_obj_rot = rf.obj_pos_w, rf.obj_quat_w, rf.obj_rotmat_w
                            fut_obj_v, fut_obj_w = rf.obj_lin_vel_w, rf.obj_ang_vel_w

                        if t_slice is not None:
                            t_fut_jpos = t_slice.fut_joint_pos[:, tau : tau + K]
                            t_fut_jvel = t_slice.fut_joint_vel[:, tau : tau + K]
                            t_fut_anc_pos = t_slice.fut_anchor_pos_w[:, tau : tau + K]
                            t_fut_anc_quat = t_slice.fut_anchor_quat_w[:, tau : tau + K]
                            t_fut_anc_rot = (
                                t_slice.fut_anchor_rotmat_w[:, tau : tau + K]
                                if t_slice.fut_anchor_rotmat_w is not None
                                else None
                            )
                            t_fut_obj_pos = t_slice.fut_obj_pos_w[:, tau : tau + K]
                            t_fut_obj_quat = t_slice.fut_obj_quat_w[:, tau : tau + K]
                            t_fut_obj_rot = (
                                t_slice.fut_obj_rotmat_w[:, tau : tau + K]
                                if t_slice.fut_obj_rotmat_w is not None
                                else None
                            )
                            t_fut_obj_v = t_slice.fut_obj_lin_vel_w[:, tau : tau + K]
                            t_fut_obj_w = t_slice.fut_obj_ang_vel_w[:, tau : tau + K]
                        else:
                            t_fut_jpos = t_fut_jvel = t_fut_anc_pos = t_fut_anc_quat = t_fut_anc_rot = None
                            t_fut_obj_pos = t_fut_obj_quat = t_fut_obj_rot = t_fut_obj_v = t_fut_obj_w = None

                        step0_flag = self._learner_one_scalar if tau == 0 else self._learner_zero_scalar
                        step_ge2_flag = self._learner_one_scalar if tau >= 2 else self._learner_zero_scalar
                        s_cur_before = s_cur
                        prev_a_before = prev_a
                        air_before = feet_air_cur
                        pfg_before = prev_feet_gnd
                        pre_z_tau = z_seq_pre[tau] if z_seq_pre is not None else None
                        (
                            s_next_raw,
                            s_cur,
                            fk_tpos,
                            fk_tmat,
                            fk_tvel,
                            fk_tang,
                            fk_cpos,
                            fk_cvel,
                            fk_rmat,
                            prev_a,
                            prev_res,
                            prev2_res,
                            feet_air_cur,
                            prev_feet_gnd,
                            _unused_r,
                            _unused_pt,
                            step_bc,
                            step_res_rate,
                            step_res_jerk,
                            _unused_obj_r,
                            h_ang,
                            h_q,
                            h_qd,
                            h_act,
                            h_grav,
                            obs_crit_cur,
                            a_exec_cur,
                            c_logits_cur,
                            cam_now_9,
                        ) = self._img_step_fn(
                            s_cur,
                            prev_a,
                            fk_tpos,
                            fk_tmat,
                            fk_tvel,
                            fk_tang,
                            fk_cpos,
                            fk_cvel,
                            fk_rmat,
                            prev_res,
                            prev2_res,
                            step0_flag,
                            step_ge2_flag,
                            feet_air_cur,
                            prev_feet_gnd,
                            t_cur,
                            xi,
                            ref_jpos,
                            ref_jvel,
                            ref_bpos,
                            ref_bquat,
                            ref_brot,
                            ref_bv,
                            ref_bw,
                            ref_opos,
                            ref_oquat,
                            ref_ov,
                            ref_ow,
                            ref_contact,
                            ref_o2b_pos,
                            ref_o2b_rot,
                            ref_anc_pg_z,
                            fut_jpos,
                            fut_jvel,
                            fut_anc_pos,
                            fut_anc_quat,
                            fut_obj_pos,
                            fut_obj_quat,
                            fut_obj_v,
                            fut_obj_w,
                            h_ang,
                            h_q,
                            h_qd,
                            h_act,
                            h_grav,
                            t_fut_jpos,
                            t_fut_jvel,
                            t_fut_anc_pos,
                            t_fut_anc_quat,
                            t_fut_obj_pos,
                            t_fut_obj_quat,
                            t_fut_obj_v,
                            t_fut_obj_w,
                            ref_orot,
                            fut_anc_rot,
                            fut_obj_rot,
                            t_fut_anc_rot,
                            t_fut_obj_rot,
                            action_delay_mask,
                            prev2_a if action_delay2_mask is not None else None,
                            action_delay2_mask,
                            prev_exec_a,
                            pre_z_tau,
                            True,
                            grav_bias,
                            cam_latched_9,
                            cam_w0,
                            cam_bias_9,
                            cam_occ_mask,
                        )
                        prev2_a = prev_a_before
                        prev_exec_a = a_exec_cur
                        if use_cam_sim and cam_now_9 is not None:
                            cam_q3, cam_q2, cam_q1 = cam_q2, cam_q1, cam_now_9
                            arrived_next = cam_w1 * cam_q1 + cam_w2 * cam_q2 + cam_w3 * cam_q3
                            if cam_phase is not None:
                                ref_m = (((tau + 1 + cam_phase) % zoh_p) == 0).float()
                                cam_latched_9 = ref_m * arrived_next + (1.0 - ref_m) * cam_latched_9
                            else:
                                cam_latched_9 = arrived_next

                        s_prev_list.append(s_cur_before)
                        s_next_list.append(s_next_raw)
                        a_cur_list.append(prev_a)
                        prev_a_list.append(prev_a_before)
                        c_logits_list.append(c_logits_cur)
                        air_before_list.append(air_before)
                        pfg_before_list.append(pfg_before)
                        t_cur_list.append(t_cur)
                        fk_tpos_list.append(fk_tpos)
                        fk_tmat_list.append(fk_tmat)
                        fk_tvel_list.append(fk_tvel)
                        fk_tang_list.append(fk_tang)
                        fk_cpos_list.append(fk_cpos)
                        fk_cvel_list.append(fk_cvel)
                        fk_rmat_list.append(fk_rmat)
                        step_bc_list.append(step_bc)
                        step_rate_list.append(step_res_rate)
                        step_jerk_list.append(step_res_jerk)
                        if crit_obs_seq is not None:
                            crit_obs_seq[tau].copy_(obs_crit_cur)

                    # Single vectorized `(H * B)` reward & termination pass outside the 32-step Python loop!
                    s_next_hb = torch.cat(s_next_list, dim=0)
                    if self.cfg.bptt_grad_decay < 1.0 - 1e-6:
                        fk_unscaled = l_task.run_fk(s_next_hb, with_quat=False, with_anchor_quat=False)
                        b_tpos, b_tmat = fk_unscaled.tracked_pos_w, fk_unscaled.tracked_rotmat_w
                        b_tvel, b_tang = fk_unscaled.tracked_lin_vel_w, fk_unscaled.tracked_ang_vel_w
                        b_cpos, b_cvel, b_rmat = (
                            fk_unscaled.contact_pos_w,
                            fk_unscaled.contact_lin_vel_w,
                            fk_unscaled.root_rotmat_w,
                        )
                    else:
                        b_tpos = torch.cat(fk_tpos_list, dim=0)
                        b_tmat = torch.cat(fk_tmat_list, dim=0)
                        b_tvel = torch.cat(fk_tvel_list, dim=0)
                        b_tang = torch.cat(fk_tang_list, dim=0)
                        b_cpos = torch.cat(fk_cpos_list, dim=0)
                        b_cvel = torch.cat(fk_cvel_list, dim=0)
                        b_rmat = torch.cat(fk_rmat_list, dim=0)

                    xi_hb = xi.unsqueeze(0).expand(H, B, -1).reshape(H * B, -1)
                    r_hb, p_term_hb, mean_obj_rew = self._batch_rew_term_fn(
                        torch.cat(s_prev_list, dim=0),
                        s_next_hb,
                        torch.cat(a_cur_list, dim=0),
                        torch.cat(prev_a_list, dim=0),
                        torch.cat(c_logits_list, dim=0),
                        b_tpos,
                        b_tmat,
                        b_tvel,
                        b_tang,
                        b_cpos,
                        b_cvel,
                        b_rmat,
                        torch.cat(air_before_list, dim=0),
                        torch.cat(pfg_before_list, dim=0),
                        torch.cat(t_cur_list, dim=0),
                        xi_hb,
                        ref_jpos_hb,
                        ref_jvel_hb,
                        ref_bpos_hb,
                        ref_bquat_hb,
                        ref_brot_hb,
                        ref_bv_hb,
                        ref_bw_hb,
                        ref_opos_hb,
                        ref_oquat_hb,
                        ref_orot_hb,
                        ref_ov_hb,
                        ref_ow_hb,
                        ref_contact_hb,
                        ref_o2b_pos_hb,
                        ref_o2b_rot_hb,
                        ref_anc_pg_z_hb,
                    )
                    r_seq_grad = r_hb.reshape(H, B)
                    p_term_seq_grad = p_term_hb.reshape(H, B)
                    step_obj_rew_sum = mean_obj_rew * float(H)
                    if rew_seq is not None and p_term_seq is not None:
                        rew_seq.copy_(r_seq_grad.detach())
                        p_term_seq.copy_(p_term_seq_grad.detach())

                    for tau in range(H):
                        r_step = r_seq_grad[tau]
                        p_term = p_term_seq_grad[tau]
                        s_next_raw = s_next_list[tau]
                        a_at_tau = a_cur_list[tau]
                        t_cur = t_cur_list[tau]

                        if self.teacher_policy is not None:
                            bc_loss_sum = bc_loss_sum + (discount_weight.detach() * step_bc_list[tau]).mean()
                        res_smooth_sum = res_smooth_sum + (discount_weight.detach() * step_rate_list[tau]).mean()
                        res_jerk_sum = res_jerk_sum + (discount_weight.detach() * step_jerk_list[tau]).mean()
                        imagined_return = imagined_return + discount_weight * r_step

                        if ref_slice is not None:
                            if tau in done_taus:
                                traj_done = ref_slice.traj_done[:, tau]
                                ref_fut_done = RefFutureWindow(
                                    joint_pos=ref_slice.fut_joint_pos[:, tau + 1 : tau + 1 + K],
                                    joint_vel=ref_slice.fut_joint_vel[:, tau + 1 : tau + 1 + K],
                                    anchor_pos_w=ref_slice.fut_anchor_pos_w[:, tau + 1 : tau + 1 + K],
                                    anchor_quat_w=ref_slice.fut_anchor_quat_w[:, tau + 1 : tau + 1 + K],
                                    obj_pos_w=ref_slice.fut_obj_pos_w[:, tau + 1 : tau + 1 + K],
                                    obj_quat_w=ref_slice.fut_obj_quat_w[:, tau + 1 : tau + 1 + K],
                                    obj_lin_vel_w=ref_slice.fut_obj_lin_vel_w[:, tau + 1 : tau + 1 + K],
                                    obj_ang_vel_w=ref_slice.fut_obj_ang_vel_w[:, tau + 1 : tau + 1 + K],
                                    anchor_rotmat_w=(
                                        ref_slice.fut_anchor_rotmat_w[:, tau + 1 : tau + 1 + K]
                                        if ref_slice.fut_anchor_rotmat_w is not None
                                        else None
                                    ),
                                    obj_rotmat_w=(
                                        ref_slice.fut_obj_rotmat_w[:, tau + 1 : tau + 1 + K]
                                        if ref_slice.fut_obj_rotmat_w is not None
                                        else None
                                    ),
                                )
                                fk_done = l_task.run_fk(s_next_raw, with_quat=False, with_anchor_quat=False)
                                obs_crit_done = l_task.build_privileged_obs(
                                    s_next_raw, a_at_tau, ref_fut_done, fk_res=fk_done, xi=xi
                                )
                                v_done_heads = self._raw_critic.forward_all(obs_crit_done, update_rms=False)
                                v_done = v_done_heads.min(dim=0).values.clamp(v_min, v_max)
                                if traj_done_seq is not None:
                                    v_done_critic = v_done_heads.mean(dim=0).clamp(v_min, v_max)
                                    traj_done_seq[tau].copy_(traj_done)
                                    done_v_seq[tau].copy_(v_done_critic.detach())
                                imagined_return = (
                                    imagined_return
                                    + discount_weight * self.cfg.gamma * (1.0 - p_term) * v_done * traj_done.float()
                                )
                                discount_weight = (
                                    discount_weight
                                    * self.cfg.gamma
                                    * (1.0 - p_term)
                                    * (~traj_done).float()
                                )
                            else:
                                discount_weight = discount_weight * self.cfg.gamma * (1.0 - p_term)
                        else:
                            t_next = t_cur + 1
                            traj_done = l_mref.is_done(m_ids, t_next)
                            if traj_done.any():
                                ref_fut_done = l_mref.get_future_window(m_ids, t_next)
                                fk_done = l_task.run_fk(s_next_raw, with_quat=False, with_anchor_quat=False)
                                obs_crit_done = l_task.build_privileged_obs(
                                    s_next_raw, a_at_tau, ref_fut_done, fk_res=fk_done, xi=xi
                                )
                                v_done_heads = self._raw_critic.forward_all(obs_crit_done, update_rms=False)
                                v_done = v_done_heads.min(dim=0).values.clamp(v_min, v_max)
                                if traj_done_seq is not None:
                                    v_done_critic = v_done_heads.mean(dim=0).clamp(v_min, v_max)
                                    traj_done_seq[tau].copy_(traj_done)
                                    done_v_seq[tau].copy_(v_done_critic.detach())
                                imagined_return = (
                                    imagined_return
                                    + discount_weight * self.cfg.gamma * (1.0 - p_term) * v_done * traj_done.float()
                                )
                            discount_weight = (
                                discount_weight
                                * self.cfg.gamma
                                * (1.0 - p_term)
                                * (~traj_done).float()
                            )

                    # On-manifold tail bootstrap V(s_H) via frozen ensemble Critic
                    anc_i = l_fk.anchor_tracked_idx
                    fk_tail = FKResult(
                        tracked_pos_w=fk_tpos,
                        tracked_rotmat_w=fk_tmat,
                        tracked_quat_w=None,
                        tracked_lin_vel_w=fk_tvel,
                        tracked_ang_vel_w=fk_tang,
                        contact_pos_w=fk_cpos,
                        contact_lin_vel_w=fk_cvel,
                        anchor_pos_w=fk_tpos[:, anc_i],
                        anchor_quat_w=None,
                        anchor_rotmat_w=fk_tmat[:, anc_i],
                        anchor_lin_vel_w=fk_tvel[:, anc_i],
                        anchor_ang_vel_w=fk_tang[:, anc_i],
                        root_rotmat_w=fk_rmat,
                    )
                    if ref_slice is not None:
                        ref_fut_tail = RefFutureWindow(
                            joint_pos=ref_slice.fut_joint_pos[:, H : H + K],
                            joint_vel=ref_slice.fut_joint_vel[:, H : H + K],
                            anchor_pos_w=ref_slice.fut_anchor_pos_w[:, H : H + K],
                            anchor_quat_w=ref_slice.fut_anchor_quat_w[:, H : H + K],
                            obj_pos_w=ref_slice.fut_obj_pos_w[:, H : H + K],
                            obj_quat_w=ref_slice.fut_obj_quat_w[:, H : H + K],
                            obj_lin_vel_w=ref_slice.fut_obj_lin_vel_w[:, H : H + K],
                            obj_ang_vel_w=ref_slice.fut_obj_ang_vel_w[:, H : H + K],
                            anchor_rotmat_w=(
                                ref_slice.fut_anchor_rotmat_w[:, H : H + K]
                                if ref_slice.fut_anchor_rotmat_w is not None
                                else None
                            ),
                            obj_rotmat_w=(
                                ref_slice.fut_obj_rotmat_w[:, H : H + K]
                                if ref_slice.fut_obj_rotmat_w is not None
                                else None
                            ),
                        )
                    else:
                        ref_fut_tail = l_mref.get_future_window(m_ids, t_0 + H)
                    obs_tail = l_task.build_privileged_obs(s_cur, prev_a, ref_fut_tail, fk_res=fk_tail, xi=xi)
                    v_tail = self.critic(obs_tail, update_rms=False, pessimistic=True).clamp(v_min, v_max)
                    imagined_return = imagined_return + discount_weight * v_tail

                    denom_h = float(max(1, H))
                    bc_term = bc_loss_sum / denom_h
                    res_rate_loss = (self.cfg.residual_rate_weight * l_task.step_dt * res_smooth_sum) / denom_h
                    res_jerk_loss = (self.cfg.residual_jerk_weight * l_task.step_dt * res_jerk_sum) / denom_h
                    actor_obj = -imagined_return.mean() / denom_h
                    policy_loss = (actor_obj + bc_coef * bc_term + res_rate_loss + res_jerk_loss) / float(num_mb)
                    policy_loss.backward()

                    if crit_obs_seq is not None:
                        cached_rollouts.append(
                            (crit_obs_seq, obs_tail.detach(), rew_seq, p_term_seq, traj_done_seq, done_v_seq)
                        )

                    mb_ret_sum = mb_ret_sum + imagined_return.mean().detach()
                    mb_bc_sum = mb_bc_sum + bc_term.detach()
                    mb_surv_sum = mb_surv_sum + discount_weight.mean().detach()
                    mb_obj_sum = mb_obj_sum + (step_obj_rew_sum / denom_h).detach()
                    mb_jerk_sum = mb_jerk_sum + (res_jerk_sum / denom_h).detach()

                gn_pol = self._clip_and_step_opt(self._raw_policy, self.policy_opt)
                if torch.isfinite(gn_pol):
                    self._update_ema_policy()

                if self.cfg.on_manifold_critic and cached_rollouts:
                    _freeze_params(self._raw_critic, False)
                    try:
                        c_obs_cat = torch.cat([x[0] for x in cached_rollouts], dim=1)
                        o_tail_cat = torch.cat([x[1] for x in cached_rollouts], dim=0)
                        r_cat = torch.cat([x[2] for x in cached_rollouts], dim=1)
                        pt_cat = torch.cat([x[3] for x in cached_rollouts], dim=1)
                        td_cat = torch.cat([x[4] for x in cached_rollouts], dim=1)
                        dv_cat = torch.cat([x[5] for x in cached_rollouts], dim=1)
                        c_loss = self._fit_critic_on_imagined_rollout(
                            c_obs_cat, o_tail_cat, r_cat, pt_cat, td_cat, dv_cat
                        )
                        img_crit_loss_accum = img_crit_loss_accum + c_loss
                        img_crit_updates += 1
                    finally:
                        _freeze_params(self._raw_critic, True)

                inv_mb = 1.0 / float(num_mb)
                ret_accum = ret_accum + mb_ret_sum * inv_mb
                bc_accum = bc_accum + mb_bc_sum * inv_mb
                surv_accum = surv_accum + mb_surv_sum * inv_mb
                obj_rew_accum = obj_rew_accum + mb_obj_sum * inv_mb
                res_jerk_accum = res_jerk_accum + mb_jerk_sum * inv_mb
        finally:
            if not self.pipeline_active:
                _freeze_params(l_wm, False)
            _freeze_params(self._raw_critic, False)

        denom = float(max(1, self.cfg.policy_updates_per_iter))
        metrics = {
            "policy/imagined_return": float((ret_accum / denom).item()),
            "policy/tail_survival_weight": float((surv_accum / denom).item()),
            "policy/imagined_obj_rew": float((obj_rew_accum / denom).item()),
            "policy/res_jerk": float((res_jerk_accum / denom).item()),
            "policy/action_std": float(self._raw_policy.std().mean().detach().item()),
        }
        if img_crit_updates > 0:
            metrics["critic/imagined_loss"] = float((img_crit_loss_accum / float(img_crit_updates)).item())
        if self.teacher_policy is not None:
            metrics["policy/bc_loss"] = float((bc_accum / denom).item())
            metrics["policy/bc_coef"] = bc_coef
        return metrics

    # ------------------------------------------------------------------
    # Checkpointing & Main Training Loop
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path, iteration: int) -> None:
        raw_pol = _unwrap_compiled(self._raw_policy)
        raw_crit = _unwrap_compiled(self._raw_critic)
        raw_wm = _unwrap_compiled(self._raw_world_model)

        # Sync latest nominal actuator buffers & EMA running stats before saving
        raw_pol.sync_actuator_buffers(self._learner_fk.default_joint_pos, self._learner_fk.action_scale)
        self._sync_ema_buffers()
        export_pol = self.ema_policy if self.ema_policy is not None else raw_pol
        is_multi_depth = isinstance(raw_pol, MultiEncoderDepthPolicy)
        is_enc_dec = isinstance(raw_pol, EncDecSuperMimicPolicy)
        if is_multi_depth:
            fmt_str = "supervisualmimic_sugar_v4"
            arch_str = "multi_enc_depth"
        elif is_enc_dec:
            fmt_str = "supermimic_sugar_v3"
            arch_str = "enc_dec"
        else:
            fmt_str = "supermimic_sugar_v2"
            arch_str = "mlp"
        payload = {
            "format": fmt_str,
            "policy_arch": arch_str,
            "stage": self.stage,
            "task_name": self.task.profile.task_name,
            "joint_names": list(self.fk.env_joint_names),
            "iteration": iteration,
            "next_iteration": iteration + 1,
            "obs_dim": raw_pol.obs_dim,
            "action_dim": raw_pol.action_dim,
            "hidden_dims": raw_pol.hidden_dims,
            "use_ref_residual": raw_pol.use_ref_residual,
            "legs_use_residual": raw_pol.legs_use_residual,
            "cfg": asdict(self.cfg),
            # Export smooth EMA weights in primary `policy_state_dict` so all eval/rollout/ONNX scripts get EMA automatically
            "policy_state_dict": _strip_compiled_prefix(export_pol.state_dict()),
            "live_policy_state_dict": _strip_compiled_prefix(raw_pol.state_dict()),
            "critic_state_dict": _strip_compiled_prefix(raw_crit.state_dict()),
            "world_model_state_dict": _strip_compiled_prefix(raw_wm.state_dict()),
            "policy_opt_state_dict": self.policy_opt.state_dict(),
            "critic_opt_state_dict": self.critic_opt.state_dict(),
            "wm_opt_state_dict": self.wm_opt.state_dict(),
            "guard_state": {
                "wm_loss_ema": self._wm_loss_ema,
                "wm_guard_steps": self._wm_guard_steps,
                "wm_consec_skips": self._wm_consec_skips,
                "critic_loss_ema": self._critic_loss_ema,
                "critic_guard_steps": self._critic_guard_steps,
                "critic_consec_skips": self._critic_consec_skips,
            },
        }
        if is_multi_depth:
            payload["cmd_dim"] = raw_pol.cmd_dim
            payload["history_len"] = raw_pol.history_len
            payload["depth_shape"] = raw_pol.depth_shape
            payload["depth_in_channels"] = raw_pol.depth_in_channels
            payload["depth_stack_stride"] = raw_pol.depth_stack_stride
            payload["depth_feat_dim"] = raw_pol.depth_feat_dim
            payload["latent_dim"] = raw_pol.latent_dim
            payload["anchor_hidden_dims"] = raw_pol.anchor_hidden_dims
            payload["depth_hidden_dims"] = raw_pol.depth_hidden_dims
            payload["dec_hidden_dims"] = raw_pol.dec_hidden_dims
            payload["use_aux_load_head"] = bool(raw_pol.use_aux_load_head)
            payload["aux_load_dim"] = int(raw_pol.aux_load_dim)
            payload["use_box_sdf"] = bool(self.task.use_box_sdf)
            payload["box_sdf_probes"] = int(self.task.box_sdf_probes)
            payload["wm_state_feat_dim"] = int(self.task.wm_state_feat_dim)
            payload["xi_dim"] = int(self._xi_dim)
        elif is_enc_dec:
            payload["goal_dim"] = raw_pol.goal_dim
            payload["latent_dim"] = raw_pol.latent_dim
            payload["enc_hidden_dims"] = raw_pol.enc_hidden_dims
            payload["dec_hidden_dims"] = raw_pol.dec_hidden_dims
        mc = getattr(self.bridge, "motion_cmd", None)
        if (
            mc is not None
            and hasattr(mc, "init_pool")
            and hasattr(mc, "count")
            and isinstance(mc.init_pool, dict)
            and "flag" in mc.init_pool
        ):
            flag_mask = mc.init_pool["flag"].detach().clone().bool()
            if flag_mask.ndim == 2 and flag_mask.shape[1] > 0:
                flag_mask[:, 0] = False
            valid_idx = flag_mask.nonzero(as_tuple=False)
            payload["motion_cmd_state"] = {
                "count": int(mc.count),
                "pool_shape": tuple(mc.init_pool["flag"].shape),
                "valid_indices": valid_idx.cpu(),
                "entries": {
                    k: v[valid_idx[:, 0], valid_idx[:, 1]].detach().cpu()
                    for k, v in mc.init_pool.items()
                    if k != "flag"
                },
            }
        os.makedirs(os.path.dirname(str(path)), exist_ok=True)
        tmp_path = f"{path}.tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, str(path))

        # Auto-export lightweight standalone `StandaloneDepthTrackerPolicy` (zero privileged inputs!)
        if is_multi_depth and isinstance(export_pol, MultiEncoderDepthPolicy):
            p_obj = Path(path)
            dt_path = (
                p_obj.with_name("depth_tracker_latest.pt")
                if p_obj.name == "model_latest.pt"
                else p_obj.with_name(f"{p_obj.stem}_depth_tracker.pt")
            )
            dt_payload = {
                "format": "supervisualmimic_depth_tracker_v4",
                "policy_arch": "depth_tracker",
                "stage": "depth_tracker",
                "task_name": self.task.profile.task_name,
                "joint_names": list(self.fk.env_joint_names),
                "iteration": iteration,
                "cmd_dim": raw_pol.cmd_dim,
                "history_len": raw_pol.history_len,
                "obs_dim": raw_pol.cmd_dim + raw_pol.proprio_dim,
                "action_dim": raw_pol.action_dim,
                "depth_shape": raw_pol.depth_shape,
                "depth_in_channels": raw_pol.depth_in_channels,
                "depth_stack_stride": raw_pol.depth_stack_stride,
                "depth_feat_dim": raw_pol.depth_feat_dim,
                "latent_dim": raw_pol.latent_dim,
                "depth_hidden_dims": raw_pol.depth_hidden_dims,
                "dec_hidden_dims": raw_pol.dec_hidden_dims,
                "hidden_dims": raw_pol.dec_hidden_dims,
                "use_ref_residual": raw_pol.use_ref_residual,
                "legs_use_residual": raw_pol.legs_use_residual,
                "policy_state_dict": _strip_compiled_prefix(export_pol.export_depth_tracker_state_dict()),
            }
            dt_tmp = f"{dt_path}.tmp"
            torch.save(dt_payload, dt_tmp)
            os.replace(dt_tmp, str(dt_path))

    def load_checkpoint(
        self, path: str | Path, *, reset_iter: bool = False, load_optimizers: bool = True
    ) -> int:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        raw_pol = _unwrap_compiled(self._raw_policy)
        ema_sd = _compat_policy_state_dict(payload["policy_state_dict"], raw_pol)
        if not reset_iter and "live_policy_state_dict" in payload:
            live_sd = _compat_policy_state_dict(payload["live_policy_state_dict"], raw_pol)
            raw_pol.load_state_dict(live_sd, strict=True)
        else:
            raw_pol.load_state_dict(ema_sd, strict=True)
        if self.ema_policy is not None:
            self.ema_policy.load_state_dict(ema_sd, strict=True)
        _unwrap_compiled(self._raw_critic).load_state_dict(_strip_compiled_prefix(payload["critic_state_dict"]))
        _unwrap_compiled(self._raw_world_model).load_state_dict(
            _strip_compiled_prefix(payload["world_model_state_dict"])
        )
        if self.pipeline_active:
            self._pipeline_sync_learner_to_actor(sync_obs_rms=True)
            self._pipeline_sync_actor_to_learner(n_rows=0)
        if not reset_iter and isinstance(payload.get("guard_state"), dict):
            gs = payload["guard_state"]
            self._wm_loss_ema = gs.get("wm_loss_ema")
            self._wm_guard_steps = int(gs.get("wm_guard_steps", 0))
            self._wm_consec_skips = int(gs.get("wm_consec_skips", 0))
            self._critic_loss_ema = gs.get("critic_loss_ema")
            self._critic_guard_steps = int(gs.get("critic_guard_steps", 0))
            self._critic_consec_skips = int(gs.get("critic_consec_skips", 0))
        if load_optimizers:
            for opt, key in (
                (self.policy_opt, "policy_opt_state_dict"),
                (self.critic_opt, "critic_opt_state_dict"),
                (self.wm_opt, "wm_opt_state_dict"),
            ):
                if key in payload:
                    try:
                        opt.load_state_dict(payload[key])
                    except (ValueError, KeyError) as exc:
                        print(f"[SuperMimic] WARNING: Skipping incompatible {key} ({exc}); starting fresh optimizer state.")

        if not reset_iter and "motion_cmd_state" in payload:
            mc_state = payload["motion_cmd_state"]
            mc = getattr(self.bridge, "motion_cmd", None)
            if (
                mc is not None
                and hasattr(mc, "init_pool")
                and hasattr(mc, "count")
                and isinstance(mc.init_pool, dict)
                and "flag" in mc.init_pool
            ):
                if tuple(mc.init_pool["flag"].shape) == tuple(mc_state.get("pool_shape", ())):
                    mc.count = int(mc_state["count"])
                    mc.init_pool["flag"].zero_()
                    if mc.init_pool["flag"].ndim == 2 and mc.init_pool["flag"].shape[1] > 0:
                        mc.init_pool["flag"][:, 0] = True
                    v_idx = mc_state["valid_indices"].to(device=mc.init_pool["flag"].device, dtype=torch.long)
                    if v_idx.numel() > 0:
                        for k, vals in mc_state.get("entries", {}).items():
                            if k in mc.init_pool and k != "flag":
                                mc.init_pool[k][v_idx[:, 0], v_idx[:, 1]] = vals.to(
                                    device=mc.init_pool[k].device, dtype=mc.init_pool[k].dtype
                                )
                        mc.init_pool["flag"][v_idx[:, 0], v_idx[:, 1]] = True

        if reset_iter:
            self.current_iter = 0
        elif "next_iteration" in payload:
            self.current_iter = int(payload["next_iteration"])
        else:
            self.current_iter = int(payload.get("iteration", -1)) + 1
        return self.current_iter

    def auto_resume(self) -> Path | None:
        """Resume from `model_latest.pt` (or highest valid `model_<iter>.pt`) in `self.log_dir` if present."""
        candidates: list[Path] = []
        latest_p = self.log_dir / "model_latest.pt"
        if latest_p.is_file():
            candidates.append(latest_p)

        numbered: list[tuple[int, Path]] = []
        for p in self.log_dir.glob("model_*.pt"):
            stem_num = p.stem.removeprefix("model_")
            if stem_num.isdigit():
                numbered.append((int(stem_num), p))
        numbered.sort(key=lambda item: item[0], reverse=True)
        candidates.extend(p for _, p in numbered)

        for cand in candidates:
            try:
                next_it = self.load_checkpoint(cand)
                print(f"[SuperMimic] Auto-resumed from {cand} (next_iteration={next_it})", flush=True)
                return cand
            except Exception as exc:
                print(f"[SuperMimic] WARNING: Skipping unreadable checkpoint '{cand}' ({exc})", flush=True)
        return None

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _finalize_iteration(
        self,
        *,
        it: int,
        max_iterations: int,
        steps_per_iter: int,
        c_stats: dict[str, float],
        wm_stats: dict[str, float],
        crit_stats: dict[str, float],
        pol_stats: dict[str, float],
        perf_stats: dict[str, float],
        last_ckpt_path: Path,
    ) -> Path:
        if "critic/loss" not in crit_stats:
            crit_stats = {**crit_stats, "critic/loss": float(pol_stats.get("critic/imagined_loss", 0.0))}

        self.current_iter = it + 1
        total_timesteps = (it + 1) * steps_per_iter
        fps = int(perf_stats["perf/fps"])

        all_metrics = {**c_stats, **wm_stats, **crit_stats, **pol_stats, **perf_stats}
        should_log = (
            (it < max(10, self.cfg.wm_warmup_iters + 1))
            or (it % 10 == 0)
            or (it == max_iterations - 1)
        )
        if self.tb_writer is not None:
            for k, v in all_metrics.items():
                self.tb_writer.add_scalar(k, v, it)
            if should_log:
                self.tb_writer.flush()

        if should_log:
            bc_str = (
                f" | bc={pol_stats.get('policy/bc_loss', 0.0):.4f} (w={pol_stats.get('policy/bc_coef', 0.0):.2f})"
                if "policy/bc_loss" in pol_stats
                else (
                    f" | lbc={pol_stats.get('policy/latent_bc', 0.0):.4f} (anc={pol_stats.get('policy/anchor_frac', 1.0):.2f})"
                    + (
                        f" | aux={pol_stats['policy/aux_load']:.3f}"
                        if pol_stats.get("policy/aux_load", 0.0) > 0.0
                        else ""
                    )
                    if "policy/latent_bc" in pol_stats
                    else ""
                )
            )
            proxy = c_stats.get("rollout_proxy/det_t0_success_rate")
            d_proxy = c_stats.get("rollout_proxy/det_depth_success_rate")
            proxy_str = f" | t0_succ={proxy:.2f}" if proxy is not None else ""
            if d_proxy is not None:
                proxy_str += f" | depth_succ={d_proxy:.2f}"
            pipe_str = (
                f" | 2gpu={perf_stats['perf/actor_gpu0_s']:.1f}||{perf_stats['perf/learner_gpu1_s']:.1f}s"
                if "perf/actor_gpu0_s" in perf_stats
                else ""
            )
            print(
                f"Learning iteration {it}/{max_iterations} | Total timesteps: {total_timesteps} | "
                f"FPS: {fps} | sim_rew={c_stats['collect/sim_step_reward']:.4f} | "
                f"img_ret={pol_stats.get('policy/imagined_return', 0.0):.3f} | "
                f"wm_pos={wm_stats.get('wm/pos_err_mm', 0.0):.1f}mm | "
                f"wm_obj={wm_stats.get('wm/obj_err_mm', 0.0):.1f}mm | "
                f"v_loss={crit_stats['critic/loss']:.4f}{proxy_str} | "
                f"t(c/w/v/p)={perf_stats['perf/collect_s']:.1f}/{perf_stats['perf/wm_s']:.1f}/"
                f"{perf_stats['perf/critic_s']:.1f}/{perf_stats['perf/policy_s']:.1f}s{pipe_str}{bc_str}",
                flush=True,
            )

        if (it > 0 and it % self.cfg.save_interval == 0) or (it == max_iterations - 1):
            ckpt_p = self.log_dir / f"model_{it}.pt"
            self.save_checkpoint(ckpt_p, iteration=it)
            self.save_checkpoint(self.log_dir / "model_latest.pt", iteration=it)
            last_ckpt_path = ckpt_p
            print(f"[SuperMimic] Saved checkpoint -> {ckpt_p} (iter={it})", flush=True)
        return last_ckpt_path

    def learn(self, max_iterations: int) -> Path:
        """Run full SuperMimic training loop for `max_iterations` and save SUGAR-compatible `model_*.pt`."""
        start_iter = self.current_iter
        steps_per_iter = self.cfg.steps_per_env * self.num_envs
        mode_tag = f"pipeline({self.device}||{self.learner_device})" if self.pipeline_active else str(self.device)
        print(
            f"[SuperMimic Trainer] Starting stage='{self.stage}' | task='{self.task.profile.task_name}' | "
            f"envs={self.num_envs} | horizon={self.cfg.imagination_horizon} | "
            f"device={mode_tag} | iters={start_iter}..{max_iterations}"
        )

        last_ckpt_path = self.log_dir / f"model_{max(0, max_iterations - 1)}.pt"
        if start_iter >= max_iterations:
            if not last_ckpt_path.is_file():
                self.save_checkpoint(last_ckpt_path, iteration=max(0, max_iterations - 1))
                print(f"[SuperMimic] Saved checkpoint -> {last_ckpt_path} (iter={max(0, max_iterations - 1)})")
            if self.tb_writer is not None:
                self.tb_writer.flush()
                self.tb_writer.close()
            return last_ckpt_path

        min_warmup_steps = max(self.cfg.wm_seq_len, 5)
        if start_iter > 0 and self.replay.size < min_warmup_steps:
            while self.replay.size < min_warmup_steps:
                self.collect_rollout(iteration=start_iter, max_iterations=max_iterations)

        if not self.pipeline_active:
            for it in range(start_iter, max_iterations):
                lr_scale = self._apply_lr_schedule(it, max_iterations)
                self._sync()
                t0 = time.perf_counter()
                critic_obs_flat, returns_flat, c_stats = self.collect_rollout(
                    iteration=it, max_iterations=max_iterations
                )
                self._sync()
                t1 = time.perf_counter()
                wm_stats = self.update_world_model()
                self._sync()
                t2 = time.perf_counter()
                if (not self.cfg.on_manifold_critic) or (it < self.cfg.wm_warmup_iters):
                    crit_stats = self.update_critic(critic_obs_flat, returns_flat)
                else:
                    crit_stats = {}
                self._sync()
                t3 = time.perf_counter()
                pol_stats = self.update_policy(it)
                self._sync()
                t4 = time.perf_counter()
                dt = max(1e-6, t4 - t0)
                fps = int(steps_per_iter / dt)

                perf_stats = {
                    "perf/fps": float(fps),
                    "perf/iter_s": dt,
                    "perf/collect_s": t1 - t0,
                    "perf/wm_s": t2 - t1,
                    "perf/critic_s": t3 - t2,
                    "perf/policy_s": t4 - t3,
                    "policy/lr_scale": lr_scale,
                }
                last_ckpt_path = self._finalize_iteration(
                    it=it,
                    max_iterations=max_iterations,
                    steps_per_iter=steps_per_iter,
                    c_stats=c_stats,
                    wm_stats=wm_stats,
                    crit_stats=crit_stats,
                    pol_stats=pol_stats,
                    perf_stats=perf_stats,
                    last_ckpt_path=last_ckpt_path,
                )
        else:
            pending_future: Future[tuple[dict[str, float], float]] | None = None
            pending_ctx: dict[str, Any] | None = None
            learner_compiled: bool = not bool(self.cfg.compile_models)

            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sm_learner") as executor:
                for it in range(start_iter, max_iterations):
                    self._apply_wm_lr(it, max_iterations)
                    self._sync()
                    t_iter0 = time.perf_counter()
                    critic_obs_flat, returns_flat, c_stats = self.collect_rollout(
                        iteration=it, max_iterations=max_iterations
                    )
                    self._sync()
                    t_c1 = time.perf_counter()
                    wm_stats = self.update_world_model()
                    self._sync()
                    t_w1 = time.perf_counter()
                    actor_gpu0_s = t_w1 - t_iter0

                    # 1. Drain previous iteration's concurrent Learner job (`learner_device`) before barrier sync
                    if pending_future is not None and pending_ctx is not None:
                        p_pol_stats, p_learner_s = pending_future.result()
                        t_s0 = time.perf_counter()
                        self._pipeline_sync_learner_to_actor(sync_obs_rms=False)
                        sync_l2a_s = time.perf_counter() - t_s0
                        p_wall_dt = max(1e-6, time.perf_counter() - pending_ctx["t_wall_start"])
                        p_fps = int(steps_per_iter / p_wall_dt)
                        p_perf = {
                            "perf/fps": float(p_fps),
                            "perf/iter_s": p_wall_dt,
                            "perf/collect_s": pending_ctx["collect_s"],
                            "perf/wm_s": pending_ctx["wm_s"],
                            "perf/critic_s": pending_ctx["critic_s"],
                            "perf/policy_s": p_learner_s,
                            "perf/actor_gpu0_s": pending_ctx["actor_gpu0_s"],
                            "perf/learner_gpu1_s": p_learner_s,
                            "perf/pipe_sync_s": pending_ctx["sync_a2l_s"] + sync_l2a_s,
                            "policy/lr_scale": pending_ctx["lr_scale"],
                        }
                        last_ckpt_path = self._finalize_iteration(
                            it=pending_ctx["it"],
                            max_iterations=max_iterations,
                            steps_per_iter=steps_per_iter,
                            c_stats=pending_ctx["c_stats"],
                            wm_stats=pending_ctx["wm_stats"],
                            crit_stats=pending_ctx["crit_stats"],
                            pol_stats=p_pol_stats,
                            perf_stats=p_perf,
                            last_ckpt_path=last_ckpt_path,
                        )
                        pending_future = None
                        pending_ctx = None

                    # 2. Single-thread barrier: push newest replay slice + WM weights/stats + Actor obs_rms -> Learner
                    t_a2l0 = time.perf_counter()
                    n_sync_rows = self.replay.size if self._learner_replay.size == 0 else self.cfg.steps_per_env
                    need_off_manifold_critic = (not self.cfg.on_manifold_critic) or (it < self.cfg.wm_warmup_iters)
                    self._pipeline_sync_actor_to_learner(
                        n_rows=n_sync_rows,
                        sync_critic_rms=need_off_manifold_critic,
                    )
                    lr_scale = self._apply_learner_lr(it, max_iterations)
                    t_a2l_done = time.perf_counter()
                    sync_a2l_s = t_a2l_done - t_a2l0

                    if need_off_manifold_critic:
                        t_cr0 = time.perf_counter()
                        crit_stats = self.update_critic(critic_obs_flat, returns_flat)
                        self._pipeline_sync_learner_to_actor(sync_obs_rms=False)
                        critic_s = time.perf_counter() - t_cr0
                    else:
                        crit_stats = {}
                        critic_s = 0.0

                    # 3. Submit iteration `it` 32-step BPTT + On-Manifold Critic asynchronously to Learner GPU
                    fut = executor.submit(self._run_learner_job, it)
                    is_ckpt_iter = (it > 0 and it % self.cfg.save_interval == 0) or (it == max_iterations - 1)
                    need_first_compile_drain = (not learner_compiled) and (it >= self.cfg.wm_warmup_iters)
                    if is_ckpt_iter or need_first_compile_drain:
                        pol_stats, learner_s = fut.result()
                        if need_first_compile_drain:
                            learner_compiled = True
                        t_s0 = time.perf_counter()
                        self._pipeline_sync_learner_to_actor(sync_obs_rms=False)
                        sync_end_s = time.perf_counter() - t_s0
                        wall_dt = max(1e-6, time.perf_counter() - t_iter0)
                        fps = int(steps_per_iter / wall_dt)
                        perf_stats = {
                            "perf/fps": float(fps),
                            "perf/iter_s": wall_dt,
                            "perf/collect_s": t_c1 - t_iter0,
                            "perf/wm_s": t_w1 - t_c1,
                            "perf/critic_s": critic_s,
                            "perf/policy_s": learner_s,
                            "perf/actor_gpu0_s": actor_gpu0_s,
                            "perf/learner_gpu1_s": learner_s,
                            "perf/pipe_sync_s": sync_a2l_s + sync_end_s,
                            "policy/lr_scale": lr_scale,
                        }
                        last_ckpt_path = self._finalize_iteration(
                            it=it,
                            max_iterations=max_iterations,
                            steps_per_iter=steps_per_iter,
                            c_stats=c_stats,
                            wm_stats=wm_stats,
                            crit_stats=crit_stats,
                            pol_stats=pol_stats,
                            perf_stats=perf_stats,
                            last_ckpt_path=last_ckpt_path,
                        )
                    else:
                        pending_future = fut
                        pending_ctx = {
                            "it": it,
                            "t_wall_start": t_a2l0,
                            "collect_s": t_c1 - t_iter0,
                            "wm_s": t_w1 - t_c1,
                            "critic_s": critic_s,
                            "actor_gpu0_s": actor_gpu0_s,
                            "sync_a2l_s": sync_a2l_s,
                            "lr_scale": lr_scale,
                            "c_stats": c_stats,
                            "wm_stats": wm_stats,
                            "crit_stats": crit_stats,
                        }

        if self.tb_writer is not None:
            self.tb_writer.flush()
            self.tb_writer.close()
        return last_ckpt_path
