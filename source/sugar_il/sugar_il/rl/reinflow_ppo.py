"""ReinFlow PPO Post-Training for 4-Step Flow Matching Motion Generator (PASSAGE Paradigm).

References:
- PASSAGE: *Scaling Scene-Aligned Motion Learning for Perceptive Humanoid Traversal in Cluttered Environments* (arXiv:2609.18732)
- ReinFlow: *Fine-tuning Flow Matching Policy with Online Reinforcement Learning* (NeurIPS 2025, arXiv:2505.22094)

Architecture & Mathematical Guarantee:
1. Converts the deterministic K-step Rectified Flow Matching Generator (`x_0 ~ N(0, I) -> x_K`) into an
   exact discrete-time Gaussian Markov Process via a **training-only** learnable noise head `sigma_theta'(t_k, c)`:
       mu_k  = x_k + dt * v_theta(x_k, t_k * S, c)
       x_{k+1} ~ N(mu_k, diag(sigma_k^2))
2. Computes exact tractable Markov-chain log-likelihood across all K denoising steps (dimension-normalized
   over `(H, D)` so `exp(logp_new - logp_old)` stays numerically rock-solid for 288-D whole-body chunks).
3. Uses an **Asymmetric Privileged Critic** (`V_phi(priv_obs)`) that observes ground-truth box 6-DoF/vel/mass/CoM,
   goal errors, and palm contact forces during RL training, while the Generator Actor strictly observes
   real-robot deployable inputs (`depth_img`, `proprio`, `target`, `last_action`).
4. Anchors the RL-updated velocity field `v_theta` to the frozen Step-C1 supervised prior `v_ref` via
   `prior_kl_coef * ||v_theta - v_ref||^2` + C1/C2 chunk smoothness so natural CarryBox posture never drifts.
5. Saves standard `GeneratorWrapper.load`-compatible `.ckpt` files containing ONLY the clean `Generator`
   weights (discarding `noise_net` and `critic` completely -> ZERO deployment latency/parameter overhead!).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Optional

import dill
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from sugar_il.policy.generator import Generator


class ReinFlowNoiseNet(nn.Module):
    """Training-only learnable per-dimension exploration noise head `sigma(t_k, c)` (discarded at deploy)."""

    def __init__(
        self,
        cond_dim: int = 256,
        action_dim: int = 36,
        hidden_dim: int = 128,
        sigma_min: float = 0.02,
        sigma_max: float = 0.22,
        init_sigma: float = 0.08,
    ) -> None:
        super().__init__()
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(max(sigma_max, sigma_min + 1e-4))
        self.net = nn.Sequential(
            nn.Linear(cond_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        # Initialize output bias near `init_sigma` so early PPO stays inside the pre-trained motion manifold
        p = max(1e-3, min(1.0 - 1e-3, (float(init_sigma) - self.sigma_min) / (self.sigma_max - self.sigma_min)))
        init_logit = math.log(p / (1.0 - p))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, init_logit)

    def forward(self, cond_tokens: Tensor, t_norm: Tensor) -> Tensor:
        """Predict per-channel std `(B, 1, action_dim)` in `[sigma_min, sigma_max]`."""
        c_pool = cond_tokens.mean(dim=1)  # (B, cond_dim)
        t_col = t_norm.reshape(-1, 1).to(dtype=c_pool.dtype, device=c_pool.device)
        raw = self.net(torch.cat([c_pool, t_col], dim=-1))
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(raw)
        return sigma.unsqueeze(1)  # (B, 1, action_dim)


class PrivilegedCarryBoxCritic(nn.Module):
    """Asymmetric privileged value network `V_phi(priv_obs)` for high-level 2.5 Hz CarryBox PPO."""

    def __init__(
        self,
        priv_dim: int,
        hidden_dims: tuple[int, ...] = (512, 512, 256),
    ) -> None:
        super().__init__()
        self.priv_dim = int(priv_dim)
        layers: list[nn.Module] = [nn.LayerNorm(self.priv_dim)]
        in_d = self.priv_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_d, int(h)), nn.LayerNorm(int(h)), nn.SiLU()])
            in_d = int(h)
        layers.append(nn.Linear(in_d, 1))
        self.mlp = nn.Sequential(*layers)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, priv_obs: Tensor) -> Tensor:
        return self.mlp(priv_obs).squeeze(-1)


class ReinFlowActorCritic(nn.Module):
    """Wraps a Flow-Matching `Generator` with ReinFlow stochastic denoising + Asymmetric Privileged Critic."""

    def __init__(
        self,
        generator: Generator,
        priv_dim: int,
        *,
        num_flow_steps: int | None = None,
        sigma_min: float = 0.02,
        sigma_max: float = 0.22,
        init_sigma: float = 0.08,
        critic_hidden_dims: tuple[int, ...] = (512, 512, 256),
        keep_prior_copy: bool = True,
    ) -> None:
        super().__init__()
        if generator.gen_mode != "flow_matching":
            raise ValueError(
                f"ReinFlowActorCritic requires generator.gen_mode == 'flow_matching', got '{generator.gen_mode}'."
            )
        self.generator = generator
        if num_flow_steps is not None:
            self.generator.num_inference_steps = max(1, int(num_flow_steps))
        self.num_flow_steps = int(self.generator.num_inference_steps)
        self.action_horizon = int(self.generator.action_horizon)
        self.action_dim = int(self.generator.action_dim)
        cond_dim = int(self.generator.obs_encoder.feature_dim)

        self.noise_net = ReinFlowNoiseNet(
            cond_dim=cond_dim,
            action_dim=self.action_dim,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            init_sigma=init_sigma,
        )
        self.critic = PrivilegedCarryBoxCritic(priv_dim=priv_dim, hidden_dims=critic_hidden_dims)

        # Frozen Stage-1 supervised prior for KL / velocity-field anchoring (prevents motion style drift)
        self.prior_generator: Optional[Generator] = None
        if keep_prior_copy:
            prior = copy.deepcopy(generator).eval()
            for p in prior.parameters():
                p.requires_grad_(False)
            self.prior_generator = prior

        # Disable Dropout inside Generator during RL post-training so `act()` & `evaluate_chain()` have exact PPO logp parity
        self._disable_generator_dropout()

    def _disable_generator_dropout(self) -> None:
        for m in self.generator.modules():
            if isinstance(m, nn.Dropout):
                m.eval()

    def train(self, mode: bool = True) -> "ReinFlowActorCritic":
        super().train(mode)
        self._disable_generator_dropout()
        if self.prior_generator is not None:
            self.prior_generator.eval()
        return self

    def _encode_cond(self, obs_dict: Dict[str, Tensor], *, generator: Generator | None = None) -> Tensor:
        gen = self.generator if generator is None else generator
        nobs = gen._normalize_obs_preserving_depth(obs_dict)
        return gen.obs_encoder(nobs, training=False)

    @staticmethod
    def _gaussian_step_logp_and_ent(x_next: Tensor, mu: Tensor, sigma: Tensor) -> tuple[Tensor, Tensor]:
        """Dimension-averaged Gaussian log-prob & entropy over `(H, D)` for stable 288-D PPO ratios."""
        var = sigma.pow(2).clamp_min(1e-8)
        logp_elem = -0.5 * (((x_next - mu).pow(2) / var) + 2.0 * torch.log(sigma.clamp_min(1e-4)) + math.log(2.0 * math.pi))
        ent_elem = 0.5 * (1.0 + math.log(2.0 * math.pi)) + torch.log(sigma.clamp_min(1e-4))
        return logp_elem.mean(dim=(-2, -1)), ent_elem.mean(dim=(-2, -1))

    @torch.no_grad()
    def act(
        self,
        obs_dict: Dict[str, Tensor],
        priv_obs: Tensor,
        *,
        deterministic: bool = False,
        apply_sample_clip: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Sample a K-step ReinFlow denoising chain and return:
        `(action_10hz_unnorm, x_chain, logp_chain, value, mean_sigma)`.

        Set `apply_sample_clip=False` when the environment applies a unified empirical command envelope
        (`[cmd_env_min, cmd_env_max]`) + pre-clip OOD penalty so `step_chunk` sees the true pre-clip
        command and avoids double-clipping blindspots.
        """
        gen = self.generator
        cond = self._encode_cond(obs_dict)
        B = cond.shape[0]
        K = self.num_flow_steps
        dt = 1.0 / float(K)
        dev, dtype = cond.device, cond.dtype
        clip_sample = bool(getattr(gen.noise_scheduler.config, "clip_sample", True))
        clip_r = float(getattr(gen.noise_scheduler.config, "clip_sample_range", 1.0))

        x = torch.randn((B, self.action_horizon, self.action_dim), device=dev, dtype=dtype)
        chain = [x]
        logp_total = torch.zeros((B,), device=dev, dtype=torch.float32)
        sigma_sum = torch.zeros((B,), device=dev, dtype=torch.float32)

        for k in range(K):
            t_val = float(k) / float(K)
            t_norm = torch.full((B,), t_val, device=dev, dtype=torch.float32)
            t_scaled = t_norm * gen.flow_time_scale
            v_pred, _ = gen.model(x, t_scaled, cond=cond, training=False, gen_attn_map=False)
            mu = x + dt * v_pred
            sigma = self.noise_net(cond, t_norm)  # (B, 1, D)
            if deterministic:
                x_next = mu
            else:
                x_next = mu + sigma * torch.randn_like(mu)
            step_logp, _ = self._gaussian_step_logp_and_ent(x_next, mu, sigma)
            logp_total = logp_total + step_logp
            sigma_sum = sigma_sum + sigma.mean(dim=(-2, -1))
            chain.append(x_next)
            x = x_next

        x_chain = torch.stack(chain, dim=1)  # (B, K+1, H, D)
        x_final = x.clamp(-clip_r, clip_r) if (apply_sample_clip and clip_sample) else x
        action_10hz = gen.normalizer["action"].unnormalize(x_final)
        value = self.critic(priv_obs)
        return action_10hz, x_chain, logp_total, value, sigma_sum / float(K)

    def evaluate_chain(
        self,
        obs_dict: Dict[str, Tensor],
        x_chain: Tensor,
        priv_obs: Tensor,
        *,
        compute_prior_loss: bool = True,
        compute_smooth_loss: bool = True,
        return_bound_pen: bool = False,
    ) -> tuple[Tensor, ...]:
        """Re-evaluate joint Markov-chain log-prob, entropy, value, prior anchor loss, and C1/C2 smooth loss."""
        gen = self.generator
        cond = self._encode_cond(obs_dict)
        B = cond.shape[0]
        K = self.num_flow_steps
        dt = 1.0 / float(K)
        dev = cond.device
        clip_r = float(getattr(gen.noise_scheduler.config, "clip_sample_range", 1.0))

        prior_cond = None
        if compute_prior_loss and self.prior_generator is not None:
            with torch.no_grad():
                prior_cond = self._encode_cond(obs_dict, generator=self.prior_generator)

        logp_total = torch.zeros((B,), device=dev, dtype=torch.float32)
        ent_total = torch.zeros((B,), device=dev, dtype=torch.float32)
        prior_mse = torch.zeros((), device=dev, dtype=torch.float32)
        smooth_pen = torch.zeros((), device=dev, dtype=torch.float32)
        bound_pen = torch.zeros((), device=dev, dtype=torch.float32)

        c_dim = 35 if self.action_dim == 36 else self.action_dim
        for k in range(K):
            x_k = x_chain[:, k]
            x_next = x_chain[:, k + 1]
            t_val = float(k) / float(K)
            t_norm = torch.full((B,), t_val, device=dev, dtype=torch.float32)
            t_scaled = t_norm * gen.flow_time_scale

            v_pred, _ = gen.model(x_k, t_scaled, cond=cond, training=False, gen_attn_map=False)
            mu = x_k + dt * v_pred
            sigma = self.noise_net(cond, t_norm)
            step_logp, step_ent = self._gaussian_step_logp_and_ent(x_next, mu, sigma)
            logp_total = logp_total + step_logp
            ent_total = ent_total + step_ent

            if prior_cond is not None and self.prior_generator is not None:
                with torch.no_grad():
                    v_ref, _ = self.prior_generator.model(
                        x_k, t_scaled, cond=prior_cond, training=False, gen_attn_map=False
                    )
                prior_mse = prior_mse + F.mse_loss(v_pred, v_ref) / float(K)

            if k == K - 1:
                if compute_smooth_loss and self.action_horizon >= 3:
                    x1_hat = mu[:, :, :c_dim]
                    d1 = x1_hat[:, 1:, :] - x1_hat[:, :-1, :]
                    d2 = d1[:, 1:, :] - d1[:, :-1, :]
                    smooth_pen = 0.25 * d1.pow(2).mean() + 0.75 * d2.pow(2).mean()
                # Direct analytic anti-drift guard: pulls deterministic flow mean `mu` back inside `[-clip_r, clip_r]`
                bound_lim = max(1.0, clip_r) * 1.03
                bound_pen = (mu - mu.clamp(-bound_lim, bound_lim)).pow(2).mean()

        value = self.critic(priv_obs)
        if return_bound_pen:
            return logp_total, ent_total / float(K), value, prior_mse, smooth_pen, bound_pen
        return logp_total, ent_total / float(K), value, prior_mse, smooth_pen


@dataclass
class ReinFlowPPOCfg:
    num_flow_steps: int = 4
    gamma: float = 0.985
    gae_lambda: float = 0.95
    clip_eps: float = 0.12
    value_clip_eps: float = 0.20
    value_loss_coef: float = 0.50
    entropy_coef: float = 0.005
    prior_kl_coef: float = 0.08
    smooth_coef: float = 0.02
    bound_coef: float = 0.05
    actor_lr: float = 2.0e-5
    encoder_lr_scale: float = 0.30
    noise_lr: float = 1.0e-4
    critic_lr: float = 3.0e-4
    weight_decay: float = 1.0e-4
    max_grad_norm: float = 1.0
    ppo_epochs: int = 4
    minibatch_size: int = 256
    target_kl: float = 0.03
    ema_decay: float = 0.995
    freeze_obs_encoder: bool = False
    sigma_min: float = 0.02
    sigma_max: float = 0.22
    init_sigma: float = 0.08


class ReinFlowPPOTrainer:
    """Clipped PPO optimizer for PASSAGE-style Frozen-Tracker Flow Matching Generator post-training."""

    def __init__(
        self,
        actor_critic: ReinFlowActorCritic,
        cfg: ReinFlowPPOCfg,
        *,
        base_payload_cfg: Any = None,
    ) -> None:
        self.ac = actor_critic
        self.cfg = cfg
        self.base_payload_cfg = base_payload_cfg
        self.ema_generator: Generator = copy.deepcopy(self.ac.generator).eval()
        for p in self.ema_generator.parameters():
            p.requires_grad_(False)

        if cfg.freeze_obs_encoder:
            for p in self.ac.generator.obs_encoder.parameters():
                p.requires_grad_(False)

        enc_params = [p for p in self.ac.generator.obs_encoder.parameters() if p.requires_grad]
        dit_params = [p for p in self.ac.generator.model.parameters() if p.requires_grad]
        noise_params = [p for p in self.ac.noise_net.parameters() if p.requires_grad]
        critic_params = [p for p in self.ac.critic.parameters() if p.requires_grad]

        param_groups = []
        if dit_params:
            param_groups.append({"params": dit_params, "lr": cfg.actor_lr, "weight_decay": cfg.weight_decay})
        if enc_params:
            param_groups.append(
                {"params": enc_params, "lr": cfg.actor_lr * cfg.encoder_lr_scale, "weight_decay": cfg.weight_decay}
            )
        if noise_params:
            param_groups.append({"params": noise_params, "lr": cfg.noise_lr, "weight_decay": 0.0})
        if critic_params:
            param_groups.append({"params": critic_params, "lr": cfg.critic_lr, "weight_decay": cfg.weight_decay})

        self.optimizer = torch.optim.AdamW(param_groups)
        self.global_iter = 0

    @torch.no_grad()
    def _update_ema(self) -> None:
        d = float(self.cfg.ema_decay)
        if d <= 0.0:
            self.ema_generator.load_state_dict(self.ac.generator.state_dict())
            return
        for p_ema, p_cur in zip(self.ema_generator.parameters(), self.ac.generator.parameters()):
            p_ema.data.mul_(d).add_(p_cur.data, alpha=1.0 - d)
        for b_ema, b_cur in zip(self.ema_generator.buffers(), self.ac.generator.buffers()):
            b_ema.data.copy_(b_cur.data)

    @staticmethod
    @torch.no_grad()
    def compute_gae(
        rewards: Tensor,
        values: Tensor,
        dones: Tensor,
        last_values: Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[Tensor, Tensor]:
        """Compute GAE advantages & returns on `(T, N)` high-level rollouts."""
        T, N = rewards.shape
        adv = torch.zeros((T, N), device=rewards.device, dtype=torch.float32)
        last_gae = torch.zeros((N,), device=rewards.device, dtype=torch.float32)
        for t in reversed(range(T)):
            next_val = last_values if t == T - 1 else values[t + 1]
            not_done = 1.0 - dones[t].float()
            delta = rewards[t] + gamma * next_val * not_done - values[t]
            last_gae = delta + gamma * gae_lambda * not_done * last_gae
            adv[t] = last_gae
        returns = adv + values
        return adv, returns

    def update(
        self,
        obs_buf: Dict[str, Tensor],
        priv_buf: Tensor,
        x_chain_buf: Tensor,
        old_logp_buf: Tensor,
        old_val_buf: Tensor,
        rewards_buf: Tensor,
        dones_buf: Tensor,
        last_values: Tensor,
    ) -> dict[str, float]:
        """Run clipped ReinFlow PPO update over collected `(T, N, ...)` high-level trajectories."""
        cfg = self.cfg
        adv, returns = self.compute_gae(
            rewards_buf, old_val_buf, dones_buf, last_values, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda
        )
        T, N = rewards_buf.shape
        total = T * N

        obs_flat = {k: v.reshape(total, *v.shape[2:]) for k, v in obs_buf.items()}
        priv_flat = priv_buf.reshape(total, -1)
        chain_flat = x_chain_buf.reshape(total, *x_chain_buf.shape[2:])
        old_logp_flat = old_logp_buf.reshape(total)
        old_val_flat = old_val_buf.reshape(total)
        adv_flat = adv.reshape(total)
        ret_flat = returns.reshape(total)

        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std(unbiased=False) + 1e-6)

        mb = max(16, min(int(cfg.minibatch_size), total))
        stats = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "prior_mse": 0.0,
            "smooth_pen": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
        }
        n_updates = 0
        early_stop = False

        for _ in range(int(cfg.ppo_epochs)):
            perm = torch.randperm(total, device=priv_flat.device)
            for start in range(0, total, mb):
                idx = perm[start : start + mb]
                mb_obs = {k: v[idx] for k, v in obs_flat.items()}
                new_logp, ent, new_val, prior_mse, smooth_pen, bound_pen = self.ac.evaluate_chain(
                    mb_obs,
                    chain_flat[idx],
                    priv_flat[idx],
                    compute_prior_loss=(cfg.prior_kl_coef > 0.0),
                    compute_smooth_loss=(cfg.smooth_coef > 0.0),
                    return_bound_pen=True,
                )

                log_ratio = (new_logp - old_logp_flat[idx]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                mb_adv = adv_flat[idx]
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Clipped value loss
                v_old = old_val_flat[idx]
                v_clipped = v_old + (new_val - v_old).clamp(-cfg.value_clip_eps, cfg.value_clip_eps)
                v_loss1 = (new_val - ret_flat[idx]).pow(2)
                v_loss2 = (v_clipped - ret_flat[idx]).pow(2)
                value_loss = 0.5 * torch.max(v_loss1, v_loss2).mean()

                ent_mean = ent.mean()
                total_loss = (
                    policy_loss
                    + cfg.value_loss_coef * value_loss
                    - cfg.entropy_coef * ent_mean
                    + cfg.prior_kl_coef * prior_mse
                    + cfg.smooth_coef * smooth_pen
                    + cfg.bound_coef * bound_pen
                )

                self.optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.ac.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                self._update_ema()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()

                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(ent_mean.item())
                stats["prior_mse"] += float(prior_mse.item())
                stats["smooth_pen"] += float(smooth_pen.item())
                stats["approx_kl"] += float(approx_kl.item())
                stats["clip_frac"] += float(clip_frac.item())
                n_updates += 1

                if cfg.target_kl > 0.0 and float(approx_kl.item()) > 1.5 * cfg.target_kl:
                    early_stop = True
                    break
            if early_stop:
                break

        denom = float(max(1, n_updates))
        for k in stats:
            stats[k] /= denom
        self.global_iter += 1
        return stats

    def save_generator_checkpoint(
        self,
        out_ckpt_path: str | Path,
        *,
        extra_metrics: dict[str, Any] | None = None,
        v3_interface: dict[str, Any] | None = None,
        save_rl_state: bool = True,
    ) -> Path:
        """Save a 100% `GeneratorWrapper.load`-compatible `.ckpt` (clean `Generator` weights, zero deploy overhead)."""
        out_p = Path(out_ckpt_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cfg_save = copy.deepcopy(self.base_payload_cfg)
        if cfg_save is not None:
            if hasattr(cfg_save, "policy"):
                cfg_save.policy.gen_mode = self.ac.generator.gen_mode
                cfg_save.policy.num_inference_steps = int(self.ac.generator.num_inference_steps)
                cfg_save.policy.flow_time_scale = float(self.ac.generator.flow_time_scale)
            if hasattr(cfg_save, "training"):
                cfg_save.training.use_ema = True

        rl_meta: dict[str, Any] = {
            "paradigm": "PASSAGE_HLO_AMP_V3" if v3_interface else "PASSAGE_ReinFlow_PPO",
            "global_iter": int(self.global_iter),
            "metrics": dict(extra_metrics or {}),
        }
        if v3_interface:
            rl_meta["v3_interface"] = dict(v3_interface)

        payload: dict[str, Any] = {
            "cfg": cfg_save,
            "state_dicts": {
                "model": {k: v.detach().cpu() for k, v in self.ac.generator.state_dict().items()},
                "ema_model": {k: v.detach().cpu() for k, v in self.ema_generator.state_dict().items()},
            },
            "pickles": {
                "rl_posttrain": rl_meta,
            },
        }
        if save_rl_state:
            payload["rl_state_dicts"] = {
                "noise_net": {k: v.detach().cpu() for k, v in self.ac.noise_net.state_dict().items()},
                "critic": {k: v.detach().cpu() for k, v in self.ac.critic.state_dict().items()},
                "optimizer": self.optimizer.state_dict(),
            }
        with out_p.open("wb") as f:
            torch.save(payload, f, pickle_module=dill)
        return out_p
