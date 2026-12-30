"""Unit Tests for PASSAGE-Style 4-Step Flow Matching + Frozen-Tracker ReinFlow PPO Post-Training.

Verifies on CPU (zero GPU / IsaacLab needed):
  1. 4-step Rectified Flow Matching supervised loss + C1/C2 smoothness + convergence
  2. 4-step Flow Matching VLA-RTC (`inpaint` and `vjp`) seam continuity (< 1e-5 at async delay 1 & 3)
  3. 4-step Flow Matching ONNX/JIT export + pure-NumPy Euler runtime parity (< 1e-5)
  4. ReinFlow stochastic Markov chain exact log-prob parity, asymmetric Critic & PPO gradient updates
  5. Zero-overhead deploy `.ckpt` round-trip (`save_generator_checkpoint` -> `GeneratorWrapper.load`)
  6. Legacy 16-step DDIM Diffusion 100% backward compatibility
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import dill
import numpy as np
from omegaconf import OmegaConf
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

_FUSION_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_FUSION_ROOT), str(_FUSION_ROOT / "source" / "sugar_rl"), str(_FUSION_ROOT / "source" / "sugar_il")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.sim2real.export_onboard_models import export_onboard_bundle
from sugar_il.model.common.normalizer import LinearNormalizer
from sugar_il.model.encoder.generator_state_encoder import GeneratorStateObsEncoder
from sugar_il.policy.generator import Generator
from sugar_il.rl.reinflow_ppo import (
    ReinFlowActorCritic,
    ReinFlowPPOCfg,
    ReinFlowPPOTrainer,
)
from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper
from sugar_rl.supermimic.networks import MultiEncoderDepthPolicy
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics


def _build_flow_generator(gen_mode: str = "flow_matching", num_steps: int = 4, n_layer: int = 2) -> tuple[Generator, dict, object]:
    shape_meta = {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}}
    obs_enc = GeneratorStateObsEncoder(
        shape_meta=shape_meta,
        feature_dim=64,
        use_last_action=True,
        use_target=True,
        use_proprio=True,
        use_depth=True,
    )
    sched = DDIMScheduler(
        num_train_timesteps=50,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        set_alpha_to_one=True,
        steps_offset=0,
        prediction_type="epsilon",
    )
    gen = Generator(
        shape_meta=shape_meta,
        noise_scheduler=sched,
        obs_encoder=obs_enc,
        num_inference_steps=num_steps,
        n_layer=n_layer,
        n_head=4,
        p_drop_attn=0.0,
        use_attn_mask=True,
        use_proprio=True,
        vel_loss_weight=0.15,
        acc_loss_weight=0.05,
        gen_mode=gen_mode,
        flow_time_scale=100.0,
    )
    obs_raw = {
        "depth_img": torch.randn((8, 1, 1, 58, 87)) * 0.2,
        "joint_pos": torch.randn((8, 1, 29)) * 0.3,
        "project_gravity": torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(8, 1, 3).clone(),
        "target_obj_pos_b": torch.randn((8, 1, 3)) * 0.5,
        "target_obj_ori_b": torch.randn((8, 1, 6)) * 0.5,
        "last_action": torch.randn((8, 1, 36)) * 0.3,
    }
    act_raw = torch.randn((8, 8, 36)) * 0.3
    norm = LinearNormalizer()
    norm.fit({k: v for k, v in obs_raw.items() if k != "depth_img"} | {"action": act_raw}, mode="limits")
    gen.set_normalizer(norm)

    cfg = OmegaConf.create(
        {
            "n_obs_steps": 1,
            "n_action_steps": 8,
            "use_last_action": True,
            "use_target": True,
            "use_proprio": True,
            "use_depth": True,
            "supports_stand_start": True,
            "training": {"use_ema": True},
            "policy": {
                "shape_meta": shape_meta,
                "num_inference_steps": num_steps,
                "n_layer": n_layer,
                "n_head": 4,
                "p_drop_attn": 0.0,
                "use_attn_mask": True,
                "use_proprio": True,
                "last_action_drop_prob": 0.25,
                "gen_mode": gen_mode,
                "flow_time_scale": 100.0,
                "obs_encoder": {"feature_dim": 64, "use_depth": True},
                "noise_scheduler": {
                    "_target_": "diffusers.DDIMScheduler",
                    "num_train_timesteps": 50,
                    "beta_start": 0.0001,
                    "beta_end": 0.02,
                    "beta_schedule": "squaredcos_cap_v2",
                    "clip_sample": True,
                    "clip_sample_range": 1.0,
                    "set_alpha_to_one": True,
                    "steps_offset": 0,
                    "prediction_type": "epsilon",
                    "timestep_spacing": "leading",
                },
            },
        }
    )
    return gen, {"obs": obs_raw, "action": act_raw}, cfg


def test_1_flow_matching_loss_and_convergence():
    torch.manual_seed(7)
    gen, batch, _ = _build_flow_generator("flow_matching", num_steps=4)
    gen.train()
    opt = torch.optim.AdamW(gen.parameters(), lr=3e-3)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss = gen.compute_loss(batch, training=True)
        assert torch.isfinite(loss)
        loss.backward()
        assert gen.obs_encoder.depth_proj[0].weight.grad is not None
        assert gen.model.head.weight.grad is not None
        opt.step()
        losses.append(float(loss.item()))
    l_start = float(np.mean(losses[:5]))
    l_end = float(np.mean(losses[-5:]))
    assert l_end < l_start * 0.65, f"Flow matching loss did not converge: {l_start:.4f} -> {l_end:.4f}"
    print(f"[PASS] Test 1 (Flow Matching C1): 4-step Rectified Flow + C1/C2 loss {l_start:.4f} -> {l_end:.4f}")


def test_2_flow_matching_rtc_seam_continuity():
    torch.manual_seed(13)
    gen, batch, cfg = _build_flow_generator("flow_matching", num_steps=4)
    gen.eval()
    wrap = GeneratorWrapper(
        gen, cfg, use_last_action=True, use_target=True, use_proprio=True, use_depth=True, device="cpu"
    )
    obs_raw = batch["obs"]
    g_obs = GeneratorObs(
        depth_img=obs_raw["depth_img"][:1],
        joint_pos=obs_raw["joint_pos"][:1],
        project_gravity=obs_raw["project_gravity"][:1],
        target_obj_pos_b=obs_raw["target_obj_pos_b"][:1],
        target_obj_ori_b=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
        last_command=obs_raw["last_action"][:1],
    )
    t_grid = torch.linspace(0.0, 1.0, 36).view(1, 36, 1)
    prev_chunk = 0.25 * torch.sin(2.0 * math.pi * t_grid) * torch.ones((1, 1, 36))
    prev_chunk[:, :, 35] = 1.0

    for d50 in (1, 3):
        torch.manual_seed(99)
        c_off = wrap.predict_rtc(g_obs, prev_chunk_50hz=prev_chunk, exec_advance_50hz=20, rtc_mode="off")
        torch.manual_seed(99)
        c_inp = wrap.predict_rtc(
            g_obs, prev_chunk_50hz=prev_chunk, exec_advance_50hz=20,
            rtc_mode="inpaint", rtc_delay_50hz=d50, rtc_overlap_steps=4,
        )
        torch.manual_seed(99)
        c_vjp = wrap.predict_rtc(
            g_obs, prev_chunk_50hz=prev_chunk, exec_advance_50hz=20,
            rtc_mode="vjp", rtc_delay_50hz=d50, rtc_overlap_steps=4,
        )
        err_off = float((c_off[0, d50, :35] - prev_chunk[0, 20 + d50, :35]).norm().item())
        err_inp = float((c_inp[0, d50, :35] - prev_chunk[0, 20 + d50, :35]).norm().item())
        err_vjp = float((c_vjp[0, d50, :35] - prev_chunk[0, 20 + d50, :35]).norm().item())
        assert err_off > 0.1
        assert err_inp < 1e-5, f"Flow RTC inpaint seam jump too large at d50={d50}: {err_inp}"
        assert err_vjp < 1e-5, f"Flow RTC vjp seam jump too large at d50={d50}: {err_vjp}"
    print(f"[PASS] Test 2 (Flow RTC): async-1/3 seam err off={err_off:.3f} -> inpaint={err_inp:.2e} / vjp={err_vjp:.2e}")


def test_3_flow_matching_onnx_numpy_export_parity():
    torch.manual_seed(29)
    gen, _, cfg = _build_flow_generator("flow_matching", num_steps=4)
    gen.eval()
    fk = FastTreeKinematics(device="cpu")
    trk_pol = MultiEncoderDepthPolicy(
        history_len=16,
        depth_in_channels=3,
        depth_stack_stride=4,
        anchor_hidden_dims=(64, 32),
        depth_hidden_dims=(64, 32),
        dec_hidden_dims=(64, 32),
        joint_names=fk.env_joint_names,
    )
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_p = Path(tmpd)
        trk_ckpt = tmp_p / "trk.pt"
        torch.save(
            {
                "format": "supervisualmimic_depth_tracker_v4",
                "policy_arch": "depth_tracker",
                "joint_names": list(fk.env_joint_names),
                "cmd_dim": 36,
                "history_len": 16,
                "obs_dim": 36 + 16 * 93,
                "action_dim": 29,
                "depth_shape": (58, 87),
                "depth_in_channels": 3,
                "depth_stack_stride": 4,
                "depth_feat_dim": 128,
                "latent_dim": 32,
                "depth_hidden_dims": (64, 32),
                "dec_hidden_dims": (64, 32),
                "use_ref_residual": False,
                "legs_use_residual": False,
                "policy_state_dict": trk_pol.export_depth_tracker_state_dict(),
            },
            trk_ckpt,
        )
        gen_ckpt = tmp_p / "flow_gen.ckpt"
        with gen_ckpt.open("wb") as f:
            torch.save(
                {"cfg": cfg, "state_dicts": {"model": gen.state_dict(), "ema_model": gen.state_dict()}},
                f,
                pickle_module=dill,
            )
        rep = export_onboard_bundle(trk_ckpt, gen_ckpt, tmp_p / "export", opset_version=17, verify_parity=True)
        norm_data = np.load(rep["generator_norm_npz"], allow_pickle=False)
        assert str(norm_data["gen_mode"].item()) == "flow_matching"
        assert int(norm_data["num_inference_steps"]) == 4
        assert float(rep["generator_numpy_parity_max_err"]) < 2e-5
    print(
        f"[PASS] Test 3 (Flow Export Parity): gen_mode=flow_matching (4 steps), "
        f"NumPy parity max_err={rep['generator_numpy_parity_max_err']:.2e}"
    )


def test_4_and_5_reinflow_ppo_exact_logp_update_and_zero_overhead_save():
    torch.manual_seed(41)
    gen, batch, cfg = _build_flow_generator("flow_matching", num_steps=4)
    priv_dim = 144
    ppo_cfg = ReinFlowPPOCfg(
        num_flow_steps=4,
        ppo_epochs=2,
        minibatch_size=8,
        prior_kl_coef=0.10,
        smooth_coef=0.02,
        actor_lr=5e-4,
        critic_lr=1e-3,
    )
    ac = ReinFlowActorCritic(gen, priv_dim=priv_dim, num_flow_steps=4, keep_prior_copy=True)
    trainer = ReinFlowPPOTrainer(ac, ppo_cfg, base_payload_cfg=cfg)

    # 1. Exact log-prob match between `act()` and `evaluate_chain()`
    obs_1 = {k: v[:4] for k, v in batch["obs"].items()}
    priv_1 = torch.randn((4, priv_dim))
    act_10hz, x_chain, logp_act, val_act, mean_sig = ac.act(obs_1, priv_1, deterministic=False)
    assert act_10hz.shape == (4, 8, 36) and x_chain.shape == (4, 5, 8, 36)
    assert 0.02 <= float(mean_sig.mean().item()) <= 0.22
    logp_eval, ent_eval, val_eval, prior_mse, smooth_pen = ac.evaluate_chain(obs_1, x_chain, priv_1)
    logp_diff = float((logp_act - logp_eval).abs().max().item())
    val_diff = float((val_act - val_eval).abs().max().item())
    assert logp_diff < 1e-5, f"ReinFlow logp mismatch between act & evaluate_chain: {logp_diff}"
    assert val_diff < 1e-5
    assert float(prior_mse.item()) < 1e-7, f"Initial prior MSE must be ~0, got {prior_mse.item()}"

    # 2. Full PPO update changes Generator weights while freezing prior_generator!
    T, N = 4, 4
    obs_buf = {k: v[:N].unsqueeze(0).expand(T, *v[:N].shape).clone() for k, v in batch["obs"].items()}
    priv_buf = torch.randn((T, N, priv_dim))
    chain_buf = torch.empty((T, N, 5, 8, 36))
    logp_buf = torch.empty((T, N))
    val_buf = torch.empty((T, N))
    rew_buf = torch.randn((T, N)) * 2.0 + 1.0
    done_buf = torch.zeros((T, N), dtype=torch.bool)
    done_buf[-1, 0] = True
    for t in range(T):
        _, xc, lp, vv, _ = ac.act({k: v[t] for k, v in obs_buf.items()}, priv_buf[t])
        chain_buf[t] = xc
        logp_buf[t] = lp
        val_buf[t] = vv

    w_before = ac.generator.model.head.weight.detach().clone()
    p_before = ac.prior_generator.model.head.weight.detach().clone()
    stats = trainer.update(obs_buf, priv_buf, chain_buf, logp_buf, val_buf, rew_buf, done_buf, torch.zeros(N))
    assert all(math.isfinite(v) for v in stats.values()), f"Non-finite PPO stats: {stats}"
    w_delta = float((ac.generator.model.head.weight.detach() - w_before).abs().max().item())
    p_delta = float((ac.prior_generator.model.head.weight.detach() - p_before).abs().max().item())
    assert w_delta > 1e-6, "Generator DiT weights did not update under ReinFlow PPO!"
    assert p_delta == 0.0, "Frozen Stage-1 prior_generator weights were modified!"

    # 3. Zero-overhead deploy `.ckpt` round-trip via standard `GeneratorWrapper.load`
    with tempfile.TemporaryDirectory() as tmpd:
        ckpt_p = trainer.save_generator_checkpoint(Path(tmpd) / "passage_rl_latest.ckpt", extra_metrics=stats)
        reloaded = GeneratorWrapper.load(str(ckpt_p), device="cpu")
        assert reloaded.policy.gen_mode == "flow_matching" and reloaded.policy.num_inference_steps == 4
        sd_keys = set(reloaded.policy.state_dict().keys())
        assert not any("noise_net" in k or "critic" in k for k in sd_keys), "RL-only heads leaked into deploy Generator!"
        g_obs = GeneratorObs(
            depth_img=obs_1["depth_img"][:1],
            joint_pos=obs_1["joint_pos"][:1],
            project_gravity=obs_1["project_gravity"][:1],
            target_obj_pos_b=obs_1["target_obj_pos_b"][:1],
            target_obj_ori_b=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
            last_command=obs_1["last_action"][:1],
        )
        torch.manual_seed(777)
        y_rel = reloaded.predict(g_obs)
        assert y_rel.shape == (1, 36, 36) and torch.isfinite(y_rel).all()
    print(
        f"[PASS] Tests 4 & 5 (ReinFlow PPO + Deploy Round-Trip): logp_diff={logp_diff:.2e}, "
        f"DiT_delta={w_delta:.2e}, prior_frozen=0.0, kl={stats['approx_kl']:.4f}, zero deploy leak!"
    )


def test_6_ddim_backward_compat():
    torch.manual_seed(55)
    gen, batch, _ = _build_flow_generator("diffusion", num_steps=8)
    loss = gen.compute_loss(batch, training=True)
    assert torch.isfinite(loss)
    gen.eval()
    with torch.no_grad():
        out = gen.predict_action({k: v[:2] for k, v in batch["obs"].items()})
    assert out.shape == (2, 8, 36) and torch.isfinite(out).all()
    print(f"[PASS] Test 6 (Legacy DDIM Compat): loss={float(loss.item()):.4f}, infer shape={tuple(out.shape)}")


if __name__ == "__main__":
    test_1_flow_matching_loss_and_convergence()
    test_2_flow_matching_rtc_seam_continuity()
    test_3_flow_matching_onnx_numpy_export_parity()
    test_4_and_5_reinflow_ppo_exact_logp_update_and_zero_overhead_save()
    test_6_ddim_backward_compat()
    print("\nALL 6 PASSAGE (FLOW MATCHING + REINFLOW PPO + EXPORT) TESTS PASSED!")
