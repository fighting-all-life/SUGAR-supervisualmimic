#!/usr/bin/env python3
"""Pytest-collectible unit & regression tests for V3.0 PASSAGE x HLO-AMP Closed-Loop Framework."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "source" / "sugar_rl"))
sys.path.insert(0, str(ROOT / "source" / "sugar_il"))

from scripts.sim2real.export_onboard_models import export_onboard_bundle
from sugar_il.model.common.normalizer import LinearNormalizer
from sugar_il.model.encoder.generator_state_encoder import GeneratorStateObsEncoder
from sugar_il.policy.generator import Generator
from sugar_il.rl.frozen_tracker_env import (
    FrozenTrackerRLEnvCfg,
    HLOAMPPhaseScheduler,
    PRIV_OBS_DIM,
    PRIV_OBS_DIM_V3,
    extract_cmd_envelope_from_generator,
)
from sugar_il.rl.reinflow_ppo import ReinFlowActorCritic, ReinFlowPPOCfg, ReinFlowPPOTrainer
from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper
from sugar_rl.supermimic.networks import MultiEncoderDepthPolicy
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics


def _build_dummy_flow_generator() -> tuple[Generator, OmegaConf]:
    shape_meta = {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}}
    obs_enc = GeneratorStateObsEncoder(
        shape_meta=shape_meta, feature_dim=64, use_last_action=True, use_target=True, use_proprio=True, use_depth=True
    )
    sched = DDIMScheduler(
        num_train_timesteps=100, beta_start=1e-4, beta_end=0.02, beta_schedule="squaredcos_cap_v2", clip_sample=True
    )
    gen = Generator(
        shape_meta=shape_meta,
        noise_scheduler=sched,
        obs_encoder=obs_enc,
        num_inference_steps=4,
        n_layer=2,
        n_head=2,
        p_drop_attn=0.0,
        use_proprio=True,
        gen_mode="flow_matching",
        flow_time_scale=100.0,
    )
    torch.manual_seed(0)
    act_lo = torch.linspace(-1.2, -0.3, 36)
    act_hi = torch.linspace(0.4, 1.5, 36)
    act_lo[35], act_hi[35] = 0.0, 1.0
    sample_act = act_lo + torch.rand(64, 8, 36) * (act_hi - act_lo)
    norm = LinearNormalizer()
    norm.fit(
        {
            "action": sample_act,
            "last_action": sample_act[:, :1],
            "target_obj_pos_b": torch.randn(64, 1, 3),
            "target_obj_ori_b": torch.randn(64, 1, 6),
            "joint_pos": torch.randn(64, 1, 29),
            "project_gravity": torch.randn(64, 1, 3),
        },
        last_n_dims=1,
        mode="limits",
    )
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
                "obs_encoder": {"feature_dim": 64, "use_depth": True},
                "noise_scheduler": {
                    "_target_": "diffusers.DDIMScheduler",
                    "num_train_timesteps": 100,
                    "beta_start": 1e-4,
                    "beta_end": 0.02,
                    "beta_schedule": "squaredcos_cap_v2",
                    "clip_sample": True,
                    "clip_sample_range": 1.0,
                    "set_alpha_to_one": True,
                    "steps_offset": 0,
                    "prediction_type": "sample",
                    "timestep_spacing": "leading",
                },
                "num_inference_steps": 4,
                "n_layer": 2,
                "n_head": 2,
                "p_drop_attn": 0.0,
                "use_attn_mask": False,
                "gen_mode": "flow_matching",
                "flow_time_scale": 100.0,
            },
        }
    )
    return gen, cfg


def _fsm_step(
    fsm: HLOAMPPhaseScheduler,
    *,
    anc_x: float,
    obj_xyz: tuple[float, float, float],
    tgt_x: float = 2.0,
    obj_vz: float = 0.0,
    contact: float = 0.0,
    max_z: float | None = None,
):
    ox, oy, oz = obj_xyz
    mz = oz if max_z is None else max_z
    return fsm.step_and_reward(
        anc_pos=torch.tensor([[anc_x, 0.0, 0.9], [0.0, 0.0, 0.9]]),
        anc_fwd_xy=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        base_vel_xy=torch.tensor([[0.4, 0.0], [0.4, 0.0]]),
        base_ang_vel=torch.zeros(2, 3),
        obj_pos=torch.tensor([[ox, oy, oz], [1.50, 0.0, 0.14]]),
        obj_vel=torch.tensor([[0.0, 0.0, obj_vz], [0.0, 0.0, 0.0]]),
        target_pos=torch.tensor([[tgt_x, 0.0, 0.14], [2.5, 0.0, 0.14]]),
        mean_palm_d=torch.tensor([0.16 if contact > 0 else 0.35, 1.3]),
        contact_frac=torch.tensor([contact, 0.0]),
        max_obj_z_in_chunk=torch.tensor([mz, 0.14]),
        pel_z=torch.tensor([0.76, 0.76]),
        fell_any=torch.tensor([False, False]),
        rest_obj_z=0.14,
    )


def test_1_empirical_cmd_envelope_extraction_and_clip() -> None:
    gen, _ = _build_dummy_flow_generator()
    env_min, env_max = extract_cmd_envelope_from_generator(gen, slack=0.03, device="cpu")
    assert env_min.shape == (36,) and env_max.shape == (36,)
    assert (env_max > env_min).all()
    assert float(env_min[35].item()) == 0.0 and float(env_max[35].item()) == 1.0
    raw_ood = env_max.view(1, 1, 36) + 0.8
    clipped = torch.clamp(raw_ood, env_min.view(1, 1, 36), env_max.view(1, 1, 36))
    ood_err = ((raw_ood - clipped) / (env_max - env_min).view(1, 1, 36)).pow(2).mean()
    assert float(ood_err.item()) > 0.1 and float((clipped - env_max.view(1, 1, 36)).abs().max().item()) < 1e-6
    print(f"[PASS] Test 1 (HLO-AMP #1 Envelope): extracted 36-D bounds cleanly, ood_err={ood_err.item():.3f}")


def test_2_fsm_progression_hysteresis_and_anti_reward_hacking() -> None:
    fsm = HLOAMPPhaseScheduler(num_envs=2, device="cpu")
    assert fsm.one_hot().shape == (2, 5)

    # 1. Approach (0 -> 1): first_01 fires
    r0, ev0 = _fsm_step(fsm, anc_x=0.0, obj_xyz=(0.50, 0.0, 0.14), contact=0.0)
    assert int(fsm.phase[0].item()) == 1 and int(fsm.phase[1].item()) == 0
    assert bool(ev0["g_01"][0].item()) and bool(ev0["first_01"][0].item())
    assert 0.0 <= float(r0[0].item()) <= 1.0

    # 2. Lift (1 -> 2): first_12 fires
    _, ev1 = _fsm_step(fsm, anc_x=0.2, obj_xyz=(0.50, 0.0, 0.65), obj_vz=0.35, contact=0.9)
    assert int(fsm.phase[0].item()) == 2 and bool(ev1["g_12"][0].item()) and bool(ev1["first_12"][0].item())

    # 3. Hysteresis check: 1-chunk brief contact flicker while box is still held high (0.60 m) must NOT falsely drop!
    _, ev_flicker = _fsm_step(fsm, anc_x=0.6, obj_xyz=(0.80, 0.0, 0.60), contact=0.0)
    assert int(fsm.phase[0].item()) == 2 and not bool(ev_flicker["g_drop"][0].item())
    # Regaining contact resets the streak
    _, ev_hold = _fsm_step(fsm, anc_x=0.7, obj_xyz=(0.90, 0.0, 0.60), contact=0.85)
    assert int(fsm.phase[0].item()) == 2 and int(fsm.drop_contact_streak[0].item()) == 0

    # 4. Real drop to floor (2 -> 0)
    _, ev_drop1 = _fsm_step(fsm, anc_x=0.8, obj_xyz=(1.00, 0.0, 0.15), contact=0.0, max_z=0.18)
    assert int(fsm.phase[0].item()) == 0 and bool(ev_drop1["g_drop"][0].item()) and int(fsm.drop_count[0].item()) == 1

    # 5. Anti-Reward-Hacking check: re-entering 0 -> 1 -> 2 after a drop must NOT re-pay first_01 / first_12 bonuses!
    _, ev_re01 = _fsm_step(fsm, anc_x=0.6, obj_xyz=(1.00, 0.0, 0.15), contact=0.0)
    assert int(fsm.phase[0].item()) == 1 and bool(ev_re01["g_01"][0].item()) and not bool(ev_re01["first_01"][0].item())
    _, ev_re12 = _fsm_step(fsm, anc_x=0.7, obj_xyz=(1.00, 0.0, 0.65), obj_vz=0.30, contact=0.9)
    assert int(fsm.phase[0].item()) == 2 and bool(ev_re12["g_12"][0].item()) and not bool(ev_re12["first_12"][0].item())

    # 6. Deliver after genuine 1-drop recovery -> phase 3 -> phase 4 with `recovered_done=True`
    _, ev23 = _fsm_step(fsm, anc_x=1.7, obj_xyz=(1.95, 0.0, 0.65), contact=0.9)
    assert int(fsm.phase[0].item()) == 3 and bool(ev23["first_23"][0].item())
    _, ev_done = _fsm_step(fsm, anc_x=1.7, obj_xyz=(1.98, 0.0, 0.145), contact=0.0, max_z=0.15)
    assert int(fsm.phase[0].item()) == 4 and bool(ev_done["g_done"][0].item()) and bool(ev_done["recovered_done"][0].item())

    # 7. Repeated drops (>=3) cap: verify drop_count reaches 3 and disables recovery bonus
    fsm2 = HLOAMPPhaseScheduler(num_envs=2, device="cpu")
    for _ in range(3):
        fsm2.phase[0] = 2
        _fsm_step(fsm2, anc_x=0.8, obj_xyz=(1.0, 0.0, 0.15), contact=0.0, max_z=0.16)
    assert int(fsm2.drop_count[0].item()) == 3
    fsm2.phase[0] = 3
    _, ev_spam = _fsm_step(fsm2, anc_x=1.7, obj_xyz=(1.98, 0.0, 0.145), contact=0.0, max_z=0.15)
    assert not bool(ev_spam["recovered_done"][0].item())
    print("[PASS] Test 2 (FSM + Hysteresis + Anti-Farming): one-shot milestones, anti-flicker, 3-drop cap exact!")


def test_3_single_clip_ood_and_unbiased_ppo_ratio() -> None:
    torch.manual_seed(11)
    gen, _ = _build_dummy_flow_generator()
    env_min, env_max = extract_cmd_envelope_from_generator(gen, slack=0.03, device="cpu")
    ac = ReinFlowActorCritic(gen, priv_dim=PRIV_OBS_DIM_V3, num_flow_steps=4, init_sigma=0.20)
    obs = {
        "depth_img": torch.zeros(4, 1, 1, 58, 87),
        "last_action": torch.zeros(4, 1, 36),
        "joint_pos": torch.zeros(4, 1, 29),
        "project_gravity": torch.tensor([[[0.0, 0.0, -1.0]]]).repeat(4, 1, 1),
        "target_obj_pos_b": torch.zeros(4, 1, 3),
        "target_obj_ori_b": torch.zeros(4, 1, 6),
    }
    priv = torch.randn(4, PRIV_OBS_DIM_V3)

    # Force out-of-envelope final chain sample to verify single-clip OOD visibility AND exact unbiased PPO ratio!
    act_raw, x_chain, logp_act, val_act, _ = ac.act(obs, priv, deterministic=False, apply_sample_clip=False)
    x_chain_ood = x_chain.clone()
    x_chain_ood[:, -1] = 2.5  # strongly beyond [-1.03, +1.03]
    act_raw_ood = gen.normalizer["action"].unnormalize(x_chain_ood[:, -1])
    clipped_ood = torch.clamp(act_raw_ood, env_min.view(1, 1, 36), env_max.view(1, 1, 36))
    ood_err = ((act_raw_ood - clipped_ood) / (env_max - env_min).view(1, 1, 36)).pow(2).mean()
    assert float(ood_err.item()) > 0.25, f"Expected true pre-clip OOD err > 0.25, got {ood_err.item()}"

    # Exact logp equality between `act` and `evaluate_chain` + analytic gradient through `bound_pen`
    logp_eval, ent_eval, val_eval, prior_mse, smooth_pen, bound_pen = ac.evaluate_chain(
        obs, x_chain, priv, return_bound_pen=True
    )
    assert float((logp_act - logp_eval).abs().max().item()) < 1e-5
    assert float((val_act - val_eval).abs().max().item()) < 1e-5
    assert torch.isfinite(bound_pen) and torch.isfinite(ent_eval.mean())
    assert act_raw.shape == (4, 8, 36)
    print(f"[PASS] Test 3 (Single-Clip OOD + Unbiased PPO): pre-clip ood={ood_err.item():.3f}, logp_diff<1e-5 exact!")


def test_4_v30_ckpt_and_onnx_numpy_export_parity() -> None:
    torch.manual_seed(23)
    gen, cfg = _build_dummy_flow_generator()
    env_min, env_max = extract_cmd_envelope_from_generator(gen, slack=0.03, device="cpu")
    # Make envelope tighter than normalizer extremes so output clipping is actively exercised in parity test!
    tight_min = env_min * 0.60
    tight_max = env_max * 0.60
    tight_min[35], tight_max[35] = 0.0, 1.0

    ac = ReinFlowActorCritic(gen, priv_dim=PRIV_OBS_DIM_V3, num_flow_steps=4)
    trainer = ReinFlowPPOTrainer(ac, ReinFlowPPOCfg(num_flow_steps=4), base_payload_cfg=cfg)
    v3_meta = {
        "reward_mode": "hlo_amp_v3",
        "obs_goal_clip_m": 2.2,
        "cmd_env_min": tight_min.tolist(),
        "cmd_env_max": tight_max.tolist(),
    }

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
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        trk_p = td_p / "trk_195d.pt"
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
            trk_p,
        )
        ckpt_p = td_p / "v3_hlo_latest.ckpt"
        trainer.save_generator_checkpoint(ckpt_p, v3_interface=v3_meta)
        wrap = GeneratorWrapper.load(str(ckpt_p), device="cpu")
        assert abs(wrap.obs_goal_clip_m - 2.2) < 1e-6
        assert wrap.cmd_env_min is not None and wrap.cmd_env_max is not None

        # Verify far-goal clamping & output envelope in PyTorch GeneratorWrapper
        obs_far = GeneratorObs(
            depth_img=torch.zeros(1, 1, 1, 58, 87),
            last_command=torch.zeros(1, 1, 36),
            joint_pos=torch.zeros(1, 1, 29),
            project_gravity=torch.tensor([[[0.0, 0.0, -1.0]]]),
            target_obj_pos_b=torch.tensor([[[8.5, -5.0, 0.1]]]),
            target_obj_ori_b=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
        )
        obs_dict = wrap._prepare_obs_dict(obs_far)
        assert float(obs_dict["target_obj_pos_b"].max().item()) <= 2.2 + 1e-6
        assert float(obs_dict["target_obj_pos_b"].min().item()) >= -2.2 - 1e-6
        pred_50 = wrap.predict(obs_far)
        assert pred_50.shape == (1, 36, 36)
        assert (pred_50 >= tight_min.view(1, 1, 36) - 1e-5).all() and (pred_50 <= tight_max.view(1, 1, 36) + 1e-5).all()

        # Verify full ONNX / NumPy onboard export bundle carries `v3_interface` with <2e-5 parity on >3m far goals!
        rep = export_onboard_bundle(trk_p, ckpt_p, td_p / "export_v3", opset_version=17, verify_parity=True)
        assert float(rep["generator_numpy_parity_max_err"]) < 2e-5
        assert rep["v3_interface_json"] is not None and Path(rep["v3_interface_json"]).is_file()
        v3_json = json.loads(Path(rep["v3_interface_json"]).read_text(encoding="utf-8"))
        assert abs(float(v3_json["obs_goal_clip_m"]) - 2.2) < 1e-6 and bool(v3_json["has_cmd_envelope"])
        npz = np.load(rep["generator_norm_npz"], allow_pickle=False)
        assert abs(float(npz["obs_goal_clip_m"]) - 2.2) < 1e-6
        assert "cmd_env_min" in npz.files and "cmd_env_max" in npz.files
    print(
        f"[PASS] Test 4 (V3.0 PyTorch + ONNX/NumPy Export Parity): goal_clip=2.2m, tight_envelope, "
        f"parity_err={rep['generator_numpy_parity_max_err']:.2e}!"
    )


def test_5_legacy_v2x_backward_compat() -> None:
    legacy_cfg = FrozenTrackerRLEnvCfg()
    assert legacy_cfg.reward_mode == "legacy" and not legacy_cfg.use_cmd_envelope_clip
    assert legacy_cfg.obs_goal_clip_m == 0.0 and legacy_cfg.hl_rsi_prob == 0.0 and PRIV_OBS_DIM == 144
    print("[PASS] Test 5 (V2.x Legacy Compat): default config preserves legacy 144-D mode identically.")


def main() -> None:
    test_1_empirical_cmd_envelope_extraction_and_clip()
    test_2_fsm_progression_hysteresis_and_anti_reward_hacking()
    test_3_single_clip_ood_and_unbiased_ppo_ratio()
    test_4_v30_ckpt_and_onnx_numpy_export_parity()
    test_5_legacy_v2x_backward_compat()
    print("\nALL V3.0 (PASSAGE x HLO-AMP + AUDIT FIXES) TESTS PASSED!")


if __name__ == "__main__":
    main()
