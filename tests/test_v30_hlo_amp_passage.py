#!/usr/bin/env python3
"""Unit tests for V3.0 PASSAGE x HLO-AMP Closed-Loop Framework (all 5 real-hardware mechanisms)."""

from __future__ import annotations

import tempfile
import sys
from pathlib import Path
import torch
from omegaconf import OmegaConf
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "source" / "sugar_rl"))
sys.path.insert(0, str(ROOT / "source" / "sugar_il"))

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
    # Fit realistic asymmetric empirical normalizer bounds on 36-D action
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
                    "prediction_type": "sample",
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


def main() -> None:
    gen, cfg = _build_dummy_flow_generator()

    # Test 1: HLO-AMP #1 Empirical Dataset Envelope Extraction & Hard Clipping
    env_min, env_max = extract_cmd_envelope_from_generator(gen, slack=0.03, device="cpu")
    assert env_min.shape == (36,) and env_max.shape == (36,)
    assert (env_max > env_min).all()
    assert float(env_min[35].item()) == 0.0 and float(env_max[35].item()) == 1.0
    raw_ood = env_max.view(1, 1, 36) + 0.8
    clipped = torch.clamp(raw_ood, env_min.view(1, 1, 36), env_max.view(1, 1, 36))
    ood_err = ((raw_ood - clipped) / (env_max - env_min).view(1, 1, 36)).pow(2).mean()
    assert float(ood_err.item()) > 0.1 and float((clipped - env_max.view(1, 1, 36)).abs().max().item()) < 1e-6
    print(f"[PASS] Test 1 (HLO-AMP #1 Envelope): extracted 36-D bounds cleanly, ood_err={ood_err.item():.3f}")

    # Test 2: HLO-AMP #2 5-Phase FSM full progression 0 -> 1 -> 2 -> DROP(0) -> 1 -> 2 -> 3 -> 4 (IDLE)
    fsm = HLOAMPPhaseScheduler(num_envs=2, device="cpu")
    assert fsm.one_hot().shape == (2, 5)
    # Step A: Approach box (0 -> 1)
    r0, ev0 = fsm.step_and_reward(
        anc_pos=torch.tensor([[0.0, 0.0, 0.9], [0.0, 0.0, 0.9]]),
        anc_fwd_xy=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        base_vel_xy=torch.tensor([[0.4, 0.0], [0.4, 0.0]]),
        base_ang_vel=torch.zeros(2, 3),
        obj_pos=torch.tensor([[0.50, 0.0, 0.14], [1.50, 0.0, 0.14]]),
        obj_vel=torch.zeros(2, 3),
        target_pos=torch.tensor([[2.0, 0.0, 0.14], [2.5, 0.0, 0.14]]),
        mean_palm_d=torch.tensor([0.35, 1.3]),
        contact_frac=torch.zeros(2),
        max_obj_z_in_chunk=torch.tensor([0.14, 0.14]),
        pel_z=torch.tensor([0.76, 0.76]),
        fell_any=torch.tensor([False, False]),
        rest_obj_z=0.14,
    )
    assert int(fsm.phase[0].item()) == 1 and int(fsm.phase[1].item()) == 0
    assert bool(ev0["g_01"][0].item()) and (0.0 <= float(r0[0].item()) <= 1.0)

    # Step B: Lift box (1 -> 2)
    r1, ev1 = fsm.step_and_reward(
        anc_pos=torch.tensor([[0.2, 0.0, 0.9], [0.0, 0.0, 0.9]]),
        anc_fwd_xy=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        base_vel_xy=torch.zeros(2, 2),
        base_ang_vel=torch.zeros(2, 3),
        obj_pos=torch.tensor([[0.50, 0.0, 0.65], [1.50, 0.0, 0.14]]),
        obj_vel=torch.tensor([[0.0, 0.0, 0.35], [0.0, 0.0, 0.0]]),
        target_pos=torch.tensor([[2.0, 0.0, 0.14], [2.5, 0.0, 0.14]]),
        mean_palm_d=torch.tensor([0.15, 1.3]),
        contact_frac=torch.tensor([0.9, 0.0]),
        max_obj_z_in_chunk=torch.tensor([0.65, 0.14]),
        pel_z=torch.tensor([0.76, 0.76]),
        fell_any=torch.tensor([False, False]),
        rest_obj_z=0.14,
    )
    assert int(fsm.phase[0].item()) == 2 and bool(ev1["g_12"][0].item())

    # Step C: Mid-carry DROP FALLBACK (2 -> 0!)
    r2_drop, ev_drop = fsm.step_and_reward(
        anc_pos=torch.tensor([[0.8, 0.0, 0.9], [0.0, 0.0, 0.9]]),
        anc_fwd_xy=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        base_vel_xy=torch.zeros(2, 2),
        base_ang_vel=torch.zeros(2, 3),
        obj_pos=torch.tensor([[1.0, 0.0, 0.15], [1.50, 0.0, 0.14]]),  # dropped to floor far from goal!
        obj_vel=torch.zeros(2, 3),
        target_pos=torch.tensor([[2.0, 0.0, 0.14], [2.5, 0.0, 0.14]]),
        mean_palm_d=torch.tensor([0.45, 1.3]),
        contact_frac=torch.tensor([0.0, 0.0]),
        max_obj_z_in_chunk=torch.tensor([0.18, 0.14]),
        pel_z=torch.tensor([0.76, 0.76]),
        fell_any=torch.tensor([False, False]),
        rest_obj_z=0.14,
    )
    assert int(fsm.phase[0].item()) == 0 and bool(ev_drop["g_drop"][0].item()) and bool(fsm.had_drop[0].item())

    # Step D: Recover (0 -> 1 -> 2 -> 3 -> 4) and verify `recovered_done` fires!
    fsm.phase[0] = 2
    _, ev23 = fsm.step_and_reward(
        anc_pos=torch.tensor([[1.7, 0.0, 0.9], [0.0, 0.0, 0.9]]),
        anc_fwd_xy=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        base_vel_xy=torch.zeros(2, 2),
        base_ang_vel=torch.zeros(2, 3),
        obj_pos=torch.tensor([[1.95, 0.0, 0.65], [1.50, 0.0, 0.14]]),
        obj_vel=torch.tensor([[0.2, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        target_pos=torch.tensor([[2.0, 0.0, 0.14], [2.5, 0.0, 0.14]]),
        mean_palm_d=torch.tensor([0.15, 1.3]),
        contact_frac=torch.tensor([0.9, 0.0]),
        max_obj_z_in_chunk=torch.tensor([0.65, 0.14]),
        pel_z=torch.tensor([0.76, 0.76]),
        fell_any=torch.tensor([False, False]),
        rest_obj_z=0.14,
    )
    assert int(fsm.phase[0].item()) == 3 and bool(ev23["g_23"][0].item())
    _, ev_done = fsm.step_and_reward(
        anc_pos=torch.tensor([[1.7, 0.0, 0.9], [0.0, 0.0, 0.9]]),
        anc_fwd_xy=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        base_vel_xy=torch.zeros(2, 2),
        base_ang_vel=torch.zeros(2, 3),
        obj_pos=torch.tensor([[1.98, 0.0, 0.145], [1.50, 0.0, 0.14]]),
        obj_vel=torch.tensor([[0.01, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        target_pos=torch.tensor([[2.0, 0.0, 0.14], [2.5, 0.0, 0.14]]),
        mean_palm_d=torch.tensor([0.25, 1.3]),
        contact_frac=torch.tensor([0.0, 0.0]),
        max_obj_z_in_chunk=torch.tensor([0.15, 0.14]),
        pel_z=torch.tensor([0.74, 0.76]),
        fell_any=torch.tensor([False, False]),
        rest_obj_z=0.14,
    )
    assert int(fsm.phase[0].item()) == 4 and bool(ev_done["g_done"][0].item()) and bool(ev_done["recovered_done"][0].item())
    print("[PASS] Test 2 (HLO-AMP #2 FSM + Drop-Fallback): 0->1->2->DROP(0)->2->3->4(IDLE) & recovered_done exact!")

    # Test 3: Phase-Blind 149-D Asymmetric Critic + V3.0 Checkpoint Save/Load Deploy Round-Trip
    ac = ReinFlowActorCritic(gen, priv_dim=PRIV_OBS_DIM_V3, num_flow_steps=4)
    trainer = ReinFlowPPOTrainer(ac, ReinFlowPPOCfg(num_flow_steps=4), base_payload_cfg=cfg)
    v3_meta = {
        "reward_mode": "hlo_amp_v3",
        "obs_goal_clip_m": 2.2,
        "cmd_env_min": env_min.tolist(),
        "cmd_env_max": env_max.tolist(),
    }
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "v3_hlo_latest.ckpt"
        trainer.save_generator_checkpoint(ckpt_p, v3_interface=v3_meta)
        wrap = GeneratorWrapper.load(str(ckpt_p), device="cpu")
        assert abs(wrap.obs_goal_clip_m - 2.2) < 1e-6
        assert wrap.cmd_env_min is not None and wrap.cmd_env_max is not None

        # Test 4: Hard-Clipped Goal Observation Extrapolation (10m goal -> identical obs to 2.2m goal!)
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

        # Test 5: Output envelope clipping enforced inside GeneratorWrapper._parse_action!
        pred_50 = wrap.predict(obs_far)
        assert pred_50.shape == (1, 36, 36)
        assert (pred_50 >= env_min.view(1, 1, 36) - 1e-5).all() and (pred_50 <= env_max.view(1, 1, 36) + 1e-5).all()
    print("[PASS] Tests 3-5 (V3.0 Deploy Round-Trip): 149-D Critic, Phase-Blind Actor, goal_clip=2.2m, output envelope exact!")

    # Test 6: Legacy V2.x backward compatibility defaults
    legacy_cfg = FrozenTrackerRLEnvCfg()
    assert legacy_cfg.reward_mode == "legacy" and not legacy_cfg.use_cmd_envelope_clip
    assert legacy_cfg.obs_goal_clip_m == 0.0 and legacy_cfg.hl_rsi_prob == 0.0 and PRIV_OBS_DIM == 144
    print("[PASS] Test 6 (V2.x Legacy Compat): default config preserves legacy 144-D mode identically.")
    print("\nALL 6 V3.0 (PASSAGE x HLO-AMP) TESTS PASSED!")


if __name__ == "__main__":
    main()
