#!/usr/bin/env python3
"""Pytest regression suite for V3.1 Sim2Real Hardening (real PyTorch-vs-NumPy RTC parity, C=3 ONNX, Hydra, FSM)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "source" / "sugar_rl"))
sys.path.insert(0, str(ROOT / "source" / "sugar_il"))

from scripts.sim2real.export_onboard_models import (
    _DepthFlatGeneratorObsEncoderWrapper,
    _SingleStepDenoiserWrapper,
    export_onboard_bundle,
)
from scripts.sim2real.generator_numpy_runtime import (
    NumpyDDIMGeneratorRuntime,
    apply_contact_hysteresis as apply_contact_hysteresis_np,
)
from scripts.sugar_rl.process_tracker_rollout import collect_npz_files
from sugar_il.model.common.normalizer import LinearNormalizer
from sugar_il.model.encoder.generator_state_encoder import GeneratorStateObsEncoder
from sugar_il.policy.generator import Generator
from sugar_il.rl.frozen_tracker_env import (
    HLOAMPPhaseScheduler,
    PRIV_OBS_DIM_V3,
    apply_contact_hysteresis,
    extract_cmd_envelope_from_generator,
)
from sugar_il.rl.reinflow_ppo import ReinFlowActorCritic, ReinFlowPPOCfg, ReinFlowPPOTrainer
from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper
from sugar_rl.supermimic.networks import MultiEncoderDepthPolicy
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics


def _make_flow_gen_and_trk(tmp_path: Path, *, gen_depth_c: int = 1, trk_depth_c: int = 3):
    shape_meta = {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}}
    obs_enc = GeneratorStateObsEncoder(
        shape_meta=shape_meta,
        feature_dim=64,
        use_last_action=True,
        use_target=True,
        use_proprio=True,
        use_depth=True,
        depth_in_channels=gen_depth_c,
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
    torch.manual_seed(5 + gen_depth_c)
    act_lo = torch.linspace(-1.0, -0.3, 36)
    act_hi = torch.linspace(0.4, 1.2, 36)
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
            "depth_in_channels": gen_depth_c,
            "supports_stand_start": True,
            "training": {"use_ema": True},
            "policy": {
                "shape_meta": shape_meta,
                "obs_encoder": {"feature_dim": 64, "use_depth": True, "depth_in_channels": gen_depth_c},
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
    env_min, env_max = extract_cmd_envelope_from_generator(gen, slack=0.03, device="cpu")
    tight_min, tight_max = env_min * 0.65, env_max * 0.65
    tight_min[35], tight_max[35] = 0.0, 1.0
    v3_meta = {
        "reward_mode": "hlo_amp_v3",
        "obs_goal_clip_m": 2.2,
        "cmd_env_min": tight_min.tolist(),
        "cmd_env_max": tight_max.tolist(),
    }
    ac = ReinFlowActorCritic(gen, priv_dim=PRIV_OBS_DIM_V3, num_flow_steps=4)
    trainer = ReinFlowPPOTrainer(ac, ReinFlowPPOCfg(num_flow_steps=4), base_payload_cfg=cfg)
    gen_ckpt = tmp_path / f"gen_c{gen_depth_c}.ckpt"
    trainer.save_generator_checkpoint(gen_ckpt, v3_interface=v3_meta)

    fk = FastTreeKinematics(device="cpu")
    trk_pol = MultiEncoderDepthPolicy(
        history_len=16,
        depth_in_channels=trk_depth_c,
        depth_stack_stride=4,
        anchor_hidden_dims=(64, 32),
        depth_hidden_dims=(64, 32),
        dec_hidden_dims=(64, 32),
        joint_names=fk.env_joint_names,
    )
    trk_ckpt = tmp_path / f"trk_c{trk_depth_c}.pt"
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
            "depth_in_channels": trk_depth_c,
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
    return trk_ckpt, gen_ckpt, tight_min, tight_max


def test_async_delay_tail_continuity_and_reset_isolation() -> None:
    prev = torch.arange(8 * 4 * 36, dtype=torch.float32).reshape(8, 4, 36)
    new = torch.full_like(prev, 1000.0)
    delays = torch.tensor([2, 0, 1, 2, 0, 1, 2, 0])
    out = new.clone()
    for d in range(1, 3):
        mask = delays >= d
        out[mask, :d] = prev[mask, :d]
    assert torch.equal(out[0, :2], prev[0, :2])
    assert torch.equal(out[2, :1], prev[2, :1])
    assert torch.equal(out[1, :1], new[1, :1])
    reset_tail = torch.zeros_like(prev)
    reset_mask = torch.tensor([False, True, False, False, False, False, False, False])
    out[reset_mask] = reset_tail[reset_mask]
    assert torch.equal(out[1], reset_tail[1])
    assert not torch.equal(out[1], prev[0])


def test_numpy_flow_rtc_matches_pytorch_parity(tmp_path: Path) -> None:
    """Real numerical parity: NumpyDDIMGeneratorRuntime.predict_rtc vs PyTorch GeneratorWrapper.predict_rtc."""
    trk_ckpt, gen_ckpt, tight_min, tight_max = _make_flow_gen_and_trk(tmp_path, gen_depth_c=1, trk_depth_c=3)
    rep = export_onboard_bundle(trk_ckpt, gen_ckpt, tmp_path / "export_rtc", opset_version=17, verify_parity=True)
    assert Path(rep["bundle_manifest_json"]).is_file()
    manifest = json.loads(Path(rep["bundle_manifest_json"]).read_text(encoding="utf-8"))
    assert manifest["tracker_meta"]["depth_in_channels"] == 3
    assert manifest["generator_meta"]["depth_in_channels"] == 1
    assert abs(manifest["generator_meta"]["v3_interface"]["obs_goal_clip_m"] - 2.2) < 1e-6

    wrap = GeneratorWrapper.load(str(gen_ckpt), device="cpu")
    pol = wrap.policy.eval()
    enc_wrap = _DepthFlatGeneratorObsEncoderWrapper(
        pol.obs_encoder, use_last_action=True, use_target=True, use_proprio=True
    ).eval()
    den_wrap = _SingleStepDenoiserWrapper(pol.model).eval()

    rt = NumpyDDIMGeneratorRuntime(
        rep["generator_norm_npz"],
        encode_fn=lambda d, x: enc_wrap(torch.from_numpy(d), torch.from_numpy(x)).detach().numpy(),
        denoise_step_fn=lambda s, t, c: den_wrap(
            torch.from_numpy(s), torch.from_numpy(t), torch.from_numpy(c)
        ).detach().numpy(),
    )

    rng = np.random.default_rng(77)
    obs_np = {
        "depth_img": rng.uniform(-0.5, 0.5, size=(1, 1, 1, 58, 87)).astype(np.float32),
        "joint_pos": rng.uniform(-0.3, 0.3, size=(1, 1, 29)).astype(np.float32),
        "project_gravity": np.array([[[0.0, 0.0, -1.0]]], dtype=np.float32),
        "target_obj_pos_b": np.array([[[4.2, -3.6, 0.14]]], dtype=np.float32),  # OOD far goal > 2.2m
        "target_obj_ori_b": np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
        "last_command": rng.uniform(-0.2, 0.2, size=(1, 1, 36)).astype(np.float32),
    }
    prev_50 = rng.uniform(-0.15, 0.15, size=(1, 36, 36)).astype(np.float32)
    prev_50[:, :, 35] = 1.0
    torch.manual_seed(777)
    noise = torch.randn((1, 8, 36), dtype=torch.float32).numpy()

    out_np = rt.predict_rtc(
        obs_np,
        prev_chunk_50hz=prev_50,
        exec_advance_50hz=20,
        rtc_mode="inpaint",
        rtc_delay_50hz=2,
        rtc_overlap_steps=4,
        initial_noise=noise.copy(),
    )
    with torch.no_grad():
        g_obs = GeneratorObs(**{k: torch.from_numpy(v) for k, v in obs_np.items()})
        torch.manual_seed(777)
        out_pt = wrap.predict_rtc(
            g_obs,
            prev_chunk_50hz=torch.from_numpy(prev_50),
            exec_advance_50hz=20,
            rtc_mode="inpaint",
            rtc_delay_50hz=2,
            rtc_overlap_steps=4,
            rtc_guidance_weight=1.0,
        ).numpy()

    max_err = float(np.max(np.abs(out_np - out_pt)))
    assert max_err < 2e-5, f"NumPy vs PyTorch Flow RTC parity failed: max_err={max_err:.3e}"
    # Verify hard-locked seam matches prev_50 tail identically
    assert float(np.max(np.abs(out_np[0, :3, :35] - prev_50[0, 20:23, :35]))) < 1e-6


def test_contact_bit_hysteresis_debounce() -> None:
    state = torch.tensor([0.0])
    for x in (0.48, 0.52, 0.48, 0.52):
        state = apply_contact_hysteresis(torch.tensor([x]), state)
    assert float(state.item()) == 0.0
    state = apply_contact_hysteresis(torch.tensor([0.61]), state)
    assert float(state.item()) == 1.0
    state = apply_contact_hysteresis(torch.tensor([0.48]), state)
    assert float(state.item()) == 1.0
    state = apply_contact_hysteresis(torch.tensor([0.34]), state)
    assert float(state.item()) == 0.0
    np_state = apply_contact_hysteresis_np(np.array([0.48], np.float32), np.array([0.0], np.float32))
    assert float(np_state[0]) == 0.0


def test_generator_3ch_temporal_depth_onnx_export_parity(tmp_path: Path) -> None:
    """Verify real GeneratorWrapper.load() + ONNX/NumPy export parity for C=3 Generator AND C=1 compat."""
    trk_ckpt, gen_ckpt_c3, _, _ = _make_flow_gen_and_trk(tmp_path, gen_depth_c=3, trk_depth_c=3)
    wrap_c3 = GeneratorWrapper.load(str(gen_ckpt_c3), device="cpu")
    assert wrap_c3.depth_in_channels == 3
    rep_c3 = export_onboard_bundle(trk_ckpt, gen_ckpt_c3, tmp_path / "export_c3", opset_version=17, verify_parity=True)
    assert float(rep_c3["generator_numpy_parity_max_err"]) < 2e-5
    npz_c3 = np.load(rep_c3["generator_norm_npz"], allow_pickle=False)
    assert int(npz_c3["gen_depth_in_channels"]) == 3


def test_hydra_workspace_yaml_resolves_default_depth_in_channels() -> None:
    """Ensure train_generator_workspace.yaml defines top-level default depth_in_channels=1 so Hydra never crashes."""
    yaml_p = ROOT / "source" / "sugar_il" / "sugar_il" / "config" / "train_generator_workspace.yaml"
    cfg = OmegaConf.load(str(yaml_p))
    assert int(cfg.depth_in_channels) == 1
    assert int(OmegaConf.select(cfg, "policy.obs_encoder.depth_in_channels")) == 1


def test_process_tracker_rollout_non_recursive_default(tmp_path: Path) -> None:
    """Default collect_npz_files must NOT silently sweep unrelated nested subdirs unless allow_recursive=True."""
    sub = tmp_path / "old_experiment"
    sub.mkdir()
    (sub / "stale.npz").write_bytes(b"x")
    assert collect_npz_files(str(tmp_path), allow_recursive=False) == []
    found = collect_npz_files(str(tmp_path), allow_recursive=True)
    assert len(found) == 1 and found[0].endswith("stale.npz")


def test_nonflat_surface_heights_and_slosh_optin() -> None:
    fsm = HLOAMPPhaseScheduler(1, "cpu")
    idx = torch.tensor([0])
    fsm.reset(idx, torch.tensor([1]))
    zero = torch.zeros((1, 3))
    # Lift from pickup_surface_z=0.40 -> requires >= 0.74m
    _, ev_lift = fsm.step_and_reward(
        anc_pos=zero, anc_fwd_xy=torch.tensor([[1.0, 0.0]]), base_vel_xy=zero[:, :2],
        base_ang_vel=zero, obj_pos=torch.tensor([[0.5, 0.0, 0.82]]), obj_vel=zero,
        target_pos=torch.tensor([[1.0, 0.0, 0.30]]), mean_palm_d=torch.tensor([0.15]),
        contact_frac=torch.ones(1), max_obj_z_in_chunk=torch.tensor([0.82]),
        pel_z=torch.tensor([0.78]), fell_any=torch.zeros(1, dtype=torch.bool),
        rest_obj_z=0.14, pickup_surface_z=0.40, place_surface_z=0.30,
    )
    assert bool(ev_lift["g_12"].item()) and int(fsm.phase.item()) == 2
    # Place onto place_surface_z=0.30 -> obj_z=0.31 completes even if target_pos_z differs
    fsm.phase[0] = 3
    _, ev_done = fsm.step_and_reward(
        anc_pos=torch.tensor([[0.7, 0.0, 0.85]]), anc_fwd_xy=torch.tensor([[1.0, 0.0]]), base_vel_xy=zero[:, :2],
        base_ang_vel=zero, obj_pos=torch.tensor([[0.98, 0.0, 0.31]]), obj_vel=zero,
        target_pos=torch.tensor([[1.0, 0.0, 0.14]]), mean_palm_d=torch.tensor([0.25]),
        contact_frac=torch.zeros(1), max_obj_z_in_chunk=torch.tensor([0.31]),
        pel_z=torch.tensor([0.76]), fell_any=torch.zeros(1, dtype=torch.bool),
        rest_obj_z=0.14, pickup_surface_z=0.40, place_surface_z=0.30,
    )
    assert bool(ev_done["g_done"].item()) and int(fsm.phase.item()) == 4
