"""Phase 6 Integration Test: E2E Depth ONNX/NumPy Export + 500Hz MuJoCo Depth Harness + Onboard Loader."""

from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from omegaconf import OmegaConf

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_rl"))
sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_il"))

from scripts.sim2real.deploy_g1_onboard import build_inference_backends  # noqa: E402
from scripts.sim2real.eval_depth_e2e_mujoco import DepthE2EMuJoCoHarness  # noqa: E402
from scripts.sim2real.export_onboard_models import export_onboard_bundle  # noqa: E402
from sugar_il.model.common.normalizer import LinearNormalizer  # noqa: E402
from sugar_il.model.encoder.generator_state_encoder import GeneratorStateObsEncoder  # noqa: E402
from sugar_il.policy.generator import Generator  # noqa: E402
from sugar_rl.supermimic.networks import StandaloneDepthTrackerPolicy  # noqa: E402
from scripts.sim2real.kinematics_np import G1_ISAACLAB_BFS_JOINT_NAMES  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params  # noqa: E402


def _make_dummy_depth_ckpts(tmp: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    j_names = list(G1_ISAACLAB_BFS_JOINT_NAMES)
    ap = build_g1_actuator_params(j_names, device="cpu")
    pol = StandaloneDepthTrackerPolicy(
        cmd_dim=36,
        history_len=10,
        action_dim=29,
        depth_shape=(58, 87),
        depth_feat_dim=64,
        latent_dim=32,
        depth_hidden_dims=(128, 64),
        dec_hidden_dims=(128, 64),
        default_joint_pos=ap.default_joint_pos,
        action_scale=ap.action_scale,
        use_ref_residual=False,
        joint_names=j_names,
    ).eval()
    trk_ckpt = tmp / "depth_tracker_dummy.pt"
    torch.save(
        {
            "format": "supermimic_sugar_v2",
            "policy_arch": "depth_tracker",
            "obs_dim": pol.obs_dim,
            "cmd_dim": 36,
            "history_len": 10,
            "action_dim": 29,
            "depth_shape": (58, 87),
            "depth_feat_dim": 64,
            "latent_dim": 32,
            "depth_hidden_dims": (128, 64),
            "dec_hidden_dims": (128, 64),
            "use_ref_residual": False,
            "joint_names": j_names,
            "legs_use_residual": False,
            "policy_state_dict": pol.state_dict(),
        },
        trk_ckpt,
    )

    shape_meta = {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}}
    enc = GeneratorStateObsEncoder(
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
        obs_encoder=enc,
        num_inference_steps=4,
        n_layer=2,
        n_head=4,
        p_drop_attn=0.0,
        use_attn_mask=True,
        use_proprio=True,
    ).eval()
    norm = LinearNormalizer()
    norm.fit(
        data={
            "last_action": torch.randn(32, 36),
            "target_obj_pos_b": torch.randn(32, 3),
            "target_obj_ori_b": torch.randn(32, 6),
            "joint_pos": torch.randn(32, 29),
            "project_gravity": torch.randn(32, 3),
            "action": torch.randn(32, 36),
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
            "training": {"use_ema": False},
            "policy": {
                "_target_": "sugar_il.policy.generator.Generator",
                "shape_meta": shape_meta,
                "noise_scheduler": {
                    "_target_": "diffusers.DDIMScheduler",
                    "num_train_timesteps": 50,
                    "beta_start": 0.0001,
                    "beta_end": 0.02,
                    "beta_schedule": "squaredcos_cap_v2",
                    "clip_sample": True,
                    "set_alpha_to_one": True,
                    "steps_offset": 0,
                    "prediction_type": "epsilon",
                },
                "obs_encoder": {
                    "_target_": "sugar_il.model.encoder.generator_state_encoder.GeneratorStateObsEncoder",
                    "shape_meta": shape_meta,
                    "feature_dim": 64,
                    "use_last_action": True,
                    "use_target": True,
                    "use_proprio": True,
                    "use_depth": True,
                },
                "num_inference_steps": 4,
                "n_layer": 2,
                "n_head": 4,
                "p_drop_attn": 0.0,
                "use_attn_mask": True,
                "use_proprio": True,
            },
        }
    )
    gen_ckpt = tmp / "depth_generator_dummy.ckpt"
    torch.save({"cfg": cfg, "state_dicts": {"model": gen.state_dict()}}, gen_ckpt)
    return trk_ckpt, gen_ckpt


def test_phase6_export_and_mujoco() -> None:
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = pathlib.Path(tmpd)
        trk_ckpt, gen_ckpt = _make_dummy_depth_ckpts(tmp)

        # 1. Export bundle + bit-level NumPy parity verification
        export_dir = tmp / "export_e2e_depth"
        rep = export_onboard_bundle(trk_ckpt, gen_ckpt, export_dir, opset_version=17, verify_parity=True)
        assert rep["generator_numpy_parity_max_err"] < 2e-5
        assert (export_dir / "tracker_meta.json").is_file()
        assert (export_dir / "generator_norm_cfg.npz").is_file()
        assert (export_dir / "build_trt85_engines.sh").is_file()
        print(
            f"[PASS] Phase 6 Export: trk={rep['tracker_export']['export_format']} | "
            f"gen_parity={rep['generator_numpy_parity_max_err']:.2e}"
        )

        # 2. Verify `deploy_g1_onboard.build_inference_backends(..., perception_mode='e2e_depth')`
        meta, trk_fn, gen_fn, supports_stand = build_inference_backends(
            export_dir,
            tracker_ckpt=None,
            generator_ckpt=None,
            enable_generator=True,
            perception_mode="e2e_depth",
        )
        assert meta["policy_arch"] == "depth_tracker" and int(meta["history_len"]) == 10
        assert supports_stand is True and gen_fn is not None
        print("[PASS] Phase 6 Onboard e2e_depth backend load & warmup verified")

        # 3. Verify 500Hz MuJoCo E2E Depth Harness (S1 + S7 OOB size + S8 Clutter, ZERO pose estimator!)
        harness = DepthE2EMuJoCoHarness(
            trk_ckpt,
            gen_ckpt,
            motion_folder=REPO_ROOT / "data" / "CarryBoxUnified_DeepGrasp",
            device="cuda" if torch.cuda.is_available() else "cpu",
            action_delay_steps=1,
            cam_zoh_period=2,
            cam_target_age_s=0.05,
            add_depth_noise=True,
        )
        # Shorten ramp for fast unit smoke
        harness.safety_cfg.startup_ramp_sec = 0.06
        try:
            r1 = harness.run_episode(
                obj_pos_w=(0.65, 0.0, 0.14),
                target_pos_w=(1.35, 0.0, 0.14),
                max_active_steps=10,
                box_scale=0.88,
                clutter_positions=[(1.10, 0.65, 0.14), (1.05, -0.68, 0.14)],
            )
            assert r1["active_steps_run"] > 0 and np.isfinite(r1["end_pelvis_z_m"])
            print(f"[PASS] Phase 6 500Hz MuJoCo E2E Depth Harness (OOB 0.88x + Clutter): {r1}")
        finally:
            harness.close()


if __name__ == "__main__":
    test_phase6_export_and_mujoco()
    print("=== ALL PHASE 6 E2E DEPTH TESTS PASSED ===")
