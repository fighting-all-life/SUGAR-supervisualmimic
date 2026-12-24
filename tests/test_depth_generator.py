"""Unit & Integration Test for Phase 5: Zero-Storage Depth Diffusion Generator (`sugar_il`)."""

from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np
import torch
import zarr
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_rl"))
sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_il"))
sys.path.insert(0, str(REPO_ROOT))

from sugar_il.dataset.generator_dataset import GeneratorDataset  # noqa: E402
from sugar_il.model.encoder.generator_state_encoder import GeneratorStateObsEncoder  # noqa: E402
from sugar_il.policy.generator import Generator  # noqa: E402
from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_depth_generator_e2e() -> None:
    with tempfile.TemporaryDirectory() as tmpd:
        zarr_p = pathlib.Path(tmpd) / "il_dataset"
        root = zarr.open(str(zarr_p), mode="w", zarr_version=2)
        dg = root.create_group("data")
        mg = root.create_group("meta")

        N_ep, L_ep = 4, 20
        T_tot = N_ep * L_ep
        rng = np.random.default_rng(0)
        # World poses + box_size (17 floats/frame, ZERO images stored!)
        root_pos = np.tile(np.array([[0.0, 0.0, 0.76]], np.float32), (T_tot, 1))
        root_quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (T_tot, 1))
        obj_pos = np.tile(np.array([[0.65, 0.02, 0.14]], np.float32), (T_tot, 1))
        obj_quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (T_tot, 1))
        box_size = np.tile(np.array([[0.34, 0.30, 0.28]], np.float32), (T_tot, 1))

        dg.create_dataset("obj_pos_b", data=rng.normal(0, 0.1, (T_tot, 3)).astype(np.float32))
        dg.create_dataset("obj_ori_b", data=rng.normal(0, 0.1, (T_tot, 6)).astype(np.float32))
        dg.create_dataset("joint_pos", data=rng.normal(0, 0.05, (T_tot, 29)).astype(np.float32))
        dg.create_dataset("project_gravity", data=np.tile(np.array([[0.0, 0.0, -1.0]], np.float32), (T_tot, 1)))
        dg.create_dataset("target_obj_pos_b", data=rng.normal(0, 0.2, (T_tot, 3)).astype(np.float32))
        dg.create_dataset("target_obj_ori_b", data=rng.normal(0, 0.1, (T_tot, 6)).astype(np.float32))
        dg.create_dataset("action", data=rng.normal(0, 0.1, (T_tot, 36)).astype(np.float32))
        dg.create_dataset("last_action", data=rng.normal(0, 0.1, (T_tot, 36)).astype(np.float32))
        dg.create_dataset("root_pos_w", data=root_pos)
        dg.create_dataset("root_quat_w", data=root_quat)
        dg.create_dataset("obj_pos_w", data=obj_pos)
        dg.create_dataset("obj_quat_w", data=obj_quat)
        dg.create_dataset("box_size", data=box_size)
        mg.create_dataset("episode_ends", data=np.array([20, 40, 60, 80], dtype=np.int64))
        mg.create_dataset("motion_ids", data=np.array([0, 1, 2, 3], dtype=np.int64))

        ds = GeneratorDataset(
            zarr_paths=[str(zarr_p)],
            horizon=8,
            n_obs_steps=1,
            use_last_action=True,
            use_target=True,
            use_proprio=True,
            use_depth=True,
        )
        assert len(ds) > 0
        sample = ds[0]
        assert "geom" in sample and "obj_pos_b" not in sample["obs"], "Depth dataset should omit explicit obj_pos_b!"

        shape_meta = {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}}
        enc = GeneratorStateObsEncoder(
            shape_meta=shape_meta,
            feature_dim=256,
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
            use_proprio=True,
        ).to(DEVICE)
        gen.set_normalizer(ds.get_normalizer())

        # Collate batch of 4 samples -> online GPU depth synthesis -> compute_loss + backward!
        batch = {
            "obs": {k: torch.stack([ds[i]["obs"][k] for i in range(4)], dim=0).to(DEVICE) for k in sample["obs"]},
            "geom": {k: torch.stack([ds[i]["geom"][k] for i in range(4)], dim=0).to(DEVICE) for k in sample["geom"]},
            "action": torch.stack([ds[i]["action"] for i in range(4)], dim=0).to(DEVICE),
        }
        loss = gen.compute_loss(batch, training=True)
        assert torch.isfinite(loss), f"Non-finite depth generator loss: {loss}"
        loss.backward()
        cnn_g = sum(p.grad.abs().sum().item() for p in gen.obs_encoder.depth_cnn.parameters() if p.grad is not None)
        assert cnn_g > 0.0, "Depth Generator CNN received zero gradient!"

        # Verify state_dict is NOT polluted by lazy GPU depth renderer buffers!
        assert not any("_depth_synth_cache" in k or "_rays" in k for k in gen.state_dict().keys())

        # Verify GeneratorWrapper inference with live `depth_img` (ZERO obj_pos_b / obj_ori_b!)
        from omegaconf import OmegaConf

        w_cfg = OmegaConf.create({"n_obs_steps": 1, "n_action_steps": 8})
        wrapper = GeneratorWrapper(
            gen.eval(), w_cfg, use_last_action=True, use_target=True, use_proprio=True, use_depth=True, device=str(DEVICE)
        )
        g_obs = GeneratorObs(
            depth_img=torch.zeros((2, 1, 1, 58, 87), device=DEVICE),
            joint_pos=torch.zeros((2, 1, 29), device=DEVICE),
            project_gravity=torch.tensor([[[0.0, 0.0, -1.0]]], device=DEVICE).expand(2, 1, 3),
            target_obj_pos_b=torch.zeros((2, 1, 3), device=DEVICE),
            target_obj_ori_b=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], device=DEVICE).expand(2, 1, 4),
            last_command=torch.zeros((2, 1, 36), device=DEVICE),
        )
        with torch.no_grad():
            pred = wrapper.predict(g_obs)
        # 8 steps at 10Hz interpolated (DOWNSAMPLE_RATE=5) -> (8-1)*5 + 1 = 36 steps at 50Hz
        assert pred.shape == (2, 36, 36) and torch.isfinite(pred).all(), f"Unexpected shape: {pred.shape}"
        print(f"[PASS] Depth Diffusion Generator E2E: loss={loss.item():.4f} | cnn_grad={cnn_g:.3f} | pred={tuple(pred.shape)}")


if __name__ == "__main__":
    test_depth_generator_e2e()
    print("=== ALL DEPTH GENERATOR TESTS PASSED ===")
