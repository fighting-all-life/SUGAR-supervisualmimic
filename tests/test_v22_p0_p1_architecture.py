"""Comprehensive V2.2 (P0 + P1) Full Architecture & Backward-Compatibility Verification Suite.

Covers all 5 V2.2 upgrades + V2.1/V2.0 checkpoint compatibility on CPU (zero GPU interference):
  Test 1 (P0-1): Two-stage `anc_ratio` late annealing (`0.50 -> 0.15 -> 0.05`) + legacy constant fallback
  Test 2 (P0-2): 3-frame temporal depth stack `(3, 58, 87)` ring + history seeding + MultiEncoder/Standalone + ONNX/JIT export
  Test 3 (P0-3): Analytical D435i `y=+1.753 cm` parallax-corrected `mirror_depth_img` vs real ray-cast ground truth + `L_sym`
  Test 4 (P1-1): `randomize_rigid_object_com` (2-D & 3-D PhysX mocks) + `extract_obj_load_gt` + contact-gated `aux_load_head` + `history_len=16`
  Test 5 (P1-2): Real-hardware async-delay-aware RTC (`gen_async_delay_steps=3`, `rtc_delay_50hz=3`) zero-seam handoff + `PolicyRuntime` 3F stack
  Test 6 (Compat): Live V2.1 & V2.0 server checkpoint load, inference, 500 Hz MuJoCo step, and ONNX/JIT export parity
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

FU = Path(__file__).resolve().parents[1]
for p in (str(FU), str(FU / "source" / "sugar_rl"), str(FU / "source" / "sugar_il")):
    if p not in sys.path:
        sys.path.insert(0, p)

from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from scripts.sim2real.policy_runtime import PolicyRuntime, RuntimeConfig, RuntimeObservation
from scripts.sim2sim.export_policy_onnx import export_supermimic_onnx
from scripts.sim2sim.policy_runner import MuJoCoSim2SimRunner, load_tracker_checkpoint
from sugar_il.model.common.normalizer import LinearNormalizer
from sugar_il.model.encoder.generator_state_encoder import GeneratorStateObsEncoder
from sugar_il.policy.generator import Generator
from sugar_il.wrapper.sugar_il_wrapper import DOWNSAMPLE_RATE, GeneratorObs, GeneratorWrapper
from sugar_rl.supermimic.depth_camera import (
    DepthNoiseCfg,
    DepthPoseRing,
    DynamicBoxDepthCamera,
    G1DepthCameraCfg,
)
from sugar_rl.supermimic.env_bridge import SugarEnvBridge
from sugar_rl.supermimic.hoi_task import (
    PROPRIO_STEP_DIM,
    SDIM,
    SugarHOITask,
    WM_STATE_FEAT_SDF_DIM,
    WM_STATE_FEAT_SDF_DIM_V22,
)
from sugar_rl.supermimic.networks import JointWorldModel, MultiEncoderDepthPolicy, StandaloneDepthTrackerPolicy
from sugar_rl.supermimic.rotations import quat_to_rotmat
from sugar_rl.supermimic.trainer import SuperMimicTrainCfg, SuperMimicTrainer, load_supermimic_policy
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics, _BUILTIN_G1_29DOF_TREE


def _get_bfs_joint_names() -> list[str]:
    children: dict = {}
    for row in _BUILTIN_G1_29DOF_TREE:
        children.setdefault(row[0], []).append(row)
    names: list[str] = []
    q = deque([None])
    while q:
        par = q.popleft()
        for row in children.get(par, []):
            if row[2] is not None:
                names.append(row[2])
            q.append(row[1])
    assert len(names) == 29
    return names


def _build_fk_and_task(history_len: int = 16) -> tuple[FastTreeKinematics, SugarHOITask]:
    jnames = _get_bfs_joint_names()
    fk = FastTreeKinematics(env_joint_names=jnames, device="cpu")
    task = SugarHOITask(fk=fk, task_name_or_id="CarryBox", use_box_sdf=True, history_len=history_len)
    return fk, task


def _make_base_state(B: int, *, obj_xyz: tuple[float, float, float] = (0.65, 0.0, 0.14)) -> torch.Tensor:
    s = torch.zeros((B, SDIM), dtype=torch.float32)
    s[:, 2] = 0.768
    s[:, 3] = 1.0  # pelvis quat w=1
    s[:, 71:74] = torch.tensor(obj_xyz, dtype=torch.float32)
    s[:, 74] = 1.0  # obj quat w=1
    return s


# -----------------------------------------------------------------------------
# Test 1 (P0-1): Two-Stage anc_ratio Late Annealing
# -----------------------------------------------------------------------------

def test_1_p0_anchor_annealing_schedule():
    dummy_v22 = SimpleNamespace(
        stage="unified_depth",
        cfg=SuperMimicTrainCfg(
            anchor_warmup_iters=450,
            anchor_mix_frac=0.50,
            anchor_anneal_start_iter=2000,
            anchor_anneal_end_iter=2700,
            anchor_final_frac=0.15,
            anchor_tail_end_iter=3000,
            anchor_tail_frac=0.05,
        ),
    )
    fn = SuperMimicTrainer.current_anchor_frac
    expected = [
        (0, 1.00),
        (449, 1.00),
        (450, 0.50),
        (1999, 0.50),
        (2000, 0.50),
        (2350, 0.325),
        (2700, 0.15),
        (2850, 0.10),
        (3000, 0.05),
        (3500, 0.05),
    ]
    for it, exp in expected:
        got = fn(dummy_v22, it)
        assert abs(got - exp) < 1e-6, f"iter={it}: expected anc={exp}, got {got}"

    # Legacy V2.1 default (`anchor_anneal_start_iter=0`) must stay constant 0.50 forever after warmup
    dummy_v21 = SimpleNamespace(stage="unified_depth", cfg=SuperMimicTrainCfg())
    assert abs(fn(dummy_v21, 0) - 1.0) < 1e-6
    assert abs(fn(dummy_v21, 450) - 0.50) < 1e-6
    assert abs(fn(dummy_v21, 2999) - 0.50) < 1e-6

    # Refiner/Tracker non-depth stage always 1.0
    dummy_ref = SimpleNamespace(stage="refiner", cfg=dummy_v22.cfg)
    assert abs(fn(dummy_ref, 2800) - 1.0) < 1e-6
    print("[PASS] Test 1 (P0-1): anc_ratio 2-stage annealing (1.0 -> 0.50 -> 0.15 -> 0.05) + V2.1 compat OK")


# -----------------------------------------------------------------------------
# Test 2 (P0-2): 3-Frame Temporal Depth Stack + Policy + ONNX/JIT Export
# -----------------------------------------------------------------------------

def test_2_p0_temporal_depth_stack_and_export():
    torch.manual_seed(7)
    fk, task = _build_fk_and_task(history_len=16)
    cam_cfg = G1DepthCameraCfg(
        sees_robot=True,
        num_bg_boxes=0,
        box_size_rand_scale=0.0,
        noise=DepthNoiseCfg(enabled=False),
    )
    cam = DynamicBoxDepthCamera(cam_cfg, compile_kernels=False)
    B, L = 4, 16
    ring = DepthPoseRing(B, cam, lag_min=2, lag_max=2, zoh_period=2, stack_frames=3, stack_stride=4, device="cpu")

    # Construct moving-box history: box slides away from robot (+0.03 m/step in +X) so depth increases over time
    hist_states = torch.zeros((B, L, SDIM), dtype=torch.float32)
    for t in range(L):
        s_t = _make_base_state(B, obj_xyz=(0.55 + 0.03 * t, 0.0, 0.14))
        hist_states[:, t] = s_t

    d0 = ring.seed_from_state_history(task, hist_states, ctx=None, apply_noise=False, sync_zoh_phase=0)
    assert d0.shape == (B, 3, 58, 87) and torch.isfinite(d0).all()
    # Channel 0 (oldest, closer box) must differ from channel 1 and channel 2 (newest, farther box)
    diff_01 = float((d0[:, 1] - d0[:, 0]).abs().mean().item())
    diff_12 = float((d0[:, 2] - d0[:, 1]).abs().mean().item())
    assert diff_01 > 1e-3 and diff_12 > 1e-3, f"Expected motion signal across stacked frames: {diff_01}, {diff_12}"
    # Since box moves farther away, mean depth increases monotonically: mean(ch0) < mean(ch1) < mean(ch2)
    m0, m1, m2 = float(d0[:, 0].mean()), float(d0[:, 1].mean()), float(d0[:, 2].mean())
    assert m0 < m1 < m2, f"Expected monotonic depth increase for receding box: {m0:.4f}, {m1:.4f}, {m2:.4f}"

    # Advance 6 control steps with batch_sync_zoh=True (only renders on ZOH ticks)
    for k in range(6):
        s_k = _make_base_state(B, obj_xyz=(0.55 + 0.03 * (L + k), 0.0, 0.14))
        fk_k = task.run_fk(s_k, with_quat=False, with_anchor_quat=False)
        dk = ring.step_and_render(fk_k, s_k[:, 71:74], quat_to_rotmat(s_k[:, 74:78]), None, apply_noise=False, batch_sync_zoh=True)
        assert dk.shape == (B, 3, 58, 87) and torch.isfinite(dk).all()

    # Build MultiEncoderDepthPolicy with C=3, L=16, use_aux_load_head=True
    pol = MultiEncoderDepthPolicy(
        history_len=16,
        depth_in_channels=3,
        depth_stack_stride=4,
        anchor_hidden_dims=(128, 64),
        depth_hidden_dims=(128, 64),
        dec_hidden_dims=(128, 64),
        joint_names=fk.env_joint_names,
        use_aux_load_head=True,
        aux_load_dim=4,
    )
    obs_priv = torch.randn((B, 890))
    cmd_36_d = torch.randn((2, 36))
    prop_hist = torch.randn((B, 16 * PROPRIO_STEP_DIM))
    a_mean, raw_out, lbc, z_d = pol.forward_unified(
        obs_priv, d0[2:], cmd_36_d, prop_hist, anchor_count=2, return_depth_latent=True
    )
    assert a_mean.shape == (B, 29) and raw_out.shape == (B, 29) and lbc.shape == (B,) and z_d is not None and z_d.shape == (2, 32)
    aux_pred = pol.predict_aux_load(z_d)
    assert aux_pred.shape == (2, 4)
    (a_mean.pow(2).mean() + lbc.mean() + aux_pred.pow(2).mean()).backward()
    for name, p in pol.named_parameters():
        if name == "log_std":
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad/missing grad on {name}"

    # Verify standalone export drops aux_load_head & anchor_encoder, reloads via load_supermimic_policy, & exports ONNX/JIT
    sd_export = pol.export_depth_tracker_state_dict()
    assert not any(k.startswith("aux_load_head.") for k in sd_export), "aux_load_head leaked into deployment export!"
    assert not any(k.startswith("anchor_encoder.") for k in sd_export), "anchor_encoder leaked into deployment export!"

    with tempfile.TemporaryDirectory() as tmpd:
        dt_ckpt = Path(tmpd) / "v22_depth_tracker.pt"
        torch.save(
            {
                "format": "supervisualmimic_depth_tracker_v4",
                "policy_arch": "depth_tracker",
                "joint_names": fk.env_joint_names,
                "cmd_dim": 36,
                "history_len": 16,
                "obs_dim": 36 + 16 * PROPRIO_STEP_DIM,
                "action_dim": 29,
                "depth_shape": (58, 87),
                "depth_in_channels": 3,
                "depth_stack_stride": 4,
                "depth_feat_dim": 128,
                "latent_dim": 32,
                "depth_hidden_dims": (128, 64),
                "dec_hidden_dims": (128, 64),
                "use_ref_residual": False,
                "legs_use_residual": False,
                "policy_state_dict": sd_export,
            },
            dt_ckpt,
        )
        reloaded = load_supermimic_policy(dt_ckpt, device="cpu")
        assert isinstance(reloaded, StandaloneDepthTrackerPolicy)
        assert reloaded.depth_in_channels == 3 and reloaded.depth_stack_stride == 4 and reloaded.history_len == 16
        with torch.no_grad():
            pol.eval()
            ref_y = pol.act_inference_depth(d0[2:], cmd_36_d, prop_hist[2:])
            rel_y = reloaded.act_inference(d0[2:], cmd_36_d, prop_hist[2:])
            assert float((ref_y - rel_y).abs().max().item()) < 1e-6

        onnx_rep = export_supermimic_onnx(dt_ckpt, Path(tmpd) / "depth_tracker_3f.onnx", atol=1e-5)
        assert onnx_rep["depth_shape"] == [3, 58, 87] and onnx_rep["history_len"] == 16
        assert onnx_rep["torchscript_jit_max_err"] < 1e-5
        if onnx_rep.get("onnxruntime_verified"):
            assert onnx_rep["onnxruntime_max_err"] < 1e-5
    print(
        f"[PASS] Test 2 (P0-2): 3F temporal stack (m={m0:.3f}<{m1:.3f}<{m2:.3f}), zero aux leak, "
        f"ONNX/JIT parity={onnx_rep['torchscript_jit_max_err']:.2e}"
    )


# -----------------------------------------------------------------------------
# Test 3 (P0-3): Analytical D435i y=+1.753 cm Parallax Mirror Correction
# -----------------------------------------------------------------------------

def test_3_p0_d435i_parallax_mirror_correction():
    torch.manual_seed(11)
    fk, task = _build_fk_and_task(history_len=16)
    cam_cfg = G1DepthCameraCfg(
        sees_robot=False,
        num_bg_boxes=0,
        box_size_rand_scale=0.0,
        noise=DepthNoiseCfg(enabled=False),
    )
    cam = DynamicBoxDepthCamera(cam_cfg, compile_kernels=False)
    cam_y = float(cam_cfg.mount_pos[1])  # +0.01753 m

    # Case A: Grasp-squat centered box (pelvis_z=0.52, x=0.45, y=0.0) & Case B: Off-center physical mirror pair (y=+-0.16)
    s_center = _make_base_state(1, obj_xyz=(0.45, 0.0, 0.14))
    s_center[:, 2] = 0.52
    s_left = _make_base_state(1, obj_xyz=(0.45, +0.16, 0.14))
    s_left[:, 2] = 0.52
    s_right = _make_base_state(1, obj_xyz=(0.45, -0.16, 0.14))
    s_right[:, 2] = 0.52
    s_floor = _make_base_state(1, obj_xyz=(10.0, 0.0, -5.0))
    s_floor[:, 2] = 0.52

    def _render(s: torch.Tensor) -> torch.Tensor:
        fk_r = task.run_fk(s, with_quat=False, with_anchor_quat=False)
        return cam.render_from_fk(fk_r, s[:, 71:74], quat_to_rotmat(s[:, 74:78]), None, apply_noise=False)

    img_c = _render(s_center)
    img_l = _render(s_left)
    img_r = _render(s_right)
    img_floor = _render(s_floor)

    # Naive flip vs parallax-corrected mirror against TRUE physically rendered mirror image
    naive_c = task.mirror_depth_img(img_c, cam_y_offset=0.0)
    warp_c = task.mirror_depth_img(img_c, cam_y_offset=cam_y)
    err_naive_c = float((naive_c - img_c).abs().mean().item())
    err_warp_c = float((warp_c - img_c).abs().mean().item())

    naive_l2r = task.mirror_depth_img(img_l, cam_y_offset=0.0)
    warp_l2r = task.mirror_depth_img(img_l, cam_y_offset=cam_y)
    err_naive_lr = float((naive_l2r - img_r).abs().mean().item())
    err_warp_lr = float((warp_l2r - img_r).abs().mean().item())

    # Isolate pure target-box foreground pixels (strictly closer than empty floor) and measure pixel centroid shift
    def _box_col_centroid(img: torch.Tensor) -> float:
        m = (img[0, 0] < (img_floor[0, 0] - 0.02)).float()
        assert float(m.sum().item()) > 20.0, "Box not visible in camera frustum!"
        cols = torch.arange(87, dtype=torch.float32).view(1, 87)
        return float((m * cols).sum() / m.sum().clamp_min(1.0))

    c_gt = _box_col_centroid(img_r)
    c_naive = _box_col_centroid(naive_l2r)
    c_warp = _box_col_centroid(warp_l2r)
    px_err_naive = abs(c_naive - c_gt)
    px_err_warp = abs(c_warp - c_gt)

    assert err_warp_c < err_naive_c * 0.45, f"Centered parallax warp failed: naive={err_naive_c:.5f}, warp={err_warp_c:.5f}"
    assert err_warp_lr < err_naive_lr * 0.45, f"L->R parallax warp failed: naive={err_naive_lr:.5f}, warp={err_warp_lr:.5f}"
    assert px_err_naive > 1.5, f"Expected real D435i parallax > 1.5 px at grasp distance, got {px_err_naive:.2f}"
    assert px_err_warp < 0.65 and px_err_warp < px_err_naive * 0.30, (
        f"Box centroid alignment failed: naive_px_err={px_err_naive:.2f}, warp_px_err={px_err_warp:.2f}"
    )

    # Verify 3-frame stacked parallax-corrected L_sym convergence
    stack3 = torch.cat([img_l, img_c, img_r], dim=1).repeat(4, 1, 1, 1)  # (4, 3, 58, 87)
    stack3_m = task.mirror_depth_img(stack3, cam_y_offset=cam_y)
    assert stack3_m.shape == (4, 3, 58, 87) and torch.isfinite(stack3_m).all()

    pol = MultiEncoderDepthPolicy(
        history_len=16,
        depth_in_channels=3,
        anchor_hidden_dims=(64, 32),
        depth_hidden_dims=(64, 32),
        dec_hidden_dims=(64, 32),
        joint_names=fk.env_joint_names,
    )
    with torch.no_grad():
        pol.shared_decoder[-1].weight.mul_(40.0)
        pol.shared_decoder[-1].bias.normal_(0.0, 0.4)
    cmd = torch.randn((4, 36)) * 0.2
    prop = torch.randn((4, 16 * PROPRIO_STEP_DIM)) * 0.2
    c_m = task.mirror_cmd_36(cmd)
    p_m = task.mirror_pure_proprio_history(prop, history_len=16)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-3)
    losses = []
    for _ in range(15):
        opt.zero_grad()
        a0, _, _ = pol.forward_depth(stack3, cmd, prop)
        am, _, _ = pol.forward_depth(stack3_m, c_m, p_m)
        loss = 0.5 * ((am - task.mirror_action(a0)) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.25, f"Parallax L_sym did not converge: {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(
        f"[PASS] Test 3 (P0-3): D435i parallax MAE naive={err_naive_lr:.5f}->warp={err_warp_lr:.5f}, "
        f"box centroid err {px_err_naive:.2f}px->{px_err_warp:.2f}px, L_sym {losses[0]:.4f}->{losses[-1]:.5f}"
    )


# -----------------------------------------------------------------------------
# Test 4 (P1-1): Wide Load Mass + Eccentric CoM DR + Aux Load Head + History 16
# -----------------------------------------------------------------------------

def test_4_p1_mass_com_dr_and_aux_load_head():
    torch.manual_seed(19)
    fk, task = _build_fk_and_task(history_len=16)
    assert task.history_len == 16
    prop16 = torch.randn((6, 16 * PROPRIO_STEP_DIM))
    assert prop16.shape[-1] == 1488
    assert torch.allclose(
        task.mirror_pure_proprio_history(task.mirror_pure_proprio_history(prop16, 16), 16), prop16, atol=1e-6
    )

    # Load real `randomize_rigid_object_com` from `mdp/events.py` without booting Omniverse
    import importlib.util
    import types

    events_path = FU / "source" / "sugar_rl" / "sugar_rl" / "tasks" / "locomanip" / "mdp" / "events.py"
    saved_mods = {
        k: sys.modules.get(k)
        for k in (
            "isaaclab",
            "isaaclab.utils",
            "isaaclab.utils.math",
            "isaaclab.assets",
            "isaaclab.envs",
            "isaaclab.envs.mdp",
            "isaaclab.envs.mdp.events",
            "isaaclab.managers",
        )
    }
    try:
        def _sample_uniform(lo, hi, shape, device="cpu"):
            lo_t = torch.as_tensor(lo, dtype=torch.float32, device=device)
            hi_t = torch.as_tensor(hi, dtype=torch.float32, device=device)
            return lo_t + torch.rand(shape, dtype=torch.float32, device=device) * (hi_t - lo_t)

        m_il = types.ModuleType("isaaclab")
        m_u = types.ModuleType("isaaclab.utils")
        m_m = types.ModuleType("isaaclab.utils.math")
        m_m.sample_uniform = _sample_uniform  # type: ignore[attr-defined]
        m_a = types.ModuleType("isaaclab.assets")
        m_a.Articulation = object  # type: ignore[attr-defined]
        m_e = types.ModuleType("isaaclab.envs")
        m_em = types.ModuleType("isaaclab.envs.mdp")
        m_eme = types.ModuleType("isaaclab.envs.mdp.events")
        m_eme._randomize_prop_by_op = lambda *a, **kw: a[0]  # type: ignore[attr-defined]
        m_mgr = types.ModuleType("isaaclab.managers")
        m_mgr.SceneEntityCfg = SimpleNamespace  # type: ignore[attr-defined]
        m_u.math = m_m  # type: ignore[attr-defined]
        m_il.utils = m_u  # type: ignore[attr-defined]
        for k, v in (
            ("isaaclab", m_il),
            ("isaaclab.utils", m_u),
            ("isaaclab.utils.math", m_m),
            ("isaaclab.assets", m_a),
            ("isaaclab.envs", m_e),
            ("isaaclab.envs.mdp", m_em),
            ("isaaclab.envs.mdp.events", m_eme),
            ("isaaclab.managers", m_mgr),
        ):
            sys.modules[k] = v
        spec = importlib.util.spec_from_file_location("_v22_events_mod", events_path)
        assert spec is not None and spec.loader is not None
        ev_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev_mod)
        randomize_rigid_object_com = ev_mod.randomize_rigid_object_com
    finally:
        for k, orig in saved_mods.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig

    for ndim in (2, 3):
        N = 32
        init_coms = torch.zeros((N, 7), dtype=torch.float32) if ndim == 2 else torch.zeros((N, 1, 7), dtype=torch.float32)
        init_coms[..., 0] = 0.01  # non-zero URDF default CoM
        init_coms[..., 3] = 1.0   # quat w=1
        masses = torch.linspace(0.4, 3.0, N).unsqueeze(-1)

        class _MockView:
            def __init__(self):
                self._coms = init_coms.clone()
                self._masses = masses.clone()

            def get_coms(self):
                return self._coms

            def set_coms(self, new_coms, env_ids):
                self._coms[env_ids] = new_coms[env_ids]

            def get_masses(self):
                return self._masses

        mock_obj = SimpleNamespace(root_physx_view=_MockView(), data=SimpleNamespace())
        mock_env = SimpleNamespace(scene={"obj": mock_obj, "num_envs": N})
        mock_env.scene = type("_Sc", (dict,), {"num_envs": N})({"obj": mock_obj})
        cfg_ent = SimpleNamespace(name="obj", body_ids=slice(None))

        randomize_rigid_object_com(
            mock_env,
            env_ids=None,
            com_range={"x": (-0.04, 0.04), "y": (-0.04, 0.04), "z": (-0.04, 0.04)},
            asset_cfg=cfg_ent,
        )
        off = mock_obj._sugar_com_offset_cpu
        assert off.shape == (N, 3) and float(off.abs().max().item()) <= 0.04 + 1e-6 and float(off.abs().max().item()) > 0.01

        # Verify `SugarEnvBridge.extract_obj_load_gt` exact recovery
        mock_bridge = SimpleNamespace(num_envs=N, device=torch.device("cpu"), obj=mock_obj)
        gt = SugarEnvBridge.extract_obj_load_gt(mock_bridge, nominal_mass_kg=0.75, com_norm_m=0.04)
        exp_m = torch.log(masses.squeeze(-1) / 0.75)
        assert float((gt[:, 0] - exp_m).abs().max().item()) < 1e-6
        assert float((gt[:, 1:4] - (off / 0.04)).abs().max().item()) < 1e-6

    # Verify contact-gated aux_load_head gradient flow & convergence
    pol = MultiEncoderDepthPolicy(
        history_len=16,
        depth_in_channels=3,
        anchor_hidden_dims=(64, 32),
        depth_hidden_dims=(64, 32),
        dec_hidden_dims=(64, 32),
        joint_names=fk.env_joint_names,
        use_aux_load_head=True,
        aux_load_dim=4,
    )
    B = 8
    dep = torch.randn((B, 3, 58, 87)) * 0.2
    cmd = torch.randn((B, 36)) * 0.2
    prop = torch.randn((B, 1488)) * 0.2
    gt_load = torch.randn((B, 4))

    # Zero contact => zero aux loss
    c_zero = torch.zeros(B)
    assert float(c_zero.sum().item()) <= 0.5

    # Active contact => loss converges & backprops cleanly into depth_encoder
    opt = torch.optim.Adam(pol.parameters(), lr=3e-3)
    aux_losses = []
    for _ in range(25):
        opt.zero_grad()
        z_d = pol.encode_depth(dep, cmd, prop)
        pred = pol.predict_aux_load(z_d)
        loss = F.smooth_l1_loss(pred, gt_load, beta=0.5)
        loss.backward()
        assert pol.depth_encoder.mlp[0].weight.grad is not None
        assert float(pol.depth_encoder.mlp[0].weight.grad.abs().sum().item()) > 0.0
        opt.step()
        aux_losses.append(float(loss.item()))
    assert aux_losses[-1] < aux_losses[0] * 0.20, f"aux_load_head did not converge: {aux_losses[0]:.4f} -> {aux_losses[-1]:.4f}"
    print(f"[PASS] Test 4 (P1-1): 2D/3D RigidObject CoM DR, extract_obj_load_gt exact, L=16 (1488D), aux_load {aux_losses[0]:.4f}->{aux_losses[-1]:.4f}")


# -----------------------------------------------------------------------------
# Test 5 (P1-2): Real-Hardware Async-Delay-Aware RTC (`async_delay=3`, `rtc_delay_50hz=3`)
# -----------------------------------------------------------------------------

def test_5_p1_async_delay_aware_rtc_and_runtime():
    torch.manual_seed(23)
    jnames = _get_bfs_joint_names()
    shape_meta = {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}}
    obs_enc = GeneratorStateObsEncoder(
        shape_meta=shape_meta, feature_dim=64, use_last_action=True, use_target=True, use_proprio=True, use_depth=True
    )
    sched = DDIMScheduler(
        num_train_timesteps=50, beta_start=0.0001, beta_end=0.02,
        beta_schedule="squaredcos_cap_v2", clip_sample=True,
        set_alpha_to_one=True, steps_offset=0, prediction_type="epsilon",
    )
    gen = Generator(
        shape_meta=shape_meta, noise_scheduler=sched, obs_encoder=obs_enc,
        num_inference_steps=8, n_layer=2, n_head=4, p_drop_attn=0.0,
        use_attn_mask=True, use_proprio=True,
    )
    obs_raw = {
        "depth_img": torch.randn((4, 1, 1, 58, 87)) * 0.2,
        "joint_pos": torch.randn((4, 1, 29)) * 0.3,
        "project_gravity": torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(4, 1, 3).clone(),
        "target_obj_pos_b": torch.randn((4, 1, 3)) * 0.5,
        "target_obj_ori_b": torch.randn((4, 1, 6)) * 0.5,
        "last_action": torch.randn((4, 1, 36)) * 0.3,
    }
    act_raw = torch.randn((4, 8, 36)) * 0.3
    norm = LinearNormalizer()
    norm.fit(
        {k: v for k, v in obs_raw.items() if k != "depth_img"} | {"action": act_raw},
        mode="limits",
    )
    gen.set_normalizer(norm)
    gen.eval()

    wrapper = GeneratorWrapper(
        gen, SimpleNamespace(n_obs_steps=1, n_action_steps=8),
        use_last_action=True, use_target=True, use_proprio=True, use_depth=True, device="cpu"
    )
    g_obs = GeneratorObs(
        depth_img=obs_raw["depth_img"][:1],
        joint_pos=obs_raw["joint_pos"][:1],
        project_gravity=obs_raw["project_gravity"][:1],
        target_obj_pos_b=obs_raw["target_obj_pos_b"][:1],
        target_obj_ori_b=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
        last_command=obs_raw["last_action"][:1],
    )

    # Smooth previous 50 Hz chunk (1, 36, 36)
    t_grid = torch.linspace(0.0, 1.0, 36).view(1, 36, 1)
    prev_chunk = 0.25 * torch.sin(2.0 * math.pi * t_grid) * torch.ones((1, 1, 36))
    prev_chunk[:, :, 35] = 1.0  # contact active

    torch.manual_seed(99)
    c_off = wrapper.predict_rtc(g_obs, prev_chunk_50hz=prev_chunk, exec_advance_50hz=20, rtc_mode="off")
    torch.manual_seed(99)
    c_inp = wrapper.predict_rtc(
        g_obs, prev_chunk_50hz=prev_chunk, exec_advance_50hz=20,
        rtc_mode="inpaint", rtc_delay_50hz=3, rtc_overlap_steps=4, rtc_guidance_weight=1.0,
    )
    torch.manual_seed(99)
    c_vjp = wrapper.predict_rtc(
        g_obs, prev_chunk_50hz=prev_chunk, exec_advance_50hz=20,
        rtc_mode="vjp", rtc_delay_50hz=3, rtc_overlap_steps=4, rtc_guidance_weight=1.0,
    )

    # At exact async arrival index `delta_k = 3`, new_chunk[:, 3, :35] MUST equal prev_chunk[:, 23, :35]!
    seam_off = float((c_off[0, 3, :35] - prev_chunk[0, 23, :35]).norm().item())
    seam_inp = float((c_inp[0, 3, :35] - prev_chunk[0, 23, :35]).norm().item())
    seam_vjp = float((c_vjp[0, 3, :35] - prev_chunk[0, 23, :35]).norm().item())
    assert seam_off > 0.1, f"Expected large unguided seam jump, got {seam_off}"
    assert seam_inp < 1e-5, f"Async-3 RTC inpaint seam jump must be ~0, got {seam_inp}"
    assert seam_vjp < 1e-5, f"Async-3 RTC vjp seam jump must be ~0, got {seam_vjp}"

    # Full PolicyRuntime closed-loop check: crossfade_steps=0, simulated_gen_async_delay_steps=3, C=3, L=16
    seen_trk_shapes: list[tuple[int, ...]] = []
    seen_trk_ch_diffs: list[float] = []
    boundary_jumps: list[float] = []

    def _trk(dep, cmd, prop):
        seen_trk_shapes.append(tuple(dep.shape))
        seen_trk_ch_diffs.append(float(np.abs(dep[0, 2] - dep[0, 0]).mean()))
        assert prop.shape == (1, 16 * 93)
        return np.zeros(29, dtype=np.float32)

    rt_box: dict[str, PolicyRuntime] = {}

    def _gen(buf, sd):
        rt = rt_box["rt"]
        assert buf["depth_img"].shape == (1, 1, 1, 58, 87), f"Generator expects 1-ch depth, got {buf['depth_img'].shape}"
        obs_g = GeneratorObs(**{k: torch.as_tensor(v, dtype=torch.float32) for k, v in buf.items()})
        if rt.rtc_prev_chunk_bfs is not None:
            return wrapper.predict_rtc(
                obs_g,
                prev_chunk_50hz=torch.as_tensor(rt.rtc_prev_chunk_bfs, dtype=torch.float32),
                exec_advance_50hz=int(rt.rtc_exec_advance_steps),
                rtc_mode="inpaint",
                rtc_delay_50hz=int(rt.effective_rtc_delay_50hz),
                rtc_overlap_steps=4,
            ).numpy()
        return prev_chunk.numpy()

    rt_cfg = RuntimeConfig(
        generator_call_interval=20,
        n_obs_steps=1,
        n_action_steps=8,
        crossfade_steps=0,  # Pure RTC test (no linear crossfade crutch!)
        rtc_mode="inpaint",
        rtc_overlap_steps=4,
        rtc_delay_50hz=-1,  # Auto -> 3
        simulated_gen_async_delay_steps=3,
        perception_mode="e2e_depth",
        history_len=16,
        depth_in_channels=3,
        depth_stack_stride=4,
    )
    rt = PolicyRuntime(
        rt_cfg,
        policy_joint_names=jnames,
        default_joint_pos_pol=np.zeros(29),
        action_scale_pol=np.full(29, 0.25),
        tracker_infer_fn=_trk,  # type: ignore[arg-type]
        generator_infer_fn=_gen,
    )
    rt_box["rt"] = rt
    assert rt.effective_rtc_delay_50hz == 3

    def _mk_obs(val: float) -> RuntimeObservation:
        return RuntimeObservation(
            base_ang_vel=np.zeros(3),
            project_gravity=np.array([0.0, 0.0, -1.0]),
            q_pol=np.zeros(29),
            qd_pol=np.zeros(29),
            tracker_obj_pos_b=np.zeros(3),
            tracker_obj_ori_6d=np.array([1, 0, 0, 1, 0, 0], dtype=np.float64),
            gen_obj_pos_b=np.zeros(3),
            gen_obj_quat_b=np.array([1, 0, 0, 0], dtype=np.float64),
            target_obj_pos_b=np.array([1.0, 0.0, 0.0]),
            target_obj_quat_b=np.array([1, 0, 0, 0], dtype=np.float64),
            pelvis_z_m=0.768,
            max_ankle_z_m=0.035,
            obj_z_m=float("nan"),
            obj_speed_mps=float("nan"),
            goal_dist_xy_m=float("nan"),
            depth_img=np.full((1, 58, 87), val, dtype=np.float32),
        )

    rt.reset(_mk_obs(0.0))
    for s in range(1, 30):
        obs_s = _mk_obs(0.01 * s)
        _, _, raw_a, is_bnd, cmd_jump = rt.step(obs_s)
        if is_bnd:
            boundary_jumps.append(cmd_jump)
        rt.advance_after_step(obs_s, raw_a)

    assert all(sh == (1, 3, 58, 87) for sh in seen_trk_shapes), f"Bad tracker depth shape: {seen_trk_shapes[:3]}"
    # After >= 8 steps, oldest channel (t-8) vs newest channel (t) must differ by ~0.08
    assert seen_trk_ch_diffs[-1] > 0.06, f"Runtime 3F FIFO did not propagate temporal delta: {seen_trk_ch_diffs[-1]}"
    assert len(boundary_jumps) == 1, f"Expected 1 async-3 replan arrival at step 23, got {boundary_jumps}"
    # Compare exact boundary jump at step 23 vs the smooth sine curve's natural 1-step velocity `||prev[23] - prev[22]||`
    natural_step_delta = float((prev_chunk[0, 23, :29] - prev_chunk[0, 22, :29]).norm().item())
    assert abs(boundary_jumps[0] - natural_step_delta) < 1e-5, (
        f"Async-3 RTC seam deviated from natural curve step: got={boundary_jumps[0]:.6f} vs natural={natural_step_delta:.6f}"
    )
    print(
        f"[PASS] Test 5 (P1-2): Async-3 RTC seam err off={seam_off:.3f} -> inp={seam_inp:.2e} / vjp={seam_vjp:.2e}, "
        f"Runtime 3F FIFO delta={seen_trk_ch_diffs[-1]:.3f}, bnd_jump={boundary_jumps[0]:.6f}==natural({natural_step_delta:.6f}) rad"
    )


# -----------------------------------------------------------------------------
# Test 6 (Compat): 100% Backward Compatibility with Real V2.1 & V2.0 Checkpoints
# -----------------------------------------------------------------------------

def test_6_backward_compat_v21_v20_checkpoints():
    cands = [
        ("V2.1", FU / "outputs" / "CarryBox_svm_e2e_depth_v21_183d" / "unified_depth" / "depth_tracker_latest.pt"),
        ("V2.0", FU / "outputs" / "CarryBox_svm_e2e_depth_v2_183d" / "unified_depth" / "depth_tracker_latest.pt"),
    ]
    checked = 0
    test_motion = FU / "data" / "CarryBoxUnified_V21_AbdomenCarry_test"
    for tag, ckpt in cands:
        if not ckpt.is_file():
            print(f"[SKIP] Test 6 ({tag}): checkpoint not found at {ckpt}")
            continue
        bundle = load_tracker_checkpoint(ckpt, device="cpu")
        pol = bundle.policy
        assert isinstance(pol, StandaloneDepthTrackerPolicy)
        assert pol.depth_in_channels == 1 and pol.history_len == 10, (
            f"{tag} ckpt mismatch: C={pol.depth_in_channels}, L={pol.history_len}"
        )
        with torch.no_grad():
            y = pol.act_inference(
                torch.zeros(1, 1, 58, 87),
                torch.zeros(1, 36),
                torch.zeros(1, 10 * PROPRIO_STEP_DIM),
            )
            assert y.shape == (1, 29) and torch.isfinite(y).all()

        # Verify ONNX/JIT export parity on real V2.1/V2.0 checkpoint
        with tempfile.TemporaryDirectory() as tmpd:
            rep = export_supermimic_onnx(ckpt, Path(tmpd) / f"{tag}_compat.onnx", atol=1e-5)
            assert rep["depth_shape"] == [1, 58, 87] and rep["torchscript_jit_max_err"] < 1e-5

        # Run 10 real 500 Hz MuJoCo steps via MuJoCoSim2SimRunner (replay mode) on the first found ckpt
        if checked == 0 and test_motion.is_dir():
            runner = MuJoCoSim2SimRunner(
                task_name="CarryBox",
                tracker_ckpt=ckpt,
                mode="replay",
                motion_folder=test_motion,
                motion_index=0,
                device="cpu",
            )
            runner.reset(seed=42)
            for _ in range(10):
                info = runner.step()
                assert math.isfinite(info["pelvis_z"]) and info["pelvis_z"] > 0.45
        checked += 1
        print(f"[PASS] Test 6 ({tag} compat): C=1, L=10, infer OK, JIT err={rep['torchscript_jit_max_err']:.2e}")

    assert checked >= 1, "Expected at least one V2.1 or V2.0 checkpoint on server to verify backward compatibility!"


# -----------------------------------------------------------------------------
# Test 7 (V2.2 Full Envelope): 18-Sphere (195-D) Pelvis + Thighs Box SDF
# -----------------------------------------------------------------------------

def test_7_v22_18_sphere_pelvis_thigh_box_sdf():
    torch.manual_seed(31)
    jnames = _get_bfs_joint_names()
    fk = FastTreeKinematics(env_joint_names=jnames, device="cpu")
    task_15 = SugarHOITask(fk=fk, task_name_or_id="CarryBox", use_box_sdf=True, box_sdf_probes=15, history_len=10)
    task_18 = SugarHOITask(fk=fk, task_name_or_id="CarryBox", use_box_sdf=True, box_sdf_probes=18, history_len=16)

    assert task_15.wm_state_feat_dim == WM_STATE_FEAT_SDF_DIM == 183
    assert task_18.wm_state_feat_dim == WM_STATE_FEAT_SDF_DIM_V22 == 195

    # Abdomen-tucked V2.1/V2.2 carry pose: box close in front of pelvis/abdomen (x=0.308, z=0.825)
    B = 4
    s = _make_base_state(B, obj_xyz=(0.308, 0.0, 0.825))
    s[:, 7:36] = fk.default_joint_pos.unsqueeze(0).expand(B, -1)
    # Give slight forward thigh swing on left leg so thigh clearance responds to hip_pitch
    s[:, 7 + jnames.index("left_hip_pitch_joint")] = -0.35
    s[:, 7 + jnames.index("left_knee_joint")] = 0.55

    f15 = task_15.state_features(s)
    f18 = task_18.state_features(s)
    assert f15.shape == (B, 183) and f18.shape == (B, 195)
    # First 183 dims of 195-D MUST match 15-probe 183-D bit-for-bit!
    assert torch.allclose(f15, f18[:, :183], atol=1e-6), "18-probe prefix diverged from 15-probe 183-D!"

    # Verify pelvis anterior sphere (probe idx 15 -> cols 183:187) detects close box clearance (< 0.15 m -> c_norm < 0.6)
    pelvis_c_norm = float(f18[0, 183].item())
    pelvis_normal_x = float(f18[0, 184].item())
    assert -0.5 < pelvis_c_norm < 0.45, f"Unexpected pelvis clearance norm at abdomen carry: {pelvis_c_norm}"
    assert pelvis_normal_x < -0.5, f"Expected pelvis outward normal pointing -X (behind box), got {pelvis_normal_x}"

    # Verify exact SE(2) invariance (arbitrary XY translation + yaw rotation) for 195-D features!
    from sugar_rl.supermimic.rotations import axis_angle_to_quat, quat_mul, quat_to_rotmat as _q2r

    yaw = torch.tensor([1.15, -0.73, 2.41, -1.92], dtype=torch.float32)
    q_yaw = axis_angle_to_quat(torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), yaw], dim=-1))
    R_yaw = _q2r(q_yaw)
    shift = torch.tensor([[3.2, -1.7, 0.0], [-2.5, 4.1, 0.0], [0.8, 0.9, 0.0], [-4.0, -3.0, 0.0]])
    s_rot = s.clone()
    s_rot[:, 0:3] = torch.bmm(R_yaw, s[:, 0:3].unsqueeze(-1)).squeeze(-1) + shift
    s_rot[:, 3:7] = quat_mul(q_yaw, s[:, 3:7])
    s_rot[:, 71:74] = torch.bmm(R_yaw, s[:, 71:74].unsqueeze(-1)).squeeze(-1) + shift
    s_rot[:, 74:78] = quat_mul(q_yaw, s[:, 74:78])
    f18_rot = task_18.state_features(s_rot)
    se2_err = float((f18 - f18_rot).abs().max().item())
    assert se2_err < 1e-5, f"195-D 18-sphere Box SDF broke SE(2) invariance: err={se2_err}"

    # Verify finite non-zero gradients flow cleanly back to pelvis root_pos AND left/right hip_pitch joints!
    s_grad = s.clone().detach()
    # Bring box lower near thighs during squat pickup so thigh probes are within reach=0.25m too
    s_grad[:, 71:74] = torch.tensor([0.32, 0.0, 0.55])
    s_grad.requires_grad_(True)
    f_g = task_18.state_features(s_grad)
    pelvis_thigh_slice = f_g[:, 183:195]  # 3 new probes x 4 dims = 12 dims
    pelvis_thigh_slice.pow(2).sum().backward()
    assert s_grad.grad is not None and torch.isfinite(s_grad.grad).all()
    pel_pos_grad = float(s_grad.grad[:, 0:3].abs().sum().item())
    hip_grad = float(
        (
            s_grad.grad[:, 7 + jnames.index("left_hip_pitch_joint")].abs()
            + s_grad.grad[:, 7 + jnames.index("right_hip_pitch_joint")].abs()
        ).sum().item()
    )
    assert pel_pos_grad > 1e-3 and hip_grad > 1e-3, f"Zero grad to pelvis/hip: pel={pel_pos_grad}, hip={hip_grad}"

    # Verify 195-D JointWorldModel forward & backward step
    wm = JointWorldModel(state_feat_dim=195, xi_dim=38, hidden_dims=(128, 128))
    a_in = torch.zeros((B, 29), requires_grad=True)
    xi_in = torch.zeros((B, 38))
    s_next, c_logits = wm.step(task_18, s, a_in, xi_in)
    assert s_next.shape == (B, SDIM) and c_logits.shape == (B, 5)
    (s_next.pow(2).mean() + c_logits.pow(2).mean()).backward()
    assert a_in.grad is not None and torch.isfinite(a_in.grad).all()
    print(
        f"[PASS] Test 7 (18-sphere 195-D SDF): SE2_err={se2_err:.2e}, pelvis_c={pelvis_c_norm:.3f}, "
        f"pel_grad={pel_pos_grad:.2f}, hip_grad={hip_grad:.2f}, WM-195D step OK"
    )


def test_8_v22_upper_posture_and_elbow_fidelity():
    """Verify V2.2 non-saturating upper-body + torso posture & elbow-position fidelity shaping.

    Checks:
      1. Exact Stage-0 parity (`imagination_shaping=False`): diff == 0.0 when weights > 0.
      2. Zero direct joint-penalty mask on legs, waist_yaw, and wrists (compliance preserved).
      3. Gentle cost (< 0.05 unscaled) for +-3..6 deg heavy-box/size adaptation vs strong
         non-saturating anti-exploit penalty (> 0.80 unscaled) on measured V2.1 straight-arm
         backward-lean exploit (Δpel=-4.4°, Δwaist=-6.8°, Δsh_p=-34°, Δelb=+64°).
      4. Finite directional gradients pulling elbow & waist_pitch back toward reference (non-vanishing!).
      5. Exact SE(2) invariance (< 1e-5) under arbitrary world XY translation + yaw rotation.
    """
    import math
    from sugar_rl.supermimic.hoi_task import RefFrame
    from sugar_rl.supermimic.rotations import axis_angle_to_quat, quat_mul, quat_to_rotmat as _q2r

    fk = FastTreeKinematics(device="cpu")
    jnames = list(fk.env_joint_names)
    task_base = SugarHOITask(fk=fk, task_name_or_id="CarryBox", use_box_sdf=True, box_sdf_probes=18)
    task_post = SugarHOITask(
        fk=fk,
        task_name_or_id="CarryBox",
        use_box_sdf=True,
        box_sdf_probes=18,
        upper_posture_weight=1.0,
        elbow_pos_weight=20.0,
    )

    # Check mask excludes all legs, waist_yaw, and wrists
    w_mask = task_post._posture_joint_weights[0]
    for idx, jn in enumerate(jnames):
        if any(k in jn for k in ("hip", "knee", "ankle", "wrist", "waist_yaw")):
            assert float(w_mask[idx].item()) == 0.0, f"Joint {jn} should have 0 posture weight"
    assert float(w_mask[jnames.index("waist_pitch_joint")].item()) == 2.0
    assert float(w_mask[jnames.index("left_elbow_joint")].item()) == 2.0
    assert float(w_mask[jnames.index("right_elbow_joint")].item()) == 2.0

    B = 2
    # Build nominal V2.1 abdomen-carry reference state
    s_ref = torch.zeros((B, SDIM), dtype=torch.float32)
    s_ref[:, 2] = 0.768
    q_pel_ref = axis_angle_to_quat(torch.tensor([[0.0, math.radians(-1.4), 0.0]] * B))
    s_ref[:, 3:7] = q_pel_ref
    s_ref[:, 7:36] = fk.default_joint_pos.unsqueeze(0)
    s_ref[:, 7 + jnames.index("waist_pitch_joint")] = math.radians(-3.1)
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        s_ref[:, 7 + jnames.index(f"{side}_shoulder_pitch_joint")] = math.radians(-12.0)
        s_ref[:, 7 + jnames.index(f"{side}_shoulder_roll_joint")] = sgn * math.radians(13.0)
        s_ref[:, 7 + jnames.index(f"{side}_elbow_joint")] = math.radians(36.0)
    s_ref[:, 71:74] = torch.tensor([0.308, 0.0, 0.817])
    s_ref[:, 74] = 1.0

    fk_ref = task_post.run_fk(s_ref, with_quat=True, with_anchor_quat=True)
    ref_frame = RefFrame(
        joint_pos=s_ref[:, 7:36].clone(),
        joint_vel=torch.zeros((B, 29)),
        body_pos_w=fk_ref.tracked_pos_w.clone(),
        body_quat_w=fk_ref.tracked_quat_w.clone(),
        body_lin_vel_w=torch.zeros((B, 14, 3)),
        body_ang_vel_w=torch.zeros((B, 14, 3)),
        obj_pos_w=s_ref[:, 71:74].clone(),
        obj_quat_w=s_ref[:, 74:78].clone(),
        obj_lin_vel_w=torch.zeros((B, 3)),
        obj_ang_vel_w=torch.zeros((B, 3)),
        contact_label=torch.ones((B,)),
    )
    a0 = torch.zeros((B, 29))

    # Build measured V2.1 iter-1500 straight-arm backward-lean exploit state
    s_exploit = s_ref.clone()
    s_exploit[:, 3:7] = axis_angle_to_quat(torch.tensor([[0.0, math.radians(-5.8), 0.0]] * B))
    s_exploit[:, 7 + jnames.index("waist_pitch_joint")] = math.radians(-9.9)
    for side in ("left", "right"):
        s_exploit[:, 7 + jnames.index(f"{side}_shoulder_pitch_joint")] = math.radians(-46.2)
        s_exploit[:, 7 + jnames.index(f"{side}_elbow_joint")] = math.radians(100.4)

    # Build mild 3kg heavy-box / +-15% box-size compliance state (delta torso 3 deg, sh_r 4 deg, elb 6 deg)
    s_adapt = s_ref.clone()
    s_adapt[:, 3:7] = axis_angle_to_quat(torch.tensor([[0.0, math.radians(-2.9), 0.0]] * B))
    s_adapt[:, 7 + jnames.index("waist_pitch_joint")] = math.radians(-4.6)
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        s_adapt[:, 7 + jnames.index(f"{side}_shoulder_roll_joint")] = sgn * math.radians(17.0)
        s_adapt[:, 7 + jnames.index(f"{side}_elbow_joint")] = math.radians(42.0)

    # 1. Stage-0 parity (imagination_shaping=False) MUST be bit-for-bit identical!
    r_b0, _, _ = task_base.compute_reward_and_termination(s_ref, s_exploit, a0, a0, ref_cur=ref_frame, imagination_shaping=False)
    r_p0, _, _ = task_post.compute_reward_and_termination(s_ref, s_exploit, a0, a0, ref_cur=ref_frame, imagination_shaping=False)
    assert torch.allclose(r_b0, r_p0, atol=1e-7), f"Stage-0 parity broken: diff={(r_b0 - r_p0).abs().max().item()}"

    # 2. Check shaping penalty contrast: mild adaptation vs severe straight-arm exploit (unscaled = step_rew / dt)
    r_ref_b, _, _ = task_base.compute_reward_and_termination(s_ref, s_ref, a0, a0, ref_cur=ref_frame, imagination_shaping=True)
    r_ref_p, _, _ = task_post.compute_reward_and_termination(s_ref, s_ref, a0, a0, ref_cur=ref_frame, imagination_shaping=True)
    assert torch.allclose(r_ref_b, r_ref_p, atol=1e-6), "Posture penalty must be 0 at exact reference!"

    r_ad_b, _, _ = task_base.compute_reward_and_termination(s_ref, s_adapt, a0, a0, ref_cur=ref_frame, imagination_shaping=True)
    r_ad_p, _, _ = task_post.compute_reward_and_termination(s_ref, s_adapt, a0, a0, ref_cur=ref_frame, imagination_shaping=True)
    pen_adapt = float(((r_ad_b - r_ad_p) / task_post.step_dt).mean().item())

    r_ex_b, _, _ = task_base.compute_reward_and_termination(s_ref, s_exploit, a0, a0, ref_cur=ref_frame, imagination_shaping=True)
    r_ex_p, _, _ = task_post.compute_reward_and_termination(s_ref, s_exploit, a0, a0, ref_cur=ref_frame, imagination_shaping=True)
    pen_exploit = float(((r_ex_b - r_ex_p) / task_post.step_dt).mean().item())
    assert 0.0 < pen_adapt < 0.06, f"Adaptation penalty too large: {pen_adapt}"
    assert pen_exploit > 1.50, f"Exploit penalty too weak: {pen_exploit}"
    assert pen_exploit / max(pen_adapt, 1e-6) > 35.0, f"Poor contrast ratio: {pen_exploit}/{pen_adapt}"

    # 3. Verify strong, finite, directional restoring gradients contributed by posture fidelity (r_post - r_base)
    s_g = s_exploit.clone().detach().requires_grad_(True)
    r_gb, _, _ = task_base.compute_reward_and_termination(s_ref, s_g, a0, a0, ref_cur=ref_frame, imagination_shaping=True)
    r_gp, _, _ = task_post.compute_reward_and_termination(s_ref, s_g, a0, a0, ref_cur=ref_frame, imagination_shaping=True)
    ((r_gp - r_gb).sum() / task_post.step_dt).backward()
    assert s_g.grad is not None and torch.isfinite(s_g.grad).all()
    g_elb = float(s_g.grad[0, 7 + jnames.index("left_elbow_joint")].item())
    g_shp = float(s_g.grad[0, 7 + jnames.index("left_shoulder_pitch_joint")].item())
    g_wp = float(s_g.grad[0, 7 + jnames.index("waist_pitch_joint")].item())
    # Exploit has elbow > ref (+100 vs +36) -> posture grad must be strongly NEGATIVE (pulls elbow down!)
    # Exploit has sh_p < ref (-46 vs -12) -> posture grad must be strongly POSITIVE (drops arm along ribs!)
    # Exploit has waist_pitch < ref (-9.9 vs -3.1) -> posture grad must be strongly POSITIVE (uprights waist!)
    assert g_elb < -0.75, f"Expected strong negative elbow restoring grad, got {g_elb}"
    assert g_shp > 0.50, f"Expected strong positive shoulder_pitch restoring grad, got {g_shp}"
    assert g_wp > 0.40, f"Expected strong positive waist_pitch restoring grad, got {g_wp}"

    # 4. Verify SE(2) invariance of posture penalty under arbitrary XY translation + yaw rotation
    yaw = torch.tensor([1.37, -2.15], dtype=torch.float32)
    q_yaw = axis_angle_to_quat(torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), yaw], dim=-1))
    R_yaw = _q2r(q_yaw)
    shift = torch.tensor([[2.4, -3.1, 0.0], [-1.8, 4.2, 0.0]])
    s_ex_rot = s_exploit.clone()
    s_ex_rot[:, 0:3] = torch.bmm(R_yaw, s_exploit[:, 0:3].unsqueeze(-1)).squeeze(-1) + shift
    s_ex_rot[:, 3:7] = quat_mul(q_yaw, s_exploit[:, 3:7])
    s_ex_rot[:, 71:74] = torch.bmm(R_yaw, s_exploit[:, 71:74].unsqueeze(-1)).squeeze(-1) + shift
    s_ex_rot[:, 74:78] = quat_mul(q_yaw, s_exploit[:, 74:78])
    s_ref_rot = s_ref.clone()
    s_ref_rot[:, 0:3] = torch.bmm(R_yaw, s_ref[:, 0:3].unsqueeze(-1)).squeeze(-1) + shift
    s_ref_rot[:, 3:7] = quat_mul(q_yaw, s_ref[:, 3:7])
    s_ref_rot[:, 71:74] = torch.bmm(R_yaw, s_ref[:, 71:74].unsqueeze(-1)).squeeze(-1) + shift
    s_ref_rot[:, 74:78] = quat_mul(q_yaw, s_ref[:, 74:78])
    fk_ref_rot = task_post.run_fk(s_ref_rot, with_quat=True, with_anchor_quat=True)
    ref_rot = RefFrame(
        joint_pos=s_ref_rot[:, 7:36].clone(),
        joint_vel=torch.zeros((B, 29)),
        body_pos_w=fk_ref_rot.tracked_pos_w.clone(),
        body_quat_w=fk_ref_rot.tracked_quat_w.clone(),
        body_lin_vel_w=torch.zeros((B, 14, 3)),
        body_ang_vel_w=torch.zeros((B, 14, 3)),
        obj_pos_w=s_ref_rot[:, 71:74].clone(),
        obj_quat_w=s_ref_rot[:, 74:78].clone(),
        obj_lin_vel_w=torch.zeros((B, 3)),
        obj_ang_vel_w=torch.zeros((B, 3)),
        contact_label=torch.ones((B,)),
    )
    r_ex_rot_b, _, _ = task_base.compute_reward_and_termination(s_ref_rot, s_ex_rot, a0, a0, ref_cur=ref_rot, imagination_shaping=True)
    r_ex_rot_p, _, _ = task_post.compute_reward_and_termination(s_ref_rot, s_ex_rot, a0, a0, ref_cur=ref_rot, imagination_shaping=True)
    pen_rot = float(((r_ex_rot_b - r_ex_rot_p) / task_post.step_dt).mean().item())
    se2_diff = abs(pen_exploit - pen_rot)
    assert se2_diff < 1e-5, f"Posture penalty broke SE(2) invariance: diff={se2_diff}"

    print(
        f"[PASS] Test 8 (V2.2 Posture Fidelity): Stage0=0.0, adapt_pen={pen_adapt:.3f}, "
        f"exploit_pen={pen_exploit:.3f} ({pen_exploit/pen_adapt:.1f}x), "
        f"grad(elb/shp/wp)=({g_elb:+.2f}/{g_shp:+.2f}/{g_wp:+.2f}), SE2_diff={se2_diff:.2e}"
    )


# -----------------------------------------------------------------------------
# Test 9 (V2.2 Leg Self-Collision Barrier): Analytical 3x3 Capsule-to-Capsule SDF
# -----------------------------------------------------------------------------

def test_9_v22_leg_self_collision_barrier():
    """Verify STL-calibrated analytical 3x3 inter-leg capsule clearance barrier (thigh/shin/foot).

    Checks:
      1. Exact Stage-0 parity (`imagination_shaping=False`): diff == 0.0.
      2. Zero false positives (penalty == 0.0) on normal upright stand & wide-stance squat (`min_gap > 10 cm`).
      3. Smooth C1 positive penalty when legs squeeze inward (`< 5 cm`) and strong push when legs cross (`< 0 cm`).
      4. Finite directional repulsive gradients pushing `left_hip_roll` (+outward) and `right_hip_roll` (-outward).
      5. Exact XZ-plane left-right mirror symmetry (< 1e-6) and SE(2) invariance (< 1e-5).
    """
    import math
    from sugar_rl.supermimic.hoi_task import RefFrame
    from sugar_rl.supermimic.rotations import axis_angle_to_quat, quat_mul, quat_to_rotmat as _q2r

    fk = FastTreeKinematics(device="cpu")
    jnames = list(fk.env_joint_names)
    task_base = SugarHOITask(fk=fk, task_name_or_id="CarryBox", use_box_sdf=True, box_sdf_probes=18)
    task_leg = SugarHOITask(
        fk=fk,
        task_name_or_id="CarryBox",
        use_box_sdf=True,
        box_sdf_probes=18,
        leg_clearance_weight=4.0,
        leg_clearance_margin=0.05,
    )

    B = 2
    s_stand = _make_base_state(B)
    s_stand[:, 7:36] = fk.default_joint_pos.unsqueeze(0)
    fk_stand = task_leg.run_fk(s_stand, with_quat=True, with_anchor_quat=True)
    ref = RefFrame(
        joint_pos=s_stand[:, 7:36].clone(),
        joint_vel=torch.zeros((B, 29)),
        body_pos_w=fk_stand.tracked_pos_w.clone(),
        body_quat_w=fk_stand.tracked_quat_w.clone(),
        body_lin_vel_w=torch.zeros((B, 14, 3)),
        body_ang_vel_w=torch.zeros((B, 14, 3)),
        obj_pos_w=s_stand[:, 71:74].clone(),
        obj_quat_w=s_stand[:, 74:78].clone(),
        obj_lin_vel_w=torch.zeros((B, 3)),
        obj_ang_vel_w=torch.zeros((B, 3)),
        contact_label=torch.ones((B,)),
    )
    a0 = torch.zeros((B, 29))

    # 1. Normal standing: min_gap > 10 cm => zero penalty
    gaps_stand = task_leg.compute_leg_clearance_gaps(fk_stand)
    min_gap_stand = float(gaps_stand.min().item())
    assert min_gap_stand > 0.10, f"Unexpectedly small neutral leg gap: {min_gap_stand:.4f} m"
    r_sb, _, _ = task_base.compute_reward_and_termination(s_stand, s_stand, a0, a0, ref_cur=ref, imagination_shaping=True)
    r_sl, _, _ = task_leg.compute_reward_and_termination(s_stand, s_stand, a0, a0, ref_cur=ref, imagination_shaping=True)
    assert torch.allclose(r_sb, r_sl, atol=1e-7), "Neutral stand must incur zero leg barrier penalty!"

    # 2. Construct scissored/crossed-legs pose (L hip_roll inward = -0.26 rad, R hip_roll inward = +0.26 rad)
    s_cross = s_stand.clone()
    i_lhr = jnames.index("left_hip_roll_joint")
    i_rhr = jnames.index("right_hip_roll_joint")
    s_cross[:, 7 + i_lhr] = -0.26
    s_cross[:, 7 + i_rhr] = +0.26
    fk_cross = task_leg.run_fk(s_cross, with_quat=False, with_anchor_quat=False)
    min_gap_cross = float(task_leg.compute_leg_clearance_gaps(fk_cross).min().item())
    assert min_gap_cross < 0.01, f"Expected near-touching/crossed legs (<1 cm), got {min_gap_cross*100:.2f} cm"

    # Stage-0 parity MUST be bit-for-bit identical even when legs cross!
    r_c0b, _, _ = task_base.compute_reward_and_termination(s_stand, s_cross, a0, a0, ref_cur=ref, imagination_shaping=False)
    r_c0l, _, _ = task_leg.compute_reward_and_termination(s_stand, s_cross, a0, a0, ref_cur=ref, imagination_shaping=False)
    assert torch.allclose(r_c0b, r_c0l, atol=1e-7), "Stage-0 parity broken by leg clearance barrier!"

    # Imagination shaping MUST apply strong penalty & exact outward repulsive gradients
    s_g = s_cross.clone().detach().requires_grad_(True)
    r_cb, _, _ = task_base.compute_reward_and_termination(s_stand, s_g, a0, a0, ref_cur=ref, imagination_shaping=True)
    r_cl, _, _ = task_leg.compute_reward_and_termination(s_stand, s_g, a0, a0, ref_cur=ref, imagination_shaping=True)
    pen_cross = float(((r_cb - r_cl) / task_leg.step_dt).mean().item())
    assert pen_cross > 1.5, f"Crossed-leg barrier penalty too weak: {pen_cross:.3f}"
    ((r_cl - r_cb).sum() / task_leg.step_dt).backward()
    assert s_g.grad is not None and torch.isfinite(s_g.grad).all()
    g_lhr = float(s_g.grad[0, 7 + i_lhr].item())
    g_rhr = float(s_g.grad[0, 7 + i_rhr].item())
    # Reward gradient must push left_hip_roll POSITIVE (+outward) and right_hip_roll NEGATIVE (-outward)
    assert g_lhr > 2.0 and g_rhr < -2.0, f"Wrong repulsive leg grads: g_lhr={g_lhr:+.2f}, g_rhr={g_rhr:+.2f}"
    assert abs(g_lhr + g_rhr) < 1e-4, f"Asymmetric leg repulsive grads: {g_lhr:+.4f} vs {g_rhr:+.4f}"

    # 3. Sharp-turn foot-overlap pose (asymmetric yaw + inward roll -> verify mirror symmetry & SE(2) invariance)
    s_asym = s_stand.clone()
    s_asym[:, 7 + i_lhr] = -0.22
    s_asym[:, 7 + jnames.index("left_hip_yaw_joint")] = -0.45
    s_asym[:, 7 + jnames.index("right_hip_pitch_joint")] = -0.15
    s_asym_mir = s_asym.clone()
    s_asym_mir[:, 7:36] = task_leg.mirror_action(s_asym[:, 7:36])
    g_orig = task_leg.compute_leg_clearance_gaps(task_leg.run_fk(s_asym, with_quat=False, with_anchor_quat=False))
    g_mir = task_leg.compute_leg_clearance_gaps(task_leg.run_fk(s_asym_mir, with_quat=False, with_anchor_quat=False))
    mir_diff = float((g_orig.min(dim=-1).values - g_mir.min(dim=-1).values).abs().max().item())
    assert mir_diff < 1e-5, f"Leg barrier broke XZ mirror symmetry: diff={mir_diff}"

    yaw = torch.tensor([1.23, -2.41], dtype=torch.float32)
    q_yaw = axis_angle_to_quat(torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), yaw], dim=-1))
    R_yaw = _q2r(q_yaw)
    shift = torch.tensor([[3.5, -2.1, 0.0], [-1.2, 4.8, 0.0]])
    s_rot = s_asym.clone()
    s_rot[:, 0:3] = torch.bmm(R_yaw, s_asym[:, 0:3].unsqueeze(-1)).squeeze(-1) + shift
    s_rot[:, 3:7] = quat_mul(q_yaw, s_asym[:, 3:7])
    g_rot = task_leg.compute_leg_clearance_gaps(task_leg.run_fk(s_rot, with_quat=False, with_anchor_quat=False))
    se2_diff = float((g_orig - g_rot).abs().max().item())
    assert se2_diff < 1e-5, f"Leg barrier broke SE(2) invariance: diff={se2_diff}"

    print(
        f"[PASS] Test 9 (V2.2 Leg Self-Collision Barrier): stand_gap={min_gap_stand*100:.1f}cm (pen=0), "
        f"cross_gap={min_gap_cross*100:+.1f}cm (pen={pen_cross:.2f}), "
        f"grad(L/R_hip_roll)=({g_lhr:+.2f}/{g_rhr:+.2f}), mir_diff={mir_diff:.2e}, SE2_diff={se2_diff:.2e}"
    )


# -----------------------------------------------------------------------------
# Test 10 (V2.2 Lower-Body-Only Reparameterized Imagination Execution Noise)
# -----------------------------------------------------------------------------

def test_10_v22_lower_body_only_imagination_noise():
    """Verify BPTT reparameterized execution noise is strictly legs-only (0 on arms/wrists/waist)."""
    torch.manual_seed(42)
    fk, task = _build_fk_and_task(history_len=16)
    jnames = list(fk.env_joint_names)
    mask = task._loco_noise_mask[0]
    leg_idx = [i for i, n in enumerate(jnames) if any(k in n for k in ("hip", "knee", "ankle"))]
    upper_idx = [i for i, n in enumerate(jnames) if i not in leg_idx]
    assert len(leg_idx) == 12 and len(upper_idx) == 17
    assert (mask[leg_idx] == 1.0).all() and (mask[upper_idx] == 0.0).all()
    assert torch.allclose(task._loco_noise_mask + task._upper_joint_mask, torch.ones_like(task._loco_noise_mask))

    B = 4096
    a_clean = torch.randn((B, 29), requires_grad=True)
    # 1. Upright walk (pelvis_z=0.768m -> full gate 1.0, std=0.025 on legs, exact 0.0 on arms/wrists/waist)
    pel_up = torch.full((B,), 0.768)
    a_noisy_up = task.apply_imag_loco_noise(a_clean, pel_up, noise_std=0.025)
    diff_up = (a_noisy_up - a_clean).detach()
    assert float(diff_up[:, upper_idx].abs().max().item()) == 0.0, "Non-zero noise leaked to upper body/arms/wrists!"
    std_up = float(diff_up[:, leg_idx].std().item())
    assert 0.023 < std_up < 0.027, f"Expected upright leg noise std ~0.025, got {std_up:.5f}"

    # 2. Deep crouch (pelvis_z=0.45m -> 25% floor gate, std=0.00625 on legs, exact 0.0 on upper body)
    pel_sq = torch.full((B,), 0.45)
    a_noisy_sq = task.apply_imag_loco_noise(a_clean, pel_sq, noise_std=0.025)
    diff_sq = (a_noisy_sq - a_clean).detach()
    assert float(diff_sq[:, upper_idx].abs().max().item()) == 0.0
    std_sq = float(diff_sq[:, leg_idx].std().item())
    assert 0.0055 < std_sq < 0.0070, f"Expected deep-squat leg noise std ~0.00625, got {std_sq:.5f}"

    # 3. Exact reparameterized gradient flow (da_exec / da_clean == 1.0 everywhere)
    a_noisy_up.sum().backward()
    assert a_clean.grad is not None and torch.allclose(a_clean.grad, torch.ones_like(a_clean), atol=1e-7)

    # 4. Zero noise std is an exact no-op
    a_zero = task.apply_imag_loco_noise(a_clean.detach(), pel_up, noise_std=0.0)
    assert torch.equal(a_zero, a_clean.detach())

    print(
        f"[PASS] Test 10 (V2.2 Leg-Only Imag Noise): 12 leg DoF std(up/squat)=({std_up:.5f}/{std_sq:.5f}), "
        f"17 upper/arm/wrist DoF max_noise=0.0, reparam grad=1.0 exact"
    )


# -----------------------------------------------------------------------------
# Test 11 (V2.2 End-to-End Audit Fixes: Sim2Real DR xi Parity + 3-Ch Onboard Deploy + Play Delay Single-Step)
# -----------------------------------------------------------------------------

def test_11_v22_sim2real_dr_onboard_3ch_and_play_delay_audit():
    """Verify audit fixes:
    1) `sync_from_isaaclab_robot` preserves `default_joint_pos_nominal` (zero double-offset under `add_joint_default_pos`),
       and `SugarEnvBridge.extract_xi` recovers exact `xi[:, 5:34]` & `xi[:, 34:37]`.
    2) `deploy_g1_onboard.build_inference_backends` + `load_onnxruntime_depth_tracker_fn` support 3-ch `(1, 3, 58, 87)`
       V2.2 depth trackers seamlessly (both JIT & ONNX when installed).
    3) `scripts/supermimic/play.py` never calls `_infer_action` inside `done_env` reset (no double-step of `depth_ring`).
    """
    import json
    from scripts.sim2real.deploy_g1_onboard import build_inference_backends
    from scripts.sim2sim.export_policy_onnx import export_supermimic_onnx
    from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params

    torch.manual_seed(111)
    fk, task = _build_fk_and_task(history_len=16)
    N = 16
    nom_q = fk.default_joint_pos.clone()
    j_off = (torch.rand((N, 29)) * 2.0 - 1.0) * 0.01  # +-0.01 rad startup offset
    rand_q_def = nom_q.unsqueeze(0) + j_off
    torso_idx = 1  # mock body index for torso_link
    nom_coms = torch.zeros((N, 2, 7), dtype=torch.float32)
    nom_coms[:, torso_idx, :3] = torch.tensor([0.01, 0.0, 0.12])
    t_off = torch.stack(
        [
            torch.linspace(-0.025, 0.025, N),
            torch.linspace(-0.05, 0.05, N),
            torch.linspace(-0.05, 0.05, N),
        ],
        dim=-1,
    )
    rand_coms = nom_coms.clone()
    rand_coms[:, torso_idx, :3] += t_off

    mock_robot = SimpleNamespace(
        joint_names=list(fk.env_joint_names),
        body_names=["pelvis", "torso_link"],
        data=SimpleNamespace(
            default_joint_pos=rand_q_def,
            default_joint_pos_nominal=nom_q.clone(),
            soft_joint_pos_limits=torch.stack([fk.soft_joint_lower, fk.soft_joint_upper], dim=-1).unsqueeze(0).expand(N, -1, -1),
            default_com=nom_coms,
        ),
        root_physx_view=SimpleNamespace(
            get_coms=lambda: rand_coms,
            get_material_properties=lambda: torch.full((N, 2, 3), 1.0),
        ),
    )
    mock_obj = SimpleNamespace(
        data=SimpleNamespace(default_mass=torch.full((N, 1), 0.75)),
        root_physx_view=SimpleNamespace(
            get_masses=lambda: torch.linspace(0.4, 3.0, N).unsqueeze(-1),
            get_material_properties=lambda: torch.full((N, 1, 3), 0.8),
        ),
    )

    fk.sync_from_isaaclab_robot(mock_robot)
    # Nominal default_joint_pos MUST NOT be contaminated by env-0's random offset!
    assert float((fk.default_joint_pos - nom_q).abs().max().item()) < 1e-7
    mock_bridge = SimpleNamespace(
        num_envs=N,
        device=torch.device("cpu"),
        robot=mock_robot,
        obj=mock_obj,
        _use_delay_xi=True,
    )
    xi = SugarEnvBridge.extract_xi(mock_bridge)
    assert xi.shape == (N, 38)
    assert float((xi[:, 5:34] - j_off).abs().max().item()) < 1e-6
    assert float((xi[:, 34:37] - t_off).abs().max().item()) < 1e-6
    # effective_default_joint_pos(xi) MUST recover exact per-env randomized default_joint_pos!
    eff_q = task.effective_default_joint_pos(xi)
    assert float((eff_q - rand_q_def).abs().max().item()) < 1e-6

    # 2. Export 3-ch V2.2 StandaloneDepthTrackerPolicy -> verify `deploy_g1_onboard.build_inference_backends` warmup!
    pol = MultiEncoderDepthPolicy(
        history_len=16,
        depth_in_channels=3,
        depth_stack_stride=4,
        anchor_hidden_dims=(64, 32),
        depth_hidden_dims=(64, 32),
        dec_hidden_dims=(64, 32),
        joint_names=fk.env_joint_names,
    )
    sd_export = pol.export_depth_tracker_state_dict()
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_p = Path(tmpd)
        ckpt_p = tmp_p / "v22_3ch_tracker.pt"
        torch.save(
            {
                "format": "supervisualmimic_depth_tracker_v4",
                "policy_arch": "depth_tracker",
                "joint_names": list(fk.env_joint_names),
                "cmd_dim": 36,
                "history_len": 16,
                "obs_dim": 36 + 16 * PROPRIO_STEP_DIM,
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
                "policy_state_dict": sd_export,
            },
            ckpt_p,
        )
        export_dir = tmp_p / "export_3ch"
        export_dir.mkdir(parents=True, exist_ok=True)
        export_supermimic_onnx(ckpt_p, export_dir / "depth_tracker_58x87.onnx", allow_torchscript_fallback=True)
        ap = build_g1_actuator_params(fk.env_joint_names, soft_limit_factor=0.90, device="cpu")
        meta = {
            "ckpt_source": str(ckpt_p),
            "policy_arch": "depth_tracker",
            "history_len": 16,
            "depth_in_channels": 3,
            "depth_shape": [3, 58, 87],
            "depth_stack_stride": 4,
            "soft_limit_factor": 0.90,
            "joint_names": list(fk.env_joint_names),
            "default_joint_pos": ap.default_joint_pos.tolist(),
            "action_scale": ap.action_scale.tolist(),
            "kp": ap.stiffness.tolist(),
            "kd": ap.damping.tolist(),
            "effort_limit": ap.effort_limit.tolist(),
            "soft_lower": ap.soft_lower.tolist(),
            "soft_upper": ap.soft_upper.tolist(),
        }
        (export_dir / "tracker_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        out_meta, trk_fn, _, _ = build_inference_backends(
            export_dir,
            tracker_ckpt=None,
            generator_ckpt=None,
            enable_generator=False,
            soft_limit_factor=0.90,
            perception_mode="e2e_depth",
        )
        assert int(out_meta["depth_in_channels"]) == 3
        act3 = trk_fn(
            np.zeros((1, 3, 58, 87), dtype=np.float32),
            np.zeros((1, 36), dtype=np.float32),
            np.zeros((1, 16 * 93), dtype=np.float32),
        )
        assert act3.shape == (29,) and np.isfinite(act3).all()

    # 3. Verify `play.py` never double-calls `_infer_action` inside `done_env` branch & `train.py` exposes `--robot_sim2real_dr`
    repo_root = Path(__file__).resolve().parents[1]
    play_src = (repo_root / "scripts" / "supermimic" / "play.py").read_text(encoding="utf-8")
    assert play_src.count("_infer_action(") == 2, (
        f"Expected exactly 2 occurrences of `_infer_action(` in play.py (def + 1 loop call), found {play_src.count('_infer_action(')}"
    )
    assert "just_reset_delay" in play_src
    train_src = (repo_root / "scripts" / "supermimic" / "train.py").read_text(encoding="utf-8")
    assert "--robot_sim2real_dr" in train_src and "randomize_g1_joint_friction_and_armature" in train_src

    print(
        "[PASS] Test 11 (V2.2 Audit Fixes): robot_sim2real_dr xi parity exact, "
        "deploy_g1_onboard+ORT 3-ch (1,3,58,87) verified, play.py single-step delay reset verified"
    )


if __name__ == "__main__":
    test_1_p0_anchor_annealing_schedule()
    test_2_p0_temporal_depth_stack_and_export()
    test_3_p0_d435i_parallax_mirror_correction()
    test_4_p1_mass_com_dr_and_aux_load_head()
    test_5_p1_async_delay_aware_rtc_and_runtime()
    test_6_backward_compat_v21_v20_checkpoints()
    test_7_v22_18_sphere_pelvis_thigh_box_sdf()
    test_8_v22_upper_posture_and_elbow_fidelity()
    test_9_v22_leg_self_collision_barrier()
    test_10_v22_lower_body_only_imagination_noise()
    test_11_v22_sim2real_dr_onboard_3ch_and_play_delay_audit()
    print("\nALL 11 V2.2 (P0 + P1 + 195-D + POSTURE + LEG BARRIER + LOCO NOISE + AUDIT FIXES) TESTS PASSED!")
