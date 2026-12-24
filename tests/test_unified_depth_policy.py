"""Unit & End-to-End Integration Tests for Phase 3 (WM 6-DoF Box SDF + Delay xi) &
Phase 4 (SuperVisualMimic Unified Anchor+Depth Policy & Trainer).
"""

from __future__ import annotations

import math
import pathlib
import sys
import tempfile

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_rl"))
sys.path.insert(0, str(REPO_ROOT))

from sugar_rl.supermimic import (  # noqa: E402
    CONTACT_DIM,
    FastTreeKinematics,
    G1_29DOF_SDK_JOINT_NAMES,
    HOIReplayBuffer,
    JointWorldModel,
    MultiEncoderDepthPolicy,
    PRIVILEGED_OBS_DIM,
    PROPRIO_STEP_DIM,
    RefFrame,
    RefFutureWindow,
    SDIM,
    StandaloneDepthTrackerPolicy,
    SugarHOITask,
    SuperMimicTrainCfg,
    SuperMimicTrainer,
    WM_STATE_FEAT_SDF_DIM,
    XI_DELAY_DIM,
    load_supermimic_policy,
)
from sugar_rl.supermimic.rotations import quat_normalize  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_dummy_state(B: int, fk: FastTreeKinematics, device: torch.device) -> torch.Tensor:
    rp = torch.tensor([[0.0, 0.0, 0.76]], device=device).expand(B, -1).clone()
    rq = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(B, -1).clone()
    q = fk.default_joint_pos.to(device).unsqueeze(0).expand(B, -1).clone()
    rv = torch.zeros((B, 3), device=device)
    rw = torch.zeros((B, 3), device=device)
    qd = torch.zeros((B, 29), device=device)
    op = torch.tensor([[0.55, 0.0, 0.14]], device=device).expand(B, -1).clone()
    oq = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(B, -1).clone()
    ov = torch.zeros((B, 3), device=device)
    ow = torch.zeros((B, 3), device=device)
    return SugarHOITask.pack_state(rp, rq, q, rv, rw, qd, op, oq, ov, ow)


def test_1_box_sdf_and_wm_183_xi38() -> None:
    fk = FastTreeKinematics(env_joint_names=G1_29DOF_SDK_JOINT_NAMES, device=DEVICE)
    task = SugarHOITask(fk, "CarryBox", use_box_sdf=True, history_len=10)
    assert task.wm_state_feat_dim == WM_STATE_FEAT_SDF_DIM == 183

    B = 8
    s = _make_dummy_state(B, fk, DEVICE).requires_grad_(True)
    # Put box right on wrist/knee/forefoot for slices of batch to stress-test zero-distance gradient safety!
    fk0 = task.run_fk(s.detach(), with_quat=False, with_anchor_quat=False)
    s_mod_val = s.detach().clone()
    s_mod_val[:2, 71:74] = fk0.tracked_pos_w[:2, 10]   # Exact overlap with left wrist_yaw
    s_mod_val[2:4, 71:74] = fk0.tracked_pos_w[2:4, 2]  # Exact overlap with left knee
    s_mod_val[4:6, 71:74] = fk0.tracked_pos_w[4:6, 3]  # Exact overlap with left ankle/foot
    s_mod = s_mod_val.requires_grad_(True)

    feat = task.state_features(s_mod)
    assert feat.shape == (B, 183), f"Expected (8, 183), got {tuple(feat.shape)}"
    assert torch.isfinite(feat).all(), "Non-finite WM SDF features!"

    # Verify lower-body probes (indices 7..14: knee, shin, forefoot, heel) react to box proximity and are SE(2)-invariant
    sdf_feat = feat[:, 123:].view(B, 15, 4)
    # Slice [2:4] has box on left knee -> left knee probe (idx 7) clearance must be negative (penetration)
    assert (sdf_feat[2:4, 7, 0] < 0.0).all(), f"Expected negative knee clearance, got {sdf_feat[2:4, 7, 0]}"
    # Slice [4:6] has box on left ankle -> left forefoot (idx 11) and heel (idx 13) clearance must be negative
    assert (sdf_feat[4:6, 11, 0] < 0.0).all(), f"Expected negative forefoot clearance, got {sdf_feat[4:6, 11, 0]}"
    assert (sdf_feat[4:6, 13, 0] < 0.0).all(), f"Expected negative heel clearance, got {sdf_feat[4:6, 13, 0]}"

    # Check exact SE(2) invariance (arbitrary XY translation + yaw rotation of robot & box together)
    with torch.no_grad():
        s_se2 = s_mod_val.clone()
        dyaw = 1.234
        c, sn = math.cos(dyaw), math.sin(dyaw)
        R_z = torch.tensor([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]], device=DEVICE)
        q_z = torch.tensor([[math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)]], device=DEVICE).expand(B, -1)
        shift = torch.tensor([[2.5, -1.7, 0.0]], device=DEVICE)
        from sugar_rl.supermimic.rotations import quat_mul
        s_se2[:, 0:3] = (s_se2[:, 0:3] @ R_z.T) + shift
        s_se2[:, 3:7] = quat_mul(q_z, s_se2[:, 3:7])
        s_se2[:, 36:39] = s_se2[:, 36:39] @ R_z.T
        s_se2[:, 39:42] = s_se2[:, 39:42] @ R_z.T
        s_se2[:, 71:74] = (s_se2[:, 71:74] @ R_z.T) + shift
        s_se2[:, 74:78] = quat_mul(q_z, s_se2[:, 74:78])
        s_se2[:, 78:81] = s_se2[:, 78:81] @ R_z.T
        s_se2[:, 81:84] = s_se2[:, 81:84] @ R_z.T
        feat_se2 = task.state_features(s_se2)
        se2_err = (feat.detach() - feat_se2).abs().max().item()
        assert se2_err < 1e-4, f"15-sphere Box SDF broke SE(2) invariance! max_err={se2_err}"

    feat.sum().backward()
    assert s_mod.grad is not None and torch.isfinite(s_mod.grad).all(), "NaN gradient in 6-DoF box SDF!"
    # Confirm non-zero gradient flows into leg joints (hip/knee/ankle, indices 7..19 in s_flat)
    leg_grad_norm = s_mod.grad[:, 7:19].abs().sum().item()
    assert leg_grad_norm > 0.0, f"Expected non-zero SDF gradient on leg joints, got {leg_grad_norm}"

    wm = JointWorldModel(state_feat_dim=WM_STATE_FEAT_SDF_DIM, xi_dim=XI_DELAY_DIM).to(DEVICE)
    act = torch.randn(B, 29, device=DEVICE) * 0.1
    xi38 = torch.zeros(B, XI_DELAY_DIM, device=DEVICE)
    xi38[:, 37] = 0.5
    s_next, c_logits = wm.step(task, s_mod.detach(), act, xi38, prev_raw_action=act)
    assert s_next.shape == (B, SDIM) and c_logits.shape == (B, CONTACT_DIM)
    assert torch.isfinite(s_next).all() and torch.isfinite(c_logits).all()
    print(f"[PASS] Test 1: 15-sphere full-body Box SDF (183-D, SE2_err={se2_err:.2e}, leg_grad={leg_grad_norm:.2f}) + Delay xi (38-D)")


def test_2_multi_encoder_latent_bc_isolation_and_onnx() -> None:
    fk = FastTreeKinematics(env_joint_names=G1_29DOF_SDK_JOINT_NAMES, device=DEVICE)
    pol = MultiEncoderDepthPolicy(
        priv_obs_dim=PRIVILEGED_OBS_DIM,
        cmd_dim=36,
        history_len=10,
        action_dim=29,
        default_joint_pos=fk.default_joint_pos,
        action_scale=fk.action_scale,
        joint_names=G1_29DOF_SDK_JOINT_NAMES,
    ).to(DEVICE)

    B = 8
    a_n = 4
    d_n = B - a_n
    obs_priv = torch.randn(B, PRIVILEGED_OBS_DIM, device=DEVICE, requires_grad=True)
    prop_hist = torch.randn(B, 10 * PROPRIO_STEP_DIM, device=DEVICE, requires_grad=True)
    depth_d = torch.randn(d_n, 1, 58, 87, device=DEVICE)
    cmd_d = torch.randn(d_n, 36, device=DEVICE)

    pol.update_unified_rms(obs_priv=obs_priv.detach(), cmd_36=cmd_d, proprio_hist=prop_hist.detach())

    # 1. Verify strict gradient isolation of Latent BC (ONLY depth_encoder receives grad; anchor_encoder & prop_hist get ZERO!)
    pol.zero_grad()
    _, _, lbc = pol.forward_unified(obs_priv, depth_d, cmd_d, prop_hist, anchor_count=a_n, compute_latent_bc=True)
    assert lbc[:a_n].abs().max().item() == 0.0
    assert lbc[a_n:].mean().item() > 0.0
    lbc[a_n:].mean().backward()

    anc_grad_norm = sum(p.grad.abs().sum().item() for p in pol.anchor_encoder.parameters() if p.grad is not None)
    dec_grad_norm = sum(p.grad.abs().sum().item() for p in pol.shared_decoder.parameters() if p.grad is not None)
    cnn_grad_norm = sum(p.grad.abs().sum().item() for p in pol.depth_encoder.cnn.parameters() if p.grad is not None)
    assert anc_grad_norm == 0.0, f"AnchorEncoder leaked grad from Latent BC: {anc_grad_norm}"
    assert dec_grad_norm == 0.0, f"SharedDecoder leaked grad from Latent BC: {dec_grad_norm}"
    assert cnn_grad_norm > 0.0, "DepthGoalEncoder CNN received zero grad from Latent BC!"
    assert prop_hist.grad is None or prop_hist.grad.abs().max().item() == 0.0, "Latent BC leaked grad into proprio_hist!"

    # 2. Verify full BPTT + Latent BC trains all 3 components cleanly
    pol.zero_grad()
    a_mean, _, lbc2 = pol.forward_unified(obs_priv.detach(), depth_d, cmd_d, prop_hist.detach(), anchor_count=a_n)
    (a_mean.pow(2).mean() + 0.25 * lbc2[a_n:].mean()).backward()
    assert sum(p.grad.abs().sum().item() for p in pol.anchor_encoder.parameters() if p.grad is not None) > 0.0
    assert sum(p.grad.abs().sum().item() for p in pol.depth_encoder.parameters() if p.grad is not None) > 0.0
    assert sum(p.grad.abs().sum().item() for p in pol.shared_decoder.parameters() if p.grad is not None) > 0.0

    # 3. Verify StandaloneDepthTrackerPolicy export parity & ONNX roundtrip
    pol.eval()
    standalone = StandaloneDepthTrackerPolicy(
        cmd_dim=36,
        history_len=10,
        action_dim=29,
        default_joint_pos=fk.default_joint_pos,
        action_scale=fk.action_scale,
        joint_names=G1_29DOF_SDK_JOINT_NAMES,
    ).to(DEVICE)
    standalone.load_state_dict(pol.export_depth_tracker_state_dict(), strict=True)
    standalone.eval()

    with torch.no_grad():
        y_multi = pol.act_inference_depth(depth_d, cmd_d, prop_hist[a_n:].detach())
        y_stand = standalone.act_inference(depth_d, cmd_d, prop_hist[a_n:].detach())
    max_diff = float((y_multi - y_stand).abs().max().item())
    assert max_diff < 1e-6, f"Standalone depth tracker parity error: {max_diff}"

    # ONNX export + ONNXRuntime verification
    with tempfile.TemporaryDirectory() as tmpd:
        onnx_p = pathlib.Path(tmpd) / "depth_tracker.onnx"
        stand_cpu = standalone.cpu().eval()
        d_cpu = depth_d[:1].detach().cpu()
        c_cpu = cmd_d[:1].detach().cpu()
        p_cpu = prop_hist[a_n : a_n + 1].detach().cpu()
        torch.onnx.export(
            stand_cpu,
            (d_cpu, c_cpu, p_cpu),
            str(onnx_p),
            input_names=["depth_img", "cmd_36", "proprio_hist"],
            output_names=["action_29"],
            opset_version=17,
        )
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
            ort_out = sess.run(
                None,
                {
                    "depth_img": d_cpu.numpy(),
                    "cmd_36": c_cpu.numpy(),
                    "proprio_hist": p_cpu.numpy(),
                },
            )[0]
            pt_out = stand_cpu(d_cpu, c_cpu, p_cpu).detach().numpy()
            ort_err = float(np.max(np.abs(ort_out - pt_out)))
            assert ort_err < 1e-4, f"ONNXRuntime parity mismatch: {ort_err}"
            print(f"[PASS] Test 2: MultiEncoderDepthPolicy Latent BC isolation + Standalone & ONNX parity ({ort_err:.2e})")
        except ImportError:
            print("[PASS] Test 2: MultiEncoderDepthPolicy Latent BC isolation + Standalone parity (onnxruntime not installed)")


class _MockMotionRef:
    def __init__(self, fk: FastTreeKinematics, num_motions: int = 4, length: int = 80, device: torch.device = DEVICE):
        self.device = device
        self.future_frames = 8
        self.num_motions = num_motions
        self.lengths = torch.full((num_motions,), length, dtype=torch.long, device=device)
        s0 = _make_dummy_state(1, fk, device)
        fk0 = fk(
            s0[:, 0:3], s0[:, 3:7], s0[:, 7:36], s0[:, 36:39], s0[:, 39:42], s0[:, 42:71],
            with_quat=True, with_anchor_quat=True,
        )
        self.body_pos_w = fk0.tracked_pos_w.view(1, 1, 14, 3).expand(num_motions, length, 14, 3).contiguous()
        self.body_quat_w = fk0.tracked_quat_w.view(1, 1, 14, 4).expand(num_motions, length, 14, 4).contiguous()
        self.body_lin_vel_w = torch.zeros((num_motions, length, 14, 3), device=device)
        self.body_ang_vel_w = torch.zeros((num_motions, length, 14, 3), device=device)
        self.anchor_pos_w = self.body_pos_w[:, :, 7]
        self.anchor_quat_w = self.body_quat_w[:, :, 7]
        self.joint_pos = s0[:, 7:36].view(1, 1, 29).expand(num_motions, length, 29).contiguous()
        self.joint_vel = torch.zeros((num_motions, length, 29), device=device)
        self.obj_pos = s0[:, 71:74].view(1, 1, 3).expand(num_motions, length, 3).contiguous()
        self.obj_quat = s0[:, 74:78].view(1, 1, 4).expand(num_motions, length, 4).contiguous()
        self.obj_lin_vel = torch.zeros((num_motions, length, 3), device=device)
        self.obj_ang_vel = torch.zeros((num_motions, length, 3), device=device)
        self.contact_label = torch.ones((num_motions, length), device=device)

    def _clamp_t(self, m_ids: torch.Tensor, t_steps: torch.Tensor) -> torch.Tensor:
        return t_steps.clamp(min=0, max=self.lengths[0].item() - 1)

    def get_frame(self, m_ids: torch.Tensor, t_steps: torch.Tensor) -> RefFrame:
        t = self._clamp_t(m_ids, t_steps)
        return RefFrame(
            joint_pos=self.joint_pos[m_ids, t],
            joint_vel=self.joint_vel[m_ids, t],
            body_pos_w=self.body_pos_w[m_ids, t],
            body_quat_w=self.body_quat_w[m_ids, t],
            body_lin_vel_w=self.body_lin_vel_w[m_ids, t],
            body_ang_vel_w=self.body_ang_vel_w[m_ids, t],
            obj_pos_w=self.obj_pos[m_ids, t],
            obj_quat_w=self.obj_quat[m_ids, t],
            obj_lin_vel_w=self.obj_lin_vel[m_ids, t],
            obj_ang_vel_w=self.obj_ang_vel[m_ids, t],
            contact_label=self.contact_label[m_ids, t],
        )

    def get_future_window(self, m_ids: torch.Tensor, t_steps: torch.Tensor) -> RefFutureWindow:
        offs = torch.arange(self.future_frames, device=self.device).unsqueeze(0)
        t = (t_steps.unsqueeze(1) + offs).clamp(0, self.lengths[0].item() - 1)
        m = m_ids.unsqueeze(1).expand_as(t)
        return RefFutureWindow(
            joint_pos=self.joint_pos[m, t],
            joint_vel=self.joint_vel[m, t],
            anchor_pos_w=self.anchor_pos_w[m, t],
            anchor_quat_w=self.anchor_quat_w[m, t],
            obj_pos_w=self.obj_pos[m, t],
            obj_quat_w=self.obj_quat[m, t],
            obj_lin_vel_w=self.obj_lin_vel[m, t],
            obj_ang_vel_w=self.obj_ang_vel[m, t],
        )

    def is_done(self, m_ids: torch.Tensor, t_steps: torch.Tensor) -> torch.Tensor:
        return t_steps >= self.lengths[m_ids]


class _MockUnifiedBridge:
    def __init__(self, num_envs: int = 16, device: torch.device = DEVICE):
        self.device = device
        self.num_envs = num_envs
        self.fk = FastTreeKinematics(env_joint_names=G1_29DOF_SDK_JOINT_NAMES, device=device)
        self.task = SugarHOITask(self.fk, "CarryBox", use_box_sdf=True, history_len=10)
        self.motion_ref = _MockMotionRef(self.fk, device=device)
        self.s = _make_dummy_state(num_envs, self.fk, device)
        self.last_a = torch.zeros((num_envs, 29), device=device)
        self.m_id = torch.zeros((num_envs,), dtype=torch.long, device=device)
        self.t_step = torch.zeros((num_envs,), dtype=torch.long, device=device)
        self._refresh_obs()

    def _refresh_obs(self):
        rf = self.motion_ref.get_future_window(self.m_id, self.t_step)
        obs_p = self.task.build_privileged_obs(self.s, self.last_a, rf)
        self.current_obs_dict = {"policy": obs_p, "critic": obs_p}

    def extract_xi(self) -> torch.Tensor:
        xi = torch.zeros((self.num_envs, XI_DELAY_DIM), device=self.device)
        xi[:, 0:4] = 1.0
        xi[:, 4] = 1.0
        return xi

    def get_joint_state(self) -> torch.Tensor:
        return self.s.clone()

    def get_last_action(self) -> torch.Tensor:
        return self.last_a.clone()

    def get_motion_cursor(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.m_id.clone(), self.t_step.clone()

    def get_ground_truth_contacts(self) -> torch.Tensor:
        return torch.zeros((self.num_envs, CONTACT_DIM), device=self.device)

    def step(self, action: torch.Tensor):
        self.last_a = action.detach().clone()
        self.s = self.s.clone()
        self.s[:, 7:36] = self.s[:, 7:36] + 0.01 * action.detach()
        self.t_step = (self.t_step + 1) % 60
        dones = self.t_step == 0
        timeouts = dones.clone()
        pushed = torch.zeros_like(dones)
        rew = torch.ones((self.num_envs,), device=self.device)
        self._refresh_obs()
        return self.current_obs_dict, rew, dones, timeouts, pushed, {}


def test_3_unified_trainer_e2e_and_checkpoint() -> None:
    bridge = _MockUnifiedBridge(num_envs=16, device=DEVICE)
    with tempfile.TemporaryDirectory() as tmpd:
        cfg = SuperMimicTrainCfg(
            stage="unified_depth",
            policy_arch="multi_enc_depth",
            history_len=10,
            use_box_sdf=True,
            use_delay_xi=True,
            steps_per_env=8,
            replay_capacity=32,
            wm_seq_len=4,
            wm_updates_per_iter=2,
            wm_batch_size=16,
            policy_updates_per_iter=2,
            policy_batch_size=8,
            imagination_horizon=6,
            wm_warmup_iters=1,
            anchor_warmup_iters=2,  # iter 0: WM warmup, iter 1: 100% anchor, iter 2: 50/50 anchor+depth!
            anchor_mix_frac=0.50,
            latent_bc_weight=0.25,
            action_delay_prob=0.50,
            action_delay2_prob=0.25,
            depth_bg_boxes=2,
            compile_depth_camera=False,
            compile_models=False,
            enable_tensorboard=False,
            save_interval=2,
            actor_hidden_dims=(128, 64),
            depth_hidden_dims=(128, 64),
            wm_hidden_dims=(128, 128),
            critic_hidden_dims=(128, 64),
        )
        trainer = SuperMimicTrainer(bridge=bridge, log_dir=tmpd, cfg=cfg)
        final_ckpt = trainer.learn(max_iterations=3)
        assert final_ckpt.is_file(), f"Missing final ckpt {final_ckpt}"
        dt_ckpt = final_ckpt.with_name(f"{final_ckpt.stem}_depth_tracker.pt")
        assert dt_ckpt.is_file(), f"Missing auto-exported standalone depth tracker ckpt {dt_ckpt}"

        # Verify loading both unified & standalone checkpoints
        loaded_unified = load_supermimic_policy(final_ckpt, device=DEVICE)
        loaded_dt = load_supermimic_policy(dt_ckpt, device=DEVICE)
        assert isinstance(loaded_unified, MultiEncoderDepthPolicy)
        assert isinstance(loaded_dt, StandaloneDepthTrackerPolicy)

        d_img = torch.randn(2, 1, 58, 87, device=DEVICE)
        cmd = torch.randn(2, 36, device=DEVICE)
        prop = torch.randn(2, 10 * PROPRIO_STEP_DIM, device=DEVICE)
        diff = float((loaded_unified.act_inference_depth(d_img, cmd, prop) - loaded_dt.act_inference(d_img, cmd, prop)).abs().max().item())
        assert diff < 1e-6, f"Loaded unified vs standalone depth tracker mismatch: {diff}"

        # Verify resume into fresh trainer
        trainer2 = SuperMimicTrainer(bridge=bridge, log_dir=tmpd, cfg=cfg)
        next_it = trainer2.load_checkpoint(final_ckpt)
        assert next_it == 3
    print("[PASS] Test 3: Unified Depth Trainer 3-iter E2E (warmup -> anchor -> 50/50 depth+LBC + save/load/resume)")


if __name__ == "__main__":
    test_1_box_sdf_and_wm_183_xi38()
    test_2_multi_encoder_latent_bc_isolation_and_onnx()
    test_3_unified_trainer_e2e_and_checkpoint()
    print("=== ALL UNIFIED DEPTH POLICY TESTS PASSED ===")
