"""Comprehensive V2.0 Unit & Gradient Verification Suite (M2 Anti-Resonance + M3 Mirror/Palm-Sync + M4 VLA-RTC)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

FU = Path(__file__).resolve().parents[1]
for p in (str(FU), str(FU / "source" / "sugar_rl"), str(FU / "source" / "sugar_il")):
    if p not in sys.path:
        sys.path.insert(0, p)

from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from sugar_il.model.common.normalizer import LinearNormalizer
from sugar_il.model.encoder.generator_state_encoder import GeneratorStateObsEncoder
from sugar_il.policy.generator import Generator
from sugar_il.wrapper.sugar_il_wrapper import DOWNSAMPLE_RATE, GeneratorObs, GeneratorWrapper
from sugar_rl.supermimic.hoi_task import (
    PROPRIO_STEP_DIM,
    RefFrame,
    SDIM,
    SugarHOITask,
    build_g1_mirror_maps,
)
from sugar_rl.supermimic.networks import MultiEncoderDepthPolicy
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics, _BUILTIN_G1_29DOF_TREE
from collections import deque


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


def _build_fk_and_task(**task_kwargs) -> tuple[FastTreeKinematics, SugarHOITask]:
    jnames = _get_bfs_joint_names()
    fk = FastTreeKinematics(env_joint_names=jnames, device="cpu")
    task = SugarHOITask(fk=fk, task_name_or_id="CarryBox", use_box_sdf=True, history_len=10, **task_kwargs)
    return fk, task


def _make_dummy_state_and_ref(fk: FastTreeKinematics, B: int = 4):
    s_prev = torch.zeros((B, SDIM))
    s_prev[:, 2] = 0.768
    s_prev[:, 3] = 1.0  # root quat w=1
    s_prev[:, 71:74] = torch.tensor([0.33, 0.0, 0.865])
    s_prev[:, 74] = 1.0  # obj quat w=1

    s_next = s_prev.clone()
    fk_next = fk(
        s_next[:, 0:3], s_next[:, 3:7], s_next[:, 7:36],
        s_next[:, 36:39], s_next[:, 39:42], s_next[:, 42:71],
        ang_vel_in_world=True, with_quat=True, with_anchor_quat=True,
    )
    ref = RefFrame(
        joint_pos=s_next[:, 7:36].clone(),
        joint_vel=torch.zeros((B, 29)),
        body_pos_w=fk_next.tracked_pos_w.clone(),
        body_quat_w=fk_next.tracked_quat_w.clone(),
        body_lin_vel_w=torch.zeros((B, 14, 3)),
        body_ang_vel_w=torch.zeros((B, 14, 3)),
        obj_pos_w=s_next[:, 71:74].clone(),
        obj_quat_w=s_next[:, 74:78].clone(),
        obj_lin_vel_w=torch.zeros((B, 3)),
        obj_ang_vel_w=torch.zeros((B, 3)),
        contact_label=torch.ones((B,)),
    )
    return s_prev, s_next, ref


def test_1_m2_m3_reward_parity_and_gradients():
    fk, task_v1 = _build_fk_and_task()
    _, task_v2 = _build_fk_and_task(
        torso_sway_weight=0.25,
        load_acc_weight=0.06,
        load_tilt_weight=0.15,
        load_vz_weight=0.40,
        palm_sym_weight=4.0,
        wrist_sat_weight=0.05,
        upper_smooth_mult=2.5,
    )
    assert float(task_v2._upper_joint_mask.sum().item()) == 17.0, "Upper+waist mask must be exactly 17 DoF!"
    assert float(task_v2._wrist_4010_mask.sum().item()) == 4.0, "4010 wrist mask must be exactly 4 DoF!"

    s_prev, s_next, ref = _make_dummy_state_and_ref(fk, B=4)
    a_cur = torch.zeros((4, 29), requires_grad=True)
    a_prev = torch.zeros((4, 29))

    # 1a) Exact Stage-0 parity when imagination_shaping=False
    r1, p1, _ = task_v1.compute_reward_and_termination(s_prev, s_next, a_cur, a_prev, ref_cur=ref, imagination_shaping=False)
    r2, p2, _ = task_v2.compute_reward_and_termination(s_prev, s_next, a_cur, a_prev, ref_cur=ref, imagination_shaping=False)
    assert torch.allclose(r1, r2, atol=1e-7), f"Stage-0 reward parity broken: max diff={(r1 - r2).abs().max()}"
    assert torch.allclose(p1, p2, atol=1e-7)

    # 1b) M2 anti-resonance penalties strictly lower reward on shaking box (acc, vz, roll/pitch wobble) & 4010 wrist sat
    s_shake = s_next.clone().detach()
    s_shake[:, 78:81] = torch.tensor([0.0, 0.0, 0.20])      # vertical box vibration -> acc=10 m/s^2, vz=0.20 m/s
    s_shake[:, 81:84] = torch.tensor([1.2, -0.8, 0.0])      # box roll/pitch wobble
    s_shake.requires_grad_(True)
    a_sat = (8.5 * task_v2._wrist_4010_mask.expand(4, -1)).clone().detach().requires_grad_(True)

    r_calm, _, _ = task_v2.compute_reward_and_termination(s_prev, s_next, a_cur, a_prev, ref_cur=ref, imagination_shaping=True)
    r_shake, _, _ = task_v2.compute_reward_and_termination(s_prev, s_shake, a_sat, a_prev, ref_cur=ref, imagination_shaping=True)
    assert float((r_calm - r_shake).min().item()) > 0.05, f"Expected strong penalty on shaking/saturated state, got delta={(r_calm - r_shake).min().item()}"

    # 1c) Finite non-zero gradients flow cleanly back to BOTH s_shake (box vel/ang_vel) and a_sat (4010 wrist)
    r_shake.sum().backward()
    assert s_shake.grad is not None and torch.isfinite(s_shake.grad).all()
    assert float(s_shake.grad[:, 78:84].abs().sum().item()) > 0.0, "Zero gradient to box vel/ang_vel!"
    assert a_sat.grad is not None and torch.isfinite(a_sat.grad).all()
    assert float((a_sat.grad.abs() * task_v2._wrist_4010_mask).sum().item()) > 0.0, "Zero gradient to 4010 wrists!"

    # 1d) M3 palm symmetry strictly penalizes asymmetric left/right arm pose
    s_asym = s_next.clone()
    jnames = fk.env_joint_names
    s_asym[:, 7 + jnames.index("left_shoulder_pitch_joint")] += 0.35
    r_sym, _, _ = task_v2.compute_reward_and_termination(s_prev, s_next, a_prev, a_prev, ref_cur=ref, imagination_shaping=True)
    r_asym, _, _ = task_v2.compute_reward_and_termination(s_prev, s_asym, a_prev, a_prev, ref_cur=ref, imagination_shaping=True)
    assert float((r_sym - r_asym).min().item()) > 0.01
    print("[PASS] Test 1: M2/M3 reward parity, anti-resonance penalties, palm-sync & finite gradients")


def test_2_m3_exact_mirror_on_real_v2_dataset_and_equivariance():
    fk, task = _build_fk_and_task()
    test_dir = FU / "data" / "CarryBoxUnified_V2_HumanSmooth_test"
    c_orig = np.load(test_dir / "data_0000_sub8_carrybox_v5" / "robot_50hz.npz")
    c_mir = np.load(test_dir / "data_0000_sub8_carrybox_v5_mirror" / "robot_50hz.npz")
    con_orig = np.load(test_dir / "data_0000_sub8_carrybox_v5" / "contact_labels_50hz.npy")
    con_mir = np.load(test_dir / "data_0000_sub8_carrybox_v5_mirror" / "contact_labels_50hz.npy")

    q_o = torch.from_numpy(c_orig["joint_pos"]).float()
    q_m = torch.from_numpy(c_mir["joint_pos"]).float()
    qd_o = torch.from_numpy(c_orig["joint_vel"]).float()
    qd_m = torch.from_numpy(c_mir["joint_vel"]).float()

    # Exact involution check: M(M(x)) == x
    assert torch.allclose(task.mirror_action(task.mirror_action(q_o)), q_o, atol=1e-7)

    # Check real V2.0 dataset orig vs mirror pair matches mirror_action to < 1e-3 rad!
    max_q_err = float((task.mirror_action(q_o) - q_m).abs().max().item())
    max_qd_err = float((task.mirror_action(qd_o) - qd_m).abs().max().item())
    assert max_q_err < 1e-3, f"mirror_action mismatch on real V2.0 dataset: {max_q_err}"
    assert max_qd_err < 5e-3, f"mirror_action velocity mismatch on real V2.0 dataset: {max_qd_err}"

    # Build real cmd_36 for orig & mirror and verify mirror_cmd_36 exact match!
    from sugar_rl.supermimic.rotations import quat_apply_inverse
    rq_o = torch.from_numpy(c_orig["body_quat_w"][:, 0]).float()
    rq_m = torch.from_numpy(c_mir["body_quat_w"][:, 0]).float()
    vb_o = quat_apply_inverse(rq_o, torch.from_numpy(c_orig["body_lin_vel_w"][:, 0]).float())
    vb_m = quat_apply_inverse(rq_m, torch.from_numpy(c_mir["body_lin_vel_w"][:, 0]).float())
    wb_o = quat_apply_inverse(rq_o, torch.from_numpy(c_orig["body_ang_vel_w"][:, 0]).float())
    wb_m = quat_apply_inverse(rq_m, torch.from_numpy(c_mir["body_ang_vel_w"][:, 0]).float())
    cmd_o = torch.cat([q_o, vb_o, wb_o, torch.from_numpy(con_orig.astype(np.float32)).unsqueeze(-1)], dim=-1)
    cmd_m = torch.cat([q_m, vb_m, wb_m, torch.from_numpy(con_mir.astype(np.float32)).unsqueeze(-1)], dim=-1)
    max_cmd_err = float((task.mirror_cmd_36(cmd_o) - cmd_m).abs().max().item())
    assert max_cmd_err < 5e-3, f"mirror_cmd_36 mismatch on real V2.0 clip pair: {max_cmd_err}"

    # Check proprio history mirror involution & online equivariance optimization on MultiEncoderDepthPolicy
    B, L = 8, 10
    prop = torch.randn((B, L * PROPRIO_STEP_DIM))
    assert torch.allclose(task.mirror_pure_proprio_history(task.mirror_pure_proprio_history(prop, L), L), prop, atol=1e-6)
    depth = torch.randn((B, 1, 58, 87))
    assert torch.equal(task.mirror_depth_img(task.mirror_depth_img(depth)), depth)

    pol = MultiEncoderDepthPolicy(
        history_len=L,
        depth_hidden_dims=(64, 32),
        dec_hidden_dims=(64, 32),
        anchor_hidden_dims=(64, 32),
        joint_names=fk.env_joint_names,
    )
    # Scale last linear layer from 0.01 init to realistic trained action magnitude (~1.0) so initial asymmetry is O(1)
    with torch.no_grad():
        pol.shared_decoder[-1].weight.mul_(50.0)
        pol.shared_decoder[-1].bias.normal_(0.0, 0.5)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-3)
    cmd_b = cmd_o[:B].clone()
    d_m = task.mirror_depth_img(depth)
    c_m = task.mirror_cmd_36(cmd_b)
    p_m = task.mirror_pure_proprio_history(prop, L)

    losses = []
    for _ in range(15):
        opt.zero_grad()
        a_orig, _, _ = pol.forward_depth(depth, cmd_b, prop, q_ref=cmd_b[:, :29])
        a_mir, _, _ = pol.forward_depth(d_m, c_m, p_m, q_ref=c_m[:, :29])
        loss = 0.5 * ((a_mir - task.mirror_action(a_orig)) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.25, f"Online mirror equivariance loss did not converge: {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(f"[PASS] Test 2: Real V2.0 mirror pair err (q={max_q_err:.5f}, cmd36={max_cmd_err:.5f}) & L_sym {losses[0]:.4f} -> {losses[-1]:.5f}")


def test_3_m4_rtc_mask_guided_denoising_and_smoothness_loss():
    torch.manual_seed(0)
    # 3a) Verify exact Black et al. 2025 Eq. 5 RTC soft mask properties
    W = Generator.build_rtc_mask(horizon=8, action_dim=36, delay_steps=1, overlap_steps=4, prefix_offset=0)
    assert W.shape == (1, 8, 36)
    assert torch.allclose(W[0, 0, :], torch.ones(36)), "Delay prefix i < d must be 1.0 on all 36 dims"
    # i=1..4: strictly decreasing from 1.0 down to >0; contact[35] == 0.0 for i >= d!
    vals = [float(W[0, i, 0].item()) for i in range(1, 5)]
    assert abs(vals[0] - 1.0) < 1e-6 and vals[0] > vals[1] > vals[2] > vals[3] > 0.0, f"Unexpected RTC decay: {vals}"
    assert torch.allclose(W[0, 5:, :], torch.zeros((3, 36))), "Post-overlap i >= d+s must be 0.0 (free reactive zone!)"
    assert torch.allclose(W[0, 1:, 35], torch.zeros(7)), "Contact dim [35] must be 0.0 for i >= d!"

    # 3b) Build compact Depth Diffusion Generator with C1/C2 smoothness losses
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
        use_attn_mask=True, use_proprio=True, vel_loss_weight=0.15, acc_loss_weight=0.05,
    )
    # Fit normalizer on synthetic data
    B = 4
    obs_raw = {
        "depth_img": torch.randn((B, 1, 1, 58, 87)) * 0.2,
        "joint_pos": torch.randn((B, 1, 29)) * 0.3,
        "project_gravity": torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(B, 1, 3).clone(),
        "target_obj_pos_b": torch.randn((B, 1, 3)) * 0.5,
        "target_obj_ori_b": torch.randn((B, 1, 6)) * 0.5,
        "last_action": torch.randn((B, 1, 36)) * 0.3,
    }
    act_raw = torch.randn((B, 8, 36)) * 0.3
    norm = LinearNormalizer()
    norm.fit(
        {
            "joint_pos": obs_raw["joint_pos"],
            "project_gravity": obs_raw["project_gravity"],
            "target_obj_pos_b": obs_raw["target_obj_pos_b"],
            "target_obj_ori_b": obs_raw["target_obj_ori_b"],
            "last_action": obs_raw["last_action"],
            "action": act_raw,
        },
        mode="limits",
    )
    gen.set_normalizer(norm)

    # 3c) Verify C1/C2 training loss backward pass & finite gradients
    gen.train()
    loss = gen.compute_loss({"obs": obs_raw, "action": act_raw}, training=True)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in gen.parameters() if p.grad is not None)
    assert math.isfinite(grad_norm) and grad_norm > 0.0

    # 3d) Verify RTC `off` vs `inpaint` vs `vjp` boundary continuity quantitatively!
    gen.eval()
    obs_1 = {k: v[:1] for k, v in obs_raw.items()}
    prev_norm = torch.linspace(-0.3, 0.3, 8 * 36).reshape(1, 8, 36).clamp(-0.8, 0.8)
    prev_unnorm = gen.normalizer["action"].unnormalize(prev_norm)

    with torch.no_grad():
        torch.manual_seed(123)
        out_off = gen.predict_action(obs_1, rtc_mode="off")
        torch.manual_seed(123)
        out_inp = gen.predict_action(
            obs_1, prev_action_chunk_norm=prev_norm, rtc_mode="inpaint",
            rtc_delay_steps=1, rtc_overlap_steps=4, rtc_guidance_weight=1.0,
        )
        torch.manual_seed(123)
        out_vjp = gen.predict_action(
            obs_1, prev_action_chunk_norm=prev_norm, rtc_mode="vjp",
            rtc_delay_steps=1, rtc_overlap_steps=4, rtc_guidance_weight=1.0,
        )
    for tag, out in (("off", out_off), ("inpaint", out_inp), ("vjp", out_vjp)):
        assert out.shape == (1, 8, 36) and torch.isfinite(out).all(), f"Invalid output for rtc_mode={tag}"

    jump_off = float((out_off[0, 0, :35] - prev_unnorm[0, 0, :35]).norm().item())
    jump_inp = float((out_inp[0, 0, :35] - prev_unnorm[0, 0, :35]).norm().item())
    jump_vjp = float((out_vjp[0, 0, :35] - prev_unnorm[0, 0, :35]).norm().item())
    assert jump_inp < jump_off * 0.35, f"RTC inpaint failed to shrink boundary jump: off={jump_off:.3f} vs inp={jump_inp:.3f}"
    assert jump_vjp < jump_off * 0.35, f"RTC vjp failed to shrink boundary jump: off={jump_off:.3f} vs vjp={jump_vjp:.3f}"

    # 3e) Verify GeneratorWrapper.predict_rtc end-to-end 50 Hz -> 10 Hz -> 50 Hz interpolation
    from types import SimpleNamespace
    cfg_dummy = SimpleNamespace(n_obs_steps=1, n_action_steps=8)
    wrapper = GeneratorWrapper(gen, cfg_dummy, use_last_action=True, use_target=True, use_proprio=True, use_depth=True, device="cpu")
    g_obs = GeneratorObs(
        depth_img=obs_1["depth_img"],
        joint_pos=obs_1["joint_pos"],
        project_gravity=obs_1["project_gravity"],
        target_obj_pos_b=obs_1["target_obj_pos_b"],
        target_obj_ori_b=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
        last_command=obs_1["last_action"],
    )
    chunk0_50hz = wrapper.predict_rtc(g_obs, prev_chunk_50hz=None, rtc_mode="inpaint")
    assert chunk0_50hz.shape == (1, (8 - 1) * DOWNSAMPLE_RATE + 1, 36)  # (1, 36, 36)
    chunk1_inp = wrapper.predict_rtc(g_obs, prev_chunk_50hz=chunk0_50hz, exec_advance_50hz=20, rtc_mode="inpaint", rtc_overlap_steps=4)
    chunk1_vjp = wrapper.predict_rtc(g_obs, prev_chunk_50hz=chunk0_50hz, exec_advance_50hz=20, rtc_mode="vjp", rtc_overlap_steps=4)
    assert chunk1_inp.shape == (1, 36, 36) and torch.isfinite(chunk1_inp).all()
    assert chunk1_vjp.shape == (1, 36, 36) and torch.isfinite(chunk1_vjp).all()
    print(f"[PASS] Test 3: M4 RTC mask, C1/C2 loss, boundary jump off={jump_off:.3f} -> inpaint={jump_inp:.3f} / vjp={jump_vjp:.3f}, wrapper 50Hz OK")




def test_4_policy_runtime_rtc_and_train_cfg():
    from scripts.sim2real.policy_runtime import PolicyRuntime, RuntimeConfig, RuntimeObservation
    from sugar_rl.supermimic.trainer import SuperMimicTrainCfg

    # 4a) SuperMimicTrainCfg V2.0 fields round-trip cleanly
    cfg = SuperMimicTrainCfg(
        torso_sway_weight=0.25,
        load_acc_weight=0.06,
        load_jerk_weight=0.05,
        load_tilt_weight=0.15,
        load_vz_weight=0.40,
        palm_sym_weight=4.0,
        wrist_sat_weight=0.05,
        upper_smooth_mult=2.5,
        mirror_sym_weight=0.08,
        mirror_sym_frac=0.25,
    )
    assert cfg.load_acc_weight == 0.06 and cfg.mirror_sym_weight == 0.08 and cfg.upper_smooth_mult == 2.5

    # 4b) PolicyRuntime RTC previous-chunk hook activates strictly on periodic replans, NOT on initial start!
    jnames = _get_bfs_joint_names()
    rtc_calls: list[tuple[bool, int]] = []

    def _mock_trk(dep, cmd, prop):
        return np.zeros(29, dtype=np.float32)

    rt_box = {}
    def _mock_gen(buf, sd):
        rt = rt_box["rt"]
        rtc_calls.append((rt.rtc_prev_chunk_bfs is not None, int(rt.rtc_exec_advance_steps)))
        return np.zeros((1, 36, 36), dtype=np.float32)

    rt_cfg = RuntimeConfig(
        generator_call_interval=20,
        n_obs_steps=1,
        n_action_steps=8,
        perception_mode="e2e_depth",
        history_len=10,
        rtc_mode="inpaint",
        rtc_overlap_steps=4,
    )
    rt = PolicyRuntime(
        rt_cfg,
        policy_joint_names=jnames,
        default_joint_pos_pol=np.zeros(29),
        action_scale_pol=np.full(29, 0.25),
        tracker_infer_fn=_mock_trk,
        generator_infer_fn=_mock_gen,
    )
    rt_box["rt"] = rt
    obs0 = RuntimeObservation(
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
        obj_z_m=0.14,
        obj_speed_mps=0.0,
        goal_dist_xy_m=1.0,
        depth_img=np.zeros((1, 58, 87), dtype=np.float32),
    )
    rt.reset(obs0)
    assert len(rtc_calls) == 1 and rtc_calls[0] == (False, 0), f"Initial start must not use RTC prev chunk: {rtc_calls}"
    for _ in range(21):
        _, _, raw_a, _, _ = rt.step(obs0)
        rt.advance_after_step(obs0, raw_a)
    assert len(rtc_calls) >= 2 and rtc_calls[1] == (True, 20), f"Periodic replan must supply RTC prev chunk at advance=20: {rtc_calls}"
    print(f"[PASS] Test 4: SuperMimicTrainCfg V2.0 + PolicyRuntime RTC hook verified ({rtc_calls})")


if __name__ == "__main__":
    test_1_m2_m3_reward_parity_and_gradients()
    test_2_m3_exact_mirror_on_real_v2_dataset_and_equivariance()
    test_3_m4_rtc_mask_guided_denoising_and_smoothness_loss()
    test_4_policy_runtime_rtc_and_train_cfg()
    print("\n=== ALL V2.0 UNIT & GRADIENT TESTS PASSED 100% ===")
