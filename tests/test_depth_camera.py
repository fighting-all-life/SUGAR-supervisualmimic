"""Unit, Speed & MuJoCo-Parity Tests for DynamicBoxDepthCamera + DepthPoseRing + DepthProcessor."""

from __future__ import annotations

import math
import time
import numpy as np
import torch
import mujoco

from sugar_rl.supermimic.depth_camera import (
    DepthNoiseCfg,
    DepthPoseRing,
    DynamicBoxDepthCamera,
    G1DepthCameraCfg,
    cast_rays_6dof,
    cast_rays_at_capsules,
    extract_g1_capsules_from_fk,
)
from sugar_rl.supermimic.rotations import mat_vec
from sugar_rl.supermimic.urdf_kinematics import (
    FastTreeKinematics,
    G1_29DOF_SDK_JOINT_NAMES,
)
from scripts.sim2real.depth_processor import (
    DEFAULT_G1_POLICY_CAMERA,
    DepthProcessor,
    FrameBuffer,
    RawDepthIntrinsics,
    TimedDepthFrame,
)
from scripts.sim2sim.scene_builder import build_mujoco_scene_xml


def test_fused_matches_reference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fk = FastTreeKinematics(
        "descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf",
        G1_29DOF_SDK_JOINT_NAMES,
    ).to(device)
    B = 8
    rp = torch.tensor([[0.0, 0.0, 0.76]], device=device).expand(B, -1).contiguous()
    rq = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(B, -1).contiguous()
    q = fk.default_joint_pos.unsqueeze(0).expand(B, -1).contiguous()
    z3, z29 = torch.zeros((B, 3), device=device), torch.zeros((B, 29), device=device)
    fk_res = fk(rp, rq, q, z3, z3, z29, with_quat=False, with_anchor_quat=False)
    op = torch.tensor([[0.65, 0.05, 0.14]], device=device).expand(B, -1).contiguous()
    yaw = torch.linspace(-0.7, 0.7, B, device=device)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    Ro = torch.zeros((B, 3, 3), device=device)
    Ro[:, 0, 0], Ro[:, 0, 1] = cy, -sy
    Ro[:, 1, 0], Ro[:, 1, 1] = sy, cy
    Ro[:, 2, 2] = 1.0

    cfg = G1DepthCameraCfg(num_bg_boxes=3, noise=DepthNoiseCfg(enabled=False))
    cam = DynamicBoxDepthCamera(cfg, compile_kernels=False).to(device)
    ctx = cam.sample_episode_context(B, fk_res.anchor_pos_w, op, device=device)

    img_fused = cam.render_from_fk(fk_res, op, Ro, ctx, apply_noise=False)

    # Reference explicit path
    origin = fk_res.anchor_pos_w + mat_vec(fk_res.anchor_rotmat_w, cam._mount_pos.unsqueeze(0).expand(B, -1))
    dirs = torch.bmm(cam._rays.unsqueeze(0).expand(B, -1, -1), fk_res.anchor_rotmat_w.transpose(1, 2))
    bp = torch.cat([op.unsqueeze(1), ctx.bg_pos], dim=1)
    br = torch.cat([Ro.unsqueeze(1), ctx.bg_rotmat], dim=1)
    bh = torch.cat([ctx.target_box_half.unsqueeze(1), ctx.bg_half], dim=1)
    d_box = cast_rays_6dof(origin, dirs, bp, br, bh)
    cs, ce = extract_g1_capsules_from_fk(fk_res)
    d_cap = cast_rays_at_capsules(origin, dirs, cs, ce, cam._capsule_r_sq.sqrt())
    d_m = (torch.minimum(d_box, d_cap) * cam._ray_cos.unsqueeze(0)).clamp(cfg.near, cfg.far)
    img_ref = ((d_m.view(B, 1, cfg.height, cfg.width) - cfg.near) / (cfg.far - cfg.near)) - 0.5

    max_err = float((img_fused - img_ref).abs().max().item())
    print(f"[PASS] Fused vs Reference max_abs_err = {max_err:.2e}")
    assert max_err < 1e-5, f"Fused mismatch: {max_err}"


def test_pose_ring_and_framebuffer():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fk = FastTreeKinematics(
        "descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf",
        G1_29DOF_SDK_JOINT_NAMES,
    ).to(device)
    B = 4
    cam = DynamicBoxDepthCamera(
        G1DepthCameraCfg(num_bg_boxes=0, noise=DepthNoiseCfg(enabled=False)),
        compile_kernels=False,
    ).to(device)
    ring = DepthPoseRing(B, cam, lag_min=2, lag_max=2, zoh_period=2, device=device)

    rp = torch.tensor([[0.0, 0.0, 0.76]], device=device).expand(B, -1).contiguous()
    rq = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(B, -1).contiguous()
    q = fk.default_joint_pos.unsqueeze(0).expand(B, -1).contiguous()
    z3, z29 = torch.zeros((B, 3), device=device), torch.zeros((B, 29), device=device)
    fk_res = fk(rp, rq, q, z3, z3, z29, with_quat=False, with_anchor_quat=False)
    Ro = torch.eye(3, device=device).unsqueeze(0).expand(B, -1, -1).contiguous()

    op0 = torch.tensor([[0.80, 0.0, 0.14]], device=device).expand(B, -1).contiguous()
    img0 = ring.reset_envs(torch.arange(B, device=device), fk_res, op0, Ro, sync_zoh_phase=0).clone()
    op1 = torch.tensor([[0.55, 0.0, 0.14]], device=device).expand(B, -1).contiguous()
    # Step 1: ZOH phase=0 -> step_cnt=1 % 2 != 0 -> cached img0 returned!
    img1 = ring.step_and_render(fk_res, op1, Ro, batch_sync_zoh=True).clone()
    assert torch.equal(img0, img1), "ZOH failed to hold previous image!"
    # Step 2: step_cnt=2 % 2 == 0 -> renders slot (head-2) = slot 0 (op0)!
    img2 = ring.step_and_render(fk_res, op1, Ro, batch_sync_zoh=True).clone()
    assert torch.allclose(img0, img2, atol=1e-5), "Lag=2 should still observe t=0 pose at step=2!"
    # Steps 3 & 4: at step 4 renders slot (4-2)=2 -> op1!
    _ = ring.step_and_render(fk_res, op1, Ro, batch_sync_zoh=True)
    img4 = ring.step_and_render(fk_res, op1, Ro, batch_sync_zoh=True).clone()
    assert float((img4 - img0).abs().max().item()) > 0.03, "Lag=2 should observe moved box by step=4!"

    # Test FrameBuffer nearest age lookup
    fb = FrameBuffer(length=8)
    for k in range(5):
        fb.append(TimedDepthFrame(stamp=0.02 * k, depth=np.full((4, 4), k, dtype=np.float32), scale=1.0))
    got = fb.nearest(0.08 - 0.05)  # target=0.03 -> closest to 0.02 or 0.04
    assert got is not None and got.stamp in (0.02, 0.04)
    print("[PASS] DepthPoseRing (lag=2, ZOH=2) + FrameBuffer verified")


def test_mujoco_offscreen_parity():
    """Compare analytical DynamicBoxDepthCamera vs real MuJoCo OpenGL `d435_depth` renderer."""
    xml_path, _, _ = build_mujoco_scene_xml(
        "CarryBox", sim_dt=0.002, motion_folder="data/CarryBoxUnified_DeepGrasp"
    )
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    # Set standing robot facing box 0.72 m ahead
    p_adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")])
    o_adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")])
    sdk_adrs = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in G1_29DOF_SDK_JOINT_NAMES]

    fk = FastTreeKinematics(
        "descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf",
        G1_29DOF_SDK_JOINT_NAMES,
    )
    q_def = fk.default_joint_pos.numpy()
    d.qpos[p_adr : p_adr + 3] = [0.0, 0.0, 0.76]
    d.qpos[p_adr + 3 : p_adr + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[sdk_adrs] = q_def
    d.qpos[o_adr : o_adr + 3] = [0.72, 0.04, 0.14]
    # Rotate box by 25 deg yaw
    yaw = math.radians(25.0)
    d.qpos[o_adr + 3 : o_adr + 7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    # Move green ghost target_vis far away so it doesn't show up in depth
    t_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target_vis")
    if t_bid >= 0 and m.body_mocapid[t_bid] >= 0:
        d.mocap_pos[m.body_mocapid[t_bid]] = [10.0, 10.0, 0.14]
    mujoco.mj_forward(m, d)

    # Render 424x240 depth in MuJoCo from `d435_depth` (fovy=58 deg)
    W_raw, H_raw = 424, 240
    fy_raw = H_raw / (2.0 * math.tan(math.radians(58.0) * 0.5))
    fx_raw = fy_raw  # MuJoCo square pixels
    raw_intr = RawDepthIntrinsics(W_raw, H_raw, fx_raw, fy_raw, W_raw * 0.5, H_raw * 0.5)
    renderer = mujoco.Renderer(m, height=H_raw, width=W_raw)
    renderer.enable_depth_rendering()
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    opt.sitegroup[:] = 0
    renderer.update_scene(d, camera="d435_depth", scene_option=opt)
    dep_mj_raw = renderer.render()
    renderer.close()

    # Downsample via DepthProcessor -> (58, 87) metres
    proc = DepthProcessor(raw_intr, DEFAULT_G1_POLICY_CAMERA, samples=5)
    dep_mj_58x87 = proc.metres(TimedDepthFrame(stamp=0.0, depth=dep_mj_raw, scale=1.0))

    # Render analytical depth from FK
    rp = torch.tensor([[0.0, 0.0, 0.76]], dtype=torch.float32)
    rq = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    q = fk.default_joint_pos.unsqueeze(0)
    z3, z29 = torch.zeros((1, 3)), torch.zeros((1, 29))
    fk_res = fk(rp, rq, q, z3, z3, z29, with_quat=False, with_anchor_quat=False)
    op = torch.tensor([[0.72, 0.04, 0.14]], dtype=torch.float32)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Ro = torch.tensor([[[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]], dtype=torch.float32)

    cfg = G1DepthCameraCfg(num_bg_boxes=0, noise=DepthNoiseCfg(enabled=False))
    cam = DynamicBoxDepthCamera(cfg, compile_kernels=False)
    norm_an = cam.render_from_fk(fk_res, op, Ro, apply_noise=False)[0, 0].numpy()
    dep_an_58x87 = (norm_an + 0.5) * (cfg.far - cfg.near) + cfg.near

    # Compare valid pixels (excluding torso/head near-clip corners & far background)
    valid = (dep_mj_58x87 < cfg.far - 0.05) & (dep_an_58x87 < cfg.far - 0.05) & (dep_mj_58x87 > cfg.near + 0.05)
    diff = np.abs(dep_mj_58x87[valid] - dep_an_58x87[valid])
    med_cm = float(np.median(diff) * 100.0)
    p90_cm = float(np.percentile(diff, 90) * 100.0)
    # Check box foreground region specifically (depth < 1.35 m)
    box_mask = valid & (dep_an_58x87 < 1.35)
    box_med_cm = float(np.median(np.abs(dep_mj_58x87[box_mask] - dep_an_58x87[box_mask])) * 100.0) if box_mask.any() else -1.0
    print(f"[PASS] MuJoCo d435_depth Parity: valid={valid.sum()}/{valid.size} | median_err={med_cm:.2f} cm | p90_err={p90_cm:.2f} cm | box_fg_median={box_med_cm:.2f} cm")
    assert med_cm < 2.0, f"MuJoCo depth parity median error {med_cm:.2f} cm >= 2.0 cm!"


def benchmark_compiled_speed():
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    fk = FastTreeKinematics(
        "descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf",
        G1_29DOF_SDK_JOINT_NAMES,
    ).to(device)
    for B in (1024, 2048):
        rp = torch.tensor([[0.0, 0.0, 0.76]], device=device).expand(B, -1).contiguous()
        rq = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(B, -1).contiguous()
        q = fk.default_joint_pos.unsqueeze(0).expand(B, -1).contiguous()
        z3, z29 = torch.zeros((B, 3), device=device), torch.zeros((B, 29), device=device)
        fk_res = fk(rp, rq, q, z3, z3, z29, with_quat=False, with_anchor_quat=False)
        op = torch.tensor([[0.65, 0.0, 0.14]], device=device).expand(B, -1).contiguous()
        Ro = torch.eye(3, device=device).unsqueeze(0).expand(B, -1, -1).contiguous()

        cam_clean = DynamicBoxDepthCamera(G1DepthCameraCfg(num_bg_boxes=3, noise=DepthNoiseCfg(enabled=False)), compile_kernels=True).to(device)
        cam_noisy = DynamicBoxDepthCamera(G1DepthCameraCfg(num_bg_boxes=3, noise=DepthNoiseCfg(enabled=True)), compile_kernels=True).to(device)
        ctx = cam_noisy.sample_episode_context(B, fk_res.anchor_pos_w, op, device=device)

        for label, cam in [("FUSED_CLEAN", cam_clean), ("FUSED_NOISY", cam_noisy)]:
            for _ in range(5):
                _ = cam.render_from_fk(fk_res, op, Ro, ctx)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                _ = cam.render_from_fk(fk_res, op, Ro, ctx)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 50.0
            print(f"[BENCH {label}] B={B} (4 boxes + 10 capsules): {ms:.2f} ms / step")


if __name__ == "__main__":
    test_fused_matches_reference()
    test_pose_ring_and_framebuffer()
    test_mujoco_offscreen_parity()
    benchmark_compiled_speed()
    print("=== ALL DEPTH CAMERA TESTS PASSED ===")
