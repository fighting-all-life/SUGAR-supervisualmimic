"""Comprehensive GPU/CPU unit & integration test suite for SuperMimic x SUGAR (`fusion`).

Run standalone without Isaac Sim (requires only `torch` and `numpy`):
    python tests/test_supermimic_fusion.py
"""

from __future__ import annotations

import copy
import math
import pathlib
import sys
import tempfile

import torch
import torch.nn as nn
from torch import Tensor

# Add `source/sugar_rl` to sys.path so `sugar_rl.supermimic` imports cleanly without editable install
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_rl"))
sys.path.insert(0, str(REPO_ROOT))

from sugar_rl.supermimic import (  # noqa: E402
    CONTACT_DIM,
    DELTA_DIM,
    FUTURE_FRAMES,
    FastTreeKinematics,
    G1_29DOF_SDK_JOINT_NAMES,
    HOIReplayBuffer,
    JointWorldModel,
    PRIVILEGED_OBS_DIM,
    SDIM,
    SugarHOITask,
    SuperMimicPolicy,
    SuperMimicTrainCfg,
    SuperMimicTrainer,
    TASK_PROFILES,
    TRACKER_OBS_DIM,
    WM_STATE_FEAT_DIM,
    XI_DIM,
    assert_privileged_obs_aligned,
    build_residual_mask,
    load_supermimic_policy,
    resolve_task_profile,
)
from sugar_rl.supermimic.env_bridge import MotionReferenceAdapter  # noqa: E402
from sugar_rl.supermimic.rotations import (  # noqa: E402
    axis_angle_to_quat,
    quat_apply,
    quat_conj,
    quat_error_magnitude,
    quat_mul,
    quat_normalize,
    quat_to_axis_angle,
    quat_to_rotmat,
    rotmat_to_quat,
    subtract_frame_transforms,
    sugar_rot6d_from_mat,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_1_rotations_and_zero_angle_gradients() -> None:
    torch.manual_seed(0)
    q = quat_normalize(torch.randn(64, 4, device=DEVICE))
    R = quat_to_rotmat(q)
    q_rec = rotmat_to_quat(R)
    err = quat_error_magnitude(q, q_rec)
    assert err.max().item() < 1e-5, f"Quat <-> Rotmat roundtrip error too large: {err.max().item()}"

    # Axis-angle roundtrip including exact zero vector
    aa = torch.randn(32, 3, device=DEVICE) * 0.5
    aa[0].zero_()
    q_aa = axis_angle_to_quat(aa)
    aa_rec = quat_to_axis_angle(q_aa)
    assert (aa - aa_rec).abs().max().item() < 1e-5

    # Zero-error gradient finiteness check (critical for BPTT when tracking is accurate!)
    q_var = q.clone().detach().requires_grad_(True)
    loss_zero = (quat_error_magnitude(q_var, q.detach()) ** 2).sum()
    loss_zero.backward()
    assert q_var.grad is not None and torch.isfinite(q_var.grad).all(), "NaN gradient at zero rotation error!"

    # Verify SUGAR row-major 2-column 6D layout: [R00, R01, R10, R11, R20, R21]
    r6 = sugar_rot6d_from_mat(R[:1])
    expected = torch.tensor(
        [[R[0, 0, 0], R[0, 0, 1], R[0, 1, 0], R[0, 1, 1], R[0, 2, 0], R[0, 2, 1]]],
        device=DEVICE,
    )
    assert (r6 - expected).abs().max().item() < 1e-6

    # Verify subtract_frame_transforms
    t1 = torch.randn(16, 3, device=DEVICE)
    t2 = torch.randn(16, 3, device=DEVICE)
    q1 = quat_normalize(torch.randn(16, 4, device=DEVICE))
    q2 = quat_normalize(torch.randn(16, 4, device=DEVICE))
    p12, q12 = subtract_frame_transforms(t1, q1, t2, q2)
    t2_rec = t1 + quat_apply(q1, p12)
    q2_rec = quat_mul(q1, q12)
    assert (t2 - t2_rec).abs().max().item() < 1e-5
    assert quat_error_magnitude(q2, q2_rec).max().item() < 1e-5
    print("[PASS] Test 1: Differentiable rotations & zero-angle gradient safety")


def test_2_kinematics_urdf_mjcf_and_joint_permutation() -> None:
    torch.manual_seed(1)
    fk_sdk = FastTreeKinematics(env_joint_names=G1_29DOF_SDK_JOINT_NAMES, device=DEVICE)

    # Permute joint names arbitrarily (simulating PhysX BFS vs URDF DFS joint order)
    perm = torch.randperm(29)
    inv_perm = torch.argsort(perm)
    perm_names = [G1_29DOF_SDK_JOINT_NAMES[i] for i in perm.tolist()]
    fk_perm = FastTreeKinematics(env_joint_names=perm_names, device=DEVICE)

    B = 16
    root_pos = torch.randn(B, 3, device=DEVICE)
    root_quat = quat_normalize(torch.randn(B, 4, device=DEVICE))
    q_sdk = torch.randn(B, 29, device=DEVICE) * 0.3
    qd_sdk = torch.randn(B, 29, device=DEVICE) * 0.5
    root_v = torch.randn(B, 3, device=DEVICE)
    root_w = torch.randn(B, 3, device=DEVICE)

    q_perm = q_sdk[:, perm]
    qd_perm = qd_sdk[:, perm]

    res_a = fk_sdk(root_pos, root_quat, q_sdk, root_v, root_w, qd_sdk)
    res_b = fk_perm(root_pos, root_quat, q_perm, root_v, root_w, qd_perm)

    assert (res_a.tracked_pos_w - res_b.tracked_pos_w).abs().max().item() < 1e-6
    assert (res_a.tracked_lin_vel_w - res_b.tracked_lin_vel_w).abs().max().item() < 1e-6
    assert (res_a.tracked_ang_vel_w - res_b.tracked_ang_vel_w).abs().max().item() < 1e-6
    assert (res_a.contact_pos_w - res_b.contact_pos_w).abs().max().item() < 1e-6
    assert (fk_perm.action_scale[inv_perm] - fk_sdk.action_scale).abs().max().item() < 1e-6

    # Also test URDF XML parser via temporary standard URDF generated from G1 tree
    with tempfile.TemporaryDirectory() as tmpdir:
        urdf_file = pathlib.Path(tmpdir) / "g1_test.urdf"
        lines = ['<robot name="g1_29dof">']
        from sugar_rl.supermimic.urdf_kinematics import _BUILTIN_G1_29DOF_TREE

        for row in _BUILTIN_G1_29DOF_TREE:
            lines.append(f'  <link name="{row[1]}"/>')
        for row in _BUILTIN_G1_29DOF_TREE[1:]:
            parent_lk, child_lk, j_name, pos, quat, axis, lo, hi = row
            # Convert quat back to rpy for URDF <origin>
            R_m = quat_to_rotmat(torch.tensor(quat, dtype=torch.float64))
            pitch = math.asin(max(-1.0, min(1.0, -float(R_m[2, 0]))))
            roll = math.atan2(float(R_m[2, 1]), float(R_m[2, 2]))
            yaw = math.atan2(float(R_m[1, 0]), float(R_m[0, 0]))
            xyz_s = f"{pos[0]} {pos[1]} {pos[2]}"
            rpy_s = f"{roll} {pitch} {yaw}"
            if j_name is None:
                lines.append(f'  <joint name="fix_{child_lk}" type="fixed">')
                lines.append(f'    <parent link="{parent_lk}"/><child link="{child_lk}"/>')
                lines.append(f'    <origin xyz="{xyz_s}" rpy="{rpy_s}"/>')
                lines.append("  </joint>")
            else:
                ax_s = f"{axis[0]} {axis[1]} {axis[2]}"
                lines.append(f'  <joint name="{j_name}" type="revolute">')
                lines.append(f'    <parent link="{parent_lk}"/><child link="{child_lk}"/>')
                lines.append(f'    <origin xyz="{xyz_s}" rpy="{rpy_s}"/>')
                lines.append(f'    <axis xyz="{ax_s}"/>')
                lines.append(f'    <limit lower="{lo}" upper="{hi}" effort="88" velocity="32"/>')
                lines.append("  </joint>")
        lines.append("</robot>")
        urdf_file.write_text("\n".join(lines), encoding="utf-8")

        fk_urdf = FastTreeKinematics(urdf_or_xml_path=urdf_file, device=DEVICE)
        res_u = fk_urdf(root_pos, root_quat, q_sdk, root_v, root_w, qd_sdk)
        assert (res_a.tracked_pos_w - res_u.tracked_pos_w).abs().max().item() < 1e-4

    # Optional check against real MuJoCo MJCF file if present locally
    local_mjcf = REPO_ROOT.parent.parent / "papers" / "gmr" / "code-readonly" / "assets" / "unitree_g1" / "g1_mocap_29dof.xml"
    if local_mjcf.is_file():
        fk_mjcf = FastTreeKinematics(urdf_or_xml_path=local_mjcf, device=DEVICE)
        res_m = fk_mjcf(root_pos, root_quat, q_sdk, root_v, root_w, qd_sdk)
        assert (res_a.tracked_pos_w - res_m.tracked_pos_w).abs().max().item() < 1e-4

    # Check joint weights properties
    jw = fk_sdk.compute_joint_weights()
    assert abs(float(jw.mean().item()) - 1.0) < 1e-5
    hip_idx = G1_29DOF_SDK_JOINT_NAMES.index("left_hip_pitch_joint")
    wrist_idx = G1_29DOF_SDK_JOINT_NAMES.index("left_wrist_yaw_joint")
    assert jw[hip_idx] > jw[wrist_idx], "Hip joint weight must exceed distal wrist joint weight!"
    print("[PASS] Test 2: MuJoCo-free URDF FK, joint permutation & error-propagation weights")


class _MockMotionData:
    """Synthetic reference motion tensor container matching SUGAR's `MotionLoader` attributes."""

    def __init__(self, fk: FastTreeKinematics, num_motion: int = 4, T: int = 80, device: torch.device = DEVICE):
        self.num_motion = num_motion
        self.time_step_total_permotion = torch.full((num_motion,), T, dtype=torch.long, device=device)

        t_grid = torch.linspace(0.0, 1.5, T, device=device).view(1, T, 1)
        q_base = fk.default_joint_pos.view(1, 1, 29).expand(num_motion, T, 29)
        self.joint_pos = q_base + 0.1 * torch.sin(2.0 * math.pi * t_grid)
        self.joint_vel = 0.2 * math.pi * torch.cos(2.0 * math.pi * t_grid).expand(num_motion, T, 29)

        root_p = torch.zeros(num_motion, T, 3, device=device)
        root_p[..., 0] = 0.2 * t_grid.squeeze(-1)
        root_p[..., 2] = 0.76
        root_q = torch.zeros(num_motion, T, 4, device=device)
        root_q[..., 0] = 1.0
        root_v = torch.zeros(num_motion, T, 3, device=device)
        root_v[..., 0] = 0.13
        root_w = torch.zeros(num_motion, T, 3, device=device)

        fk_res = fk(
            root_p.reshape(-1, 3),
            root_q.reshape(-1, 4),
            self.joint_pos.reshape(-1, 29),
            root_v.reshape(-1, 3),
            root_w.reshape(-1, 3),
            self.joint_vel.reshape(-1, 29),
        )
        self.body_pos_w = fk_res.tracked_pos_w.reshape(num_motion, T, 14, 3)
        self.body_quat_w = fk_res.tracked_quat_w.reshape(num_motion, T, 14, 4)
        self.body_lin_vel_w = fk_res.tracked_lin_vel_w.reshape(num_motion, T, 14, 3)
        self.body_ang_vel_w = fk_res.tracked_ang_vel_w.reshape(num_motion, T, 14, 3)

        # Place box right between the robot's hands
        self.obj_pos = fk_res.anchor_pos_w.reshape(num_motion, T, 3).clone()
        self.obj_pos[..., 0] += 0.30
        self.obj_quat = root_q.clone()
        self.obj_lin_vel = root_v.clone()
        self.obj_ang_vel = root_w.clone()
        self.contact_label = torch.ones(num_motion, T, dtype=torch.bool, device=device)


def test_3_observations_and_all_6_task_rewards() -> None:
    torch.manual_seed(2)
    fk = FastTreeKinematics(device=DEVICE)
    mock_m = _MockMotionData(fk, device=DEVICE)
    ref_adapter = MotionReferenceAdapter(mock_m)

    B = 12
    m_ids = torch.arange(B, device=DEVICE) % mock_m.num_motion
    t_steps = torch.full((B,), 5, dtype=torch.long, device=DEVICE)
    ref_frame = ref_adapter.get_frame(m_ids, t_steps)
    ref_fut = ref_adapter.get_future_window(m_ids, t_steps)

    # Construct exact reference state s_perfect and perturbed state s_bad
    s_perfect = SugarHOITask.pack_state(
        root_pos=ref_frame.body_pos_w[:, 0],
        root_quat=ref_frame.body_quat_w[:, 0],
        q=ref_frame.joint_pos,
        root_lin_vel=ref_frame.body_lin_vel_w[:, 0],
        root_ang_vel=ref_frame.body_ang_vel_w[:, 0],
        qd=ref_frame.joint_vel,
        obj_pos=ref_frame.obj_pos_w,
        obj_quat=ref_frame.obj_quat_w,
        obj_lin_vel=ref_frame.obj_lin_vel_w,
        obj_ang_vel=ref_frame.obj_ang_vel_w,
    )
    s_bad = s_perfect.clone()
    s_bad[:, 0] += 1.0    # 1m robot anchor error -> triggers soft termination
    s_bad[:, 71] += 1.0   # 1m object pos error -> triggers soft termination

    last_act = torch.zeros(B, 29, device=DEVICE)

    for task_name in TASK_PROFILES:
        task = SugarHOITask(fk, task_name_or_id=task_name)
        obs_priv = task.build_privileged_obs(s_perfect, last_act, ref_fut)
        assert obs_priv.shape == (B, PRIVILEGED_OBS_DIM)
        assert torch.isfinite(obs_priv).all()

        hist = task.init_tracker_history_from_states(
            s_perfect.unsqueeze(1).expand(-1, 5, -1),
            last_act.unsqueeze(1).expand(-1, 5, -1),
        )
        hist = task.advance_tracker_history(hist, s_perfect, last_act)
        obs_trk = task.build_tracker_obs(s_perfect, ref_frame.tracker_command_36(), hist, add_noise=True)
        assert obs_trk.shape == (B, TRACKER_OBS_DIM)
        assert torch.isfinite(obs_trk).all()

        r_good, p_term_good, _ = task.compute_reward_and_termination(
            s_perfect, s_perfect, last_act, last_act, ref_frame
        )
        r_bad, p_term_bad, _ = task.compute_reward_and_termination(
            s_perfect, s_bad, last_act, last_act, ref_frame
        )
        assert (r_good > r_bad).all(), f"{task_name}: perfect tracking must yield higher reward than bad state!"
        assert p_term_good.mean().item() < 0.05
        assert p_term_bad.mean().item() > 0.99

    print("[PASS] Test 3: 890-D Refiner & 510-D Tracker observations + all 6 SUGAR task rewards/terminations")


def test_4_world_model_se2_invariance() -> None:
    torch.manual_seed(3)
    fk = FastTreeKinematics(device=DEVICE)
    task = SugarHOITask(fk, "CarryBox")

    B = 16
    s0 = SugarHOITask.pack_state(
        root_pos=torch.randn(B, 3, device=DEVICE),
        root_quat=quat_normalize(torch.randn(B, 4, device=DEVICE)),
        q=torch.randn(B, 29, device=DEVICE) * 0.2,
        root_lin_vel=torch.randn(B, 3, device=DEVICE),
        root_ang_vel=torch.randn(B, 3, device=DEVICE),
        qd=torch.randn(B, 29, device=DEVICE) * 0.2,
        obj_pos=torch.randn(B, 3, device=DEVICE),
        obj_quat=quat_normalize(torch.randn(B, 4, device=DEVICE)),
        obj_lin_vel=torch.randn(B, 3, device=DEVICE),
        obj_ang_vel=torch.randn(B, 3, device=DEVICE),
    )
    feat_0 = task.state_features(s0)

    # Apply random global horizontal translation (dx, dy, 0) and global yaw rotation d_psi
    psi = torch.randn(B, device=DEVICE) * math.pi
    q_yaw = torch.stack(
        [torch.cos(0.5 * psi), torch.zeros_like(psi), torch.zeros_like(psi), torch.sin(0.5 * psi)], dim=-1
    )
    shift_xy = torch.cat([torch.randn(B, 2, device=DEVICE) * 5.0, torch.zeros(B, 1, device=DEVICE)], dim=-1)

    rp, rq, q, rv, rw, qd, op, oq, ov, ow = SugarHOITask.unpack_state(s0)
    s_transformed = SugarHOITask.pack_state(
        root_pos=quat_apply(q_yaw, rp) + shift_xy,
        root_quat=quat_mul(q_yaw, rq),
        q=q,
        root_lin_vel=quat_apply(q_yaw, rv),
        root_ang_vel=quat_apply(q_yaw, rw),
        qd=qd,
        obj_pos=quat_apply(q_yaw, op) + shift_xy,
        obj_quat=quat_mul(q_yaw, oq),
        obj_lin_vel=quat_apply(q_yaw, ov),
        obj_ang_vel=quat_apply(q_yaw, ow),
    )
    feat_t = task.state_features(s_transformed)
    max_diff = (feat_0 - feat_t).abs().max().item()
    assert max_diff < 1e-4, f"SE(2) invariance violated: max_diff={max_diff}"
    print(f"[PASS] Test 4: JointWorldModel SE(2) translation/yaw invariance (max_diff={max_diff:.2e})")


def test_5_replay_buffer_push_isolation_and_history_padding() -> None:
    torch.manual_seed(4)
    buf = HOIReplayBuffer(capacity=32, num_envs=4, device=DEVICE)
    s_clean = torch.ones(4, SDIM, device=DEVICE)
    s_corrupt = torch.full((4, SDIM), 9999.0, device=DEVICE)
    act = torch.ones(4, 29, device=DEVICE)
    c = torch.zeros(4, CONTACT_DIM, device=DEVICE)
    m_id = torch.zeros(4, dtype=torch.long, device=DEVICE)

    ep = torch.arange(4, dtype=torch.int64, device=DEVICE)
    for t in range(20):
        if t == 9:
            # Simulate an external velocity push at t=9: keep true `ep` for 5-frame history, mark transition invalid
            buf.add(
                s_clean * float(t + 1),
                act,
                act * float(t + 1),
                s_corrupt,
                c,
                m_id,
                m_id + t,
                ep,
                valid_transition=torch.zeros(4, dtype=torch.bool, device=DEVICE),
            )
        else:
            buf.add(s_clean * float(t + 1), act, act * float(t + 1), s_clean * float(t + 2), c, m_id, m_id + t, ep)

    wm_batch = buf.sample_wm_sequences(batch_size=256, seq_len=8)
    assert wm_batch is not None
    assert (wm_batch.next_states < 1000.0).all(), "Broken/pushed step leaked into WM training sequence!"

    starts = buf.sample_imagination_starts(batch_size=128, need_history=True)
    assert starts.hist_states.shape == (128, 5, SDIM)
    assert starts.hist_last_actions.shape == (128, 5, 29)
    print("[PASS] Test 5: HOIReplayBuffer push/reset boundary isolation & 5-frame history padding")


def test_6_32_step_hoi_bptt_gradients() -> None:
    torch.manual_seed(5)
    fk = FastTreeKinematics(device=DEVICE)
    task = SugarHOITask(fk, "CarryBox")
    mock_m = _MockMotionData(fk, device=DEVICE)
    ref_adapter = MotionReferenceAdapter(mock_m)

    wm = JointWorldModel().to(DEVICE)
    # Give WM non-trivial coupling from actions to object motion (as learned after contact)
    with torch.no_grad():
        nn.init.normal_(wm.delta_head.weight, std=0.05)

    policy = SuperMimicPolicy(
        obs_dim=PRIVILEGED_OBS_DIM,
        default_joint_pos=fk.default_joint_pos,
        action_scale=fk.action_scale,
    ).to(DEVICE)

    B = 8
    m_ids = torch.zeros(B, dtype=torch.long, device=DEVICE)
    t_0 = torch.zeros(B, dtype=torch.long, device=DEVICE)
    ref0 = ref_adapter.get_frame(m_ids, t_0)
    s_cur = SugarHOITask.pack_state(
        ref0.body_pos_w[:, 0],
        ref0.body_quat_w[:, 0],
        ref0.joint_pos,
        ref0.body_lin_vel_w[:, 0],
        ref0.body_ang_vel_w[:, 0],
        ref0.joint_vel,
        ref0.obj_pos_w,
        ref0.obj_quat_w,
        ref0.obj_lin_vel_w,
        ref0.obj_ang_vel_w,
    )
    prev_a = torch.zeros(B, 29, device=DEVICE)
    xi = torch.zeros(B, XI_DIM, device=DEVICE)

    # Differentiate purely the OBJECT tracking reward over H=32 steps w.r.t. Policy weights!
    obj_return = torch.zeros(B, device=DEVICE)
    for tau in range(32):
        t_cur = t_0 + tau
        fk_cur = task.run_fk(s_cur)
        ref_cur = ref_adapter.get_frame(m_ids, t_cur)
        obs = task.build_privileged_obs(s_cur, prev_a, ref_adapter.get_future_window(m_ids, t_cur), fk_res=fk_cur)
        a_cur, _ = policy.act(obs, deterministic=False)
        s_next, c_logits = wm.step(task, s_cur, a_cur, xi, fk_res=fk_cur)
        obj_pos_err = ((s_next[:, 71:74] - ref_cur.obj_pos_w) ** 2).sum(dim=-1)
        r_obj_only = torch.exp(-obj_pos_err / 0.09) + 0.1 * torch.sigmoid(c_logits[:, 0])
        obj_return = obj_return + (0.99**tau) * r_obj_only
        s_cur = s_next
        prev_a = a_cur

    loss = -obj_return.mean()
    loss.backward()

    grad_norms = [p.grad.norm().item() for p in policy.parameters() if p.grad is not None]
    total_gnorm = sum(grad_norms)
    assert total_gnorm > 0.0 and math.isfinite(total_gnorm), f"Invalid object-to-policy BPTT grad norm: {total_gnorm}"
    print(f"[PASS] Test 6: 32-step human-object BPTT gradients verified (||grad_theta J_obj|| = {total_gnorm:.4e})")


class _SyntheticSugarBridge:
    """Lightweight GPU physics bridge mimicking `SugarEnvBridge` for full trainer integration testing."""

    def __init__(self, stage: str, num_envs: int = 16, device: torch.device = DEVICE):
        self.device = device
        self.num_envs = num_envs
        self.fk = FastTreeKinematics(device=device)
        self.task = SugarHOITask(self.fk, "CarryBox")
        self.mock_m = _MockMotionData(self.fk, device=device)
        self.motion_ref = MotionReferenceAdapter(self.mock_m)
        self.teacher_motion_ref = self.motion_ref
        self.stage = stage

        self.m_ids = torch.arange(num_envs, device=device) % self.mock_m.num_motion
        self.t_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.last_act = torch.zeros(num_envs, 29, device=device)

        ref0 = self.motion_ref.get_frame(self.m_ids, self.t_steps)
        self.state = SugarHOITask.pack_state(
            ref0.body_pos_w[:, 0],
            ref0.body_quat_w[:, 0],
            ref0.joint_pos,
            ref0.body_lin_vel_w[:, 0],
            ref0.body_ang_vel_w[:, 0],
            ref0.joint_vel,
            ref0.obj_pos_w,
            ref0.obj_quat_w,
            ref0.obj_lin_vel_w,
            ref0.obj_ang_vel_w,
        )
        self.hist = self.task.init_tracker_history_from_states(
            self.state.unsqueeze(1).expand(-1, 5, -1),
            self.last_act.unsqueeze(1).expand(-1, 5, -1),
        )
        self._pre_reset_state = self.state.clone()
        self._pre_reset_contacts = self.get_ground_truth_contacts()
        self._last_terminated = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.current_obs_dict = self._make_obs()

    def _make_obs(self) -> dict[str, torch.Tensor]:
        fut = self.motion_ref.get_future_window(self.m_ids, self.t_steps)
        priv = self.task.build_privileged_obs(self.state, self.last_act, fut)
        if self.stage == "refiner":
            return {"policy": priv, "critic": priv}
        cmd = self.motion_ref.get_frame(self.m_ids, self.t_steps).tracker_command_36()
        trk = self.task.build_tracker_obs(self.state, cmd, self.hist)
        return {"policy": trk, "critic": priv, "teacher": priv}

    def extract_xi(self) -> torch.Tensor:
        xi = torch.zeros(self.num_envs, XI_DIM, device=self.device)
        xi[:, :5] = 1.0
        return xi

    def get_joint_state(self) -> torch.Tensor:
        return self.state.clone()

    def get_motion_cursor(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.m_ids.clone(), self.t_steps.clone()

    def get_last_action(self) -> torch.Tensor:
        return self.last_act.clone()

    def get_ground_truth_contacts(self) -> torch.Tensor:
        c = torch.zeros(self.num_envs, CONTACT_DIM, device=self.device)
        c[:, 0] = 1.0
        c[:, 2:4] = 1.0
        return c

    def get_feet_air_time(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 2, device=self.device)

    def get_pre_reset_state(self) -> torch.Tensor:
        return self._pre_reset_state.clone()

    def get_pre_reset_contacts(self) -> torch.Tensor:
        return self._pre_reset_contacts.clone()

    def get_last_terminated(self) -> torch.Tensor:
        return self._last_terminated.clone()

    def step(self, raw_action: torch.Tensor):
        # Simple damped spring towards PD target + coupled object motion
        q_sp = self.task.raw_action_to_setpoint(raw_action)
        rp, rq, q, rv, rw, qd, op, oq, ov, ow = SugarHOITask.unpack_state(self.state)
        qd_next = 0.8 * qd + 5.0 * (q_sp - q) * 0.02
        q_next = q + qd_next * 0.02
        rp_next = rp + rv * 0.02
        op_next = op + ov * 0.02 + 0.002 * raw_action[:, :3]

        s_next = SugarHOITask.pack_state(rp_next, rq, q_next, rv, rw, qd_next, op_next, oq, ov, ow)
        ref_cur = self.motion_ref.get_frame(self.m_ids, self.t_steps)
        rew, p_term, _ = self.task.compute_reward_and_termination(
            self.state, s_next, raw_action, self.last_act, ref_cur=ref_cur
        )

        self._pre_reset_state = s_next.clone()
        self._pre_reset_contacts = self.get_ground_truth_contacts()

        self.t_steps = self.t_steps + 1
        terminated = p_term > 0.95
        timeouts = (self.t_steps >= 60) & (~terminated)
        dones = timeouts | terminated
        pushed = self.t_steps == 25
        self._last_terminated = terminated.clone()

        if dones.any():
            self.t_steps[dones] = 0
            r_init = self.motion_ref.get_frame(self.m_ids[dones], self.t_steps[dones])
            s_next[dones] = SugarHOITask.pack_state(
                r_init.body_pos_w[:, 0],
                r_init.body_quat_w[:, 0],
                r_init.joint_pos,
                r_init.body_lin_vel_w[:, 0],
                r_init.body_ang_vel_w[:, 0],
                r_init.joint_vel,
                r_init.obj_pos_w,
                r_init.obj_quat_w,
                r_init.obj_lin_vel_w,
                r_init.obj_ang_vel_w,
            )

        self.state = s_next
        self.last_act = raw_action.clone()
        self.hist = self.task.advance_tracker_history(self.hist, self.state, self.last_act)
        self.current_obs_dict = self._make_obs()
        return self.current_obs_dict, rew, dones, timeouts, pushed, {"time_outs": timeouts}


def test_7_end_to_end_refiner_and_tracker_pipeline() -> None:
    torch.manual_seed(6)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # 1. Stage 1: Train SuperMimic Refiner (890-D)
        refiner_bridge = _SyntheticSugarBridge(stage="refiner", num_envs=16, device=DEVICE)
        cfg = SuperMimicTrainCfg(
            steps_per_env=12,
            replay_capacity=48,
            wm_hidden_dims=(128, 128),
            actor_hidden_dims=(128, 64),
            wm_seq_len=6,
            wm_updates_per_iter=3,
            wm_batch_size=64,
            wm_warmup_iters=1,
            imagination_horizon=16,
            policy_updates_per_iter=2,
            policy_batch_size=16,
            save_interval=2,
            enable_tensorboard=False,
        )
        refiner_trainer = SuperMimicTrainer(refiner_bridge, log_dir=tmp / "refiner", cfg=cfg)
        assert refiner_trainer.stage == "refiner"
        refiner_ckpt = refiner_trainer.learn(max_iterations=3)
        assert refiner_ckpt.is_file()

        # 2. Stage 2: Train SuperMimic Tracker (510-D) with frozen Stage 1 Refiner Teacher!
        tracker_bridge = _SyntheticSugarBridge(stage="tracker", num_envs=16, device=DEVICE)
        tracker_trainer = SuperMimicTrainer(
            tracker_bridge,
            log_dir=tmp / "tracker",
            cfg=cfg,
            teacher_ckpt=refiner_ckpt,
        )
        assert tracker_trainer.stage == "tracker"
        assert tracker_trainer.teacher_policy is not None
        tracker_ckpt = tracker_trainer.learn(max_iterations=3)
        assert tracker_ckpt.is_file()

        # 3. Standalone Deployment Inference Load Check
        deployed_tracker = load_supermimic_policy(tracker_ckpt, device=DEVICE)
        obs_test = tracker_bridge.current_obs_dict["policy"]
        act_out = deployed_tracker.act_inference(obs_test)
        assert act_out.shape == (16, 29) and torch.isfinite(act_out).all()

    print("[PASS] Test 7: Full Stage 1 (SuperMimic Refiner) -> Stage 2 (SuperMimic Tracker + Teacher BC) -> Inference")


def test_8_review_regressions_obs_xi_com_and_rewards() -> None:
    torch.manual_seed(7)
    fk = FastTreeKinematics(device=DEVICE)
    mock_m = _MockMotionData(fk, device=DEVICE)

    # 1. H2 & L5: Strict per-slice alignment assertion + anchor_only MotionReferenceAdapter
    ref_full = MotionReferenceAdapter(mock_m, anchor_only=False)
    ref_anchor = MotionReferenceAdapter(mock_m, anchor_only=True)
    m_ids = torch.tensor([0, 1, 2, 3], device=DEVICE)
    t_s = torch.tensor([3, 7, 11, 15], device=DEVICE)
    w_full = ref_full.get_future_window(m_ids, t_s)
    w_anch = ref_anchor.get_future_window(m_ids, t_s)
    assert (w_full.anchor_pos_w - w_anch.anchor_pos_w).abs().max().item() < 1e-6
    assert (w_full.joint_pos - w_anch.joint_pos).abs().max().item() < 1e-6

    obs_base = torch.randn(4, PRIVILEGED_OBS_DIM, device=DEVICE)
    diff_ok, _ = assert_privileged_obs_aligned(obs_base, obs_base.clone(), atol=5e-3)
    assert diff_ok == 0.0
    obs_bad = obs_base.clone()
    obs_bad[2, 876] += 0.02  # Inject 2cm mismatch into `obj_pos_b` (875:878)
    raised = False
    try:
        assert_privileged_obs_aligned(obs_base, obs_bad, atol=5e-3, label="critic")
    except AssertionError as exc:
        raised = True
        assert "obj_pos_b" in str(exc), f"Expected offending slice name 'obj_pos_b' in error: {exc}"
    assert raised, "assert_privileged_obs_aligned failed to raise on 0.02 slice mismatch!"

    # 2. H4 & L1: `default_joint_pos_nominal` vs randomized env0 + body COM linear velocity lever-arm
    nominal = torch.linspace(-0.2, 0.2, 29, device=DEVICE)
    delta_per_env = torch.randn(4, 29, device=DEVICE) * 0.05
    delta_per_env[0] = 0.05  # Deliberate non-zero env0 bias!
    com_offsets = torch.zeros(4, fk.num_links, 3, device=DEVICE)
    com_offsets[:, :, 2] = 0.08  # 8cm local +Z COM offset on every link

    class _MockRobotData:
        default_joint_pos_nominal = nominal
        default_joint_pos = nominal.unsqueeze(0) + delta_per_env
        body_com_pos_b = com_offsets

    class _MockRobot:
        joint_names = list(G1_29DOF_SDK_JOINT_NAMES)
        body_names = list(fk.link_names)
        data = _MockRobotData()

    fk_com = FastTreeKinematics(device=DEVICE)
    fk_com.sync_from_isaaclab_robot(_MockRobot(), action_scale=fk.action_scale)
    assert (fk_com.default_joint_pos - nominal).abs().max().item() < 1e-6, "env0 random bias leaked into nominal!"

    task_cb = SugarHOITask(fk_com, "CarryBox", stage="refiner")
    xi = torch.zeros(4, XI_DIM, device=DEVICE)
    xi[:, 5:34] = delta_per_env
    act = torch.randn(4, 29, device=DEVICE)
    q_sp = task_cb.raw_action_to_setpoint(act, xi=xi)
    expected_sp = nominal.unsqueeze(0) + delta_per_env + fk_com.action_scale.unsqueeze(0) * act
    assert (q_sp - expected_sp).abs().max().item() < 1e-6

    # Verify rigid-body COM velocity lever-arm: pure angular spin around Y at q=0, qd=0
    rp = torch.zeros(4, 3, device=DEVICE)
    rq = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEVICE).expand(4, 4)
    q_zero = torch.zeros(4, 29, device=DEVICE)
    qd_zero = torch.zeros(4, 29, device=DEVICE)
    w_spin = torch.tensor([[0.0, 2.0, 0.0]], device=DEVICE).expand(4, 3)
    # Root origin at (0,0,0) motionless -> root COM at (0,0,0.08) has v_root_com = w x c_root = (0.16, 0, 0)
    v_root_com = torch.cross(w_spin, com_offsets[:, 0], dim=-1)
    fk_spin = fk_com(rp, rq, q_zero, v_root_com, w_spin, qd_zero)
    for k, lk_idx in enumerate(fk_com.tracked_link_indices.tolist()):
        com_w = torch.einsum("bij,bj->bi", fk_spin.tracked_rotmat_w[:, k], com_offsets[:, lk_idx])
        r_com_w = fk_spin.tracked_pos_w[:, k] + com_w
        v_exact = torch.cross(w_spin, r_com_w, dim=-1)
        assert (fk_spin.tracked_lin_vel_w[:, k] - v_exact).abs().max().item() < 1e-5

    # Verify `joint_pos_rel` in both 890-D PrivilegedCfg [788:817] and Tracker proprio subtracts `nominal + delta_env`
    s_test = SugarHOITask.pack_state(
        rp, rq, nominal.unsqueeze(0) + delta_per_env + 0.123, v_root_com, w_spin, qd_zero, rp, rq, rp, rp
    )
    obs_priv = task_cb.build_privileged_obs(s_test, act, w_full, xi=xi)
    assert (obs_priv[:, 788:817] - 0.123).abs().max().item() < 1e-6
    _, q_rel_prop, _, _, _ = task_cb.single_step_proprio(s_test, act, xi=xi)
    assert (q_rel_prop - 0.123).abs().max().item() < 1e-6

    # 3. M1 & M2: Unbroken same-episode history across push + earliest-action padding on new episode start
    rb_ep10 = HOIReplayBuffer(capacity=16, num_envs=1, device=DEVICE)
    s1 = torch.ones(1, SDIM, device=DEVICE)
    c1 = torch.zeros(1, CONTACT_DIM, device=DEVICE)
    z_id = torch.zeros(1, dtype=torch.long, device=DEVICE)
    ep0 = torch.tensor([10], dtype=torch.int64, device=DEVICE)
    for step_i in range(5):
        valid_tr = torch.tensor([step_i != 1], dtype=torch.bool, device=DEVICE)  # push at step 1!
        a_i = torch.full((1, 29), float(step_i + 1), device=DEVICE)
        rb_ep10.add(s1 * float(step_i + 1), a_i, a_i, s1 * float(step_i + 2), c1, z_id, z_id + step_i, ep0, valid_tr)
    # Manually check when ring index 4 (5th step) is sampled:
    torch.manual_seed(0)
    for _ in range(32):
        st_ep10 = rb_ep10.sample_imagination_starts(64, need_history=True)
        mask_idx4 = st_ep10.time_steps == 4
        if mask_idx4.any():
            # All 5 history states [1, 2, 3, 4, 5] must be preserved across the push at step 1!
            expected_5 = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=DEVICE)
            assert (st_ep10.hist_states[mask_idx4][0, :, 0] - expected_5).abs().max().item() < 1e-5
            break

    # Force check on single-frame new episode padding:
    rb_new = HOIReplayBuffer(capacity=16, num_envs=1, device=DEVICE)
    rb_new.add(
        s1 * 9.0,
        torch.ones(1, 29, device=DEVICE),
        torch.full((1, 29), 0.42, device=DEVICE),
        s1,
        c1,
        z_id,
        z_id,
        torch.tensor([77], dtype=torch.int64, device=DEVICE),
    )
    st_new = rb_new.sample_imagination_starts(4, need_history=True)
    assert (st_new.hist_last_actions - 0.42).abs().max().item() < 1e-3, "First-step action padding reverted to zero!"

    # 4. M3: Stage-aware PushBox profile, undesired contact body count scaling, and `feet_air_time` penalty
    p_ref = resolve_task_profile("PushBox", stage="refiner")
    p_trk = resolve_task_profile("PushBox", stage="tracker")
    assert p_ref.undesired_weight == -0.1 and p_ref.undesired_threshold == 1.0
    assert p_trk.undesired_weight == -1.0 and p_trk.undesired_threshold == 0.1

    task_push_trk = SugarHOITask(fk, "PushBox", stage="tracker")
    f0 = ref_full.get_frame(m_ids, t_s)
    s_perf = SugarHOITask.pack_state(
        f0.body_pos_w[:, 0], f0.body_quat_w[:, 0], f0.joint_pos,
        f0.body_lin_vel_w[:, 0], f0.body_ang_vel_w[:, 0], f0.joint_vel,
        f0.obj_pos_w, f0.obj_quat_w, f0.obj_lin_vel_w, f0.obj_ang_vel_w,
    )
    logits_no_undes = torch.tensor([[10.0, -10.0, -10.0, -10.0, -20.0]], device=DEVICE).expand(4, 5)
    logits_half_undes = torch.tensor([[10.0, -10.0, -10.0, -10.0, 0.0]], device=DEVICE).expand(4, 5)  # sigmoid(0)=0.5 -> 6 bodies
    r_clean, _, _ = task_push_trk.compute_reward_and_termination(s_perf, s_perf, act, act, ref_cur=f0, contact_logits=logits_no_undes)
    r_undes, _, _ = task_push_trk.compute_reward_and_termination(s_perf, s_perf, act, act, ref_cur=f0, contact_logits=logits_half_undes)
    expected_diff = 0.5 * float(task_push_trk.profile.num_undesired_bodies) * 1.0 * 0.02  # 6 * 1.0 * 0.02 = 0.12
    assert abs(float((r_clean[0] - r_undes[0]).item()) - expected_diff) < 1e-4

    # Feet air time: short swing (0.05s -> 0.07s < 0.25s) landing at t=60 (>50) incurs negative penalty; long swing (0.35s) incurs 0
    logits_land = torch.tensor([[10.0, -10.0, 20.0, -20.0, -20.0]], device=DEVICE).expand(4, 5)
    prev_swing = torch.zeros(4, 2, device=DEVICE)
    air_short = torch.tensor([[0.05, 0.0]], device=DEVICE).expand(4, 2)
    air_long = torch.tensor([[0.35, 0.0]], device=DEVICE).expand(4, 2)
    t_late = torch.full((4,), 60, dtype=torch.long, device=DEVICE)
    r_short, _, info_s = task_push_trk.compute_reward_and_termination(
        s_perf, s_perf, act, act, ref_cur=f0, contact_logits=logits_land,
        feet_air_time=air_short, prev_feet_gnd=prev_swing, time_steps=t_late,
    )
    r_long, _, info_l = task_push_trk.compute_reward_and_termination(
        s_perf, s_perf, act, act, ref_cur=f0, contact_logits=logits_land,
        feet_air_time=air_long, prev_feet_gnd=prev_swing, time_steps=t_late,
    )
    assert float(info_l["rew/feet_air_time"].abs().max().item()) < 1e-5
    # Expected gap: (0.25 - (0.05 + 0.02)) * 1.5 * 0.02 = 0.0054
    assert abs(float((r_long[0] - r_short[0]).item()) - 0.0054) < 1e-4

    # Stationary stand/bend reference feet (zero XY speed) must receive ZERO feet_air_time penalty
    from sugar_rl.supermimic.hoi_task import RefFrame
    f_still = RefFrame(
        joint_pos=f0.joint_pos, joint_vel=f0.joint_vel,
        body_pos_w=f0.body_pos_w, body_quat_w=f0.body_quat_w,
        body_lin_vel_w=torch.zeros_like(f0.body_lin_vel_w),
        body_ang_vel_w=torch.zeros_like(f0.body_ang_vel_w),
        obj_pos_w=f0.obj_pos_w, obj_quat_w=f0.obj_quat_w,
        obj_lin_vel_w=f0.obj_lin_vel_w, obj_ang_vel_w=f0.obj_ang_vel_w,
        contact_label=f0.contact_label,
    )
    _, _, info_still = task_push_trk.compute_reward_and_termination(
        s_perf, s_perf, act, act, ref_cur=f_still, contact_logits=logits_land,
        feet_air_time=air_short, prev_feet_gnd=prev_swing, time_steps=t_late,
    )
    assert float(info_still["rew/feet_air_time"].abs().max().item()) < 1e-6, "Standing feet_air_time gate failed!"
    print("[PASS] Test 8: Per-slice obs assertion, xi/COM kinematics, history padding & PushBox/feet_air_time rewards")


def test_9_timeout_bootstrap_resume_and_compile() -> None:
    torch.manual_seed(8)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # 1. H1: Exact current-step timeout bootstrap immune to post-reset `next_obs` contamination
        class _TimeoutContaminatedBridge(_SyntheticSugarBridge):
            def step(self, raw_action: torch.Tensor):
                N = self.num_envs
                rew = torch.full((N,), 2.0, device=self.device)
                dones = torch.ones(N, dtype=torch.bool, device=self.device)
                timeouts = torch.ones(N, dtype=torch.bool, device=self.device)
                pushed = torch.zeros(N, dtype=torch.bool, device=self.device)
                # Contaminate post-reset `current_obs_dict` with extreme values!
                bad_obs = torch.full((N, PRIVILEGED_OBS_DIM), 1e6, device=self.device)
                self.current_obs_dict = {"policy": bad_obs, "critic": bad_obs}
                return self.current_obs_dict, rew, dones, timeouts, pushed, {"time_outs": timeouts}

        t_bridge = _TimeoutContaminatedBridge(stage="refiner", num_envs=8, device=DEVICE)
        cfg_1step = SuperMimicTrainCfg(
            steps_per_env=1, replay_capacity=16, gamma=0.99,
            wm_hidden_dims=(128, 128), actor_hidden_dims=(128, 64), enable_tensorboard=False,
        )
        t_trainer = SuperMimicTrainer(t_bridge, log_dir=tmp / "timeout_test", cfg=cfg_1step)
        # Set critic to return a distinct linear function of input so bad_obs (1e6) would blow up if used!
        with torch.no_grad():
            for head in t_trainer._raw_critic.heads:
                for m in head.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.constant_(m.weight, 0.05)
                        nn.init.constant_(m.bias, 1.25)
            obs0 = t_bridge.current_obs_dict["critic"].clone()
            t_trainer._raw_critic.obs_rms.update(obs0)
            v0_expected = t_trainer.critic(obs0, update_rms=False, pessimistic=False)

        # Freeze obs_rms count huge so the single update inside collect_rollout doesn't shift v0_expected
        t_trainer._raw_critic.obs_rms.count.fill_(1e12)
        _, returns_flat, _ = t_trainer.collect_rollout()
        expected_ret = 2.0 + 0.99 * v0_expected
        assert (returns_flat - expected_ret).abs().max().item() < 1e-4, (
            f"Timeout bootstrap polluted by post-reset obs! got {returns_flat}, expected {expected_ret}"
        )

        # 2. M8 (`stage="auto"` ignores accidental `teacher_ckpt` on 890-D Refiner), M6 (value clip), M7 (resume & compile)
        ref_bridge = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        cfg_comp = SuperMimicTrainCfg(
            steps_per_env=6,
            replay_capacity=24,
            wm_hidden_dims=(128, 128),
            actor_hidden_dims=(128, 64),
            wm_seq_len=4,
            wm_updates_per_iter=1,
            wm_batch_size=16,
            wm_warmup_iters=0,
            imagination_horizon=4,
            policy_updates_per_iter=1,
            policy_batch_size=8,
            value_clip_range=(-25.0, 15.0),
            enable_tensorboard=False,
            compile_models=True,
            compile_backend="aot_eager",
        )
        dummy_ckpt = tmp / "dummy_refiner.pt"
        t_trainer.save_checkpoint(dummy_ckpt, iteration=7)

        # Passing `teacher_ckpt` to an 890-D Refiner bridge must stay in "refiner" stage
        trainer_comp = SuperMimicTrainer(
            ref_bridge, log_dir=tmp / "comp_refiner", cfg=cfg_comp, teacher_ckpt=dummy_ckpt
        )
        assert trainer_comp.stage == "refiner" and trainer_comp.teacher_policy is None

        # Verify resume advances to `iteration + 1 = 8`
        next_it = trainer_comp.load_checkpoint(dummy_ckpt)
        assert next_it == 8 and trainer_comp.current_iter == 8

        # Spike Critic head biases to +5000 to verify `value_clip_range=(-25, 15)` bounds imagined_return
        with torch.no_grad():
            for head in trainer_comp._raw_critic.heads:
                head[-1].bias.fill_(5000.0)
        trainer_comp.collect_rollout()
        pol_metrics = trainer_comp.update_policy(iteration=8)
        assert abs(pol_metrics["policy/imagined_return"]) < 100.0, (
            f"Critic spike leaked past value_clip_range: {pol_metrics['policy/imagined_return']}"
        )

        # Run compiled `learn` from iteration 8..10 and test `_orig_mod.` prefix stripping on load
        out_ckpt = trainer_comp.learn(max_iterations=10)
        raw_payload = torch.load(out_ckpt, map_location=DEVICE, weights_only=False)
        assert all(not k.startswith("_orig_mod.") for k in raw_payload["policy_state_dict"])
        prefixed_payload = dict(raw_payload)
        prefixed_payload["policy_state_dict"] = {
            f"_orig_mod.{k}": v for k, v in raw_payload["policy_state_dict"].items()
        }
        prefixed_ckpt = tmp / "prefixed_model.pt"
        torch.save(prefixed_payload, prefixed_ckpt)
        loaded_pol = load_supermimic_policy(prefixed_ckpt, device=DEVICE)
        act_check = loaded_pol.act_inference(ref_bridge.current_obs_dict["policy"])
        assert act_check.shape == (8, 29) and torch.isfinite(act_check).all()

        # Verify warm-start fine-tune mode (`reset_iter=True`, `load_optimizers=False`, `explore_std_scale=0.45`)
        cfg_ft = copy.deepcopy(cfg_comp)
        cfg_ft.compile_models = False
        cfg_ft.explore_std_scale = 0.45
        cfg_ft.policy_lr = 1e-4
        trainer_ft = SuperMimicTrainer(ref_bridge, log_dir=tmp / "ft_refiner", cfg=cfg_ft)
        reset_it = trainer_ft.load_checkpoint(out_ckpt, reset_iter=True, load_optimizers=False)
        assert reset_it == 0 and trainer_ft.current_iter == 0
        assert abs(trainer_ft.policy_opt.param_groups[0]["lr"] - 1e-4) < 1e-8
        assert abs(float(trainer_ft._explore_std_base.max().item()) - 0.30 * 0.45) < 1e-6

    print("[PASS] Test 9: Timeout bootstrap safety, value clipping, it+1/ft-reset resume & torch.compile interop")


class _SyntheticGeneratorDataset(torch.utils.data.Dataset):
    """In-memory low-dim dataset matching `GeneratorDataset` schema without requiring `zarr`."""

    def __init__(
        self, length: int = 12, horizon: int = 8, n_obs_steps: int = 1, use_target: bool = True, use_proprio: bool = False
    ) -> None:
        super().__init__()
        self.length = length
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.use_target = use_target
        self.use_proprio = bool(use_proprio)
        rng = torch.Generator().manual_seed(123)
        self._raw = {
            "action": torch.randn(length * horizon, 36, generator=rng).numpy(),
            "last_action": torch.randn(length * horizon, 36, generator=rng).numpy(),
            "obj_pos_b": torch.randn(length * horizon, 3, generator=rng).numpy(),
            "obj_ori_b": torch.randn(length * horizon, 6, generator=rng).numpy(),
            "joint_pos": torch.randn(length * horizon, 29, generator=rng).numpy(),
            "project_gravity": torch.randn(length * horizon, 3, generator=rng).numpy(),
            "target_obj_pos_b": torch.randn(length * horizon, 3, generator=rng).numpy(),
            "target_obj_ori_b": torch.randn(length * horizon, 6, generator=rng).numpy(),
        }

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict:
        s = idx * self.horizon
        e = s + self.horizon
        t_obs = s + self.n_obs_steps
        obs = {
            "obj_pos_b": torch.from_numpy(self._raw["obj_pos_b"][s:t_obs]),
            "obj_ori_b": torch.from_numpy(self._raw["obj_ori_b"][s:t_obs]),
            "last_action": torch.from_numpy(self._raw["last_action"][s:t_obs]),
        }
        if self.use_target:
            obs["target_obj_pos_b"] = torch.from_numpy(self._raw["target_obj_pos_b"][s:t_obs])
            obs["target_obj_ori_b"] = torch.from_numpy(self._raw["target_obj_ori_b"][s:t_obs])
        if self.use_proprio:
            obs["joint_pos"] = torch.from_numpy(self._raw["joint_pos"][s:t_obs])
            obs["project_gravity"] = torch.from_numpy(self._raw["project_gravity"][s:t_obs])
        return {"obs": obs, "action": torch.from_numpy(self._raw["action"][s:e])}

    def get_validation_dataset(self) -> "_SyntheticGeneratorDataset":
        return _SyntheticGeneratorDataset(
            length=4, horizon=self.horizon, n_obs_steps=self.n_obs_steps, use_target=self.use_target, use_proprio=self.use_proprio
        )

    def get_normalizer(self, mode: str = "limits", **kwargs):
        from sugar_il.model.common.normalizer import LinearNormalizer

        norm = LinearNormalizer()
        norm.fit(data=self._raw, last_n_dims=1, mode=mode, **kwargs)
        return norm


def test_10_colab_interrupt_auto_resume_and_generator_ckpt() -> None:
    import types
    from omegaconf import OmegaConf

    torch.manual_seed(10)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # --- Part A: SuperMimic auto_resume, replay warmup, corrupted-latest fallback & idempotent completion ---
        rl_dir = tmp / "refiner_interrupt_test"
        cfg_rl = SuperMimicTrainCfg(
            steps_per_env=3,           # Deliberately < wm_seq_len=6 to exercise auto-warmup on resume!
            replay_capacity=24,
            wm_hidden_dims=(128, 128),
            actor_hidden_dims=(128, 64),
            wm_seq_len=6,
            wm_updates_per_iter=1,
            wm_batch_size=16,
            wm_warmup_iters=0,
            imagination_horizon=4,
            policy_updates_per_iter=1,
            policy_batch_size=8,
            save_interval=2,
            enable_tensorboard=False,
        )
        b1 = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        t1 = SuperMimicTrainer(b1, log_dir=rl_dir, cfg=cfg_rl)
        assert t1.auto_resume() is None  # Clean start returns None
        t1.learn(max_iterations=3)       # Runs it=0,1,2 -> saves model_2.pt & model_latest.pt (next_iteration=3)
        assert (rl_dir / "model_latest.pt").is_file() and (rl_dir / "model_2.pt").is_file()
        assert not list(rl_dir.glob("*.tmp")), "Atomic save left stray .tmp files!"

        # Simulate Colab runtime reset & resume from model_latest.pt up to max_iterations=5
        b2 = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        t2 = SuperMimicTrainer(b2, log_dir=rl_dir, cfg=cfg_rl)
        resumed_p = t2.auto_resume()
        assert resumed_p == (rl_dir / "model_latest.pt") and t2.current_iter == 3
        final_p = t2.learn(max_iterations=5)  # Warms up empty replay to >=6 steps, then runs it=3,4
        assert t2.replay.size >= 6 and final_p == (rl_dir / "model_4.pt") and final_p.is_file()

        # Simulate corrupted model_latest.pt -> must gracefully fall back to highest valid model_4.pt!
        (rl_dir / "model_latest.pt").write_bytes(b"truncated_corrupt_bytes")
        b3 = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        t3 = SuperMimicTrainer(b3, log_dir=rl_dir, cfg=cfg_rl)
        fallback_p = t3.auto_resume()
        assert fallback_p == (rl_dir / "model_4.pt") and t3.current_iter == 5
        # Calling learn(max_iterations=5) when already at iter 5 must return immediately & backfill missing target if needed
        (rl_dir / "model_4.pt").unlink()
        re_saved = t3.learn(max_iterations=5)
        assert re_saved == (rl_dir / "model_4.pt") and re_saved.is_file()

        # --- Part B: Diffusion Generator (`sugar_il`) mid-run resume & `GeneratorWrapper.load` interop ---
        sugar_il_src = str(REPO_ROOT / "source" / "sugar_il")
        if sugar_il_src not in sys.path:
            sys.path.insert(0, sugar_il_src)

        # Provide minimal lightweight `accelerate` shim only if `accelerate` is not installed in local env
        injected_acc = False
        try:
            import accelerate  # noqa: F401
        except ImportError:
            import diffusers  # noqa: F401  (import before shimming sys.modules['accelerate'])
            import importlib.machinery

            injected_acc = True
            acc_mod = types.ModuleType("accelerate")
            acc_mod.__spec__ = importlib.machinery.ModuleSpec("accelerate", loader=None)
            acc_utils = types.ModuleType("accelerate.utils")
            acc_utils.__spec__ = importlib.machinery.ModuleSpec("accelerate.utils", loader=None)

            class _ProjectConfiguration:
                def __init__(self, **kwargs):
                    self.kwargs = kwargs

            class _MiniAccelerator:
                def __init__(self, **kwargs):
                    self.device = DEVICE
                    self.is_main_process = True
                    self.mixed_precision = "no"
                    self.sync_gradients = True

                def init_trackers(self, *args, **kwargs):
                    pass

                def wait_for_everyone(self):
                    pass

                def prepare(self, *objs):
                    return tuple(o.to(self.device) if isinstance(o, nn.Module) else o for o in objs)

                def backward(self, loss):
                    loss.backward()

                def clip_grad_norm_(self, parameters, max_norm):
                    return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

                def unwrap_model(self, m):
                    return m

                def gather(self, x):
                    return x

                def log(self, *args, **kwargs):
                    pass

                def end_training(self):
                    pass

            acc_mod.Accelerator = _MiniAccelerator
            acc_utils.ProjectConfiguration = _ProjectConfiguration
            acc_mod.utils = acc_utils
            sys.modules["accelerate"] = acc_mod
            sys.modules["accelerate.utils"] = acc_utils

        try:
            from sugar_il.workspace.train_generator_workspace import TrainGeneratorWorkspace
            from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper

            gen_dir = tmp / "generator_interrupt_test"
            gen_dir.mkdir(parents=True, exist_ok=True)

            def _make_gen_cfg(num_epochs: int) -> OmegaConf:
                return OmegaConf.create(
                    {
                        "name": "train_generator",
                        "task_name": "CarryBox",
                        "n_action_steps": 8,
                        "n_obs_steps": 1,
                        "use_last_action": True,
                        "use_target": True,
                        "num_epochs": num_epochs,
                        "shape_meta": {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}},
                        "policy": {
                            "_target_": "sugar_il.policy.generator.Generator",
                            "shape_meta": {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}},
                            "noise_scheduler": {
                                "_target_": "diffusers.DDIMScheduler",
                                "num_train_timesteps": 10,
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
                                "shape_meta": {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}},
                                "feature_dim": 64,
                                "use_last_action": True,
                                "use_target": True,
                            },
                            "num_inference_steps": 4,
                            "n_layer": 2,
                            "n_head": 4,
                            "p_drop_attn": 0.0,
                            "use_attn_mask": True,
                            "start_ckpt_path": None,
                        },
                        "task": {
                            "name": "CarryBox",
                            "dataset": {
                                "_target_": f"{__name__}._SyntheticGeneratorDataset",
                                "length": 8,
                                "horizon": 8,
                                "n_obs_steps": 1,
                                "use_target": True,
                            },
                            "env_runner": {"_target_": "sugar_il.env_runner.generator_runner.GeneratorRunner"},
                        },
                        "dataloader": {"batch_size": 4, "num_workers": 0, "shuffle": False},
                        "val_dataloader": {"batch_size": 4, "num_workers": 0, "shuffle": False},
                        "optimizer": {"lr": 5e-4, "weight_decay": 1e-4, "betas": [0.95, 0.999]},
                        "training": {
                            "device": str(DEVICE),
                            "seed": 42,
                            "debug": False,
                            "resume": True,
                            "lr_scheduler": "cosine",
                            "lr_warmup_steps": 2,
                            "num_epochs": num_epochs,
                            "gradient_accumulate_every": 1,
                            "use_ema": False,
                            "rollout_every": 10,
                            "checkpoint_every": 2,
                            "val_every": 100,
                            "sample_every": 100,
                            "gen_attn_map": False,
                            "max_train_steps": None,
                            "max_val_steps": None,
                            "tqdm_interval_sec": 10.0,
                        },
                        "logging": {"project": "train_generator", "name": "unit_test"},
                        "checkpoint": {
                            "topk": {
                                "monitor_key": "train_loss",
                                "mode": "min",
                                "k": 2,
                                "format_str": "epoch={epoch:04d}-train_loss={train_loss:.3f}.ckpt",
                            },
                            "save_last_ckpt": True,
                            "save_last_snapshot": False,
                        },
                    }
                )

            # Run epochs 0, 1, 2 (num_epochs=3, 2 batches/epoch -> global_step=6, epoch=3 in latest.ckpt)
            ws1 = TrainGeneratorWorkspace(_make_gen_cfg(num_epochs=3))
            ws1._output_dir = str(gen_dir)
            ws1.run()
            assert ws1.epoch == 3 and ws1.global_step == 6
            assert (gen_dir / "checkpoints" / "latest.ckpt").is_file()
            assert (gen_dir / "epoch_checkpoints" / "epoch=2.ckpt").is_file()
            assert not list(gen_dir.rglob("*.tmp")), "Generator atomic save left stray .tmp files!"

            # Simulate Colab disconnect & resume to num_epochs=5 -> must start at epoch=3, global_step=6!
            ws2 = TrainGeneratorWorkspace(_make_gen_cfg(num_epochs=5))
            ws2._output_dir = str(gen_dir)
            ws2.run()
            assert ws2.epoch == 5 and ws2.global_step == 10
            final_gen_ckpt = gen_dir / "epoch_checkpoints" / "epoch=4.ckpt"
            assert final_gen_ckpt.is_file()

            # Verify closed-loop `GeneratorWrapper.load()` works cleanly with resumed checkpoint containing optimizer state
            wrapper = GeneratorWrapper.load(str(final_gen_ckpt), device=str(DEVICE))
            obs_eval = GeneratorObs(
                obj_pos_b=torch.zeros(2, 5, 3, device=DEVICE),
                obj_ori_b=torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE).view(1, 1, 4).expand(2, 5, 4),
                joint_pos=torch.zeros(2, 5, 29, device=DEVICE),
                project_gravity=torch.tensor([0.0, 0.0, -1.0], device=DEVICE).view(1, 1, 3).expand(2, 5, 3),
                target_obj_pos_b=torch.zeros(2, 5, 3, device=DEVICE),
                target_obj_ori_b=torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE).view(1, 1, 4).expand(2, 5, 4),
                last_command=torch.zeros(2, 5, 36, device=DEVICE),
            )
            pred_interp = wrapper.predict(obs_eval)
            assert pred_interp.shape == (2, 36, 36) and torch.isfinite(pred_interp).all()
        finally:
            if injected_acc:
                sys.modules.pop("accelerate", None)
                sys.modules.pop("accelerate.utils", None)

    print("[PASS] Test 10: Colab interrupt atomic save, RL auto-resume/fallback & Diffusion Generator resume")


def test_11_fast_fk_depth_vectorization_and_scale_grad() -> None:
    """Verify 11-layer depth-batched FastTreeKinematics and `FKResult.scale_grad(alpha)` exact 1st-order gradient equivalence."""
    torch.manual_seed(11)
    fk = FastTreeKinematics(device=DEVICE)
    assert fk.max_depth == 11, f"Expected G1 kinematic tree max_depth=11, got {fk.max_depth}"
    task = SugarHOITask(fk, "CarryBox")

    B = 8
    s_base = SugarHOITask.pack_state(
        root_pos=torch.randn(B, 3, device=DEVICE),
        root_quat=quat_normalize(torch.randn(B, 4, device=DEVICE)),
        q=torch.randn(B, 29, device=DEVICE) * 0.25,
        root_lin_vel=torch.randn(B, 3, device=DEVICE) * 0.3,
        root_ang_vel=torch.randn(B, 3, device=DEVICE) * 0.3,
        qd=torch.randn(B, 29, device=DEVICE) * 0.5,
        obj_pos=torch.randn(B, 3, device=DEVICE),
        obj_quat=quat_normalize(torch.randn(B, 4, device=DEVICE)),
        obj_lin_vel=torch.randn(B, 3, device=DEVICE) * 0.2,
        obj_ang_vel=torch.randn(B, 3, device=DEVICE) * 0.2,
    )
    alpha = 0.98

    # Method A (reference): decay state tensor directly, then call run_fk
    s_ref = s_base.clone().detach().requires_grad_(True)
    s_decayed = s_ref * alpha + s_ref.detach() * (1.0 - alpha)
    fk_ref = task.run_fk(s_decayed)
    loss_ref = (
        fk_ref.tracked_pos_w.pow(2).sum()
        + fk_ref.tracked_quat_w.pow(2).sum()
        + fk_ref.tracked_lin_vel_w.pow(2).sum()
        + fk_ref.contact_pos_w.pow(2).sum()
    )
    g_ref = torch.autograd.grad(loss_ref, s_ref)[0]

    # Method B (reused FKResult): compute FK once, then scale_grad(alpha)
    s_reuse = s_base.clone().detach().requires_grad_(True)
    fk_raw = task.run_fk(s_reuse)
    fk_scaled = fk_raw.scale_grad(alpha, fk.anchor_tracked_idx)
    loss_reuse = (
        fk_scaled.tracked_pos_w.pow(2).sum()
        + fk_scaled.tracked_quat_w.pow(2).sum()
        + fk_scaled.tracked_lin_vel_w.pow(2).sum()
        + fk_scaled.contact_pos_w.pow(2).sum()
    )
    g_reuse = torch.autograd.grad(loss_reuse, s_reuse)[0]

    grad_diff = (g_ref - g_reuse).abs().max().item()
    assert grad_diff < 1e-5, f"FKResult.scale_grad gradient mismatch: {grad_diff}"
    print(f"[PASS] Test 11: Depth-batched FK (depth={fk.max_depth}) & FKResult.scale_grad equivalence (diff={grad_diff:.2e})")


def test_12_omniretarget_clean_usda_and_bridge_sync() -> None:
    """Verify v1 CarryBox strict undesired contacts (20 bodies), hands-only contact sensor,
    fail-fast USD enforcement, rollout propagation, and clean OmniCarryBox dataset invariants.
    """
    import ast
    import json
    import subprocess
    from sugar_rl.supermimic.env_bridge import _resolve_undesired_body_ids

    cf_35 = [
        "pelvis", "left_hip_pitch_link", "pelvis_contour_link", "right_hip_pitch_link",
        "waist_yaw_link", "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
        "left_hip_yaw_link", "right_hip_yaw_link", "torso_link", "left_knee_link",
        "right_knee_link", "logo_link", "left_shoulder_pitch_link", "head_link",
        "right_shoulder_pitch_link", "left_ankle_pitch_link", "right_ankle_pitch_link",
        "left_shoulder_roll_link", "right_shoulder_roll_link", "left_ankle_roll_link",
        "right_ankle_roll_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
        "left_elbow_link", "right_elbow_link", "left_wrist_roll_link", "right_wrist_roll_link",
        "left_wrist_pitch_link", "right_wrist_pitch_link", "left_wrist_yaw_link",
        "right_wrist_yaw_link", "left_rubber_hand", "right_rubber_hand",
    ]

    class _SCfg:
        def __init__(self, body_names, body_ids=slice(None)):
            self.body_names = body_names
            self.body_ids = body_ids

    class _Term:
        def __init__(self, sensor_cfg):
            self.params = {"sensor_cfg": sensor_cfg}

    class _RewMgr:
        def __init__(self, names, cfgs):
            self._term_names = names
            self._term_cfgs = cfgs

    # 1. Verify CarryBox undesired_contacts regex penalizes wrist_roll/pitch_link too (29 bodies: 35 - 6 exempt),
    #    matching both RewardManager regex and SugarEnvBridge fallback!
    cb_pats = [
        r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_rubber_hand$)(?!right_rubber_hand$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
    ]
    rm_cb = _RewMgr(["undesired_contacts"], [_Term(_SCfg(cb_pats))])
    cb_ids = _resolve_undesired_body_ids(cf_35, "CarryBox", "hands", rew_mgr=rm_cb)
    assert cb_ids == _resolve_undesired_body_ids(cf_35, "CarryBox", "hands", rew_mgr=None)
    assert len(cb_ids) == 29, f"Expected 29 penalized bodies (35 - 6 exempt), got {len(cb_ids)}"
    cb_names = {cf_35[i] for i in cb_ids}
    # Verify head, torso, elbows, forearm wrists, pelvis, knees ARE penalized, while palms, wrist_yaw, and feet are exempt
    for must_penalize in (
        "head_link", "torso_link", "waist_yaw_link", "left_elbow_link", "right_elbow_link",
        "left_wrist_roll_link", "right_wrist_pitch_link", "pelvis", "left_knee_link",
    ):
        assert must_penalize in cb_names, f"{must_penalize} missing from CarryBox undesired_contacts!"
    for must_exempt in (
        "left_ankle_roll_link", "right_ankle_roll_link", "left_rubber_hand", "right_rubber_hand",
        "left_wrist_yaw_link", "right_wrist_yaw_link",
    ):
        assert must_exempt not in cb_names, f"{must_exempt} should be exempt from CarryBox undesired_contacts!"

    p_cb = resolve_task_profile("Sugar-G129dof-CarryBox-Refiner")
    assert p_cb.undesired_weight == -1.0 and p_cb.undesired_threshold == 0.1 and p_cb.num_undesired_bodies == 29

    # Verify carry_box_*_env_cfg no longer uses 5-link forearm/wrist contact sensor override
    for rel_cfg in (
        "source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_refiner/carry_box_refiner_env_cfg.py",
        "source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/train_tracker/carry_box_tracker_env_cfg.py",
        "source/sugar_rl/sugar_rl/tasks/locomanip/robots/g129dof/inference/carry_box_inference_env_cfg.py",
    ):
        cfg_txt = (REPO_ROOT / rel_cfg).read_text(encoding="utf-8")
        assert "rubber_hand|wrist_.*_link|elbow_link" not in cfg_txt, f"Option 2 sensor override still in {rel_cfg}"

    # 2. Verify `apply_dataset_box_spec` fail-fast guard (no CuboidCfg fallback)
    obj_src = (REPO_ROOT / "source" / "sugar_rl" / "sugar_rl" / "assets" / "objects" / "objects.py").read_text(encoding="utf-8")
    assert "sim_utils.CuboidCfg" not in obj_src and "FileNotFoundError" in obj_src
    mod_ast = ast.parse(obj_src)
    fn_node = next(n for n in mod_ast.body if isinstance(n, ast.FunctionDef) and n.name == "apply_dataset_box_spec")
    fn_src = ast.get_source_segment(obj_src, fn_node)
    assert fn_src is not None

    class _CfgNode:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    ns = {
        "RigidObjectCfg": type("RigidObjectCfg", (_CfgNode,), {"InitialStateCfg": _CfgNode}),
        "UsdFileCfg": _CfgNode,
        "sim_utils": _CfgNode(RigidBodyPropertiesCfg=_CfgNode, MassPropertiesCfg=_CfgNode),
    }
    exec(fn_src, ns)
    fn_apply = ns["apply_dataset_box_spec"]

    with tempfile.TemporaryDirectory() as box_tmp:
        b_dir = pathlib.Path(box_tmp) / "missing_usd_ds"
        b_dir.mkdir(parents=True)
        (b_dir / "box_spec.json").write_text(json.dumps({"usd_file": "obj_aligned.usda", "mass_kg": 0.5}), encoding="utf-8")
        stub_env_cfg = _CfgNode(scene=_CfgNode(obj=_CfgNode(prim_path="{ENV_REGEX_NS}/Obj")))
        caught_fnf = False
        try:
            fn_apply(stub_env_cfg, str(b_dir))
        except FileNotFoundError:
            caught_fnf = True
        assert caught_fnf, "Expected FileNotFoundError when box_spec.json exists without convex-hull USD!"

        (b_dir / "obj_aligned.usda").write_text("#usda 1.0\n", encoding="utf-8")
        assert fn_apply(stub_env_cfg, str(b_dir)) is True
        assert abs(stub_env_cfg.scene.obj.spawn.rigid_props.max_depenetration_velocity - 1.0) < 1e-6

    # 3. Verify `process_refiner_rollout.py --ref_dir` propagates convex-hull assets
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        ref_dir = tmp / "ref_omni"
        ref_dir.mkdir(parents=True)
        (ref_dir / "box_spec.json").write_text(json.dumps({"dataset": "test", "usd_file": "obj_aligned.usda", "mass_kg": 0.5}))
        (ref_dir / "obj_aligned.obj").write_text("v 0 0 0\n")
        (ref_dir / "obj_aligned.usda").write_text("#usda 1.0\n")

        data_root = tmp / "refiner_rollout"
        tc_dir = data_root / "raw_npz" / "trajectory_complete"
        tc_dir.mkdir(parents=True)
        import numpy as np
        T = 20
        np.savez(
            tc_dir / "motion_000_env_000_t0-19_idx_0.npz",
            joint_pos=np.zeros((T, 29), dtype=np.float32),
            joint_vel=np.zeros((T, 29), dtype=np.float32),
            body_pos_w=np.zeros((T, 14, 3), dtype=np.float32),
            body_quat_w=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (T, 14, 1)),
            body_lin_vel_w=np.zeros((T, 14, 3), dtype=np.float32),
            body_ang_vel_w=np.zeros((T, 14, 3), dtype=np.float32),
            obj_pos_w=np.zeros((T, 3), dtype=np.float32),
            obj_quat_w=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (T, 1)),
            obj_lin_vel_w=np.zeros((T, 3), dtype=np.float32),
            obj_ang_vel_w=np.zeros((T, 3), dtype=np.float32),
            hands_contact_label=np.ones((T,), dtype=bool),
        )
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "sugar_rl" / "process_refiner_rollout.py"),
                "--data_dir", str(data_root),
                "--task_name", "CarryBox",
                "--ref_dir", str(ref_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        for fname in ("box_spec.json", "obj_aligned.obj", "obj_aligned.usda"):
            assert (data_root / "rl_dataset" / fname).is_file(), f"Missing propagated {fname} in rl_dataset!"

    # 4. Verify `scripts/supermimic/train.py` & `play.py` CLI overrides + PhysX scaling for >4096 envs
    from sugar_rl.supermimic.env_bridge import scale_physx_cfg_for_num_envs

    physx_small = _CfgNode(gpu_max_rigid_patch_count=10 * 2**15, gpu_max_rigid_contact_count=2**23)
    cfg_4096 = _CfgNode(scene=_CfgNode(num_envs=4096), sim=_CfgNode(physx=physx_small))
    scale_physx_cfg_for_num_envs(cfg_4096)
    assert physx_small.gpu_max_rigid_patch_count == 10 * 2**15

    physx_big = _CfgNode(gpu_max_rigid_patch_count=10 * 2**15, gpu_max_rigid_contact_count=2**23)
    cfg_8192 = _CfgNode(scene=_CfgNode(num_envs=8192), sim=_CfgNode(physx=physx_big))
    scale_physx_cfg_for_num_envs(cfg_8192)
    assert physx_big.gpu_max_rigid_patch_count == 20 * 2**15

    train_src = (REPO_ROOT / "scripts" / "supermimic" / "train.py").read_text(encoding="utf-8")
    train_mod = ast.parse(train_src)
    main_fn = next(n for n in train_mod.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    override_ifs = [
        ast.get_source_segment(train_src, st)
        for st in main_fn.body
        if isinstance(st, ast.If)
        and (
            "motion_folder" in (ast.get_source_segment(train_src, st) or "")
            or "teacher_motion_folder" in (ast.get_source_segment(train_src, st) or "")
        )
        and "apply_dataset_box_spec" not in (ast.get_source_segment(train_src, st) or "")
    ]
    assert len(override_ifs) == 2
    stub_motion = _CfgNode(motion_folder=None, teacher_motion_folder=None)
    stub_cfg = _CfgNode(commands=_CfgNode(motion=stub_motion))
    stub_args = _CfgNode(motion_folder="rl_ds_dir", teacher_motion_folder="data/OmniCarryBox")
    exec("\n".join(override_ifs), {"args_cli": stub_args, "env_cfg": stub_cfg})
    assert stub_motion.motion_folder == "rl_ds_dir"
    assert stub_motion.teacher_motion_folder == "data/OmniCarryBox"

    # 5. Verify `scene_builder.py` fails fast when box_spec.json exists without obj_aligned.obj
    with tempfile.TemporaryDirectory() as sb_tmp:
        from scripts.sim2sim.scene_builder import build_mujoco_scene_xml

        bad_ds = pathlib.Path(sb_tmp) / "broken_ds"
        bad_ds.mkdir(parents=True)
        (bad_ds / "box_spec.json").write_text(json.dumps({"mesh_file": "missing.obj", "box_size_xyz": [0.3, 0.3, 0.3]}))
        caught_sb = False
        try:
            build_mujoco_scene_xml("CarryBox", output_xml_path=pathlib.Path(sb_tmp) / "s.xml", motion_folder=bad_ds)
        except FileNotFoundError:
            caught_sb = True
        assert caught_sb, "scene_builder silently fell back to cuboid when mesh_file was missing!"

    print("[PASS] Test 12: CarryBox v1 strict anti-collision, hands-only sensor, fail-fast USDA & train.py override")


def test_13_lafan_walk_stitcher_continuity_and_clearance() -> None:
    """Verify SE(2) phase-matched stitching produces C1-smooth positions, consistent gradients, and safe box clearance."""
    import numpy as np
    from scripts.sugar_rl.lafan_walk_stitcher import (
        LafanWalkSegment,
        _box_obb_surface_distance,
        _smooth_savgol_np,
        stitch_lafan_walk_to_omni_clip,
    )
    from scripts.sugar_rl.convert_omniretarget_to_sugar import SUGAR_RAW_35_BODY_NAMES, _ang_vel_world_from_quats

    # 0. Verify Savitzky-Golay upper-body smoothing suppresses high-frequency chatter while keeping DC/low-freq swing
    t_test = np.arange(150, dtype=np.float64) * 0.02
    clean_sig = 0.25 * np.sin(2.0 * np.pi * 0.8 * t_test)[:, None]
    noisy_sig = clean_sig + 0.08 * ((-1.0) ** np.arange(150))[:, None]
    smoothed_sig = _smooth_savgol_np(noisy_sig, window=19, polyorder=2)
    raw_acc_rms = float(np.sqrt(np.mean((np.diff(noisy_sig[10:-10], n=2, axis=0) / 0.0004) ** 2)))
    sm_acc_rms = float(np.sqrt(np.mean((np.diff(smoothed_sig[10:-10], n=2, axis=0) / 0.0004) ** 2)))
    recon_rmse = float(np.sqrt(np.mean((smoothed_sig[10:-10] - clean_sig[10:-10]) ** 2)))
    assert sm_acc_rms < 0.12 * raw_acc_rms and recon_rmse < 0.015, (
        f"SavGol failed to attenuate jitter cleanly: sm_acc={sm_acc_rms:.1f}, raw={raw_acc_rms:.1f}, recon={recon_rmse:.4f}"
    )

    fk = FastTreeKinematics(device="cpu")
    dt = 0.02
    T_w, T_b, T_o = 120, 25, 40

    # Synthetic LAFAN walk along +X at 0.65 m/s in standing posture
    t_w = np.arange(T_w, dtype=np.float64) * dt
    pos_w = np.zeros((T_w, 3), dtype=np.float64)
    pos_w[:, 0] = 0.65 * t_w
    pos_w[:, 2] = 0.79
    quat_w = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T_w, 1))
    q_w = np.zeros((T_w, 29), dtype=np.float64)
    q_w[:, 0] = 0.15 * np.sin(2.0 * np.pi * t_w / 0.8)  # subtle walking swing
    with torch.no_grad():
        fk_w = fk(
            torch.from_numpy(pos_w.astype(np.float32)),
            torch.from_numpy(quat_w.astype(np.float32)),
            torch.from_numpy(q_w.astype(np.float32)),
        )
    bpos_w = fk_w.tracked_pos_w.numpy().astype(np.float64)
    fk_35 = FastTreeKinematics(
        urdf_or_xml_path=(REPO_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf")
        if (REPO_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf").is_file()
        else None,
        tracked_body_names=[n for n in SUGAR_RAW_35_BODY_NAMES if n in FastTreeKinematics(device="cpu").link_to_idx],
        device="cpu",
    )
    body_names_35 = list(fk_35.tracked_body_names)
    la_i = body_names_35.index("left_ankle_roll_link")
    ra_i = body_names_35.index("right_ankle_roll_link")
    with torch.no_grad():
        fk_w35 = fk_35(
            torch.from_numpy(pos_w.astype(np.float32)),
            torch.from_numpy(quat_w.astype(np.float32)),
            torch.from_numpy(q_w.astype(np.float32)),
        )
    bpos_w35 = fk_w35.tracked_pos_w.numpy().astype(np.float64)
    vel_w = np.gradient(pos_w, dt, axis=0)
    qd_w = np.gradient(q_w, dt, axis=0)
    ang_w = _ang_vel_world_from_quats(quat_w, dt)

    seg = LafanWalkSegment(
        source_name="walk_synth.csv",
        start_frame_50hz=0,
        end_frame_50hz=T_w,
        pos_w=pos_w,
        quat_wxyz=quat_w,
        q_bfs=q_w,
        qd_bfs_end=qd_w[-1],
        v_pelvis_end=vel_w[-1],
        w_pelvis_end=ang_w[-1],
        local_la_end=bpos_w35[-1, la_i] - np.array([pos_w[-1, 0], pos_w[-1, 1], 0.0]),
        local_ra_end=bpos_w35[-1, ra_i] - np.array([pos_w[-1, 0], pos_w[-1, 1], 0.0]),
        v_fwd_end=0.65,
        walk_disp_m=float(pos_w[-1, 0] - pos_w[0, 0]),
    )

    # Synthetic rotated OmniCarryBox clip starting upright 0.48m behind box along yaw=pi/4
    yaw_o = np.pi / 4.0
    t_o = np.arange(T_o, dtype=np.float64) * dt
    pos_o = np.zeros((T_o, 3), dtype=np.float64)
    pos_o[:, 0] = 0.25 * t_o * np.cos(yaw_o)
    pos_o[:, 1] = 0.25 * t_o * np.sin(yaw_o)
    pos_o[:, 2] = 0.785
    quat_o = np.tile(np.array([np.cos(0.5 * yaw_o), 0.0, 0.0, np.sin(0.5 * yaw_o)]), (T_o, 1))
    q_o = np.zeros((T_o, 29), dtype=np.float64)
    with torch.no_grad():
        fk_o35 = fk_35(
            torch.from_numpy(pos_o.astype(np.float32)),
            torch.from_numpy(quat_o.astype(np.float32)),
            torch.from_numpy(q_o.astype(np.float32)),
        )
    bpos_o35 = fk_o35.tracked_pos_w.numpy().astype(np.float64)
    obj_pos = np.repeat(np.array([[0.48 * np.cos(yaw_o), 0.48 * np.sin(yaw_o), 0.18]]), T_o, axis=0)
    obj_rot = np.repeat(np.eye(3)[None, ...], T_o, axis=0)
    contact_o = np.zeros(T_o, dtype=bool)
    contact_o[15:] = True

    out = stitch_lafan_walk_to_omni_clip(
        omni_pos=pos_o,
        omni_quat_wxyz=quat_o,
        omni_q_bfs=q_o,
        omni_bpos=bpos_o35,
        omni_obj_pos=obj_pos,
        omni_obj_rot=obj_rot,
        omni_contact=contact_o,
        box_half_extents=np.array([0.17, 0.17, 0.18]),
        segments=[seg],
        usage_counts={},
        fk_35=fk_35,
        body_names=body_names_35,
        ang_vel_fn=_ang_vel_world_from_quats,
        blend_frames=T_b,
        dt=dt,
    )
    assert out["joint_pos"].shape == (T_w + T_b + T_o, 29)
    assert out["meta"]["pre_walk_path_m"] >= 1.20
    assert not out["contact"][: T_w + T_b].any() and out["contact"][-1]
    # Check smooth velocity across join (no sudden step discontinuity)
    q_step_diff = np.abs(np.diff(out["joint_pos"], axis=0) / dt).max()
    assert q_step_diff < 5.0, f"Excessive joint speed spike at blend seam: {q_step_diff:.2f} rad/s"
    pelvis_v_diff = np.abs(np.diff(out["body_lin_vel_w"][:, 0, :], axis=0)).max()
    assert pelvis_v_diff < 0.08, f"Excessive pelvis accel jump across blend: {pelvis_v_diff:.4f} m/s/step"
    clr = _box_obb_surface_distance(
        out["body_pos_w"][: T_w + T_b, [la_i, ra_i], :], obj_pos[0], obj_rot[0], np.array([0.17, 0.17, 0.18])
    ).min()
    assert clr >= 0.045, f"Approach feet violated box clearance: {clr:.4f}m"
    assert out["meta"]["max_blend_min_foot_z_m"] <= 0.058, f"Blend feet airborne: {out['meta']}"
    assert out["meta"]["max_blend_com_margin_m"] <= 0.14, f"Blend COM margin exceeded: {out['meta']}"
    assert out["meta"]["max_approach_retreat_cm"] <= 1.0, f"Approach retreated: {out['meta']}"

    # Verify monotonic approach hard gate rejects a walking segment with a backward step
    pos_back = pos_w.copy()
    pos_back[-10:, 0] -= 0.06  # 6cm backward step right before stitch
    seg_back = LafanWalkSegment(
        source_name="walk_back_bad.csv",
        start_frame_50hz=0, end_frame_50hz=T_w,
        pos_w=pos_back, quat_wxyz=quat_w, q_bfs=q_w,
        qd_bfs_end=qd_w[-1], v_pelvis_end=np.array([-0.15, 0.0, 0.0]), w_pelvis_end=ang_w[-1],
        local_la_end=seg.local_la_end, local_ra_end=seg.local_ra_end,
        v_fwd_end=-0.15, walk_disp_m=float(pos_back[-1, 0] - pos_back[0, 0]),
    )
    rejected_back = False
    try:
        stitch_lafan_walk_to_omni_clip(
            omni_pos=pos_o, omni_quat_wxyz=quat_o, omni_q_bfs=q_o, omni_bpos=bpos_o35,
            omni_obj_pos=obj_pos, omni_obj_rot=obj_rot, omni_contact=contact_o,
            box_half_extents=np.array([0.17, 0.17, 0.18]), segments=[seg_back], usage_counts={},
            fk_35=fk_35, body_names=body_names_35, ang_vel_fn=_ang_vel_world_from_quats,
            blend_frames=T_b, dt=dt,
        )
    except RuntimeError:
        rejected_back = True
    assert rejected_back, "Monotonic approach gate failed to reject 6cm backward retreat segment!"
    print(f"[PASS] Test 13: LAFAN1 walk stitcher SE(2) phase blend smooth (pre_walk={out['meta']['pre_walk_path_m']:.2f}m, clr={clr:.3f}m, retreat={out['meta']['max_approach_retreat_cm']:.2f}cm)")


def test_14_v2_antichatter_delta_rms_leg_mask_and_smooth_lift() -> None:
    """Verify v2 fixes: 123-D anti-collision WM features, compute_state_delta/delta_rms roundtrip,
    decoupled leg-free/arm-ref residual mask (with legacy ckpt compat), frontier replay sampling, and smooth pickup stretch.
    """
    import numpy as np
    from scripts.sugar_rl.convert_diplo_to_sugar import stretch_pickup_window

    torch.manual_seed(14)
    fk = FastTreeKinematics(device=DEVICE)
    task = SugarHOITask(fk, "CarryBox")

    # 1. 123-D WM state_features & compute_state_delta <-> apply_delta exact inverse + delta_rms
    assert WM_STATE_FEAT_DIM == 123
    B = 8
    s0 = SugarHOITask.pack_state(
        root_pos=torch.randn(B, 3, device=DEVICE),
        root_quat=quat_normalize(torch.randn(B, 4, device=DEVICE)),
        q=torch.randn(B, 29, device=DEVICE) * 0.2,
        root_lin_vel=torch.randn(B, 3, device=DEVICE) * 0.3,
        root_ang_vel=torch.randn(B, 3, device=DEVICE) * 0.3,
        qd=torch.randn(B, 29, device=DEVICE) * 0.5,
        obj_pos=torch.randn(B, 3, device=DEVICE),
        obj_quat=quat_normalize(torch.randn(B, 4, device=DEVICE)),
        obj_lin_vel=torch.randn(B, 3, device=DEVICE) * 0.2,
        obj_ang_vel=torch.randn(B, 3, device=DEVICE) * 0.2,
    )
    feat = task.state_features(s0)
    assert feat.shape == (B, 123) and torch.isfinite(feat).all()

    delta_true = torch.randn(B, 82, device=DEVICE) * 0.05
    s1 = SugarHOITask.apply_delta(s0, delta_true)
    delta_rec = SugarHOITask.compute_state_delta(s0, s1)
    assert (delta_true - delta_rec).abs().max().item() < 1e-4, "compute_state_delta failed roundtrip!"

    wm = JointWorldModel(hidden_dims=(128, 128)).to(DEVICE)
    wm.delta_rms.update(delta_true * 60.0)  # std = 3.0 -> var ~ 9.0 > 1.0
    assert float(wm.delta_rms.var.max().item()) > 1.5

    # 2. Decoupled leg-free / upper-body-ref residual mask & legacy checkpoint compatibility
    mask = build_residual_mask(G1_29DOF_SDK_JOINT_NAMES, action_dim=29, legs_use_residual=False).to(DEVICE)
    assert int((mask == 0.0).sum().item()) == 12 and int((mask == 1.0).sum().item()) == 17
    pol = SuperMimicPolicy(
        obs_dim=PRIVILEGED_OBS_DIM,
        hidden_dims=(64, 64),
        default_joint_pos=fk.default_joint_pos,
        action_scale=fk.action_scale,
        joint_names=G1_29DOF_SDK_JOINT_NAMES,
        legs_use_residual=False,
    ).to(DEVICE)
    with torch.no_grad():
        for p in pol.backbone.parameters():
            p.zero_()
    obs_a = torch.zeros(2, PRIVILEGED_OBS_DIM, device=DEVICE)
    obs_b = obs_a.clone()
    obs_b[:, :29] = 0.5  # change q_ref across all 29 joints
    m_a = pol.forward_mean(obs_a)
    m_b = pol.forward_mean(obs_b)
    leg_idx = [i for i, n in enumerate(G1_29DOF_SDK_JOINT_NAMES) if any(k in n for k in ("hip_", "knee_", "ankle_"))]
    arm_idx = [i for i in range(29) if i not in leg_idx]
    assert (m_a[:, leg_idx] - m_b[:, leg_idx]).abs().max().item() < 1e-6, "Legs must stay free of q_ref bias!"
    assert (m_a[:, arm_idx] - m_b[:, arm_idx]).abs().min().item() > 0.1, "Upper body must keep q_ref feed-forward!"

    with tempfile.TemporaryDirectory() as tmpdir:
        leg_ckpt = pathlib.Path(tmpdir) / "legacy_no_mask.pt"
        legacy_sd = {k: v for k, v in pol.state_dict().items() if k != "residual_mask"}
        torch.save(
            {
                "obs_dim": PRIVILEGED_OBS_DIM,
                "action_dim": 29,
                "hidden_dims": (64, 64),
                "use_ref_residual": True,
                "policy_state_dict": legacy_sd,
            },
            leg_ckpt,
        )
        loaded_leg = load_supermimic_policy(leg_ckpt, device=DEVICE)
        assert float(loaded_leg.residual_mask.min().item()) == 1.0

    # 3. Frontier replay sampling shifts imagination starts toward deeper trajectory progress
    rb = HOIReplayBuffer(capacity=40, num_envs=4, device=DEVICE)
    s_one = torch.ones(4, SDIM, device=DEVICE)
    a_one = torch.zeros(4, 29, device=DEVICE)
    c_one = torch.zeros(4, CONTACT_DIM, device=DEVICE)
    m_zero = torch.zeros(4, dtype=torch.long, device=DEVICE)
    ep_vec = torch.arange(4, dtype=torch.int64, device=DEVICE)
    for t in range(36):
        rb.add(s_one, a_one, a_one, s_one, c_one, m_zero, torch.full((4,), t, device=DEVICE), ep_vec)
    uni_mean = rb.sample_imagination_starts(256, frontier_frac=0.0).time_steps.float().mean().item()
    front_mean = rb.sample_imagination_starts(256, frontier_frac=0.5).time_steps.float().mean().item()
    assert front_mean > uni_mean + 4.0, f"Frontier sampling did not bias late steps: front={front_mean:.1f} vs uni={uni_mean:.1f}"

    # 4. Smooth pickup window stretch cuts peak lift acceleration by > 2.2x without quaternion discontinuities
    T_syn = 120
    t_arr = np.arange(T_syn, dtype=np.float64) * 0.02
    r_pos = np.zeros((T_syn, 3), dtype=np.float64)
    r_pos[:, 2] = 0.72
    r_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T_syn, 1))
    q_bfs = np.zeros((T_syn, 29), dtype=np.float64)
    o_pos = np.tile(np.array([0.35, 0.0, 0.17]), (T_syn, 1))
    # Rapid S-curve lift over 25 frames (0.50s) from z=0.17 -> 0.75m
    u_lift = np.clip((np.arange(T_syn) - 35) / 25.0, 0.0, 1.0)
    o_pos[:, 2] = 0.17 + 0.58 * (3 * u_lift**2 - 2 * u_lift**3)
    o_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T_syn, 1))

    acc_before = float(np.abs(np.gradient(np.gradient(o_pos[:, 2], 0.02), 0.02)).max())
    rp_s, rq_s, qb_s, op_s, oq_s = stretch_pickup_window(r_pos, r_quat, q_bfs, o_pos, o_quat, n_pre_bend=10, stretch_factor=1.65)
    acc_after = float(np.abs(np.gradient(np.gradient(op_s[:, 2], 0.02), 0.02)).max())
    assert len(op_s) > T_syn + 15
    assert acc_after < acc_before / 2.2, f"Pickup stretch failed to reduce accel: before={acc_before:.2f}, after={acc_after:.2f}"
    assert np.allclose(np.linalg.norm(rq_s, axis=-1), 1.0, atol=1e-6)

    # 5. Verify prev_feet_gnd gradient detach prevents glued-to-floor BPTT exploit
    mock_m = _MockMotionData(fk, device=DEVICE)
    ref0 = MotionReferenceAdapter(mock_m).get_frame(torch.zeros(2, dtype=torch.long, device=DEVICE), torch.full((2,), 5, dtype=torch.long, device=DEVICE))
    s_test = s0[:2].clone().requires_grad_(True)
    prev_gnd_var = torch.full((2, 2), 0.5, device=DEVICE, requires_grad=True)
    curr_logits = torch.tensor([[0.0, -10.0, 5.0, 5.0, -10.0]], device=DEVICE).expand(2, 5).clone().requires_grad_(True)
    r_gnd, _, _ = task.compute_reward_and_termination(
        s_test, s_test, a_one[:2], a_one[:2], ref_cur=ref0, contact_logits=curr_logits,
        feet_air_time=torch.full((2, 2), 0.05, device=DEVICE), prev_feet_gnd=prev_gnd_var,
        time_steps=torch.full((2,), 60, dtype=torch.long, device=DEVICE), imagination_shaping=True,
    )
    r_gnd.sum().backward()
    assert s_test.grad is not None and curr_logits.grad is not None
    assert prev_gnd_var.grad is None, "prev_feet_gnd gradient was NOT detached in feet_air_time!"
    print(f"[PASS] Test 14: v2 anti-chatter (123-D WM, delta_rms, leg-free mask, frontier={front_mean:.1f}>{uni_mean:.1f}, acc {acc_before:.1f}->{acc_after:.1f}m/s^2)")


def test_15_v2_speed_opt_parity_and_graph_break_free() -> None:
    import copy
    from sugar_rl.supermimic.hoi_task import RefFrame

    torch.manual_seed(15)
    fk = FastTreeKinematics(device=DEVICE)
    task = SugarHOITask(fk, "CarryBox")
    mock_m = _MockMotionData(fk, device=DEVICE)
    ref_adapter = MotionReferenceAdapter(mock_m)

    # 1. Verify fast matrix FK (`with_quat=False`) + precomputed `o2b` / `anc_pg_z` match full quat path (< 1e-5)
    B = 8
    m_ids = torch.arange(B, device=DEVICE) % mock_m.num_motion
    t_steps = torch.full((B,), 10, dtype=torch.long, device=DEVICE)
    ref_cached = ref_adapter.get_frame(m_ids, t_steps)
    ref_uncached = RefFrame(
        joint_pos=ref_cached.joint_pos,
        joint_vel=ref_cached.joint_vel,
        body_pos_w=ref_cached.body_pos_w,
        body_quat_w=ref_cached.body_quat_w,
        body_lin_vel_w=ref_cached.body_lin_vel_w,
        body_ang_vel_w=ref_cached.body_ang_vel_w,
        obj_pos_w=ref_cached.obj_pos_w,
        obj_quat_w=ref_cached.obj_quat_w,
        obj_lin_vel_w=ref_cached.obj_lin_vel_w,
        obj_ang_vel_w=ref_cached.obj_ang_vel_w,
        contact_label=ref_cached.contact_label,
    )
    ref_fut = ref_adapter.get_future_window(m_ids, t_steps)
    s_t = SugarHOITask.pack_state(
        root_pos=ref_cached.body_pos_w[:, 0] + 0.02 * torch.randn(B, 3, device=DEVICE),
        root_quat=ref_cached.body_quat_w[:, 0],
        q=ref_cached.joint_pos + 0.05 * torch.randn(B, 29, device=DEVICE),
        root_lin_vel=ref_cached.body_lin_vel_w[:, 0],
        root_ang_vel=ref_cached.body_ang_vel_w[:, 0],
        qd=ref_cached.joint_vel,
        obj_pos=ref_cached.obj_pos_w + 0.01 * torch.randn(B, 3, device=DEVICE),
        obj_quat=ref_cached.obj_quat_w,
        obj_lin_vel=ref_cached.obj_lin_vel_w,
        obj_ang_vel=ref_cached.obj_ang_vel_w,
    )
    prev_a = torch.randn(B, 29, device=DEVICE) * 0.1
    xi = torch.zeros(B, XI_DIM, device=DEVICE)
    xi[:, :5] = 1.0

    fk_fast = task.run_fk(s_t, with_quat=False)
    fk_full = task.run_fk(s_t, with_quat=True)
    assert fk_fast.tracked_quat_w is None and fk_full.tracked_quat_w is not None
    assert (fk_fast.anchor_quat_w - fk_full.anchor_quat_w).abs().max().item() < 1e-6

    obs_priv_fast = task.build_privileged_obs(s_t, prev_a, ref_fut, fk_res=fk_fast, xi=xi)
    obs_priv_full = task.build_privileged_obs(s_t, prev_a, ref_fut, fk_res=fk_full, xi=xi)
    assert (obs_priv_fast - obs_priv_full).abs().max().item() < 1e-5

    hist = task.init_tracker_history_from_states(
        s_t.unsqueeze(1).expand(B, 5, SDIM), prev_a.unsqueeze(1).expand(B, 5, 29), xi=xi
    )
    cmd36 = ref_cached.tracker_command_36()
    obs_trk_fast = task.build_tracker_obs(s_t, cmd36, hist, fk_res=fk_fast, add_noise=False)
    obs_trk_full = task.build_tracker_obs(s_t, cmd36, hist, fk_res=fk_full, add_noise=False)
    assert (obs_trk_fast - obs_trk_full).abs().max().item() < 1e-5

    rew_c, term_c, _ = task.compute_reward_and_termination(
        s_t, s_t, prev_a, prev_a, ref_cur=ref_cached, fk_next=fk_fast, xi=xi, imagination_shaping=True
    )
    rew_u, term_u, _ = task.compute_reward_and_termination(
        s_t, s_t, prev_a, prev_a, ref_cur=ref_uncached, fk_next=fk_full, xi=xi, imagination_shaping=True
    )
    assert (rew_c - rew_u).abs().max().item() < 1e-5 and (term_c - term_u).abs().max().item() < 1e-5

    # 2. Verify whole-step `aot_eager` compile parity (return & parameter gradients) + zero Dynamo graph breaks
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        b_eager = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        b_comp = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        cfg_e = SuperMimicTrainCfg(
            steps_per_env=6, replay_capacity=24, wm_seq_len=4, wm_updates_per_iter=2,
            wm_hidden_dims=(128, 128), actor_hidden_dims=(128, 64),
            wm_batch_size=8, wm_warmup_iters=0, imagination_horizon=6,
            policy_updates_per_iter=1, policy_batch_size=8, frontier_sample_frac=0.0,
            enable_tensorboard=False, compile_models=False,
        )
        cfg_c = copy.deepcopy(cfg_e)
        cfg_c.compile_models = True
        cfg_c.compile_backend = "aot_eager"

        t_eager = SuperMimicTrainer(b_eager, tmp / "eager", cfg_e)
        t_comp = SuperMimicTrainer(b_comp, tmp / "comp", cfg_c)
        t_comp._raw_policy.load_state_dict(t_eager._raw_policy.state_dict())
        t_comp._raw_world_model.load_state_dict(t_eager._raw_world_model.state_dict())
        t_comp._raw_critic.load_state_dict(t_eager._raw_critic.state_dict())

        torch.manual_seed(99)
        t_eager.collect_rollout()
        torch.manual_seed(99)
        t_comp.collect_rollout()

        # Also verify ReplayBuffer WM valid-pairs cache hits cleanly & invalidates on add()
        _ = t_eager.replay.sample_wm_sequences(8, seq_len=4)
        assert t_eager.replay._wm_cache_valid and t_eager.replay._cached_valid_pairs is not None

        # Compare identical policy update metrics & resulting parameter delta cosine > 0.9999
        p0 = torch.cat([p.detach().reshape(-1) for p in t_eager._raw_policy.parameters()])
        torch.manual_seed(1234)
        m_e = t_eager.update_policy(iteration=1)
        torch.manual_seed(1234)
        m_c = t_comp.update_policy(iteration=1)
        ret_diff = abs(m_e["policy/imagined_return"] - m_c["policy/imagined_return"])
        assert ret_diff < 1e-4, f"Compiled vs Eager return mismatch: {ret_diff}"
        assert "policy/res_jerk" in m_e and m_e["policy/res_jerk"] >= 0.0
        assert abs(m_e["policy/res_jerk"] - m_c["policy/res_jerk"]) < 1e-4

        dp_e = torch.cat([p.detach().reshape(-1) for p in t_eager._raw_policy.parameters()]) - p0
        dp_c = torch.cat([p.detach().reshape(-1) for p in t_comp._raw_policy.parameters()]) - p0
        step_cos = nn.functional.cosine_similarity(dp_e, dp_c, dim=0).item()
        # With CUDA bfloat16 autocast active in MLPs, AOTAutograd op ordering differs by ~5e-4; >0.998 confirms tight parity
        assert step_cos > 0.998, f"Compiled vs Eager policy step cosine {step_cos} < 0.998"

        # Verify 0 Dynamo graph breaks in `_wm_window_loss_core` & `_img_step_core`
        wm_b = t_eager.replay.sample_wm_sequences(8, seq_len=4)
        exp_wm = torch._dynamo.explain(t_eager._wm_window_loss_core)(
            wm_b.s_init, wm_b.actions, wm_b.next_states, wm_b.contacts, wm_b.xi
        )
        assert exp_wm.graph_break_count == 0, f"WM Dynamo breaks: {exp_wm.break_reasons}"

        st = t_eager.replay.sample_imagination_starts(8, need_history=False)
        sl = b_eager.motion_ref.get_imagination_slice(st.motion_ids, st.time_steps, 4, need_ref_cur=True)
        fk0 = t_eager.task.run_fk(st.states, with_quat=False, with_anchor_quat=False)
        exp_step = torch._dynamo.explain(t_eager._img_step_core)(
            st.states, st.prev_actions,
            fk0.tracked_pos_w, fk0.tracked_rotmat_w, fk0.tracked_lin_vel_w, fk0.tracked_ang_vel_w,
            fk0.contact_pos_w, fk0.contact_lin_vel_w, fk0.root_rotmat_w,
            torch.zeros_like(st.prev_actions), torch.zeros_like(st.prev_actions),
            t_eager._one_scalar, t_eager._zero_scalar, st.feet_air_time,
            torch.zeros_like(st.feet_air_time), st.time_steps, st.xi,
            sl.fut_joint_pos[:, 0], sl.fut_joint_vel[:, 0], sl.body_pos_w[:, 0], sl.body_quat_w[:, 0],
            sl.body_rotmat_w[:, 0], sl.body_lin_vel_w[:, 0], sl.body_ang_vel_w[:, 0],
            sl.fut_obj_pos_w[:, 0], sl.fut_obj_quat_w[:, 0], sl.fut_obj_lin_vel_w[:, 0], sl.fut_obj_ang_vel_w[:, 0],
            sl.contact_label[:, 0], sl.o2b_pos_ref[:, 0], sl.o2b_rotmat_ref[:, 0], sl.anc_pg_z_ref[:, 0],
            sl.fut_joint_pos[:, :8], sl.fut_joint_vel[:, :8], sl.fut_anchor_pos_w[:, :8], sl.fut_anchor_quat_w[:, :8],
            sl.fut_obj_pos_w[:, :8], sl.fut_obj_quat_w[:, :8], sl.fut_obj_lin_vel_w[:, :8], sl.fut_obj_ang_vel_w[:, :8],
            None, None, None, None, None,
            None, None, None, None, None, None, None, None,
            sl.fut_obj_rotmat_w[:, 0], sl.fut_anchor_rotmat_w[:, :8], sl.fut_obj_rotmat_w[:, :8], None, None,
        )
        assert exp_step.graph_break_count == 0, f"img_step Dynamo breaks: {exp_step.break_reasons}"

    print(f"[PASS] Test 15: v2-speed-opt parity & compile (ret_diff={ret_diff:.2e}, step_cos={step_cos:.6f}, 0 graph breaks)")


def test_16_code_review_bugs_and_matrix_identities() -> None:
    """Verify all 4 bug fixes and 4 lossless speedups from the v2-speed-opt code review."""
    import numpy as np
    import yaml

    if str(REPO_ROOT / "source" / "sugar_il") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_il"))
    from sugar_il.model.diffusion.transformer_for_action_diffusion import TransformerForActionDiffusion
    from sugar_rl.supermimic.rotations import (
        mat_mul_t,
        quat_conj,
        quat_mul,
        quat_normalize,
        quat_to_rotmat,
        sugar_anchor_vel_rotmat,
        sugar_anchor_vel_rotmat_from_mat,
        yaw_quat,
        yaw_rotmat_from_mat,
    )
    from scripts.sugar_rl.process_tracker_rollout import process_data_to_dict

    torch.manual_seed(2026)
    # 1. Verify Bug 1 fix: CrossAttention mask slice [1:2] == False, shared across all 12 layers,
    #    and immune to legacy all-True checkpoint buffer overwrite during warm-start fine-tuning!
    dit = TransformerForActionDiffusion(
        input_dim=36,
        output_dim=36,
        action_horizon=8,
        n_layer=4,
        n_head=4,
        n_emb=64,
        max_cond_tokens=4,
        p_drop_attn=0.0,
        obs_part_length=[1, 1, 1],
        use_attn_mask=True,
    ).to(DEVICE)
    for blk in dit.blocks:
        assert blk.cross_attn.masks[0, :, 0].all()
        assert (~blk.cross_attn.masks[0, :, 1]).all(), "last_action token (idx=1) must be False in masks[0]!"
        assert blk.cross_attn.masks[0, :, 2:].all()

    # Simulate loading a legacy checkpoint whose `masks` buffer was all-True
    legacy_sd = copy.deepcopy(dit.state_dict())
    for k in legacy_sd:
        if k.endswith(".cross_attn.masks"):
            legacy_sd[k].fill_(True)
    dit.load_state_dict(legacy_sd, strict=True)
    for blk in dit.blocks:
        assert (~blk.cross_attn.masks[0, :, 1]).all(), "_load_from_state_dict failed to repair legacy all-True masks!"

    # Verify per-sample all-layer shared dropout genuinely makes output invariant to `last_action` when dropped
    dit.eval()
    dit.last_action_drop_prob = 1.0  # Force 100% drop in training=True forward
    x_in = torch.randn(6, 8, 36, device=DEVICE)
    t_in = torch.tensor([10] * 6, dtype=torch.long, device=DEVICE)
    c_a = torch.randn(6, 3, 64, device=DEVICE)
    c_b = c_a.clone()
    c_b[:, 1, :] = torch.randn_like(c_b[:, 1, :]) * 50.0  # Perturb robot/last_action token wildly
    out_a, _ = dit(x_in, t_in, cond=c_a, training=True)
    out_b, _ = dit(x_in, t_in, cond=c_b, training=True)
    assert (out_a - out_b).abs().max().item() < 1e-6, "Dropped last_action leaked through RDT blocks!"

    # 2. Verify Bug 2 fix: `--prepend_stand_start` alphas=[0.25, 0.50, 0.75] produces strictly distinct last_actions
    with tempfile.TemporaryDirectory() as tmpdir:
        npz_file = pathlib.Path(tmpdir) / "ep0.npz"
        T_raw = 25
        np.savez(
            npz_file,
            rollout_start=0,
            rollout_end=24,
            original_max_timestep=50,
            ref_joint_pos=np.ones((T_raw, 29), dtype=np.float32) * 0.4,
            ref_root_lin_vel_b=np.ones((T_raw, 3), dtype=np.float32) * 0.6,
            ref_root_ang_vel_b=np.zeros((T_raw, 3), dtype=np.float32),
            ref_contact_label=np.zeros((T_raw,), dtype=np.float32),
            target_obj_pos_b=np.ones((T_raw, 3), dtype=np.float32),
            target_obj_quat_b=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T_raw, 1)),
            obj_pos_b=np.ones((T_raw, 3), dtype=np.float32) * 0.5,
            obj_quat_b=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T_raw, 1)),
            joint_pos=np.zeros((T_raw, 29), dtype=np.float32),
            project_gravity=np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (T_raw, 1)),
        )
        ep_dict, s_pad, _, _ = process_data_to_dict(
            str(npz_file), prepend_stand_start=True, q_stand_bfs=np.zeros(29, dtype=np.float32)
        )
        assert ep_dict is not None and s_pad
        la = ep_dict["last_action"][:4]
        for i in range(3):
            assert np.linalg.norm(la[i + 1] - la[i]) > 0.1, f"Duplicate last_action between idx {i} and {i+1}!"
        assert np.linalg.norm(ep_dict["action"][0, 29:32]) > 0.1, "First prepended target action must have non-zero start velocity!"

    # 3. Verify Bug 4 & Speedup 4 configs
    ws_yaml = REPO_ROOT / "source" / "sugar_il" / "sugar_il" / "config" / "train_generator_workspace.yaml"
    cfg_y = yaml.safe_load(ws_yaml.read_text(encoding="utf-8"))
    assert cfg_y["training"]["val_every"] == 10 and cfg_y["training"]["gen_attn_map"] is False
    inf_src = (
        REPO_ROOT / "source" / "sugar_rl" / "sugar_rl" / "tasks" / "locomanip" / "robots" / "g129dof" / "inference" / "base_inference_env_cfg.py"
    ).read_text(encoding="utf-8")
    assert "self.enable_corruption = False" in inf_src

    # 4. Verify Exact Rotation Matrix Identities (Speedup 2) & >250k Cache Budget (Speedup 1)
    q_rand = quat_normalize(torch.randn(512, 4, device=DEVICE, dtype=torch.float64))
    q_ref = quat_normalize(torch.randn(512, 4, device=DEVICE, dtype=torch.float64))
    R_rand = quat_to_rotmat(q_rand)
    R_ref = quat_to_rotmat(q_ref)

    id1_err = (sugar_anchor_vel_rotmat(q_rand) - sugar_anchor_vel_rotmat_from_mat(R_rand)).abs().max().item()
    assert id1_err < 1e-13, f"Identity 1 error too high: {id1_err}"

    R_yaw_quat = quat_to_rotmat(yaw_quat(quat_mul(q_rand, quat_conj(q_ref))))
    R_yaw_mat = yaw_rotmat_from_mat(mat_mul_t(R_rand, R_ref))
    id2_err = (R_yaw_quat - R_yaw_mat).abs().max().item()
    assert id2_err < 1e-13, f"Identity 2 error too high: {id2_err}"

    assert MotionReferenceAdapter.MAX_PRECOMPUTE_FRAMES >= 1_500_000
    fk = FastTreeKinematics(device=DEVICE)
    task = SugarHOITask(fk, "CarryBox")
    s_rand = SugarHOITask.pack_state(
        torch.randn(4, 3, device=DEVICE),
        quat_normalize(torch.randn(4, 4, device=DEVICE)),
        torch.randn(4, 29, device=DEVICE) * 0.2,
        torch.randn(4, 3, device=DEVICE),
        torch.randn(4, 3, device=DEVICE),
        torch.randn(4, 29, device=DEVICE),
        torch.randn(4, 3, device=DEVICE),
        quat_normalize(torch.randn(4, 4, device=DEVICE)),
        torch.randn(4, 3, device=DEVICE),
        torch.randn(4, 3, device=DEVICE),
    )
    fk_no_quat = task.run_fk(s_rand, with_quat=False, with_anchor_quat=False)
    assert fk_no_quat.tracked_quat_w is None and fk_no_quat.anchor_quat_w is None
    print(f"[PASS] Test 16: All 4 bug fixes & 4 matrix/cache speedups verified (id1={id1_err:.2e}, id2={id2_err:.2e})")


def test_17_audit_fixes_verification() -> None:
    """Verify P1/P2/P3 fixes from fusion_code_audit.md."""
    import numpy as np

    if str(REPO_ROOT / "source" / "sugar_il") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "source" / "sugar_il"))

    from sugar_il.common.sampler import get_val_mask
    from scripts.sugar_rl.process_tracker_rollout import check_terminal_physics_gate

    torch.manual_seed(2027)

    # 1. P1-1: Sparse init_pool + count persistence on resume (and non-overwrite on finetune reset_iter=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        class _MockMotionCmd:
            def __init__(self, M: int, T: int, dev: torch.device):
                self.count = 9600
                self.start_init_env_count = 4
                self.init_pool = {
                    "joint_pos": torch.zeros((M, T, 29), device=dev),
                    "last_action": torch.zeros((M, T, 29), device=dev),
                    "flag": torch.zeros((M, T), dtype=torch.bool, device=dev),
                }
                self.init_pool["flag"][:, 0] = True
                self.init_pool["flag"][1, 12] = True
                self.init_pool["joint_pos"][1, 12] = 0.37
                self.init_pool["last_action"][1, 12] = -0.25

        _fast_cfg = SuperMimicTrainCfg(
            wm_hidden_dims=(128, 128), actor_hidden_dims=(128, 64), enable_tensorboard=False
        )
        b1 = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        b1.motion_cmd = _MockMotionCmd(4, 40, DEVICE)
        t1 = SuperMimicTrainer(b1, tmp / "p1", _fast_cfg)
        ckpt_p = tmp / "p1" / "model_100.pt"
        t1.save_checkpoint(ckpt_p, iteration=100)

        b2 = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        b2.motion_cmd = _MockMotionCmd(4, 40, DEVICE)
        b2.motion_cmd.count = 0
        b2.motion_cmd.init_pool["flag"].zero_()
        b2.motion_cmd.init_pool["flag"][:, 0] = True
        b2.motion_cmd.init_pool["joint_pos"].zero_()
        t2 = SuperMimicTrainer(b2, tmp / "p2", _fast_cfg)
        t2.load_checkpoint(ckpt_p, reset_iter=False)
        assert b2.motion_cmd.count == 9600
        assert bool(b2.motion_cmd.init_pool["flag"][1, 12].item())
        assert abs(float(b2.motion_cmd.init_pool["joint_pos"][1, 12, 0].item()) - 0.37) < 1e-6
        assert abs(float(b2.motion_cmd.init_pool["last_action"][1, 12, 0].item()) + 0.25) < 1e-6

        # Reset-iter fine-tune must NOT overwrite the new pool
        b3 = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        b3.motion_cmd = _MockMotionCmd(4, 40, DEVICE)
        b3.motion_cmd.count = 42
        b3.motion_cmd.init_pool["flag"].zero_()
        b3.motion_cmd.init_pool["flag"][:, 0] = True
        t3 = SuperMimicTrainer(b3, tmp / "p3", _fast_cfg)
        t3.load_checkpoint(ckpt_p, reset_iter=True, load_optimizers=False)
        assert b3.motion_cmd.count == 42 and not bool(b3.motion_cmd.init_pool["flag"][1, 12].item())

    # 2. P1-2: URDF COM auto-loading & `root_vel_is_com=False` rigid-body lever arm
    urdf_path = REPO_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
    fk_urdf = FastTreeKinematics(urdf_or_xml_path=urdf_path if urdf_path.is_file() else None, device=DEVICE)
    torso_lk_idx = fk_urdf.link_to_idx["torso_link"]
    assert float(fk_urdf.link_com_pos_b[torso_lk_idx, 2].item()) > 0.14
    rp = torch.zeros(4, 3, device=DEVICE)
    rq = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEVICE).expand(4, 4)
    q_z = torch.zeros(4, 29, device=DEVICE)
    qd_z = torch.zeros(4, 29, device=DEVICE)
    w_spin = torch.tensor([[0.0, 2.0, 0.0]], device=DEVICE).expand(4, 3)
    v_origin = torch.tensor([[0.5, 0.0, 0.0]], device=DEVICE).expand(4, 3)
    res_orig = fk_urdf(rp, rq, q_z, v_origin, w_spin, qd_z, root_vel_is_com=False)
    for k, lk_idx in enumerate(fk_urdf.tracked_link_indices.tolist()):
        com_w = torch.einsum("bij,bj->bi", res_orig.tracked_rotmat_w[:, k], fk_urdf.link_com_pos_b[lk_idx].unsqueeze(0))
        v_expected = v_origin + torch.cross(w_spin, res_orig.tracked_pos_w[:, k] + com_w, dim=-1)
        assert (res_orig.tracked_lin_vel_w[:, k] - v_expected).abs().max().item() < 1e-5

    # 3. P2-4: Per-entry noise invariance in TrackerHistoryState & 0 Dynamo breaks in Tracker `_img_step_core`
    task = SugarHOITask(fk_urdf, "CarryBox")
    mock_m = _MockMotionData(fk_urdf, device=DEVICE)
    ref0 = MotionReferenceAdapter(mock_m).get_frame(
        torch.zeros(4, dtype=torch.long, device=DEVICE),
        torch.zeros(4, dtype=torch.long, device=DEVICE),
    )
    s0 = SugarHOITask.pack_state(
        ref0.body_pos_w[:, 0], ref0.body_quat_w[:, 0], ref0.joint_pos,
        ref0.body_lin_vel_w[:, 0], ref0.body_ang_vel_w[:, 0], ref0.joint_vel,
        ref0.obj_pos_w, ref0.obj_quat_w, ref0.obj_lin_vel_w, ref0.obj_ang_vel_w,
    )
    act0 = torch.zeros(4, 29, device=DEVICE)
    hist_a = task.init_tracker_history_from_states(
        s0.unsqueeze(1).expand(4, 5, SDIM), act0.unsqueeze(1).expand(4, 5, 29), add_noise=True
    )
    assert hist_a.is_noisy
    hist_b = task.advance_tracker_history(hist_a, s0, act0, add_noise=True)
    assert (hist_b.base_ang_vel[:, :4] - hist_a.base_ang_vel[:, 1:]).abs().max().item() == 0.0
    assert (hist_b.joint_pos_rel[:, :4] - hist_a.joint_pos_rel[:, 1:]).abs().max().item() == 0.0
    assert (hist_b.joint_vel_rel[:, :4] - hist_a.joint_vel_rel[:, 1:]).abs().max().item() == 0.0
    assert (hist_b.project_gravity[:, :4] - hist_a.project_gravity[:, 1:]).abs().max().item() == 0.0

    # `build_tracker_obs(..., add_noise=True)` must not re-corrupt already-noisy history entries
    cmd_zero = torch.zeros(4, 36, device=DEVICE)
    torch.manual_seed(77)
    obs_1 = task.build_tracker_obs(s0, cmd_zero, hist_b, add_noise=True)
    torch.manual_seed(99)
    obs_2 = task.build_tracker_obs(s0, cmd_zero, hist_b, add_noise=True)
    # Slices [36:492] = base_ang_vel(15) + jpos(145) + jvel(145) + acts(145) + pgrav(15) = 465 dims -> [36:501]
    # Wait: cmd is [0:36], history is [36:501] (465 dims), obj is [501:510]
    assert (obs_1[:, 36:501] - obs_2[:, 36:501]).abs().max().item() == 0.0

    # Verify Tracker `_img_step_core` still compiles with 0 Dynamo graph breaks
    with tempfile.TemporaryDirectory() as tmp_trk:
        b_trk = _SyntheticSugarBridge(stage="tracker", num_envs=8, device=DEVICE)
        cfg_trk = SuperMimicTrainCfg(
            steps_per_env=6, replay_capacity=24, wm_seq_len=4, wm_updates_per_iter=1,
            wm_hidden_dims=(128, 128), actor_hidden_dims=(128, 64),
            wm_batch_size=8, wm_warmup_iters=0, imagination_horizon=4,
            policy_updates_per_iter=1, policy_batch_size=8, frontier_sample_frac=0.0,
            enable_tensorboard=False, compile_models=False,
        )
        t_trk = SuperMimicTrainer(b_trk, pathlib.Path(tmp_trk) / "trk", cfg_trk)
        t_trk.collect_rollout()
        st = t_trk.replay.sample_imagination_starts(8, need_history=True)
        sl = b_trk.motion_ref.get_imagination_slice(st.motion_ids, st.time_steps, 4, need_ref_cur=True)
        fk0 = t_trk.task.run_fk(st.states, with_quat=False, with_anchor_quat=False)
        h0 = t_trk.task.init_tracker_history_from_states(st.hist_states, st.hist_last_actions, st.xi, add_noise=True)
        exp_trk = torch._dynamo.explain(t_trk._img_step_core)(
            st.states, st.prev_actions,
            fk0.tracked_pos_w, fk0.tracked_rotmat_w, fk0.tracked_lin_vel_w, fk0.tracked_ang_vel_w,
            fk0.contact_pos_w, fk0.contact_lin_vel_w, fk0.root_rotmat_w,
            torch.zeros_like(st.prev_actions), torch.zeros_like(st.prev_actions),
            t_trk._one_scalar, t_trk._zero_scalar, st.feet_air_time,
            torch.zeros_like(st.feet_air_time), st.time_steps, st.xi,
            sl.fut_joint_pos[:, 0], sl.fut_joint_vel[:, 0], sl.body_pos_w[:, 0], sl.body_quat_w[:, 0],
            sl.body_rotmat_w[:, 0], sl.body_lin_vel_w[:, 0], sl.body_ang_vel_w[:, 0],
            sl.fut_obj_pos_w[:, 0], sl.fut_obj_quat_w[:, 0], sl.fut_obj_lin_vel_w[:, 0], sl.fut_obj_ang_vel_w[:, 0],
            sl.contact_label[:, 0], sl.o2b_pos_ref[:, 0], sl.o2b_rotmat_ref[:, 0], sl.anc_pg_z_ref[:, 0],
            sl.fut_joint_pos[:, :8], sl.fut_joint_vel[:, :8], sl.fut_anchor_pos_w[:, :8], sl.fut_anchor_quat_w[:, :8],
            sl.fut_obj_pos_w[:, :8], sl.fut_obj_quat_w[:, :8], sl.fut_obj_lin_vel_w[:, :8], sl.fut_obj_ang_vel_w[:, :8],
            h0.base_ang_vel, h0.joint_pos_rel, h0.joint_vel_rel, h0.actions, h0.project_gravity,
            None, None, None, None, None, None, None, None,
            sl.fut_obj_rotmat_w[:, 0], sl.fut_anchor_rotmat_w[:, :8], sl.fut_obj_rotmat_w[:, :8], None, None,
        )
        assert exp_trk.graph_break_count == 0, f"Tracker img_step Dynamo breaks: {exp_trk.break_reasons}"

    # 4. P3-4, P3-5, P3-6: trainreg removal, goal-adaptive physics gate, and grouped train/val split
    for train_p in (
        REPO_ROOT / "scripts" / "supermimic" / "train.py",
        REPO_ROOT / "scripts" / "sugar_il" / "train.py",
    ):
        txt = train_p.read_text(encoding="utf-8")
        assert "trainreg" not in txt and "yexiaoming" not in txt, f"Found stale server hook in {train_p}"

    # Group split prevents sliding windows of the same motion_id leaking between train and val
    g_ids = np.repeat(np.arange(20), 4)  # 80 episodes across 20 parent motions
    v_mask = get_val_mask(len(g_ids), val_ratio=0.1, seed=42, group_ids=g_ids)
    assert np.intersect1d(g_ids[v_mask], g_ids[~v_mask]).size == 0

    # Physics gate must catch mid-air unlanded box even when sliding window starts mid-air (0.85m),
    # while accepting a bottle placed onto a 0.78m table target
    q_id = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32).repeat(2, axis=0)
    midair_carry_fail = {
        "anchor_pos_w": np.array([[0.0, 0.0, 0.85], [0.5, 0.0, 0.75]], dtype=np.float32),
        "anchor_quat_w": q_id,
        "target_obj_pos_b": np.array([[0.4, 0.0, -0.58], [0.4, 0.0, -0.58]], dtype=np.float32),  # goal_z = 0.17m
        "target_obj_quat_b": q_id,
        "obj_pos_w": np.array([[0.3, 0.0, 0.85], [0.8, 0.0, 0.40]], dtype=np.float32),  # ended at 0.40m!
        "obj_quat_w": q_id,
        "obj_lin_vel_w": np.zeros((2, 3), dtype=np.float32),
        "hands_contact_label": np.array([True, False]),
        "project_gravity": np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float32),
    }
    ok_fail, _ = check_terminal_physics_gate(midair_carry_fail)
    assert not ok_fail, "Failed to reject unlanded 0.40m box on mid-air sliding window!"

    table_place_pass = {
        "anchor_pos_w": np.array([[0.0, 0.0, 0.90], [0.5, 0.0, 0.90]], dtype=np.float32),
        "anchor_quat_w": q_id,
        "target_obj_pos_b": np.array([[0.4, 0.0, -0.12], [0.4, 0.0, -0.12]], dtype=np.float32),  # goal_z = 0.78m
        "target_obj_quat_b": q_id,
        "obj_pos_w": np.array([[0.3, 0.0, 0.78], [0.9, 0.0, 0.785]], dtype=np.float32),
        "obj_quat_w": q_id,
        "obj_lin_vel_w": np.zeros((2, 3), dtype=np.float32),
        "hands_contact_label": np.array([True, False]),
        "project_gravity": np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float32),
    }
    ok_table, reason_t = check_terminal_physics_gate(table_place_pass)
    assert ok_table, f"Table goal placement unexpectedly rejected: {reason_t}"

    print("[PASS] Test 17: P1/P2/P3 audit fixes (sparse init_pool, URDF COM, per-entry history noise, group split, physics gate) verified")


def test_18_step4_proprio_generator_and_full_audit_fixes() -> None:
    """Verify Step 4 86D proprio-aware Generator (54D->86D surgical warm-start + EMA) & Sim2Sim/Data audit fixes."""
    import importlib.machinery
    import types
    import numpy as np
    from omegaconf import OmegaConf

    sugar_il_src = str(REPO_ROOT / "source" / "sugar_il")
    if sugar_il_src not in sys.path:
        sys.path.insert(0, sugar_il_src)

    injected_acc = False
    try:
        import accelerate  # noqa: F401
    except ImportError:
        import diffusers  # noqa: F401

        injected_acc = True
        acc_mod = types.ModuleType("accelerate")
        acc_mod.__spec__ = importlib.machinery.ModuleSpec("accelerate", loader=None)
        acc_utils = types.ModuleType("accelerate.utils")
        acc_utils.__spec__ = importlib.machinery.ModuleSpec("accelerate.utils", loader=None)

        class _ProjectCfg:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class _MiniAcc:
            def __init__(self, **kwargs):
                self.device = DEVICE
                self.is_main_process = True
                self.mixed_precision = "no"
                self.sync_gradients = True

            def init_trackers(self, *args, **kwargs):
                pass

            def wait_for_everyone(self):
                pass

            def prepare(self, *objs):
                return tuple(o.to(self.device) if isinstance(o, nn.Module) else o for o in objs)

            def backward(self, loss):
                loss.backward()

            def clip_grad_norm_(self, parameters, max_norm):
                return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

            def unwrap_model(self, m):
                return m

            def gather(self, x):
                return x

            def log(self, *args, **kwargs):
                pass

            def end_training(self):
                pass

        acc_mod.Accelerator = _MiniAcc
        acc_utils.ProjectConfiguration = _ProjectCfg
        acc_mod.utils = acc_utils
        sys.modules["accelerate"] = acc_mod
        sys.modules["accelerate.utils"] = acc_utils

    try:
        from sugar_il.workspace.train_generator_workspace import TrainGeneratorWorkspace
        from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper
        from scripts.sugar_rl.process_tracker_rollout import process_data_to_dict
        from scripts.sim2sim.scene_builder import _G1_CAD_INERTIALS, build_mujoco_scene_xml

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            dir_54 = tmp / "gen_54d"
            dir_86 = tmp / "gen_86d_ema"
            dir_54.mkdir(parents=True, exist_ok=True)
            dir_86.mkdir(parents=True, exist_ok=True)

            def _cfg_gen(use_proprio: bool, use_ema: bool, start_ckpt=None, num_epochs: int = 2) -> OmegaConf:
                return OmegaConf.create(
                    {
                        "name": "train_generator",
                        "task_name": "CarryBox",
                        "n_action_steps": 8,
                        "n_obs_steps": 1,
                        "use_last_action": True,
                        "use_proprio": use_proprio,
                        "use_target": True,
                        "supports_stand_start": True,
                        "num_epochs": num_epochs,
                        "shape_meta": {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}},
                        "policy": {
                            "_target_": "sugar_il.policy.generator.Generator",
                            "shape_meta": {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}},
                            "noise_scheduler": {
                                "_target_": "diffusers.DDIMScheduler",
                                "num_train_timesteps": 10,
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
                                "shape_meta": {"obs": {"n_obs_steps": 1}, "action": {"shape": [36], "horizon": 8}},
                                "feature_dim": 64,
                                "use_last_action": True,
                                "use_target": True,
                                "use_proprio": use_proprio,
                            },
                            "num_inference_steps": 4,
                            "n_layer": 2,
                            "n_head": 4,
                            "p_drop_attn": 0.0,
                            "use_attn_mask": True,
                            "use_proprio": use_proprio,
                            "last_action_drop_prob": None,
                            "start_ckpt_path": str(start_ckpt) if start_ckpt is not None else None,
                        },
                        "ema": {
                            "_target_": "sugar_il.model.diffusion.ema_model.EMAModel",
                            "update_after_step": 0,
                            "inv_gamma": 1.0,
                            "power": 0.75,
                            "min_value": 0.0,
                            "max_value": 0.9999,
                        },
                        "task": {
                            "name": "CarryBox",
                            "dataset": {
                                "_target_": f"{__name__}._SyntheticGeneratorDataset",
                                "length": 8,
                                "horizon": 8,
                                "n_obs_steps": 1,
                                "use_target": True,
                                "use_proprio": use_proprio,
                            },
                            "env_runner": {"_target_": "sugar_il.env_runner.generator_runner.GeneratorRunner"},
                        },
                        "dataloader": {"batch_size": 4, "num_workers": 0, "shuffle": False},
                        "val_dataloader": {"batch_size": 4, "num_workers": 0, "shuffle": False},
                        "optimizer": {"lr": 1e-3, "weight_decay": 1e-4, "betas": [0.95, 0.999]},
                        "training": {
                            "device": str(DEVICE),
                            "seed": 42,
                            "debug": False,
                            "resume": False,
                            "lr_scheduler": "cosine",
                            "lr_warmup_steps": 1,
                            "num_epochs": num_epochs,
                            "gradient_accumulate_every": 1,
                            "use_ema": use_ema,
                            "rollout_every": 100,
                            "checkpoint_every": 1,
                            "val_every": 1,
                            "sample_every": 100,
                            "gen_attn_map": False,
                            "log_every_n_steps": 10,
                            "max_train_steps": None,
                            "max_val_steps": None,
                            "tqdm_interval_sec": 10.0,
                        },
                        "logging": {"project": "test_gen_86d", "name": "unit_test"},
                        "checkpoint": {
                            "topk": {"monitor_key": "val_loss", "mode": "min", "k": 1, "format_str": "epoch={epoch:04d}.ckpt"},
                            "save_last_ckpt": True,
                            "save_last_snapshot": False,
                        },
                    }
                )

            setattr(sys.modules[__name__], "_SyntheticGeneratorDataset", _SyntheticGeneratorDataset)
            # 1) Train 1-epoch 54D baseline checkpoint (`use_proprio=False`)
            ws54 = TrainGeneratorWorkspace(_cfg_gen(use_proprio=False, use_ema=False, num_epochs=1), output_dir=str(dir_54))
            ws54.run()
            ckpt_54 = dir_54 / "checkpoints" / "latest.ckpt"
            assert ckpt_54.is_file()

            # 2) Surgically warm-start 86D (`use_proprio=True, use_ema=True`) from `ckpt_54`!
            ws86 = TrainGeneratorWorkspace(
                _cfg_gen(use_proprio=True, use_ema=True, start_ckpt=ckpt_54, num_epochs=2), output_dir=str(dir_86)
            )
            assert ws86.model.obs_encoder.output_shape() == ((1, 4, 64), [1, 1, 1, 1])
            assert tuple(ws86.model.model.cond_pos_emb.shape) == (1, 5, 64)
            assert abs(ws86.model.model.last_action_drop_prob - 0.25) < 1e-6
            # Mask 0 must mask ONLY `last_action` (idx 1) while keeping `obj` (0), `target` (2), `proprio` (3), `time` (4) True!
            m0 = ws86.model.model.blocks[0].cross_attn.masks[0, 0]
            assert m0.tolist() == [True, False, True, True, True]
            ws86.run()
            ckpt_86 = dir_86 / "checkpoints" / "latest.ckpt"
            assert ckpt_86.is_file()

            # 3) Verify `GeneratorWrapper.load` seamlessly loads both legacy 54D and upgraded 86D+EMA checkpoints
            gw54 = GeneratorWrapper.load(str(ckpt_54), device=str(DEVICE))
            gw86 = GeneratorWrapper.load(str(ckpt_86), device=str(DEVICE))
            assert not gw54.use_proprio and gw86.use_proprio

            q_id = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], device=DEVICE)
            obs_a = GeneratorObs(
                obj_pos_b=torch.zeros(1, 1, 3, device=DEVICE),
                obj_ori_b=q_id,
                joint_pos=torch.zeros(1, 1, 29, device=DEVICE),
                project_gravity=torch.tensor([[[0.0, 0.0, -1.0]]], device=DEVICE),
                target_obj_pos_b=torch.ones(1, 1, 3, device=DEVICE) * 0.5,
                target_obj_ori_b=q_id,
                last_command=torch.zeros(1, 1, 36, device=DEVICE),
            )
            obs_b = GeneratorObs(
                obj_pos_b=obs_a.obj_pos_b,
                obj_ori_b=obs_a.obj_ori_b,
                joint_pos=torch.ones(1, 1, 29, device=DEVICE) * 0.8,
                project_gravity=torch.tensor([[[0.3, 0.0, -0.9539]]], device=DEVICE),
                target_obj_pos_b=obs_a.target_obj_pos_b,
                target_obj_ori_b=obs_a.target_obj_ori_b,
                last_command=obs_a.last_command,
            )
            torch.manual_seed(1234)
            out_a = gw86.predict(obs_a)
            torch.manual_seed(1234)
            out_b = gw86.predict(obs_b)
            assert out_a.shape == (1, 36, 36)
            assert float((out_a - out_b).abs().max().item()) > 1e-5, "86D proprio token had zero effect on Generator output!"

            # 4) Verify `process_tracker_rollout` causal `joint_pos[0] == q_stand`, terminal `T-1` preservation & 10-frame `end_padding`
            T_odd = 23  # (23 - 1) = 22, 22 % 5 == 2 != 0
            q_id_np = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (T_odd, 1))
            rp_np = np.linspace([0.0, 0.0, 0.76], [0.8, 0.0, 0.76], T_odd).astype(np.float32)
            anc_np = rp_np + np.array([[0.0, 0.0, 0.14]], dtype=np.float32)
            obj_w_np = np.linspace([0.9, 0.0, 0.17], [1.4, 0.15, 0.17], T_odd).astype(np.float32)
            act_ref_j = np.ones((T_odd, 29), dtype=np.float32) * 0.2
            act_ref_j[-1] = -0.33  # Distinct final frame 22 to verify T-1 preservation!
            npz_t = tmp / "motion_0_env_0_t0-22_idx_0.npz"
            np.savez(
                npz_t,
                ref_joint_pos=act_ref_j,
                ref_root_lin_vel_b=np.tile(np.array([[0.4, 0.0, 0.0]], dtype=np.float32), (T_odd, 1)),
                ref_root_ang_vel_b=np.zeros((T_odd, 3), dtype=np.float32),
                ref_contact_label=np.zeros((T_odd,), dtype=np.float32),
                joint_pos=np.ones((T_odd, 29), dtype=np.float32) * 0.15,
                project_gravity=np.tile(np.array([[0.08, 0.0, -0.9968]], dtype=np.float32), (T_odd, 1)),
                root_pos_w=rp_np,
                root_quat_w=q_id_np,
                anchor_pos_w=anc_np,
                anchor_quat_w=q_id_np,
                obj_pos_w=obj_w_np,
                obj_quat_w=q_id_np,
                obj_lin_vel_w=np.zeros((T_odd, 3), dtype=np.float32),
                obj_pos_b=obj_w_np - anc_np,
                obj_quat_b=q_id_np,
                target_obj_pos_b=np.tile(np.array([[1.5, 0.0, -0.73]], dtype=np.float32), (T_odd, 1)),
                target_obj_quat_b=q_id_np,
                hands_contact_label=np.zeros((T_odd,), dtype=bool),
                rollout_start=0,
                rollout_end=T_odd - 1,
                original_max_timestep=T_odd,
            )
            q_stand = np.linspace(-0.2, 0.2, 29, dtype=np.float32)
            ep_d, sp_f, ep_f, _ = process_data_to_dict(
                str(npz_t), hindsight_relabel=True, zero_pad_vel=True, prepend_stand_start=True, q_stand_bfs=q_stand
            )
            assert ep_d is not None and sp_f and ep_f
            # Causal stand start: frame 0 `joint_pos` == `q_stand` and `project_gravity` == `[0, 0, -1]`
            assert np.allclose(ep_d["joint_pos"][0], q_stand, atol=1e-6)
            assert np.allclose(ep_d["project_gravity"][0], np.array([0.0, 0.0, -1.0]), atol=1e-6)
            # Terminal T-1 preservation (`-0.33`) & 10-frame end_padding so `max_start = L - 8` reaches zero-vel `last_action`!
            assert np.allclose(ep_d["action"][-1, :29], -0.33, atol=1e-6)
            L_ep = ep_d["action"].shape[0]
            max_obs_idx = L_ep - 8  # SequenceSampler with horizon=8, pad_after=0
            assert np.allclose(ep_d["last_action"][max_obs_idx, 29:36], 0.0, atol=1e-6)

            # 5) Verify Sim2Sim URDF mass alignment (33.339 kg, no +1.386 kg double-counted head/hands) & floor friction `<pair>`
            total_cad_mass = sum(v[0] for v in _G1_CAD_INERTIALS.values())
            assert abs(total_cad_mass - 33.339142) < 0.01, f"Unexpected G1 mass: {total_cad_mass}"
            xml_push, _, _ = build_mujoco_scene_xml("PushBox", output_xml_path=tmp / "push_test.xml")
            xml_txt = xml_push.read_text(encoding="utf-8")
            assert '<pair geom1="floor" geom2="obj_col_' in xml_txt and 'friction="0.55 0.55' in xml_txt
    finally:
        if injected_acc:
            sys.modules.pop("accelerate", None)
            sys.modules.pop("accelerate.utils", None)

    print("[PASS] Test 18: Step 4 86D proprio Generator (54D->86D surgical warm-start + EMA) & Sim2Sim/Data audit fixes verified")


def test_19_anti_tiptoe_stance_and_54d_precision_upgrades() -> None:
    """Verify Tracker static stance anti-tiptoe shaping/BC-gating and 54D Generator shortcut-breaking + terminal upsampling."""
    from sugar_rl.supermimic.hoi_task import RefFrame

    fk = FastTreeKinematics(device=DEVICE)
    task_off = SugarHOITask(fk, "CarryBox", stage="tracker", stand_still_weight=0.0)
    task_on = SugarHOITask(fk, "CarryBox", stage="tracker", stand_still_weight=0.8)

    # 1) Build exact upright static reference frame (`pelvis_z=0.752`, `ankle_z=0.0303m`, zero velocity)
    B = 4
    q_def = fk.default_joint_pos.unsqueeze(0).expand(B, -1)
    r_pos = torch.tensor([[0.0, 0.0, 0.752]], device=DEVICE).expand(B, -1)
    r_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEVICE).expand(B, -1)
    z3 = torch.zeros(B, 3, device=DEVICE)
    z29 = torch.zeros(B, 29, device=DEVICE)
    fk_ref = fk(r_pos, r_quat, q_def, z3, z3, z29, with_quat=True)
    obj_p = torch.tensor([[0.55, 0.0, 0.17]], device=DEVICE).expand(B, -1)
    obj_q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEVICE).expand(B, -1)

    ref_static = RefFrame(
        joint_pos=q_def.clone(),
        joint_vel=z29.clone(),
        body_pos_w=fk_ref.tracked_pos_w.clone(),
        body_quat_w=fk_ref.tracked_quat_w.clone(),
        body_lin_vel_w=torch.zeros_like(fk_ref.tracked_pos_w),
        body_ang_vel_w=torch.zeros_like(fk_ref.tracked_pos_w),
        obj_pos_w=obj_p.clone(),
        obj_quat_w=obj_q.clone(),
        obj_lin_vel_w=z3.clone(),
        obj_ang_vel_w=z3.clone(),
        contact_label=torch.zeros(B, device=DEVICE),
    )
    s_grounded = task_on.pack_state(r_pos, r_quat, q_def, z3, z3, z29, obj_p, obj_q, z3, z3)
    q_tiptoe = q_def.clone().detach().requires_grad_(True)
    r_pos_lift = torch.tensor([[0.0, 0.0, 0.815]], device=DEVICE).expand(B, -1)  # lifted +6.3cm tiptoe!
    qd_tiptoe = torch.ones(B, 29, device=DEVICE) * 0.8
    s_tiptoe = task_on.pack_state(r_pos_lift, r_quat, q_tiptoe, z3, z3, qd_tiptoe, obj_p, obj_q, z3, z3)
    a_zero = torch.zeros(B, 29, device=DEVICE)

    rew_gnd, _, _ = task_on.compute_reward_and_termination(
        s_grounded, s_grounded, a_zero, a_zero, ref_cur=ref_static, imagination_shaping=True
    )
    rew_tip, _, _ = task_on.compute_reward_and_termination(
        s_grounded, s_tiptoe, a_zero, a_zero, ref_cur=ref_static, imagination_shaping=True
    )
    rew_tip_off, _, _ = task_off.compute_reward_and_termination(
        s_grounded, s_tiptoe, a_zero, a_zero, ref_cur=ref_static, imagination_shaping=True
    )
    # Tiptoe penalty must strongly reduce reward under static ref and backpropagate cleanly to `q_tiptoe`
    pen_diff = float((rew_tip_off - rew_tip).mean().item())
    assert pen_diff > 0.03 and float((rew_gnd - rew_tip).mean().item()) > 0.03, f"Weak tiptoe penalty: {pen_diff}"
    rew_tip.sum().backward()
    assert q_tiptoe.grad is not None and float(q_tiptoe.grad.abs().max().item()) > 1e-6

    # Walking reference (`ref_f_vxy = 0.35 m/s` > 0.06) must incur ZERO `stand_still_weight` penalty!
    bv_walk = torch.zeros_like(fk_ref.tracked_pos_w)
    bv_walk[:, [3, 6], 0] = 0.35
    ref_walk = RefFrame(
        joint_pos=q_def.clone(),
        joint_vel=torch.ones_like(z29) * 0.5,
        body_pos_w=fk_ref.tracked_pos_w.clone(),
        body_quat_w=fk_ref.tracked_quat_w.clone(),
        body_lin_vel_w=bv_walk,
        body_ang_vel_w=torch.zeros_like(fk_ref.tracked_pos_w),
        obj_pos_w=obj_p.clone(),
        obj_quat_w=obj_q.clone(),
        obj_lin_vel_w=z3.clone(),
        obj_ang_vel_w=z3.clone(),
        contact_label=torch.zeros(B, device=DEVICE),
    )
    s_tip_det = s_tiptoe.detach()
    rw_on, _, _ = task_on.compute_reward_and_termination(
        s_grounded, s_tip_det, a_zero, a_zero, ref_cur=ref_walk, imagination_shaping=True
    )
    rw_off, _, _ = task_off.compute_reward_and_termination(
        s_grounded, s_tip_det, a_zero, a_zero, ref_cur=ref_walk, imagination_shaping=True
    )
    assert float((rw_on - rw_off).abs().max().item()) < 1e-7, "stand_still_weight leaked into walking gait!"

    # 2) Verify 54D Generator `probs` preservation across warm-start, `last_action_noise_std` & `GeneratorDataset` terminal upsampling
    import importlib.machinery
    import types
    import numpy as np

    sugar_il_src = str(REPO_ROOT / "source" / "sugar_il")
    if sugar_il_src not in sys.path:
        sys.path.insert(0, sugar_il_src)

    injected_stubs: list[str] = []
    for mod_name in ("zarr", "numcodecs"):
        try:
            __import__(mod_name)
        except ImportError:
            m = types.ModuleType(mod_name)
            m.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
            m.Group = object
            m.abc = types.SimpleNamespace(Codec=object)
            sys.modules[mod_name] = m
            injected_stubs.append(mod_name)

    try:
        from sugar_il.common.streaming_replay_buffer import StreamingReplayBuffer
        from sugar_il.dataset.generator_dataset import GeneratorDataset
        from sugar_il.model.diffusion.transformer_for_action_diffusion import TransformerForActionDiffusion

        m_old = TransformerForActionDiffusion(
            input_dim=36, output_dim=36, action_horizon=8, n_layer=2, n_head=4, n_emb=64,
            max_cond_tokens=4, obs_part_length=[1, 1, 1], use_attn_mask=True, last_action_drop_prob=0.10,
        )
        m_new = TransformerForActionDiffusion(
            input_dim=36, output_dim=36, action_horizon=8, n_layer=2, n_head=4, n_emb=64,
            max_cond_tokens=4, obs_part_length=[1, 1, 1], use_attn_mask=True, last_action_drop_prob=0.40,
        )
        m_new.load_state_dict(m_old.state_dict(), strict=True)
        assert abs(float(m_new.blocks[0].cross_attn.probs[0].item()) - 0.40) < 1e-6, "Old checkpoint overwrote probs buffer!"

        L_tot = 40
        fake_buf = StreamingReplayBuffer()
        fake_buf._data = {
            "obj_pos_b": np.zeros((L_tot, 3), dtype=np.float32),
            "obj_ori_b": np.tile(np.array([[1, 0, 0, 0]], dtype=np.float32), (L_tot, 1)),
            "joint_pos": np.zeros((L_tot, 29), dtype=np.float32),
            "project_gravity": np.tile(np.array([[0, 0, -1]], dtype=np.float32), (L_tot, 1)),
            "target_obj_pos_b": np.ones((L_tot, 3), dtype=np.float32),
            "target_obj_ori_b": np.tile(np.array([[1, 0, 0, 0]], dtype=np.float32), (L_tot, 1)),
            "action": np.zeros((L_tot, 36), dtype=np.float32),
            "last_action": np.zeros((L_tot, 36), dtype=np.float32),
        }
        fake_buf._meta = {
            "episode_ends": np.array([20, 40], dtype=np.int64),
            "motion_ids": np.array([0, 1], dtype=np.int64),
        }
        orig_copy = StreamingReplayBuffer.copy_from_path
        StreamingReplayBuffer.copy_from_path = classmethod(lambda cls, path, keys=None: fake_buf)
        try:
            ds_base = GeneratorDataset(["mem://mini"], horizon=8, n_obs_steps=1, val_ratio=0.5, use_last_action=True, use_target=True)
            ds_up = GeneratorDataset(
                ["mem://mini"], horizon=8, n_obs_steps=1, val_ratio=0.5, use_last_action=True, use_target=True,
                terminal_upsample_steps=10, terminal_upsample_factor=3,
            )
            # Base train has 13 windows (starts 0..12); tail `thresh = 20 - 10 = 10` matches starts [10, 11, 12] (3 windows) -> +3*(3-1)=+6 -> 19!
            assert len(ds_base) == 13 and len(ds_up) == 19, f"Unexpected upsampled len: base={len(ds_base)}, up={len(ds_up)}"
            assert len(ds_up.get_validation_dataset()) == 13, "Validation dataset must NOT be upsampled!"
        finally:
            StreamingReplayBuffer.copy_from_path = orig_copy
    finally:
        for mod_name in injected_stubs:
            sys.modules.pop(mod_name, None)

    print("[PASS] Test 19: Anti-tiptoe static stance shaping/gating & 54D shortcut-breaking + terminal upsampling verified")


def test_20_tracker_stand_v2_flat_feet_upright_gate_and_delay() -> None:
    """Verify tracker_stand_v2 upgrades: static/stance flat-foot tilt penalty, crouch upright_gate, & causal 1-step BPTT delay."""
    import math
    from sugar_rl.supermimic.hoi_task import RefFrame

    torch.manual_seed(2030)
    fk = FastTreeKinematics(device=DEVICE)
    B = 4
    q_def = fk.default_joint_pos.unsqueeze(0).expand(B, -1)
    r_pos = torch.tensor([[0.0, 0.0, 0.752]], device=DEVICE).expand(B, -1)
    r_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEVICE).expand(B, -1)
    z3 = torch.zeros(B, 3, device=DEVICE)
    z29 = torch.zeros(B, 29, device=DEVICE)
    obj_p = torch.tensor([[0.55, 0.0, 0.17]], device=DEVICE).expand(B, -1)
    obj_q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEVICE).expand(B, -1)
    a_zero = torch.zeros(B, 29, device=DEVICE)

    fk_ref = fk(r_pos, r_quat, q_def, z3, z3, z29, with_quat=True)
    ref_static = RefFrame(
        joint_pos=q_def.clone(), joint_vel=z29.clone(),
        body_pos_w=fk_ref.tracked_pos_w.clone(), body_quat_w=fk_ref.tracked_quat_w.clone(),
        body_lin_vel_w=torch.zeros_like(fk_ref.tracked_pos_w), body_ang_vel_w=torch.zeros_like(fk_ref.tracked_pos_w),
        obj_pos_w=obj_p.clone(), obj_quat_w=obj_q.clone(), obj_lin_vel_w=z3.clone(), obj_ang_vel_w=z3.clone(),
        contact_label=torch.zeros(B, device=DEVICE),
    )

    # 1) Tilted left ankle (~8.6 deg = 0.15 rad) while grounded (p_gnd=1, ankle_z <= 0.036m) must be penalized by pen_flat & flat_feet
    l_ank_pitch = fk.env_joint_names.index("left_ankle_pitch_joint")
    q_tilt = q_def.clone()
    q_tilt[:, l_ank_pitch] = q_tilt[:, l_ank_pitch] + 0.15
    q_tilt = q_tilt.detach().requires_grad_(True)
    s_flat = SugarHOITask.pack_state(r_pos, r_quat, q_def, z3, z3, z29, obj_p, obj_q, z3, z3)
    s_tilt = SugarHOITask.pack_state(r_pos, r_quat, q_tilt, z3, z3, z29, obj_p, obj_q, z3, z3)
    logits_gnd = torch.tensor([[-10.0, -10.0, 10.0, 10.0, -20.0]], device=DEVICE).expand(B, 5)
    logits_air = torch.tensor([[-10.0, -10.0, -10.0, -10.0, -20.0]], device=DEVICE).expand(B, 5)

    task_base = SugarHOITask(fk, "CarryBox", stage="tracker", stand_still_weight=0.0, flat_feet_weight=0.0)
    task_still = SugarHOITask(fk, "CarryBox", stage="tracker", stand_still_weight=0.5, flat_feet_weight=0.0)
    task_ff = SugarHOITask(fk, "CarryBox", stage="tracker", stand_still_weight=0.0, flat_feet_weight=12.0)

    r_b, _, _ = task_base.compute_reward_and_termination(s_flat, s_tilt.detach(), a_zero, a_zero, ref_cur=ref_static, contact_logits=logits_gnd, imagination_shaping=True)
    r_s, _, _ = task_still.compute_reward_and_termination(s_flat, s_tilt, a_zero, a_zero, ref_cur=ref_static, contact_logits=logits_gnd, imagination_shaping=True)
    assert float((r_b - r_s).mean().item()) > 0.004, f"Static pen_flat too weak on 8.6-deg tilted grounded foot: {(r_b - r_s).mean().item()}"
    r_s.sum().backward()
    assert q_tilt.grad is not None and float(q_tilt.grad[:, l_ank_pitch].abs().mean().item()) > 1e-4

    # 2) Low-crouch static reference (`ref_pelvis_z = 0.52m < 0.58m`) must zero out `upright_gate` (free low-crouch recovery steps)
    bpos_crouch = fk_ref.tracked_pos_w.clone()
    bpos_crouch[:, 0, 2] = 0.52
    ref_crouch = RefFrame(
        joint_pos=q_def.clone(), joint_vel=z29.clone(),
        body_pos_w=bpos_crouch, body_quat_w=fk_ref.tracked_quat_w.clone(),
        body_lin_vel_w=torch.zeros_like(bpos_crouch), body_ang_vel_w=torch.zeros_like(bpos_crouch),
        obj_pos_w=obj_p.clone(), obj_quat_w=obj_q.clone(), obj_lin_vel_w=z3.clone(), obj_ang_vel_w=z3.clone(),
        contact_label=torch.zeros(B, device=DEVICE),
    )
    r_cb, _, _ = task_base.compute_reward_and_termination(s_flat, s_tilt.detach(), a_zero, a_zero, ref_cur=ref_crouch, contact_logits=logits_gnd, imagination_shaping=True)
    r_cs, _, _ = task_still.compute_reward_and_termination(s_flat, s_tilt.detach(), a_zero, a_zero, ref_cur=ref_crouch, contact_logits=logits_gnd, imagination_shaping=True)
    assert float((r_cb - r_cs).abs().max().item()) < 1e-7, "stand_still_weight leaked into low-crouch box placement!"

    # 3) Stance `flat_feet_weight` active when grounded & deviating, zero when airborne, zero when matching tilted reference
    r_ff_gnd, _, _ = task_ff.compute_reward_and_termination(s_flat, s_tilt.detach(), a_zero, a_zero, ref_cur=ref_static, contact_logits=logits_gnd, imagination_shaping=True)
    r_b_air, _, _ = task_base.compute_reward_and_termination(s_flat, s_tilt.detach(), a_zero, a_zero, ref_cur=ref_static, contact_logits=logits_air, imagination_shaping=True)
    r_ff_air, _, _ = task_ff.compute_reward_and_termination(s_flat, s_tilt.detach(), a_zero, a_zero, ref_cur=ref_static, contact_logits=logits_air, imagination_shaping=True)
    assert float((r_b - r_ff_gnd).mean().item()) > 0.004, "flat_feet_weight failed to penalize tilted stance foot!"
    assert float((r_b_air - r_ff_air).abs().max().item()) < 1e-4, "flat_feet_weight leaked into airborne swing foot!"
    fk_tilt_ref = fk(r_pos, r_quat, q_tilt.detach(), z3, z3, z29, with_quat=True)
    ref_tilted = RefFrame(
        joint_pos=q_tilt.detach().clone(), joint_vel=z29.clone(),
        body_pos_w=fk_tilt_ref.tracked_pos_w.clone(), body_quat_w=fk_tilt_ref.tracked_quat_w.clone(),
        body_lin_vel_w=torch.zeros_like(fk_tilt_ref.tracked_pos_w), body_ang_vel_w=torch.zeros_like(fk_tilt_ref.tracked_pos_w),
        obj_pos_w=obj_p.clone(), obj_quat_w=obj_q.clone(), obj_lin_vel_w=z3.clone(), obj_ang_vel_w=z3.clone(),
        contact_label=torch.zeros(B, device=DEVICE),
    )
    r_bt, _, _ = task_base.compute_reward_and_termination(s_flat, s_tilt.detach(), a_zero, a_zero, ref_cur=ref_tilted, contact_logits=logits_gnd, imagination_shaping=True)
    r_fft, _, _ = task_ff.compute_reward_and_termination(s_flat, s_tilt.detach(), a_zero, a_zero, ref_cur=ref_tilted, contact_logits=logits_gnd, imagination_shaping=True)
    assert float((r_bt - r_fft).abs().max().item()) < 1e-6, "flat_feet_weight penalized foot matching tilted reference!"

    # 4) Causal 1-step (20ms) BPTT action delay in SuperMimicTrainer + Teacher BC masking on delayed rollouts
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        b_ref = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        cfg_ref = SuperMimicTrainCfg(
            steps_per_env=6, replay_capacity=24, wm_seq_len=4, wm_updates_per_iter=1,
            wm_hidden_dims=(128, 128), actor_hidden_dims=(128, 64),
            wm_batch_size=8, wm_warmup_iters=0, imagination_horizon=4,
            policy_updates_per_iter=1, policy_batch_size=8, save_interval=1,
            enable_tensorboard=False, compile_models=False,
        )
        t_ref = SuperMimicTrainer(b_ref, tmp / "ref", cfg_ref)
        ref_ckpt = t_ref.learn(max_iterations=1)

        b_trk = _SyntheticSugarBridge(stage="tracker", num_envs=8, device=DEVICE)
        cfg_delay = SuperMimicTrainCfg(
            steps_per_env=6, replay_capacity=24, wm_seq_len=4, wm_updates_per_iter=1,
            wm_hidden_dims=(128, 128), actor_hidden_dims=(128, 64),
            wm_batch_size=8, wm_warmup_iters=0, imagination_horizon=4,
            policy_updates_per_iter=1, policy_batch_size=8, frontier_sample_frac=0.0,
            stand_still_weight=0.48, flat_feet_weight=12.0, action_delay_prob=1.0,
            bc_init_coef=1.0, enable_tensorboard=False, compile_models=False,
        )
        t_trk = SuperMimicTrainer(b_trk, tmp / "trk_delay", cfg_delay, teacher_ckpt=ref_ckpt)
        t_trk.collect_rollout()
        t_trk.update_world_model()
        w_before = [p.detach().clone() for p in t_trk._raw_policy.parameters() if p.requires_grad]
        pol_stats = t_trk.update_policy(iteration=0)
        assert abs(float(pol_stats.get("policy/bc_loss", 0.0))) < 1e-7, (
            f"Expected zero Teacher BC when action_delay_prob=1.0, got {pol_stats.get('policy/bc_loss')}"
        )
        w_delta = max(float((p.detach() - wb).abs().max().item()) for p, wb in zip((x for x in t_trk._raw_policy.parameters() if x.requires_grad), w_before))
        assert math.isfinite(w_delta) and w_delta > 0.0, f"Policy did not update through 1-step delayed BPTT (delta={w_delta})"

    print("[PASS] Test 20: tracker_stand_v2 flat-foot tilt penalty, crouch upright_gate & causal 1-step BPTT delay verified")


def test_21_causal_2step_40ms_action_delay() -> None:
    """Verify 0/1/2-step (0/20/40ms) causal BPTT action delay, 2-step gradient flow, BC masking & probability validation."""
    import math

    torch.manual_seed(2031)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # 1) Reject invalid probability sum p1 + p2 > 1.0
        b_bad = _SyntheticSugarBridge(stage="tracker", num_envs=4, device=DEVICE)
        try:
            SuperMimicTrainer(
                b_bad,
                tmp / "bad_probs",
                SuperMimicTrainCfg(action_delay_prob=0.6, action_delay2_prob=0.5, enable_tensorboard=False),
            )
            raise AssertionError("Expected ValueError when action_delay_prob + action_delay2_prob > 1.0")
        except ValueError:
            pass

        # 2) Train a tiny Refiner teacher for BC masking verification
        b_ref = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        cfg_ref = SuperMimicTrainCfg(
            steps_per_env=6, replay_capacity=24, wm_seq_len=4, wm_updates_per_iter=1,
            wm_hidden_dims=(128, 128), actor_hidden_dims=(128, 64),
            wm_batch_size=8, wm_warmup_iters=0, imagination_horizon=5,
            policy_updates_per_iter=1, policy_batch_size=8, save_interval=1,
            enable_tensorboard=False, compile_models=False,
        )
        t_ref = SuperMimicTrainer(b_ref, tmp / "ref", cfg_ref)
        ref_ckpt = t_ref.learn(max_iterations=1)

        # 3) Pure 2-step (40ms) delay (`action_delay2_prob=1.0`): WM must receive prev2_a, BC=0, & BPTT grads flow across 2 steps
        b_d2 = _SyntheticSugarBridge(stage="tracker", num_envs=8, device=DEVICE)
        cfg_d2 = SuperMimicTrainCfg(
            steps_per_env=6, replay_capacity=24, wm_seq_len=4, wm_updates_per_iter=1,
            wm_hidden_dims=(128, 128), actor_hidden_dims=(128, 64),
            wm_batch_size=8, wm_warmup_iters=0, imagination_horizon=5,
            policy_updates_per_iter=1, policy_batch_size=8, frontier_sample_frac=0.0,
            stand_still_weight=0.48, flat_feet_weight=12.0,
            action_delay_prob=0.0, action_delay2_prob=1.0,
            bc_init_coef=1.0, enable_tensorboard=False, compile_models=False,
        )
        t_d2 = SuperMimicTrainer(b_d2, tmp / "trk_d2", cfg_d2, teacher_ckpt=ref_ckpt)
        t_d2.collect_rollout()
        t_d2.update_world_model()

        # Spy on policy outputs & WorldModel.step to confirm exact 2-step causality:
        #   tau=0,1 execute detached replay prev2_a/prev_a (zero grad wrt policy),
        #   tau=2 executes differentiable a_0 from tau=0 (exact value match & nonzero grad)!
        seen_pol_actions: list[Tensor] = []
        seen_wm_actions: list[Tensor] = []
        orig_pol_fwd = t_d2._raw_policy.forward_mean_and_residual
        orig_wm_step = t_d2._raw_world_model.step

        def _spy_pol_fwd(obs, **kwargs):
            a_m, res = orig_pol_fwd(obs, **kwargs)
            seen_pol_actions.append(a_m)
            return a_m, res

        def _spy_wm_step(task, s, a, xi, **kwargs):
            seen_wm_actions.append(a)
            return orig_wm_step(task, s, a, xi, **kwargs)

        t_d2._raw_policy.forward_mean_and_residual = _spy_pol_fwd
        t_d2._raw_world_model.step = _spy_wm_step
        w_before = [p.detach().clone() for p in t_d2._raw_policy.parameters() if p.requires_grad]
        pol_stats = t_d2.update_policy(iteration=0)
        t_d2._raw_policy.forward_mean_and_residual = orig_pol_fwd
        t_d2._raw_world_model.step = orig_wm_step

        assert len(seen_wm_actions) == 5 and len(seen_pol_actions) == 5
        assert float((seen_wm_actions[2].detach() - seen_pol_actions[0].detach()).abs().max().item()) < 1e-6, (
            "tau=2 WM action must exactly match tau=0 policy output a_0!"
        )
        assert float((seen_wm_actions[3].detach() - seen_pol_actions[1].detach()).abs().max().item()) < 1e-6, (
            "tau=3 WM action must exactly match tau=1 policy output a_1!"
        )
        assert float((seen_wm_actions[4].detach() - seen_pol_actions[2].detach()).abs().max().item()) < 1e-6, (
            "tau=4 WM action must exactly match tau=2 policy output a_2!"
        )
        assert abs(float(pol_stats.get("policy/bc_loss", 0.0))) < 1e-7, (
            f"Expected zero Teacher BC when action_delay2_prob=1.0, got {pol_stats.get('policy/bc_loss')}"
        )
        w_delta = max(
            float((p.detach() - wb).abs().max().item())
            for p, wb in zip((x for x in t_d2._raw_policy.parameters() if x.requires_grad), w_before)
        )
        assert math.isfinite(w_delta) and w_delta > 0.0, f"Policy failed to update via 2-step delayed BPTT (delta={w_delta})"

        # Verify pure 2-step gradient flow directly (zero grad on tau=0/1 executed actions, nonzero on tau=2)
        starts_g = t_d2.replay.sample_imagination_starts(8, need_history=True, frontier_frac=0.0)
        s0 = starts_g.states
        pa = starts_g.prev_actions
        p2a = starts_g.hist_last_actions[:, -2]
        m2 = torch.ones((8, 1), device=DEVICE)
        hist0 = t_d2.task.init_tracker_history_from_states(starts_g.hist_states, starts_g.hist_last_actions, xi=starts_g.xi, add_noise=False)
        ref0 = t_d2.bridge.motion_ref.get_frame(starts_g.motion_ids, starts_g.time_steps)
        obs0 = t_d2.task.build_tracker_obs(s0, ref0.tracker_command_36(), hist0, add_noise=False)
        a0, _ = t_d2._raw_policy.forward_mean_and_residual(obs0, update_rms=False)
        a_exec0 = (1.0 - m2) * a0 + m2 * p2a
        g0 = torch.autograd.grad(a_exec0.sum(), [p for p in t_d2._raw_policy.parameters() if p.requires_grad], retain_graph=True, allow_unused=True)
        g0_max = max(float(g.abs().max().item()) for g in g0 if g is not None)
        assert g0_max == 0.0, f"tau=0 delayed execution leaked gradient to a_0 (max={g0_max})"
        g2 = torch.autograd.grad((m2 * a0).sum(), [p for p in t_d2._raw_policy.parameters() if p.requires_grad], allow_unused=True)
        g2_max = max(float(g.abs().max().item()) for g in g2 if g is not None)
        assert g2_max > 0.0, "2-step delayed execution failed to propagate gradient back to a_0!"

        # 4) Mixed 0/1/2-step DR (`p1=0.40, p2=0.40`) runs cleanly with positive zero-delay BC & finite updates
        b_mix = _SyntheticSugarBridge(stage="tracker", num_envs=8, device=DEVICE)
        cfg_mix = SuperMimicTrainCfg(
            steps_per_env=6, replay_capacity=24, wm_seq_len=4, wm_updates_per_iter=1,
            wm_hidden_dims=(128, 128), actor_hidden_dims=(128, 64),
            wm_batch_size=8, wm_warmup_iters=0, imagination_horizon=5,
            policy_updates_per_iter=1, policy_batch_size=16, frontier_sample_frac=0.0,
            stand_still_weight=0.48, flat_feet_weight=12.0,
            action_delay_prob=0.40, action_delay2_prob=0.40,
            bc_init_coef=0.5, enable_tensorboard=False, compile_models=False,
        )
        t_mix = SuperMimicTrainer(b_mix, tmp / "trk_mix", cfg_mix, teacher_ckpt=ref_ckpt)
        t_mix.collect_rollout()
        t_mix.update_world_model()
        w_before_mix = [p.detach().clone() for p in t_mix._raw_policy.parameters() if p.requires_grad]
        mix_stats = t_mix.update_policy(iteration=0)
        assert math.isfinite(float(mix_stats.get("policy/bc_loss", 0.0)))
        w_delta_mix = max(
            float((p.detach() - wb).abs().max().item())
            for p, wb in zip((x for x in t_mix._raw_policy.parameters() if x.requires_grad), w_before_mix)
        )
        assert math.isfinite(w_delta_mix) and w_delta_mix > 0.0

    print("[PASS] Test 21: causal 0/1/2-step (0/20/40ms) BPTT action delay, 2-step grad flow & BC masking verified")


def test_22_semi_implicit_euler_exact_inverse_and_zero_init() -> None:
    """Verify semi-implicit Euler round-trip identity, zero-init constant-velocity prior & masked NaN safety."""
    torch.manual_seed(2200)
    fk = FastTreeKinematics(device=DEVICE)
    task = SugarHOITask(fk, "CarryBox", step_dt=0.02)

    B = 32
    q0_rot = quat_normalize(torch.randn(B, 4, device=DEVICE))
    oq0_rot = quat_normalize(torch.randn(B, 4, device=DEVICE))
    # Small physical single-step rotations (< pi/2) ensure unique hemisphere quaternion equality
    dq_rot = axis_angle_to_quat(torch.randn(B, 3, device=DEVICE) * 0.15)
    doq_rot = axis_angle_to_quat(torch.randn(B, 3, device=DEVICE) * 0.15)

    s0 = SugarHOITask.pack_state(
        root_pos=torch.randn(B, 3, device=DEVICE),
        root_quat=q0_rot,
        q=torch.randn(B, 29, device=DEVICE) * 0.3,
        root_lin_vel=torch.randn(B, 3, device=DEVICE) * 0.8,
        root_ang_vel=torch.randn(B, 3, device=DEVICE) * 1.2,
        qd=torch.randn(B, 29, device=DEVICE) * 1.5,
        obj_pos=torch.randn(B, 3, device=DEVICE),
        obj_quat=oq0_rot,
        obj_lin_vel=torch.randn(B, 3, device=DEVICE) * 0.8,
        obj_ang_vel=torch.randn(B, 3, device=DEVICE) * 1.2,
    )
    s1 = SugarHOITask.pack_state(
        root_pos=s0[:, 0:3] + torch.randn(B, 3, device=DEVICE) * 0.03,
        root_quat=quat_mul(q0_rot, dq_rot),
        q=s0[:, 7:36] + torch.randn(B, 29, device=DEVICE) * 0.05,
        root_lin_vel=s0[:, 36:39] + torch.randn(B, 3, device=DEVICE) * 0.2,
        root_ang_vel=s0[:, 39:42] + torch.randn(B, 3, device=DEVICE) * 0.3,
        qd=s0[:, 42:71] + torch.randn(B, 29, device=DEVICE) * 0.4,
        obj_pos=s0[:, 71:74] + torch.randn(B, 3, device=DEVICE) * 0.03,
        obj_quat=quat_mul(oq0_rot, doq_rot),
        obj_lin_vel=s0[:, 78:81] + torch.randn(B, 3, device=DEVICE) * 0.2,
        obj_ang_vel=s0[:, 81:84] + torch.randn(B, 3, device=DEVICE) * 0.3,
    )

    # 1) Exact inverse identity: apply_delta(s0, compute_state_delta(s0, s1)) == s1
    res_true = SugarHOITask.compute_state_delta(s0, s1, dt=0.02)
    s1_rec = SugarHOITask.apply_delta(s0, res_true, dt=0.02)
    inv_err = float((s1_rec - s1).abs().max().item())
    assert inv_err < 2e-6, f"Semi-implicit Euler round-trip error too large: {inv_err}"

    # 2) Zero-initialized JointWorldModel predicts exact 1st-order constant-velocity kinematics
    wm_zero = JointWorldModel(hidden_dims=(128, 128)).to(DEVICE)
    act_rand = torch.randn(B, 29, device=DEVICE)
    xi_def = torch.ones(B, XI_DIM, device=DEVICE)
    s_pred0, _ = wm_zero.step(task, s0, act_rand, xi_def)
    assert float((s_pred0[:, 0:3] - (s0[:, 0:3] + 0.02 * s0[:, 36:39])).abs().max().item()) < 1e-6
    assert float((s_pred0[:, 7:36] - (s0[:, 7:36] + 0.02 * s0[:, 42:71])).abs().max().item()) < 1e-6
    assert float((s_pred0[:, 71:74] - (s0[:, 71:74] + 0.02 * s0[:, 78:81])).abs().max().item()) < 1e-6

    # 3) SE(2) invariance of semi-implicit residuals & state errors
    psi = torch.randn(B, device=DEVICE) * math.pi
    q_yaw = torch.stack([torch.cos(0.5 * psi), torch.zeros_like(psi), torch.zeros_like(psi), torch.sin(0.5 * psi)], dim=-1)
    shift = torch.cat([torch.randn(B, 2, device=DEVICE) * 3.0, torch.zeros(B, 1, device=DEVICE)], dim=-1)

    def _se2(st: Tensor) -> Tensor:
        rp, rq, j, rv, rw, jd, op, oq, ov, ow = SugarHOITask.unpack_state(st)
        return SugarHOITask.pack_state(
            quat_apply(q_yaw, rp) + shift, quat_mul(q_yaw, rq), j,
            quat_apply(q_yaw, rv), quat_apply(q_yaw, rw), jd,
            quat_apply(q_yaw, op) + shift, quat_mul(q_yaw, oq),
            quat_apply(q_yaw, ov), quat_apply(q_yaw, ow),
        )

    res_se2 = SugarHOITask.compute_state_delta(_se2(s0), _se2(s1), dt=0.02)
    err_0 = SugarHOITask.compute_state_error(s1, s0)
    err_se2 = SugarHOITask.compute_state_error(_se2(s1), _se2(s0))
    assert float((res_true - res_se2).abs().max().item()) < 2e-5
    assert float((err_0 - err_se2).abs().max().item()) < 2e-5

    # 4) Masked NaN isolation in dimensionless state loss
    s_pred_nan = s1.clone().requires_grad_(True)
    s_corrupt = s_pred_nan.clone()
    s_bad = torch.cat([s_corrupt[:16], torch.full_like(s_corrupt[16:], float("nan"))], dim=0)
    mask_half = torch.cat([torch.ones(16, device=DEVICE), torch.zeros(16, device=DEVICE)], dim=0)
    nom_std = torch.full((DELTA_DIM,), 0.05, device=DEVICE)
    loss_m, _ = SugarHOITask.world_model_normalized_state_loss(s_bad, s0, nom_std, mask=mask_half)
    loss_m.backward()
    assert torch.isfinite(loss_m) and s_pred_nan.grad is not None and torch.isfinite(s_pred_nan.grad).all()
    print(f"[PASS] Test 22: Semi-implicit Euler round-trip (err={inv_err:.2e}), zero-init kinematics & masked NaN safety")


def test_23_pre_reset_terminal_capture_and_learned_term_head() -> None:
    """Verify terminal pre-reset state capture, survivorship-bias-free WM masks & learned `term_head`."""
    torch.manual_seed(2300)
    fk = FastTreeKinematics(device=DEVICE)
    task = SugarHOITask(fk, "CarryBox")
    mock_m = _MockMotionData(fk, device=DEVICE)
    ref_adapter = MotionReferenceAdapter(mock_m)

    # 1) Replay buffer retains crash step (`mask=1, terminated=1`) and masks post-reset steps (`mask=0`)
    N = 4
    rb = HOIReplayBuffer(capacity=16, num_envs=N, device=DEVICE)
    ref0 = ref_adapter.get_frame(torch.zeros(N, dtype=torch.long, device=DEVICE), torch.zeros(N, dtype=torch.long, device=DEVICE))
    s_ok = SugarHOITask.pack_state(
        ref0.body_pos_w[:, 0], ref0.body_quat_w[:, 0], ref0.joint_pos,
        ref0.body_lin_vel_w[:, 0], ref0.body_ang_vel_w[:, 0], ref0.joint_vel,
        ref0.obj_pos_w, ref0.obj_quat_w, ref0.obj_lin_vel_w, ref0.obj_ang_vel_w,
    )
    s_crash = s_ok.clone()
    s_crash[:, 2] -= 0.55   # Pelvis collapses by 55cm -> true pre-reset terminal crash state!
    s_crash[:, 73] -= 0.45  # Box drops by 45cm

    act0 = torch.zeros(N, 29, device=DEVICE)
    c0 = torch.ones(N, CONTACT_DIM, device=DEVICE)
    m_z = torch.zeros(N, dtype=torch.long, device=DEVICE)
    ep = torch.arange(N, dtype=torch.int64, device=DEVICE)

    for t in range(8):
        is_crash = t == 3
        term_flag = torch.full((N,), is_crash, dtype=torch.bool, device=DEVICE)
        rb.add(
            state=s_ok,
            action=act0,
            prev_action=act0,
            next_state=s_crash if is_crash else s_ok,
            contact=c0,
            motion_id=m_z,
            time_step=torch.full((N,), t, dtype=torch.long, device=DEVICE),
            ep_id=ep,
            terminated=term_flag,
            timeout=torch.zeros(N, dtype=torch.bool, device=DEVICE),
            pushed=torch.zeros(N, dtype=torch.bool, device=DEVICE),
        )
        if is_crash:
            ep = ep + 100  # Episode resets after t=3

    seq = rb.sample_wm_sequences(batch_size=512, seq_len=4)
    assert seq is not None
    assert float(seq.terminated.sum().item()) > 10.0, "Terminal crash steps were dropped (survivorship bias)!"
    # Wherever `terminated[:, j] == 1`, `mask[:, j]` MUST be 1 and `mask[:, j+1:]` MUST be 0!
    crash_rows, crash_cols = (seq.terminated > 0.5).nonzero(as_tuple=True)
    for r_i, c_i in zip(crash_rows.tolist(), crash_cols.tolist()):
        assert seq.mask[r_i, c_i].item() == 1.0
        assert float((seq.next_states[r_i, c_i] - s_crash[0]).abs().max().item()) < 1e-6
        if c_i + 1 < seq.mask.shape[1]:
            assert float(seq.mask[r_i, c_i + 1 :].max().item()) == 0.0

    # Imagination starts must exclude terminated steps
    img_starts = rb.sample_imagination_starts(batch_size=256, need_history=True)
    assert not (img_starts.time_steps == 3).any(), "Terminated step leaked into imagination start batch!"

    # 2) Train `JointWorldModel.term_head` on mixed safe vs crash states and verify discrimination
    wm = JointWorldModel(hidden_dims=(128, 128)).to(DEVICE)
    opt = torch.optim.AdamW(wm.parameters(), lr=3e-3)
    s_mix = torch.cat([s_ok, s_crash], dim=0)
    y_term = torch.cat([torch.zeros(N, device=DEVICE), torch.ones(N, device=DEVICE)], dim=0)
    ref_mix = ref_adapter.get_frame(torch.zeros(2 * N, dtype=torch.long, device=DEVICE), torch.zeros(2 * N, dtype=torch.long, device=DEVICE))
    assert (task.compute_hard_termination(s_mix, ref_mix) == (y_term > 0.5)).all()

    for _ in range(40):
        logits = wm.predict_termination_logit(task, s_mix, ref_mix)
        loss_t = nn.functional.binary_cross_entropy_with_logits(logits, y_term)
        opt.zero_grad()
        loss_t.backward()
        opt.step()

    with torch.no_grad():
        probs = torch.sigmoid(wm.predict_termination_logit(task, s_mix, ref_mix))
    p_safe = float(probs[:N].mean().item())
    p_crash = float(probs[N:].mean().item())
    assert p_safe < 0.15 and p_crash > 0.85, f"term_head failed to separate safe ({p_safe:.3f}) vs crash ({p_crash:.3f})"
    print(f"[PASS] Test 23: Pre-reset terminal capture, survivorship-free mask & learned term_head (p_safe={p_safe:.3f}, p_crash={p_crash:.3f})")


def test_24_paper_scale_enc_dec_on_manifold_critic_and_wm_warmstart() -> None:
    """Verify paper-scale (2048..256) dual-stream defaults, microbatch BPTT, on-manifold Critic & WM warm-start."""
    from sugar_rl.supermimic.networks import EncDecSuperMimicPolicy

    torch.manual_seed(2400)
    default_cfg = SuperMimicTrainCfg()
    assert default_cfg.wm_hidden_dims == (1024, 1024, 1024)
    assert default_cfg.policy_arch == "enc_dec"
    assert default_cfg.actor_hidden_dims == (2048, 1024, 512, 256)
    assert default_cfg.actor_latent_dim == 32
    assert default_cfg.use_ref_residual is False and default_cfg.legs_use_residual is False
    assert default_cfg.bc_min_coef == 0.0 and default_cfg.bptt_grad_decay == 1.0
    assert default_cfg.on_manifold_critic is True and default_cfg.init_wm_from_teacher is True

    # Run 1 real paper-scale iteration with `imag_microbatches=2` + Stage 1 -> Stage 3 WM warm-start
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        b_ref = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        cfg_paper_s1 = SuperMimicTrainCfg(
            steps_per_env=6,
            replay_capacity=24,
            wm_seq_len=4,
            wm_updates_per_iter=1,
            wm_batch_size=8,
            wm_warmup_iters=0,
            imagination_horizon=4,
            imag_microbatches=2,
            policy_updates_per_iter=1,
            policy_batch_size=8,
            save_interval=1,
            enable_tensorboard=False,
        )
        t_s1 = SuperMimicTrainer(b_ref, tmp / "paper_s1", cfg_paper_s1)
        assert isinstance(t_s1._raw_policy, EncDecSuperMimicPolicy)
        assert t_s1._raw_policy.goal_dim == 656 and t_s1._raw_policy.state_dim == 234
        s1_ckpt = t_s1.learn(max_iterations=1)

        b_trk = _SyntheticSugarBridge(stage="tracker", num_envs=8, device=DEVICE)
        cfg_paper_s3 = SuperMimicTrainCfg(
            steps_per_env=6,
            replay_capacity=24,
            wm_seq_len=4,
            wm_updates_per_iter=1,
            wm_batch_size=8,
            wm_warmup_iters=0,
            imagination_horizon=4,
            imag_microbatches=2,
            policy_updates_per_iter=1,
            policy_batch_size=8,
            bc_anneal_iters=10,
            save_interval=1,
            enable_tensorboard=False,
        )
        t_s3 = SuperMimicTrainer(b_trk, tmp / "paper_s3", cfg_paper_s3, teacher_ckpt=s1_ckpt)
        assert isinstance(t_s3._raw_policy, EncDecSuperMimicPolicy)
        assert t_s3._raw_policy.goal_dim == 36 and t_s3._raw_policy.state_dim == 474
        assert t_s3.wm_warm_started_from_teacher, "Stage 3 failed to warm-start JointWorldModel from Stage 1 Teacher!"
        assert t_s3.current_bc_coef(iteration=15) == 0.0, "BC coefficient did not anneal completely to 0.0!"
        s3_ckpt = t_s3.learn(max_iterations=1)

        loaded_v3 = load_supermimic_policy(s3_ckpt, device=DEVICE)
        assert isinstance(loaded_v3, EncDecSuperMimicPolicy)
        z_lat = loaded_v3.encode_goal(b_trk.current_obs_dict["policy"])
        assert z_lat.shape == (8, 32) and float(z_lat.abs().max().item()) <= 1.0

    print("[PASS] Test 24: Paper-scale (2048..256 + 32D) dual-stream Actor, microbatch BPTT, on-manifold Critic & WM warm-start")


def test_25_legacy_v2_compat_onnx_export_and_six_stage_metrics() -> None:
    """Verify 100% backward compatibility with frozen v2 MLP checkpoints, ONNX export & 6-stage CarryStageTracker."""
    from scripts.sim2sim.carry_stage_metrics import CarryStageTracker, summarize_stage_failures
    from scripts.sim2sim.export_policy_onnx import export_supermimic_onnx
    from sugar_rl.supermimic.networks import EncDecSuperMimicPolicy

    torch.manual_seed(2500)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # 1) Legacy v2 MLP checkpoint -> load_supermimic_policy & ONNX export (< 1e-5 parity)
        v2_pol = SuperMimicPolicy(obs_dim=TRACKER_OBS_DIM, hidden_dims=(128, 64), legs_use_residual=True)
        v2_ckpt = tmp / "legacy_v2_tracker.pt"
        torch.save(
            {
                "format": "supermimic_sugar_v2",
                "obs_dim": TRACKER_OBS_DIM,
                "action_dim": 29,
                "hidden_dims": (128, 64),
                "use_ref_residual": True,
                "legs_use_residual": True,
                "policy_state_dict": v2_pol.state_dict(),
            },
            v2_ckpt,
        )
        loaded_v2 = load_supermimic_policy(v2_ckpt, device="cpu")
        assert isinstance(loaded_v2, SuperMimicPolicy) and loaded_v2.legs_use_residual is True
        rep_v2 = export_supermimic_onnx(v2_ckpt, tmp / "v2.onnx")
        assert rep_v2["policy_arch"] == "mlp" and rep_v2["pytorch_wrapper_max_err"] < 1e-5

        # 2) New v3 Dual-Stream checkpoint -> ONNX export (< 1e-5 parity)
        v3_pol = EncDecSuperMimicPolicy(
            obs_dim=TRACKER_OBS_DIM, enc_hidden_dims=(256, 128), dec_hidden_dims=(256, 128)
        )
        v3_ckpt = tmp / "new_v3_tracker.pt"
        torch.save(
            {
                "format": "supermimic_sugar_v3",
                "policy_arch": "enc_dec",
                "obs_dim": TRACKER_OBS_DIM,
                "action_dim": 29,
                "goal_dim": 36,
                "latent_dim": 32,
                "enc_hidden_dims": (256, 128),
                "dec_hidden_dims": (256, 128),
                "use_ref_residual": False,
                "legs_use_residual": False,
                "policy_state_dict": v3_pol.state_dict(),
            },
            v3_ckpt,
        )
        rep_v3 = export_supermimic_onnx(v3_ckpt, tmp / "v3.onnx")
        assert rep_v3["policy_arch"] == "enc_dec" and rep_v3["pytorch_wrapper_max_err"] < 1e-5

        # Also verify frozen release `tracker_stand_v2.pt` if present locally
        frozen_trk = REPO_ROOT / "sim2real" / "releases" / "sim2real_v1_rubber_hand" / "tracker_stand_v2.pt"
        if frozen_trk.is_file():
            pol_frz = load_supermimic_policy(frozen_trk, device="cpu")
            assert isinstance(pol_frz, SuperMimicPolicy)
            out_frz = pol_frz.act_inference(torch.zeros(2, TRACKER_OBS_DIM))
            assert out_frz.shape == (2, 29) and torch.isfinite(out_frz).all()

    # 3) Six-stage `CarryStageTracker` causal classification
    # Case A: Never grasped
    t_grasp = CarryStageTracker(rest_obj_z=0.17, goal_xy=(1.5, 0.0))
    t_grasp.update(pelvis_z=0.75, obj_pos=(0.4, 0.0, 0.17), hand_contact=False)
    r_a = t_grasp.finalize()
    assert r_a["first_failed_stage"] == "grasp"

    # Case B: Grasped & lifted, dropped mid-carry
    t_carry = CarryStageTracker(rest_obj_z=0.17, goal_xy=(1.5, 0.0))
    t_carry.update(pelvis_z=0.75, obj_pos=(0.4, 0.0, 0.35), hand_contact=True)
    t_carry.update(pelvis_z=0.75, obj_pos=(0.7, 0.0, 0.18), hand_contact=False)
    r_b = t_carry.finalize()
    assert r_b["first_failed_stage"] == "carry"

    # Case C: Clean carry, placement & quiet release -> 'none'
    t_ok = CarryStageTracker(rest_obj_z=0.17, goal_xy=(1.5, 0.0), goal_z=0.17)
    t_ok.update(pelvis_z=0.75, obj_pos=(0.4, 0.0, 0.38), hand_contact=True)
    t_ok.update(pelvis_z=0.75, obj_pos=(1.46, 0.02, 0.175), obj_quat_wxyz=(1.0, 0.0, 0.0, 0.0), obj_lin_vel=(0.02, 0.0, 0.0))
    r_c = t_ok.finalize()
    assert r_c["first_failed_stage"] == "none"

    agg = summarize_stage_failures([r_a, r_b, r_c])
    assert agg["first_failed_stage_counts"]["none"] == 1 and agg["first_failed_stage_counts"]["carry"] == 1
    print("[PASS] Test 25: Legacy v2 MLP compatibility, v2/v3 ONNX export parity & 6-stage CarryStageTracker verified")


def test_26_partymimic_recipe_and_v4_review_fixes() -> None:
    """Verify PartyMimic upgrades (0.625 drift, 1024x3 WM+prev_act, MuonAdamW, Policy EMA, spike guards, batched BPTT)
    and all v4 review fixes (RunningMeanStd NaN filter, detached term_head dynamics grad, hybrid OOD termination).
    """
    from sugar_rl.supermimic.hoi_task import SUBSTEP_DRIFT_W
    from sugar_rl.supermimic.networks import EncDecSuperMimicPolicy, RunningMeanStd
    from sugar_rl.supermimic.trainer import MuonAdamW

    torch.manual_seed(2600)

    # 1) 4-substep trapezoidal drift weight 0.625 (`0.375*v_0 + 0.625*v_1`) verification
    assert abs(SUBSTEP_DRIFT_W - 0.625) < 1e-9
    s0 = torch.zeros(2, SDIM, device=DEVICE)
    s0[:, 3] = 1.0   # identity robot quat w=1
    s0[:, 74] = 1.0  # identity obj quat w=1
    s0[:, 36] = 1.0  # v0_x = 1.0 m/s
    s0[:, 42] = 2.0  # qd0_0 = 2.0 rad/s
    delta = torch.zeros(2, DELTA_DIM, device=DEVICE)
    delta[:, 35] = 0.8  # dv_x = +0.8 -> v1_x = 1.8 m/s => drift = 0.375*1.0 + 0.625*1.8 = 1.5 m/s
    delta[:, 41] = 1.6  # dqd_0 = +1.6 -> qd1_0 = 3.6 rad/s => drift = 0.375*2.0 + 0.625*3.6 = 3.0 rad/s
    s1 = SugarHOITask.apply_delta(s0, delta, dt=0.02)
    assert abs(float(s1[0, 0].item()) - 0.02 * 1.5) < 1e-6, f"Expected 0.625 drift dx=0.03, got {s1[0, 0].item()}"
    assert abs(float(s1[0, 7].item()) - 0.02 * 3.0) < 1e-6, f"Expected 0.625 drift dq=0.06, got {s1[0, 7].item()}"
    delta_back = SugarHOITask.compute_state_delta(s0, s1, dt=0.02)
    assert float((delta_back - delta).abs().max().item()) < 1e-6

    # 2) Review P1-4: RunningMeanStd NaN/Inf row rejection & forward sanitization
    rms = RunningMeanStd(8).to(DEVICE)
    clean_x = torch.randn(12, 8, device=DEVICE) * 2.0 + 1.5
    dirty_x = clean_x.clone()
    dirty_x[3, 2] = float("nan")
    dirty_x[9, 5] = float("inf")
    rms.update(dirty_x)
    assert torch.isfinite(rms.mean).all() and torch.isfinite(rms.var).all()
    out_dirty = rms(dirty_x)
    assert torch.isfinite(out_dirty).all(), "RunningMeanStd.forward leaked NaN/Inf!"

    # 3) Review P1-1 & P1-3 + PartyMimic MuonAdamW, Policy EMA (0.995), prev_act WM & Loss Spike Guards
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        b_trk = _SyntheticSugarBridge(stage="tracker", num_envs=8, device=DEVICE)
        cfg = SuperMimicTrainCfg(
            steps_per_env=6,
            replay_capacity=24,
            wm_hidden_dims=(128, 128, 128),
            actor_hidden_dims=(128, 128, 64),
            wm_seq_len=4,
            wm_updates_per_iter=2,
            wm_batch_size=8,
            wm_warmup_iters=0,
            imagination_horizon=5,
            policy_updates_per_iter=2,
            policy_batch_size=8,
            optimizer="muon",
            policy_ema_decay=0.90,
            term_mode="hybrid",
            wm_loss_guard=3.0,
            critic_loss_guard=3.0,
            delay_warmup_iters=10,
            action_delay_prob=0.40,
            action_delay2_prob=0.40,
            enable_tensorboard=False,
        )
        tr = SuperMimicTrainer(b_trk, tmp / "pm_trk", cfg)
        assert isinstance(tr.policy_opt, MuonAdamW) and isinstance(tr.wm_opt, MuonAdamW)
        assert tr.ema_policy is not None
        assert tr._raw_world_model.include_prev_action is True
        # Delay ramp check (P1-5): 0 at iter 0, half at iter 5, full at iter 10
        assert tr.current_delay_probs(0) == (0.0, 0.0)
        p1_mid, p2_mid = tr.current_delay_probs(5)
        assert abs(p1_mid - 0.20) < 1e-6 and abs(p2_mid - 0.20) < 1e-6
        assert tr.current_delay_probs(12) == (0.40, 0.40)

        c_obs, c_ret, _ = tr.collect_rollout(iteration=1, max_iterations=20)

        # P1-1 check: `term_head` BCE gradient inside `_wm_window_loss_core` MUST NOT leak into `delta_head`!
        batch_wm = tr.replay.sample_wm_sequences(8, seq_len=4)
        assert batch_wm is not None and batch_wm.prev_actions is not None
        rc_f = tr.bridge.motion_ref.get_frame(batch_wm.motion_ids.reshape(-1), batch_wm.time_steps.reshape(-1))
        B_w, k_w = batch_wm.actions.shape[0], batch_wm.actions.shape[1]
        # Construct constant-state zero-velocity trajectory so zero-init `delta_head` has exact 0 state MSE & 0 state grad
        s_const = batch_wm.s_init.clone()
        s_const[:, 36:71] = 0.0
        s_const[:, 78:84] = 0.0
        next_const = s_const.unsqueeze(1).expand(B_w, k_w, SDIM).clone()
        old_cw = tr.cfg.wm_contact_loss_weight
        tr.cfg.wm_contact_loss_weight = 0.0
        tr.wm_opt.zero_grad(set_to_none=True)
        tot_l, _, _, _, _, _, _ = tr._wm_window_loss_core(
            s_const,
            batch_wm.actions,
            next_const,
            batch_wm.contacts,
            batch_wm.xi,
            batch_wm.mask,
            torch.ones_like(batch_wm.terminated),
            rc_f.joint_pos.unflatten(0, (B_w, k_w)),
            rc_f.joint_vel.unflatten(0, (B_w, k_w)),
            rc_f.body_pos_w.unflatten(0, (B_w, k_w)),
            rc_f.body_quat_w.unflatten(0, (B_w, k_w)),
            None,
            rc_f.body_lin_vel_w.unflatten(0, (B_w, k_w)),
            rc_f.body_ang_vel_w.unflatten(0, (B_w, k_w)),
            rc_f.obj_pos_w.unflatten(0, (B_w, k_w)),
            rc_f.obj_quat_w.unflatten(0, (B_w, k_w)),
            None,
            rc_f.obj_lin_vel_w.unflatten(0, (B_w, k_w)),
            rc_f.obj_ang_vel_w.unflatten(0, (B_w, k_w)),
            rc_f.contact_label.unflatten(0, (B_w, k_w)),
            None,
            batch_wm.prev_actions,
        )
        tr.cfg.wm_contact_loss_weight = old_cw
        tot_l.backward()
        assert any(p.grad is not None and p.grad.abs().max().item() > 0.0 for p in tr._raw_world_model.term_head.parameters())
        assert all(
            p.grad is None or p.grad.abs().max().item() == 0.0
            for p in tr._raw_world_model.delta_head.parameters()
        ), "term_head BCE leaked nonzero gradient into physical dynamics delta_head!"
        tr.wm_opt.zero_grad(set_to_none=True)

        # Verify WM & Policy updates + EMA tracking + Checkpoint live/EMA split
        tr.update_world_model()
        pol_m = tr.update_policy(iteration=2)
        assert math.isfinite(pol_m["policy/imagined_return"])
        live_vec = torch.cat([p.detach().reshape(-1) for p in tr._raw_policy.parameters()])
        ema_vec = torch.cat([p.detach().reshape(-1) for p in tr.ema_policy.parameters()])
        diff_le = float((live_vec - ema_vec).abs().max().item())
        assert diff_le > 0.0, "EMA policy should smoothly lag live policy after updates!"

        ckpt_p = tmp / "ema_ckpt.pt"
        tr.save_checkpoint(ckpt_p, iteration=2)
        dep_pol = load_supermimic_policy(ckpt_p, device=DEVICE)
        dep_vec = torch.cat([p.detach().reshape(-1) for p in dep_pol.parameters()])
        assert float((dep_vec - ema_vec).abs().max().item()) < 1e-6, "Exported policy_state_dict must be EMA weights!"

        tr2 = SuperMimicTrainer(b_trk, tmp / "pm_trk2", cfg)
        tr2.load_checkpoint(ckpt_p)
        live_vec2 = torch.cat([p.detach().reshape(-1) for p in tr2._raw_policy.parameters()])
        ema_vec2 = torch.cat([p.detach().reshape(-1) for p in tr2.ema_policy.parameters()])
        assert float((live_vec2 - live_vec).abs().max().item()) < 1e-6
        assert float((ema_vec2 - ema_vec).abs().max().item()) < 1e-6

        # Verify loss spike guards skip outlier steps without mutating weights
        tr._critic_loss_ema = 0.05
        tr._critic_guard_steps = 25
        c_before = [p.detach().clone() for p in tr._raw_critic.parameters()]
        skipped = not tr._step_critic_with_guard(torch.tensor(10.0, device=DEVICE, requires_grad=True))
        assert skipped, "Critic loss spike guard failed to skip 200x spike!"
        assert all(float((p.detach() - cb).abs().max().item()) == 0.0 for p, cb in zip(tr._raw_critic.parameters(), c_before))

        # P1-3 check: `hybrid` termination envelope catches OOD crash even if `term_head` underestimates `p_term`
        with torch.no_grad():
            tr._raw_world_model.term_head[-1].weight.zero_()
            tr._raw_world_model.term_head[-1].bias.fill_(-12.0)  # Force learned p_term ~ 6e-6
        s_ood = b_trk.get_joint_state()
        s_ood[:, 2] -= 0.80  # Massive 80cm pelvis collapse (>> 0.30m threshold)
        fk_ood = tr.task.run_fk(s_ood, with_quat=False, with_anchor_quat=False)
        m0, t0 = b_trk.get_motion_cursor()
        r0 = b_trk.motion_ref.get_frame(m0, t0)
        _, pt_hyb, _ = tr._batch_reward_and_term_core(
            s_ood, s_ood, b_trk.get_last_action(), b_trk.get_last_action(),
            torch.zeros(8, CONTACT_DIM, device=DEVICE),
            fk_ood.tracked_pos_w, fk_ood.tracked_rotmat_w, fk_ood.tracked_lin_vel_w, fk_ood.tracked_ang_vel_w,
            fk_ood.contact_pos_w, fk_ood.contact_lin_vel_w, fk_ood.root_rotmat_w,
            torch.zeros(8, 2, device=DEVICE), torch.ones(8, 2, device=DEVICE), t0, b_trk.extract_xi(),
            r0.joint_pos, r0.joint_vel, r0.body_pos_w, r0.body_quat_w, r0.body_rotmat_w,
            r0.body_lin_vel_w, r0.body_ang_vel_w, r0.obj_pos_w, r0.obj_quat_w, r0.obj_rotmat_w,
            r0.obj_lin_vel_w, r0.obj_ang_vel_w, r0.contact_label, r0.o2b_pos_ref, r0.o2b_rotmat_ref, r0.anc_pg_z_ref,
        )
        assert float(pt_hyb.min().item()) > 0.99, f"Hybrid OOD termination envelope failed: min p_term={pt_hyb.min().item()}"

    print("[PASS] Test 26: PartyMimic recipe (0.625 drift, 1024x3 WM+prev_act, Muon, EMA, guards, batched BPTT) & v4 review fixes")


def test_27_async_actor_learner_pipeline() -> None:
    """Verify `--pipeline` 2-GPU async Actor-Learner double-buffering:
    1) Ring replay incremental slice sync across multiple wrap-arounds + MotionReferenceAdapter.clone_to isolation;
    2) Missing 2nd GPU guard when `learner_device=None` on single-GPU host;
    3) True cross-device (`Actor=DEVICE || Learner=cpu`) & CUDA-stream (`Actor=DEVICE || Learner=DEVICE`)
       concurrent Stage 1 -> Stage 3 training, periodic barrier drain, checkpoint resume & mirror parity.
    """
    torch.manual_seed(2700)
    fk = FastTreeKinematics(device=DEVICE)
    mock_m = _MockMotionData(fk, device=DEVICE)
    ref_src = MotionReferenceAdapter(mock_m)
    ref_cpu = ref_src.clone_to("cpu")
    m_i = torch.tensor([0, 1], dtype=torch.long)
    t_i = torch.tensor([2, 5], dtype=torch.long)
    sl_src = ref_src.get_imagination_slice(m_i.to(DEVICE), t_i.to(DEVICE), horizon=4, need_ref_cur=True)
    sl_cpu = ref_cpu.get_imagination_slice(m_i, t_i, horizon=4, need_ref_cur=True)
    assert sl_cpu.fut_joint_pos.device.type == "cpu"
    assert sl_cpu.fut_joint_pos.data_ptr() != sl_src.fut_joint_pos.data_ptr()
    assert float((sl_cpu.fut_joint_pos - sl_src.fut_joint_pos.cpu()).abs().max().item()) == 0.0

    # 1) Incremental ring-buffer slice sync across multiple wrap-arounds (capacity=16, total=37 steps)
    N = 4
    rb_src = HOIReplayBuffer(capacity=16, num_envs=N, device=DEVICE)
    rb_dst = HOIReplayBuffer(capacity=16, num_envs=N, device="cpu")
    ep_cur = torch.arange(N, dtype=torch.int64, device=DEVICE)
    step_ctr = 0
    for chunk in (6, 10, 12, 9):
        for _ in range(chunk):
            s_a = torch.randn(N, SDIM, device=DEVICE)
            s_b = torch.randn(N, SDIM, device=DEVICE)
            act = torch.randn(N, 29, device=DEVICE)
            pact = torch.randn(N, 29, device=DEVICE)
            con = (torch.rand(N, CONTACT_DIM, device=DEVICE) > 0.5).float()
            mid = torch.randint(0, 2, (N,), device=DEVICE)
            ts = torch.full((N,), step_ctr, dtype=torch.long, device=DEVICE)
            term = (torch.rand(N, device=DEVICE) < 0.2)
            rb_src.add(
                state=s_a,
                action=act,
                prev_action=pact,
                next_state=s_b,
                contact=con,
                motion_id=mid,
                time_step=ts,
                ep_id=ep_cur,
                terminated=term,
                timeout=torch.zeros(N, dtype=torch.bool, device=DEVICE),
                pushed=torch.zeros(N, dtype=torch.bool, device=DEVICE),
            )
            ep_cur = torch.where(term, ep_cur + 100, ep_cur)
            step_ctr += 1
        rb_dst.import_recent_slice(rb_src.export_recent_slice(chunk))
        assert rb_dst.ptr == rb_src.ptr and rb_dst.size == rb_src.size
        for attr in HOIReplayBuffer._RING_TENSOR_ATTRS:
            t_s = getattr(rb_src, attr).cpu()
            t_d = getattr(rb_dst, attr)
            assert torch.equal(t_s, t_d), f"Replay slice wrap-around mismatch on '{attr}'"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # 2) On <2 GPU host, `pipeline=True, learner_device=None` must raise a clear RuntimeError
        if torch.cuda.device_count() < 2:
            b_guard = _SyntheticSugarBridge(stage="refiner", num_envs=4, device=DEVICE)
            cfg_guard = SuperMimicTrainCfg(pipeline=True, learner_device=None, enable_tensorboard=False)
            raised = False
            try:
                SuperMimicTrainer(b_guard, tmp / "guard_err", cfg_guard)
            except RuntimeError as exc:
                raised = "--pipeline" in str(exc) or "CUDA" in str(exc)
            assert raised, "Expected RuntimeError when enabling --pipeline without a 2nd CUDA GPU!"

        # 3a) True cross-device pipeline (`Actor=DEVICE || Learner=cpu`) catches any stray tensor-device bug!
        b_ref_x = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        cfg_ref_x = SuperMimicTrainCfg(
            steps_per_env=6,
            replay_capacity=24,
            wm_hidden_dims=(128, 128),
            actor_hidden_dims=(128, 64),
            wm_seq_len=4,
            wm_updates_per_iter=2,
            wm_batch_size=8,
            wm_warmup_iters=1,
            imagination_horizon=5,
            imag_microbatches=2,
            policy_updates_per_iter=2,
            policy_batch_size=8,
            save_interval=2,
            pipeline=True,
            learner_device="cpu",
            enable_tensorboard=False,
        )
        tr_ref_x = SuperMimicTrainer(b_ref_x, tmp / "pipe_ref_xdev", cfg_ref_x)
        assert tr_ref_x.pipeline_active is True
        assert tr_ref_x._actor_live_policy is not tr_ref_x._raw_policy
        assert tr_ref_x._learner_world_model is not tr_ref_x._raw_world_model
        ref_ckpt_x = tr_ref_x.learn(max_iterations=4)
        assert ref_ckpt_x.is_file() and (tmp / "pipe_ref_xdev" / "model_2.pt").is_file()

        # Verify Actor <-> Learner mirrors match identically after final drain barrier
        for p_act, p_lrn in zip(tr_ref_x._actor_live_policy.parameters(), tr_ref_x._raw_policy.parameters()):
            assert float((p_act.detach().cpu() - p_lrn.detach().cpu()).abs().max().item()) < 1e-6
        for p_act_e, p_lrn_e in zip(tr_ref_x._actor_ema_policy.parameters(), tr_ref_x.ema_policy.parameters()):
            assert float((p_act_e.detach().cpu() - p_lrn_e.detach().cpu()).abs().max().item()) < 1e-6

        # 3b) Stage 3 Tracker async pipeline on `learner_device=str(DEVICE)` (dedicated CUDA stream + Teacher + resume)
        b_trk_p = _SyntheticSugarBridge(stage="tracker", num_envs=8, device=DEVICE)
        cfg_trk_p = SuperMimicTrainCfg(
            steps_per_env=6,
            replay_capacity=24,
            wm_hidden_dims=(128, 128),
            actor_hidden_dims=(128, 64),
            wm_seq_len=4,
            wm_updates_per_iter=2,
            wm_batch_size=8,
            wm_warmup_iters=1,
            imagination_horizon=5,
            policy_updates_per_iter=2,
            policy_batch_size=8,
            action_delay_prob=0.35,
            action_delay2_prob=0.35,
            stand_still_weight=0.48,
            flat_feet_weight=12.0,
            save_interval=2,
            pipeline=True,
            learner_device=str(DEVICE),
            enable_tensorboard=False,
        )
        tr_trk_p = SuperMimicTrainer(b_trk_p, tmp / "pipe_trk_cuda", cfg_trk_p, teacher_ckpt=ref_ckpt_x)
        trk_ckpt_p1 = tr_trk_p.learn(max_iterations=3)
        assert trk_ckpt_p1.is_file() and tr_trk_p.current_iter == 3

        # Resume in pipeline mode from checkpoint -> verify mirror sync & continue to iter 5
        tr_trk_res = SuperMimicTrainer(b_trk_p, tmp / "pipe_trk_cuda", cfg_trk_p, teacher_ckpt=ref_ckpt_x)
        res_it = tr_trk_res.auto_resume()
        assert res_it is not None and tr_trk_res.current_iter == 3
        for p_a, p_l in zip(tr_trk_res._actor_live_policy.parameters(), tr_trk_res._raw_policy.parameters()):
            assert float((p_a.detach() - p_l.detach()).abs().max().item()) < 1e-6
        for b_w_l, b_w_a in zip(tr_trk_res._learner_world_model.buffers(), tr_trk_res._raw_world_model.buffers()):
            assert torch.equal(b_w_l.detach(), b_w_a.detach())

        trk_ckpt_p2 = tr_trk_res.learn(max_iterations=5)
        assert trk_ckpt_p2.is_file() and tr_trk_res.current_iter == 5
        dep_trk = load_supermimic_policy(trk_ckpt_p2, device=DEVICE)
        act_out = dep_trk.act_inference(b_trk_p.current_obs_dict["policy"])
        assert act_out.shape == (8, 29) and torch.isfinite(act_out).all()

    print("[PASS] Test 27: 2-GPU async Actor-Learner pipeline (cross-device isolation, ring slice sync, CUDA stream & resume)")


def test_28_carrybox_unified_workflow_and_save_interval() -> None:
    """Verify CarryBoxUnified calibrated box_spec override, SDK->BFS guard, and periodic checkpoint intervals."""
    import ast
    import json
    import pathlib
    import pickle
    import tempfile
    import numpy as np
    from scripts.sim2sim.policy_runner import load_single_motion_clip
    from scripts.sim2sim.scene_builder import G1_ISAACLAB_BFS_JOINT_NAMES, build_mujoco_scene_xml
    from sugar_rl.supermimic.urdf_kinematics import G1_29DOF_SDK_JOINT_NAMES

    # 1. Verify `apply_dataset_box_spec` applies calibrated friction_combine_mode & object DR bounds
    obj_src = (REPO_ROOT / "source" / "sugar_rl" / "sugar_rl" / "assets" / "objects" / "objects.py").read_text(encoding="utf-8")
    mod_ast = ast.parse(obj_src)
    fn_node = next(n for n in mod_ast.body if isinstance(n, ast.FunctionDef) and n.name == "apply_dataset_box_spec")
    fn_src = ast.get_source_segment(obj_src, fn_node)
    assert fn_src is not None

    class _Node:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

        def replace(self, **kw):
            d = dict(self.__dict__)
            d.update(kw)
            return _Node(**d)

    ns = {
        "RigidObjectCfg": type("RigidObjectCfg", (_Node,), {"InitialStateCfg": _Node}),
        "UsdFileCfg": _Node,
        "sim_utils": _Node(RigidBodyPropertiesCfg=_Node, MassPropertiesCfg=_Node),
    }
    exec(fn_src, ns)
    fn_apply = ns["apply_dataset_box_spec"]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        ds = tmp / "CarryBoxUnified"
        ds.mkdir(parents=True)
        (ds / "obj_aligned.usda").write_text("#usda 1.0\n", encoding="utf-8")
        (ds / "box_spec.json").write_text(
            json.dumps(
                {
                    "dataset": "carrybox_unified_v1",
                    "usd_file": "obj_aligned.usda",
                    "mass_kg": 0.75,
                    "friction_combine_mode": "average",
                    "obj_static_friction_range": [0.6, 1.2],
                    "obj_dynamic_friction_range": [0.5, 1.1],
                    "obj_restitution_range": [0.0, 0.2],
                    "obj_mass_scale_range": [0.7, 1.3],
                }
            ),
            encoding="utf-8",
        )
        t_mat = _Node(friction_combine_mode="multiply", static_friction=1.0, dynamic_friction=1.0)
        stub_cfg = _Node(
            scene=_Node(obj=_Node(prim_path="{ENV_REGEX_NS}/Obj"), terrain=_Node(physics_material=t_mat)),
            sim=_Node(physics_material=t_mat),
            events=_Node(
                obj_physics_material=_Node(params={"static_friction_range": (0.2, 0.8), "dynamic_friction_range": (0.2, 0.8), "restitution_range": (0.0, 0.5)}),
                obj_mass=_Node(params={"mass_distribution_params": (0.5, 2.0)}),
            ),
        )
        assert fn_apply(stub_cfg, str(ds)) is True
        assert abs(stub_cfg.scene.obj.spawn.mass_props.mass - 0.75) < 1e-6
        assert stub_cfg.scene.terrain.physics_material.friction_combine_mode == "average"
        assert stub_cfg.sim.physics_material.friction_combine_mode == "average"
        assert stub_cfg.events.obj_physics_material.params["static_friction_range"] == (0.6, 1.2)
        assert stub_cfg.events.obj_mass.params["mass_distribution_params"] == (0.7, 1.3)

        # 2. Verify SDK -> BFS automatic guard in `load_single_motion_clip` vs explicit `joint_order='bfs'`
        q_sdk = np.arange(29, dtype=np.float32)[None, :].repeat(6, axis=0) * 0.01
        sdk_map = {n: i for i, n in enumerate(G1_29DOF_SDK_JOINT_NAMES)}
        q_bfs_expected = q_sdk[:, [sdk_map[n] for n in G1_ISAACLAB_BFS_JOINT_NAMES]]

        for sub_name, j_arr, j_ord in (("data_000", q_sdk, "sdk"), ("data_001", q_bfs_expected, "bfs")):
            cdir = ds / sub_name
            cdir.mkdir(parents=True)
            (cdir / "clip_meta.json").write_text("{}", encoding="utf-8")
            np.savez(
                cdir / "robot_50hz.npz",
                joint_order=np.asarray(j_ord),
                joint_pos=j_arr,
                joint_vel=j_arr * 2.0,
                body_pos_w=np.zeros((6, 35, 3), dtype=np.float32),
                body_quat_w=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (6, 35, 1)),
                body_lin_vel_w=np.zeros((6, 35, 3), dtype=np.float32),
                body_ang_vel_w=np.zeros((6, 35, 3), dtype=np.float32),
            )
            with open(cdir / "obj_motion_global_50hz.pkl", "wb") as f:
                pickle.dump(
                    {
                        "obj_trans": np.zeros((6, 3), dtype=np.float32),
                        "obj_rot": np.repeat(np.eye(3, dtype=np.float32)[None, ...], 6, axis=0),
                        "obj_lin_vel": np.zeros((6, 3), dtype=np.float32),
                        "obj_ang_vel": np.zeros((6, 3), dtype=np.float32),
                    },
                    f,
                )
            np.save(cdir / "contact_labels_50hz.npy", np.ones((6,), dtype=bool))

        clip_from_sdk = load_single_motion_clip(ds, motion_index=0, device="cpu")
        clip_from_bfs = load_single_motion_clip(ds, motion_index=1, device="cpu")
        assert torch.allclose(clip_from_sdk.joint_pos_bfs, torch.from_numpy(q_bfs_expected))
        assert torch.allclose(clip_from_bfs.joint_pos_bfs, torch.from_numpy(q_bfs_expected))

        # 3. Verify 2-GPU pipeline periodic checkpoint saving (`save_interval=2` over `max_iterations=7` -> 2, 4, 6 + latest)
        b_p = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        cfg_p = SuperMimicTrainCfg(
            steps_per_env=6,
            replay_capacity=24,
            wm_hidden_dims=(64, 64),
            actor_hidden_dims=(64, 64),
            wm_seq_len=4,
            wm_updates_per_iter=1,
            wm_batch_size=8,
            wm_warmup_iters=1,
            imagination_horizon=4,
            policy_updates_per_iter=1,
            policy_batch_size=8,
            save_interval=2,
            pipeline=True,
            learner_device="cpu",
            enable_tensorboard=False,
        )
        ckpt_dir = tmp / "pipe_interval_test"
        tr_p = SuperMimicTrainer(b_p, ckpt_dir, cfg_p)
        final_p = tr_p.learn(max_iterations=7)
        for expected_it in (2, 4, 6):
            assert (ckpt_dir / f"model_{expected_it}.pt").is_file(), f"Missing periodic checkpoint model_{expected_it}.pt"
        assert final_p == ckpt_dir / "model_6.pt" and (ckpt_dir / "model_latest.pt").is_file()

    # 4. If imported `data/CarryBoxUnified` is present locally, verify its converted assets & MuJoCo scene compilation
    local_unified = REPO_ROOT / "data" / "CarryBoxUnified"
    if local_unified.is_dir() and (local_unified / "box_spec.json").is_file():
        for req_f in ("obj_aligned.obj", "obj_aligned.usda", "data_000/robot_50hz.npz"):
            assert (local_unified / req_f).is_file(), f"Missing {req_f} in data/CarryBoxUnified"
        c0 = load_single_motion_clip(local_unified, motion_index=0, device="cpu")
        assert c0.joint_pos_bfs.shape[1] == 29
        with tempfile.TemporaryDirectory() as xml_tmp:
            xml_p, sp_u, _ = build_mujoco_scene_xml(
                "CarryBox",
                descriptions_dir=REPO_ROOT / "descriptions",
                output_xml_path=pathlib.Path(xml_tmp) / "u.xml",
                motion_folder=local_unified,
            )
            assert xml_p.is_file() and abs(sp_u.object_mass - 0.75) < 1e-5
            assert np.allclose(sp_u.default_half_extents, (0.17, 0.15, 0.14), atol=1e-3)

    print("[PASS] Test 28: CarryBoxUnified calibrated box_spec, SDK->BFS guard & periodic pipeline checkpointing")


def test_29_crash_guards_and_upright_completion_gates() -> None:
    """Verify the 3 post-iter-500 crash fixes + full-chain upright stand-up completion gates."""
    import importlib.util
    import pathlib
    import tempfile
    import numpy as np
    from scripts.sim2sim.carry_stage_metrics import CarryStageTracker

    # 1) Bug 1: Critic loss-guard EMA floor (0.15), deadlock escape (max 4 consec skips), & RMS lock during skips
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        bridge = _SyntheticSugarBridge(stage="refiner", num_envs=8, device=DEVICE)
        cfg = SuperMimicTrainCfg(
            steps_per_env=4,
            replay_capacity=16,
            wm_hidden_dims=(64, 64),
            actor_hidden_dims=(64, 64),
            critic_hidden_dims=(64, 64),
            wm_seq_len=4,
            wm_updates_per_iter=1,
            wm_batch_size=8,
            wm_warmup_iters=1,
            imagination_horizon=4,
            policy_updates_per_iter=1,
            policy_batch_size=8,
            critic_epochs=1,
            critic_minibatches=1,
            critic_loss_guard=5.0,
            enable_tensorboard=False,
        )
        tr = SuperMimicTrainer(bridge, tmp / "guard_test", cfg)

        # 1a. Low EMA (0.004) + moderate distribution shift (0.35 < 5 * 0.15 = 0.75) must NOT be falsely skipped
        tr._critic_loss_ema = 0.004
        tr._critic_guard_steps = 50
        tr._critic_consec_skips = 0
        obs_c = torch.randn(16, PRIVILEGED_OBS_DIM, device=DEVICE)
        preds = tr._raw_critic.forward_all(obs_c, update_rms=False)
        loss_moderate = ((preds * 0.0) + 0.35).mean() + 0.0 * preds.sum()
        assert tr._step_critic_with_guard(loss_moderate) is True
        assert tr._critic_consec_skips == 0

        # 1b. Persistent huge loss (5.0 > 5 * 0.15) skips up to 4 times then escapes deadlock on 5th call
        tr._critic_loss_ema = 0.004
        tr._critic_guard_steps = 50
        tr._critic_consec_skips = 0
        skip_results = []
        for _ in range(5):
            preds = tr._raw_critic.forward_all(obs_c, update_rms=False)
            loss_huge = ((preds * 0.0) + 5.0).mean() + 0.0 * preds.sum()
            skip_results.append(tr._step_critic_with_guard(loss_huge))
        assert skip_results == [False, False, False, False, True], f"Unexpected guard sequence: {skip_results}"
        assert tr._critic_consec_skips == 0

        # 1c. `_fit_critic_on_imagined_rollout` MUST NOT advance `obs_rms.count` when every minibatch is skipped
        tr._critic_loss_ema = 0.004
        tr._critic_guard_steps = 50
        tr._critic_consec_skips = 0
        count_before = float(tr._raw_critic.obs_rms.count.item())
        H_t, B_t = 4, 8
        crit_seq = torch.randn(H_t, B_t, PRIVILEGED_OBS_DIM, device=DEVICE)
        obs_tail = torch.randn(B_t, PRIVILEGED_OBS_DIM, device=DEVICE)
        # Huge reward drives smooth_l1_loss >> 5 * 0.15 so the single minibatch skips
        rew_seq = torch.full((H_t, B_t), 20.0, device=DEVICE)
        p_term_seq = torch.zeros((H_t, B_t), device=DEVICE)
        td_seq = torch.zeros((H_t, B_t), dtype=torch.bool, device=DEVICE)
        dv_seq = torch.zeros((H_t, B_t), device=DEVICE)
        tr._fit_critic_on_imagined_rollout(crit_seq, obs_tail, rew_seq, p_term_seq, td_seq, dv_seq)
        count_after = float(tr._raw_critic.obs_rms.count.item())
        assert count_after == count_before, f"obs_rms drifted during skipped critic update: {count_before} -> {count_after}"

        # 2) Bug 2: `traj_done` bootstrap uses `min` for Actor vs unbiased `mean` for Critic `done_v_seq`
        with torch.no_grad():
            for p in tr._raw_critic.heads[0].parameters():
                p.zero_()
            for p in tr._raw_critic.heads[1].parameters():
                p.zero_()
            # Force head 0 -> +1.0 and head 1 -> +5.0 (min=1.0, mean=3.0)
            tr._raw_critic.heads[0][-1].bias.fill_(1.0)
            tr._raw_critic.heads[1][-1].bias.fill_(5.0)
        v_heads = tr._raw_critic.forward_all(obs_c, update_rms=False)
        assert abs(float(v_heads.min(dim=0).values.mean().item()) - 1.0) < 1e-4
        assert abs(float(v_heads.mean(dim=0).mean().item()) - 3.0) < 1e-4

        # Inspect trainer source to guarantee all `traj_done` branches compute `v_done_critic = v_done_heads.mean(dim=0)`
        tr_src = (REPO_ROOT / "source" / "sugar_rl" / "sugar_rl" / "supermimic" / "trainer.py").read_text(encoding="utf-8")
        assert tr_src.count("v_done_critic = v_done_heads.mean(dim=0)") >= 2
        assert tr_src.count("done_v_seq[tau].copy_(v_done_critic.detach())") >= 2

    # 3) Bug 3: Replay frontier sampling must not crowd the last `H` frames after clips run to completion
    rb = HOIReplayBuffer(capacity=20, num_envs=8, device=DEVICE)
    s_dummy = torch.zeros((8, SDIM), device=DEVICE)
    a_dummy = torch.zeros((8, 29), device=DEVICE)
    c_dummy = torch.zeros((8, CONTACT_DIM), device=DEVICE)
    m_dummy = torch.zeros((8,), dtype=torch.long, device=DEVICE)
    ep_dummy = torch.arange(8, dtype=torch.long, device=DEVICE)
    motion_len = 100
    H_img = 32
    # Push 10 mid-trajectory steps (t=30..39) and 10 near-end residual steps (t=90..99)
    for k in range(10):
        rb.add(s_dummy, a_dummy, a_dummy, s_dummy, c_dummy, m_dummy, torch.full((8,), 30 + k, dtype=torch.long, device=DEVICE), ep_dummy)
    for k in range(10):
        rb.add(s_dummy, a_dummy, a_dummy, s_dummy, c_dummy, m_dummy, torch.full((8,), 90 + k, dtype=torch.long, device=DEVICE), ep_dummy)
    lens_t = torch.tensor([motion_len], dtype=torch.long, device=DEVICE)
    starts = rb.sample_imagination_starts(512, need_history=False, frontier_frac=0.4, motion_lengths=lens_t, horizon=H_img)
    near_end_frac = float((starts.time_steps >= (motion_len - H_img)).float().mean().item())
    # Half of buffer is near-end; frontier 40% should heavily prefer pre-(L-H) frames, so total near-end frac must stay < 0.40
    assert near_end_frac < 0.40, f"Frontier sampling still crowded near trajectory end: near_end_frac={near_end_frac:.3f}"

    # 4) Upright stand-up completion gates across process_refiner_rollout, process_tracker_rollout & CarryStageTracker
    def _load_script_mod(rel_path: str, mod_name: str):
        spec = importlib.util.spec_from_file_location(mod_name, str(REPO_ROOT / rel_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    mod_ref = _load_script_mod("scripts/sugar_rl/process_refiner_rollout.py", "_mod_proc_refiner_t29")
    mod_trk = _load_script_mod("scripts/sugar_rl/process_tracker_rollout.py", "_mod_proc_tracker_t29")

    T_sim = 20
    def _make_rollout_dict(*, end_pz: float = 0.74, end_pg_z: float = -0.99, end_vz: float = 0.0, hands_c: bool = False):
        rz = np.full((T_sim, 3), [0.0, 0.0, end_pz], dtype=np.float32)
        pg = np.full((T_sim, 3), [0.0, 0.0, end_pg_z], dtype=np.float32)
        rv = np.full((T_sim, 3), [0.0, 0.0, end_vz], dtype=np.float32)
        return {
            "rollout_start": np.int64(0),
            "rollout_end": np.int64(T_sim - 1),
            "original_max_timestep": np.int64(T_sim),
            "root_pos_w": rz,
            "project_gravity": pg,
            "root_lin_vel_w": rv,
            "obj_pos_w": np.full((T_sim, 3), [0.5, 0.0, 0.14], dtype=np.float32),
            "obj_quat_w": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T_sim, 1)),
            "obj_lin_vel_w": np.zeros((T_sim, 3), dtype=np.float32),
            "hands_contact_label": np.full((T_sim,), hands_c, dtype=bool),
        }

    ok_good, _ = mod_ref.check_refiner_upright_completion(_make_rollout_dict(), "CarryBox")
    ok_crouch, r_crouch = mod_ref.check_refiner_upright_completion(_make_rollout_dict(end_pz=0.45), "CarryBox")
    ok_tilt, r_tilt = mod_ref.check_refiner_upright_completion(_make_rollout_dict(end_pg_z=-0.75), "CarryBox")
    ok_fallv, r_fallv = mod_ref.check_refiner_upright_completion(_make_rollout_dict(end_vz=-0.55), "CarryBox")
    assert ok_good is True
    assert (not ok_crouch) and "not_upright" in r_crouch
    assert (not ok_tilt) and "tilted" in r_tilt
    assert (not ok_fallv) and "falling" in r_fallv

    ok_t_good, _ = mod_trk.check_terminal_physics_gate(_make_rollout_dict())
    ok_t_crouch, rt_crouch = mod_trk.check_terminal_physics_gate(_make_rollout_dict(end_pz=0.44))
    ok_t_fallv, rt_fallv = mod_trk.check_terminal_physics_gate(_make_rollout_dict(end_vz=-0.50))
    assert ok_t_good is True
    assert (not ok_t_crouch) and "not_upright" in rt_crouch
    assert (not ok_t_fallv) and "falling" in rt_fallv

    # Tracker `process_data_to_dict` MUST enforce upright gate on terminal windows even when `hindsight_relabel=False`
    with tempfile.TemporaryDirectory() as tmpdir_trk:
        p_bad_trk = pathlib.Path(tmpdir_trk) / "motion_0_env_0_t0-19_idx_0.npz"
        bad_d = _make_rollout_dict(end_pz=0.44, end_pg_z=-0.78)
        bad_d.update(
            {
                "ref_joint_pos": np.zeros((T_sim, 29), dtype=np.float32),
                "ref_root_lin_vel_b": np.zeros((T_sim, 3), dtype=np.float32),
                "ref_root_ang_vel_b": np.zeros((T_sim, 3), dtype=np.float32),
                "ref_contact_label": np.zeros((T_sim,), dtype=np.float32),
                "joint_pos": np.zeros((T_sim, 29), dtype=np.float32),
                "obj_pos_b": np.zeros((T_sim, 3), dtype=np.float32),
                "obj_quat_b": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T_sim, 1)),
                "target_obj_pos_b": np.zeros((T_sim, 3), dtype=np.float32),
                "target_obj_quat_b": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T_sim, 1)),
            }
        )
        np.savez(p_bad_trk, **bad_d)
        ep_rej, _, _, rej_msg = mod_trk.process_data_to_dict(str(p_bad_trk), hindsight_relabel=False)
        assert ep_rej is None and ("tilted" in rej_msg or "not_upright" in rej_msg), f"Expected rejection, got {rej_msg}"
        ep_allow, _, _, _ = mod_trk.process_data_to_dict(str(p_bad_trk), hindsight_relabel=False, upright_filter=False)
        assert ep_allow is not None

    # Verify Tracker closed-loop runner tightens latch uprightness & exports `pelvis_tilt_deg` to `eval_benchmarks.py`
    pr_src = (REPO_ROOT / "scripts" / "sim2sim" / "policy_runner.py").read_text(encoding="utf-8")
    assert "(pel_z >= 0.58)" in pr_src and "(proj_grav_z <= -0.90)" in pr_src and '"pelvis_tilt_deg"' in pr_src
    eb_src = (REPO_ROOT / "scripts" / "sim2sim" / "eval_benchmarks.py").read_text(encoding="utf-8")
    assert 'pelvis_tilt_deg=info["pelvis_tilt_deg"]' in eb_src and "no_fall = (not fell) and end_upright_ok" in eb_src

    # CarryStageTracker: box placed accurately, but robot stays crouched / tilts while standing up -> fails `release`
    trk_bad = CarryStageTracker(rest_obj_z=0.14, goal_xy=(1.0, 0.0), goal_z=0.14)
    trk_bad.update(pelvis_z=0.74, pelvis_tilt_deg=3.0, obj_pos=(0.0, 0.0, 0.14), hand_contact=True)
    trk_bad.update(pelvis_z=0.72, pelvis_tilt_deg=5.0, obj_pos=(0.5, 0.0, 0.45), hand_contact=True)
    for _ in range(10):
        trk_bad.update(pelvis_z=0.46, pelvis_tilt_deg=31.0, obj_pos=(1.0, 0.0, 0.14), obj_lin_vel=(0.0, 0.0, 0.0), hand_contact=False)
    res_bad = trk_bad.finalize()
    assert res_bad["stage_place_ok"] is True
    assert res_bad["end_upright_ok"] is False
    assert res_bad["stage_release_ok"] is False and res_bad["first_failed_stage"] == "release"

    trk_ok = CarryStageTracker(rest_obj_z=0.14, goal_xy=(1.0, 0.0), goal_z=0.14)
    trk_ok.update(pelvis_z=0.74, pelvis_tilt_deg=3.0, obj_pos=(0.0, 0.0, 0.14), hand_contact=True)
    trk_ok.update(pelvis_z=0.72, pelvis_tilt_deg=5.0, obj_pos=(0.5, 0.0, 0.45), hand_contact=True)
    for _ in range(10):
        trk_ok.update(pelvis_z=0.74, pelvis_tilt_deg=4.0, obj_pos=(1.0, 0.0, 0.14), obj_lin_vel=(0.0, 0.0, 0.0), hand_contact=False)
    res_ok = trk_ok.finalize()
    assert res_ok["end_upright_ok"] is True and res_ok["stage_release_ok"] is True and res_ok["first_failed_stage"] == "none"

    print("[PASS] Test 29: Post-iter-500 crash guards (EMA floor/escape/RMS lock, mean done_v, frontier cap) & upright stand-up gates")


def test_30_g1_sim2real_vcradle_zeroslip_and_onboard_camera() -> None:
    """Verify V-cradle grasp target geometry, tangential zero-slip penalty gradients, palm-FK box fallback, and Tracker onboard camera lag/ZOH BPTT."""
    from dataclasses import replace
    from scripts.sugar_rl.augment_carrybox_steered import _compute_calibrated_box_grasp_targets

    # 1. V-cradle grasp targets: z_offset=-0.020m below CoM + 10.5 deg upward supination normal (`n_z > 0.17`)
    p_l, p_r, n_l, f_l, n_r, f_r = _compute_calibrated_box_grasp_targets((0.5, 0.0, 0.14), 0.0)
    assert abs(p_l[2] - 0.120) < 1e-6 and abs(p_r[2] - 0.120) < 1e-6
    assert n_l[2] > 0.17 and abs(n_l[2] - n_r[2]) < 1e-6
    assert abs(n_l[0] * f_l[0] + n_l[1] * f_l[1] + n_l[2] * f_l[2]) < 1e-6

    # 2. Zero-slip penalty `r_palm_slip` penalizes vertical box slip in contact (`c_label=1`) with valid gradients
    fk = FastTreeKinematics(device=DEVICE)
    task = SugarHOITask(fk, "CarryBox", stage="tracker", palm_slip_weight=0.35)
    b_trk = _SyntheticSugarBridge(stage="tracker", num_envs=4, device=DEVICE)
    m_ids = torch.zeros(4, dtype=torch.long, device=DEVICE)
    t_s = torch.zeros(4, dtype=torch.long, device=DEVICE)
    ref0 = b_trk.motion_ref.get_frame(m_ids, t_s)
    ref_c = replace(ref0, contact_label=torch.ones(4, device=DEVICE))
    s0 = b_trk.get_joint_state().detach()
    s_noslip = s0.clone()
    s_noslip[:, 42:71] = 0.0
    s_noslip[:, 78:84] = 0.0
    s_zslip = s_noslip.clone()
    s_zslip[:, 80] = -0.35  # Box sliding downward at 0.35 m/s relative to stationary palms!
    s_zslip.requires_grad_(True)
    a0 = torch.zeros(4, 29, device=DEVICE)
    r_stay, _, _ = task.compute_reward_and_termination(
        s_noslip, s_noslip, a0, a0, ref_cur=ref_c, imagination_shaping=True
    )
    r_slip, _, _ = task.compute_reward_and_termination(
        s_noslip, s_zslip, a0, a0, ref_cur=ref_c, imagination_shaping=True
    )
    assert float((r_stay - r_slip).min().item()) > 1.0e-4, "Vertical box slip was not penalized!"
    r_slip.sum().backward()
    assert s_zslip.grad is not None and float(s_zslip.grad[:, 80].abs().min().item()) > 1e-5

    # 3. Bilateral palm-FK blindspot fallback produces finite `(obj_pos_b(3), obj_ori_6d(6))`
    fk_cur = task.run_fk(s_noslip, with_quat=False, with_anchor_quat=False)
    est_p, est_o6 = task.estimate_box_pose_b_from_palms(fk_cur)
    assert est_p.shape == (4, 3) and est_o6.shape == (4, 6)
    assert torch.isfinite(est_p).all() and torch.isfinite(est_o6).all()

    # 4. Tracker end-to-end warmup + 32-step BPTT with onboard camera 40/60ms lag, 25Hz ZOH, bias & blindspot FK
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        b_ref = _SyntheticSugarBridge(stage="refiner", num_envs=6, device=DEVICE)
        cfg_ref = SuperMimicTrainCfg(
            steps_per_env=4, replay_capacity=16, wm_hidden_dims=(64, 64), actor_hidden_dims=(64, 32),
            wm_seq_len=3, wm_updates_per_iter=1, wm_batch_size=8, wm_warmup_iters=0,
            imagination_horizon=4, policy_updates_per_iter=1, policy_batch_size=4, enable_tensorboard=False,
        )
        t_ref = SuperMimicTrainer(b_ref, log_dir=tmp / "ref_t30", cfg=cfg_ref)
        ref_ckpt = t_ref.learn(max_iterations=1)

        cfg_trk = SuperMimicTrainCfg(
            steps_per_env=6,
            replay_capacity=24,
            wm_hidden_dims=(64, 64),
            actor_hidden_dims=(64, 32),
            wm_seq_len=4,
            wm_updates_per_iter=1,
            wm_batch_size=8,
            wm_warmup_iters=1,
            imagination_horizon=6,
            policy_updates_per_iter=1,
            policy_batch_size=6,
            action_delay_prob=0.50,
            action_delay2_prob=0.35,
            delay_warmup_iters=2,
            cam_delay2_prob=0.50,
            cam_delay3_prob=0.35,
            cam_zoh_period=2,
            cam_pos_bias_lim=0.025,
            cam_ori_bias_lim=0.05,
            cam_occlusion_prob=0.50,
            grav_bias_lim=0.03,
            palm_slip_weight=0.35,
            enable_tensorboard=False,
        )
        b_t = _SyntheticSugarBridge(stage="tracker", num_envs=6, device=DEVICE)
        t_trk = SuperMimicTrainer(b_t, log_dir=tmp / "trk_t30", cfg=cfg_trk, teacher_ckpt=ref_ckpt)
        out_p = t_trk.learn(max_iterations=3)  # covers iter=0 warmup_only + iter=1,2 ramped camera/action lag BPTT!
        assert out_p.is_file()

    print("[PASS] Test 30: G1 Sim2Real V-cradle grasp, zero-slip gradients, palm-FK blindspot & onboard camera lag/ZOH BPTT")


if __name__ == "__main__":
    print(f"Running SuperMimic x SUGAR test suite on device: {DEVICE} (PyTorch {torch.__version__})")
    test_1_rotations_and_zero_angle_gradients()
    test_2_kinematics_urdf_mjcf_and_joint_permutation()
    test_3_observations_and_all_6_task_rewards()
    test_4_world_model_se2_invariance()
    test_5_replay_buffer_push_isolation_and_history_padding()
    test_6_32_step_hoi_bptt_gradients()
    test_7_end_to_end_refiner_and_tracker_pipeline()
    test_8_review_regressions_obs_xi_com_and_rewards()
    test_9_timeout_bootstrap_resume_and_compile()
    test_10_colab_interrupt_auto_resume_and_generator_ckpt()
    test_11_fast_fk_depth_vectorization_and_scale_grad()
    test_12_omniretarget_clean_usda_and_bridge_sync()
    test_13_lafan_walk_stitcher_continuity_and_clearance()
    test_14_v2_antichatter_delta_rms_leg_mask_and_smooth_lift()
    test_15_v2_speed_opt_parity_and_graph_break_free()
    test_16_code_review_bugs_and_matrix_identities()
    test_17_audit_fixes_verification()
    test_18_step4_proprio_generator_and_full_audit_fixes()
    test_19_anti_tiptoe_stance_and_54d_precision_upgrades()
    test_20_tracker_stand_v2_flat_feet_upright_gate_and_delay()
    test_21_causal_2step_40ms_action_delay()
    test_22_semi_implicit_euler_exact_inverse_and_zero_init()
    test_23_pre_reset_terminal_capture_and_learned_term_head()
    test_24_paper_scale_enc_dec_on_manifold_critic_and_wm_warmstart()
    test_25_legacy_v2_compat_onnx_export_and_six_stage_metrics()
    test_26_partymimic_recipe_and_v4_review_fixes()
    test_27_async_actor_learner_pipeline()
    test_28_carrybox_unified_workflow_and_save_interval()
    test_29_crash_guards_and_upright_completion_gates()
    test_30_g1_sim2real_vcradle_zeroslip_and_onboard_camera()
    print("\nALL 30 SUPERMIMIC x SUGAR TESTS PASSED SUCCESSFULLY!")
