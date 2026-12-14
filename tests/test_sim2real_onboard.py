"""End-to-End Verification Suite for Onboard `G1_edu_u2` Vision + LiDAR Sim-to-Real Stack (`v6.0` Hardened).

Verifies all original `v2.0` plan requirements PLUS all Step-1 blocker fixes (`B1..B6`) from
`docs/SIM2REAL_READINESS_AUDIT_AND_FIX_PLAN.md`:
0. **[B1] Python 3.8 AST static gate**: zero runtime PEP-585 generic subscripts (`dict[...]`, `list[...]`),
   zero runtime PEP-604 `|` unions, and mandatory `from __future__ import annotations` across `scripts/sim2real/*.py`.
1. **[B4-5] `G1NumpyKinematics` default parity**: default `G1NumpyKinematics()` (no manual override!) matches
   PyTorch `FastTreeKinematics` & `SugarHOITask.estimate_box_pose_b_from_palms` (`< 1e-5`).
2. **[B6] Vectorized `DepthBoxEstimator` & background `RealSenseDepthThread`**: C-level `connected_components`
   3D clustering (`< 1.8 cm` accuracy), background perception worker zero-blocking read, and ground RANSAC check.
3. **[B5] `Mid360WorldMapper` real-IMU startup calibration, preflight timeout & KISS YAML**: non-identity tilted
   `T_wlio_mid_init` calibration via `compute_gravity_in_wlio`, `wait_for_initial_lio_packet` timeout/receive,
   and `emit_g1_fastlio_config_yaml` (`/livox/lidar` + `blind: 0.65`).
4. **[B4-3] `BoxPoseFusionFSM` release hold, `synchronize_target_quat_c4` & `SafetyGuard` asymmetric 95-deg stoop**.
5. **[B3] `UnitreeG1LowLevelBridge`**: `mode_machine` echo, 250Hz TX thread `50ms` stall auto-damping watchdog,
   deterministic `0.5s` (`125` frames) `kp=0` pure-damping hold on exit, and `read_only` zero-TX safety.
6. **[B4-2,4] `deploy_g1_onboard.py` YAML config, `STARTUP_RAMP` freeze -> `ACTIVE` lifecycle & `v6.0` DDIM parity**.
"""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time

import mujoco
import numpy as np
import torch

FUSION_ROOT = Path(__file__).resolve().parents[1]
SUGAR_RL_SRC = FUSION_ROOT / "source" / "sugar_rl"
SUGAR_IL_SRC = FUSION_ROOT / "source" / "sugar_il"
for _p in (FUSION_ROOT, SUGAR_RL_SRC, SUGAR_IL_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.sim2real.deploy_g1_onboard import (  # noqa: E402
    DEFAULT_CONFIG_YAML,
    RealSenseDepthThread,
    UnitreeG1LowLevelBridge,
    compute_gravity_in_wlio,
    load_onboard_yaml_config,
    synchronize_target_quat_c4,
    wait_for_initial_lio_packet,
)
from scripts.sim2real.depth_box_perception import (  # noqa: E402
    DepthBoxEstimator,
    DepthIntrinsics,
    Mid360WorldMapper,
    calibrate_d435_from_ground_plane,
)
from scripts.sim2real.export_onboard_models import export_onboard_bundle  # noqa: E402
from scripts.sim2real.fastlio_udp_bridge import (  # noqa: E402
    _assert_ros2_dds_isolated,
    emit_g1_fastlio_config_yaml,
    pack_lio_udp_packet,
)
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    G1_ISAACLAB_BFS_JOINT_NAMES,
    G1NumpyKinematics,
    make_se3,
    rotmat_to_quat_np,
    rpy_to_rotmat_np,
)
from scripts.sim2real.policy_runtime import (  # noqa: E402
    PolicyRuntime,
    RuntimeConfig,
    RuntimeObservation,
)
from scripts.sim2real.pose_fusion_fsm import BoxPoseFusionFSM  # noqa: E402
from scripts.sim2real.safety_guard import SafetyConfig, SafetyGuard  # noqa: E402
from scripts.sim2sim.scene_builder import build_mujoco_scene_xml  # noqa: E402
from sugar_rl.supermimic.hoi_task import SugarHOITask  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics  # noqa: E402


def test_0_python38_ast_static_compatibility_gate() -> None:
    print("[Test 0 / B1] Scanning `scripts/sim2real/*.py` AST for Jetson Orin NX Python 3.8.10 compatibility...")
    sim2real_dir = FUSION_ROOT / "scripts" / "sim2real"
    py_files = sorted(sim2real_dir.glob("*.py"))
    assert len(py_files) >= 10, f"Expected sim2real modules in {sim2real_dir}"

    builtin_generics = {"list", "dict", "tuple", "set", "frozenset", "type"}
    type_like_names = builtin_generics | {
        "int",
        "float",
        "str",
        "bool",
        "bytes",
        "object",
        "Path",
        "Tensor",
        "Future",
        "Any",
        "Sequence",
        "Callable",
    }
    py39_plus_attrs = {"removeprefix", "removesuffix", "is_relative_to"}
    violations: list[str] = []

    for py_p in py_files:
        src = py_p.read_text(encoding="utf-8")
        if not src.strip():
            continue
        tree = ast.parse(src, filename=str(py_p))

        has_future_ann = any(
            isinstance(stmt, ast.ImportFrom)
            and stmt.module == "__future__"
            and any(alias.name == "annotations" for alias in stmt.names)
            for stmt in tree.body
        )
        if not has_future_ann:
            violations.append(f"{py_p.name}: missing `from __future__ import annotations`")

        ann_node_ids: set[int] = set()

        def _mark_ann(node: ast.AST | None) -> None:
            if node is None:
                return
            for sub in ast.walk(node):
                ann_node_ids.add(id(sub))

        for node in ast.walk(tree):
            if isinstance(node, ast.arg):
                _mark_ann(node.annotation)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _mark_ann(node.returns)
            elif isinstance(node, ast.AnnAssign):
                _mark_ann(node.annotation)

        for node in ast.walk(tree):
            if id(node) in ann_node_ids:
                continue
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in builtin_generics
            ):
                violations.append(f"{py_p.name}:L{node.lineno}: runtime PEP-585 generic `{node.value.id}[...]`")
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
                for side in (node.left, node.right):
                    is_none = isinstance(side, ast.Constant) and side.value is None
                    is_type_name = isinstance(side, ast.Name) and side.id in type_like_names
                    is_np_arr = (
                        isinstance(side, ast.Attribute)
                        and isinstance(side.value, ast.Name)
                        and side.value.id == "np"
                        and side.attr == "ndarray"
                    )
                    if is_none or is_type_name or is_np_arr:
                        violations.append(f"{py_p.name}:L{node.lineno}: runtime PEP-604 union `|`")
                        break
            elif isinstance(node, ast.Attribute) and node.attr in py39_plus_attrs:
                violations.append(f"{py_p.name}:L{node.lineno}: Python 3.9+ method `.{node.attr}()`")

    assert not violations, "Python 3.8 compatibility violations found:\n  " + "\n  ".join(violations)
    print(f"  -> Passed AST scan across {len(py_files)} files (0 Python 3.9+ runtime constructs)!")


def test_1_numpy_fk_and_palm_box_parity_with_pytorch() -> None:
    print("[Test 1 / B4-5] Verifying default `G1NumpyKinematics()` & YAML palm-box offset + PyTorch FK parity...")
    fk_pt = FastTreeKinematics(env_joint_names=G1_29DOF_SDK_JOINT_NAMES, device="cpu")
    task_pt = SugarHOITask(fk_pt, "CarryBox", stage="tracker")
    cfg = load_onboard_yaml_config(DEFAULT_CONFIG_YAML)
    yaml_off = cfg["box_spec"]["box_center_from_palm_mid_m"]
    kin_default = G1NumpyKinematics()
    assert np.allclose(kin_default.box_center_from_palm_mid, yaml_off), "YAML and G1NumpyKinematics default offset diverged!"
    assert np.allclose(yaml_off, [0.1054, 0.0, 0.0962]), f"Expected v6.0 V-cradle calibrated [0.1054,0,0.0962], got {yaml_off}"

    # Verify exact mathematical equivalence of FK + palm frame transform against PyTorch `SugarHOITask`
    pt_off = tuple(float(v) for v in task_pt._box_center_from_palm_mid.detach().cpu().numpy())
    kin_np = G1NumpyKinematics(box_center_from_palm_mid=pt_off)

    rng = np.random.default_rng(7)
    err_pos = 0.0
    err_ori = 0.0
    for _ in range(10):
        q_sdk = rng.uniform(-0.35, 0.35, size=(29,)).astype(np.float32)
        rpy = rng.uniform(-0.25, 0.45, size=(3,))
        R_wp = rpy_to_rotmat_np(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        quat_p = rotmat_to_quat_np(R_wp)

        s_flat = torch.zeros(1, 84, dtype=torch.float32)
        s_flat[0, 0:3] = torch.tensor([0.1, -0.2, 0.76])
        s_flat[0, 3:7] = torch.from_numpy(quat_p.astype(np.float32))
        s_flat[0, 7:36] = torch.from_numpy(q_sdk)

        fk_res = task_pt.run_fk(s_flat, with_quat=True, with_anchor_quat=True)
        pt_pos_b, pt_ori_6d = task_pt.estimate_box_pose_b_from_palms(fk_res)

        st_np = kin_np.compute_state(q_sdk, pelvis_quat_wxyz=quat_p)
        err_pos = max(err_pos, float(np.max(np.abs(st_np.palm_box_pos_b - pt_pos_b[0].numpy()))))
        err_ori = max(err_ori, float(np.max(np.abs(st_np.palm_box_ori_6d - pt_ori_6d[0].numpy()))))
        assert err_pos < 1e-5, f"Palm FK pos mismatch: {err_pos}"
        assert err_ori < 1e-5, f"Palm FK ori_6d mismatch: {err_ori}"
    print(f"  -> Passed (`max_pos_err={err_pos:.2e}`, `max_ori_err={err_ori:.2e}`)!")


def test_2_virtual_d435_async_perception_and_ground_ransac(tmp_dir: Path) -> None:
    print("[Test 2 / B6] Verifying vectorized `DepthBoxEstimator`, async `RealSenseDepthThread` & ground RANSAC...")
    motion_dir = FUSION_ROOT / "data" / "CarryBoxUnified_Steered"
    xml_path, _, _ = build_mujoco_scene_xml(
        "CarryBox",
        output_xml_path=tmp_dir / "d435_test.xml",
        motion_folder=motion_dir if motion_dir.exists() else None,
    )
    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)

    kin_np = G1NumpyKinematics()
    from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params

    q_def_sdk = build_g1_actuator_params(G1_29DOF_SDK_JOINT_NAMES, device="cpu").default_joint_pos.numpy()
    mj_data.qpos[0:3] = [0.0, 0.0, 0.76]
    mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for idx, jn in enumerate(G1_29DOF_SDK_JOINT_NAMES):
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        mj_data.qpos[mj_model.jnt_qposadr[jid]] = q_def_sdk[idx]

    obj_jnt = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")
    oadr = mj_model.jnt_qposadr[obj_jnt]
    yaw_true = np.radians(15.0)
    mj_data.qpos[oadr : oadr + 3] = [0.68, -0.10, 0.14]
    mj_data.qpos[oadr + 3 : oadr + 7] = [np.cos(0.5 * yaw_true), 0.0, 0.0, np.sin(0.5 * yaw_true)]

    t_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "target_vis")
    mid = mj_model.body_mocapid[t_bid]
    mj_data.mocap_pos[mid] = [0.55, 0.12, 0.14]
    mujoco.mj_forward(mj_model, mj_data)

    intr = DepthIntrinsics.from_fovy(width=424, height=240, fovy_deg=58.0)
    renderer = mujoco.Renderer(mj_model, height=intr.height, width=intr.width)
    renderer.enable_depth_rendering()
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0
    opt.sitegroup[:] = 0
    renderer.update_scene(mj_data, camera="d435_depth", scene_option=opt)
    depth_m = renderer.render().copy()

    torso_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    p_torso_w = mj_data.xpos[torso_bid]
    R_torso_w = mj_data.xmat[torso_bid].reshape(3, 3)
    gt_obj_pos_b = R_torso_w.T @ (np.array([0.68, -0.10, 0.14]) - p_torso_w)

    kin_st = kin_np.compute_state(q_def_sdk, pelvis_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]))
    box_dims = (0.34, 0.30, 0.28) if motion_dir.exists() else (0.30, 0.30, 0.30)
    est = DepthBoxEstimator(box_dims_xyz=box_dims)

    # Execute detection on background `RealSenseDepthThread` worker & measure non-blocking read latency
    cam_worker = RealSenseDepthThread(width=424, height=240, fps=30, box_estimator=est)
    cam_worker.update_kinematics(kin_st)
    bg_th = threading.Thread(target=cam_worker.process_frame_once, args=(depth_m,))
    bg_th.start()
    bg_th.join(timeout=2.0)

    t_r0 = time.perf_counter()
    seq, det, det_ms = cam_worker.read_latest_detection()
    read_ms = (time.perf_counter() - t_r0) * 1000.0
    assert seq == 1 and det is not None and det.valid and det.mode == "top_rect", f"Unexpected det: {det}"
    assert read_ms < 0.5, f"Main-loop non-blocking read took {read_ms:.3f} ms!"
    pos_err_cm = float(np.linalg.norm(det.obj_pos_b[:2] - gt_obj_pos_b[:2])) * 100.0
    assert pos_err_cm < 1.8, f"Pure-depth box XY error {pos_err_cm:.2f} cm > 1.8 cm!"

    mj_data.qpos[oadr : oadr + 3] = [3.5, 0.0, 0.14]
    mujoco.mj_forward(mj_model, mj_data)
    renderer.update_scene(mj_data, camera="d435_depth", scene_option=opt)
    depth_floor = renderer.render().copy()
    renderer.close()

    cal = calibrate_d435_from_ground_plane(depth_floor, intr, kin_st)
    assert cal.valid and cal.tilt_error_deg < 0.8 and abs(cal.height_error_m) < 0.015, f"Ground calib failed: {cal}"
    print(
        f"  -> Passed (XY err={pos_err_cm:.2f} cm, bg detect={det_ms:.2f} ms, "
        f"main-loop read={read_ms:.4f} ms, ground tilt_err={cal.tilt_error_deg:.2f} deg)!"
    )


def test_3_mid360_real_gravity_startup_calib_and_udp(tmp_dir: Path) -> None:
    print("[Test 3 / B5] Verifying non-identity `T_wlio_mid_init` IMU calibration, UDP preflight timeout & KISS YAML...")
    kin_np = G1NumpyKinematics()
    q_zero = np.zeros(29, dtype=np.float64)
    # Robot standing with +4 deg pitch and -2 deg roll, while FAST-LIO2 started earlier at a shifted/rotated pose!
    R_w_pelvis = rpy_to_rotmat_np(math.radians(-2.0), math.radians(4.0), math.radians(37.0))
    proj_grav = R_w_pelvis.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    kin0 = kin_np.compute_state(q_zero, project_gravity_pelvis=proj_grav)

    mapper = Mid360WorldMapper(inverted_roll_pi=True)
    T_wlio_from_true_world = make_se3(
        rpy_to_rotmat_np(math.radians(3.0), math.radians(-2.5), math.radians(-41.0)),
        np.array([0.75, -0.40, 0.22], dtype=np.float64),
    )
    T_true_torso0 = make_se3(R_w_pelvis @ kin0.torso_rot_pelvis, np.array([1.1, -0.6, 0.80], dtype=np.float64))
    T_wlio_mid_init = T_wlio_from_true_world @ T_true_torso0 @ mapper.T_torso_mid_raw

    g_in_wlio = compute_gravity_in_wlio(proj_grav, kin0, mapper, T_wlio_mid_init)
    mapper.calibrate_startup_world(g_in_wlio, kin0, T_wlio_mid_init)
    T_W_torso0 = mapper.map_lio_pose_to_torso_world(T_wlio_mid_init)

    assert np.linalg.norm(T_W_torso0[:2, 3]) < 1e-6, f"Expected (0,0) XY origin, got {T_W_torso0[:3, 3]}"
    assert abs(T_W_torso0[2, 3] - (-kin0.z_floor_in_g_torso)) < 1e-6
    fwd_w = T_W_torso0[:3, :3] @ np.array([1.0, 0.0, 0.0])
    assert abs(fwd_w[1]) < 1e-6 and fwd_w[0] > 0.99, f"Expected +X_W heading alignment, got {fwd_w}"

    # Verify `wait_for_initial_lio_packet` raises TimeoutError when FAST-LIO2 is absent, and succeeds on packet arrival
    rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock.bind(("127.0.0.1", 0))
    rx_sock.setblocking(False)
    port = rx_sock.getsockname()[1]
    try:
        timed_out = False
        try:
            wait_for_initial_lio_packet(rx_sock, timeout_sec=0.06)
        except TimeoutError:
            timed_out = True
        assert timed_out, "Expected TimeoutError when no FAST-LIO2 UDP packet arrives!"

        tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            pkt = pack_lio_udp_packet(9.87, T_wlio_mid_init[:3, 3], rotmat_to_quat_np(T_wlio_mid_init[:3, :3]))
            tx_sock.sendto(pkt, ("127.0.0.1", port))
        finally:
            tx_sock.close()
        ts, T_rx = wait_for_initial_lio_packet(rx_sock, timeout_sec=0.5)
        assert abs(ts - 9.87) < 1e-9 and np.allclose(T_rx, T_wlio_mid_init, atol=1e-6)
    finally:
        rx_sock.close()

    yaml_p = emit_g1_fastlio_config_yaml(tmp_dir / "mid360_g1.yaml")
    ytxt = yaml_p.read_text(encoding="utf-8")
    assert 'lid_topic: "/livox/lidar"' in ytxt and "blind: 0.65" in ytxt and "extrinsic_est_en: false" in ytxt
    print("  -> Passed non-identity `T_wlio_mid_init` calibration, preflight timeout & `/livox/lidar` (blind=0.65) YAML!")


def test_4_blind_fk_c4_sync_and_safety_guard() -> None:
    print("[Test 4 / B4-3] Verifying `BoxPoseFusionFSM` release, `synchronize_target_quat_c4` & `SafetyGuard`...")
    kin_np = G1NumpyKinematics()
    kin_st = kin_np.compute_state(np.zeros(29), pelvis_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]))
    T_W_t = make_se3(np.eye(3), [0.0, 0.0, 0.80])

    fsm = BoxPoseFusionFSM(box_rest_z_m=0.14, fk_entry_dist_m=0.36, transition_blend_steps=0)
    # Simulate `minAreaRect` 180-deg ambiguity (`179.5 deg`) on a `0 deg` box while user specified `target_yaw = 0 deg`
    q_179_5 = rotmat_to_quat_np(rpy_to_rotmat_np(0.0, 0.0, math.radians(179.5)))
    fsm.reset(init_pos_b=np.array([0.30, 0.0, -0.10]), init_quat_b=q_179_5)
    tgt_0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    tgt_synced_0 = synchronize_target_quat_c4(tgt_0, T_W_t, fsm._last_quat_b)
    assert abs(float(np.dot(tgt_synced_0, tgt_0))) > 0.9999, f"Target falsely flipped by minAreaRect 180°: {tgt_synced_0}"

    # Simulate box & target both at +90 deg (pure translation without rotating box) -> target must also canonicalize to 0 deg!
    q_90 = rotmat_to_quat_np(rpy_to_rotmat_np(0.0, 0.0, math.radians(92.0)))
    fsm.reset(init_pos_b=np.array([0.30, 0.0, -0.10]), init_quat_b=q_90)
    tgt_synced_90 = synchronize_target_quat_c4(q_90, T_W_t, fsm._last_quat_b)
    assert abs(float(np.dot(tgt_synced_90, fsm._last_quat_b))) > 0.9999, "Target C4 failed to synchronize with box C4!"

    out1 = fsm.update(vision_det=None, has_new_vision_frame=True, kin=kin_st, contact_intent=1.0, T_W_torso=T_W_t)
    assert out1.state == "BLIND_FK_LOCK" and np.allclose(out1.tracker_obj_pos_b, kin_st.palm_box_pos_b)

    out2 = fsm.update(vision_det=None, has_new_vision_frame=True, kin=kin_st, contact_intent=0.0, T_W_torso=T_W_t)
    assert out2.state == "RELEASE_HOLD"
    box_w_after_rel = T_W_t[:3, :3] @ out2.tracker_obj_pos_b + T_W_t[:3, 3]
    assert abs(box_w_after_rel[2] - 0.14) < 1e-6

    sg = SafetyGuard(
        SafetyConfig(startup_ramp_sec=0.0),
        default_q_sdk=np.zeros(29),
        kp_sdk=np.full(29, 40.0),
        kd_sdk=np.full(29, 2.0),
        soft_lower_sdk=np.full(29, -1.5),
        soft_upper_sdk=np.full(29, 1.5),
    )
    sg.reset(np.zeros(29), now_sec=0.0)
    g_stoop80 = rpy_to_rotmat_np(0.0, np.radians(80.0), 0.0).T @ np.array([0.0, 0.0, -1.0])
    c_ok = sg.filter_command(
        now_sec=1.0,
        last_lowstate_sec=0.995,
        q_measured_sdk=np.zeros(29),
        qd_measured_sdk=np.zeros(29),
        proj_grav_pelvis=g_stoop80,
        pelvis_height_fk_m=0.52,
        q_policy_target_sdk=np.zeros(29),
    )
    assert c_ok.mode == "ACTIVE"

    g_fall98 = rpy_to_rotmat_np(0.0, np.radians(98.0), 0.0).T @ np.array([0.0, 0.0, -1.0])
    c_flt = sg.filter_command(
        now_sec=1.02,
        last_lowstate_sec=1.015,
        q_measured_sdk=np.zeros(29),
        qd_measured_sdk=np.zeros(29),
        proj_grav_pelvis=g_fall98,
        pelvis_height_fk_m=0.52,
        q_policy_target_sdk=np.zeros(29),
    )
    assert c_flt.mode == "DAMPING_FAULT" and np.all(c_flt.kp_cmd_sdk == 0.0)

    old_dom = os.environ.pop("ROS_DOMAIN_ID", None)
    old_loc = os.environ.pop("ROS_LOCALHOST_ONLY", None)
    try:
        tripped = False
        try:
            _assert_ros2_dds_isolated()
        except RuntimeError:
            tripped = True
        assert tripped
        os.environ["ROS_DOMAIN_ID"] = "42"
        _assert_ros2_dds_isolated()
    finally:
        if old_dom is not None:
            os.environ["ROS_DOMAIN_ID"] = old_dom
        else:
            os.environ.pop("ROS_DOMAIN_ID", None)
        if old_loc is not None:
            os.environ["ROS_LOCALHOST_ONLY"] = old_loc
    print("  -> Passed C4 target sync, blind-FK release hold, asymmetric 95-deg stoop & ROS2 Domain-0 guard!")


def test_5_lowcmd_bridge_250hz_watchdog_and_damping_hold() -> None:
    print("[Test 5 / B3] Verifying `UnitreeG1LowLevelBridge` `mode_machine`, 250Hz 50ms watchdog & 0.5s damping exit...")
    # 1. Read-only mode (`--check_ground_calib`) must NEVER transmit any LowCmd frames
    ro_bridge = UnitreeG1LowLevelBridge("eth0", dry_run=True)
    ro_bridge.start(release_motion_switcher=False, read_only=True)
    assert ro_bridge.enter_damping_and_hold(duration_sec=0.1) == 0
    assert ro_bridge.tx_packet_count == 0

    # 2. Active 250Hz control mode: verify `mode_machine=5`, 50ms stall auto-damping, and 125-frame `0.5s` damping hold
    bridge = UnitreeG1LowLevelBridge(
        "eth0",
        dry_run=True,
        default_q_sdk=np.zeros(29),
        kd_nominal_sdk=np.full(29, 2.0),
        damping_kd_scale=1.25,
        tx_hz=250.0,
        cmd_watchdog_timeout_sec=0.050,
    )
    bridge.start(release_motion_switcher=False, read_only=False)
    try:
        bridge.send_command(np.full(29, 0.1), np.full(29, 40.0), np.full(29, 2.0))
        time.sleep(0.020)
        assert bridge.tx_packet_count >= 2
        assert bridge.last_tx_mode_machine == 5
        assert np.all(bridge.last_tx_kp_sdk == 40.0)

        # Simulate main-thread stall > 50ms -> 250Hz TX thread must automatically fall back to pure damping (`kp=0`)!
        time.sleep(0.080)
        assert bridge._watchdog_tripped, "250Hz TX watchdog failed to detect >50ms main-loop stall!"
        assert np.all(bridge.last_tx_kp_sdk == 0.0), f"Expected kp=0 on watchdog stall, got {bridge.last_tx_kp_sdk[:4]}"

        # Simulate Ctrl+C / fault exit: `enter_damping_and_hold(0.5)` must transmit exactly 125 pure-damping frames!
        damped_n = bridge.enter_damping_and_hold(duration_sec=0.50)
        assert damped_n == 125, f"Expected 125 pure-damping frames (0.5s @ 250Hz), got {damped_n}"
        assert np.all(bridge.last_tx_kp_sdk == 0.0)
    finally:
        bridge.stop()
    print(f"  -> Passed (`mode_machine=5`, 50ms stall watchdog -> kp=0, exit hold={damped_n} frames @ 250Hz)!")


def test_6_startup_ramp_freeze_async_phase_export_and_dry_run(tmp_dir: Path) -> None:
    print("[Test 6 / B4] Verifying async Δk=3 phase alignment, `v6.0` DDIM parity & `STARTUP_RAMP -> ACTIVE` dry-run...")

    def _mock_gen(_buf: dict[str, np.ndarray], _sd: int | None) -> np.ndarray:
        plan = np.zeros((1, 36, 36), dtype=np.float32)
        plan[0, :, 0] = np.arange(36, dtype=np.float32)
        plan[0, :, 35] = 1.0
        return plan

    rt = PolicyRuntime(
        RuntimeConfig(crossfade_steps=4, simulated_gen_async_delay_steps=3, start_blend_steps=0),
        policy_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES,
        default_joint_pos_pol=np.zeros(29),
        action_scale_pol=np.ones(29) * 0.25,
        tracker_infer_fn=lambda _obs: np.zeros(29, dtype=np.float32),
        generator_infer_fn=_mock_gen,
    )
    dummy_obs = RuntimeObservation(
        base_ang_vel=np.zeros(3),
        project_gravity=np.array([0.0, 0.0, -1.0]),
        q_pol=np.zeros(29),
        qd_pol=np.zeros(29),
        tracker_obj_pos_b=np.array([0.6, 0.0, -0.5]),
        tracker_obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        gen_obj_pos_b=np.array([0.6, 0.0, -0.5]),
        gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
        target_obj_pos_b=np.array([1.2, 0.0, -0.5]),
        target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0]),
        pelvis_z_m=0.75,
        max_ankle_z_m=0.04,
        obj_z_m=0.14,
        obj_speed_mps=0.0,
        goal_dist_xy_m=0.8,
    )
    rt.reset(dummy_obs)
    for s in range(1, 24):
        _, _, raw_a, _, _ = rt.step(dummy_obs)
        out = rt.advance_after_step(dummy_obs, raw_a)
        if s == 22:
            assert abs(float(out.current_cmd_36_bfs[0]) - 22.0) < 1e-4
        elif s == 23:
            assert abs(float(out.current_cmd_36_bfs[0]) - 19.0) < 1e-4
            assert float(out.current_cmd_36_bfs[35]) == 1.0

    rt.trigger_safe_stand()
    assert rt.is_safe_standing and rt.is_latched

    rel_dir = FUSION_ROOT / "outputs" / "releases" / "v6.0-carrybox-sim2real" / "ckpts"
    trk_ckpt = rel_dir / "tracker.pt"
    gen_ckpt = rel_dir / "generator_54d_v4.ckpt"
    if trk_ckpt.is_file() and gen_ckpt.is_file():
        exp_dir = tmp_dir / "v6_export"
        rep = export_onboard_bundle(trk_ckpt, gen_ckpt, exp_dir, verify_parity=True)
        max_err = float(rep["generator_numpy_parity_max_err"])
        assert max_err < 2e-5, f"Generator NumPy parity error too high: {max_err}"

        # Functional smoke test on the CPU fallback only. The live YAML stays at 4 ticks.
        import yaml

        smoke_cfg = load_onboard_yaml_config(DEFAULT_CONFIG_YAML)
        smoke_cfg["runtime"]["max_planner_delay_steps"] = 15
        smoke_path = tmp_dir / "cpu_smoke.yaml"
        smoke_path.write_text(yaml.safe_dump(smoke_cfg), encoding="utf-8")
        log_npz = tmp_dir / "dry_run_log.npz"
        cmd = [
            sys.executable,
            str(FUSION_ROOT / "scripts" / "sim2real" / "deploy_g1_onboard.py"),
            "--config",
            str(smoke_path),
            "--level",
            "4_autonomous",
            "--export_dir",
            str(exp_dir),
            "--tracker_ckpt",
            str(trk_ckpt),
            "--generator_ckpt",
            str(gen_ckpt),
            "--startup_ramp_sec",
            "0.20",
            "--damping_hold_sec",
            "0.20",
            "--max_steps",
            "80",
            "--log_out",
            str(log_npz),
            "--dry_run",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
        assert log_npz.is_file(), f"Dry-run failed to save log: {res.stdout}\n{res.stderr}"
        assert "pure-damping (kp=0) writes accepted locally" in res.stdout
        with np.load(log_npz) as log_data:
            assert int(log_data["planner_requests"]) >= 2
            assert log_data["planner_delivery_ms"].size >= 2
            assert log_data["planner_worker_ms"].size >= 2
            assert not str(log_data["fault_reason"])
            modes = [str(x) for x in log_data["safety_mode"].tolist()]
            fsm_states = [str(x) for x in log_data["fsm_state"].tolist()]
            assert "STARTUP_RAMP" in modes and "ACTIVE" in modes, f"Expected STARTUP_RAMP -> ACTIVE, got {set(modes)}"
            assert "VISION_TRACK" in fsm_states, f"Expected VISION_TRACK after STARTUP_RAMP, got {set(fsm_states)}"
        print(
            f"  -> Passed async Δk=3 phase alignment, v6.0 DDIM parity (`max_err={max_err:.2e}`) & "
            f"`STARTUP_RAMP -> ACTIVE -> DAMPING_HOLD` dry-run!"
        )
    else:
        print("  -> Passed async Δk=3 phase alignment (v6.0 ckpts not found locally, skipped export smoke)!")


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        test_0_python38_ast_static_compatibility_gate()
        test_1_numpy_fk_and_palm_box_parity_with_pytorch()
        test_2_virtual_d435_async_perception_and_ground_ransac(tmp_dir)
        test_3_mid360_real_gravity_startup_calib_and_udp(tmp_dir)
        test_4_blind_fk_c4_sync_and_safety_guard()
        test_5_lowcmd_bridge_250hz_watchdog_and_damping_hold()
        test_6_startup_ramp_freeze_async_phase_export_and_dry_run(tmp_dir)
    print("\nALL 7 ONBOARD SIM-TO-REAL VERIFICATION TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
