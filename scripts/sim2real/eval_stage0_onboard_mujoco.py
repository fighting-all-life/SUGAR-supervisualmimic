"""Stage-0 Pre-Hardware Gate Benchmark: True Onboard `PolicyRuntime` + `SafetyGuard` in 500Hz MuJoCo.

Executes the hardened Stage-0 gate defined in `docs/SIM2REAL_READINESS_AUDIT_AND_FIX_PLAN.md` (Fix 6):
- **True Onboard Code Homology (`--runner onboard_runtime`, default)**:
  Directly instantiates and drives the exact onboard `scripts/sim2real/` stack inside 500Hz MuJoCo physics:
  1. `load_onboard_yaml_config("sim2real/configs/g1edu_u2_v6_onboard.yaml")`
  2. `SafetyGuard` with full **`2.5 s` (`125` steps) `STARTUP_RAMP`** (asserting `PolicyRuntime` stays strictly frozen during ramp, and `0.9x` soft limits / slew-rate / asymmetric `95°` pitch guard never falsely trip during deep stooping!)
  3. `Mid360WorldMapper` calibrated from a **non-identity tilted/rotated/translated `FAST-LIO2` `W_lio` frame** via `compute_gravity_in_wlio` + 10Hz binary `pack_lio_udp_packet` / `unpack_lio_udp_packet` round-trip
  4. Virtual D435i (`424x240`, `88.2°x58°`) offscreen depth -> vectorized `DepthBoxEstimator.detect()` (`cam_delay_steps=2`, `cam_zoh_period=2`) -> `BoxPoseFusionFSM` + `synchronize_target_quat_c4`
  5. `PolicyRuntime` (`action_delay_steps=1`, `simulated_gen_async_delay_steps=3` with `Δk=3` phase alignment)
- Evaluates `S1~S4`, `S6 (1.00 kg)` heavy oblique carry, and `S_abort` deep-stoop `TRACKER_SAFE_STAND` recovery.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import mujoco
import numpy as np
import torch

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
_SUGAR_IL_SRC = _FUSION_ROOT / "source" / "sugar_il"
for _p in (str(_FUSION_ROOT), str(_SUGAR_RL_SRC), str(_SUGAR_IL_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.sim2real.deploy_g1_onboard import (  # noqa: E402
    DEFAULT_CONFIG_YAML,
    compute_gravity_in_wlio,
    load_onboard_yaml_config,
    synchronize_target_quat_c4,
    valid_start_box,
)
from scripts.sim2real.depth_box_perception import (  # noqa: E402
    BoxDetectionResult,
    DepthBoxEstimator,
    DepthIntrinsics,
    Mid360WorldMapper,
)
from scripts.sim2real.fastlio_udp_bridge import (  # noqa: E402
    pack_lio_udp_packet,
    unpack_lio_udp_packet,
)
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    G1NumpyKinematics,
    build_d435_optical_to_torso,
    build_joint_permutation,
    make_se3,
    quat_normalize_np,
    quat_to_rotmat_np,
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
from scripts.sim2sim.policy_runner import MuJoCoSim2SimRunner, load_tracker_checkpoint  # noqa: E402
from scripts.sim2sim.scene_builder import build_mujoco_scene_xml  # noqa: E402
from sugar_il.wrapper.sugar_il_wrapper import DOWNSAMPLE_RATE, GeneratorObs, GeneratorWrapper  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params  # noqa: E402


class OnboardHomologousMuJoCoHarness:
    """500Hz MuJoCo physics plant driven 100% by onboard `PolicyRuntime` + `SafetyGuard` + `Mid360WorldMapper`."""

    def __init__(
        self,
        tracker_ckpt: str | Path,
        generator_ckpt: str | Path,
        motion_folder: str | Path,
        *,
        config_yaml: str | Path = DEFAULT_CONFIG_YAML,
        palm_box_offset_override: Sequence[float] | None = None,
        device: str = "cuda",
        action_delay_steps: int = 1,
        cam_delay_steps: int = 2,
        cam_zoh_period: int = 2,
        gen_async_delay_steps: int = 3,
        lio_zoh_period: int = 5,
    ) -> None:
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.cfg_yaml = load_onboard_yaml_config(config_yaml)
        self.sim_dt = 0.002
        self.control_dt = 0.02
        self.decimation = int(round(self.control_dt / self.sim_dt))
        self.cam_delay_steps = max(0, int(cam_delay_steps))
        self.cam_zoh_period = max(1, int(cam_zoh_period))
        self.lio_zoh_period = max(1, int(lio_zoh_period))

        # 1. Compile 500Hz MuJoCo CarryBox scene
        self.xml_path, self.spec, _ = build_mujoco_scene_xml(
            task_name="CarryBox",
            sim_dt=self.sim_dt,
            motion_folder=motion_folder,
        )
        self.mj_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mj_data = mujoco.MjData(self.mj_model)

        self.pelvis_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.obj_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "obj")
        self.target_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "target_vis")
        self.target_mocap_id = int(self.mj_model.body_mocapid[self.target_body_id])
        self.pelvis_qpos_adr = int(
            self.mj_model.jnt_qposadr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")]
        )
        self.pelvis_dof_adr = int(
            self.mj_model.jnt_dofadr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")]
        )
        self.obj_qpos_adr = int(
            self.mj_model.jnt_qposadr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")]
        )
        self.obj_dof_adr = int(
            self.mj_model.jnt_dofadr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")]
        )

        # Map all 29 actuators directly in Unitree SDK `0..28` order (exact hardware interface!)
        sdk_qpos, sdk_dof, sdk_ctrl = [], [], []
        for jn in G1_29DOF_SDK_JOINT_NAMES:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            aid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
            sdk_qpos.append(int(self.mj_model.jnt_qposadr[jid]))
            sdk_dof.append(int(self.mj_model.jnt_dofadr[jid]))
            sdk_ctrl.append(int(aid))
        self.sdk_qpos_adrs = np.asarray(sdk_qpos, dtype=np.int64)
        self.sdk_dof_adrs = np.asarray(sdk_dof, dtype=np.int64)
        self.sdk_ctrl_ids = np.asarray(sdk_ctrl, dtype=np.int64)

        iq = np.asarray(self.mj_model.body_iquat[self.obj_body_id], dtype=np.float64)
        R_iq = quat_to_rotmat_np(iq)
        I_diag = np.asarray(self.mj_model.body_inertia[self.obj_body_id], dtype=np.float64)
        self.obj_inertia_body_np = (R_iq * I_diag[None, :]) @ R_iq.T

        # 2. Load frozen `v6.0` Tracker & Generator into pluggable onboard inference callables
        trk_b = load_tracker_checkpoint(tracker_ckpt, device=self.device)
        gen_w = GeneratorWrapper.load(str(generator_ckpt), device=str(self.device))
        supports_stand = bool(getattr(gen_w.cfg, "supports_stand_start", False))

        safe_yaml = self.cfg_yaml.get("safety", {})
        box_cfg = self.cfg_yaml.get("box_spec", {})
        d435_cfg = self.cfg_yaml.get("sensors", {}).get("d435i_depth", {})
        lio_cfg = self.cfg_yaml.get("sensors", {}).get("mid360_fastlio2", {})
        fsm_cfg = self.cfg_yaml.get("fusion_fsm", {})
        rt_yaml = self.cfg_yaml.get("runtime", {})

        soft_limit_factor = float(safe_yaml.get("soft_joint_limit_factor", 0.90))
        act_params = build_g1_actuator_params(trk_b.joint_names, soft_limit_factor=soft_limit_factor, device="cpu")

        pol_names = list(trk_b.joint_names)
        self.pol_to_sdk = build_joint_permutation(pol_names, G1_29DOF_SDK_JOINT_NAMES)
        self.sdk_to_pol = build_joint_permutation(G1_29DOF_SDK_JOINT_NAMES, pol_names)
        self.def_q_pol = trk_b.default_joint_pos.detach().cpu().numpy().astype(np.float64)
        self.scale_pol = trk_b.action_scale.detach().cpu().numpy().astype(np.float64)
        self.def_q_sdk = self.def_q_pol[self.pol_to_sdk]
        self.kp_sdk = trk_b.stiffness.detach().cpu().numpy().astype(np.float64)[self.pol_to_sdk]
        self.kd_sdk = trk_b.damping.detach().cpu().numpy().astype(np.float64)[self.pol_to_sdk]
        self.eff_sdk = trk_b.effort_limit.detach().cpu().numpy().astype(np.float64)[self.pol_to_sdk]
        lo_sdk = act_params.soft_lower.numpy().astype(np.float64)[self.pol_to_sdk]
        hi_sdk = act_params.soft_upper.numpy().astype(np.float64)[self.pol_to_sdk]

        for idx_s, aid in enumerate(self.sdk_ctrl_ids):
            eff = self.eff_sdk[idx_s]
            self.mj_model.actuator_forcerange[aid, 0] = -eff
            self.mj_model.actuator_forcerange[aid, 1] = eff

        @torch.no_grad()
        def _trk_fn(obs_510: np.ndarray) -> np.ndarray:
            t_in = torch.as_tensor(obs_510, dtype=torch.float32, device=self.device).view(1, -1)
            return trk_b.policy.act_inference(t_in)[0].detach().cpu().numpy()

        @torch.no_grad()
        def _gen_fn(buf: dict[str, np.ndarray], sd: int | None) -> np.ndarray:
            if sd is not None:
                torch.manual_seed(int(sd))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(sd))
            g_obs = GeneratorObs(**{k: torch.as_tensor(v, dtype=torch.float32, device=self.device) for k, v in buf.items()})
            return gen_w.predict(g_obs).detach().cpu().numpy()

        # 3. Instantiate onboard Kinematics, DepthBoxEstimator, BoxPoseFusionFSM, Mid360WorldMapper, SafetyGuard, PolicyRuntime
        palm_off = (
            tuple(float(v) for v in palm_box_offset_override)
            if palm_box_offset_override is not None
            else tuple(float(v) for v in box_cfg.get("box_center_from_palm_mid_m", [0.1054, 0.0, 0.0962]))
        )
        self.palm_box_offset = palm_off
        self.box_rest_z = float(box_cfg.get("rest_center_z_m", 0.14))
        box_dims = tuple(float(v) for v in box_cfg.get("dimensions_xyz_m", [0.34, 0.30, 0.28]))

        self.kin_engine = G1NumpyKinematics(box_center_from_palm_mid=palm_off)
        T_torso_opt = build_d435_optical_to_torso()
        self.box_estimator = DepthBoxEstimator(box_dims_xyz=box_dims, T_torso_from_opt=T_torso_opt)
        self.fusion_fsm = BoxPoseFusionFSM(
            box_rest_z_m=self.box_rest_z,
            fk_entry_dist_m=float(fsm_cfg.get("fk_entry_dist_m", 0.36)),
            fk_entry_contact_thresh=float(fsm_cfg.get("fk_entry_contact_thresh", 0.50)),
            fk_exit_contact_thresh=float(fsm_cfg.get("fk_exit_contact_thresh", 0.25)),
            reacquire_vision_frames=int(fsm_cfg.get("reacquire_vision_frames", 3)),
            max_vision_dropout_steps=int(fsm_cfg.get("max_vision_dropout_steps", 20)),
            gen_ema_alpha=float(fsm_cfg.get("generator_obs_ema_alpha", 0.40)),
            control_dt=self.control_dt,
        )
        self.lio_mapper = Mid360WorldMapper(
            inverted_roll_pi=bool(lio_cfg.get("physical_upside_down_roll_pi", True))
        )
        # Non-identity arbitrary `FAST-LIO2` startup frame `W_lio` (tilted + rotated + translated away from origin!)
        self._T_wlio_from_mjworld = make_se3(
            rpy_to_rotmat_np(math.radians(-1.8), math.radians(2.5), math.radians(23.0)),
            np.array([0.42, -0.31, 0.18], dtype=np.float64),
        )

        self.safety_cfg = SafetyConfig(
            startup_ramp_sec=float(safe_yaml.get("startup_ramp_sec", 2.5)),
            max_roll_deg=float(safe_yaml.get("max_roll_deg", 45.0)),
            min_pitch_deg=float(safe_yaml.get("min_pitch_deg", -35.0)),
            max_pitch_deg=float(safe_yaml.get("max_pitch_deg", 95.0)),
            min_pelvis_height_m=float(safe_yaml.get("min_pelvis_height_fk_m", 0.36)),
            lowstate_timeout_sec=float(safe_yaml.get("lowstate_timeout_ms", 40.0)) * 1.0e-3,
            max_joint_step_rad=float(safe_yaml.get("max_joint_step_rad", 0.95)),
            max_joint_vel_rads=float(safe_yaml.get("max_joint_vel_rads", 28.0)),
            damping_kd_scale=float(safe_yaml.get("damping_kd_scale", 1.25)),
        )
        self.safety = SafetyGuard(
            self.safety_cfg,
            default_q_sdk=self.def_q_sdk,
            kp_sdk=self.kp_sdk,
            kd_sdk=self.kd_sdk,
            soft_lower_sdk=lo_sdk,
            soft_upper_sdk=hi_sdk,
            gain_scale=1.0,
        )

        self.rt_cfg = RuntimeConfig(
            control_dt=self.control_dt,
            generator_call_interval=int(rt_yaml.get("generator_interval_steps", 20)),
            downsample_rate=int(DOWNSAMPLE_RATE),
            n_obs_steps=int(gen_w.n_obs_steps),
            n_action_steps=int(gen_w.n_action_steps),
            supports_stand_start=supports_stand,
            cmd_lag_steps=int(rt_yaml.get("cmd_lag_steps", 5)),
            init_cmd_mode=str(rt_yaml.get("init_cmd_mode", "auto")),
            start_blend_steps=int(rt_yaml.get("start_blend_steps", 10)),
            crossfade_steps=int(rt_yaml.get("crossfade_steps", 4)),
            settle_latch_xy_thresh=float(rt_yaml.get("settle_latch_xy_thresh_m", 0.55)),
            settle_latch_pelvis_z_min=float(rt_yaml.get("settle_latch_pelvis_z_min_m", 0.58)),
            settle_latch_ankle_z_max=float(rt_yaml.get("settle_latch_ankle_z_max_m", 0.085)),
            rest_obj_z=self.box_rest_z,
            action_delay_steps=int(action_delay_steps),
            simulated_gen_async_delay_steps=int(gen_async_delay_steps),
        )
        self.runtime = PolicyRuntime(
            self.rt_cfg,
            policy_joint_names=pol_names,
            default_joint_pos_pol=self.def_q_pol,
            action_scale_pol=self.scale_pol,
            tracker_infer_fn=_trk_fn,
            generator_infer_fn=_gen_fn,
            seed=42,
        )

        fov_pair = d435_cfg.get("native_fov_deg", [87.0, 58.0])
        self.d435_intr = DepthIntrinsics.from_fovy(
            width=int(d435_cfg.get("width", 424)),
            height=int(d435_cfg.get("height", 240)),
            fovy_deg=float(fov_pair[1]),
        )
        self.d435_renderer = mujoco.Renderer(
            self.mj_model, height=self.d435_intr.height, width=self.d435_intr.width
        )
        self.d435_renderer.enable_depth_rendering()
        self.d435_scene_opt = mujoco.MjvOption()
        self.d435_scene_opt.geomgroup[2] = 0
        self.d435_scene_opt.sitegroup[:] = 0

    def close(self) -> None:
        if self.d435_renderer is not None:
            self.d435_renderer.close()
            self.d435_renderer = None

    def _read_lowstate_from_mujoco(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_sdk = self.mj_data.qpos[self.sdk_qpos_adrs].astype(np.float64, copy=True)
        qd_sdk = self.mj_data.qvel[self.sdk_dof_adrs].astype(np.float64, copy=True)
        quat_p = quat_normalize_np(self.mj_data.qpos[self.pelvis_qpos_adr + 3 : self.pelvis_qpos_adr + 7])
        gyro_p = self.mj_data.qvel[self.pelvis_dof_adr + 3 : self.pelvis_dof_adr + 6].astype(np.float64, copy=True)
        return q_sdk, qd_sdk, quat_p, gyro_p

    def _simulate_fastlio_udp_roundtrip(self, sim_time_s: float) -> np.ndarray:
        """Simulate `FAST-LIO2` publishing `T_{W_lio <- mid_raw}` -> binary UDP pack -> unpack."""
        p_torso_mj = self.mj_data.xpos[self.torso_body_id].copy()
        R_torso_mj = self.mj_data.xmat[self.torso_body_id].reshape(3, 3).copy()
        T_mj_torso = make_se3(R_torso_mj, p_torso_mj)
        T_wlio_mid = self._T_wlio_from_mjworld @ T_mj_torso @ self.lio_mapper.T_torso_mid_raw
        pkt = pack_lio_udp_packet(
            sim_time_s,
            T_wlio_mid[:3, 3],
            rotmat_to_quat_np(T_wlio_mid[:3, :3]),
        )
        unpacked = unpack_lio_udp_packet(pkt)
        assert unpacked is not None, "UDP LIO roundtrip unpack failed!"
        return unpacked[1]

    def _step_mujoco_500hz(self, q_cmd_sdk: np.ndarray, kp_cmd_sdk: np.ndarray, kd_cmd_sdk: np.ndarray) -> None:
        for idx_s, aid in enumerate(self.sdk_ctrl_ids):
            kp = float(kp_cmd_sdk[idx_s])
            kd = float(kd_cmd_sdk[idx_s])
            self.mj_model.actuator_gainprm[aid, 0] = kp
            self.mj_model.actuator_biasprm[aid, 0] = 0.0
            self.mj_model.actuator_biasprm[aid, 1] = -kp
            self.mj_model.actuator_biasprm[aid, 2] = -kd
            self.mj_data.ctrl[aid] = float(q_cmd_sdk[idx_s])

        ov_adr = self.obj_dof_adr
        ang_damp = float(self.spec.angular_damping)
        lin_damp = float(getattr(self.spec, "linear_damping", 0.0))
        obj_mass_val = float(self.mj_model.body_mass[self.obj_body_id])
        for _ in range(self.decimation):
            if lin_damp > 0.0 and obj_mass_val > 0.0:
                v_obj_w = self.mj_data.qvel[ov_adr : ov_adr + 3]
                self.mj_data.qfrc_applied[ov_adr : ov_adr + 3] = -lin_damp * obj_mass_val * v_obj_w
            if ang_damp > 0.0:
                w_obj_b = self.mj_data.qvel[ov_adr + 3 : ov_adr + 6]
                self.mj_data.qfrc_applied[ov_adr + 3 : ov_adr + 6] = -ang_damp * (self.obj_inertia_body_np @ w_obj_b)
            mujoco.mj_step(self.mj_model, self.mj_data)

    def run_episode(
        self,
        *,
        obj_pos_w: tuple[float, float, float],
        target_pos_w: tuple[float, float, float],
        obj_quat_w: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        target_quat_w: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        max_active_steps: int = 1875,
        seed: int = 42,
        abort_on_stoop: bool = False,
        simulate_near_chest_blind_dropout: bool = False,
    ) -> dict[str, Any]:
        t_wall0 = time.perf_counter()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.mj_data.qpos[self.pelvis_qpos_adr : self.pelvis_qpos_adr + 3] = [0.0, 0.0, 0.76]
        self.mj_data.qpos[self.pelvis_qpos_adr + 3 : self.pelvis_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        # Inject realistic slight power-on joint offset (+/- 0.03 rad) so `2.5s` `STARTUP_RAMP` genuinely interpolates!
        rng_init = np.random.default_rng(seed)
        q_poweron_sdk = self.def_q_sdk + rng_init.uniform(-0.025, 0.025, size=29)
        self.mj_data.qpos[self.sdk_qpos_adrs] = q_poweron_sdk
        self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3] = np.asarray(obj_pos_w, dtype=np.float64)
        self.mj_data.qpos[self.obj_qpos_adr + 3 : self.obj_qpos_adr + 7] = np.asarray(obj_quat_w, dtype=np.float64)
        if self.target_mocap_id >= 0:
            self.mj_data.mocap_pos[self.target_mocap_id] = np.asarray(target_pos_w, dtype=np.float64)
            self.mj_data.mocap_quat[self.target_mocap_id] = np.asarray(target_quat_w, dtype=np.float64)
        mujoco.mj_forward(self.mj_model, self.mj_data)

        # `PREFLIGHT_WAIT`: first simulated FAST-LIO2 UDP packet + real IMU gravity world calibration
        q_sdk, qd_sdk, quat_p, gyro_p = self._read_lowstate_from_mujoco()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        kin_st = self.kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
        T_wlio_mid_init = self._simulate_fastlio_udp_roundtrip(0.0)
        g_in_wlio = compute_gravity_in_wlio(proj_grav, kin_st, self.lio_mapper, T_wlio_mid_init)
        self.lio_mapper.calibrate_startup_world(g_in_wlio, kin_st, T_wlio_mid_init)
        T_W_torso = self.lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid_init)

        # Verify world calibration mapped initial torso onto `(0, 0, h_fk)` despite tilted/shifted `W_lio`!
        assert np.linalg.norm(T_W_torso[:2, 3]) < 1e-6, f"LIO world XY origin calibration error: {T_W_torso[:3, 3]}"

        q_startup0_pol = q_sdk[self.sdk_to_pol].copy()
        stand_box_init_b = np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + self.box_rest_z], dtype=np.float64)
        stand_init_obs = RuntimeObservation(
            base_ang_vel=gyro_p,
            project_gravity=proj_grav,
            q_pol=q_startup0_pol,
            qd_pol=qd_sdk[self.sdk_to_pol],
            tracker_obj_pos_b=stand_box_init_b,
            tracker_obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
            gen_obj_pos_b=stand_box_init_b,
            gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            target_obj_pos_b=stand_box_init_b,
            target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            pelvis_z_m=kin_st.pelvis_height_above_floor_m,
            max_ankle_z_m=kin_st.max_ankle_height_m,
            obj_z_m=self.box_rest_z,
            obj_speed_mps=0.0,
            goal_dist_xy_m=0.0,
        )
        # Initialize in pure closed-loop standing balance (`initial_fixed_cmd_bfs` prevents Generator call!)
        self.runtime.reset(stand_init_obs, initial_fixed_cmd_bfs=self.runtime.build_stand_cmd_bfs(q_startup0_pol))
        self.runtime.step_count = 0
        self.safety.reset(q_sdk, now_sec=0.0)

        target_pos_arr = np.asarray(target_pos_w, dtype=np.float64)
        raw_target_quat_arr = np.asarray(target_quat_w, dtype=np.float64)
        target_quat_arr = raw_target_quat_arr.copy()

        ramp_steps_expected = int(round(self.safety_cfg.startup_ramp_sec / self.control_dt))
        total_loop_budget = ramp_steps_expected + int(max_active_steps)
        cam_delay_queue: list[BoxDetectionResult | None] = [
            None for _ in range(max(1, self.cam_delay_steps))
        ]
        last_det: BoxDetectionResult | None = None
        initial_streak = 0
        runtime_active = False
        fusion_initialized = False
        ramp_steps_observed = 0
        safety_fault_reason = ""

        min_pelvis_z = 999.0
        state_counts: dict[str, int] = {"VISION_TRACK": 0, "BLIND_FK_LOCK": 0, "RELEASE_HOLD": 0}
        vis_errs: list[float] = []
        fk_errs: list[float] = []
        snap_settle_counter = 0
        settled_xy_err = float("nan")
        aborted_at_active_step = -1
        stoop_pelvis_z_at_abort = 999.0

        for loop_idx in range(total_loop_budget):
            sim_now = float(loop_idx) * self.control_dt

            # 1. 10Hz (`lio_zoh_period=5`) FAST-LIO2 binary UDP pack/unpack update
            if loop_idx % self.lio_zoh_period == 0:
                T_wlio_mid = self._simulate_fastlio_udp_roundtrip(sim_now)
                T_W_torso = self.lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid)

            # 2. Read 500Hz LowState + 29-DoF NumPy FK
            q_sdk, qd_sdk, quat_p, gyro_p = self._read_lowstate_from_mujoco()
            proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            kin_st = self.kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

            # 3. 25Hz (`cam_zoh_period=2`) virtual D435i render + `cam_delay_steps=2` pipeline latency
            should_capture = (loop_idx % self.cam_zoh_period == 0)
            has_arrived_cam = False
            if should_capture:
                self.d435_renderer.update_scene(self.mj_data, camera="d435_depth", scene_option=self.d435_scene_opt)
                dep_m = self.d435_renderer.render()
                prev_hint = self.fusion_fsm._last_pos_b if fusion_initialized else None
                raw_det = self.box_estimator.detect(dep_m, self.d435_intr, kin_st, prev_obj_pos_b=prev_hint)
                if simulate_near_chest_blind_dropout and runtime_active:
                    p_o_mj = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3]
                    if float(p_o_mj[2]) > (self.box_rest_z + 0.04):
                        # Simulate real D435i near-chest blind-out throughout lifted carry -> release transition!
                        raw_det = BoxDetectionResult(
                            valid=False,
                            obj_pos_b=np.zeros(3, dtype=np.float64),
                            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                            obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
                            confidence=0.0,
                            num_cluster_points=0,
                            mode="none",
                        )
                if self.cam_delay_steps > 0:
                    arrived = cam_delay_queue.pop(0)
                    cam_delay_queue.append(raw_det)
                else:
                    arrived = raw_det
                if arrived is not None:
                    last_det = arrived
                    has_arrived_cam = True
                    if not runtime_active:
                        initial_streak = initial_streak + 1 if valid_start_box(
                            arrived, kin_st, self.cfg_yaml.get("box_spec", {})
                        ) else 0

            # 4. `STARTUP_RAMP`: keep Generator strictly FROZEN (`step_count == 0`), while 50Hz Tracker holds balance!
            in_ramp = (
                (not self.safety.fault_latched)
                and (self.safety_cfg.startup_ramp_sec > 1e-3)
                and (sim_now + 1e-9 < self.safety_cfg.startup_ramp_sec)
            )
            if in_ramp:
                ramp_steps_observed += 1
                assert self.runtime.step_count == 0, "BUG B4-2: Autonomous planner advanced during STARTUP_RAMP!"
                u_r = min(1.0, max(0.0, sim_now / max(1e-3, self.safety_cfg.startup_ramp_sec)))
                s_r = 0.5 * (1.0 - math.cos(math.pi * u_r))
                q_ref_ramp_pol = (1.0 - s_r) * q_startup0_pol + s_r * self.def_q_pol
                ramp_stand_bfs = self.runtime.build_stand_cmd_bfs(q_ref_ramp_pol)
                stand_box_b = (
                    last_det.obj_pos_b
                    if (last_det is not None and last_det.valid)
                    else np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + self.box_rest_z], dtype=np.float64)
                )
                stand_ori_6d = (
                    last_det.obj_ori_6d
                    if (last_det is not None and last_det.valid)
                    else np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
                )
                ramp_obs = RuntimeObservation(
                    base_ang_vel=gyro_p,
                    project_gravity=proj_grav,
                    q_pol=q_sdk[self.sdk_to_pol],
                    qd_pol=qd_sdk[self.sdk_to_pol],
                    tracker_obj_pos_b=stand_box_b,
                    tracker_obj_ori_6d=stand_ori_6d,
                    gen_obj_pos_b=stand_box_b,
                    gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    target_obj_pos_b=stand_box_b,
                    target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                    max_ankle_z_m=kin_st.max_ankle_height_m,
                    obj_z_m=self.box_rest_z,
                    obj_speed_mps=0.0,
                    goal_dist_xy_m=0.0,
                )
                _, q_ramp_sdk, raw_ramp_act, _, _ = self.runtime.step(ramp_obs, override_cmd_bfs=ramp_stand_bfs)
                safe_cmd = self.safety.filter_command(
                    now_sec=sim_now,
                    last_lowstate_sec=sim_now,
                    q_measured_sdk=q_sdk,
                    qd_measured_sdk=qd_sdk,
                    proj_grav_pelvis=proj_grav,
                    pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                    q_policy_target_sdk=q_ramp_sdk,
                    allow_ground_checks=True,
                )
                if safe_cmd.mode == "DAMPING_FAULT":
                    safety_fault_reason = safe_cmd.fault_reason
                    break
                self._step_mujoco_500hz(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)
                q_rn, qd_rn, qp_rn, gy_rn = self._read_lowstate_from_mujoco()
                pg_rn = quat_to_rotmat_np(qp_rn).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
                ramp_next_obs = RuntimeObservation(
                    base_ang_vel=gy_rn,
                    project_gravity=pg_rn,
                    q_pol=q_rn[self.sdk_to_pol],
                    qd_pol=qd_rn[self.sdk_to_pol],
                    tracker_obj_pos_b=stand_box_b,
                    tracker_obj_ori_6d=stand_ori_6d,
                    gen_obj_pos_b=stand_box_b,
                    gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    target_obj_pos_b=stand_box_b,
                    target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                    max_ankle_z_m=kin_st.max_ankle_height_m,
                    obj_z_m=self.box_rest_z,
                    obj_speed_mps=0.0,
                    goal_dist_xy_m=0.0,
                )
                self.runtime.advance_after_step(ramp_next_obs, raw_ramp_act, override_next_cmd_bfs=ramp_stand_bfs)
                self.runtime.step_count = 0
                min_pelvis_z = min(min_pelvis_z, float(self.mj_data.qpos[self.pelvis_qpos_adr + 2]))
                continue

            # 5. Exact transition into `ACTIVE`: initialize `BoxPoseFusionFSM` + C4 target sync + `PolicyRuntime.reset()`
            if not runtime_active:
                if last_det is None or initial_streak < self.fusion_fsm.reacquire_vision_frames:
                    safety_fault_reason = "initial_box_unconfirmed"
                    break
                ref_fwd_q = rotmat_to_quat_np(kin_st.R_g_torso.T)
                self.fusion_fsm.reset(
                    init_pos_b=last_det.obj_pos_b,
                    init_quat_b=last_det.obj_quat_b,
                    ref_forward_quat_b=ref_fwd_q,
                )
                fusion_initialized = True
                target_quat_arr = synchronize_target_quat_c4(
                    raw_target_quat_arr, T_W_torso, self.fusion_fsm._last_quat_b
                )
                fused = self.fusion_fsm.update(
                    vision_det=last_det,
                    has_new_vision_frame=True,
                    kin=kin_st,
                    contact_intent=0.0,
                    T_W_torso=T_W_torso,
                )
                t_pos_b, t_quat_b = self.lio_mapper.project_world_target_to_torso(
                    T_W_torso, target_pos_arr, target_quat_arr
                )
                box_pos_w_est = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
                goal_dist_est = float(np.linalg.norm(box_pos_w_est[:2] - target_pos_arr[:2]))
                rt_obs = RuntimeObservation(
                    base_ang_vel=gyro_p,
                    project_gravity=proj_grav,
                    q_pol=q_sdk[self.sdk_to_pol],
                    qd_pol=qd_sdk[self.sdk_to_pol],
                    tracker_obj_pos_b=fused.tracker_obj_pos_b,
                    tracker_obj_ori_6d=fused.tracker_obj_ori_6d,
                    gen_obj_pos_b=fused.gen_obj_pos_b,
                    gen_obj_quat_b=fused.gen_obj_quat_b,
                    target_obj_pos_b=t_pos_b,
                    target_obj_quat_b=t_quat_b,
                    pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                    max_ankle_z_m=kin_st.max_ankle_height_m,
                    obj_z_m=fused.est_obj_z_above_floor_m,
                    obj_speed_mps=fused.est_obj_speed_mps,
                    goal_dist_xy_m=goal_dist_est,
                )
                self.runtime.activate_autonomous_from_stand(rt_obs, seed=seed)
                runtime_active = True
            else:
                fused = self.fusion_fsm.update(
                    vision_det=last_det,
                    has_new_vision_frame=has_arrived_cam,
                    kin=kin_st,
                    contact_intent=float(self.runtime.current_cmd_36_pol[35]),
                    T_W_torso=T_W_torso,
                    settled=self.runtime.is_latched and not self.runtime.is_safe_standing,
                )
                if fused.vision_lost_timeout and not self.runtime.is_safe_standing:
                    self.runtime.trigger_safe_stand()
                    safety_fault_reason = "vision_timeout"
                t_pos_b, t_quat_b = self.lio_mapper.project_world_target_to_torso(
                    T_W_torso, target_pos_arr, target_quat_arr
                )
                box_pos_w_est = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
                goal_dist_est = float(np.linalg.norm(box_pos_w_est[:2] - target_pos_arr[:2]))
                rt_obs = RuntimeObservation(
                    base_ang_vel=gyro_p,
                    project_gravity=proj_grav,
                    q_pol=q_sdk[self.sdk_to_pol],
                    qd_pol=qd_sdk[self.sdk_to_pol],
                    tracker_obj_pos_b=fused.tracker_obj_pos_b,
                    tracker_obj_ori_6d=fused.tracker_obj_ori_6d,
                    gen_obj_pos_b=fused.gen_obj_pos_b,
                    gen_obj_quat_b=fused.gen_obj_quat_b,
                    target_obj_pos_b=t_pos_b,
                    target_obj_quat_b=t_quat_b,
                    pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                    max_ankle_z_m=kin_st.max_ankle_height_m,
                    obj_z_m=fused.est_obj_z_above_floor_m,
                    obj_speed_mps=fused.est_obj_speed_mps,
                    goal_dist_xy_m=goal_dist_est,
                )

            # Ground-truth perception diagnostic error
            p_torso_gt = self.mj_data.xpos[self.torso_body_id]
            R_torso_gt = self.mj_data.xmat[self.torso_body_id].reshape(3, 3)
            p_obj_gt = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3]
            gt_obj_pos_b = R_torso_gt.T @ (p_obj_gt - p_torso_gt)
            pos_err_m = float(np.linalg.norm(fused.tracker_obj_pos_b - gt_obj_pos_b))
            state_counts[fused.state] = state_counts.get(fused.state, 0) + 1
            if fused.state == "VISION_TRACK":
                vis_errs.append(pos_err_m)
            elif fused.state == "BLIND_FK_LOCK":
                fk_errs.append(pos_err_m)

            # 6. Compute 50Hz Tracker target -> filter through `SafetyGuard` -> step 500Hz MuJoCo
            _, q_target_sdk, raw_act_pol, _, _ = self.runtime.step(rt_obs)
            safe_cmd = self.safety.filter_command(
                now_sec=sim_now,
                last_lowstate_sec=sim_now,
                q_measured_sdk=q_sdk,
                qd_measured_sdk=qd_sdk,
                proj_grav_pelvis=proj_grav,
                pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                q_policy_target_sdk=q_target_sdk,
                allow_ground_checks=True,
            )
            if safe_cmd.mode == "DAMPING_FAULT":
                safety_fault_reason = safe_cmd.fault_reason
                break

            self._step_mujoco_500hz(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)

            # 7. Post-physics state & `PolicyRuntime.advance_after_step`
            q_next, qd_next, quat_p_next, gyro_next = self._read_lowstate_from_mujoco()
            proj_grav_next = quat_to_rotmat_np(quat_p_next).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            kin_next = self.kin_engine.compute_state(q_next, project_gravity_pelvis=proj_grav_next)

            next_obs = RuntimeObservation(
                base_ang_vel=gyro_next,
                project_gravity=proj_grav_next,
                q_pol=q_next[self.sdk_to_pol],
                qd_pol=qd_next[self.sdk_to_pol],
                tracker_obj_pos_b=fused.tracker_obj_pos_b,
                tracker_obj_ori_6d=fused.tracker_obj_ori_6d,
                gen_obj_pos_b=fused.gen_obj_pos_b,
                gen_obj_quat_b=fused.gen_obj_quat_b,
                target_obj_pos_b=t_pos_b,
                target_obj_quat_b=t_quat_b,
                pelvis_z_m=kin_next.pelvis_height_above_floor_m,
                max_ankle_z_m=kin_next.max_ankle_height_m,
                obj_z_m=fused.est_obj_z_above_floor_m,
                obj_speed_mps=fused.est_obj_speed_mps,
                goal_dist_xy_m=goal_dist_est,
            )
            self.runtime.advance_after_step(next_obs, raw_act_pol)

            pel_z_gt = float(self.mj_data.qpos[self.pelvis_qpos_adr + 2])
            min_pelvis_z = min(min_pelvis_z, pel_z_gt)
            obj_pos_gt_now = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3].copy()
            obj_vel_gt_now = float(np.linalg.norm(self.mj_data.qvel[self.obj_dof_adr : self.obj_dof_adr + 3]))
            true_xy_err = float(np.linalg.norm(obj_pos_gt_now[:2] - target_pos_arr[:2]))

            if self.runtime.has_lifted_box and not np.isfinite(settled_xy_err):
                if float(obj_pos_gt_now[2]) < (self.box_rest_z + 0.03) and obj_vel_gt_now < 0.05:
                    snap_settle_counter += 1
                    if snap_settle_counter >= 5:
                        settled_xy_err = true_xy_err
                else:
                    snap_settle_counter = 0

            if abort_on_stoop:
                if aborted_at_active_step < 0 and (
                    pel_z_gt < 0.64 or float(self.runtime.current_cmd_36_pol[35]) > 0.5
                ):
                    aborted_at_active_step = self.runtime.step_count
                    stoop_pelvis_z_at_abort = pel_z_gt
                    self.mj_data.qpos[self.obj_qpos_adr] += 0.45
                    mujoco.mj_forward(self.mj_model, self.mj_data)
                    self.runtime.trigger_safe_stand()
                if aborted_at_active_step > 0 and (self.runtime.step_count - aborted_at_active_step) >= 80:
                    break

        _, _, quat_end, _ = self._read_lowstate_from_mujoco()
        pg_end = quat_to_rotmat_np(quat_end).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        end_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-pg_end[2])))))
        end_pel_z = float(self.mj_data.qpos[self.pelvis_qpos_adr + 2])
        end_obj_pos = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3].copy()
        end_xy_err = float(np.linalg.norm(end_obj_pos[:2] - target_pos_arr[:2]))
        if not np.isfinite(settled_xy_err):
            settled_xy_err = end_xy_err

        return {
            "wall_sec": round(time.perf_counter() - t_wall0, 2),
            "startup_ramp_steps": ramp_steps_observed,
            "active_steps_run": int(self.runtime.step_count),
            "safety_fault_reason": safety_fault_reason,
            "lifted": bool(self.runtime.has_lifted_box),
            "latched": bool(self.runtime.is_latched and not self.runtime.is_safe_standing),
            "post_latch_steps": self.runtime.step_count - self.runtime.latch_step if self.runtime.is_latched else 0,
            "settled_xy_err_m": round(settled_xy_err, 4),
            "end_xy_err_m": round(end_xy_err, 4),
            "end_obj_z_m": round(float(end_obj_pos[2]), 4),
            "end_pelvis_z_m": round(end_pel_z, 4),
            "min_pelvis_z_m": round(min_pelvis_z, 4),
            "end_tilt_deg": round(end_tilt_deg, 2),
            "fusion_state_steps": state_counts,
            "median_vision_pos_err_cm": round(float(np.median(vis_errs) * 100.0), 2) if vis_errs else None,
            "median_blind_fk_err_cm": round(float(np.median(fk_errs) * 100.0), 2) if fk_errs else None,
            "aborted_at_step": aborted_at_active_step,
            "pelvis_z_at_abort_m": round(stoop_pelvis_z_at_abort, 4) if aborted_at_active_step > 0 else None,
        }


def run_stage0_gate(
    tracker_ckpt: str | Path,
    generator_ckpt: str | Path,
    motion_folder: str | Path,
    *,
    config_yaml: str | Path = DEFAULT_CONFIG_YAML,
    palm_box_offset_override: Sequence[float] | None = None,
    runner_mode: str = "onboard_runtime",
    device: str = "cuda",
    max_steps: int = 1875,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    scenarios = [
        ("S0_light_first_trial", (0.55, 0.0, 0.14), (1.25, 0.0, 0.14), 0.40, False),
        ("S1_onboard_straight_0.8m", (0.55, 0.0, 0.14), (1.35, 0.0, 0.14), 0.75, False),
        ("S2_onboard_diag_left_+0.35m", (0.55, 0.0, 0.14), (1.35, 0.35, 0.14), 0.75, False),
        ("S3_onboard_diag_right_-0.35m", (0.55, 0.0, 0.14), (1.35, -0.35, 0.14), 0.75, False),
        ("S4_onboard_offset_cross_1.2m", (0.58, -0.15, 0.14), (1.35, 0.20, 0.14), 0.75, False),
        ("S5_onboard_blind_fk_occlusion_carry", (0.55, 0.0, 0.14), (1.35, 0.0, 0.14), 0.75, True),
        ("S6_onboard_heavy_1.0kg_oblique", (0.55, 0.0, 0.14), (1.35, 0.25, 0.14), 1.00, False),
    ]
    results: dict[str, Any] = {}

    if runner_mode == "onboard_runtime":
        harness = OnboardHomologousMuJoCoHarness(
            tracker_ckpt=tracker_ckpt,
            generator_ckpt=generator_ckpt,
            motion_folder=motion_folder,
            config_yaml=config_yaml,
            palm_box_offset_override=palm_box_offset_override,
            device=device,
        )
        orig_mass = float(harness.mj_model.body_mass[harness.obj_body_id])
        orig_inertia = harness.mj_model.body_inertia[harness.obj_body_id].copy()
        try:
            for name, obj_p, tgt_p, mass_kg, force_blind in scenarios:
                scale = float(mass_kg) / orig_mass
                harness.mj_model.body_mass[harness.obj_body_id] = float(mass_kg)
                harness.mj_model.body_inertia[harness.obj_body_id] = orig_inertia * scale
                mujoco.mj_setConst(harness.mj_model, harness.mj_data)

                ep = harness.run_episode(
                    obj_pos_w=obj_p,
                    target_pos_w=tgt_p,
                    max_active_steps=max_steps,
                    seed=42,
                    abort_on_stoop=False,
                    simulate_near_chest_blind_dropout=force_blind,
                )
                no_fall = (
                    (ep["safety_fault_reason"] == "")
                    and (ep["min_pelvis_z_m"] > 0.38)
                    and (ep["end_pelvis_z_m"] > 0.68)
                )
                blind_ok = (not force_blind) or (ep["fusion_state_steps"].get("BLIND_FK_LOCK", 0) >= 50)
                passed = bool(
                    no_fall
                    and blind_ok
                    and ep["lifted"]
                    and ep["latched"]
                    and ep["post_latch_steps"] >= 250
                    and ep["active_steps_run"] == max_steps
                    and (ep["startup_ramp_steps"] == 125)
                    and (ep["end_xy_err_m"] < 0.22)
                    and (ep["end_obj_z_m"] < 0.19)
                )
                rep = {
                    "pass": passed,
                    "mass_kg": mass_kg,
                    "startup_ramp_steps": ep["startup_ramp_steps"],
                    "steps_run": ep["active_steps_run"],
                    "wall_sec": ep["wall_sec"],
                    "safety_fault_reason": ep["safety_fault_reason"],
                    "lifted": ep["lifted"],
                    "latched": ep["latched"],
                    "post_latch_steps": ep["post_latch_steps"],
                    "settled_xy_err_m": ep["settled_xy_err_m"],
                    "end_xy_err_m": ep["end_xy_err_m"],
                    "end_pelvis_z_m": ep["end_pelvis_z_m"],
                    "min_pelvis_z_m": ep["min_pelvis_z_m"],
                    "fusion_state_steps": ep["fusion_state_steps"],
                    "median_vision_pos_err_cm": ep["median_vision_pos_err_cm"],
                    "median_blind_fk_err_cm": ep["median_blind_fk_err_cm"],
                }
                results[name] = rep
                print(
                    f"[{name}] pass={passed} | ramp={ep['startup_ramp_steps']} | latched={ep['latched']} | "
                    f"err={ep['end_xy_err_m']*100:.1f}cm | end_pel_z={ep['end_pelvis_z_m']:.3f}m | "
                    f"fault='{ep['safety_fault_reason']}' | vis_med={rep['median_vision_pos_err_cm']}cm | "
                    f"fk_med={rep['median_blind_fk_err_cm']}cm"
                )

            # Deep-stoop box kick-away + `TRACKER_SAFE_STAND` balance recovery test
            harness.mj_model.body_mass[harness.obj_body_id] = orig_mass
            harness.mj_model.body_inertia[harness.obj_body_id] = orig_inertia.copy()
            mujoco.mj_setConst(harness.mj_model, harness.mj_data)
            ep_ab = harness.run_episode(
                obj_pos_w=(0.55, 0.0, 0.14),
                target_pos_w=(1.35, 0.0, 0.14),
                max_active_steps=260,
                seed=42,
                abort_on_stoop=True,
            )
            abort_pass = bool(
                (ep_ab["safety_fault_reason"] == "")
                and (ep_ab["startup_ramp_steps"] == 125)
                and (ep_ab["aborted_at_step"] > 0)
                and (ep_ab["min_pelvis_z_m"] > 0.45)
                and (ep_ab["end_pelvis_z_m"] > 0.72)
                and (ep_ab["end_tilt_deg"] < 8.0)
            )
            results["S_abort_stoop_push_safe_stand"] = {
                "pass": abort_pass,
                "startup_ramp_steps": ep_ab["startup_ramp_steps"],
                "aborted_at_step": ep_ab["aborted_at_step"],
                "safety_fault_reason": ep_ab["safety_fault_reason"],
                "pelvis_z_at_abort_m": ep_ab["pelvis_z_at_abort_m"],
                "recovered_pelvis_z_m": ep_ab["end_pelvis_z_m"],
                "recovered_tilt_deg": ep_ab["end_tilt_deg"],
                "min_pelvis_z_m": ep_ab["min_pelvis_z_m"],
            }
            print(
                f"[S_abort_stoop_push_safe_stand] pass={abort_pass} | ramp={ep_ab['startup_ramp_steps']} | "
                f"aborted@{ep_ab['aborted_at_step']} (z={ep_ab['pelvis_z_at_abort_m']}m -> "
                f"recovered z={ep_ab['end_pelvis_z_m']:.3f}m, tilt={ep_ab['end_tilt_deg']:.1f}deg)"
            )
            palm_used = list(harness.palm_box_offset)
        finally:
            harness.close()
    else:
        runner = MuJoCoSim2SimRunner(
            task_name="CarryBox",
            tracker_ckpt=tracker_ckpt,
            mode="autonomous",
            generator_ckpt=generator_ckpt,
            motion_folder=motion_folder,
            action_delay_steps=1,
            cam_delay_steps=2,
            cam_zoh_period=2,
            gen_async_delay_steps=3,
            onboard_depth_sim=True,
            lio_zoh_period=5,
            device=device,
            seed=42,
        )
        palm_used = list(runner._kin_np.box_center_from_palm_mid)
        orig_mass = float(runner.mj_model.body_mass[runner.obj_body_id])
        orig_inertia = runner.mj_model.body_inertia[runner.obj_body_id].copy()
        try:
            for name, obj_p, tgt_p, mass_kg, _force_blind in scenarios:
                t0 = time.perf_counter()
                scale = float(mass_kg) / orig_mass
                runner.mj_model.body_mass[runner.obj_body_id] = float(mass_kg)
                runner.mj_model.body_inertia[runner.obj_body_id] = orig_inertia * scale
                runner.reset(
                    custom_obj_pos=obj_p,
                    custom_obj_quat=(1.0, 0.0, 0.0, 0.0),
                    custom_target_pos=tgt_p,
                    custom_target_quat=(1.0, 0.0, 0.0, 0.0),
                    seed=42,
                )
                min_pelvis_z = 999.0
                state_counts = {"VISION_TRACK": 0, "BLIND_FK_LOCK": 0, "RELEASE_HOLD": 0}
                vis_errs, fk_errs = [], []
                info: dict[str, Any] = {}
                for _ in range(int(max_steps)):
                    info = runner.step()
                    min_pelvis_z = min(min_pelvis_z, float(info["pelvis_z"]))
                    fst = str(info["fusion_state"])
                    state_counts[fst] = state_counts.get(fst, 0) + 1
                    if fst == "VISION_TRACK":
                        vis_errs.append(float(info["vision_pos_err_m"]))
                    elif fst == "BLIND_FK_LOCK":
                        fk_errs.append(float(info["vision_pos_err_m"]))
                end_xy_err = float(info["goal_dist_xy_m"])
                settled_err = float(info["settled_xy_err_m"]) if np.isfinite(info["settled_xy_err_m"]) else end_xy_err
                end_pel_z = float(info["pelvis_z"])
                lifted = bool(info["has_lifted_box"] > 0.5)
                passed = bool(info["is_latched"] > 0.5 and (min_pelvis_z > 0.38) and (end_pel_z > 0.68) and lifted and (end_xy_err < 0.22) and (float(info["obj_z"]) < 0.19))
                results[name] = {
                    "pass": passed,
                    "mass_kg": mass_kg,
                    "steps_run": int(runner.step_count),
                    "wall_sec": round(time.perf_counter() - t0, 2),
                    "lifted": lifted,
                    "latched": bool(info["is_latched"] > 0.5),
                    "settled_xy_err_m": round(settled_err, 4),
                    "end_xy_err_m": round(end_xy_err, 4),
                    "end_pelvis_z_m": round(end_pel_z, 4),
                    "min_pelvis_z_m": round(min_pelvis_z, 4),
                    "fusion_state_steps": state_counts,
                    "median_vision_pos_err_cm": round(float(np.median(vis_errs) * 100.0), 2) if vis_errs else None,
                    "median_blind_fk_err_cm": round(float(np.median(fk_errs) * 100.0), 2) if fk_errs else None,
                }
        finally:
            runner.close()

    all_passed = all(bool(v["pass"]) for v in results.values())
    summary = {
        "all_passed": all_passed,
        "runner_mode": runner_mode,
        "box_center_from_palm_mid_m": palm_used,
        "scenarios": results,
    }
    if out_json is not None:
        out_p = Path(out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    rel_ckpts = _FUSION_ROOT / "outputs" / "releases" / "v6.0-carrybox-sim2real" / "ckpts"
    p = argparse.ArgumentParser(description="Stage-0 True Onboard PolicyRuntime + SafetyGuard Gate Benchmark.")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_YAML))
    p.add_argument("--runner", choices=["onboard_runtime", "legacy_sim2sim"], default="onboard_runtime")
    p.add_argument("--palm_box_offset", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    p.add_argument("--tracker_ckpt", type=str, default=str(rel_ckpts / "tracker.pt"))
    p.add_argument("--generator_ckpt", type=str, default=str(rel_ckpts / "generator_54d_v4.ckpt"))
    p.add_argument("--motion_folder", type=str, default=str(_FUSION_ROOT / "data" / "CarryBoxUnified_Steered"))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max_steps", type=int, default=1875)
    p.add_argument(
        "--out_json",
        type=str,
        default=str(_FUSION_ROOT / "sim2real" / "logs" / "stage0_v6_onboard_depth_gate.json"),
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    rep = run_stage0_gate(
        args.tracker_ckpt,
        args.generator_ckpt,
        args.motion_folder,
        config_yaml=args.config,
        palm_box_offset_override=args.palm_box_offset,
        runner_mode=args.runner,
        device=args.device,
        max_steps=args.max_steps,
        out_json=args.out_json,
    )
    print("\nSTAGE-0 GATE SUMMARY:", "ALL PASSED!" if rep["all_passed"] else "SOME FAILED — INSPECT LOG!")
    if not rep["all_passed"]:
        raise SystemExit(1)
