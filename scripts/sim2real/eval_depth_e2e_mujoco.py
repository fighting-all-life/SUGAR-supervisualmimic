"""Phase 6 Benchmark: End-to-End Depth Perceptive G1 CarryBox in 500Hz MuJoCo.

Evaluates the unified SuperVisualMimic-style E2E depth pipeline with **ZERO `DepthBoxEstimator`**
and **ZERO `BoxPoseFusionFSM`**:
1. Virtual D435i (`424x240`, `87°x58°`) offscreen MuJoCo depth -> optional RealSense D435i `DepthNoise`
   -> `FrameBuffer.nearest(sim_now - cam_target_age_s)` (`50 ms` fixed-age lookup, `cam_zoh_period=2`)
   -> `DepthProcessor` (`424x240 -> 58x87` median resampling, `[-0.5, +0.5]`).
2. `58x87` depth feeds DIRECTLY into:
   - 2.5 Hz `Depth Diffusion Generator` (`GeneratorWrapper(use_depth=True)`)
   - 50 Hz `StandaloneDepthTrackerPolicy` (10-step pure-proprio ring + `cmd_36` + `58x87` depth)
3. Mid-360 `FAST-LIO2` (`Mid360WorldMapper` + binary UDP pack/unpack from non-identity tilted `W_lio`)
   is used SOLELY to project the abstract world target pose `(target_pos_w, target_quat_w)` into torso frame.
4. Supports full robustness suite: `S1~S4`, `S6_delay`, `S7_oob_size_small` (`0.88x`), `S7_oob_size_large` (`1.12x`),
   and `S8_clutter` (extra distractor boxes in the camera field of view).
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
)
from scripts.sim2real.depth_box_perception import DepthIntrinsics, Mid360WorldMapper  # noqa: E402
from scripts.sim2real.depth_processor import (  # noqa: E402
    DEFAULT_G1_POLICY_CAMERA,
    DepthProcessor,
    FrameBuffer,
    RawDepthIntrinsics,
    TimedDepthFrame,
)
from scripts.sim2real.fastlio_udp_bridge import pack_lio_udp_packet, unpack_lio_udp_packet  # noqa: E402
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    G1NumpyKinematics,
    build_joint_permutation,
    make_se3,
    quat_normalize_np,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
    rpy_to_rotmat_np,
)
from scripts.sim2real.policy_runtime import PolicyRuntime, RuntimeConfig, RuntimeObservation  # noqa: E402
from scripts.sim2real.safety_guard import SafetyConfig, SafetyGuard  # noqa: E402
from scripts.sim2sim.policy_runner import load_tracker_checkpoint  # noqa: E402
from scripts.sim2sim.scene_builder import build_mujoco_scene_xml  # noqa: E402
from sugar_il.wrapper.sugar_il_wrapper import DOWNSAMPLE_RATE, GeneratorObs, GeneratorWrapper  # noqa: E402
from sugar_rl.supermimic.depth_camera import DepthNoise, DepthNoiseCfg, G1DepthCameraCfg  # noqa: E402
from sugar_rl.supermimic.networks import StandaloneDepthTrackerPolicy  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params  # noqa: E402


def _yaw_quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    r = 0.5 * math.radians(float(yaw_deg))
    return (math.cos(r), 0.0, 0.0, math.sin(r))


def _inject_clutter_boxes_into_xml(xml_path: Path, n_clutter: int = 3) -> Path:
    """Create a sibling XML with `n_clutter` movable mocap clutter boxes parked underground by default."""
    text = xml_path.read_text(encoding="utf-8")
    clutter_xml = []
    for i in range(n_clutter):
        clutter_xml.append(
            f'    <body name="clutter_box_{i}" mocap="true" pos="0 0 -5.0">'
            f'<geom name="clutter_geom_{i}" type="box" size="0.16 0.14 0.14" '
            f'contype="0" conaffinity="0" rgba="0.55 0.45 0.35 1"/></body>'
        )
    insert_block = "\n".join(clutter_xml) + "\n  </worldbody>"
    if "</worldbody>" not in text:
        raise ValueError(f"Unexpected MuJoCo XML without </worldbody>: {xml_path}")
    out_xml = xml_path.with_name(xml_path.stem + "_e2e_clutter.xml")
    out_xml.write_text(text.replace("</worldbody>", insert_block, 1), encoding="utf-8")
    return out_xml


class DepthE2EMuJoCoHarness:
    """500Hz MuJoCo E2E Depth Evaluator (`StandaloneDepthTrackerPolicy` + `Depth Generator`, ZERO pose estimator)."""

    def __init__(
        self,
        tracker_ckpt: str | Path,
        generator_ckpt: str | Path | None,
        motion_folder: str | Path,
        *,
        config_yaml: str | Path = DEFAULT_CONFIG_YAML,
        device: str = "cuda",
        action_delay_steps: int = 1,
        cam_zoh_period: int = 2,
        cam_target_age_s: float = 0.05,
        gen_async_delay_steps: int = 3,
        lio_zoh_period: int = 5,
        add_depth_noise: bool = True,
        rtc_mode: str = "inpaint",
        rtc_overlap_steps: int = 4,
        rtc_delay_steps: int = 0,
        rtc_delay_50hz: int = -1,
        rtc_guidance_weight: float = 1.0,
    ) -> None:
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.cfg_yaml = load_onboard_yaml_config(config_yaml)
        self.sim_dt = 0.002
        self.control_dt = 0.02
        self.decimation = int(round(self.control_dt / self.sim_dt))
        self.cam_zoh_period = max(1, int(cam_zoh_period))
        self.cam_target_age_s = max(0.0, float(cam_target_age_s))
        self.lio_zoh_period = max(1, int(lio_zoh_period))
        self.add_depth_noise = bool(add_depth_noise)

        base_xml, self.spec, _ = build_mujoco_scene_xml(
            task_name="CarryBox",
            sim_dt=self.sim_dt,
            motion_folder=motion_folder,
        )
        self.xml_path = _inject_clutter_boxes_into_xml(base_xml, n_clutter=3)
        self.mj_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mj_data = mujoco.MjData(self.mj_model)

        self.pelvis_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.obj_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "obj")
        self._orig_obj_mass = float(self.mj_model.body_mass[self.obj_body_id])
        self._orig_obj_inertia = np.asarray(self.mj_model.body_inertia[self.obj_body_id], dtype=np.float64).copy()
        self._orig_obj_ipos = np.asarray(self.mj_model.body_ipos[self.obj_body_id], dtype=np.float64).copy()
        self.obj_geom_ids = [
            gid for gid in range(self.mj_model.ngeom) if int(self.mj_model.geom_bodyid[gid]) == self.obj_body_id
        ]
        self._orig_obj_geom_sizes = {gid: self.mj_model.geom_size[gid].copy() for gid in self.obj_geom_ids}
        self.clutter_mocap_ids = [
            int(self.mj_model.body_mocapid[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, f"clutter_box_{i}")])
            for i in range(3)
        ]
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

        # Load StandaloneDepthTrackerPolicy (or extract from MultiEncoderDepthPolicy)
        trk_b = load_tracker_checkpoint(tracker_ckpt, device=self.device)
        if not isinstance(trk_b.policy, StandaloneDepthTrackerPolicy):
            raise ValueError(f"Expected StandaloneDepthTrackerPolicy/MultiEncoderDepthPolicy, got {type(trk_b.policy)}")
        history_len = int(trk_b.policy.history_len)
        depth_in_channels = int(getattr(trk_b.policy, "depth_in_channels", 1))
        depth_stack_stride = int(getattr(trk_b.policy, "depth_stack_stride", 4))

        gen_w = (
            GeneratorWrapper.load(str(generator_ckpt), device=str(self.device))
            if generator_ckpt is not None
            else None
        )
        supports_stand = bool(getattr(gen_w.cfg, "supports_stand_start", True)) if gen_w is not None else True

        safe_yaml = self.cfg_yaml.get("safety", {})
        box_cfg = self.cfg_yaml.get("box_spec", {})
        d435_cfg = self.cfg_yaml.get("sensors", {}).get("d435i_depth", {})
        lio_cfg = self.cfg_yaml.get("sensors", {}).get("mid360_fastlio2", {})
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
        def _depth_trk_fn(dep: np.ndarray, cmd: np.ndarray, prop: np.ndarray) -> np.ndarray:
            d_t = torch.as_tensor(dep, dtype=torch.float32, device=self.device).view(1, depth_in_channels, 58, 87)
            c_t = torch.as_tensor(cmd, dtype=torch.float32, device=self.device).view(1, 36)
            p_t = torch.as_tensor(prop, dtype=torch.float32, device=self.device).view(1, -1)
            return trk_b.policy.act_inference(d_t, c_t, p_t)[0].detach().cpu().numpy()

        self.rtc_mode = str(rtc_mode)
        self.rtc_overlap_steps = int(rtc_overlap_steps)
        self.rtc_delay_steps = int(rtc_delay_steps)
        self.rtc_delay_50hz = int(rtc_delay_50hz)
        self.rtc_guidance_weight = float(rtc_guidance_weight)

        def _depth_gen_fn(buf: dict[str, np.ndarray], sd: int | None) -> np.ndarray:
            assert gen_w is not None
            if sd is not None:
                torch.manual_seed(int(sd))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(sd))
            g_obs = GeneratorObs(**{k: torch.as_tensor(v, dtype=torch.float32, device=self.device) for k, v in buf.items()})
            prev_c = getattr(self, "runtime", None)
            prev_arr = prev_c.rtc_prev_chunk_bfs if prev_c is not None else None
            if self.rtc_mode != "off" and prev_arr is not None:
                prev_t = torch.as_tensor(prev_arr, dtype=torch.float32, device=self.device)
                return gen_w.predict_rtc(
                    g_obs,
                    prev_chunk_50hz=prev_t,
                    exec_advance_50hz=int(prev_c.rtc_exec_advance_steps),
                    rtc_mode=self.rtc_mode,
                    rtc_delay_steps=self.rtc_delay_steps,
                    rtc_delay_50hz=int(prev_c.effective_rtc_delay_50hz),
                    rtc_overlap_steps=self.rtc_overlap_steps,
                    rtc_guidance_weight=self.rtc_guidance_weight,
                ).detach().cpu().numpy()
            return gen_w.predict(g_obs).detach().cpu().numpy()

        self.box_rest_z = float(box_cfg.get("rest_center_z_m", 0.14))
        self.kin_engine = G1NumpyKinematics()
        self.lio_mapper = Mid360WorldMapper(
            inverted_roll_pi=bool(lio_cfg.get("physical_upside_down_roll_pi", True))
        )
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
            n_obs_steps=int(gen_w.n_obs_steps) if gen_w is not None else 1,
            n_action_steps=int(gen_w.n_action_steps) if gen_w is not None else 8,
            supports_stand_start=supports_stand,
            cmd_lag_steps=int(rt_yaml.get("cmd_lag_steps", 5)),
            init_cmd_mode="zero_stand",
            start_blend_steps=int(rt_yaml.get("start_blend_steps", 10)),
            crossfade_steps=int(rt_yaml.get("crossfade_steps", 2 if str(rtc_mode) != "off" else 4)),
            rtc_mode=str(rtc_mode),
            rtc_overlap_steps=int(rtc_overlap_steps),
            rtc_delay_steps=int(rtc_delay_steps),
            rtc_delay_50hz=int(rtc_delay_50hz),
            rtc_guidance_weight=float(rtc_guidance_weight),
            rest_obj_z=self.box_rest_z,
            action_delay_steps=int(action_delay_steps),
            simulated_gen_async_delay_steps=int(gen_async_delay_steps),
            perception_mode="e2e_depth",
            history_len=history_len,
            depth_in_channels=depth_in_channels,
            depth_stack_stride=depth_stack_stride,
        )
        self.runtime = PolicyRuntime(
            self.rt_cfg,
            policy_joint_names=pol_names,
            default_joint_pos_pol=self.def_q_pol,
            action_scale_pol=self.scale_pol,
            tracker_infer_fn=_depth_trk_fn,  # type: ignore[arg-type]
            generator_infer_fn=_depth_gen_fn if gen_w is not None else None,
            seed=42,
        )

        fov_pair = d435_cfg.get("native_fov_deg", [87.0, 58.0])
        self.d435_intr = DepthIntrinsics.from_fovy(
            width=int(d435_cfg.get("width", 424)),
            height=int(d435_cfg.get("height", 240)),
            fovy_deg=float(fov_pair[1]),
        )
        self.depth_processor = DepthProcessor(
            RawDepthIntrinsics(
                self.d435_intr.width,
                self.d435_intr.height,
                self.d435_intr.fx,
                self.d435_intr.fy,
                self.d435_intr.cx,
                self.d435_intr.cy,
            ),
            policy_camera=DEFAULT_G1_POLICY_CAMERA,
        )
        cam_cfg = G1DepthCameraCfg()
        self.depth_noise = DepthNoise(
            DepthNoiseCfg(), far=float(cam_cfg.far), image_shape=(cam_cfg.height, cam_cfg.width)
        ).to(self.device)
        self._ep_depth_offset = torch.zeros((1,), dtype=torch.float32, device=self.device)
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

    def _read_lowstate(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_sdk = self.mj_data.qpos[self.sdk_qpos_adrs].astype(np.float64, copy=True)
        qd_sdk = self.mj_data.qvel[self.sdk_dof_adrs].astype(np.float64, copy=True)
        quat_p = quat_normalize_np(self.mj_data.qpos[self.pelvis_qpos_adr + 3 : self.pelvis_qpos_adr + 7])
        gyro_p = self.mj_data.qvel[self.pelvis_dof_adr + 3 : self.pelvis_dof_adr + 6].astype(np.float64, copy=True)
        return q_sdk, qd_sdk, quat_p, gyro_p

    def _simulate_fastlio_udp(self, sim_time_s: float) -> np.ndarray:
        p_torso = self.mj_data.xpos[self.torso_body_id].copy()
        R_torso = self.mj_data.xmat[self.torso_body_id].reshape(3, 3).copy()
        T_wlio_mid = self._T_wlio_from_mjworld @ make_se3(R_torso, p_torso) @ self.lio_mapper.T_torso_mid_raw
        pkt = pack_lio_udp_packet(sim_time_s, T_wlio_mid[:3, 3], rotmat_to_quat_np(T_wlio_mid[:3, :3]))
        unpacked = unpack_lio_udp_packet(pkt)
        assert unpacked is not None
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
                self.mj_data.qfrc_applied[ov_adr : ov_adr + 3] = -lin_damp * obj_mass_val * self.mj_data.qvel[ov_adr : ov_adr + 3]
            if ang_damp > 0.0:
                self.mj_data.qfrc_applied[ov_adr + 3 : ov_adr + 6] = -ang_damp * (
                    self.obj_inertia_body_np @ self.mj_data.qvel[ov_adr + 3 : ov_adr + 6]
                )
            mujoco.mj_step(self.mj_model, self.mj_data)

    def _capture_policy_depth_58x87(self, frame_buf: FrameBuffer, sim_now: float) -> np.ndarray:
        """Render raw `424x240`, append to `FrameBuffer`, resample fixed-age frame to `(1, 58, 87)`."""
        self.d435_renderer.update_scene(self.mj_data, camera="d435_depth", scene_option=self.d435_scene_opt)
        raw_dep_m = self.d435_renderer.render().astype(np.float32, copy=True)
        frame_buf.append(TimedDepthFrame(stamp=sim_now, depth=raw_dep_m, scale=1.0))
        picked = frame_buf.nearest(sim_now - self.cam_target_age_s)
        assert picked is not None
        if self.add_depth_noise:
            metres = self.depth_processor.metres(picked)
            m_t = torch.from_numpy(metres).to(self.device).view(1, 58, 87)
            with torch.no_grad():
                noisy_m = self.depth_noise(m_t, self._ep_depth_offset).clamp(
                    self.depth_processor.near, self.depth_processor.far
                )[0].cpu().numpy()
            near, far = self.depth_processor.near, self.depth_processor.far
            return (((noisy_m - near) / (far - near) - 0.5)[None, :, :]).astype(np.float32)
        return self.depth_processor(picked)

    def run_episode(
        self,
        *,
        obj_pos_w: tuple[float, float, float],
        target_pos_w: tuple[float, float, float],
        obj_quat_w: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        target_quat_w: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        max_active_steps: int = 1200,
        seed: int = 42,
        box_scale: float = 1.0,
        clutter_positions: Sequence[tuple[float, float, float]] = (),
        action_delay_override: int | None = None,
        drop_pulse_step: int | None = None,
        drop_pulse_vel: tuple[float, float, float] = (0.65, 0.0, -0.45),
        obj_mass_kg: float | None = None,
        obj_com_offset_m: tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        t_wall0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        self._ep_depth_offset = torch.randn((1,), dtype=torch.float32, device=self.device)
        if action_delay_override is not None:
            self.rt_cfg.action_delay_steps = int(action_delay_override)

        # Apply optional stress payload (scaling inertia proportionally with mass) and OOB box scaling & clutter boxes
        eff_mass = self._orig_obj_mass if obj_mass_kg is None else float(obj_mass_kg)
        mass_ratio = eff_mass / max(self._orig_obj_mass, 1e-6)
        self.mj_model.body_mass[self.obj_body_id] = eff_mass
        self.mj_model.body_inertia[self.obj_body_id] = self._orig_obj_inertia * mass_ratio
        self.mj_model.body_ipos[self.obj_body_id] = self._orig_obj_ipos + (
            np.zeros(3, dtype=np.float64) if obj_com_offset_m is None else np.asarray(obj_com_offset_m, dtype=np.float64)
        )
        for gid in self.obj_geom_ids:
            self.mj_model.geom_size[gid] = self._orig_obj_geom_sizes[gid] * float(box_scale)
        rest_z_scaled = self.box_rest_z * float(box_scale)

        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.mj_data.qpos[self.pelvis_qpos_adr : self.pelvis_qpos_adr + 3] = [0.0, 0.0, 0.76]
        self.mj_data.qpos[self.pelvis_qpos_adr + 3 : self.pelvis_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        rng_init = np.random.default_rng(seed)
        self.mj_data.qpos[self.sdk_qpos_adrs] = self.def_q_sdk + rng_init.uniform(-0.02, 0.02, size=29)
        self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3] = [obj_pos_w[0], obj_pos_w[1], rest_z_scaled]
        self.mj_data.qpos[self.obj_qpos_adr + 3 : self.obj_qpos_adr + 7] = np.asarray(obj_quat_w, dtype=np.float64)
        for i, mid in enumerate(self.clutter_mocap_ids):
            if i < len(clutter_positions):
                self.mj_data.mocap_pos[mid] = np.asarray(clutter_positions[i], dtype=np.float64)
            else:
                self.mj_data.mocap_pos[mid] = np.array([0.0, 0.0, -5.0], dtype=np.float64)
        if self.target_mocap_id >= 0:
            self.mj_data.mocap_pos[self.target_mocap_id] = [target_pos_w[0], target_pos_w[1], rest_z_scaled]
            self.mj_data.mocap_quat[self.target_mocap_id] = np.asarray(target_quat_w, dtype=np.float64)
        mujoco.mj_forward(self.mj_model, self.mj_data)

        q_sdk, qd_sdk, quat_p, gyro_p = self._read_lowstate()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        kin_st = self.kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
        T_wlio_init = self._simulate_fastlio_udp(0.0)
        g_in_wlio = compute_gravity_in_wlio(proj_grav, kin_st, self.lio_mapper, T_wlio_init)
        self.lio_mapper.calibrate_startup_world(g_in_wlio, kin_st, T_wlio_init)
        T_W_torso = self.lio_mapper.map_lio_pose_to_torso_world(T_wlio_init)

        frame_buf = FrameBuffer(length=16)
        cur_depth = self._capture_policy_depth_58x87(frame_buf, 0.0)
        zeros3 = np.zeros(3, dtype=np.float64)
        ident_ori6 = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        ident_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        q_startup0_pol = q_sdk[self.sdk_to_pol].copy()
        stand_init_obs = RuntimeObservation(
            base_ang_vel=gyro_p,
            project_gravity=proj_grav,
            q_pol=q_startup0_pol,
            qd_pol=qd_sdk[self.sdk_to_pol],
            tracker_obj_pos_b=zeros3,
            tracker_obj_ori_6d=ident_ori6,
            gen_obj_pos_b=zeros3,
            gen_obj_quat_b=ident_q,
            target_obj_pos_b=zeros3,
            target_obj_quat_b=ident_q,
            pelvis_z_m=kin_st.pelvis_height_above_floor_m,
            max_ankle_z_m=kin_st.max_ankle_height_m,
            obj_z_m=float("nan"),
            obj_speed_mps=float("nan"),
            goal_dist_xy_m=float("nan"),
            depth_img=cur_depth,
        )
        self.runtime.reset(stand_init_obs, initial_fixed_cmd_bfs=self.runtime.build_stand_cmd_bfs(q_startup0_pol))
        self.runtime.step_count = 0
        self.safety.reset(q_sdk, now_sec=0.0)

        target_pos_arr = np.asarray([target_pos_w[0], target_pos_w[1], rest_z_scaled], dtype=np.float64)
        target_quat_arr = np.asarray(target_quat_w, dtype=np.float64)
        ramp_steps_expected = int(round(self.safety_cfg.startup_ramp_sec / self.control_dt))
        total_budget = ramp_steps_expected + int(max_active_steps)

        runtime_active = False
        safety_fault_reason = ""
        min_pelvis_z = 999.0
        max_obj_z_gt = rest_z_scaled
        has_lifted_gt = False
        drop_detected_gt = False
        snap_settle = 0
        settled_xy_err = float("nan")
        boundary_jumps: list[float] = []

        for loop_idx in range(total_budget):
            sim_now = float(loop_idx) * self.control_dt
            if loop_idx % self.lio_zoh_period == 0:
                T_W_torso = self.lio_mapper.map_lio_pose_to_torso_world(self._simulate_fastlio_udp(sim_now))

            q_sdk, qd_sdk, quat_p, gyro_p = self._read_lowstate()
            proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            kin_st = self.kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

            if loop_idx % self.cam_zoh_period == 0:
                cur_depth = self._capture_policy_depth_58x87(frame_buf, sim_now)

            t_pos_b, t_quat_b = self.lio_mapper.project_world_target_to_torso(
                T_W_torso, target_pos_arr, target_quat_arr
            )
            rt_obs = RuntimeObservation(
                base_ang_vel=gyro_p,
                project_gravity=proj_grav,
                q_pol=q_sdk[self.sdk_to_pol],
                qd_pol=qd_sdk[self.sdk_to_pol],
                tracker_obj_pos_b=zeros3,
                tracker_obj_ori_6d=ident_ori6,
                gen_obj_pos_b=zeros3,
                gen_obj_quat_b=ident_q,
                target_obj_pos_b=t_pos_b,
                target_obj_quat_b=t_quat_b,
                pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                max_ankle_z_m=kin_st.max_ankle_height_m,
                obj_z_m=float("nan"),
                obj_speed_mps=float("nan"),
                goal_dist_xy_m=float("nan"),
                depth_img=cur_depth,
            )

            in_ramp = (not self.safety.fault_latched) and (sim_now + 1e-9 < self.safety_cfg.startup_ramp_sec)
            if in_ramp:
                u_r = min(1.0, max(0.0, sim_now / max(1e-3, self.safety_cfg.startup_ramp_sec)))
                s_r = 0.5 * (1.0 - math.cos(math.pi * u_r))
                ramp_stand_bfs = self.runtime.build_stand_cmd_bfs((1.0 - s_r) * q_startup0_pol + s_r * self.def_q_pol)
                _, q_t_sdk, raw_a, _, _ = self.runtime.step(rt_obs, override_cmd_bfs=ramp_stand_bfs)
                safe_cmd = self.safety.filter_command(
                    now_sec=sim_now,
                    last_lowstate_sec=sim_now,
                    q_measured_sdk=q_sdk,
                    qd_measured_sdk=qd_sdk,
                    proj_grav_pelvis=proj_grav,
                    pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                    q_policy_target_sdk=q_t_sdk,
                    allow_ground_checks=True,
                )
                if safe_cmd.mode == "DAMPING_FAULT":
                    safety_fault_reason = safe_cmd.fault_reason
                    break
                self._step_mujoco_500hz(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)
                qn, qdn, qpn, gyn = self._read_lowstate()
                pgn = quat_to_rotmat_np(qpn).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
                rt_obs_n = RuntimeObservation(
                    base_ang_vel=gyn,
                    project_gravity=pgn,
                    q_pol=qn[self.sdk_to_pol],
                    qd_pol=qdn[self.sdk_to_pol],
                    tracker_obj_pos_b=zeros3,
                    tracker_obj_ori_6d=ident_ori6,
                    gen_obj_pos_b=zeros3,
                    gen_obj_quat_b=ident_q,
                    target_obj_pos_b=t_pos_b,
                    target_obj_quat_b=t_quat_b,
                    pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                    max_ankle_z_m=kin_st.max_ankle_height_m,
                    obj_z_m=float("nan"),
                    obj_speed_mps=float("nan"),
                    goal_dist_xy_m=float("nan"),
                    depth_img=cur_depth,
                )
                self.runtime.advance_after_step(rt_obs_n, raw_a, override_next_cmd_bfs=ramp_stand_bfs)
                self.runtime.step_count = 0
                min_pelvis_z = min(min_pelvis_z, float(self.mj_data.qpos[self.pelvis_qpos_adr + 2]))
                continue

            if not runtime_active:
                self.runtime.activate_autonomous_from_stand(rt_obs, seed=seed)
                runtime_active = True

            _, q_t_sdk, raw_a, is_bnd, cmd_jump = self.runtime.step(rt_obs)
            if is_bnd:
                boundary_jumps.append(float(cmd_jump))
            safe_cmd = self.safety.filter_command(
                now_sec=sim_now,
                last_lowstate_sec=sim_now,
                q_measured_sdk=q_sdk,
                qd_measured_sdk=qd_sdk,
                proj_grav_pelvis=proj_grav,
                pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                q_policy_target_sdk=q_t_sdk,
                allow_ground_checks=True,
            )
            if safe_cmd.mode == "DAMPING_FAULT":
                safety_fault_reason = safe_cmd.fault_reason
                break
            self._step_mujoco_500hz(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)

            qn, qdn, qpn, gyn = self._read_lowstate()
            pgn = quat_to_rotmat_np(qpn).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            kin_n = self.kin_engine.compute_state(qn, project_gravity_pelvis=pgn)
            next_obs = RuntimeObservation(
                base_ang_vel=gyn,
                project_gravity=pgn,
                q_pol=qn[self.sdk_to_pol],
                qd_pol=qdn[self.sdk_to_pol],
                tracker_obj_pos_b=zeros3,
                tracker_obj_ori_6d=ident_ori6,
                gen_obj_pos_b=zeros3,
                gen_obj_quat_b=ident_q,
                target_obj_pos_b=t_pos_b,
                target_obj_quat_b=t_quat_b,
                pelvis_z_m=kin_n.pelvis_height_above_floor_m,
                max_ankle_z_m=kin_n.max_ankle_height_m,
                obj_z_m=float("nan"),
                obj_speed_mps=float("nan"),
                goal_dist_xy_m=float("nan"),
                depth_img=cur_depth,
            )
            self.runtime.advance_after_step(next_obs, raw_a)

            # Optional V3.1 S9 drop pulse, applied in MuJoCo only and never exposed to policy inputs.
            if drop_pulse_step is not None and loop_idx == int(drop_pulse_step):
                self.mj_data.qvel[self.obj_dof_adr : self.obj_dof_adr + 3] += np.asarray(drop_pulse_vel, dtype=np.float64)

            # Ground-truth scoring ONLY (never fed to policies!)
            pel_z_gt = float(self.mj_data.qpos[self.pelvis_qpos_adr + 2])
            min_pelvis_z = min(min_pelvis_z, pel_z_gt)
            obj_p = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3].copy()
            obj_v = float(np.linalg.norm(self.mj_data.qvel[self.obj_dof_adr : self.obj_dof_adr + 3]))
            max_obj_z_gt = max(max_obj_z_gt, float(obj_p[2]))
            if max_obj_z_gt > rest_z_scaled + 0.15:
                has_lifted_gt = True
            xy_err = float(np.linalg.norm(obj_p[:2] - target_pos_arr[:2]))
            # Only count a mid-carry DROP when box falls near floor FAR from goal (`xy_err > 0.35m`),
            # never on normal final placement at the goal!
            if has_lifted_gt and float(obj_p[2]) < rest_z_scaled + 0.06 and xy_err > 0.35:
                drop_detected_gt = True
            # If the robot re-lifts the box after a mid-carry drop, clear any earlier drop-floor settle latch
            # so final post-recovery placement at the goal is accurately scored!
            if drop_detected_gt and float(obj_p[2]) > rest_z_scaled + 0.18:
                settled_xy_err = float("nan")
                snap_settle = 0
            if has_lifted_gt and not np.isfinite(settled_xy_err):
                if float(obj_p[2]) < rest_z_scaled + 0.03 and obj_v < 0.05:
                    snap_settle += 1
                    if snap_settle >= 5:
                        settled_xy_err = xy_err
                else:
                    snap_settle = 0

        _, _, q_end, _ = self._read_lowstate()
        pg_end = quat_to_rotmat_np(q_end).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        end_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-pg_end[2])))))
        end_pel_z = float(self.mj_data.qpos[self.pelvis_qpos_adr + 2])
        end_obj = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3].copy()
        end_xy_err = float(np.linalg.norm(end_obj[:2] - target_pos_arr[:2]))
        if not np.isfinite(settled_xy_err):
            settled_xy_err = end_xy_err

        return {
            "wall_sec": round(time.perf_counter() - t_wall0, 2),
            "active_steps_run": int(self.runtime.step_count),
            "safety_fault_reason": safety_fault_reason,
            "lifted_gt": bool(has_lifted_gt),
            "max_obj_z_m": round(max_obj_z_gt, 4),
            "settled_xy_err_m": round(settled_xy_err, 4),
            "end_xy_err_m": round(end_xy_err, 4),
            "end_pelvis_z_m": round(end_pel_z, 4),
            "min_pelvis_z_m": round(min_pelvis_z, 4),
            "end_tilt_deg": round(end_tilt_deg, 2),
            "box_scale": float(box_scale),
            "drop_detected": bool(drop_detected_gt),
            "recovered_success": bool(drop_detected_gt and np.isfinite(settled_xy_err) and settled_xy_err < 0.24),
            "obj_mass_kg": float(self.mj_model.body_mass[self.obj_body_id]),
            "obj_com_offset_m": [float(x) for x in (np.zeros(3) if obj_com_offset_m is None else obj_com_offset_m)],
            "num_clutter_boxes": len(clutter_positions),
            "boundary_replans": len(boundary_jumps),
            "mean_boundary_cmd_jump_rad": round(float(np.mean(boundary_jumps)), 4) if boundary_jumps else 0.0,
            "max_boundary_cmd_jump_rad": round(float(np.max(boundary_jumps)), 4) if boundary_jumps else 0.0,
        }


DEFAULT_SCENARIOS: dict[str, dict[str, Any]] = {
    "S1_near_straight": {"obj_pos_w": (0.65, 0.0, 0.14), "target_pos_w": (1.35, 0.0, 0.14)},
    "S2_far_straight": {"obj_pos_w": (0.90, 0.0, 0.14), "target_pos_w": (1.80, 0.0, 0.14)},
    "S3_lateral_left": {"obj_pos_w": (0.75, 0.25, 0.14), "target_pos_w": (1.50, -0.25, 0.14)},
    "S4_oblique_yaw": {
        "obj_pos_w": (0.80, -0.20, 0.14),
        "obj_quat_w": _yaw_quat_wxyz(20.0),
        "target_pos_w": (1.55, 0.30, 0.14),
        "target_quat_w": _yaw_quat_wxyz(-20.0),
    },
    "S6_delay": {"obj_pos_w": (0.75, 0.10, 0.14), "target_pos_w": (1.50, -0.10, 0.14), "action_delay_override": 1},
    "S7_oob_small": {"obj_pos_w": (0.70, 0.0, 0.14), "target_pos_w": (1.45, 0.0, 0.14), "box_scale": 0.88},
    "S7_oob_large": {"obj_pos_w": (0.75, 0.0, 0.14), "target_pos_w": (1.50, 0.0, 0.14), "box_scale": 1.12},
    "S9_drop_recovery": {
        "obj_pos_w": (0.78, 0.0, 0.14), "target_pos_w": (1.55, 0.0, 0.14),
        "drop_pulse_step": 420, "drop_pulse_vel": (0.65, 0.0, -0.45),
    },
    "S10_far_goal_extrapolation": {
        "obj_pos_w": (0.78, 0.0, 0.14), "target_pos_w": (4.00, 0.0, 0.14),
    },
    "S11_heavy_payload": {
        "obj_pos_w": (0.78, 0.0, 0.14), "target_pos_w": (1.55, 0.0, 0.14),
        "obj_mass_kg": 3.5, "obj_com_offset_m": (0.03, -0.03, 0.03),
    },
    "S12_box_size_small": {
        "obj_pos_w": (0.78, 0.0, 0.12), "target_pos_w": (1.55, 0.0, 0.12), "box_scale": 0.82,
    },
    "S12_box_size_large": {
        "obj_pos_w": (0.78, 0.0, 0.165), "target_pos_w": (1.55, 0.0, 0.165), "box_scale": 1.18,
    },
    "S8_clutter": {
        "obj_pos_w": (0.75, 0.0, 0.14),
        "target_pos_w": (1.50, 0.0, 0.14),
        "clutter_positions": [(1.10, 0.65, 0.14), (1.05, -0.68, 0.14)],
    },
}


def main() -> None:
    p = argparse.ArgumentParser(description="500Hz MuJoCo End-to-End Depth Evaluation (Zero Pose Estimator).")
    p.add_argument("--tracker_ckpt", type=str, required=True)
    p.add_argument("--generator_ckpt", type=str, default=None)
    p.add_argument("--motion_folder", type=str, default="data/CarryBoxUnified_DeepGrasp")
    p.add_argument("--scenarios", type=str, nargs="+", default=list(DEFAULT_SCENARIOS.keys()))
    p.add_argument("--max_active_steps", type=int, default=1200)
    p.add_argument("--action_delay_steps", type=int, default=1)
    p.add_argument("--gen_async_delay_steps", type=int, default=3)
    p.add_argument("--cam_target_age_s", type=float, default=0.05)
    p.add_argument("--no_depth_noise", action="store_true", default=False)
    p.add_argument("--rtc_mode", type=str, default="inpaint", choices=["off", "inpaint", "vjp"])
    p.add_argument("--rtc_overlap_steps", type=int, default=4)
    p.add_argument("--rtc_delay_steps", type=int, default=0)
    p.add_argument("--rtc_delay_50hz", type=int, default=-1)
    p.add_argument("--rtc_guidance_weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_json", type=str, default=None)
    p.add_argument("--enable_v3_stress_suite", action="store_true", help="Append V3.1 S9-S12 stress scenarios.")
    args = p.parse_args()

    harness = DepthE2EMuJoCoHarness(
        args.tracker_ckpt,
        args.generator_ckpt,
        args.motion_folder,
        action_delay_steps=args.action_delay_steps,
        gen_async_delay_steps=args.gen_async_delay_steps,
        cam_target_age_s=args.cam_target_age_s,
        add_depth_noise=not args.no_depth_noise,
        rtc_mode=args.rtc_mode,
        rtc_overlap_steps=args.rtc_overlap_steps,
        rtc_delay_steps=args.rtc_delay_steps,
        rtc_delay_50hz=args.rtc_delay_50hz,
        rtc_guidance_weight=args.rtc_guidance_weight,
    )
    results: dict[str, Any] = {}
    if args.enable_v3_stress_suite:
        for name, cfg in DEFAULT_SCENARIOS.items():
            if name.startswith("S9_") or name.startswith("S10_") or name.startswith("S11_") or name.startswith("S12_"):
                if name not in args.scenarios:
                    args.scenarios.append(name)
    try:
        for sc_name in args.scenarios:
            if sc_name not in DEFAULT_SCENARIOS:
                raise KeyError(f"Unknown scenario '{sc_name}'. Available: {list(DEFAULT_SCENARIOS.keys())}")
            cfg = dict(DEFAULT_SCENARIOS[sc_name])
            rep = harness.run_episode(max_active_steps=args.max_active_steps, seed=args.seed, **cfg)
            results[sc_name] = rep
            print(f"[{sc_name}] {json.dumps(rep)}")
    finally:
        harness.close()

    if args.out_json:
        out_p = Path(args.out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[Saved E2E Depth Eval JSON] -> {out_p}")


if __name__ == "__main__":
    main()
