"""Unified Box-Disturbance Evaluation & MP4 Video Recorder (Baseline `fusion v6.0` vs Upgraded `e2e_depth`).

Evaluates G1 autonomous CarryBox in 500Hz MuJoCo while injecting controllable physical box disturbances
(lateral slide, push-back + yaw, double nudge, OOB box size + clutter) right as G1 approaches the box.
Records crisp 25fps H.264 MP4 videos with:
  - Third-person tracking RGB view of G1, box, green target ghost, and clutter boxes
  - Top-right picture-in-picture live D435i depth colormap (`0.28..3.00 m`)
  - Top-left HUD overlay showing scenario, mode, time, FSM/depth status, perception error, goal distance,
    and bright red alert banner whenever a box disturbance is firing.
Produces per-scenario MP4s + one combined highlight reel MP4 + structured JSON metrics for before/after comparison.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import cv2
import imageio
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
from scripts.sim2real.depth_processor import (  # noqa: E402
    DEFAULT_G1_POLICY_CAMERA,
    DepthProcessor,
    FrameBuffer,
    RawDepthIntrinsics,
    TimedDepthFrame,
)
from scripts.sim2real.eval_depth_e2e_mujoco import _inject_clutter_boxes_into_xml  # noqa: E402
from scripts.sim2real.fastlio_udp_bridge import pack_lio_udp_packet, unpack_lio_udp_packet  # noqa: E402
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
from scripts.sim2real.policy_runtime import PolicyRuntime, RuntimeConfig, RuntimeObservation  # noqa: E402
from scripts.sim2real.pose_fusion_fsm import BoxPoseFusionFSM  # noqa: E402
from scripts.sim2real.safety_guard import SafetyConfig, SafetyGuard  # noqa: E402
from scripts.sim2sim.policy_runner import load_tracker_checkpoint  # noqa: E402
from scripts.sim2sim.scene_builder import build_mujoco_scene_xml  # noqa: E402
from sugar_il.wrapper.sugar_il_wrapper import DOWNSAMPLE_RATE, GeneratorObs, GeneratorWrapper  # noqa: E402
from sugar_rl.supermimic.depth_camera import DepthNoise, DepthNoiseCfg, G1DepthCameraCfg  # noqa: E402
from sugar_rl.supermimic.networks import StandaloneDepthTrackerPolicy  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params  # noqa: E402


@dataclass
class BoxPushEvent:
    """Smooth planar floor-slide disturbance injected while G1 approaches the box."""

    trigger_dist_m: float           # Trigger when horizontal pelvis-to-box dist drops below this
    min_active_step: int = 15       # Wait at least this many active steps
    min_gap_steps: int = 35         # Minimum steps after previous push event
    delta_xy_m: tuple[float, float] = (0.0, 0.18)
    delta_yaw_deg: float = 15.0
    duration_steps: int = 10        # Spread smoothly over 0.20s so box slides naturally on floor
    label: str = "LATERAL PUSH"


@dataclass
class DisturbanceScenario:
    name: str
    title: str
    obj_pos_w: tuple[float, float, float]
    target_pos_w: tuple[float, float, float]
    obj_yaw_deg: float = 0.0
    target_yaw_deg: float = 0.0
    box_scale: float = 1.0
    clutter_positions: tuple[tuple[float, float, float], ...] = ()
    pushes: tuple[BoxPushEvent, ...] = ()
    max_active_steps: int = 900     # 18s active sim time (plenty for approach+pickup+carry+settle)


SCENARIOS: dict[str, DisturbanceScenario] = {
    "D0_nominal": DisturbanceScenario(
        name="D0_nominal",
        title="D0: Nominal Carry (No Disturbance)",
        obj_pos_w=(0.70, 0.00, 0.14),
        target_pos_w=(1.45, 0.00, 0.14),
        pushes=(),
        max_active_steps=850,
    ),
    "D1_lateral_shift": DisturbanceScenario(
        name="D1_lateral_shift",
        title="D1: Approach Lateral Shift (+18cm Y, +15deg)",
        obj_pos_w=(0.85, 0.00, 0.14),
        target_pos_w=(1.55, 0.00, 0.14),
        pushes=(
            BoxPushEvent(
                trigger_dist_m=0.64,
                min_active_step=15,
                delta_xy_m=(0.00, 0.18),
                delta_yaw_deg=15.0,
                duration_steps=10,
                label="DISTURBANCE: Box slid +18cm Y, +15deg!",
            ),
        ),
        max_active_steps=950,
    ),
    "D2_push_back_yaw": DisturbanceScenario(
        name="D2_push_back_yaw",
        title="D2: Approach Push-Back + Yaw (+16cm X, +25deg)",
        obj_pos_w=(0.80, 0.00, 0.14),
        target_pos_w=(1.55, 0.15, 0.14),
        pushes=(
            BoxPushEvent(
                trigger_dist_m=0.62,
                min_active_step=15,
                delta_xy_m=(0.16, -0.06),
                delta_yaw_deg=25.0,
                duration_steps=10,
                label="DISTURBANCE: Box pushed +16cm X, +25deg yaw!",
            ),
        ),
        max_active_steps=950,
    ),
    "D3_double_nudge": DisturbanceScenario(
        name="D3_double_nudge",
        title="D3: Double Approach Nudge (+16cm Y -> -15cm Y / +10cm X)",
        obj_pos_w=(0.90, -0.10, 0.14),
        target_pos_w=(1.60, 0.15, 0.14),
        pushes=(
            BoxPushEvent(
                trigger_dist_m=0.74,
                min_active_step=12,
                delta_xy_m=(0.00, 0.16),
                delta_yaw_deg=15.0,
                duration_steps=10,
                label="DISTURBANCE #1: Box nudged +16cm Y!",
            ),
            BoxPushEvent(
                trigger_dist_m=0.56,
                min_active_step=40,
                min_gap_steps=30,
                delta_xy_m=(0.10, -0.15),
                delta_yaw_deg=-20.0,
                duration_steps=10,
                label="DISTURBANCE #2: Box nudged +10cm X, -15cm Y!",
            ),
        ),
        max_active_steps=1050,
    ),
    "D4_oob_size_clutter": DisturbanceScenario(
        name="D4_oob_size_clutter",
        title="D4: 0.88x OOB Box + 2 Clutter Boxes + Lateral Nudge",
        obj_pos_w=(0.75, 0.00, 0.14),
        target_pos_w=(1.50, 0.00, 0.14),
        box_scale=0.88,
        clutter_positions=((1.05, 0.62, 0.14), (1.00, -0.65, 0.14)),
        pushes=(
            BoxPushEvent(
                trigger_dist_m=0.60,
                min_active_step=15,
                delta_xy_m=(0.04, 0.14),
                delta_yaw_deg=12.0,
                duration_steps=10,
                label="DISTURBANCE: 0.88x Box nudged +14cm Y (+clutter)!",
            ),
        ),
        max_active_steps=950,
    ),
}


def _yaw_quat_wxyz(yaw_deg: float) -> np.ndarray:
    r = 0.5 * math.radians(float(yaw_deg))
    return np.array([math.cos(r), 0.0, 0.0, math.sin(r)], dtype=np.float64)


def _quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _colorize_depth_panel(dep_m: np.ndarray, near: float = 0.28, far: float = 3.00, out_wh: tuple[int, int] = (240, 150)) -> np.ndarray:
    """Convert depth image (metres) into an RGB visualization panel with border and label."""
    d = np.asarray(dep_m, dtype=np.float32)
    d = np.where(np.isfinite(d) & (d > 0.01), d, far)
    norm = np.clip((d - near) / max(1e-3, far - near), 0.0, 1.0)
    u8 = (255.0 * (1.0 - norm)).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, out_wh, interpolation=cv2.INTER_NEAREST if d.shape[0] < 100 else cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (out_wh[0] - 1, out_wh[1] - 1), (240, 240, 240), 2)
    cv2.rectangle(resized, (2, 2), (168, 22), (15, 15, 20), -1)
    cv2.putText(resized, "D435i Depth (0.28-3m)", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return resized


def _draw_hud(
    frame_rgb: np.ndarray,
    *,
    mode_tag: str,
    scenario_title: str,
    sim_time_s: float,
    status_line: str,
    metrics_line: str,
    alert_text: str = "",
    depth_panel: np.ndarray | None = None,
    footer_banner: tuple[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    img = frame_rgb.copy()
    H, W = img.shape[:2]

    # Top-left translucent HUD box
    overlay = img.copy()
    cv2.rectangle(overlay, (12, 12), (610, 102), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0.0, img)
    cv2.rectangle(img, (12, 12), (610, 102), (90, 140, 220), 1)

    cv2.putText(img, f"{mode_tag}  |  {scenario_title}", (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"t={sim_time_s:5.2f}s  |  {status_line}", (22, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 250), 1, cv2.LINE_AA)
    cv2.putText(img, metrics_line, (22, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 235, 195), 1, cv2.LINE_AA)

    # Top-right D435i depth PiP
    if depth_panel is not None:
        ph, pw = depth_panel.shape[:2]
        x0, y0 = W - pw - 14, 12
        img[y0 : y0 + ph, x0 : x0 + pw] = depth_panel

    # Active disturbance alert banner
    if alert_text:
        ov2 = img.copy()
        cv2.rectangle(ov2, (12, 112), (560, 146), (210, 45, 35), -1)
        cv2.addWeighted(ov2, 0.85, img, 0.15, 0.0, img)
        cv2.putText(img, alert_text, (22, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

    # Bottom summary banner at end of episode
    if footer_banner is not None:
        txt, color = footer_banner
        ov3 = img.copy()
        cv2.rectangle(ov3, (0, H - 54), (W, H), color, -1)
        cv2.addWeighted(ov3, 0.82, img, 0.18, 0.0, img)
        cv2.putText(img, txt, (22, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    return img


def _make_title_card(width: int, height: int, heading: str, sub1: str, sub2: str) -> np.ndarray:
    card = np.full((height, width, 3), (18, 22, 32), dtype=np.uint8)
    cv2.rectangle(card, (24, 24), (width - 24, height - 24), (70, 130, 210), 2)
    cv2.putText(card, heading, (52, height // 2 - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (110, 225, 255), 2, cv2.LINE_AA)
    cv2.putText(card, sub1, (52, height // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 245, 250), 1, cv2.LINE_AA)
    cv2.putText(card, sub2, (52, height // 2 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 210, 235), 1, cv2.LINE_AA)
    return card


class DisturbanceEvalRunner:
    """500Hz MuJoCo runner supporting both `legacy_pose` (baseline v6.0) and `e2e_depth` + video recording."""

    def __init__(
        self,
        *,
        mode: str,
        tracker_ckpt: str | Path,
        generator_ckpt: str | Path,
        motion_folder: str | Path,
        config_yaml: str | Path = DEFAULT_CONFIG_YAML,
        device: str = "cuda",
        video_width: int = 960,
        video_height: int = 540,
        action_delay_steps: int = 1,
        cam_delay_steps: int = 2,
        cam_zoh_period: int = 2,
        gen_async_delay_steps: int = 3,
        lio_zoh_period: int = 5,
        startup_ramp_sec: float = 0.60,
        add_depth_noise: bool = False,
    ) -> None:
        self.mode = str(mode)
        self.is_e2e_depth = self.mode == "e2e_depth"
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.cfg_yaml = load_onboard_yaml_config(config_yaml)
        self.sim_dt = 0.002
        self.control_dt = 0.02
        self.decimation = int(round(self.control_dt / self.sim_dt))
        self.cam_delay_steps = max(0, int(cam_delay_steps))
        self.cam_zoh_period = max(1, int(cam_zoh_period))
        self.lio_zoh_period = max(1, int(lio_zoh_period))
        self.add_depth_noise = bool(add_depth_noise)
        self.video_width = int(video_width)
        self.video_height = int(video_height)

        base_xml, self.spec, _ = build_mujoco_scene_xml(
            task_name="CarryBox", sim_dt=self.sim_dt, motion_folder=motion_folder
        )
        self.xml_path = _inject_clutter_boxes_into_xml(base_xml, n_clutter=3)
        self.mj_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mj_data = mujoco.MjData(self.mj_model)

        self.pelvis_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.obj_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "obj")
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

        # Load Tracker & Generator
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

        if self.is_e2e_depth:
            assert isinstance(trk_b.policy, StandaloneDepthTrackerPolicy)
            history_len = int(trk_b.policy.history_len)

            @torch.no_grad()
            def _trk_fn(dep: np.ndarray, cmd: np.ndarray, prop: np.ndarray) -> np.ndarray:
                d_t = torch.as_tensor(dep, dtype=torch.float32, device=self.device).view(1, 1, 58, 87)
                c_t = torch.as_tensor(cmd, dtype=torch.float32, device=self.device).view(1, 36)
                p_t = torch.as_tensor(prop, dtype=torch.float32, device=self.device).view(1, -1)
                return trk_b.policy.act_inference(d_t, c_t, p_t)[0].detach().cpu().numpy()
        else:
            history_len = 5

            @torch.no_grad()
            def _trk_fn(obs_510: np.ndarray) -> np.ndarray:  # type: ignore[misc]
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

        palm_off = tuple(float(v) for v in box_cfg.get("box_center_from_palm_mid_m", [0.1054, 0.0, 0.0962]))
        self.box_rest_z = float(box_cfg.get("rest_center_z_m", 0.14))
        box_dims = tuple(float(v) for v in box_cfg.get("dimensions_xyz_m", [0.34, 0.30, 0.28]))

        self.kin_engine = G1NumpyKinematics(box_center_from_palm_mid=palm_off)
        self.box_estimator = DepthBoxEstimator(box_dims_xyz=box_dims, T_torso_from_opt=build_d435_optical_to_torso())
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
        self._T_wlio_from_mjworld = make_se3(
            rpy_to_rotmat_np(math.radians(-1.8), math.radians(2.5), math.radians(23.0)),
            np.array([0.42, -0.31, 0.18], dtype=np.float64),
        )

        self.safety_cfg = SafetyConfig(
            startup_ramp_sec=float(startup_ramp_sec),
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
            init_cmd_mode="zero_stand" if self.is_e2e_depth else str(rt_yaml.get("init_cmd_mode", "auto")),
            start_blend_steps=int(rt_yaml.get("start_blend_steps", 10)),
            crossfade_steps=int(rt_yaml.get("crossfade_steps", 4)),
            settle_latch_xy_thresh=float(rt_yaml.get("settle_latch_xy_thresh_m", 0.55)),
            settle_latch_pelvis_z_min=float(rt_yaml.get("settle_latch_pelvis_z_min_m", 0.58)),
            settle_latch_ankle_z_max=float(rt_yaml.get("settle_latch_ankle_z_max_m", 0.085)),
            rest_obj_z=self.box_rest_z,
            action_delay_steps=int(action_delay_steps),
            simulated_gen_async_delay_steps=int(gen_async_delay_steps),
            perception_mode=self.mode,
            history_len=history_len,
        )
        self.runtime = PolicyRuntime(
            self.rt_cfg,
            policy_joint_names=pol_names,
            default_joint_pos_pol=self.def_q_pol,
            action_scale_pol=self.scale_pol,
            tracker_infer_fn=_trk_fn,  # type: ignore[arg-type]
            generator_infer_fn=_gen_fn,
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
                self.d435_intr.width, self.d435_intr.height,
                self.d435_intr.fx, self.d435_intr.fy, self.d435_intr.cx, self.d435_intr.cy,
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

        self.rgb_renderer = mujoco.Renderer(self.mj_model, height=self.video_height, width=self.video_width)
        self.rgb_cam = mujoco.MjvCamera()
        self.rgb_cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.rgb_cam.trackbodyid = self.pelvis_body_id
        self.rgb_cam.distance = 2.65
        self.rgb_cam.elevation = -22.0
        self.rgb_cam.azimuth = 135.0

    def close(self) -> None:
        if self.d435_renderer is not None:
            self.d435_renderer.close()
            self.d435_renderer = None
        if self.rgb_renderer is not None:
            self.rgb_renderer.close()
            self.rgb_renderer = None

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

    def _apply_smooth_box_slide_step(
        self,
        dx: float,
        dy: float,
        dyaw_rad: float,
        rest_z: float,
    ) -> None:
        """Slide the free box smoothly along the floor by `(dx, dy, dyaw_rad)` while preserving physical contact."""
        self.mj_data.qpos[self.obj_qpos_adr + 0] += float(dx)
        self.mj_data.qpos[self.obj_qpos_adr + 1] += float(dy)
        self.mj_data.qpos[self.obj_qpos_adr + 2] = max(float(rest_z), float(self.mj_data.qpos[self.obj_qpos_adr + 2]))
        if abs(dyaw_rad) > 1e-8:
            dq = np.array([math.cos(0.5 * dyaw_rad), 0.0, 0.0, math.sin(0.5 * dyaw_rad)], dtype=np.float64)
            q_cur = quat_normalize_np(self.mj_data.qpos[self.obj_qpos_adr + 3 : self.obj_qpos_adr + 7])
            self.mj_data.qpos[self.obj_qpos_adr + 3 : self.obj_qpos_adr + 7] = quat_normalize_np(_quat_mul_np(dq, q_cur))
        # Set consistent planar slide velocity so physics + cameras see realistic motion
        self.mj_data.qvel[self.obj_dof_adr + 0] = float(dx) / self.control_dt
        self.mj_data.qvel[self.obj_dof_adr + 1] = float(dy) / self.control_dt
        self.mj_data.qvel[self.obj_dof_adr + 2] = 0.0
        self.mj_data.qvel[self.obj_dof_adr + 3 : self.obj_dof_adr + 5] = 0.0
        self.mj_data.qvel[self.obj_dof_adr + 5] = float(dyaw_rad) / self.control_dt
        mujoco.mj_forward(self.mj_model, self.mj_data)

    def run_scenario(
        self,
        sc: DisturbanceScenario,
        *,
        seed: int = 42,
        record_frames: list[np.ndarray] | None = None,
        video_stride: int = 2,
        mode_tag: str = "BASELINE fusion v6.0",
    ) -> dict[str, Any]:
        t_wall0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        self._ep_depth_offset = torch.randn((1,), dtype=torch.float32, device=self.device)

        for gid in self.obj_geom_ids:
            self.mj_model.geom_size[gid] = self._orig_obj_geom_sizes[gid] * float(sc.box_scale)
        rest_z = self.box_rest_z * float(sc.box_scale)

        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.mj_data.qpos[self.pelvis_qpos_adr : self.pelvis_qpos_adr + 3] = [0.0, 0.0, 0.76]
        self.mj_data.qpos[self.pelvis_qpos_adr + 3 : self.pelvis_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.mj_data.qpos[self.sdk_qpos_adrs] = self.def_q_sdk.copy()
        obj_q0 = _yaw_quat_wxyz(sc.obj_yaw_deg)
        tgt_q0 = _yaw_quat_wxyz(sc.target_yaw_deg)
        self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3] = [sc.obj_pos_w[0], sc.obj_pos_w[1], rest_z]
        self.mj_data.qpos[self.obj_qpos_adr + 3 : self.obj_qpos_adr + 7] = obj_q0
        for i, mid in enumerate(self.clutter_mocap_ids):
            if i < len(sc.clutter_positions):
                self.mj_data.mocap_pos[mid] = np.asarray(sc.clutter_positions[i], dtype=np.float64)
            else:
                self.mj_data.mocap_pos[mid] = np.array([0.0, 0.0, -5.0], dtype=np.float64)
        if self.target_mocap_id >= 0:
            self.mj_data.mocap_pos[self.target_mocap_id] = [sc.target_pos_w[0], sc.target_pos_w[1], rest_z]
            self.mj_data.mocap_quat[self.target_mocap_id] = tgt_q0
        mujoco.mj_forward(self.mj_model, self.mj_data)

        q_sdk, qd_sdk, quat_p, gyro_p = self._read_lowstate()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        kin_st = self.kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
        T_wlio_init = self._simulate_fastlio_udp(0.0)
        g_in_wlio = compute_gravity_in_wlio(proj_grav, kin_st, self.lio_mapper, T_wlio_init)
        self.lio_mapper.calibrate_startup_world(g_in_wlio, kin_st, T_wlio_init)
        T_W_torso = self.lio_mapper.map_lio_pose_to_torso_world(T_wlio_init)

        frame_buf = FrameBuffer(length=16)
        self.d435_renderer.update_scene(self.mj_data, camera="d435_depth", scene_option=self.d435_scene_opt)
        raw_dep0 = self.d435_renderer.render().astype(np.float32, copy=True)
        frame_buf.append(TimedDepthFrame(stamp=0.0, depth=raw_dep0, scale=1.0))
        cur_depth_58 = self.depth_processor(frame_buf.newest)  # type: ignore[arg-type]
        last_vis_depth_m = raw_dep0

        q_startup0_pol = q_sdk[self.sdk_to_pol].copy()
        stand_box_b0 = np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + rest_z], dtype=np.float64)
        ident_ori6 = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        ident_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        stand_init_obs = RuntimeObservation(
            base_ang_vel=gyro_p,
            project_gravity=proj_grav,
            q_pol=q_startup0_pol,
            qd_pol=qd_sdk[self.sdk_to_pol],
            tracker_obj_pos_b=stand_box_b0,
            tracker_obj_ori_6d=ident_ori6,
            gen_obj_pos_b=stand_box_b0,
            gen_obj_quat_b=ident_q,
            target_obj_pos_b=stand_box_b0,
            target_obj_quat_b=ident_q,
            pelvis_z_m=kin_st.pelvis_height_above_floor_m,
            max_ankle_z_m=kin_st.max_ankle_height_m,
            obj_z_m=float("nan") if self.is_e2e_depth else rest_z,
            obj_speed_mps=float("nan") if self.is_e2e_depth else 0.0,
            goal_dist_xy_m=float("nan") if self.is_e2e_depth else 0.0,
            depth_img=cur_depth_58 if self.is_e2e_depth else None,
        )
        self.runtime.reset(stand_init_obs, initial_fixed_cmd_bfs=self.runtime.build_stand_cmd_bfs(q_startup0_pol))
        self.runtime.step_count = 0
        self.safety.reset(q_sdk, now_sec=0.0)

        target_pos_arr = np.asarray([sc.target_pos_w[0], sc.target_pos_w[1], rest_z], dtype=np.float64)
        raw_target_quat_arr = tgt_q0.copy()
        target_quat_arr = raw_target_quat_arr.copy()

        ramp_steps = int(round(self.safety_cfg.startup_ramp_sec / self.control_dt))
        total_budget = ramp_steps + int(sc.max_active_steps)
        cam_delay_queue: list[BoxDetectionResult | None] = [None for _ in range(max(1, self.cam_delay_steps))]
        last_det: BoxDetectionResult | None = None
        initial_streak = 0
        runtime_active = False
        fusion_initialized = False
        safety_fault_reason = ""
        min_pelvis_z = 999.0
        max_obj_z_gt = rest_z
        has_lifted_gt = False
        snap_settle = 0
        settled_xy_err = float("nan")
        vis_errs: list[float] = []
        fk_errs: list[float] = []
        state_counts: dict[str, int] = {}

        # Disturbance scheduler state
        next_push_idx = 0
        last_push_end_step = -999
        active_push: tuple[BoxPushEvent, int] | None = None  # (event, remaining_steps)
        pushes_triggered: list[dict[str, Any]] = []

        if record_frames is not None:
            card = _make_title_card(
                self.video_width,
                self.video_height,
                f"{mode_tag}",
                sc.title,
                f"Obj=({sc.obj_pos_w[0]:.2f},{sc.obj_pos_w[1]:.2f}) -> Goal=({sc.target_pos_w[0]:.2f},{sc.target_pos_w[1]:.2f}) | Scale={sc.box_scale:.2f}x | Clutter={len(sc.clutter_positions)}",
            )
            for _ in range(25):  # 1.0s title card @ 25fps
                record_frames.append(card)

        for loop_idx in range(total_budget):
            sim_now = float(loop_idx) * self.control_dt
            if loop_idx % self.lio_zoh_period == 0:
                T_W_torso = self.lio_mapper.map_lio_pose_to_torso_world(self._simulate_fastlio_udp(sim_now))

            q_sdk, qd_sdk, quat_p, gyro_p = self._read_lowstate()
            proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            kin_st = self.kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

            # Check & execute scheduled physical box disturbance while G1 approaches (before lifting!)
            alert_text = ""
            if runtime_active and (not has_lifted_gt) and (not self.runtime.is_latched):
                if active_push is None and next_push_idx < len(sc.pushes):
                    ev = sc.pushes[next_push_idx]
                    p_pel = self.mj_data.qpos[self.pelvis_qpos_adr : self.pelvis_qpos_adr + 2]
                    p_box = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 2]
                    d_pb = float(np.linalg.norm(p_pel - p_box))
                    if (
                        self.runtime.step_count >= ev.min_active_step
                        and (self.runtime.step_count - last_push_end_step) >= ev.min_gap_steps
                        and d_pb <= ev.trigger_dist_m
                    ):
                        active_push = (ev, ev.duration_steps)
                        pushes_triggered.append(
                            {
                                "push_idx": next_push_idx,
                                "active_step": int(self.runtime.step_count),
                                "sim_time_s": round(sim_now, 2),
                                "pelvis_to_box_m": round(d_pb, 3),
                                "delta_xy_m": list(ev.delta_xy_m),
                                "delta_yaw_deg": float(ev.delta_yaw_deg),
                            }
                        )
                        next_push_idx += 1

                if active_push is not None:
                    ev, rem_s = active_push
                    n_tot = float(max(1, ev.duration_steps))
                    self._apply_smooth_box_slide_step(
                        ev.delta_xy_m[0] / n_tot,
                        ev.delta_xy_m[1] / n_tot,
                        math.radians(ev.delta_yaw_deg) / n_tot,
                        rest_z,
                    )
                    alert_text = ev.label
                    if rem_s <= 1:
                        active_push = None
                        last_push_end_step = int(self.runtime.step_count)
                        # Zero residual slide velocity smoothly
                        self.mj_data.qvel[self.obj_dof_adr : self.obj_dof_adr + 6] *= 0.2
                        mujoco.mj_forward(self.mj_model, self.mj_data)
                    else:
                        active_push = (ev, rem_s - 1)

            # Virtual D435i render (25Hz)
            has_arrived_cam = False
            if loop_idx % self.cam_zoh_period == 0:
                self.d435_renderer.update_scene(self.mj_data, camera="d435_depth", scene_option=self.d435_scene_opt)
                dep_m = self.d435_renderer.render().astype(np.float32, copy=True)
                last_vis_depth_m = dep_m
                frame_buf.append(TimedDepthFrame(stamp=sim_now, depth=dep_m, scale=1.0))

                if self.is_e2e_depth:
                    picked = frame_buf.nearest(sim_now - 0.05)
                    assert picked is not None
                    if self.add_depth_noise:
                        metres = self.depth_processor.metres(picked)
                        m_t = torch.from_numpy(metres).to(self.device).view(1, 58, 87)
                        with torch.no_grad():
                            noisy_m = self.depth_noise(m_t, self._ep_depth_offset).clamp(
                                self.depth_processor.near, self.depth_processor.far
                            )[0].cpu().numpy()
                        near, far = self.depth_processor.near, self.depth_processor.far
                        cur_depth_58 = (((noisy_m - near) / (far - near) - 0.5)[None, :, :]).astype(np.float32)
                    else:
                        cur_depth_58 = self.depth_processor(picked)
                else:
                    prev_hint = self.fusion_fsm._last_pos_b if fusion_initialized else None
                    raw_det = self.box_estimator.detect(dep_m, self.d435_intr, kin_st, prev_obj_pos_b=prev_hint)
                    if self.cam_delay_steps > 0:
                        arrived = cam_delay_queue.pop(0)
                        cam_delay_queue.append(raw_det)
                    else:
                        arrived = raw_det
                    if arrived is not None:
                        last_det = arrived
                        has_arrived_cam = True
                        if not runtime_active:
                            initial_streak = (
                                initial_streak + 1
                                if valid_start_box(arrived, kin_st, self.cfg_yaml.get("box_spec", {}))
                                else 0
                            )

            in_ramp = (not self.safety.fault_latched) and (sim_now + 1e-9 < self.safety_cfg.startup_ramp_sec)
            if in_ramp:
                u_r = min(1.0, max(0.0, sim_now / max(1e-3, self.safety_cfg.startup_ramp_sec)))
                s_r = 0.5 * (1.0 - math.cos(math.pi * u_r))
                ramp_stand_bfs = self.runtime.build_stand_cmd_bfs((1.0 - s_r) * q_startup0_pol + s_r * self.def_q_pol)
                sb = last_det.obj_pos_b if (last_det is not None and last_det.valid) else stand_box_b0
                so = last_det.obj_ori_6d if (last_det is not None and last_det.valid) else ident_ori6
                ramp_obs = RuntimeObservation(
                    base_ang_vel=gyro_p, project_gravity=proj_grav,
                    q_pol=q_sdk[self.sdk_to_pol], qd_pol=qd_sdk[self.sdk_to_pol],
                    tracker_obj_pos_b=sb, tracker_obj_ori_6d=so,
                    gen_obj_pos_b=sb, gen_obj_quat_b=ident_q,
                    target_obj_pos_b=sb, target_obj_quat_b=ident_q,
                    pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                    max_ankle_z_m=kin_st.max_ankle_height_m,
                    obj_z_m=float("nan") if self.is_e2e_depth else rest_z,
                    obj_speed_mps=float("nan") if self.is_e2e_depth else 0.0,
                    goal_dist_xy_m=float("nan") if self.is_e2e_depth else 0.0,
                    depth_img=cur_depth_58 if self.is_e2e_depth else None,
                )
                _, q_ramp_sdk, raw_a, _, _ = self.runtime.step(ramp_obs, override_cmd_bfs=ramp_stand_bfs)
                safe_cmd = self.safety.filter_command(
                    now_sec=sim_now, last_lowstate_sec=sim_now,
                    q_measured_sdk=q_sdk, qd_measured_sdk=qd_sdk,
                    proj_grav_pelvis=proj_grav, pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                    q_policy_target_sdk=q_ramp_sdk, allow_ground_checks=True,
                )
                if safe_cmd.mode == "DAMPING_FAULT":
                    safety_fault_reason = safe_cmd.fault_reason
                    break
                self._step_mujoco_500hz(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)
                qn, qdn, qpn, gyn = self._read_lowstate()
                pgn = quat_to_rotmat_np(qpn).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
                ramp_obs.base_ang_vel = gyn
                ramp_obs.project_gravity = pgn
                ramp_obs.q_pol = qn[self.sdk_to_pol]
                ramp_obs.qd_pol = qdn[self.sdk_to_pol]
                self.runtime.advance_after_step(ramp_obs, raw_a, override_next_cmd_bfs=ramp_stand_bfs)
                self.runtime.step_count = 0
                continue

            # Active control step
            vis_err_cm = float("nan")
            fsm_label = "E2E_DEPTH"
            if self.is_e2e_depth:
                t_pos_b, t_quat_b = self.lio_mapper.project_world_target_to_torso(
                    T_W_torso, target_pos_arr, target_quat_arr
                )
                rt_obs = RuntimeObservation(
                    base_ang_vel=gyro_p, project_gravity=proj_grav,
                    q_pol=q_sdk[self.sdk_to_pol], qd_pol=qd_sdk[self.sdk_to_pol],
                    tracker_obj_pos_b=np.zeros(3), tracker_obj_ori_6d=ident_ori6,
                    gen_obj_pos_b=np.zeros(3), gen_obj_quat_b=ident_q,
                    target_obj_pos_b=t_pos_b, target_obj_quat_b=t_quat_b,
                    pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                    max_ankle_z_m=kin_st.max_ankle_height_m,
                    obj_z_m=float("nan"), obj_speed_mps=float("nan"), goal_dist_xy_m=float("nan"),
                    depth_img=cur_depth_58,
                )
                if not runtime_active:
                    self.runtime.activate_autonomous_from_stand(rt_obs, seed=seed)
                    runtime_active = True
            else:
                if not runtime_active:
                    if last_det is None or (not last_det.valid):
                        # Fallback if OOB box failed strict start check: still let baseline attempt if any detection exists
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
                        vision_det=last_det, has_new_vision_frame=True,
                        kin=kin_st, contact_intent=0.0, T_W_torso=T_W_torso,
                    )
                    t_pos_b, t_quat_b = self.lio_mapper.project_world_target_to_torso(
                        T_W_torso, target_pos_arr, target_quat_arr
                    )
                    box_pos_w_est = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
                    goal_dist_est = float(np.linalg.norm(box_pos_w_est[:2] - target_pos_arr[:2]))
                    rt_obs = RuntimeObservation(
                        base_ang_vel=gyro_p, project_gravity=proj_grav,
                        q_pol=q_sdk[self.sdk_to_pol], qd_pol=qd_sdk[self.sdk_to_pol],
                        tracker_obj_pos_b=fused.tracker_obj_pos_b, tracker_obj_ori_6d=fused.tracker_obj_ori_6d,
                        gen_obj_pos_b=fused.gen_obj_pos_b, gen_obj_quat_b=fused.gen_obj_quat_b,
                        target_obj_pos_b=t_pos_b, target_obj_quat_b=t_quat_b,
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
                        vision_det=last_det, has_new_vision_frame=has_arrived_cam,
                        kin=kin_st, contact_intent=float(self.runtime.current_cmd_36_pol[35]),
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
                        base_ang_vel=gyro_p, project_gravity=proj_grav,
                        q_pol=q_sdk[self.sdk_to_pol], qd_pol=qd_sdk[self.sdk_to_pol],
                        tracker_obj_pos_b=fused.tracker_obj_pos_b, tracker_obj_ori_6d=fused.tracker_obj_ori_6d,
                        gen_obj_pos_b=fused.gen_obj_pos_b, gen_obj_quat_b=fused.gen_obj_quat_b,
                        target_obj_pos_b=t_pos_b, target_obj_quat_b=t_quat_b,
                        pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                        max_ankle_z_m=kin_st.max_ankle_height_m,
                        obj_z_m=fused.est_obj_z_above_floor_m,
                        obj_speed_mps=fused.est_obj_speed_mps,
                        goal_dist_xy_m=goal_dist_est,
                    )
                fsm_label = fused.state
                p_torso_gt = self.mj_data.xpos[self.torso_body_id]
                R_torso_gt = self.mj_data.xmat[self.torso_body_id].reshape(3, 3)
                p_obj_gt = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3]
                gt_obj_pos_b = R_torso_gt.T @ (p_obj_gt - p_torso_gt)
                pos_err_m = float(np.linalg.norm(fused.tracker_obj_pos_b - gt_obj_pos_b))
                vis_err_cm = pos_err_m * 100.0
                state_counts[fsm_label] = state_counts.get(fsm_label, 0) + 1
                if fsm_label == "VISION_TRACK":
                    vis_errs.append(pos_err_m)
                elif fsm_label == "BLIND_FK_LOCK":
                    fk_errs.append(pos_err_m)

            _, q_t_sdk, raw_a, _, _ = self.runtime.step(rt_obs)
            safe_cmd = self.safety.filter_command(
                now_sec=sim_now, last_lowstate_sec=sim_now,
                q_measured_sdk=q_sdk, qd_measured_sdk=qd_sdk,
                proj_grav_pelvis=proj_grav, pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                q_policy_target_sdk=q_t_sdk, allow_ground_checks=True,
            )
            if safe_cmd.mode == "DAMPING_FAULT":
                safety_fault_reason = safe_cmd.fault_reason
                break

            self._step_mujoco_500hz(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)
            qn, qdn, qpn, gyn = self._read_lowstate()
            pgn = quat_to_rotmat_np(qpn).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            kin_n = self.kin_engine.compute_state(qn, project_gravity_pelvis=pgn)
            next_obs = RuntimeObservation(
                base_ang_vel=gyn, project_gravity=pgn,
                q_pol=qn[self.sdk_to_pol], qd_pol=qdn[self.sdk_to_pol],
                tracker_obj_pos_b=rt_obs.tracker_obj_pos_b, tracker_obj_ori_6d=rt_obs.tracker_obj_ori_6d,
                gen_obj_pos_b=rt_obs.gen_obj_pos_b, gen_obj_quat_b=rt_obs.gen_obj_quat_b,
                target_obj_pos_b=rt_obs.target_obj_pos_b, target_obj_quat_b=rt_obs.target_obj_quat_b,
                pelvis_z_m=kin_n.pelvis_height_above_floor_m,
                max_ankle_z_m=kin_n.max_ankle_height_m,
                obj_z_m=rt_obs.obj_z_m, obj_speed_mps=rt_obs.obj_speed_mps, goal_dist_xy_m=rt_obs.goal_dist_xy_m,
                depth_img=cur_depth_58 if self.is_e2e_depth else None,
            )
            self.runtime.advance_after_step(next_obs, raw_a)

            pel_z_gt = float(self.mj_data.qpos[self.pelvis_qpos_adr + 2])
            min_pelvis_z = min(min_pelvis_z, pel_z_gt)
            obj_p = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3].copy()
            obj_v = float(np.linalg.norm(self.mj_data.qvel[self.obj_dof_adr : self.obj_dof_adr + 3]))
            max_obj_z_gt = max(max_obj_z_gt, float(obj_p[2]))
            if max_obj_z_gt > rest_z + 0.14:
                has_lifted_gt = True
            true_xy_err = float(np.linalg.norm(obj_p[:2] - target_pos_arr[:2]))
            if has_lifted_gt and not np.isfinite(settled_xy_err):
                if float(obj_p[2]) < rest_z + 0.035 and obj_v < 0.06:
                    snap_settle += 1
                    if snap_settle >= 5:
                        settled_xy_err = true_xy_err
                else:
                    snap_settle = 0

            # Capture RGB + Depth PiP frame every `video_stride` steps (25fps)
            if record_frames is not None and (loop_idx % max(1, video_stride) == 0):
                self.rgb_renderer.update_scene(self.mj_data, camera=self.rgb_cam)
                rgb = self.rgb_renderer.render()
                dep_panel = _colorize_depth_panel(last_vis_depth_m)
                if self.is_e2e_depth:
                    st_line = f"MODE=E2E_DEPTH (58x87) | lifted={has_lifted_gt} | latched={self.runtime.is_latched}"
                else:
                    verr_str = f"{vis_err_cm:.1f}cm" if np.isfinite(vis_err_cm) else "N/A"
                    st_line = f"FSM={fsm_label} | est_err={verr_str} | lifted={has_lifted_gt}"
                m_line = f"pel_z={pel_z_gt:.2f}m | box_z={obj_p[2]:.2f}m | goal_xy_err={true_xy_err*100:.1f}cm"
                frame = _draw_hud(
                    rgb,
                    mode_tag=mode_tag,
                    scenario_title=sc.name,
                    sim_time_s=float(self.runtime.step_count) * self.control_dt,
                    status_line=st_line,
                    metrics_line=m_line,
                    alert_text=alert_text,
                    depth_panel=dep_panel,
                )
                record_frames.append(frame)

            # Stop early 1.5s after clean steady latch so video stays brisk and engaging
            if self.runtime.is_latched and (not self.runtime.is_safe_standing):
                if (self.runtime.step_count - self.runtime.latch_step) >= 75:
                    break
            if self.runtime.is_safe_standing and (self.runtime.step_count - self.runtime.latch_step) >= 75:
                break

        _, _, q_end, _ = self._read_lowstate()
        pg_end = quat_to_rotmat_np(q_end).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        end_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-pg_end[2])))))
        end_pel_z = float(self.mj_data.qpos[self.pelvis_qpos_adr + 2])
        end_obj = self.mj_data.qpos[self.obj_qpos_adr : self.obj_qpos_adr + 3].copy()
        end_xy_err = float(np.linalg.norm(end_obj[:2] - target_pos_arr[:2]))
        if not np.isfinite(settled_xy_err):
            settled_xy_err = end_xy_err

        no_fall = (safety_fault_reason == "") and (min_pelvis_z > 0.36) and (end_pel_z > 0.65)
        passed = bool(no_fall and has_lifted_gt and (end_xy_err < 0.25) and (float(end_obj[2]) < rest_z + 0.06))

        if record_frames is not None:
            self.rgb_renderer.update_scene(self.mj_data, camera=self.rgb_cam)
            rgb_end = self.rgb_renderer.render()
            dep_panel = _colorize_depth_panel(last_vis_depth_m)
            tag_res = "PASS" if passed else "FAIL"
            col_res = (35, 145, 70) if passed else (200, 45, 40)
            ftxt = (
                f"[{tag_res}] {sc.name} | lifted={has_lifted_gt} | max_box_z={max_obj_z_gt:.2f}m | "
                f"end_err={end_xy_err*100:.1f}cm | end_pel_z={end_pel_z:.2f}m | fault='{safety_fault_reason or 'none'}'"
            )
            end_frame = _draw_hud(
                rgb_end,
                mode_tag=mode_tag,
                scenario_title=sc.name,
                sim_time_s=float(self.runtime.step_count) * self.control_dt,
                status_line=f"RESULT={tag_res} | pushes={len(pushes_triggered)}/{len(sc.pushes)}",
                metrics_line=f"min_pel_z={min_pelvis_z:.2f}m | end_tilt={end_tilt_deg:.1f}deg | goal_err={end_xy_err*100:.1f}cm",
                depth_panel=dep_panel,
                footer_banner=(ftxt, col_res),
            )
            for _ in range(35):  # 1.4s result hold
                record_frames.append(end_frame)

        return {
            "scenario": sc.name,
            "mode": self.mode,
            "passed": passed,
            "wall_sec": round(time.perf_counter() - t_wall0, 2),
            "active_steps": int(self.runtime.step_count),
            "safety_fault_reason": safety_fault_reason,
            "pushes_triggered": pushes_triggered,
            "lifted_gt": bool(has_lifted_gt),
            "latched": bool(self.runtime.is_latched and not self.runtime.is_safe_standing),
            "max_obj_z_m": round(max_obj_z_gt, 4),
            "settled_xy_err_m": round(settled_xy_err, 4),
            "end_xy_err_m": round(end_xy_err, 4),
            "end_obj_z_m": round(float(end_obj[2]), 4),
            "end_pelvis_z_m": round(end_pel_z, 4),
            "min_pelvis_z_m": round(min_pelvis_z, 4),
            "end_tilt_deg": round(end_tilt_deg, 2),
            "fusion_state_steps": state_counts,
            "median_vision_pos_err_cm": round(float(np.median(vis_errs) * 100.0), 2) if vis_errs else None,
            "median_blind_fk_err_cm": round(float(np.median(fk_errs) * 100.0), 2) if fk_errs else None,
        }


def main() -> None:
    p = argparse.ArgumentParser(description="500Hz MuJoCo Box-Disturbance Evaluation & MP4 Video Comparison.")
    p.add_argument("--mode", choices=["legacy_pose", "e2e_depth"], default="legacy_pose")
    p.add_argument("--tracker_ckpt", type=str, required=True)
    p.add_argument("--generator_ckpt", type=str, required=True)
    p.add_argument("--motion_folder", type=str, required=True)
    p.add_argument("--scenarios", type=str, nargs="+", default=list(SCENARIOS.keys()))
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--tag", type=str, default="BASELINE fusion v6.0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--video_width", type=int, default=960)
    p.add_argument("--video_height", type=int, default=540)
    p.add_argument("--add_depth_noise", action="store_true", default=False)
    args = p.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = DisturbanceEvalRunner(
        mode=args.mode,
        tracker_ckpt=args.tracker_ckpt,
        generator_ckpt=args.generator_ckpt,
        motion_folder=args.motion_folder,
        video_width=args.video_width,
        video_height=args.video_height,
        add_depth_noise=args.add_depth_noise,
    )
    all_frames: list[np.ndarray] = []
    results: dict[str, Any] = {}
    try:
        for sc_name in args.scenarios:
            sc = SCENARIOS[sc_name]
            sc_frames: list[np.ndarray] = []
            print(f"\n>>> Running [{args.mode}] {sc.title} ...")
            rep = runner.run_scenario(sc, seed=args.seed, record_frames=sc_frames, video_stride=2, mode_tag=args.tag)
            results[sc_name] = rep
            print(
                f"    [{sc_name}] pass={rep['passed']} | lifted={rep['lifted_gt']} | "
                f"max_z={rep['max_obj_z_m']:.2f}m | end_err={rep['end_xy_err_m']*100:.1f}cm | "
                f"end_pel_z={rep['end_pelvis_z_m']:.2f}m | fault='{rep['safety_fault_reason']}' | "
                f"pushes={len(rep['pushes_triggered'])}/{len(sc.pushes)} | wall={rep['wall_sec']:.1f}s"
            )
            # Save per-scenario clip
            sc_mp4 = out_dir / f"{args.mode}_{sc_name}.mp4"
            with imageio.get_writer(str(sc_mp4), fps=25, codec="libx264", macro_block_size=None) as w:
                for fr in sc_frames:
                    w.append_data(fr)
            all_frames.extend(sc_frames)
    finally:
        runner.close()

    reel_mp4 = out_dir / f"{args.mode}_disturbance_comparison_reel.mp4"
    with imageio.get_writer(str(reel_mp4), fps=25, codec="libx264", macro_block_size=None) as w:
        for fr in all_frames:
            w.append_data(fr)

    summary = {
        "mode": args.mode,
        "tag": args.tag,
        "tracker_ckpt": str(Path(args.tracker_ckpt).resolve()),
        "generator_ckpt": str(Path(args.generator_ckpt).resolve()),
        "pass_count": sum(1 for v in results.values() if v["passed"]),
        "total_scenarios": len(results),
        "reel_mp4": str(reel_mp4),
        "scenarios": results,
    }
    out_json = out_dir / f"{args.mode}_disturbance_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== DONE: {summary['pass_count']}/{summary['total_scenarios']} PASSED ===")
    print(f"Combined MP4 : {reel_mp4}")
    print(f"Metrics JSON : {out_json}")


if __name__ == "__main__":
    main()
