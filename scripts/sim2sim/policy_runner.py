"""Zero-IsaacLab Policy & Physics Runner for Local MuJoCo Sim-to-Sim Deployment.

Supports:
1. Both checkpoint formats seamlessly:
   - SuperMimic fused checkpoints (`format="supermimic_sugar_v2"`, `policy_state_dict`)
   - Original SUGAR RSL-RL / BCPPO `demo_ckpts/<TASK>/tracker.pt` (`model_state_dict`, pure PyTorch)
2. Both Sim-to-Sim execution modes:
   - `replay`: Open-loop reference command playback from `data/<TASK>/data_xxx` (isolates low-level Tracker & PD physics)
   - `autonomous`: Closed-loop 10Hz `GeneratorWrapper` (`generator.ckpt`) + 50Hz `Tracker` (`tracker.pt`) + 500Hz MuJoCo
     (works with dataset trajectories OR completely standalone custom initial/target object poses + live mouse target dragging!)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
_SUGAR_IL_SRC = _FUSION_ROOT / "source" / "sugar_il"
for _p in (_SUGAR_RL_SRC, _SUGAR_IL_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sugar_rl.pickle_compat import load_pickle_compat  # noqa: E402
from sugar_rl.supermimic.hoi_task import HISTORY_LEN, TRACKER_OBS_DIM, TrackerHistoryState  # noqa: E402
from sugar_rl.supermimic.rotations import (  # noqa: E402
    quat_apply_inverse,
    quat_mul,
    quat_normalize,
    rotmat_to_quat,
    subtract_frame_transforms,
    sugar_rot6d_from_quat,
)
from sugar_rl.supermimic.trainer import load_supermimic_policy  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    build_g1_actuator_params,
)

from .scene_builder import (  # noqa: E402
    G1_ISAACLAB_BFS_JOINT_NAMES,
    Sim2SimTaskSpec,
    build_mujoco_scene_xml,
)
from scripts.sim2real.depth_box_perception import (  # noqa: E402
    BoxDetectionResult,
    DepthBoxEstimator,
    DepthIntrinsics,
)
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1NumpyKinematics,
    build_joint_permutation,
    make_se3,
    quat_to_rotmat_np,
    rotmat_to_quat_np as _np_rotmat_to_quat,
)
from scripts.sim2real.pose_fusion_fsm import BoxPoseFusionFSM  # noqa: E402


# -----------------------------------------------------------------------------
# Dual-Format Tracker Checkpoint Adapter (SuperMimic `.pt` + SUGAR `demo_ckpts`)
# -----------------------------------------------------------------------------

class _LegacyRslRlActorWrapper(nn.Module):
    """Pure-PyTorch inference wrapper for original SUGAR RSL-RL `demo_ckpts` (`model_state_dict`)."""

    def __init__(self, state_dict: dict[str, Tensor], obs_dim: int, action_dim: int) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        actor_w_keys = sorted(
            [k for k in state_dict.keys() if k.startswith("actor.") and k.endswith(".weight")],
            key=lambda x: int(x.split(".")[1]),
        )
        if not actor_w_keys:
            raise ValueError("Legacy RSL-RL checkpoint missing 'actor.*.weight' keys.")

        layers: list[nn.Module] = []
        for idx, w_key in enumerate(actor_w_keys):
            layer_idx = w_key.split(".")[1]
            b_key = f"actor.{layer_idx}.bias"
            w = state_dict[w_key]
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(state_dict[b_key])
            layers.append(lin)
            if idx < len(actor_w_keys) - 1:
                layers.append(nn.ELU())
        self.actor = nn.Sequential(*layers)

        # Optional empirical normalizer compatibility
        self.has_norm = "actor_obs_normalizer._mean" in state_dict and "actor_obs_normalizer._std" in state_dict
        if self.has_norm:
            self.register_buffer("obs_mean", state_dict["actor_obs_normalizer._mean"].view(-1).float())
            self.register_buffer("obs_std", state_dict["actor_obs_normalizer._std"].view(-1).float().clamp_min(1e-6))

    @torch.no_grad()
    def act_inference(self, obs: Tensor) -> Tensor:
        x = (obs - self.obs_mean) / self.obs_std if self.has_norm else obs
        return self.actor(x)


@dataclass
class LoadedTrackerBundle:
    """Unified Tracker policy + exact joint ordering & actuator parameters."""

    policy: nn.Module
    ckpt_format: str               # "supermimic" | "rsl_rl_legacy"
    joint_names: list[str]         # 29 joint names in policy observation/action order
    default_joint_pos: Tensor      # (29,) in `joint_names` order
    action_scale: Tensor           # (29,) in `joint_names` order
    stiffness: Tensor              # (29,) in `joint_names` order
    damping: Tensor                # (29,) in `joint_names` order
    effort_limit: Tensor           # (29,) in `joint_names` order


def _infer_joint_order_from_default_pos(default_q: Tensor) -> list[str]:
    """Distinguish IsaacLab BFS vs Unitree SDK DFS joint order via `default_joint_pos` signature."""
    q_cpu = default_q.detach().cpu().float().view(29)
    bfs_q = build_g1_actuator_params(G1_ISAACLAB_BFS_JOINT_NAMES, device="cpu").default_joint_pos
    sdk_q = build_g1_actuator_params(G1_29DOF_SDK_JOINT_NAMES, device="cpu").default_joint_pos
    err_bfs = float((q_cpu - bfs_q).abs().max().item())
    err_sdk = float((q_cpu - sdk_q).abs().max().item())
    return list(G1_ISAACLAB_BFS_JOINT_NAMES) if err_bfs <= err_sdk else list(G1_29DOF_SDK_JOINT_NAMES)


def load_tracker_checkpoint(
    ckpt_path: str | Path,
    device: torch.device | str = "cuda",
) -> LoadedTrackerBundle:
    """Load either a SuperMimic `tracker.pt` or an original SUGAR `demo_ckpts` `tracker.pt`."""
    dev = torch.device(device)
    payload = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint file (expected dict): {ckpt_path}")

    if "policy_state_dict" in payload:
        from sugar_rl.supermimic.networks import MultiEncoderDepthPolicy, StandaloneDepthTrackerPolicy

        pol = load_supermimic_policy(ckpt_path, device=dev)
        if isinstance(pol, MultiEncoderDepthPolicy):
            dep_pol = StandaloneDepthTrackerPolicy(
                cmd_dim=pol.cmd_dim,
                history_len=pol.history_len,
                action_dim=pol.action_dim,
                depth_shape=pol.depth_shape,
                depth_feat_dim=pol.depth_feat_dim,
                latent_dim=pol.latent_dim,
                depth_hidden_dims=pol.depth_hidden_dims,
                dec_hidden_dims=pol.dec_hidden_dims,
                use_ref_residual=pol.use_ref_residual,
                joint_names=pol.joint_names,
                legs_use_residual=pol.legs_use_residual,
            ).to(dev)
            dep_pol.load_state_dict(pol.export_depth_tracker_state_dict(), strict=True)
            dep_pol.eval()
            pol = dep_pol
        elif not isinstance(pol, StandaloneDepthTrackerPolicy) and pol.obs_dim != TRACKER_OBS_DIM:
            raise ValueError(
                f"Checkpoint '{ckpt_path}' has obs_dim={pol.obs_dim} (likely a Stage 1 Refiner checkpoint of 890-D). "
                f"Sim-to-Sim requires a 510-D Tracker or StandaloneDepthTrackerPolicy checkpoint."
            )
        j_names = getattr(pol, "joint_names", None)
        if not j_names or len(j_names) != 29:
            j_names = _infer_joint_order_from_default_pos(pol.default_joint_pos)
        act_params = build_g1_actuator_params(j_names, device=dev)
        return LoadedTrackerBundle(
            policy=pol,
            ckpt_format="supermimic_depth" if isinstance(pol, StandaloneDepthTrackerPolicy) else "supermimic",
            joint_names=list(j_names),
            default_joint_pos=pol.default_joint_pos.detach().clone().to(dev),
            action_scale=pol.action_scale.detach().clone().to(dev),
            stiffness=act_params.stiffness,
            damping=act_params.damping,
            effort_limit=act_params.effort_limit,
        )

    if "model_state_dict" in payload:
        sd = {k: v.to(dev) if isinstance(v, Tensor) else v for k, v in payload["model_state_dict"].items()}
        first_w = next(v for k, v in sorted(sd.items()) if k.startswith("actor.") and k.endswith(".weight"))
        obs_dim = int(first_w.shape[1])
        if obs_dim != TRACKER_OBS_DIM:
            raise ValueError(
                f"Legacy RSL-RL checkpoint '{ckpt_path}' has obs_dim={obs_dim}, expected {TRACKER_OBS_DIM} (`tracker.pt`)."
            )
        legacy_pol = _LegacyRslRlActorWrapper(sd, obs_dim=obs_dim, action_dim=29).to(dev)
        legacy_pol.eval()
        j_names = list(G1_ISAACLAB_BFS_JOINT_NAMES)
        act_params = build_g1_actuator_params(j_names, device=dev)
        return LoadedTrackerBundle(
            policy=legacy_pol,
            ckpt_format="rsl_rl_legacy",
            joint_names=j_names,
            default_joint_pos=act_params.default_joint_pos,
            action_scale=act_params.action_scale,
            stiffness=act_params.stiffness,
            damping=act_params.damping,
            effort_limit=act_params.effort_limit,
        )

    raise ValueError(
        f"Unrecognized Tracker checkpoint format in '{ckpt_path}' "
        f"(keys={list(payload.keys())[:8]})."
    )


# -----------------------------------------------------------------------------
# Reference Clip Loader (for `--mode replay` and optional `--motion_folder` init)
# -----------------------------------------------------------------------------

@dataclass
class MotionClipData:
    """Single 50Hz reference trajectory clip loaded from `data/<TASK>/data_xxx`."""

    clip_name: str
    length: int
    joint_pos_bfs: Tensor       # (T, 29) in IsaacLab BFS joint order
    joint_vel_bfs: Tensor       # (T, 29)
    root_pos_w: Tensor          # (T, 3) pelvis world pos
    root_quat_w: Tensor         # (T, 4) pelvis world quat (wxyz)
    root_lin_vel_w: Tensor      # (T, 3) pelvis world linear vel
    root_ang_vel_w: Tensor      # (T, 3) pelvis world angular vel
    obj_pos_w: Tensor           # (T, 3)
    obj_quat_w: Tensor          # (T, 4) wxyz
    obj_lin_vel_w: Tensor       # (T, 3)
    obj_ang_vel_w: Tensor       # (T, 3)
    contact_label: Tensor       # (T, 1) float in {0.0, 1.0}


def load_single_motion_clip(
    motion_folder: str | Path,
    motion_index: int = 0,
    device: torch.device | str = "cpu",
) -> MotionClipData:
    """Load one `data_xxx` clip from a SUGAR dataset folder (`data/<TASK>` or `rl_dataset`)."""
    folder = Path(motion_folder).resolve()
    if (folder / "robot_50hz.npz").exists():
        clip_dir = folder
    else:
        sub_dirs = sorted([d for d in folder.glob("data_*") if d.is_dir()])
        if not sub_dirs:
            raise FileNotFoundError(f"No 'data_*' trajectory folders found inside: {folder}")
        clip_dir = sub_dirs[int(motion_index) % len(sub_dirs)]

    with np.load(clip_dir / "robot_50hz.npz") as rob_npz:
        jp_np = np.asarray(rob_npz["joint_pos"], dtype=np.float32)
        jv_np = np.asarray(rob_npz["joint_vel"], dtype=np.float32)
        explicit_order = str(rob_npz["joint_order"].item()).lower() if "joint_order" in rob_npz.files else ""
        is_sdk_clip = (
            explicit_order == "sdk"
            or (
                explicit_order not in ("bfs", "sim", "isaac")
                and ((clip_dir / "clip_meta.json").is_file() or (clip_dir / "phase_meta_50hz.npz").is_file())
            )
        )
        if is_sdk_clip and jp_np.shape[-1] == 29:
            sdk_map = {n: idx for idx, n in enumerate(G1_29DOF_SDK_JOINT_NAMES)}
            sdk_to_bfs = [sdk_map[n] for n in G1_ISAACLAB_BFS_JOINT_NAMES]
            jp_np = jp_np[:, sdk_to_bfs]
            jv_np = jv_np[:, sdk_to_bfs]
        jpos = torch.as_tensor(jp_np, dtype=torch.float32, device=device)
        jvel = torch.as_tensor(jv_np, dtype=torch.float32, device=device)
        bpos = torch.as_tensor(rob_npz["body_pos_w"], dtype=torch.float32, device=device)
        bquat = torch.as_tensor(rob_npz["body_quat_w"], dtype=torch.float32, device=device)
        blin = torch.as_tensor(rob_npz["body_lin_vel_w"], dtype=torch.float32, device=device)
        bang = torch.as_tensor(rob_npz["body_ang_vel_w"], dtype=torch.float32, device=device)

    with open(clip_dir / "obj_motion_global_50hz.pkl", "rb") as f:
        obj_pkl = load_pickle_compat(f)

    contact_np = np.load(clip_dir / "contact_labels_50hz.npy")
    T = min(int(jpos.shape[0]), int(len(obj_pkl["obj_trans"])), int(len(contact_np)))

    obj_pos = torch.as_tensor(obj_pkl["obj_trans"][:T], dtype=torch.float32, device=device)
    obj_rot = torch.as_tensor(obj_pkl["obj_rot"][:T], dtype=torch.float32, device=device)
    obj_quat = quat_normalize(rotmat_to_quat(obj_rot))
    obj_lin = torch.as_tensor(obj_pkl["obj_lin_vel"][:T], dtype=torch.float32, device=device)
    obj_ang = torch.as_tensor(obj_pkl["obj_ang_vel"][:T], dtype=torch.float32, device=device)
    contact = torch.as_tensor(contact_np[:T], dtype=torch.float32, device=device).reshape(T, 1)

    # Index 0 of `body_*_w` is always `pelvis` in both 35-body raw and 14-body rollout datasets
    return MotionClipData(
        clip_name=clip_dir.name,
        length=T,
        joint_pos_bfs=jpos[:T],
        joint_vel_bfs=jvel[:T],
        root_pos_w=bpos[:T, 0],
        root_quat_w=quat_normalize(bquat[:T, 0]),
        root_lin_vel_w=blin[:T, 0],
        root_ang_vel_w=bang[:T, 0],
        obj_pos_w=obj_pos,
        obj_quat_w=obj_quat,
        obj_lin_vel_w=obj_lin,
        obj_ang_vel_w=obj_ang,
        contact_label=contact,
    )


# -----------------------------------------------------------------------------
# Main Closed-Loop MuJoCo Sim-to-Sim Runner
# -----------------------------------------------------------------------------

class MuJoCoSim2SimRunner:
    """50Hz Policy + 10Hz Diffusion Planner + 500Hz MuJoCo Physics Runner across all 6 SUGAR tasks."""

    def __init__(
        self,
        task_name: str,
        tracker_ckpt: str | Path,
        mode: str = "autonomous",
        generator_ckpt: str | Path | None = None,
        descriptions_dir: str | Path | None = None,
        motion_folder: str | Path | None = None,
        motion_index: int = 0,
        sim_dt: float = 0.002,
        control_dt: float = 0.02,
        generator_call_interval: int = 20,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        scene_xml_out: str | Path | None = None,
        cmd_lag_steps: int = 5,
        init_cmd_mode: str = "auto",
        start_blend_steps: int = 10,
        crossfade_steps: int = 4,
        rtc_mode: str = "off",
        rtc_overlap_steps: int = 4,
        rtc_delay_steps: int = 0,
        rtc_guidance_weight: float = 1.0,
        enable_settle_latch: bool = True,
        settle_latch_xy_thresh: float = 0.55,
        settle_latch_frames: int = 10,
        latch_posture_ramp_steps: int = 40,
        enable_deadlock_escape: bool = True,
        canonicalize_box_c4: bool = False,
        action_delay_steps: int = 0,
        action_delay_ms: float = 0.0,
        cam_delay_steps: int = 0,
        cam_zoh_period: int = 1,
        gen_async_delay_steps: int = 0,
        onboard_depth_sim: bool = False,
        lio_zoh_period: int = 5,
        action_ema_alpha: float = 1.0,
        substep_interp: bool = False,
        obj_mass_kg: float | None = None,
        obj_pos_noise_std: float = 0.0,
        obj_ori_noise_deg: float = 0.0,
        imu_ang_vel_noise_std: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if mode not in ("replay", "autonomous"):
            raise ValueError(f"Unsupported mode '{mode}'. Expected 'replay' or 'autonomous'.")
        if mode == "autonomous" and generator_ckpt is None:
            raise ValueError("`--generator_ckpt` is required when running in `--mode autonomous`.")
        if mode == "replay" and motion_folder is None:
            raise ValueError("`--motion_folder` is required when running in `--mode replay`.")
        if init_cmd_mode not in ("auto", "walk_guide", "zero_stand"):
            raise ValueError(
                f"Unsupported init_cmd_mode '{init_cmd_mode}'. Expected 'auto', 'walk_guide', or 'zero_stand'."
            )

        self.mode = mode
        self.device = torch.device(device)
        self.sim_dt = float(sim_dt)
        self.control_dt = float(control_dt)
        self.decimation = max(1, int(round(self.control_dt / self.sim_dt)))
        self.generator_call_interval = int(generator_call_interval)
        self.cmd_lag_steps = max(1, int(cmd_lag_steps))
        self.init_cmd_mode = str(init_cmd_mode)
        self.start_blend_steps = max(0, int(start_blend_steps))
        self.crossfade_steps = max(0, int(crossfade_steps))
        self.rtc_mode = str(rtc_mode)
        self.rtc_overlap_steps = max(0, int(rtc_overlap_steps))
        self.rtc_delay_steps = max(0, int(rtc_delay_steps))
        self.rtc_guidance_weight = float(rtc_guidance_weight)
        self.enable_settle_latch = bool(enable_settle_latch)
        self.settle_latch_xy_thresh = max(0.10, float(settle_latch_xy_thresh))
        self.settle_latch_frames = max(1, int(settle_latch_frames))
        self.latch_posture_ramp_steps = max(1, int(latch_posture_ramp_steps))
        self.enable_deadlock_escape = bool(enable_deadlock_escape)
        self.canonicalize_box_c4 = bool(canonicalize_box_c4)
        self.action_delay_steps = max(0, int(action_delay_steps))
        self.action_delay_substeps = (
            max(0, int(round((float(action_delay_ms) * 1.0e-3) / self.sim_dt)))
            if float(action_delay_ms) > 0.0
            else 0
        )
        self.cam_delay_steps = max(0, int(cam_delay_steps))
        self.cam_zoh_period = max(1, int(cam_zoh_period))
        self.gen_async_delay_steps = max(0, int(gen_async_delay_steps))
        self.onboard_depth_sim = bool(onboard_depth_sim)
        self.lio_zoh_period = max(1, int(lio_zoh_period))
        self.action_ema_alpha = max(1e-3, min(1.0, float(action_ema_alpha)))
        self.substep_interp = bool(substep_interp)
        self.obj_mass_kg = float(obj_mass_kg) if obj_mass_kg is not None else None
        self.obj_pos_noise_std = max(0.0, float(obj_pos_noise_std))
        self.obj_ori_noise_deg = max(0.0, float(obj_ori_noise_deg))
        self.imu_ang_vel_noise_std = max(0.0, float(imu_ang_vel_noise_std))
        self.default_seed = seed
        self.active_seed: int | None = seed

        # 1. Build task-aligned MuJoCo scene XML & compile MjModel / MjData
        self.xml_path, self.spec, self.asset_report = build_mujoco_scene_xml(
            task_name=task_name,
            descriptions_dir=descriptions_dir,
            sim_dt=self.sim_dt,
            output_xml_path=scene_xml_out,
            motion_folder=motion_folder,
        )
        self.mj_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mj_data = mujoco.MjData(self.mj_model)

        # 2. Load Tracker policy & resolve exact 29-DoF joint bijection
        self.tracker = load_tracker_checkpoint(tracker_ckpt, device=self.device)
        self.history_len: int = int(getattr(self.tracker.policy, "history_len", HISTORY_LEN))
        self._depth_cam: Any = None
        self._depth_fk: Any = None
        self.last_depth_img: np.ndarray | None = None
        if self.tracker.ckpt_format == "supermimic_depth":
            from sugar_rl.supermimic.depth_camera import (
                DynamicBoxDepthCamera,
                G1DepthCameraCfg,
                extract_g1_capsules_from_fk,
            )
            from sugar_rl.supermimic.rotations import quat_to_rotmat
            from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics

            self._quat_to_rotmat = quat_to_rotmat
            self._extract_g1_capsules_from_fk = extract_g1_capsules_from_fk
            d_cfg = G1DepthCameraCfg(
                nominal_box_size_xyz=tuple(2.0 * float(h) for h in self.spec.default_half_extents),
            )
            self._depth_cam = DynamicBoxDepthCamera(d_cfg, compile_kernels=False).to(self.device)
            self._depth_fk = FastTreeKinematics(env_joint_names=self.tracker.joint_names, device=self.device)
        self._setup_mujoco_indices()

        # 3. Optional dataset clip (used by `replay` and optional `autonomous` initial/target sampling)
        self.clip: MotionClipData | None = (
            load_single_motion_clip(motion_folder, motion_index=motion_index, device=self.device)
            if motion_folder is not None
            else None
        )

        # 4. Optional high-level Diffusion Generator (`sugar_il`)
        self.generator: Any = None
        self.downsample_rate: int = 5
        self.supports_stand_start: bool = False
        if self.mode == "autonomous":
            from sugar_il.wrapper.sugar_il_wrapper import DOWNSAMPLE_RATE, GeneratorObs, GeneratorWrapper

            self._GeneratorObs = GeneratorObs
            self.downsample_rate = int(DOWNSAMPLE_RATE)
            self.generator = GeneratorWrapper.load(str(generator_ckpt), device=str(self.device))
            self.supports_stand_start = bool(getattr(self.generator.cfg, "supports_stand_start", False))
            n_obs = int(self.generator.n_obs_steps)
            n_act = int(self.generator.n_action_steps)
            obs_buf_len = (n_obs - 1) * self.downsample_rate + 1
            act_buf_len = (n_act - 1) * self.downsample_rate + 1
            if self.generator_call_interval > act_buf_len:
                self.generator_call_interval = act_buf_len

            self.gen_obs_buffer: dict[str, Tensor] = {
                "obj_pos_b": torch.zeros(1, obs_buf_len, 3, device=self.device),
                "obj_ori_b": torch.zeros(1, obs_buf_len, 4, device=self.device),
                "joint_pos": torch.zeros(1, obs_buf_len, 29, device=self.device),
                "project_gravity": torch.zeros(1, obs_buf_len, 3, device=self.device),
                "target_obj_pos_b": torch.zeros(1, obs_buf_len, 3, device=self.device),
                "target_obj_ori_b": torch.zeros(1, obs_buf_len, 4, device=self.device),
                "last_command": torch.zeros(1, obs_buf_len, 36, device=self.device),
            }
            self.gen_cmd_buffer = torch.zeros(1, act_buf_len, 36, device=self.device)
            self.gen_cmd_buffer_bfs = torch.zeros(1, act_buf_len, 36, device=self.device)

        # Runtime state buffers
        self.step_count: int = 0
        self.last_action = torch.zeros(1, 29, device=self.device)
        self.last_command = torch.zeros(1, 1, 36, device=self.device)
        self.cmd_exec_hist = torch.zeros(1, self.cmd_lag_steps, 36, device=self.device)
        self.current_cmd_36 = torch.zeros(1, 36, device=self.device)
        self.current_cmd_36_bfs = torch.zeros(1, 36, device=self.device)
        self.prev_exec_cmd_36 = torch.zeros(1, 36, device=self.device)
        self.history: TrackerHistoryState | None = None
        self.target_pos_w = torch.tensor([self.spec.default_target_pos], dtype=torch.float32, device=self.device)
        self.target_quat_w = torch.tensor([self.spec.default_target_quat], dtype=torch.float32, device=self.device)

        # Phase I state: steady-state placement latch, pre-latch KPI snapshot, deadlock escape, static C4
        self.rest_obj_z = (
            float(self.spec.default_obj_pos[2])
            if self.spec.task_name in ("CarryBox", "PushBox", "KickBox", "SitChair")
            else float(self.spec.default_half_extents[2])
        )
        self.has_lifted_box: bool = False
        self.max_obj_z: float = self.rest_obj_z
        self.settle_counter: int = 0
        self.is_latched: bool = False
        self.latch_step: int = -1
        self.latched_target_xy = torch.zeros(2, device=self.device)
        self.latched_goal_dist_xy: float = 0.0
        self.latched_q_pol = torch.zeros(1, 29, device=self.device)
        self.latched_q_bfs = torch.zeros(1, 29, device=self.device)
        self.latched_target_q_pol = torch.zeros(1, 29, device=self.device)
        self.latched_target_q_bfs = torch.zeros(1, 29, device=self.device)
        self.latched_start_cmd_bfs = torch.zeros(1, 36, device=self.device)
        self.gen_plan_step: int = 0
        self._replanned_prev_step: bool = False
        self.deadlock_counter: int = 0
        self.deadlock_escapes: int = 0
        self._snap_settle_counter: int = 0
        self.first_settle_step: int = -1
        self.placement_err_xy_at_settle: float = float("nan")
        self.c4_box_quat_mul: Tensor | None = None
        self.last_cmd_jump_rad: float = 0.0
        self._action_delay_queue: list[np.ndarray] = []
        self._action_delay_seeded: bool = False
        self._substep_q_delay_queue: list[np.ndarray] = []
        self._cam_obs_queue: list[tuple[Tensor, Tensor, Tensor]] = []
        self._latched_cam_obs: tuple[Tensor, Tensor, Tensor] | None = None
        self._ema_action_np: np.ndarray | None = None
        self._prev_q_target_np: np.ndarray | None = None
        self._obs_noise_rng = np.random.default_rng(0)
        self._cur_obs_st: dict[str, Tensor] | None = None
        self.is_safe_standing: bool = False
        self._pending_async_gen: tuple[int, int, Tensor] | None = None  # (trigger_step, ready_step, raw_pred_bfs)

        # Stage-0 virtual onboard D435i pure-depth perception + blind-zone palm FK + 10Hz LIO ZOH
        self._d435_renderer: mujoco.Renderer | None = None
        self._d435_scene_opt: mujoco.MjvOption | None = None
        self._d435_intr = DepthIntrinsics.from_fovy(width=424, height=240, fovy_deg=58.0)
        self._kin_np = G1NumpyKinematics()
        self._pol_to_sdk_np = build_joint_permutation(self.tracker.joint_names, G1_29DOF_SDK_JOINT_NAMES)
        box_dims = tuple(2.0 * float(h) for h in self.spec.default_half_extents)
        self._depth_estimator = DepthBoxEstimator(box_dims_xyz=box_dims)
        self._fusion_fsm = BoxPoseFusionFSM(box_rest_z_m=self.rest_obj_z, fk_entry_dist_m=0.36)
        self._depth_det_queue: list[BoxDetectionResult | None] = []
        self._latched_lio_anchor: tuple[Tensor, Tensor, np.ndarray] | None = None
        self.last_fusion_state: str = "ONBOARD_INIT" if self.onboard_depth_sim else "GT"
        self.last_vision_pos_err_m: float = 0.0
        if self.onboard_depth_sim:
            self._init_d435_depth_renderer()

    def _setup_mujoco_indices(self) -> None:
        """Build exact index permutations between MuJoCo qpos/qvel/ctrl and Policy 29-DoF joint order."""
        self.pelvis_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.obj_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "obj")
        self.target_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "target_vis")
        self.left_ankle_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_ankle_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.target_mocap_id = int(self.mj_model.body_mocapid[self.target_body_id])

        if min(self.pelvis_body_id, self.torso_body_id, self.obj_body_id) < 0:
            raise RuntimeError("MuJoCo model missing required bodies ('pelvis', 'torso_link', 'obj').")

        pelvis_jnt_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint")
        obj_jnt_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "obj_freejoint")
        self.pelvis_qpos_adr = int(self.mj_model.jnt_qposadr[pelvis_jnt_id])  # 0
        self.pelvis_dof_adr = int(self.mj_model.jnt_dofadr[pelvis_jnt_id])    # 0
        self.obj_qpos_adr = int(self.mj_model.jnt_qposadr[obj_jnt_id])        # 36
        self.obj_dof_adr = int(self.mj_model.jnt_dofadr[obj_jnt_id])          # 35

        # For each of the 29 policy joints, find its exact qpos, qvel, and actuator index in MuJoCo
        qpos_adrs, dof_adrs, ctrl_ids = [], [], []
        for j_name in self.tracker.joint_names:
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, j_name)
            aid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, j_name)
            if jid < 0 or aid < 0:
                raise RuntimeError(f"Joint or motor '{j_name}' not found in MuJoCo model!")
            qpos_adrs.append(int(self.mj_model.jnt_qposadr[jid]))
            dof_adrs.append(int(self.mj_model.jnt_dofadr[jid]))
            ctrl_ids.append(int(aid))

        self.pol_qpos_adrs = np.asarray(qpos_adrs, dtype=np.int64)
        self.pol_dof_adrs = np.asarray(dof_adrs, dtype=np.int64)
        self.pol_ctrl_ids = np.asarray(ctrl_ids, dtype=np.int64)

        # Permutation from IsaacLab BFS dataset joint order -> Policy joint order
        bfs_name_to_idx = {n: i for i, n in enumerate(G1_ISAACLAB_BFS_JOINT_NAMES)}
        self.bfs_to_pol_idx = torch.tensor(
            [bfs_name_to_idx[n] for n in self.tracker.joint_names],
            dtype=torch.long,
            device=self.device,
        )
        self.pol_to_bfs_idx = torch.argsort(self.bfs_to_pol_idx)

        # Numpy actuator gains in Policy joint order & sync to MuJoCo `<position>` implicit PD actuators
        self.kp_np = self.tracker.stiffness.detach().cpu().numpy().astype(np.float64)
        self.kd_np = self.tracker.damping.detach().cpu().numpy().astype(np.float64)
        self.eff_np = self.tracker.effort_limit.detach().cpu().numpy().astype(np.float64)
        self.q_def_np = self.tracker.default_joint_pos.detach().cpu().numpy().astype(np.float64)
        self.scale_np = self.tracker.action_scale.detach().cpu().numpy().astype(np.float64)

        self._use_implicit_pos_actuators = bool(
            np.all(self.mj_model.actuator_biastype[self.pol_ctrl_ids] == int(mujoco.mjtBias.mjBIAS_AFFINE))
        )
        if self._use_implicit_pos_actuators:
            for idx_p, aid in enumerate(self.pol_ctrl_ids):
                kp, kd, eff = self.kp_np[idx_p], self.kd_np[idx_p], self.eff_np[idx_p]
                self.mj_model.actuator_gainprm[aid, 0] = kp
                self.mj_model.actuator_biasprm[aid, 0] = 0.0
                self.mj_model.actuator_biasprm[aid, 1] = -kp
                self.mj_model.actuator_biasprm[aid, 2] = -kd
                self.mj_model.actuator_forcerange[aid, 0] = -eff
                self.mj_model.actuator_forcerange[aid, 1] = eff

        # Optional object mass override (scales both mass & inertia uniformly for stress testing)
        if self.obj_mass_kg is not None and self.obj_mass_kg > 0.0 and self.obj_body_id >= 0:
            orig_m = float(self.mj_model.body_mass[self.obj_body_id])
            if orig_m > 1e-8:
                m_scale = self.obj_mass_kg / orig_m
                self.mj_model.body_mass[self.obj_body_id] = self.obj_mass_kg
                self.mj_model.body_inertia[self.obj_body_id] *= m_scale
                mujoco.mj_setConst(self.mj_model, self.mj_data)

        # Precompute 3x3 object inertia tensor in `obj` local body frame for PhysX-isomorphic `angular_damping` (s^-1)
        iq = np.asarray(self.mj_model.body_iquat[self.obj_body_id], dtype=np.float64)
        iw, ix, iy, iz = iq[0], iq[1], iq[2], iq[3]
        R_iq = np.array(
            [
                [1.0 - 2.0 * (iy * iy + iz * iz), 2.0 * (ix * iy - iz * iw), 2.0 * (ix * iz + iy * iw)],
                [2.0 * (ix * iy + iz * iw), 1.0 - 2.0 * (ix * ix + iz * iz), 2.0 * (iy * iz - ix * iw)],
                [2.0 * (ix * iz - iy * iw), 2.0 * (iy * iz + ix * iw), 1.0 - 2.0 * (ix * ix + iy * iy)],
            ],
            dtype=np.float64,
        )
        I_diag = np.asarray(self.mj_model.body_inertia[self.obj_body_id], dtype=np.float64)
        self.obj_inertia_body_np = (R_iq * I_diag[None, :]) @ R_iq.T
        self._torso_vel6_buf = np.zeros(6, dtype=np.float64)

    def _init_d435_depth_renderer(self) -> None:
        """Create offscreen `d435_depth` renderer (`424x240`, `88.2°x58°`) hiding group-2 ghost `target_vis`."""
        if self._d435_renderer is not None:
            return
        cam_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "d435_depth")
        if cam_id < 0:
            raise RuntimeError("MuJoCo scene XML is missing `<camera name='d435_depth'/>` on `torso_link`.")
        self._d435_renderer = mujoco.Renderer(self.mj_model, height=self._d435_intr.height, width=self._d435_intr.width)
        self._d435_renderer.enable_depth_rendering()
        opt = mujoco.MjvOption()
        opt.geomgroup[2] = 0  # Hide semi-transparent green `target_vis` ghost marker from depth sensor!
        opt.sitegroup[:] = 0  # Hide coordinate triad sites
        self._d435_scene_opt = opt

    def close(self) -> None:
        if self._d435_renderer is not None:
            self._d435_renderer.close()
            self._d435_renderer = None

    def _render_and_fuse_onboard_sensors(
        self,
        st_gt: dict[str, Tensor],
        *,
        contact_intent: float,
        is_reset: bool = False,
    ) -> dict[str, Tensor]:
        """Run real onboard pure-depth geometry + 500Hz leg/waist FK + blind-zone palm FK FSM on virtual D435i."""
        assert self._d435_renderer is not None and self._d435_scene_opt is not None
        q_pol_np = st_gt["q"][0].detach().cpu().numpy().astype(np.float64)
        q_sdk_np = q_pol_np[self._pol_to_sdk_np]
        p_grav_np = st_gt["project_gravity"][0].detach().cpu().numpy().astype(np.float64)
        kin_st = self._kin_np.compute_state(q_sdk_np, project_gravity_pelvis=p_grav_np)

        # 10Hz (`lio_zoh_period=5`) ZOH odometry snapshot for world target projection & release ground latch
        if is_reset or self._latched_lio_anchor is None or (self.step_count % self.lio_zoh_period == 0):
            anc_p = st_gt["anchor_pos_w"].clone()
            anc_q = st_gt["anchor_quat_w"].clone()
            T_W_t = make_se3(
                quat_to_rotmat_np(anc_q[0].detach().cpu().numpy()),
                anc_p[0].detach().cpu().numpy(),
            )
            self._latched_lio_anchor = (anc_p, anc_q, T_W_t)
        lio_anc_p, lio_anc_q, T_W_torso = self._latched_lio_anchor

        # Render virtual D435i depth frame at `cam_zoh_period` (e.g. 2 = 25Hz; includes real robot arm occlusion!)
        should_capture = is_reset or (self.step_count % self.cam_zoh_period == 0)
        raw_det: BoxDetectionResult | None = None
        if should_capture:
            self._d435_renderer.update_scene(self.mj_data, camera="d435_depth", scene_option=self._d435_scene_opt)
            depth_img = self._d435_renderer.render()
            prev_hint = None if is_reset else self._fusion_fsm._last_pos_b
            raw_det = self._depth_estimator.detect(depth_img, self._d435_intr, kin_st, prev_obj_pos_b=prev_hint)

        if is_reset:
            init_pos = raw_det.obj_pos_b if (raw_det is not None and raw_det.valid) else st_gt["obj_pos_b"][0].detach().cpu().numpy()
            init_quat = raw_det.obj_quat_b if (raw_det is not None and raw_det.valid) else st_gt["obj_quat_b"][0].detach().cpu().numpy()
            ref_fwd_q = _np_rotmat_to_quat(kin_st.R_g_torso.T)
            self._fusion_fsm.reset(init_pos_b=init_pos, init_quat_b=init_quat, ref_forward_quat_b=ref_fwd_q)
            self._depth_det_queue = [raw_det for _ in range(max(1, self.cam_delay_steps))]

        has_arrived_frame = should_capture
        arrived_det = raw_det
        if self.cam_delay_steps > 0:
            if should_capture:
                arrived_det = self._depth_det_queue.pop(0)
                self._depth_det_queue.append(raw_det)
                has_arrived_frame = arrived_det is not None
            else:
                has_arrived_frame = False
                arrived_det = None

        fused = self._fusion_fsm.update(
            vision_det=arrived_det,
            has_new_vision_frame=has_arrived_frame,
            kin=kin_st,
            contact_intent=contact_intent,
            T_W_torso=T_W_torso,
        )
        self.last_fusion_state = fused.state
        gt_pos_b = st_gt["obj_pos_b"][0].detach().cpu().numpy()
        self.last_vision_pos_err_m = float(np.linalg.norm(fused.tracker_obj_pos_b - gt_pos_b))

        out = dict(st_gt)
        out["obj_pos_b"] = torch.as_tensor(fused.tracker_obj_pos_b, dtype=torch.float32, device=self.device).view(1, 3)
        out["obj_quat_b"] = torch.as_tensor(fused.tracker_obj_quat_b, dtype=torch.float32, device=self.device).view(1, 4)
        out["obj_ori_6d"] = torch.as_tensor(fused.tracker_obj_ori_6d, dtype=torch.float32, device=self.device).view(1, 6)
        out["gen_obj_pos_b"] = torch.as_tensor(fused.gen_obj_pos_b, dtype=torch.float32, device=self.device).view(1, 3)
        out["gen_obj_quat_b"] = torch.as_tensor(fused.gen_obj_quat_b, dtype=torch.float32, device=self.device).view(1, 4)
        out["lio_anchor_pos_w"] = lio_anc_p
        out["lio_anchor_quat_w"] = lio_anc_q
        out["onboard_pelvis_z"] = float(kin_st.pelvis_height_above_floor_m)
        out["onboard_max_ankle_z"] = float(kin_st.max_ankle_height_m)
        out["onboard_obj_z"] = float(fused.est_obj_z_above_floor_m)
        out["onboard_obj_speed"] = float(fused.est_obj_speed_mps)
        return out

    # ------------------------------------------------------------------
    # State Reading & Coordinate Conversions
    # ------------------------------------------------------------------

    def _noisy_obs_state(self, st: dict[str, Tensor]) -> dict[str, Tensor]:
        """Return observation-only noisy view of `st` without perturbing ground-truth eval tensors."""
        if (
            self.obj_pos_noise_std <= 0.0
            and self.obj_ori_noise_deg <= 0.0
            and self.imu_ang_vel_noise_std <= 0.0
        ):
            return st
        out = dict(st)
        rng = self._obs_noise_rng
        if self.imu_ang_vel_noise_std > 0.0:
            dw = rng.normal(0.0, self.imu_ang_vel_noise_std, size=(1, 3)).astype(np.float32)
            out["base_ang_vel"] = st["base_ang_vel"] + torch.from_numpy(dw).to(self.device)
        if self.obj_pos_noise_std > 0.0:
            dp = rng.normal(0.0, self.obj_pos_noise_std, size=(1, 3)).astype(np.float32)
            out["obj_pos_b"] = st["obj_pos_b"] + torch.from_numpy(dp).to(self.device)
        if self.obj_ori_noise_deg > 0.0:
            axis = rng.normal(0.0, 1.0, size=(3,))
            an = float(np.linalg.norm(axis))
            axis = axis / an if an > 1e-8 else np.array([0.0, 0.0, 1.0])
            ang = float(rng.normal(0.0, math.radians(self.obj_ori_noise_deg)))
            s_half = math.sin(0.5 * ang)
            dq = torch.tensor(
                [[math.cos(0.5 * ang), axis[0] * s_half, axis[1] * s_half, axis[2] * s_half]],
                dtype=torch.float32,
                device=self.device,
            )
            noisy_qb = quat_normalize(quat_mul(dq, st["obj_quat_b"]))
            out["obj_quat_b"] = noisy_qb
            out["obj_ori_6d"] = sugar_rot6d_from_quat(noisy_qb)
        return out

    def sync_target_from_viewer_mocap(self) -> None:
        """Read back `target_vis` mocap pose so Ctrl+Mouse dragging in `mujoco.viewer` updates the goal live!"""
        if self.target_mocap_id >= 0:
            m_pos = self.mj_data.mocap_pos[self.target_mocap_id]
            m_quat = self.mj_data.mocap_quat[self.target_mocap_id]
            self.target_pos_w = torch.as_tensor(m_pos, dtype=torch.float32, device=self.device).view(1, 3)
            self.target_quat_w = quat_normalize(
                torch.as_tensor(m_quat, dtype=torch.float32, device=self.device).view(1, 4)
            )

    def _read_mujoco_tensors(self) -> dict[str, Tensor]:
        """Extract exact sensor tensors from `mj_data` (must be called after `mj_forward`)."""
        p_adr = self.pelvis_qpos_adr
        v_adr = self.pelvis_dof_adr
        o_adr = self.obj_qpos_adr

        root_pos_w = torch.as_tensor(self.mj_data.qpos[p_adr : p_adr + 3], dtype=torch.float32, device=self.device).view(1, 3)
        root_quat_w = quat_normalize(
            torch.as_tensor(self.mj_data.qpos[p_adr + 3 : p_adr + 7], dtype=torch.float32, device=self.device).view(1, 4)
        )
        # NOTE: In MuJoCo `<freejoint>`, `qvel[3:6]` is ALREADY in the local `pelvis` body frame!
        base_ang_vel_b = torch.as_tensor(
            self.mj_data.qvel[v_adr + 3 : v_adr + 6], dtype=torch.float32, device=self.device
        ).view(1, 3)

        q_pol = torch.as_tensor(self.mj_data.qpos[self.pol_qpos_adrs], dtype=torch.float32, device=self.device).view(1, 29)
        qd_pol = torch.as_tensor(self.mj_data.qvel[self.pol_dof_adrs], dtype=torch.float32, device=self.device).view(1, 29)

        anchor_pos_w = torch.as_tensor(self.mj_data.xpos[self.torso_body_id], dtype=torch.float32, device=self.device).view(1, 3)
        anchor_quat_w = quat_normalize(
            torch.as_tensor(self.mj_data.xquat[self.torso_body_id], dtype=torch.float32, device=self.device).view(1, 4)
        )

        obj_pos_w = torch.as_tensor(self.mj_data.qpos[o_adr : o_adr + 3], dtype=torch.float32, device=self.device).view(1, 3)
        obj_quat_w = quat_normalize(
            torch.as_tensor(self.mj_data.qpos[o_adr + 3 : o_adr + 7], dtype=torch.float32, device=self.device).view(1, 4)
        )
        if self.c4_box_quat_mul is not None:
            obj_quat_w = quat_normalize(quat_mul(obj_quat_w, self.c4_box_quat_mul))
        obj_lin_vel_w = torch.as_tensor(
            self.mj_data.qvel[self.obj_dof_adr : self.obj_dof_adr + 3], dtype=torch.float32, device=self.device
        ).view(1, 3)
        l_ankle_z = float(self.mj_data.xpos[self.left_ankle_body_id, 2]) if self.left_ankle_body_id >= 0 else 0.04
        r_ankle_z = float(self.mj_data.xpos[self.right_ankle_body_id, 2]) if self.right_ankle_body_id >= 0 else 0.04

        grav_w = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=self.device)
        proj_grav = quat_apply_inverse(root_quat_w, grav_w)

        obj_pos_b, obj_quat_b = subtract_frame_transforms(anchor_pos_w, anchor_quat_w, obj_pos_w, obj_quat_w)
        obj_ori_6d = sugar_rot6d_from_quat(obj_quat_b)
        mujoco.mj_objectVelocity(
            self.mj_model, self.mj_data, mujoco.mjtObj.mjOBJ_BODY, self.torso_body_id, self._torso_vel6_buf, 1
        )

        return {
            "root_pos_w": root_pos_w,
            "root_quat_w": root_quat_w,
            "base_ang_vel": base_ang_vel_b,
            "torso_pitch_rate": float(self._torso_vel6_buf[1]),
            "q": q_pol,
            "qd": qd_pol,
            "joint_pos_rel": q_pol - self.tracker.default_joint_pos.unsqueeze(0),
            "joint_vel_rel": qd_pol,
            "project_gravity": proj_grav,
            "anchor_pos_w": anchor_pos_w,
            "anchor_quat_w": anchor_quat_w,
            "obj_pos_w": obj_pos_w,
            "obj_quat_w": obj_quat_w,
            "obj_lin_vel_w": obj_lin_vel_w,
            "obj_pos_b": obj_pos_b,
            "obj_quat_b": obj_quat_b,
            "obj_ori_6d": obj_ori_6d,
            "max_ankle_z": max(l_ankle_z, r_ankle_z),
        }

    # ------------------------------------------------------------------
    # Reset & Initialization Helpers (M1.0 / M1.3)
    # ------------------------------------------------------------------

    def _set_rng_seed(self, seed: int | None) -> None:
        if seed is None:
            return
        self.active_seed = int(seed)
        torch.manual_seed(self.active_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.active_seed)
        np.random.seed(self.active_seed % (2**32 - 1))

    def _resolve_init_cmd_mode(self) -> str:
        if self.init_cmd_mode == "auto":
            return "zero_stand" if self.supports_stand_start else "walk_guide"
        return self.init_cmd_mode

    def _get_clip_command_bfs(self, t_idx: int) -> Tensor:
        assert self.clip is not None
        t = min(max(0, int(t_idx)), self.clip.length - 1)
        q_ref_bfs = self.clip.joint_pos_bfs[t : t + 1]
        rq = self.clip.root_quat_w[t : t + 1]
        v_b = quat_apply_inverse(rq, self.clip.root_lin_vel_w[t : t + 1])
        w_b = quat_apply_inverse(rq, self.clip.root_ang_vel_w[t : t + 1])
        c = self.clip.contact_label[t : t + 1]
        if int(t_idx) >= self.clip.length:
            over = float(int(t_idx) - (self.clip.length - 1))
            vel_decay = max(0.0, 1.0 - over / 5.0)
            v_b = v_b * vel_decay
            w_b = w_b * vel_decay
            if float(c.item()) < 0.5:
                c = torch.zeros_like(c)
        return torch.cat([q_ref_bfs, v_b, w_b, c], dim=-1)

    def _build_stand_cmd_bfs(self, st: dict[str, Tensor]) -> Tensor:
        q_bfs = st["q"][:, self.pol_to_bfs_idx]
        zeros7 = torch.zeros(1, 7, dtype=torch.float32, device=self.device)
        return torch.cat([q_bfs, zeros7], dim=-1)

    def _build_walk_guide_cmd_bfs(self, st: dict[str, Tensor]) -> Tensor:
        q_bfs = st["q"][:, self.pol_to_bfs_idx]
        d_xy = st["obj_pos_w"][0, :2] - st["root_pos_w"][0, :2]
        dist = float(d_xy.norm().item())
        dir_w = torch.zeros(1, 3, dtype=torch.float32, device=self.device)
        if dist > 1e-4:
            dir_w[0, :2] = d_xy / dist
        else:
            dir_w[0, 0] = 1.0
        dir_b = quat_apply_inverse(st["root_quat_w"], dir_w)
        dir_b_xy = dir_b[0, :2]
        bn = float(dir_b_xy.norm().item())
        if bn > 1e-4:
            dir_b_xy = dir_b_xy / bn
        else:
            dir_b_xy = torch.tensor([1.0, 0.0], dtype=torch.float32, device=self.device)
        vx_guide = 0.50 * float(dir_b_xy[0].item())
        vy_guide = 0.50 * float(dir_b_xy[1].item())
        yaw_err = float(np.arctan2(float(dir_b_xy[1].item()), float(dir_b_xy[0].item())))
        w_yaw_guide = float(np.clip(0.8 * yaw_err, -0.6, 0.6))
        vel_and_c = torch.tensor(
            [[vx_guide, vy_guide, 0.0, 0.0, 0.0, w_yaw_guide, 0.0]],
            dtype=torch.float32,
            device=self.device,
        )
        return torch.cat([q_bfs, vel_and_c], dim=-1)

    def _init_cmd_exec_hist(self, cmd_bfs: Tensor) -> None:
        self.cmd_exec_hist = cmd_bfs.unsqueeze(1).repeat(1, self.cmd_lag_steps, 1).clone()
        self.last_command = self.cmd_exec_hist[:, 0:1, :].clone()

    def _push_cmd_exec_hist(self, executed_cmd_36_bfs: Tensor) -> None:
        if self.cmd_lag_steps > 1:
            self.cmd_exec_hist[:, :-1, :] = self.cmd_exec_hist[:, 1:, :].clone()
        self.cmd_exec_hist[:, -1, :] = executed_cmd_36_bfs
        self.last_command = self.cmd_exec_hist[:, 0:1, :].clone()

    def reset(
        self,
        custom_obj_pos: tuple[float, float, float] | None = None,
        custom_obj_quat: tuple[float, float, float, float] | None = None,
        custom_target_pos: tuple[float, float, float] | None = None,
        custom_target_quat: tuple[float, float, float, float] | None = None,
        seed: int | None = None,
    ) -> dict[str, Tensor]:
        """Reset MuJoCo simulation, 5-step Tracker history, and (if autonomous) Generator buffers."""
        self._set_rng_seed(seed if seed is not None else self.default_seed)
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        p_adr = self.pelvis_qpos_adr
        v_adr = self.pelvis_dof_adr
        o_adr = self.obj_qpos_adr
        ov_adr = self.obj_dof_adr

        # Custom object pose benchmarks must spawn the robot in nominal standing pose rather than clip[0]
        use_clip_init = (self.clip is not None) and (
            self.mode == "replay" or (custom_obj_pos is None and custom_obj_quat is None)
        )
        if use_clip_init:
            assert self.clip is not None
            # Initialize from frame 0 of the loaded SUGAR reference clip
            q0_pol = self.clip.joint_pos_bfs[0, self.bfs_to_pol_idx].detach().cpu().numpy()
            qd0_pol = self.clip.joint_vel_bfs[0, self.bfs_to_pol_idx].detach().cpu().numpy()
            r_pos0 = self.clip.root_pos_w[0].detach().cpu().numpy()
            r_quat0 = self.clip.root_quat_w[0].detach().cpu().numpy()
            r_lin0 = self.clip.root_lin_vel_w[0].detach().cpu().numpy()
            # Convert world angular velocity in clip -> local body frame for MuJoCo freejoint `qvel[3:6]`
            r_ang_b0 = quat_apply_inverse(
                self.clip.root_quat_w[0:1], self.clip.root_ang_vel_w[0:1]
            )[0].detach().cpu().numpy()

            self.mj_data.qpos[p_adr : p_adr + 3] = r_pos0
            self.mj_data.qpos[p_adr + 3 : p_adr + 7] = r_quat0
            self.mj_data.qpos[self.pol_qpos_adrs] = q0_pol
            self.mj_data.qvel[v_adr : v_adr + 3] = r_lin0
            self.mj_data.qvel[v_adr + 3 : v_adr + 6] = r_ang_b0
            self.mj_data.qvel[self.pol_dof_adrs] = qd0_pol

            o_pos0 = self.clip.obj_pos_w[0].detach().cpu().numpy()
            o_quat0 = self.clip.obj_quat_w[0].detach().cpu().numpy()
            o_lin0 = self.clip.obj_lin_vel_w[0].detach().cpu().numpy()
            o_ang_b0 = quat_apply_inverse(
                self.clip.obj_quat_w[0:1], self.clip.obj_ang_vel_w[0:1]
            )[0].detach().cpu().numpy()
            self.mj_data.qpos[o_adr : o_adr + 3] = o_pos0
            self.mj_data.qpos[o_adr + 3 : o_adr + 7] = o_quat0
            self.mj_data.qvel[ov_adr : ov_adr + 3] = o_lin0
            self.mj_data.qvel[ov_adr + 3 : ov_adr + 6] = o_ang_b0

            t_pos = self.clip.obj_pos_w[-1].detach().cpu().numpy()
            t_quat = self.clip.obj_quat_w[-1].detach().cpu().numpy()
        else:
            # Nominal standing init matching `sugar_rl/assets/robots/unitree.py` (`pos=(0, 0, 0.76)`)
            self.mj_data.qpos[p_adr : p_adr + 3] = np.array([0.0, 0.0, 0.76], dtype=np.float64)
            self.mj_data.qpos[p_adr + 3 : p_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.mj_data.qpos[self.pol_qpos_adrs] = self.q_def_np
            self.mj_data.qpos[o_adr : o_adr + 3] = np.asarray(self.spec.default_obj_pos, dtype=np.float64)
            self.mj_data.qpos[o_adr + 3 : o_adr + 7] = np.asarray(self.spec.default_obj_quat, dtype=np.float64)
            t_pos = np.asarray(self.spec.default_target_pos, dtype=np.float64)
            t_quat = np.asarray(self.spec.default_target_quat, dtype=np.float64)

        # Apply explicit user overrides if provided
        if custom_obj_pos is not None:
            self.mj_data.qpos[o_adr : o_adr + 3] = np.asarray(custom_obj_pos, dtype=np.float64)
            self.mj_data.qvel[ov_adr : ov_adr + 6] = 0.0
        if custom_obj_quat is not None:
            self.mj_data.qpos[o_adr + 3 : o_adr + 7] = np.asarray(custom_obj_quat, dtype=np.float64)
            self.mj_data.qvel[ov_adr : ov_adr + 6] = 0.0
        if custom_target_pos is not None:
            t_pos = np.asarray(custom_target_pos, dtype=np.float64)
        if custom_target_quat is not None:
            t_quat = np.asarray(custom_target_quat, dtype=np.float64)

        self.target_pos_w = torch.as_tensor(t_pos, dtype=torch.float32, device=self.device).view(1, 3)
        self.target_quat_w = quat_normalize(
            torch.as_tensor(t_quat, dtype=torch.float32, device=self.device).view(1, 4)
        )
        if self.target_mocap_id >= 0:
            self.mj_data.mocap_pos[self.target_mocap_id] = self.target_pos_w[0].detach().cpu().numpy()
            self.mj_data.mocap_quat[self.target_mocap_id] = self.target_quat_w[0].detach().cpu().numpy()

        if self._use_implicit_pos_actuators:
            self.mj_data.ctrl[self.pol_ctrl_ids] = self.mj_data.qpos[self.pol_qpos_adrs]

        mujoco.mj_forward(self.mj_model, self.mj_data)

        # Reset Phase I state & optional static C4 canonicalization (fixed for whole episode; never switched mid-run)
        self.step_count = 0
        self.last_action.zero_()
        self.last_command.zero_()
        self.cmd_exec_hist.zero_()
        self.has_lifted_box = False
        self.max_obj_z = float(self.mj_data.qpos[o_adr + 2])
        self.settle_counter = 0
        self.is_latched = False
        self.latch_step = -1
        self.latched_target_xy.zero_()
        self.latched_goal_dist_xy = 0.0
        self.latched_q_pol.zero_()
        self.latched_q_bfs.zero_()
        self.latched_target_q_pol.zero_()
        self.latched_target_q_bfs.zero_()
        self.latched_start_cmd_bfs.zero_()
        self.gen_plan_step = 0
        self._replanned_prev_step = False
        self.deadlock_counter = 0
        self.deadlock_escapes = 0
        self._snap_settle_counter = 0
        self.first_settle_step = -1
        self.placement_err_xy_at_settle = float("nan")
        self.last_cmd_jump_rad = 0.0
        self.c4_box_quat_mul = None
        self._action_delay_queue = [
            np.zeros(29, dtype=np.float64) for _ in range(self.action_delay_steps)
        ]
        self._action_delay_seeded = False
        q_init_pol = self.mj_data.qpos[self.pol_qpos_adrs].astype(np.float64, copy=True)
        self._substep_q_delay_queue = [
            q_init_pol.copy() for _ in range(self.action_delay_substeps)
        ]
        self._ema_action_np = None
        self._prev_q_target_np = q_init_pol.copy()
        self._obs_noise_rng = np.random.default_rng((int(self.active_seed) if self.active_seed is not None else 0) + 9973)

        if self.canonicalize_box_c4 and self.spec.task_name == "CarryBox":
            o_q = self.mj_data.qpos[o_adr + 3 : o_adr + 7]
            box_yaw = float(np.arctan2(2.0 * (o_q[0] * o_q[3] + o_q[1] * o_q[2]), 1.0 - 2.0 * (o_q[2] ** 2 + o_q[3] ** 2)))
            ray = self.mj_data.qpos[o_adr : o_adr + 2] - self.mj_data.qpos[p_adr : p_adr + 2]
            ray_yaw = float(np.arctan2(ray[1], ray[0])) if np.linalg.norm(ray) > 1e-4 else 0.0
            k_c4 = int(math.floor((ray_yaw - box_yaw) / (0.5 * np.pi) + 0.5))
            d_yaw = k_c4 * 0.5 * np.pi
            self.c4_box_quat_mul = torch.tensor(
                [[float(np.cos(0.5 * d_yaw)), 0.0, 0.0, float(np.sin(0.5 * d_yaw))]],
                dtype=torch.float32,
                device=self.device,
            )

        st = self._read_mujoco_tensors()
        st_obs = self._noisy_obs_state(st)
        self.is_safe_standing = False
        self._pending_async_gen = None
        self._latched_lio_anchor = None
        if self.onboard_depth_sim:
            st_obs = self._render_and_fuse_onboard_sensors(st_obs, contact_intent=0.0, is_reset=True)
        init_cam = (st_obs["obj_pos_b"].clone(), st_obs["obj_quat_b"].clone(), st_obs["obj_ori_6d"].clone())
        self._cam_obs_queue = [init_cam for _ in range(max(1, self.cam_delay_steps))]
        self._latched_cam_obs = init_cam
        self._cur_obs_st = st_obs
        self.history = TrackerHistoryState(
            base_ang_vel=st_obs["base_ang_vel"].unsqueeze(1).repeat(1, self.history_len, 1),
            joint_pos_rel=st_obs["joint_pos_rel"].unsqueeze(1).repeat(1, self.history_len, 1),
            joint_vel_rel=st_obs["joint_vel_rel"].unsqueeze(1).repeat(1, self.history_len, 1),
            actions=torch.zeros(1, self.history_len, 29, device=self.device),
            project_gravity=st_obs["project_gravity"].unsqueeze(1).repeat(1, self.history_len, 1),
        )

        if self.mode == "autonomous":
            start_tail_bfs: Tensor | None = None
            if use_clip_init:
                init_cmd_bfs = self._get_clip_command_bfs(0)
            elif self._resolve_init_cmd_mode() == "zero_stand":
                init_cmd_bfs = self._build_stand_cmd_bfs(st_obs)
            else:
                init_cmd_bfs = self._build_walk_guide_cmd_bfs(st_obs)
                if self.start_blend_steps > 0:
                    start_tail_bfs = self._build_stand_cmd_bfs(st_obs).unsqueeze(1).repeat(1, self.start_blend_steps, 1)
            self._init_cmd_exec_hist(init_cmd_bfs)
            self._fill_generator_obs_buffer(st_obs)
            self._run_generator_inference(old_tail_bfs=start_tail_bfs)
            self.gen_plan_step = 0
            self.current_cmd_36 = self.gen_cmd_buffer[:, 0, :].clone()
            self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[:, 0, :].clone()
            self.prev_exec_cmd_36 = self.current_cmd_36.clone()
        else:
            self.current_cmd_36 = self._get_replay_command(0)
            self.current_cmd_36_bfs = self._get_clip_command_bfs(0)
            self.prev_exec_cmd_36 = self.current_cmd_36.clone()

        return st

    # ------------------------------------------------------------------
    # Command Generation (`replay` vs `autonomous` Diffusion Planner)
    # ------------------------------------------------------------------

    def _get_replay_command(self, t_idx: int) -> Tensor:
        """Construct 36-D `[ref_joint_pos(29), ref_root_lin_vel_b(3), ref_root_ang_vel_b(3), contact(1)]`."""
        assert self.clip is not None
        t = min(max(0, int(t_idx)), self.clip.length - 1)
        q_ref = self.clip.joint_pos_bfs[t : t + 1, self.bfs_to_pol_idx]
        rq = self.clip.root_quat_w[t : t + 1]
        v_b = quat_apply_inverse(rq, self.clip.root_lin_vel_w[t : t + 1])
        w_b = quat_apply_inverse(rq, self.clip.root_ang_vel_w[t : t + 1])
        c = self.clip.contact_label[t : t + 1]
        if int(t_idx) >= self.clip.length:
            # Post-trajectory standing hold: decay residual terminal sway velocity to zero so robot stands rock-still!
            over = float(int(t_idx) - (self.clip.length - 1))
            vel_decay = max(0.0, 1.0 - over / 5.0)
            v_b = v_b * vel_decay
            w_b = w_b * vel_decay
            if float(c.item()) < 0.5:
                c = torch.zeros_like(c)
        return torch.cat([q_ref, v_b, w_b, c], dim=-1)

    def _single_generator_obs_frame(self, st: dict[str, Tensor]) -> dict[str, Tensor]:
        """Compute current single-frame inputs matching `MotionCommand._get_generator_obs`."""
        tgt_q_w = (
            quat_normalize(quat_mul(self.target_quat_w, self.c4_box_quat_mul))
            if self.c4_box_quat_mul is not None
            else self.target_quat_w
        )
        anc_p = st.get("lio_anchor_pos_w", st["anchor_pos_w"])
        anc_q = st.get("lio_anchor_quat_w", st["anchor_quat_w"])
        t_pos_b, t_ori_b = subtract_frame_transforms(
            anc_p, anc_q, self.target_pos_w, tgt_q_w
        )
        # Generator always expects 29-DoF joints in IsaacLab BFS order (`robot_joint_pos`)
        q_bfs = st["q"][:, self.pol_to_bfs_idx]
        return {
            "obj_pos_b": st.get("gen_obj_pos_b", st["obj_pos_b"]),
            "obj_ori_b": st.get("gen_obj_quat_b", st["obj_quat_b"]),
            "joint_pos": q_bfs,
            "project_gravity": st["project_gravity"],
            "target_obj_pos_b": t_pos_b,
            "target_obj_ori_b": t_ori_b,
            "last_command": self.last_command.squeeze(1),
        }

    def _fill_generator_obs_buffer(self, st: dict[str, Tensor]) -> None:
        cur = self._single_generator_obs_frame(st)
        L = next(iter(self.gen_obs_buffer.values())).shape[1]
        for k, val in cur.items():
            self.gen_obs_buffer[k] = val.unsqueeze(1).repeat(1, L, 1).clone()

    def _update_generator_obs_buffer(self, st: dict[str, Tensor]) -> None:
        cur = self._single_generator_obs_frame(st)
        for k, val in cur.items():
            if self.gen_obs_buffer[k].shape[1] > 1:
                self.gen_obs_buffer[k][:, :-1] = self.gen_obs_buffer[k][:, 1:].clone()
            self.gen_obs_buffer[k][:, -1] = val

    def _predict_raw_generator_plan(self, *, use_rtc: bool = True, exec_advance_steps: int | None = None) -> Tensor:
        gen_obs = self._GeneratorObs(
            obj_pos_b=self.gen_obs_buffer["obj_pos_b"],
            obj_ori_b=self.gen_obs_buffer["obj_ori_b"],
            joint_pos=self.gen_obs_buffer["joint_pos"],
            project_gravity=self.gen_obs_buffer["project_gravity"],
            target_obj_pos_b=self.gen_obs_buffer["target_obj_pos_b"],
            target_obj_ori_b=self.gen_obs_buffer["target_obj_ori_b"],
            last_command=self.gen_obs_buffer["last_command"],
            depth_img=self.gen_obs_buffer.get("depth_img", None),
        )
        prev_buf = getattr(self, "gen_cmd_buffer_bfs", None)
        if use_rtc and self.rtc_mode != "off" and prev_buf is not None and prev_buf.shape[1] > 1:
            adv = (
                int(exec_advance_steps)
                if exec_advance_steps is not None
                else max(0, int(self.step_count - self.gen_plan_step))
            )
            return self.generator.predict_rtc(
                gen_obs,
                prev_chunk_50hz=prev_buf,
                exec_advance_50hz=adv,
                rtc_mode=self.rtc_mode,
                rtc_delay_steps=self.rtc_delay_steps,
                rtc_overlap_steps=self.rtc_overlap_steps,
                rtc_guidance_weight=self.rtc_guidance_weight,
            )
        return self.generator.predict(gen_obs)  # (1, L_act, 36) where [:29] is in IsaacLab BFS order

    def _install_generator_plan(
        self,
        pred_bfs: Tensor,
        *,
        delta_k: int = 0,
        old_tail_bfs: Tensor | None = None,
    ) -> None:
        """Install plan with optional async phase offset `delta_k` & aligned cross-fade on `[:35]`."""
        pred_bfs = pred_bfs.clone()
        dk = min(max(0, int(delta_k)), int(pred_bfs.shape[1]) - 1)
        if old_tail_bfs is not None and old_tail_bfs.shape[1] > 0:
            rem_new = int(pred_bfs.shape[1]) - dk
            k_fade = min(int(old_tail_bfs.shape[1]), rem_new)
            if k_fade > 0:
                alphas = torch.arange(1, k_fade + 1, dtype=pred_bfs.dtype, device=pred_bfs.device).view(1, k_fade, 1) / float(
                    k_fade + 1
                )
                pred_bfs[:, dk : dk + k_fade, :35] = (
                    (1.0 - alphas) * old_tail_bfs[:, :k_fade, :35] + alphas * pred_bfs[:, dk : dk + k_fade, :35]
                )
        self.gen_cmd_buffer_bfs = pred_bfs
        q_cmd_pol = pred_bfs[..., :29][:, :, self.bfs_to_pol_idx]
        self.gen_cmd_buffer = torch.cat([q_cmd_pol, pred_bfs[..., 29:]], dim=-1)

    def _run_generator_inference(self, old_tail_bfs: Tensor | None = None) -> None:
        pred_bfs = self._predict_raw_generator_plan(use_rtc=(old_tail_bfs is None))
        self._install_generator_plan(pred_bfs, delta_k=0, old_tail_bfs=old_tail_bfs)

    def trigger_safe_stand(self) -> None:
        """Enter `TRACKER_SAFE_STAND` (Review #5): keep 50Hz Tracker active while smoothly ramping to symmetric stand."""
        if self.is_safe_standing:
            return
        self.is_safe_standing = True
        self.is_latched = True
        self.latch_step = self.step_count
        self._pending_async_gen = None
        self.latched_target_xy = self.target_pos_w[0, :2].clone()
        self.latched_goal_dist_xy = 999.0
        self.latched_q_pol = self.prev_exec_cmd_36[:, :29].clone()
        self.latched_q_bfs = self.current_cmd_36_bfs[:, :29].clone()
        q_def_pol = self.tracker.default_joint_pos.unsqueeze(0)
        self.latched_target_q_pol = q_def_pol.clone()
        self.latched_target_q_bfs = q_def_pol[:, self.pol_to_bfs_idx].clone()
        self.latched_start_cmd_bfs = self.current_cmd_36_bfs.clone()

    # ------------------------------------------------------------------
    # 50Hz Control Step + 500Hz Inner MuJoCo Physics Substeps
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        """Execute one 50Hz policy control step (`decimation` MuJoCo physics substeps)."""
        assert self.history is not None
        self.sync_target_from_viewer_mocap()
        has_obs_mod = (
            self.onboard_depth_sim
            or self.obj_pos_noise_std > 0.0
            or self.obj_ori_noise_deg > 0.0
            or self.imu_ang_vel_noise_std > 0.0
            or self.cam_delay_steps > 0
            or self.cam_zoh_period > 1
        )
        st_obs = (
            self._cur_obs_st
            if (has_obs_mod and self._cur_obs_st is not None)
            else self._read_mujoco_tensors()
        )

        is_boundary_step = (self.step_count > 0) and self._replanned_prev_step
        self._replanned_prev_step = False
        cmd_jump_rad = (
            float((self.current_cmd_36[0, :29] - self.prev_exec_cmd_36[0, :29]).norm().item())
            if self.step_count > 0
            else 0.0
        )
        self.last_cmd_jump_rad = cmd_jump_rad
        executed_cmd_36_bfs = self.current_cmd_36_bfs.clone()
        self.prev_exec_cmd_36 = self.current_cmd_36.clone()

        # 1 & 2. Tracker forward pass -> raw action `a` (1, 29) -> optional delay/EMA -> PD target `q_target`
        if self.tracker.ckpt_format == "supermimic_depth":
            assert self._depth_cam is not None and self._depth_fk is not None
            z3 = torch.zeros((1, 3), dtype=torch.float32, device=self.device)
            fk_res = self._depth_fk(
                st_obs["root_pos_w"],
                st_obs["root_quat_w"],
                st_obs["q"],
                z3,
                z3,
                st_obs["qd"],
                ang_vel_in_world=True,
                with_quat=False,
                with_anchor_quat=False,
            )
            cap_s, cap_e = self._extract_g1_capsules_from_fk(fk_res)
            depth_img = self._depth_cam.render_from_poses(
                fk_res.anchor_pos_w,
                fk_res.anchor_rotmat_w,
                st_obs["obj_pos_w"],
                self._quat_to_rotmat(st_obs["obj_quat_w"]),
                cap_starts_w=cap_s,
                cap_ends_w=cap_e,
                apply_noise=False,
            )
            self.last_depth_img = depth_img[0, 0].detach().cpu().numpy()
            proprio_hist = torch.cat(
                [
                    self.history.base_ang_vel.reshape(1, -1),
                    self.history.joint_pos_rel.reshape(1, -1),
                    self.history.joint_vel_rel.reshape(1, -1),
                    self.history.actions.reshape(1, -1),
                    self.history.project_gravity.reshape(1, -1),
                ],
                dim=-1,
            )
            raw_action = self.tracker.policy.act_inference(depth_img, self.current_cmd_36, proprio_hist)
        else:
            obs_510 = torch.cat(
                [
                    self.current_cmd_36,
                    self.history.base_ang_vel.reshape(1, -1),
                    self.history.joint_pos_rel.reshape(1, -1),
                    self.history.joint_vel_rel.reshape(1, -1),
                    self.history.actions.reshape(1, -1),
                    self.history.project_gravity.reshape(1, -1),
                    st_obs["obj_pos_b"],
                    st_obs["obj_ori_6d"],
                ],
                dim=-1,
            )
            raw_action = self.tracker.policy.act_inference(obs_510)
        raw_act_np = raw_action[0].detach().cpu().numpy().astype(np.float64)
        if self.action_delay_steps > 0:
            if not self._action_delay_seeded:
                self._action_delay_queue = [raw_act_np.copy() for _ in range(self.action_delay_steps)]
                self._action_delay_seeded = True
            exec_act_np = self._action_delay_queue.pop(0)
            self._action_delay_queue.append(raw_act_np)
        else:
            exec_act_np = raw_act_np
        if self.action_ema_alpha < 1.0:
            if self._ema_action_np is None:
                self._ema_action_np = exec_act_np.copy()
            else:
                a_f = self.action_ema_alpha
                self._ema_action_np = a_f * exec_act_np + (1.0 - a_f) * self._ema_action_np
            exec_act_np = self._ema_action_np
        q_target_np = self.q_def_np + self.scale_np * exec_act_np
        q_prev_np = self._prev_q_target_np if self._prev_q_target_np is not None else q_target_np

        # 3. Step MuJoCo physics `decimation` times with 500Hz implicit PD (`ImplicitActuatorCfg` isomorphic)
        ov_adr = self.obj_dof_adr
        ang_damp = float(self.spec.angular_damping)
        lin_damp = float(getattr(self.spec, "linear_damping", 0.0))
        obj_mass_val = float(self.mj_model.body_mass[self.obj_body_id]) if self.obj_body_id >= 0 else 0.0
        use_interp = self.substep_interp and self.decimation > 1
        use_sub_delay = self.action_delay_substeps > 0
        if self._use_implicit_pos_actuators and not use_interp and not use_sub_delay:
            self.mj_data.ctrl[self.pol_ctrl_ids] = q_target_np
        for sub_i in range(self.decimation):
            if use_interp:
                frac = float(sub_i + 1) / float(self.decimation)
                q_cmd_sub = (1.0 - frac) * q_prev_np + frac * q_target_np
            else:
                q_cmd_sub = q_target_np
            if use_sub_delay:
                q_sub_np = self._substep_q_delay_queue.pop(0)
                self._substep_q_delay_queue.append(q_cmd_sub.copy())
            else:
                q_sub_np = q_cmd_sub
            if self._use_implicit_pos_actuators:
                if use_interp or use_sub_delay:
                    self.mj_data.ctrl[self.pol_ctrl_ids] = q_sub_np
            else:
                q_cur = self.mj_data.qpos[self.pol_qpos_adrs]
                qd_cur = self.mj_data.qvel[self.pol_dof_adrs]
                tau = np.clip(
                    self.kp_np * (q_sub_np - q_cur) - self.kd_np * qd_cur,
                    -self.eff_np,
                    self.eff_np,
                )
                self.mj_data.ctrl[self.pol_ctrl_ids] = tau
            if lin_damp > 0.0 and obj_mass_val > 0.0:
                v_obj_w = self.mj_data.qvel[ov_adr : ov_adr + 3]
                self.mj_data.qfrc_applied[ov_adr : ov_adr + 3] = -lin_damp * obj_mass_val * v_obj_w
            if ang_damp > 0.0:
                w_obj_b = self.mj_data.qvel[ov_adr + 3 : ov_adr + 6]
                self.mj_data.qfrc_applied[ov_adr + 3 : ov_adr + 6] = -ang_damp * (self.obj_inertia_body_np @ w_obj_b)
            mujoco.mj_step(self.mj_model, self.mj_data)
        self._prev_q_target_np = q_target_np.copy()

        # 4. Advance step counter, rolling 5-step proprioception history & next reference command
        self.step_count += 1
        self.last_action = raw_action.clone()
        st_next = self._read_mujoco_tensors()
        st_next_obs = self._noisy_obs_state(st_next)
        if self.onboard_depth_sim:
            st_next_obs = self._render_and_fuse_onboard_sensors(
                st_next_obs,
                contact_intent=float(executed_cmd_36_bfs[0, 35].item()),
                is_reset=False,
            )
        elif self.cam_delay_steps > 0 or self.cam_zoh_period > 1:
            raw_cam = (
                st_next_obs["obj_pos_b"].clone(),
                st_next_obs["obj_quat_b"].clone(),
                st_next_obs["obj_ori_6d"].clone(),
            )
            if self.cam_delay_steps > 0:
                arrived_cam = self._cam_obs_queue.pop(0)
                self._cam_obs_queue.append(raw_cam)
            else:
                arrived_cam = raw_cam
            if self._latched_cam_obs is None or (self.step_count % self.cam_zoh_period == 0):
                self._latched_cam_obs = arrived_cam
            st_next_obs = dict(st_next_obs)
            st_next_obs["obj_pos_b"] = self._latched_cam_obs[0]
            st_next_obs["obj_quat_b"] = self._latched_cam_obs[1]
            st_next_obs["obj_ori_6d"] = self._latched_cam_obs[2]
        self._cur_obs_st = st_next_obs

        self.history = TrackerHistoryState(
            base_ang_vel=torch.cat([self.history.base_ang_vel[:, 1:], st_next_obs["base_ang_vel"].unsqueeze(1)], dim=1),
            joint_pos_rel=torch.cat([self.history.joint_pos_rel[:, 1:], st_next_obs["joint_pos_rel"].unsqueeze(1)], dim=1),
            joint_vel_rel=torch.cat([self.history.joint_vel_rel[:, 1:], st_next_obs["joint_vel_rel"].unsqueeze(1)], dim=1),
            actions=torch.cat([self.history.actions[:, 1:], self.last_action.unsqueeze(1)], dim=1),
            project_gravity=torch.cat([self.history.project_gravity[:, 1:], st_next_obs["project_gravity"].unsqueeze(1)], dim=1),
        )

        obj_z = float(st_next["obj_pos_w"][0, 2].item())
        obj_speed = float(st_next["obj_lin_vel_w"].norm(dim=-1).item())
        goal_dist_xy = float((st_next["obj_pos_w"][0, :2] - self.target_pos_w[0, :2]).norm().item())
        goal_dist = float((st_next["obj_pos_w"] - self.target_pos_w).norm(dim=-1).item())
        qvel_norm = float(st_next["qd"].norm(dim=-1).item())

        self.max_obj_z = max(self.max_obj_z, obj_z)
        if obj_z > self.rest_obj_z + 0.06:
            self.has_lifted_box = True

        # Evaluation isolation: record pre-latch placement accuracy the first time the lifted box settles
        if self.has_lifted_box and self.first_settle_step < 0:
            if obj_z < self.rest_obj_z + 0.03 and obj_speed < 0.05:
                self._snap_settle_counter += 1
                if self._snap_settle_counter >= 5:
                    self.first_settle_step = self.step_count
                    self.placement_err_xy_at_settle = goal_dist_xy
            else:
                self._snap_settle_counter = 0

        if self.mode == "autonomous":
            # M1.0: Push executed cmd into FIFO so `self.last_command` strictly reflects `t - cmd_lag_steps`
            self._push_cmd_exec_hist(executed_cmd_36_bfs)
            self._update_generator_obs_buffer(st_next_obs)

            escaped_this_step = False
            unlocked_this_step = False

            # M1.3: Check drag-away unlock when latched (with hysteresis so relaxed latch threshold cannot chatter)
            target_moved = (
                float((self.target_pos_w[0, :2] - self.latched_target_xy).norm().item()) > 0.18
                if self.is_latched
                else False
            )
            box_pushed_away = goal_dist_xy > max(
                self.settle_latch_xy_thresh + 0.12, self.latched_goal_dist_xy + 0.18
            )
            if self.is_latched and (not self.is_safe_standing) and (target_moved or box_pushed_away):
                self.is_latched = False
                self.settle_counter = 0
                self.has_lifted_box = False
                self.max_obj_z = obj_z
                self.first_settle_step = -1
                self._snap_settle_counter = 0
                unlocked_this_step = True
                unlock_tail_bfs: Tensor | None = None
                if self._resolve_init_cmd_mode() == "zero_stand":
                    guide_cmd = self._build_stand_cmd_bfs(st_next)
                else:
                    guide_cmd = self._build_walk_guide_cmd_bfs(st_next)
                    if self.start_blend_steps > 0:
                        unlock_tail_bfs = (
                            self._build_stand_cmd_bfs(st_next).unsqueeze(1).repeat(1, self.start_blend_steps, 1)
                        )
                self._init_cmd_exec_hist(guide_cmd)
                self._fill_generator_obs_buffer(st_next)
                self._run_generator_inference(old_tail_bfs=unlock_tail_bfs)
                self.gen_plan_step = self.step_count
                self.current_cmd_36 = self.gen_cmd_buffer[:, 0, :].clone()
                self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[:, 0, :].clone()

            if self.is_latched:
                # Smoothly ramp residual velocity/contact to zero over 12 steps & gently recover upright stance
                dt_latch = float(self.step_count - self.latch_step)
                ramp = max(0.0, 1.0 - dt_latch / 12.0)
                u_posture = min(1.0, max(0.0, dt_latch / float(self.latch_posture_ramp_steps)))
                s_posture = 0.5 * (1.0 - math.cos(math.pi * u_posture))
                q_pol_hold = (1.0 - s_posture) * self.latched_q_pol + s_posture * self.latched_target_q_pol
                q_bfs_hold = (1.0 - s_posture) * self.latched_q_bfs + s_posture * self.latched_target_q_bfs
                tail_cmd = self.latched_start_cmd_bfs[:, 29:].clone() * ramp
                tail_cmd[:, 6] = 0.0
                self.current_cmd_36 = torch.cat([q_pol_hold, tail_cmd], dim=-1)
                self.current_cmd_36_bfs = torch.cat([q_bfs_hold, tail_cmd], dim=-1)
            elif not unlocked_this_step:
                # M1.3: Task-completion steady-state latch (avoids Catch-22 deadlock while recovering bent posture)
                if self.enable_settle_latch and self.spec.task_name == "CarryBox":
                    contact_val = float(executed_cmd_36_bfs[0, 35].item())
                    proj_grav_z = float(st_next["project_gravity"][0, 2].item())
                    pel_z = float(st_next_obs.get("onboard_pelvis_z", st_next["root_pos_w"][0, 2].item()))
                    ankle_z_chk = float(st_next_obs.get("onboard_max_ankle_z", st_next["max_ankle_z"]))
                    obj_z_chk = float(st_next_obs.get("onboard_obj_z", obj_z))
                    obj_spd_chk = float(st_next_obs.get("onboard_obj_speed", obj_speed))
                    spd_lim = 0.15 if self.onboard_depth_sim else 0.06
                    effective_lift = self.max_obj_z > (self.rest_obj_z + 0.15)
                    cond_box = (
                        self.has_lifted_box
                        and effective_lift
                        and (obj_z_chk < self.rest_obj_z + 0.04)
                        and (obj_spd_chk < spd_lim)
                        and (goal_dist_xy < self.settle_latch_xy_thresh)
                    )
                    cond_rel = contact_val < 0.25
                    cond_rob = (
                        (pel_z >= 0.58)
                        and (proj_grav_z <= -0.90)
                        and (ankle_z_chk <= 0.085)
                    )
                    if cond_box and cond_rel and cond_rob:
                        self.settle_counter += 1
                    elif cond_box:
                        self.settle_counter = max(0, self.settle_counter - 1)
                    else:
                        self.settle_counter = 0

                    if cond_box and cond_rel and cond_rob and self.settle_counter >= self.settle_latch_frames:
                        self.is_latched = True
                        self.latch_step = self.step_count
                        self.latched_target_xy = self.target_pos_w[0, :2].clone()
                        self.latched_goal_dist_xy = float(goal_dist_xy)
                        # Bumpless transfer at t_latch, smoothly converging to symmetric default stand
                        self.latched_q_pol = self.prev_exec_cmd_36[:, :29].clone()
                        self.latched_q_bfs = executed_cmd_36_bfs[:, :29].clone()
                        q_def_pol = self.tracker.default_joint_pos.unsqueeze(0)
                        self.latched_target_q_pol = q_def_pol.clone()
                        self.latched_target_q_bfs = q_def_pol[:, self.pol_to_bfs_idx].clone()
                        self.latched_start_cmd_bfs = executed_cmd_36_bfs.clone()

                # M1.3: KISS deadlock escape when stuck static pre-pickup for 3 blocks (60 steps)
                if (not self.is_latched) and self.enable_deadlock_escape and (not self.has_lifted_box) and (goal_dist_xy > 0.20):
                    cmd_v_xy = float(executed_cmd_36_bfs[0, 29:31].norm().item())
                    cmd_w = float(executed_cmd_36_bfs[0, 32:35].norm().item())
                    if cmd_v_xy < 0.08 and cmd_w < 0.10 and qvel_norm < 0.35:
                        self.deadlock_counter += 1
                    else:
                        self.deadlock_counter = 0
                    if self.deadlock_counter >= 60:
                        self.deadlock_counter = 0
                        self.deadlock_escapes += 1
                        new_seed = (self.active_seed or 0) + 1009 * self.deadlock_escapes + self.step_count
                        self._set_rng_seed(new_seed)
                        guide_cmd = self._build_walk_guide_cmd_bfs(st_next)
                        esc_tail_bfs = (
                            self._build_stand_cmd_bfs(st_next).unsqueeze(1).repeat(1, self.start_blend_steps, 1)
                            if self.start_blend_steps > 0
                            else None
                        )
                        self._init_cmd_exec_hist(guide_cmd)
                        self._fill_generator_obs_buffer(st_next)
                        self._run_generator_inference(old_tail_bfs=esc_tail_bfs)
                        self.gen_plan_step = self.step_count
                        self.current_cmd_36 = self.gen_cmd_buffer[:, 0, :].clone()
                        self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[:, 0, :].clone()
                        escaped_this_step = True

                if self.is_latched:
                    tail_cmd = self.latched_start_cmd_bfs[:, 29:].clone()
                    tail_cmd[:, 6] = 0.0
                    self.current_cmd_36 = torch.cat([self.latched_q_pol, tail_cmd], dim=-1)
                    self.current_cmd_36_bfs = torch.cat([self.latched_q_bfs, tail_cmd], dim=-1)
                elif not escaped_this_step:
                    # Deliver pending simulated-async Generator plan once `gen_async_delay_steps` elapsed
                    if self._pending_async_gen is not None:
                        trig_s, ready_s, pred_async = self._pending_async_gen
                        if self.step_count >= ready_s:
                            self._pending_async_gen = None
                            dk = self.step_count - trig_s
                            old_tail_bfs: Tensor | None = None
                            if self.crossfade_steps > 0:
                                s0 = min(int(self.step_count - self.gen_plan_step), int(self.gen_cmd_buffer_bfs.shape[1]))
                                s1 = min(int(self.gen_cmd_buffer_bfs.shape[1]), s0 + self.crossfade_steps)
                                if s1 > s0:
                                    old_tail_bfs = self.gen_cmd_buffer_bfs[:, s0:s1, :].clone()
                            self._install_generator_plan(pred_async, delta_k=dk, old_tail_bfs=old_tail_bfs)
                            self.gen_plan_step = trig_s
                            self._replanned_prev_step = True

                    if (
                        self._pending_async_gen is None
                        and (self.step_count - self.gen_plan_step) >= self.generator_call_interval
                    ):
                        if self.gen_async_delay_steps <= 0:
                            old_tail_bfs = None
                            if self.crossfade_steps > 0:
                                s0 = self.generator_call_interval
                                s1 = min(int(self.gen_cmd_buffer_bfs.shape[1]), s0 + self.crossfade_steps)
                                if s1 > s0:
                                    old_tail_bfs = self.gen_cmd_buffer_bfs[:, s0:s1, :].clone()
                            self._run_generator_inference(old_tail_bfs=old_tail_bfs)
                            self.gen_plan_step = self.step_count
                            self._replanned_prev_step = True
                        else:
                            pred_future = self._predict_raw_generator_plan()
                            self._pending_async_gen = (
                                self.step_count,
                                self.step_count + self.gen_async_delay_steps,
                                pred_future,
                            )

                    cmd_idx = min(
                        max(0, int(self.step_count - self.gen_plan_step)),
                        int(self.gen_cmd_buffer.shape[1]) - 1,
                    )
                    self.current_cmd_36 = self.gen_cmd_buffer[:, cmd_idx, :].clone()
                    self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[:, cmd_idx, :].clone()
        else:
            self.current_cmd_36 = self._get_replay_command(self.step_count)
            self.current_cmd_36_bfs = self._get_clip_command_bfs(self.step_count)

        proj_grav_z_ret = float(st_next["project_gravity"][0, 2].item())
        pelvis_tilt_deg = float(np.degrees(np.arccos(np.clip(-proj_grav_z_ret, -1.0, 1.0))))
        return {
            "step": float(self.step_count),
            "sim_time_s": float(self.mj_data.time),
            "pelvis_z": float(st_next["root_pos_w"][0, 2].item()),
            "pelvis_tilt_deg": pelvis_tilt_deg,
            "torso_z": float(st_next["anchor_pos_w"][0, 2].item()),
            "obj_z": obj_z,
            "goal_dist_m": goal_dist,
            "goal_dist_xy_m": goal_dist_xy,
            "contact_cmd": float(self.current_cmd_36[0, 35].item()),
            "cmd_jump_rad": cmd_jump_rad,
            "is_block_boundary": float(is_boundary_step),
            "qvel_norm": qvel_norm,
            "pitch_rate_rads": st_next["torso_pitch_rate"],
            "is_latched": float(self.is_latched),
            "is_safe_standing": float(self.is_safe_standing),
            "has_lifted_box": float(self.has_lifted_box),
            "settled_xy_err_m": float(self.placement_err_xy_at_settle),
            "fusion_state": self.last_fusion_state,
            "vision_pos_err_m": float(self.last_vision_pos_err_m),
        }
