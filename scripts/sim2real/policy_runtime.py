"""Shared MuJoCo-Free `PolicyRuntime` Layer for Both Sim2Sim and Onboard G1 Deployment.

Extracts 100% of the validated runtime glue logic from `scripts/sim2sim/policy_runner.py`
into a pure-NumPy stateful runtime so Stage 0 simulation tests the exact code that runs onboard:
1. `cmd_lag_steps=5` executed-command delay FIFO (`last_command` fed to Generator)
2. Fixed `generator_call_interval=20` (`2.5 Hz`)
3. `init_cmd_mode` (`auto` -> `walk_guide` / `zero_stand`) + `start_blend_steps=10`
4. Block-boundary short-window `crossfade_steps=4` on continuous dims `[:35]` (preserving `contact [35]`)
5. **Async Generator inference phase alignment**: when async inference takes `Δk` control steps (`45-80 ms`),
   consumes remaining tail frames of the previous 36-step block while waiting, then cuts into the new
   block at `cmd_idx = Δk` with the 4-step cross-fade aligned to `[Δk, Δk + 4)`!
6. C4 canonicalization applied identically to box quaternion AND target quaternion
7. Steady-state placement latch (`pel_z >= 0.58`, `proj_grav_z <= -0.90`, `max_ankle_z <= 0.085`,
   box height/speed/goal_dist for 10 frames -> 12-step vel decay + 40-step cosine ramp to `default_joint_pos`)
8. Pre-pickup 60-step deadlock escape re-seeding
9. **`TRACKER_SAFE_STAND` (Review #5)**: in-loop abort/recovery that keeps 50Hz Tracker active for balance
   while ramping reference commands smoothly to symmetric standing pose (zero open-loop PD fall risk!).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Dict, Optional, Sequence

import numpy as np

try:
    from .generator_numpy_runtime import apply_contact_hysteresis
except ImportError:
    from scripts.sim2real.generator_numpy_runtime import apply_contact_hysteresis

from .kinematics_np import (
    G1_29DOF_SDK_JOINT_NAMES,
    G1_ISAACLAB_BFS_JOINT_NAMES,
    build_joint_permutation,
)


HISTORY_LEN = 5
TRACKER_OBS_DIM = 510


@dataclass
class RuntimeConfig:
    task_name: str = "CarryBox"
    control_dt: float = 0.02
    generator_call_interval: int = 20
    downsample_rate: int = 5
    n_obs_steps: int = 1
    n_action_steps: int = 8
    supports_stand_start: bool = False
    cmd_lag_steps: int = 5
    init_cmd_mode: str = "auto"          # "auto" | "walk_guide" | "zero_stand"
    start_blend_steps: int = 10
    crossfade_steps: int = 4
    rtc_mode: str = "off"                     # "off" | "inpaint" | "vjp" (V2.0 VLA-style Real-Time Chunking)
    rtc_overlap_steps: int = 4                # 10 Hz soft-decay overlap window (4 steps = 0.4 s)
    rtc_delay_steps: int = 0                  # 10 Hz hard-locked latency prefix
    rtc_delay_50hz: int = -1                  # V2.2 P1-2: 50 Hz async delay prefix (-1 = auto from simulated_gen_async_delay_steps)
    rtc_guidance_weight: float = 1.0          # RTC guidance strength
    enable_settle_latch: bool = True
    settle_latch_xy_thresh: float = 0.55
    settle_latch_pelvis_z_min: float = 0.58
    settle_latch_ankle_z_max: float = 0.085
    settle_latch_speed_thresh_mps: float = 0.15  # Accommodates depth-pointcloud finite-difference jitter (~0.06-0.12 m/s)
    settle_latch_frames: int = 10
    latch_posture_ramp_steps: int = 40
    rest_obj_z: float = 0.14
    enable_deadlock_escape: bool = True
    action_delay_steps: int = 0
    action_ema_alpha: float = 1.0
    simulated_gen_async_delay_steps: int = 0  # Stage 0 simulation of 40-80ms (2-4 steps) async Generator latency
    contact_hysteresis_enabled: bool = False
    contact_hysteresis_hi: float = 0.60
    contact_hysteresis_lo: float = 0.40
    perception_mode: str = "legacy_pose"      # "legacy_pose" | "e2e_depth"
    history_len: int = HISTORY_LEN            # 5 for legacy 510-D Tracker, 10 (V2.1) or 16 (V2.2) for E2E Depth Tracker
    depth_in_channels: int = 1                # Tracker depth channels (1 or 3)
    generator_depth_in_channels: int = 1       # Generator depth channels, opt-in C=3
    depth_stack_stride: int = 4               # V2.2 P0-2: 50 Hz control steps between stacked depth frames


@dataclass
class RuntimeObservation:
    """Single 50Hz step input to `PolicyRuntime` (all arrays 1-D float64/float32)."""

    base_ang_vel: np.ndarray            # (3,) in `pelvis` frame (`LowState.imu_state.gyroscope`)
    project_gravity: np.ndarray         # (3,) in `pelvis` frame
    q_pol: np.ndarray                   # (29,) joint positions in Tracker `joint_names` order
    qd_pol: np.ndarray                  # (29,) joint velocities in Tracker `joint_names` order
    tracker_obj_pos_b: np.ndarray       # (3,) box pos in `torso_link` for 50Hz Tracker (unused in e2e_depth)
    tracker_obj_ori_6d: np.ndarray      # (6,) box SUGAR col-6D ori in `torso_link` (unused in e2e_depth)
    gen_obj_pos_b: np.ndarray           # (3,) box pos in `torso_link` for 2.5Hz Generator (unused in e2e_depth)
    gen_obj_quat_b: np.ndarray          # (4,) box `wxyz` quat in `torso_link` (unused in e2e_depth)
    target_obj_pos_b: np.ndarray        # (3,) target pos in `torso_link` (projected via 10Hz LIO / sim)
    target_obj_quat_b: np.ndarray       # (4,) target `wxyz` quat in `torso_link`
    pelvis_z_m: float                   # Support-leg FK pelvis height (or sim world `root_pos_w[2]`)
    max_ankle_z_m: float                # Support-leg FK max ankle height (or sim world `max_ankle_z`)
    obj_z_m: float                      # Estimated box height above floor (nan when pose-free e2e_depth)
    obj_speed_mps: float                # Estimated box linear speed (nan when pose-free e2e_depth)
    goal_dist_xy_m: float               # Horizontal XY distance between box and target goal (nan when pose-free)
    depth_img: Optional[np.ndarray] = None  # (1, 58, 87) float32 in [-0.5, +0.5] for e2e_depth mode


@dataclass
class RuntimeStepOutput:
    q_target_pol: np.ndarray            # (29,) PD target joint angles in Tracker policy joint order
    q_target_sdk: np.ndarray            # (29,) PD target joint angles in Unitree SDK `0..28` order
    raw_action_pol: np.ndarray          # (29,) raw Tracker network output
    exec_action_pol: np.ndarray         # (29,) post-delay / post-EMA executed action
    current_cmd_36_pol: np.ndarray      # (36,) reference command fed to Tracker this step
    current_cmd_36_bfs: np.ndarray      # (36,) reference command in IsaacLab BFS joint order
    contact_intent: float               # `current_cmd_36[35]`
    cmd_jump_rad: float
    is_block_boundary: bool
    is_latched: bool
    is_safe_standing: bool
    has_lifted_box: bool
    deadlock_escapes: int


# Type aliases for pluggable inference backends (PyTorch / ONNXRuntime / TensorRT 8.5)
# NOTE: Must use `typing.Dict` / `typing.Optional` because `from __future__ import annotations`
# does NOT defer evaluation of assignment RHS on Jetson Orin NX Python 3.8.10!
TrackerInferFn = Callable[[np.ndarray], np.ndarray]
# `gen_obs_dict` maps keys -> `(1, obs_buf_len, D)` float32 arrays; returns `(1, act_buf_len, 36)` float32 in BFS order
GeneratorInferFn = Callable[[Dict[str, np.ndarray], Optional[int]], np.ndarray]


class AsyncPlanner:
    """One outstanding plan. A result belongs to its trigger tick, never to its arrival tick."""

    def __init__(self, pool, infer_fn: GeneratorInferFn, max_delay_steps: int, dt: float = 0.02):
        self.pool = pool
        self.infer_fn = infer_fn
        self.max_delay_steps = int(max_delay_steps)
        self.dt = dt
        self.pending = None
        self.error = ""
        self.latencies_ms: list[float] = []
        self.worker_ms: list[float] = []
        self.requests = 0

    def request(self, step: int, obs: dict[str, np.ndarray], seed: int | None, rtc_kwargs: dict | None = None) -> None:
        if self.pending is not None or self.error:
            raise RuntimeError("Planner already busy or stopped")
        started = time.monotonic()

        def timed_inference(snapshot, request_seed, request_rtc_kwargs):
            if request_rtc_kwargs and getattr(self.infer_fn, "supports_rtc", False):
                plan = self.infer_fn(snapshot, request_seed, **request_rtc_kwargs)
            else:
                plan = self.infer_fn(snapshot, request_seed)
            return plan, time.monotonic() - started

        future = self.pool.submit(timed_inference, {k: v.copy() for k, v in obs.items()}, seed, rtc_kwargs or {})
        self.pending = (step, started, future)
        self.requests += 1

    def poll(self, step: int, horizon: int) -> tuple[int, np.ndarray] | None:
        if self.pending is None:
            return None
        trigger, started, future = self.pending
        elapsed = time.monotonic() - started
        # Allow up to one scheduling period between completion and polling.
        if step - trigger > self.max_delay_steps or elapsed > (self.max_delay_steps + 1) * self.dt:
            self.error = "planner_timeout"
            self.pending = None
            return None
        if not future.done():
            return None
        self.pending = None
        try:
            result, worker_sec = future.result()
            self.worker_ms.append(worker_sec * 1000.0)
            if not 0.0 <= worker_sec <= self.max_delay_steps * self.dt:
                self.error = "planner_timeout"
                return None
            plan = np.asarray(result, dtype=np.float32)
        except Exception as exc:
            self.error = f"planner_exception({type(exc).__name__})"
            return None
        if plan.shape != (1, horizon, 36) or not np.isfinite(plan).all():
            self.error = "invalid_generator_output"
            return None
        self.latencies_ms.append(elapsed * 1000.0)
        return trigger, plan


class PolicyRuntime:
    """Hardware-agnostic 50Hz Tracker + 2.5Hz Generator runtime state machine."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        *,
        policy_joint_names: Sequence[str],
        default_joint_pos_pol: np.ndarray,
        action_scale_pol: np.ndarray,
        tracker_infer_fn: TrackerInferFn,
        generator_infer_fn: GeneratorInferFn | None = None,
        seed: int | None = 42,
    ) -> None:
        self.cfg = cfg
        self.policy_joint_names = list(policy_joint_names)
        self.default_q_pol = np.asarray(default_joint_pos_pol, dtype=np.float64).reshape(29)
        self.action_scale_pol = np.asarray(action_scale_pol, dtype=np.float64).reshape(29)
        self.tracker_infer_fn = tracker_infer_fn
        self.generator_infer_fn = generator_infer_fn
        self.default_seed = seed
        self.active_seed = seed

        # Exact 29-DoF permutations among Policy, IsaacLab BFS (Generator), and Unitree SDK (`0..28`)
        self.bfs_to_pol = build_joint_permutation(G1_ISAACLAB_BFS_JOINT_NAMES, self.policy_joint_names)
        self.pol_to_bfs = build_joint_permutation(self.policy_joint_names, G1_ISAACLAB_BFS_JOINT_NAMES)
        self.pol_to_sdk = build_joint_permutation(self.policy_joint_names, G1_29DOF_SDK_JOINT_NAMES)
        self.sdk_to_pol = build_joint_permutation(G1_29DOF_SDK_JOINT_NAMES, self.policy_joint_names)

        self.obs_buf_len = (max(1, int(cfg.n_obs_steps)) - 1) * int(cfg.downsample_rate) + 1
        self.act_buf_len = (max(2, int(cfg.n_action_steps)) - 1) * int(cfg.downsample_rate) + 1
        self.gen_interval = min(int(cfg.generator_call_interval), self.act_buf_len)
        self.history_len = max(1, int(cfg.history_len))
        self.is_e2e_depth = str(cfg.perception_mode).lower() == "e2e_depth"
        self.depth_in_channels = max(1, int(cfg.depth_in_channels))
        self.generator_depth_in_channels = max(1, int(cfg.generator_depth_in_channels))
        self.depth_stack_stride = max(1, int(cfg.depth_stack_stride))
        self._depth_ring_len = (max(self.depth_in_channels, self.generator_depth_in_channels) - 1) * self.depth_stack_stride + 1
        self._depth_stack_ring = np.zeros((self._depth_ring_len, 58, 87), dtype=np.float32)
        self._depth_stack_seeded = False

        # Rolling buffers
        self.hist_ang_vel = np.zeros((self.history_len, 3), dtype=np.float32)
        self.hist_q_rel = np.zeros((self.history_len, 29), dtype=np.float32)
        self.hist_qd_rel = np.zeros((self.history_len, 29), dtype=np.float32)
        self.hist_actions = np.zeros((self.history_len, 29), dtype=np.float32)
        self.hist_proj_grav = np.zeros((self.history_len, 3), dtype=np.float32)

        if self.is_e2e_depth:
            self.gen_obs_buffer: dict[str, np.ndarray] = {
                "depth_img": np.zeros((1, self.obs_buf_len, self.generator_depth_in_channels, 58, 87), dtype=np.float32),
                "joint_pos": np.zeros((1, self.obs_buf_len, 29), dtype=np.float32),
                "project_gravity": np.zeros((1, self.obs_buf_len, 3), dtype=np.float32),
                "target_obj_pos_b": np.zeros((1, self.obs_buf_len, 3), dtype=np.float32),
                "target_obj_ori_b": np.zeros((1, self.obs_buf_len, 4), dtype=np.float32),
                "last_command": np.zeros((1, self.obs_buf_len, 36), dtype=np.float32),
            }
        else:
            self.gen_obs_buffer = {
                "obj_pos_b": np.zeros((1, self.obs_buf_len, 3), dtype=np.float32),
                "obj_ori_b": np.zeros((1, self.obs_buf_len, 4), dtype=np.float32),
                "joint_pos": np.zeros((1, self.obs_buf_len, 29), dtype=np.float32),
                "project_gravity": np.zeros((1, self.obs_buf_len, 3), dtype=np.float32),
                "target_obj_pos_b": np.zeros((1, self.obs_buf_len, 3), dtype=np.float32),
                "target_obj_ori_b": np.zeros((1, self.obs_buf_len, 4), dtype=np.float32),
                "last_command": np.zeros((1, self.obs_buf_len, 36), dtype=np.float32),
            }
        self.gen_cmd_buffer_bfs = np.zeros((1, self.act_buf_len, 36), dtype=np.float32)
        self.gen_cmd_buffer_pol = np.zeros((1, self.act_buf_len, 36), dtype=np.float32)
        self.cmd_exec_hist = np.zeros((max(1, int(cfg.cmd_lag_steps)), 36), dtype=np.float32)
        self.last_command = np.zeros((36,), dtype=np.float32)

        self.current_cmd_36_pol = np.zeros((36,), dtype=np.float32)
        self.current_cmd_36_bfs = np.zeros((36,), dtype=np.float32)
        self.prev_exec_cmd_36_pol = np.zeros((36,), dtype=np.float32)

        # State flags
        self.step_count = 0
        self.gen_plan_step = 0
        self._replanned_prev_step = False
        self.has_lifted_box = False
        self._lift_steps = 0
        self._off_target_steps = 0
        self.max_obj_z = float(cfg.rest_obj_z)
        self.settle_counter = 0
        self.is_latched = False
        self.is_safe_standing = False
        self.latch_step = -1
        self.latched_goal_dist_xy = 0.0
        self.latched_target_xy_b_norm = 0.0
        self.latched_q_pol = np.zeros(29, dtype=np.float32)
        self.latched_q_bfs = np.zeros(29, dtype=np.float32)
        self.latched_target_q_pol = self.default_q_pol.astype(np.float32)
        self.latched_target_q_bfs = self.default_q_pol[self.pol_to_bfs].astype(np.float32)
        self.latched_start_cmd_bfs = np.zeros(36, dtype=np.float32)
        self.deadlock_counter = 0
        self.deadlock_escapes = 0

        # Action delay / EMA & async Generator queue
        self._action_delay_queue: list[np.ndarray] = []
        self._action_delay_seeded = False
        self._ema_action: np.ndarray | None = None
        self._pending_async_plan: tuple[int, int, np.ndarray] | None = None
        self.rtc_prev_chunk_bfs: np.ndarray | None = None
        self.rtc_exec_advance_steps: int = 0  # (trigger_step, ready_step, pred_bfs)
        self.contact_hysteresis_state = np.float32(0.0)

    @property
    def effective_rtc_delay_50hz(self) -> int:
        """Resolved 50 Hz async RTC prefix delay (explicit `rtc_delay_50hz` or `simulated_gen_async_delay_steps`)."""
        if int(self.cfg.rtc_delay_50hz) >= 0:
            return int(self.cfg.rtc_delay_50hz)
        return max(0, int(self.cfg.simulated_gen_async_delay_steps))

    def _seed_depth_stack(self, depth_img: Optional[np.ndarray]) -> None:
        if not self.is_e2e_depth or depth_img is None:
            self._depth_stack_seeded = False
            return
        frame = np.asarray(depth_img, dtype=np.float32).reshape(-1, 58, 87)[-1]
        self._depth_stack_ring[:] = frame[None, :, :]
        self._depth_stack_seeded = True

    def _push_depth_stack(self, depth_img: Optional[np.ndarray]) -> None:
        if not self.is_e2e_depth or depth_img is None or self.depth_in_channels <= 1:
            return
        frame = np.asarray(depth_img, dtype=np.float32).reshape(-1, 58, 87)[-1]
        if not self._depth_stack_seeded:
            self._depth_stack_ring[:] = frame[None, :, :]
            self._depth_stack_seeded = True
            return
        if self._depth_ring_len > 1:
            self._depth_stack_ring[:-1] = self._depth_stack_ring[1:]
        self._depth_stack_ring[-1] = frame

    def _get_stacked_depth_input(self, depth_img: np.ndarray) -> np.ndarray:
        arr = np.asarray(depth_img, dtype=np.float32)
        if self.depth_in_channels <= 1:
            return arr.reshape(1, 1, 58, 87)
        if arr.ndim == 4 and arr.shape[1] == self.depth_in_channels:
            return arr.reshape(1, self.depth_in_channels, 58, 87)
        if arr.ndim == 3 and arr.shape[0] == self.depth_in_channels:
            return arr.reshape(1, self.depth_in_channels, 58, 87)
        frame = arr.reshape(-1, 58, 87)[-1]
        if not self._depth_stack_seeded:
            self._depth_stack_ring[:] = frame[None, :, :]
            self._depth_stack_seeded = True
        else:
            self._depth_stack_ring[-1] = frame
        # Return chronological oldest -> newest `(1, C, 58, 87)`
        return self._depth_stack_ring[:: self.depth_stack_stride][None, :, :, :].copy()

    def _resolve_init_cmd_mode(self) -> str:
        if self.cfg.init_cmd_mode == "auto":
            if self.is_e2e_depth:
                return "zero_stand"
            return "zero_stand" if self.cfg.supports_stand_start else "walk_guide"
        return self.cfg.init_cmd_mode

    def build_stand_cmd_bfs(self, q_pol: np.ndarray) -> np.ndarray:
        q_bfs = np.asarray(q_pol, dtype=np.float32).reshape(29)[self.pol_to_bfs]
        return np.concatenate([q_bfs, np.zeros(7, dtype=np.float32)], axis=0)

    def build_walk_guide_cmd_bfs(self, q_pol: np.ndarray, obj_pos_b: np.ndarray) -> np.ndarray:
        q_bfs = np.asarray(q_pol, dtype=np.float32).reshape(29)[self.pol_to_bfs]
        d_xy = np.asarray(obj_pos_b[:2], dtype=np.float64)
        bn = float(np.linalg.norm(d_xy))
        dir_xy = (d_xy / bn) if bn > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
        vx = 0.50 * float(dir_xy[0])
        vy = 0.50 * float(dir_xy[1])
        yaw_err = float(math.atan2(dir_xy[1], dir_xy[0]))
        w_yaw = max(-0.6, min(0.6, 0.8 * yaw_err))
        tail = np.array([vx, vy, 0.0, 0.0, 0.0, w_yaw, 0.0], dtype=np.float32)
        return np.concatenate([q_bfs, tail], axis=0)

    def _init_cmd_exec_hist(self, cmd_bfs_36: np.ndarray) -> None:
        c = np.asarray(cmd_bfs_36, dtype=np.float32).reshape(1, 36)
        self.cmd_exec_hist = np.repeat(c, max(1, int(self.cfg.cmd_lag_steps)), axis=0)
        self.last_command = self.cmd_exec_hist[0].copy()

    def _push_cmd_exec_hist(self, executed_cmd_bfs_36: np.ndarray) -> None:
        if self.cmd_exec_hist.shape[0] > 1:
            self.cmd_exec_hist[:-1] = self.cmd_exec_hist[1:]
        self.cmd_exec_hist[-1] = np.asarray(executed_cmd_bfs_36, dtype=np.float32).reshape(36)
        self.last_command = self.cmd_exec_hist[0].copy()

    def _single_gen_obs_frame(self, obs: RuntimeObservation) -> dict[str, np.ndarray]:
        q_bfs = np.asarray(obs.q_pol, dtype=np.float32).reshape(29)[self.pol_to_bfs]
        frame: dict[str, np.ndarray] = {
            "joint_pos": q_bfs,
            "project_gravity": np.asarray(obs.project_gravity, dtype=np.float32).reshape(3),
            "target_obj_pos_b": np.asarray(obs.target_obj_pos_b, dtype=np.float32).reshape(3),
            "target_obj_ori_b": np.asarray(obs.target_obj_quat_b, dtype=np.float32).reshape(4),
            "last_command": self.last_command.copy(),
        }
        if self.is_e2e_depth:
            if obs.depth_img is None:
                raise ValueError("`RuntimeObservation.depth_img` is required in `e2e_depth` mode!")
            if self.generator_depth_in_channels <= 1:
                frame["depth_img"] = self._depth_stack_ring[-1][None, :, :].copy()
            else:
                frame["depth_img"] = self._depth_stack_ring[:: self.depth_stack_stride][: self.generator_depth_in_channels].copy()
        else:
            frame["obj_pos_b"] = np.asarray(obs.gen_obj_pos_b, dtype=np.float32).reshape(3)
            frame["obj_ori_b"] = np.asarray(obs.gen_obj_quat_b, dtype=np.float32).reshape(4)
        return frame

    def _fill_gen_obs_buffer(self, obs: RuntimeObservation) -> None:
        cur = self._single_gen_obs_frame(obs)
        for k, val in cur.items():
            self.gen_obs_buffer[k] = np.repeat(val[None, None, ...], self.obs_buf_len, axis=1)

    def _update_gen_obs_buffer(self, obs: RuntimeObservation) -> None:
        cur = self._single_gen_obs_frame(obs)
        for k, val in cur.items():
            if self.obs_buf_len > 1:
                self.gen_obs_buffer[k][:, :-1] = self.gen_obs_buffer[k][:, 1:]
            self.gen_obs_buffer[k][:, -1] = val

    def install_new_generator_plan(
        self,
        pred_bfs_36: np.ndarray,
        *,
        trigger_step: int,
        arrival_step: int,
        old_tail_override_bfs: np.ndarray | None = None,
    ) -> None:
        """Install a newly produced `(1, act_buf_len, 36)` plan with exact async phase compensation `Δk`."""
        pred = np.asarray(pred_bfs_36, dtype=np.float32).reshape(1, -1, 36).copy()
        delta_k = max(0, int(arrival_step - trigger_step))
        delta_k = min(delta_k, pred.shape[1] - 1)

        if bool(self.cfg.contact_hysteresis_enabled) and pred.shape[-1] > 35:
            state = np.full((pred.shape[0],), self.contact_hysteresis_state, dtype=np.float32)
            for ti in range(pred.shape[1]):
                state = apply_contact_hysteresis(pred[:, ti, 35], state, self.cfg.contact_hysteresis_hi, self.cfg.contact_hysteresis_lo)
                pred[:, ti, 35] = state
            self.contact_hysteresis_state = np.float32(state[0])

        if self.cfg.crossfade_steps > 0:
            if old_tail_override_bfs is not None:
                old_tail = np.asarray(old_tail_override_bfs, dtype=np.float32).reshape(1, -1, 36)
            else:
                # Old buffer index corresponding to `[arrival_step, arrival_step + crossfade_steps)`
                old_start = min(int(arrival_step - self.gen_plan_step), self.gen_cmd_buffer_bfs.shape[1])
                old_end = min(self.gen_cmd_buffer_bfs.shape[1], old_start + int(self.cfg.crossfade_steps))
                old_tail = self.gen_cmd_buffer_bfs[:, old_start:old_end, :].copy()

            rem_new = pred.shape[1] - delta_k
            k_fade = min(int(old_tail.shape[1]), int(rem_new), int(self.cfg.crossfade_steps))
            if k_fade > 0:
                alphas = (np.arange(1, k_fade + 1, dtype=np.float32) / float(k_fade + 1)).reshape(1, k_fade, 1)
                # CRITICAL (Review #1): Cross-fade continuous dims `[:35]` ONLY; never fade contact bit `[35]`!
                pred[:, delta_k : delta_k + k_fade, :35] = (
                    (1.0 - alphas) * old_tail[:, :k_fade, :35] + alphas * pred[:, delta_k : delta_k + k_fade, :35]
                )

        self.gen_cmd_buffer_bfs = pred
        q_pol = pred[:, :, :29][:, :, self.bfs_to_pol]
        self.gen_cmd_buffer_pol = np.concatenate([q_pol, pred[:, :, 29:]], axis=-1)
        # Anchor `gen_plan_step = trigger_step` so `cmd_idx = step_now - gen_plan_step == delta_k`!
        self.gen_plan_step = int(trigger_step)
        self._replanned_prev_step = True

    def reset(
        self,
        init_obs: RuntimeObservation,
        *,
        initial_fixed_cmd_bfs: np.ndarray | None = None,
        precomputed_init_plan_bfs: np.ndarray | None = None,
        seed: int | None = None,
    ) -> None:
        self.active_seed = seed if seed is not None else self.default_seed
        q_rel = np.asarray(init_obs.q_pol, dtype=np.float32).reshape(29) - self.default_q_pol.astype(np.float32)
        self.hist_ang_vel[:] = np.asarray(init_obs.base_ang_vel, dtype=np.float32).reshape(1, 3)
        self.hist_q_rel[:] = q_rel.reshape(1, 29)
        self.hist_qd_rel[:] = np.asarray(init_obs.qd_pol, dtype=np.float32).reshape(1, 29)
        self.hist_actions.fill(0.0)
        self.hist_proj_grav[:] = np.asarray(init_obs.project_gravity, dtype=np.float32).reshape(1, 3)

        self.step_count = 0
        self.gen_plan_step = 0
        self._replanned_prev_step = False
        self.has_lifted_box = False
        self._lift_steps = 0
        self._off_target_steps = 0
        self.max_obj_z = float(init_obs.obj_z_m)
        self.settle_counter = 0
        self.is_latched = False
        self.is_safe_standing = False
        self.latch_step = -1
        self.deadlock_counter = 0
        self.deadlock_escapes = 0
        self._action_delay_queue = [np.zeros(29, dtype=np.float64) for _ in range(max(0, int(self.cfg.action_delay_steps)))]
        self._action_delay_seeded = False
        self._ema_action = None
        self._pending_async_plan = None
        self.contact_hysteresis_state = np.float32(0.0)
        self._seed_depth_stack(init_obs.depth_img)

        if initial_fixed_cmd_bfs is not None or self.generator_infer_fn is None:
            init_bfs = (
                self.build_stand_cmd_bfs(init_obs.q_pol)
                if initial_fixed_cmd_bfs is None
                else np.asarray(initial_fixed_cmd_bfs, dtype=np.float32).reshape(36)
            )
            self._init_cmd_exec_hist(init_bfs)
            self.current_cmd_36_bfs = init_bfs.copy()
            self.current_cmd_36_pol = np.concatenate([init_bfs[:29][self.bfs_to_pol], init_bfs[29:]], axis=0)
            self.prev_exec_cmd_36_pol = self.current_cmd_36_pol.copy()
            return

        start_tail_bfs: np.ndarray | None = None
        if self._resolve_init_cmd_mode() == "zero_stand":
            init_cmd_bfs = self.build_stand_cmd_bfs(init_obs.q_pol)
        else:
            init_cmd_bfs = self.build_walk_guide_cmd_bfs(init_obs.q_pol, init_obs.gen_obj_pos_b)
            if self.cfg.start_blend_steps > 0:
                stand_1 = self.build_stand_cmd_bfs(init_obs.q_pol).reshape(1, 1, 36)
                start_tail_bfs = np.repeat(stand_1, int(self.cfg.start_blend_steps), axis=1)

        self._init_cmd_exec_hist(init_cmd_bfs)
        self._fill_gen_obs_buffer(init_obs)
        if precomputed_init_plan_bfs is not None:
            pred_bfs = np.asarray(precomputed_init_plan_bfs, dtype=np.float32)
        else:
            pred_bfs = self.generator_infer_fn(
                {k: v.copy() for k, v in self.gen_obs_buffer.items()},
                self.active_seed,
            )
        self.install_new_generator_plan(
            pred_bfs,
            trigger_step=0,
            arrival_step=0,
            old_tail_override_bfs=start_tail_bfs,
        )
        self._replanned_prev_step = False
        self.current_cmd_36_pol = self.gen_cmd_buffer_pol[0, 0].copy()
        self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[0, 0].copy()
        self.prev_exec_cmd_36_pol = self.current_cmd_36_pol.copy()

    def activate_autonomous_from_stand(
        self,
        obs: RuntimeObservation,
        *,
        precomputed_init_plan_bfs: np.ndarray | None = None,
        seed: int | None = None,
    ) -> None:
        """Transition cleanly from grounded `STARTUP_RAMP` closed-loop standing into autonomous Generator planning.

        Preserves the real 5-frame proprioception & executed-action history accumulated during grounded standing
        balance, while resetting autonomous planner counters to `step_count = 0`, `cmd_idx = 0`, and
        `start_blend_steps = 10` from the current standing reference command!
        """
        if self.generator_infer_fn is None and precomputed_init_plan_bfs is None:
            return
        self.active_seed = seed if seed is not None else self.default_seed
        self.step_count = 0
        self.gen_plan_step = 0
        self._replanned_prev_step = False
        self.has_lifted_box = False
        self._lift_steps = 0
        self._off_target_steps = 0
        self.max_obj_z = float(obs.obj_z_m)
        self.settle_counter = 0
        self.is_latched = False
        self.is_safe_standing = False
        self.latch_step = -1
        self.deadlock_counter = 0
        self.deadlock_escapes = 0
        self._pending_async_plan = None
        if not self._depth_stack_seeded:
            self._seed_depth_stack(obs.depth_img)

        start_tail_bfs: np.ndarray | None = None
        if self._resolve_init_cmd_mode() == "zero_stand":
            init_cmd_bfs = self.build_stand_cmd_bfs(obs.q_pol)
        else:
            init_cmd_bfs = self.build_walk_guide_cmd_bfs(obs.q_pol, obs.gen_obj_pos_b)
            if self.cfg.start_blend_steps > 0:
                stand_cur = self.current_cmd_36_bfs.reshape(1, 1, 36).copy()
                start_tail_bfs = np.repeat(stand_cur, int(self.cfg.start_blend_steps), axis=1)

        self._init_cmd_exec_hist(init_cmd_bfs)
        self._fill_gen_obs_buffer(obs)
        if precomputed_init_plan_bfs is not None:
            pred_bfs = np.asarray(precomputed_init_plan_bfs, dtype=np.float32)
        else:
            assert self.generator_infer_fn is not None
            pred_bfs = self.generator_infer_fn(
                {k: v.copy() for k, v in self.gen_obs_buffer.items()},
                self.active_seed,
            )
        self.install_new_generator_plan(
            pred_bfs,
            trigger_step=0,
            arrival_step=0,
            old_tail_override_bfs=start_tail_bfs,
        )
        self._replanned_prev_step = False
        self.current_cmd_36_pol = self.gen_cmd_buffer_pol[0, 0].copy()
        self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[0, 0].copy()
        self.prev_exec_cmd_36_pol = self.current_cmd_36_pol.copy()

    def trigger_safe_stand(self) -> None:
        """Enter `TRACKER_SAFE_STAND` (Review #5): keep 50Hz Tracker active while smoothly ramping to symmetric stand."""
        if self.is_safe_standing:
            return
        self.is_safe_standing = True
        self.is_latched = True
        self.latch_step = self.step_count
        self._pending_async_plan = None
        self.latched_q_pol = self.prev_exec_cmd_36_pol[:29].copy()
        self.latched_q_bfs = self.current_cmd_36_bfs[:29].copy()
        self.latched_target_q_pol = self.default_q_pol.astype(np.float32)
        self.latched_target_q_bfs = self.default_q_pol[self.pol_to_bfs].astype(np.float32)
        self.latched_start_cmd_bfs = self.current_cmd_36_bfs.copy()

    def assemble_proprio_hist_flat(self) -> np.ndarray:
        """Construct pure term-major proprioceptive history `(1, history_len * 93)` matching `hoi_task.py`."""
        return np.concatenate(
            [
                self.hist_ang_vel.reshape(-1),
                self.hist_q_rel.reshape(-1),
                self.hist_qd_rel.reshape(-1),
                self.hist_actions.reshape(-1),
                self.hist_proj_grav.reshape(-1),
            ],
            axis=0,
        ).reshape(1, self.history_len * 93)

    def assemble_tracker_obs_510(self, obs: RuntimeObservation) -> np.ndarray:
        """Construct exact 510-D `TrackerCfg` observation vector `(1, 510)` float32."""
        return np.concatenate(
            [
                self.current_cmd_36_pol.astype(np.float32),
                self.hist_ang_vel.reshape(-1),
                self.hist_q_rel.reshape(-1),
                self.hist_qd_rel.reshape(-1),
                self.hist_actions.reshape(-1),
                self.hist_proj_grav.reshape(-1),
                np.asarray(obs.tracker_obj_pos_b, dtype=np.float32).reshape(3),
                np.asarray(obs.tracker_obj_ori_6d, dtype=np.float32).reshape(6),
            ],
            axis=0,
        ).reshape(1, TRACKER_OBS_DIM)

    def compute_action(self, obs: RuntimeObservation) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
        """Run 50Hz Tracker inference on `obs` BEFORE stepping physics / sending `LowCmd`."""
        is_boundary = (self.step_count > 0) and self._replanned_prev_step
        self._replanned_prev_step = False
        cmd_jump = (
            float(np.linalg.norm(self.current_cmd_36_pol[:29] - self.prev_exec_cmd_36_pol[:29]))
            if self.step_count > 0
            else 0.0
        )
        self.prev_exec_cmd_36_pol = self.current_cmd_36_pol.copy()

        if self.is_e2e_depth:
            if obs.depth_img is None:
                raise ValueError("`RuntimeObservation.depth_img` is required in `e2e_depth` mode!")
            dep = self._get_stacked_depth_input(obs.depth_img)
            cmd = self.current_cmd_36_pol.astype(np.float32).reshape(1, 36)
            prop = self.assemble_proprio_hist_flat()
            raw_act = np.asarray(self.tracker_infer_fn(dep, cmd, prop), dtype=np.float64).reshape(29)  # type: ignore[call-arg]
        else:
            obs_510 = self.assemble_tracker_obs_510(obs)
            raw_act = np.asarray(self.tracker_infer_fn(obs_510), dtype=np.float64).reshape(29)

        if self.cfg.action_delay_steps > 0:
            if not self._action_delay_seeded:
                self._action_delay_queue = [raw_act.copy() for _ in range(int(self.cfg.action_delay_steps))]
                self._action_delay_seeded = True
            exec_act = self._action_delay_queue.pop(0)
            self._action_delay_queue.append(raw_act.copy())
        else:
            exec_act = raw_act.copy()

        if self.cfg.action_ema_alpha < 1.0:
            if self._ema_action is None:
                self._ema_action = exec_act.copy()
            else:
                a_f = float(self.cfg.action_ema_alpha)
                self._ema_action = a_f * exec_act + (1.0 - a_f) * self._ema_action
            exec_act = self._ema_action.copy()

        q_target_pol = self.default_q_pol + self.action_scale_pol * exec_act
        return q_target_pol, raw_act, exec_act, is_boundary, cmd_jump

    def advance_after_step(
        self,
        next_obs: RuntimeObservation,
        raw_action_pol: np.ndarray,
        *,
        override_next_cmd_bfs: np.ndarray | None = None,
        external_async_plan_ready: tuple[int, np.ndarray] | None = None,
        planner: AsyncPlanner | None = None,
    ) -> RuntimeStepOutput:
        """Advance rolling 5-frame history, latch/escape FSM, and next reference command AFTER physics/SDK tick."""
        executed_cmd_bfs = self.current_cmd_36_bfs.copy()
        self.step_count += 1

        # Roll 5-step proprioception history
        q_rel_next = np.asarray(next_obs.q_pol, dtype=np.float32).reshape(29) - self.default_q_pol.astype(np.float32)
        self.hist_ang_vel[:-1] = self.hist_ang_vel[1:]
        self.hist_ang_vel[-1] = np.asarray(next_obs.base_ang_vel, dtype=np.float32).reshape(3)
        self.hist_q_rel[:-1] = self.hist_q_rel[1:]
        self.hist_q_rel[-1] = q_rel_next
        self.hist_qd_rel[:-1] = self.hist_qd_rel[1:]
        self.hist_qd_rel[-1] = np.asarray(next_obs.qd_pol, dtype=np.float32).reshape(29)
        self.hist_actions[:-1] = self.hist_actions[1:]
        self.hist_actions[-1] = np.asarray(raw_action_pol, dtype=np.float32).reshape(29)
        self.hist_proj_grav[:-1] = self.hist_proj_grav[1:]
        self.hist_proj_grav[-1] = np.asarray(next_obs.project_gravity, dtype=np.float32).reshape(3)
        self._push_depth_stack(next_obs.depth_img)

        has_box_metrics = (
            math.isfinite(float(next_obs.obj_z_m))
            and math.isfinite(float(next_obs.obj_speed_mps))
            and math.isfinite(float(next_obs.goal_dist_xy_m))
        )
        if has_box_metrics:
            self.max_obj_z = max(self.max_obj_z, float(next_obs.obj_z_m))
            if not self.has_lifted_box:
                # Require sustained lift during grasp, not a single noisy depth sample.
                lifting = next_obs.obj_z_m > self.cfg.rest_obj_z + 0.06 and executed_cmd_bfs[35] > 0.5
                self._lift_steps = self._lift_steps + 1 if lifting else 0
                self.has_lifted_box = self._lift_steps * self.cfg.control_dt >= 0.10

        # Fixed / replay command mode (Level 2/3 stand or trajectory replay)
        if override_next_cmd_bfs is not None or self.generator_infer_fn is None:
            nxt_bfs = (
                self.build_stand_cmd_bfs(next_obs.q_pol)
                if override_next_cmd_bfs is None
                else np.asarray(override_next_cmd_bfs, dtype=np.float32).reshape(36)
            )
            self.current_cmd_36_bfs = nxt_bfs.copy()
            self.current_cmd_36_pol = np.concatenate([nxt_bfs[:29][self.bfs_to_pol], nxt_bfs[29:]], axis=0)
        else:
            # Autonomous closed-loop Generator mode
            self._push_cmd_exec_hist(executed_cmd_bfs)
            self._update_gen_obs_buffer(next_obs)

            # A released box resting away from the goal is a failed carry.
            # Stop before accepting another plan, including a pending retry.
            if has_box_metrics and not self.is_latched and self.cfg.task_name == "CarryBox" and self.has_lifted_box:
                off_target = (
                    executed_cmd_bfs[35] < 0.25
                    and abs(next_obs.obj_z_m - self.cfg.rest_obj_z) < 0.04
                    and next_obs.obj_speed_mps < self.cfg.settle_latch_speed_thresh_mps
                    and next_obs.goal_dist_xy_m >= self.cfg.settle_latch_xy_thresh
                )
                self._off_target_steps = self._off_target_steps + 1 if off_target else 0
                if self._off_target_steps >= self.cfg.settle_latch_frames:
                    if planner is not None:
                        planner.error = planner.error or "box_released_off_target"
                    self.trigger_safe_stand()

            # Incorporate the result before deciding whether the next period is due.
            if planner is not None and not self.is_latched:
                external_async_plan_ready = planner.poll(self.step_count, self.act_buf_len)
                if planner.error:
                    self.trigger_safe_stand()

            # Deliver external async thread result if ready
            if external_async_plan_ready is not None and not self.is_latched:
                trig_s, pred_ext = external_async_plan_ready
                self.install_new_generator_plan(pred_ext, trigger_step=trig_s, arrival_step=self.step_count)

            # Deliver simulated Stage-0 async Generator result if its latency `Δk` elapsed
            if self._pending_async_plan is not None and not self.is_latched:
                trig_s, ready_s, pred_sim = self._pending_async_plan
                if self.step_count >= ready_s:
                    self._pending_async_plan = None
                    self.install_new_generator_plan(pred_sim, trigger_step=trig_s, arrival_step=self.step_count)

            if self.is_latched:
                dt_latch = float(self.step_count - self.latch_step)
                ramp = max(0.0, 1.0 - dt_latch / 12.0)
                u_pos = min(1.0, max(0.0, dt_latch / float(max(1, self.cfg.latch_posture_ramp_steps))))
                s_pos = 0.5 * (1.0 - math.cos(math.pi * u_pos))
                q_pol_hold = (1.0 - s_pos) * self.latched_q_pol + s_pos * self.latched_target_q_pol
                q_bfs_hold = (1.0 - s_pos) * self.latched_q_bfs + s_pos * self.latched_target_q_bfs
                tail_cmd = self.latched_start_cmd_bfs[29:].copy() * ramp
                tail_cmd[6] = 0.0
                self.current_cmd_36_pol = np.concatenate([q_pol_hold, tail_cmd], axis=0).astype(np.float32)
                self.current_cmd_36_bfs = np.concatenate([q_bfs_hold, tail_cmd], axis=0).astype(np.float32)
            else:
                # 1. Task-completion steady-state latch (works with both sim mocap & onboard leg-FK heights)
                if has_box_metrics and self.cfg.enable_settle_latch and self.cfg.task_name == "CarryBox":
                    contact_val = float(executed_cmd_bfs[35])
                    proj_grav_z = float(next_obs.project_gravity[2])
                    effective_lift = self.max_obj_z > (self.cfg.rest_obj_z + 0.15)
                    cond_box = (
                        self.has_lifted_box
                        and effective_lift
                        and (next_obs.obj_z_m < self.cfg.rest_obj_z + 0.04)
                        and (next_obs.obj_speed_mps < self.cfg.settle_latch_speed_thresh_mps)
                        and (next_obs.goal_dist_xy_m < self.cfg.settle_latch_xy_thresh)
                    )
                    cond_rel = contact_val < 0.25
                    cond_rob = (
                        (next_obs.pelvis_z_m >= self.cfg.settle_latch_pelvis_z_min)
                        and (proj_grav_z <= -0.90)
                        and (next_obs.max_ankle_z_m <= self.cfg.settle_latch_ankle_z_max)
                    )
                    if cond_box and cond_rel and cond_rob:
                        self.settle_counter += 1
                    elif cond_box:
                        self.settle_counter = max(0, self.settle_counter - 1)
                    else:
                        self.settle_counter = 0

                    if cond_box and cond_rel and cond_rob and self.settle_counter >= self.cfg.settle_latch_frames:
                        self.is_latched = True
                        self.latch_step = self.step_count
                        self.latched_goal_dist_xy = float(next_obs.goal_dist_xy_m)
                        self.latched_q_pol = self.prev_exec_cmd_36_pol[:29].copy()
                        self.latched_q_bfs = executed_cmd_bfs[:29].copy()
                        self.latched_target_q_pol = self.default_q_pol.astype(np.float32)
                        self.latched_target_q_bfs = self.default_q_pol[self.pol_to_bfs].astype(np.float32)
                        self.latched_start_cmd_bfs = executed_cmd_bfs.copy()

                # 2. Pre-pickup 60-step deadlock escape
                escaped = False
                if (
                    has_box_metrics
                    and (not self.is_latched)
                    and self.cfg.enable_deadlock_escape
                    and (not self.has_lifted_box)
                    and (next_obs.goal_dist_xy_m > 0.20)
                ):
                    cmd_v_xy = float(np.linalg.norm(executed_cmd_bfs[29:31]))
                    cmd_w = float(np.linalg.norm(executed_cmd_bfs[32:35]))
                    qvel_norm = float(np.linalg.norm(next_obs.qd_pol))
                    if cmd_v_xy < 0.08 and cmd_w < 0.10 and qvel_norm < 0.35:
                        self.deadlock_counter += 1
                    else:
                        self.deadlock_counter = 0
                    if self.deadlock_counter >= 60 and planner is not None:
                        # Never make a blocking inference or restart an old trajectory on hardware.
                        planner.error = "pre_pickup_deadlock"
                        self.trigger_safe_stand()
                    if self.deadlock_counter >= 60 and planner is None:
                        self.deadlock_counter = 0
                        self.deadlock_escapes += 1
                        self.active_seed = int(self.active_seed or 0) + 1009 * self.deadlock_escapes + self.step_count
                        guide_cmd = self.build_walk_guide_cmd_bfs(next_obs.q_pol, next_obs.gen_obj_pos_b)
                        esc_tail = (
                            np.repeat(
                                self.build_stand_cmd_bfs(next_obs.q_pol).reshape(1, 1, 36),
                                int(self.cfg.start_blend_steps),
                                axis=1,
                            )
                            if self.cfg.start_blend_steps > 0
                            else None
                        )
                        self._init_cmd_exec_hist(guide_cmd)
                        self._fill_gen_obs_buffer(next_obs)
                        self._pending_async_plan = None
                        pred_esc = self.generator_infer_fn(
                            {k: v.copy() for k, v in self.gen_obs_buffer.items()},
                            self.active_seed,
                        )
                        self.install_new_generator_plan(
                            pred_esc,
                            trigger_step=self.step_count,
                            arrival_step=self.step_count,
                            old_tail_override_bfs=esc_tail,
                        )
                        self.current_cmd_36_pol = self.gen_cmd_buffer_pol[0, 0].copy()
                        self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[0, 0].copy()
                        escaped = True

                # 3. Normal 2.5Hz (20-step) periodic replanning (sync or simulated-async)
                if self.is_latched:
                    tail_cmd = self.latched_start_cmd_bfs[29:].copy()
                    tail_cmd[6] = 0.0
                    self.current_cmd_36_pol = np.concatenate([self.latched_q_pol, tail_cmd], axis=0).astype(np.float32)
                    self.current_cmd_36_bfs = np.concatenate([self.latched_q_bfs, tail_cmd], axis=0).astype(np.float32)
                elif not escaped:
                    if planner is not None:
                        if planner.pending is None and self.step_count - self.gen_plan_step >= self.gen_interval:
                            if self.cfg.rtc_mode != "off" and self.gen_cmd_buffer_bfs is not None and self.gen_cmd_buffer_bfs.shape[1] > 1:
                                self.rtc_prev_chunk_bfs = self.gen_cmd_buffer_bfs.copy()
                                self.rtc_exec_advance_steps = max(0, int(self.step_count - self.gen_plan_step))
                            else:
                                self.rtc_prev_chunk_bfs = None
                                self.rtc_exec_advance_steps = 0
                            rtc_kwargs = None
                            if self.cfg.rtc_mode != "off" and self.rtc_prev_chunk_bfs is not None:
                                rtc_kwargs = {
                                    "prev_chunk_50hz": self.rtc_prev_chunk_bfs.copy(),
                                    "exec_advance_50hz": int(self.rtc_exec_advance_steps),
                                    "rtc_mode": self.cfg.rtc_mode,
                                    "rtc_delay_50hz": int(self.effective_rtc_delay_50hz),
                                    "rtc_overlap_steps": int(self.cfg.rtc_overlap_steps),
                                }
                            planner.request(self.step_count, self.gen_obs_buffer, None, rtc_kwargs=rtc_kwargs)
                    elif (
                        self._pending_async_plan is None
                        and (self.step_count - self.gen_plan_step) >= self.gen_interval
                    ):
                        snap_obs = {k: v.copy() for k, v in self.gen_obs_buffer.items()}
                        if self.cfg.rtc_mode != "off" and self.gen_cmd_buffer_bfs is not None and self.gen_cmd_buffer_bfs.shape[1] > 1:
                            self.rtc_prev_chunk_bfs = self.gen_cmd_buffer_bfs.copy()
                            self.rtc_exec_advance_steps = max(0, int(self.step_count - self.gen_plan_step))
                        else:
                            self.rtc_prev_chunk_bfs = None
                            self.rtc_exec_advance_steps = 0
                        pred_new = self.generator_infer_fn(snap_obs, None)
                        self.rtc_prev_chunk_bfs = None
                        async_d = max(0, int(self.cfg.simulated_gen_async_delay_steps))
                        if async_d == 0:
                            self.install_new_generator_plan(
                                pred_new,
                                trigger_step=self.step_count,
                                arrival_step=self.step_count,
                            )
                        else:
                            self._pending_async_plan = (self.step_count, self.step_count + async_d, pred_new)

                    cmd_idx = min(
                        max(0, int(self.step_count - self.gen_plan_step)),
                        self.gen_cmd_buffer_pol.shape[1] - 1,
                    )
                    self.current_cmd_36_pol = self.gen_cmd_buffer_pol[0, cmd_idx].copy()
                    self.current_cmd_36_bfs = self.gen_cmd_buffer_bfs[0, cmd_idx].copy()

        q_t_pol = self.default_q_pol + self.action_scale_pol * np.asarray(raw_action_pol, dtype=np.float64)
        return RuntimeStepOutput(
            q_target_pol=q_t_pol,
            q_target_sdk=q_t_pol[self.pol_to_sdk],
            raw_action_pol=np.asarray(raw_action_pol, dtype=np.float64),
            exec_action_pol=np.asarray(raw_action_pol, dtype=np.float64),
            current_cmd_36_pol=self.current_cmd_36_pol.copy(),
            current_cmd_36_bfs=self.current_cmd_36_bfs.copy(),
            contact_intent=float(self.current_cmd_36_pol[35]),
            cmd_jump_rad=0.0,
            is_block_boundary=False,
            is_latched=self.is_latched,
            is_safe_standing=self.is_safe_standing,
            has_lifted_box=self.has_lifted_box,
            deadlock_escapes=self.deadlock_escapes,
        )

    def step(
        self,
        obs: RuntimeObservation,
        *,
        override_cmd_bfs: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
        """Convenience pre-actuation step: returns `(q_target_pol, q_target_sdk, raw_action_pol, is_boundary, cmd_jump)`."""
        if override_cmd_bfs is not None:
            c_bfs = np.asarray(override_cmd_bfs, dtype=np.float32).reshape(36)
            self.current_cmd_36_bfs = c_bfs.copy()
            self.current_cmd_36_pol = np.concatenate([c_bfs[:29][self.bfs_to_pol], c_bfs[29:]], axis=0)
        q_target_pol, raw_act, _, is_boundary, cmd_jump = self.compute_action(obs)
        return q_target_pol, q_target_pol[self.pol_to_sdk], raw_act, is_boundary, cmd_jump
