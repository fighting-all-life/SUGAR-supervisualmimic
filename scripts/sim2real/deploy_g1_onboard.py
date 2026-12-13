"""ROS-Free 50Hz Onboard Deployment Controller for Unitree `G1_edu_u2` (`v6.0-carrybox-sim2real`).

Implements the hardened onboard architecture of `docs/G1_ONBOARD_VISION_LIDAR_PLAN.md` (v2.0)
and `docs/SIM2REAL_READINESS_AUDIT_AND_FIX_PLAN.md` (Step 1 fixes B1, B3, B4, B5, B6):
- **Zero ROS coupling in the 50Hz control process**: talks directly to `unitree_sdk2py` (`LowState`/`LowCmd`),
  echoes `LowState.mode_machine` into `LowCmd.mode_machine`, runs a dedicated 250Hz `LowCmd` transmitter thread
  with a 50ms main-loop stall watchdog, and enforces a 0.5s (`125` frames) `kp=0` pure-damping hold on fault or `Ctrl+C`.
- **Single source of truth configuration**: loads `sim2real/configs/g1edu_u2_v6_onboard.yaml` via `--config`,
  with explicit CLI flags acting only as overrides.
- **Background asynchronous perception (never blocks 50Hz loop)**: `RealSenseDepthThread` captures 30Hz native
  `424x240` (`87°x58°`) depth and executes vectorized `DepthBoxEstimator.detect()` in the background thread.
- **Strict 4-phase lifecycle state machine**:
  1. `PREFLIGHT_WAIT` : Connect `LowState`, verify camera, wait for first `FAST-LIO2` UDP packet (3.0s timeout in Level 4)
                        and calibrate level ground world `W` from measured `pelvis IMU + waist/leg FK` BEFORE releasing `MotionSwitcher`.
  2. `STARTUP_RAMP`   : `2.5s` cosine soft-startup interpolation to `default_joint_pos` while `PolicyRuntime` stays strictly FROZEN.
  3. `ACTIVE`         : At the exact end of `STARTUP_RAMP`, lock real D435i box pose (refusing autonomous walk into `Tracker`
                        safe stand if no box is seen), synchronize target C4 heading, asynchronously pre-plan block 0,
                        then run 50Hz `Tracker` + 2.5Hz async `Generator` + 0.5s LIO heartbeat watchdog.
  4. `DAMPING_HOLD`   : Force 0.5s continuous `kp=0` pure damping before closing DDS channels.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any

import numpy as np
import yaml

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2real.depth_box_perception import (  # noqa: E402
    BoxDetectionResult,
    DepthBoxEstimator,
    DepthIntrinsics,
    Mid360WorldMapper,
    calibrate_d435_from_ground_plane,
)
from scripts.sim2real.fastlio_udp_bridge import unpack_lio_udp_packet  # noqa: E402
from scripts.sim2real.generator_numpy_runtime import (  # noqa: E402
    NumpyDDIMGeneratorRuntime,
    TensorRT85EngineWrapper,
    load_onnxruntime_tracker_fn,
)
from scripts.sim2real.kinematics_np import (  # noqa: E402
    G1_29DOF_SDK_JOINT_NAMES,
    G1NumpyKinematics,
    OnboardKinematicsState,
    build_d435_optical_to_torso,
    build_joint_permutation,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
)
from scripts.sim2real.policy_runtime import (  # noqa: E402
    PolicyRuntime,
    RuntimeConfig,
    RuntimeObservation,
)
from scripts.sim2real.pose_fusion_fsm import (  # noqa: E402
    BoxPoseFusionFSM,
    canonicalize_c4_quat_continuity,
)
from scripts.sim2real.safety_guard import SafetyConfig, SafetyGuard  # noqa: E402


DEFAULT_CONFIG_YAML = _FUSION_ROOT / "sim2real" / "configs" / "g1edu_u2_v6_onboard.yaml"


def load_onboard_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load `g1edu_u2_v6_onboard.yaml` as the single source of truth for onboard deployment."""
    p = Path(config_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Onboard YAML config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root (expected mapping) in: {p}")
    return data


def compute_gravity_in_wlio(
    proj_grav_pelvis: np.ndarray,
    kin_st: OnboardKinematicsState,
    lio_mapper: Mid360WorldMapper,
    T_wlio_mid_init: np.ndarray,
) -> np.ndarray:
    """Transform measured gravity `(proj_grav * 9.81)` from `pelvis` -> `torso` -> `mid_raw` -> `W_lio`."""
    g_pelvis = np.asarray(proj_grav_pelvis, dtype=np.float64).reshape(3) * 9.81
    g_torso = kin_st.torso_rot_pelvis.T @ g_pelvis
    g_mid_raw = lio_mapper.T_mid_raw_torso[:3, :3] @ g_torso
    return np.asarray(T_wlio_mid_init, dtype=np.float64)[:3, :3] @ g_mid_raw


def synchronize_target_quat_c4(
    raw_target_quat_w: np.ndarray,
    T_W_torso_init: np.ndarray,
    canon_box_quat_b_init: np.ndarray,
) -> np.ndarray:
    """Align world `target_quat_w` into the exact same C4 Z-symmetry branch as the canonicalized initial box pose."""
    R_w_box_canon = np.asarray(T_W_torso_init, dtype=np.float64)[:3, :3] @ quat_to_rotmat_np(canon_box_quat_b_init)
    box_quat_w_canon = rotmat_to_quat_np(R_w_box_canon)
    return canonicalize_c4_quat_continuity(np.asarray(raw_target_quat_w, dtype=np.float64), box_quat_w_canon)


def wait_for_initial_lio_packet(lio_sock: socket.socket, timeout_sec: float = 3.0) -> tuple[float, np.ndarray]:
    """Block during `PREFLIGHT_WAIT` until the first valid `FAST-LIO2` UDP pose packet arrives."""
    deadline = time.monotonic() + max(0.02, float(timeout_sec))
    latest: tuple[float, np.ndarray] | None = None
    while time.monotonic() < deadline:
        while True:
            try:
                pkt, _ = lio_sock.recvfrom(256)
                unpacked = unpack_lio_udp_packet(pkt)
                if unpacked is not None:
                    latest = unpacked
            except (BlockingIOError, OSError):
                break
        if latest is not None:
            return latest
        time.sleep(0.01)
    raise TimeoutError(
        f"PREFLIGHT BLOCK: No `FAST-LIO2` UDP packet received within {timeout_sec:.1f}s! "
        "Launch `FAST-LIO2` + `fastlio_udp_bridge.py` (with `ROS_DOMAIN_ID=42`) before starting Level 4."
    )


# -----------------------------------------------------------------------------
# Asynchronous D435i Native Depth + Pure-Depth 3D Box Perception Thread (30Hz)
# -----------------------------------------------------------------------------

class RealSenseDepthThread:
    """Non-blocking 30Hz native depth capture AND background `DepthBoxEstimator.detect()` worker."""

    def __init__(
        self,
        width: int = 424,
        height: int = 240,
        fps: int = 30,
        fovy_deg: float = 58.0,
        box_estimator: DepthBoxEstimator | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.intr = DepthIntrinsics.from_fovy(self.width, self.height, fovy_deg=float(fovy_deg))
        self.lens_offset_in_link = (0.0, 0.0, 0.0)
        self.box_estimator = box_estimator
        self._lock = threading.Lock()
        self._latest_kin: OnboardKinematicsState | None = None
        self._latest_prev_pos_b: np.ndarray | None = None
        self._latest_depth_m: np.ndarray | None = None
        self._latest_det: BoxDetectionResult | None = None
        self._latest_det_ms: float = 0.0
        self._latest_seq: int = 0
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def update_kinematics(
        self,
        kin: OnboardKinematicsState,
        prev_obj_pos_b: np.ndarray | None = None,
    ) -> None:
        """Atomically publish the latest 50Hz kinematic snapshot to the background 30Hz perception worker."""
        prev_copy = None if prev_obj_pos_b is None else np.asarray(prev_obj_pos_b, dtype=np.float64).copy()
        with self._lock:
            self._latest_kin = kin
            self._latest_prev_pos_b = prev_copy

    def process_frame_once(self, dep_m: np.ndarray) -> BoxDetectionResult | None:
        """Run background `DepthBoxEstimator.detect()` on `dep_m` and atomically publish result."""
        with self._lock:
            kin_snap = self._latest_kin
            prev_pos_snap = self._latest_prev_pos_b

        det: BoxDetectionResult | None = None
        det_ms = 0.0
        if self.box_estimator is not None and kin_snap is not None:
            t0 = time.perf_counter()
            det = self.box_estimator.detect(dep_m, self.intr, kin_snap, prev_obj_pos_b=prev_pos_snap)
            det_ms = (time.perf_counter() - t0) * 1000.0

        with self._lock:
            self._latest_depth_m = dep_m
            self._latest_det = det
            self._latest_det_ms = det_ms
            self._latest_seq += 1
        return det

    def start(self) -> None:
        import pyrealsense2 as rs  # type: ignore

        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        prof = pipe.start(cfg)
        d_sensor = prof.get_device().first_depth_sensor()
        depth_scale = float(d_sensor.get_depth_scale())

        d_stream = prof.get_stream(rs.stream.depth).as_video_stream_profile()
        rs_intr = d_stream.get_intrinsics()
        self.intr = DepthIntrinsics(
            width=int(rs_intr.width),
            height=int(rs_intr.height),
            fx=float(rs_intr.fx),
            fy=float(rs_intr.fy),
            cx=float(rs_intr.ppx),
            cy=float(rs_intr.ppy),
        )

        def _loop() -> None:
            try:
                while not self._stop_evt.is_set():
                    frames = pipe.wait_for_frames(timeout_ms=200)
                    d_frame = frames.get_depth_frame()
                    if not d_frame:
                        continue
                    dep_m = np.asanyarray(d_frame.get_data()).astype(np.float32) * depth_scale
                    self.process_frame_once(dep_m)
            finally:
                pipe.stop()

        self._thread = threading.Thread(target=_loop, name="d435_box_perception", daemon=True)
        self._thread.start()

    def read_latest(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            return self._latest_seq, (None if self._latest_depth_m is None else self._latest_depth_m.copy())

    def read_latest_detection(self) -> tuple[int, BoxDetectionResult | None, float]:
        """Non-blocking `< 0.01 ms` read of latest background `BoxDetectionResult` for the 50Hz control loop."""
        with self._lock:
            return self._latest_seq, self._latest_det, self._latest_det_ms

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


RealSenseBoxPerceptionThread = RealSenseDepthThread


# -----------------------------------------------------------------------------
# Unitree SDK2 29-DoF Bridge (250Hz TX Watchdog + `mode_machine` + 0.5s Damping)
# -----------------------------------------------------------------------------

class UnitreeG1LowLevelBridge:
    """ROS-free `unitree_sdk2py` wrapper with `mode_machine` echo, 250Hz TX watchdog & guaranteed damping exit."""

    def __init__(
        self,
        network_interface: str = "eth0",
        dry_run: bool = False,
        default_q_sdk: np.ndarray | None = None,
        kd_nominal_sdk: np.ndarray | None = None,
        damping_kd_scale: float = 1.25,
        tx_hz: float = 250.0,
        cmd_watchdog_timeout_sec: float = 0.050,
    ) -> None:
        self.network_interface = network_interface
        self.dry_run = bool(dry_run)
        self.tx_hz = max(50.0, float(tx_hz))
        self.cmd_watchdog_timeout_sec = max(0.015, float(cmd_watchdog_timeout_sec))
        self._damping_kd_scale = float(damping_kd_scale)

        self._lock = threading.Lock()
        self._tx_hw_lock = threading.Lock()
        self._q_sdk = (
            np.zeros(29, dtype=np.float64)
            if default_q_sdk is None
            else np.asarray(default_q_sdk, dtype=np.float64).reshape(29).copy()
        )
        self._qd_sdk = np.zeros(29, dtype=np.float64)
        self._quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._gyro = np.zeros(3, dtype=np.float64)
        self._mode_machine: int = 5 if self.dry_run else 0
        self._last_rx_sec = time.monotonic()

        self._kd_nominal_sdk = (
            np.full(29, 2.0, dtype=np.float64)
            if kd_nominal_sdk is None
            else np.asarray(kd_nominal_sdk, dtype=np.float64).reshape(29).copy()
        )
        self._cmd_q = self._q_sdk.copy()
        self._cmd_kp = np.zeros(29, dtype=np.float64)
        self._cmd_kd = self._kd_nominal_sdk.copy()
        self._last_cmd_refresh_sec: float = 0.0
        self._lowstate_connected = False
        self._lowcmd_active = False
        self._cmd_armed = False
        self._damping_latched = False
        self._watchdog_tripped = False

        self.tx_packet_count: int = 0
        self.damping_packet_count: int = 0
        self.last_tx_mode_machine: int = 0
        self.last_tx_kp_sdk: np.ndarray = np.zeros(29, dtype=np.float64)

        self._sub: Any = None
        self._sdk_pub: Any = None
        self._sdk_cmd: Any = None
        self._crc_fn: Any = None
        self._tx_stop_evt = threading.Event()
        self._tx_thread: threading.Thread | None = None

    def connect_lowstate(self) -> None:
        """Subscribe to `rt/lowstate` without touching `MotionSwitcher` or publishing `rt/lowcmd`."""
        if self._lowstate_connected:
            return
        if self.dry_run:
            with self._lock:
                self._last_rx_sec = time.monotonic()
                self._lowstate_connected = True
            return

        from scripts.sim2real.kinematics_np import quat_normalize_np
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber  # type: ignore
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_  # type: ignore

        ChannelFactoryInitialize(0, self.network_interface)

        def _on_state(msg: Any) -> None:
            now = time.monotonic()
            q = np.array([float(msg.motor_state[i].q) for i in range(29)], dtype=np.float64)
            qd = np.array([float(msg.motor_state[i].dq) for i in range(29)], dtype=np.float64)
            iq = msg.imu_state.quaternion
            ig = msg.imu_state.gyroscope
            quat = quat_normalize_np(
                np.array([float(iq[0]), float(iq[1]), float(iq[2]), float(iq[3])], dtype=np.float64)
            )
            gyro = np.array([float(ig[0]), float(ig[1]), float(ig[2])], dtype=np.float64)
            mode_m = int(getattr(msg, "mode_machine", 0))
            with self._lock:
                self._q_sdk = q
                self._qd_sdk = qd
                self._quat_wxyz = quat
                self._gyro = gyro
                self._mode_machine = mode_m
                self._last_rx_sec = now

        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(_on_state, 10)
        t_wait = time.monotonic()
        while time.monotonic() - t_wait < 2.0:
            with self._lock:
                if self._last_rx_sec > t_wait:
                    self._lowstate_connected = True
                    return
            time.sleep(0.01)
        raise TimeoutError(f"No `rt/lowstate` received on '{self.network_interface}' within 2.0 s.")

    def activate_lowcmd(self, release_motion_switcher: bool = False) -> None:
        """Verify/release `MotionSwitcher`, initialize `rt/lowcmd` publisher, and launch 250Hz TX watchdog thread."""
        if self._lowcmd_active:
            return
        if not self._lowstate_connected:
            self.connect_lowstate()

        if not self.dry_run:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient  # type: ignore
            from unitree_sdk2py.core.channel import ChannelPublisher  # type: ignore
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_  # type: ignore
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_  # type: ignore
            from unitree_sdk2py.utils.crc import CRC  # type: ignore

            msc = MotionSwitcherClient()
            msc.SetTimeout(3.0)
            msc.Init()
            _, data = msc.CheckMode()
            active_mode = data.get("name", "") if isinstance(data, dict) else ""
            if active_mode:
                if not release_motion_switcher:
                    raise RuntimeError(
                        f"SAFETY BLOCK: Unitree native motion service '{active_mode}' is still active! "
                        "Switch G1 into Debug Mode via app/remote OR pass `--release_motion_switcher` under gantry protection."
                    )
                msc.ReleaseMode()
                for _ in range(10):
                    time.sleep(0.02)
                    _, chk = msc.CheckMode()
                    if not (isinstance(chk, dict) and chk.get("name", "")):
                        break

            self._crc_fn = CRC().Crc
            self._sdk_cmd = unitree_hg_msg_dds__LowCmd_()
            self._sdk_cmd.mode_pr = 0
            self._sdk_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
            self._sdk_pub.Init()

        self._lowcmd_active = True
        self._tx_stop_evt.clear()
        tx_dt = 1.0 / self.tx_hz

        def _tx_loop() -> None:
            while not self._tx_stop_evt.is_set():
                t0 = time.monotonic()
                self._write_lowcmd_once()
                rem = tx_dt - (time.monotonic() - t0)
                if rem > 0.0:
                    self._tx_stop_evt.wait(rem)

        self._tx_thread = threading.Thread(target=_tx_loop, name="g1_lowcmd_250hz_tx", daemon=True)
        self._tx_thread.start()

    def start(self, release_motion_switcher: bool = False, read_only: bool = False) -> None:
        self.connect_lowstate()
        if not read_only:
            self.activate_lowcmd(release_motion_switcher=release_motion_switcher)

    def _write_lowcmd_once(self) -> None:
        with self._tx_hw_lock:
            with self._lock:
                if not self._cmd_armed:
                    return
                now = time.monotonic()
                is_stale = (now - self._last_cmd_refresh_sec) > self.cmd_watchdog_timeout_sec
                if self._damping_latched or is_stale:
                    if is_stale and not self._damping_latched:
                        self._watchdog_tripped = True
                    q_out = self._q_sdk.copy()
                    kp_out = np.zeros(29, dtype=np.float64)
                    kd_out = self._kd_nominal_sdk * self._damping_kd_scale
                    is_damping_pkt = True
                else:
                    q_out = self._cmd_q.copy()
                    kp_out = self._cmd_kp.copy()
                    kd_out = self._cmd_kd.copy()
                    is_damping_pkt = bool(np.all(kp_out == 0.0))

                mode_machine = int(self._mode_machine)
                if self.dry_run:
                    if is_damping_pkt:
                        self._qd_sdk = self._qd_sdk * 0.85
                    else:
                        alpha = min(0.35, 10.0 / self.tx_hz)
                        self._qd_sdk = (q_out - self._q_sdk) * 10.0
                        self._q_sdk = self._q_sdk + alpha * (q_out - self._q_sdk)

                self.tx_packet_count += 1
                if is_damping_pkt:
                    self.damping_packet_count += 1
                self.last_tx_mode_machine = mode_machine
                self.last_tx_kp_sdk = kp_out.copy()

            if self.dry_run or self._sdk_pub is None:
                return

            cmd = self._sdk_cmd
            cmd.mode_machine = mode_machine
            cmd.mode_pr = 0
            for i in range(29):
                m = cmd.motor_cmd[i]
                m.mode = 1
                m.q = float(q_out[i])
                m.dq = 0.0
                m.kp = float(kp_out[i])
                m.kd = float(kd_out[i])
                m.tau = 0.0
            cmd.crc = self._crc_fn(cmd)
            self._sdk_pub.Write(cmd)

    def read_state(self) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            if self.dry_run:
                self._last_rx_sec = time.monotonic()
            return (
                self._last_rx_sec,
                self._q_sdk.copy(),
                self._qd_sdk.copy(),
                self._quat_wxyz.copy(),
                self._gyro.copy(),
            )

    @property
    def mode_machine(self) -> int:
        with self._lock:
            return int(self._mode_machine)

    def send_command(self, q_sdk: np.ndarray, kp_sdk: np.ndarray, kd_sdk: np.ndarray) -> None:
        with self._lock:
            self._cmd_q = np.asarray(q_sdk, dtype=np.float64).reshape(29).copy()
            self._cmd_kp = np.asarray(kp_sdk, dtype=np.float64).reshape(29).copy()
            self._cmd_kd = np.asarray(kd_sdk, dtype=np.float64).reshape(29).copy()
            self._last_cmd_refresh_sec = time.monotonic()
            self._cmd_armed = True
        # Immediately transmit on the 50Hz control edge (zero 0-4ms queuing jitter), while 250Hz thread keeps feeding!
        self._write_lowcmd_once()

    def enter_damping_and_hold(self, duration_sec: float = 0.5) -> int:
        """Stop normal TX and deterministically transmit `kp=0` pure damping for `duration_sec` (`125` frames @ 250Hz)."""
        self._tx_stop_evt.set()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=0.5)
            self._tx_thread = None

        if not self._lowcmd_active:
            return 0

        with self._lock:
            self._damping_latched = True
            self._cmd_armed = True

        n_frames = max(1, int(round(max(0.0, float(duration_sec)) * self.tx_hz)))
        tx_dt = 1.0 / self.tx_hz
        start_damping_cnt = self.damping_packet_count
        for idx in range(n_frames):
            self._write_lowcmd_once()
            if idx + 1 < n_frames and duration_sec > 0.0:
                time.sleep(tx_dt)
        return self.damping_packet_count - start_damping_cnt

    def stop(self) -> None:
        self._tx_stop_evt.set()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=0.5)
            self._tx_thread = None


# -----------------------------------------------------------------------------
# Model Loader Supporting Exported ONNX/TRT8.5 Bundle OR Local PyTorch Fallback
# -----------------------------------------------------------------------------

def _load_onnxruntime_generator_fns(enc_onnx: Path, den_onnx: Path):
    import onnxruntime as ort  # type: ignore

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    enc_sess = ort.InferenceSession(str(enc_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    den_sess = ort.InferenceSession(str(den_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    def _encode(nobs_flat: np.ndarray) -> np.ndarray:
        return enc_sess.run(["cond"], {"nobs_flat": np.asarray(nobs_flat, dtype=np.float32)})[0]

    def _denoise(sample: np.ndarray, timestep: np.ndarray, cond: np.ndarray) -> np.ndarray:
        return den_sess.run(
            ["eps_pred"],
            {
                "sample": np.asarray(sample, dtype=np.float32),
                "timestep": np.asarray(timestep, dtype=np.int64),
                "cond": np.asarray(cond, dtype=np.float32),
            },
        )[0]

    return _encode, _denoise


def build_inference_backends(
    export_dir: Path,
    tracker_ckpt: str | None,
    generator_ckpt: str | None,
    enable_generator: bool,
    soft_limit_factor: float = 0.90,
):
    meta_path = export_dir / "tracker_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    elif tracker_ckpt is not None:
        from scripts.sim2sim.policy_runner import load_tracker_checkpoint
        from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params

        b = load_tracker_checkpoint(tracker_ckpt, device="cpu")
        ap = build_g1_actuator_params(b.joint_names, soft_limit_factor=float(soft_limit_factor), device="cpu")
        meta = {
            "joint_names": b.joint_names,
            "default_joint_pos": b.default_joint_pos.tolist(),
            "action_scale": b.action_scale.tolist(),
            "kp": b.stiffness.tolist(),
            "kd": b.damping.tolist(),
            "effort_limit": b.effort_limit.tolist(),
            "soft_lower": ap.soft_lower.tolist(),
            "soft_upper": ap.soft_upper.tolist(),
        }
    else:
        raise FileNotFoundError(f"Missing `{meta_path}` and no `--tracker_ckpt` specified.")

    trk_onnx = export_dir / "tracker_510d.onnx"
    trk_jit = export_dir / "tracker_510d.jit.pt"
    if trk_onnx.is_file():
        try:
            tracker_fn = load_onnxruntime_tracker_fn(trk_onnx, num_threads=2)
        except ImportError:
            tracker_fn = None
    else:
        tracker_fn = None

    if tracker_fn is None and trk_jit.is_file() and tracker_ckpt is None:
        import torch

        jit_trk = torch.jit.load(str(trk_jit), map_location="cpu").eval()
        tracker_fn = lambda obs_510: jit_trk(torch.as_tensor(obs_510, dtype=torch.float32).view(1, -1)).detach().cpu().numpy()[0]

    if tracker_fn is None:
        import torch
        from scripts.sim2sim.policy_runner import load_tracker_checkpoint

        ckpt_src = tracker_ckpt or meta.get("ckpt_source")
        trk_b = load_tracker_checkpoint(ckpt_src, device="cpu")
        tracker_fn = lambda obs_510: trk_b.policy.act_inference(torch.from_numpy(obs_510)).detach().cpu().numpy()[0]

    gen_fn = None
    supports_stand = False
    if enable_generator:
        norm_npz = export_dir / "generator_norm_cfg.npz"
        enc_eng = export_dir / "generator_obs_encoder_fp16.engine"
        den_eng = export_dir / "generator_denoiser_step_fp16.engine"
        enc_onnx = export_dir / "generator_obs_encoder.onnx"
        den_onnx = export_dir / "generator_denoiser_step.onnx"
        enc_jit = export_dir / "generator_obs_encoder.jit.pt"
        den_jit = export_dir / "generator_denoiser_step.jit.pt"
        if norm_npz.is_file() and enc_eng.is_file() and den_eng.is_file():
            trt_enc = TensorRT85EngineWrapper(enc_eng)
            trt_den = TensorRT85EngineWrapper(den_eng)
            np_gen = NumpyDDIMGeneratorRuntime(
                norm_npz,
                encode_fn=lambda x: trt_enc.run({"nobs_flat": x})["cond"],
                denoise_step_fn=lambda s, t, c: trt_den.run({"sample": s, "timestep": t, "cond": c})["eps_pred"],
            )
            supports_stand = np_gen.supports_stand_start
            gen_fn = lambda buf, sd: np_gen.predict(buf, seed=sd)
        elif norm_npz.is_file() and enc_onnx.is_file() and den_onnx.is_file():
            try:
                ort_enc, ort_den = _load_onnxruntime_generator_fns(enc_onnx, den_onnx)
                np_gen = NumpyDDIMGeneratorRuntime(norm_npz, encode_fn=ort_enc, denoise_step_fn=ort_den)
                supports_stand = np_gen.supports_stand_start
                gen_fn = lambda buf, sd: np_gen.predict(buf, seed=sd)
            except ImportError:
                gen_fn = None

        if gen_fn is None and norm_npz.is_file() and enc_jit.is_file() and den_jit.is_file() and generator_ckpt is None:
            import torch

            jit_enc = torch.jit.load(str(enc_jit), map_location="cpu").eval()
            jit_den = torch.jit.load(str(den_jit), map_location="cpu").eval()
            np_gen = NumpyDDIMGeneratorRuntime(
                norm_npz,
                encode_fn=lambda x: jit_enc(torch.as_tensor(x, dtype=torch.float32)).detach().cpu().numpy(),
                denoise_step_fn=lambda s, t, c: jit_den(
                    torch.as_tensor(s, dtype=torch.float32),
                    torch.as_tensor(t, dtype=torch.long),
                    torch.as_tensor(c, dtype=torch.float32),
                ).detach().cpu().numpy(),
            )
            supports_stand = np_gen.supports_stand_start
            gen_fn = lambda buf, sd: np_gen.predict(buf, seed=sd)

        if gen_fn is None:
            if generator_ckpt is not None:
                import torch
                from sugar_il.wrapper.sugar_il_wrapper import GeneratorObs, GeneratorWrapper

                gw = GeneratorWrapper.load(generator_ckpt, device="cpu")
                supports_stand = bool(getattr(gw.cfg, "supports_stand_start", False))

                def _pt_gen(buf: dict[str, np.ndarray], sd: int | None) -> np.ndarray:
                    if sd is not None:
                        torch.manual_seed(int(sd))
                    g_obs = GeneratorObs(**{k: torch.from_numpy(v) for k, v in buf.items()})
                    return gw.predict(g_obs).detach().cpu().numpy()

                gen_fn = _pt_gen
            else:
                raise FileNotFoundError(
                    "Autonomous Level 4 requires TRT 8.5 `.engine` (or `.onnx` + onnxruntime) in `--export_dir` or `--generator_ckpt`."
                )

    # Mandatory cold-start warmup BEFORE `PREFLIGHT_WAIT` / motor activation so first real-time step has zero JIT/ORT/TRT spike!
    dummy_510 = np.zeros((1, 510), dtype=np.float32)
    for _ in range(2):
        tracker_fn(dummy_510)
    if gen_fn is not None:
        dummy_gen_buf = {
            "obj_pos_b": np.zeros((1, 1, 3), dtype=np.float32),
            "obj_ori_b": np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
            "joint_pos": np.zeros((1, 1, 29), dtype=np.float32),
            "project_gravity": np.array([[[0.0, 0.0, -1.0]]], dtype=np.float32),
            "target_obj_pos_b": np.zeros((1, 1, 3), dtype=np.float32),
            "target_obj_ori_b": np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
            "last_command": np.zeros((1, 1, 36), dtype=np.float32),
        }
        for _ in range(2):
            gen_fn(dummy_gen_buf, 0)

    return meta, tracker_fn, gen_fn, supports_stand


# -----------------------------------------------------------------------------
# Main 50Hz Real-Time Lifecycle Controller
# -----------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unitree G1_edu_u2 ROS-Free 50Hz Onboard Controller (v6.0).")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_YAML), help="Path to `g1edu_u2_v6_onboard.yaml`.")
    p.add_argument("--level", choices=["1_hanging", "2_stand", "3_stand_vision", "4_autonomous"], default="2_stand")
    p.add_argument("--export_dir", type=str, default=None, help="Override `release_baseline.export_dir` from YAML.")
    p.add_argument("--tracker_ckpt", type=str, default=None, help="Optional fallback `.pt` when running dry-run without ONNX.")
    p.add_argument("--generator_ckpt", type=str, default=None, help="Optional fallback `.ckpt` when running dry-run without TRT.")
    p.add_argument("--net_if", type=str, default=None, help="Override `hardware.eth_interface` (`eth0`).")
    p.add_argument("--release_motion_switcher", action="store_true", help="Explicitly release Unitree native motion controller.")
    p.add_argument("--target_pos_w", type=float, nargs=3, default=[1.25, 0.0, 0.14], metavar=("X", "Y", "Z"))
    p.add_argument("--target_yaw_deg", type=float, default=0.0)
    p.add_argument("--calib_d435_rpy_deg", type=float, nargs=3, default=None)
    p.add_argument("--calib_d435_xyz_m", type=float, nargs=3, default=None)
    p.add_argument("--lio_udp_port", type=int, default=None)
    p.add_argument("--startup_ramp_sec", type=float, default=None, help="Override `safety.startup_ramp_sec` (`2.5s`).")
    p.add_argument("--damping_hold_sec", type=float, default=None, help="Override `safety.damping_hold_sec` (`0.5s`).")
    p.add_argument("--max_steps", type=int, default=1500, help="Max 50Hz control steps (`1500 = 30s`).")
    p.add_argument("--log_out", type=str, default=str(_FUSION_ROOT / "sim2real" / "logs" / "onboard_run.npz"))
    p.add_argument("--check_ground_calib", action="store_true", help="Run zero-tool ground RANSAC vs FK extrinsic check & exit.")
    p.add_argument("--dry_run", action="store_true", help="Run offline loop verification without physical hardware.")
    return p.parse_args()


def _resolve_repo_path(raw_path: str | Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (_FUSION_ROOT / p)


def main() -> None:
    args = _parse_args()
    cfg_yaml = load_onboard_yaml_config(args.config)

    rel_cfg = cfg_yaml.get("release_baseline", {})
    hw_cfg = cfg_yaml.get("hardware", {})
    box_cfg = cfg_yaml.get("box_spec", {})
    sens_cfg = cfg_yaml.get("sensors", {})
    d435_cfg = sens_cfg.get("d435i_depth", {})
    lio_cfg = sens_cfg.get("mid360_fastlio2", {})
    fsm_cfg = cfg_yaml.get("fusion_fsm", {})
    rt_yaml = cfg_yaml.get("runtime", {})
    safe_yaml = cfg_yaml.get("safety", {})

    export_dir = _resolve_repo_path(args.export_dir or rel_cfg.get("export_dir", "sim2real/exports/v6.0_onboard"))
    net_if = str(args.net_if if args.net_if is not None else hw_cfg.get("eth_interface", "eth0"))
    calib_rpy_deg = (
        args.calib_d435_rpy_deg
        if args.calib_d435_rpy_deg is not None
        else d435_cfg.get("calib_delta_rpy_deg", [0.0, 0.0, 0.0])
    )
    calib_xyz_m = (
        args.calib_d435_xyz_m
        if args.calib_d435_xyz_m is not None
        else d435_cfg.get("calib_delta_xyz_m", [0.0, 0.0, 0.0])
    )
    lio_udp_host = str(lio_cfg.get("udp_host", "127.0.0.1"))
    lio_udp_port = int(args.lio_udp_port if args.lio_udp_port is not None else lio_cfg.get("udp_port", 28510))
    lio_startup_timeout_sec = float(lio_cfg.get("startup_timeout_sec", 3.0))
    lio_watchdog_timeout_sec = float(lio_cfg.get("watchdog_timeout_sec", 0.50))

    startup_ramp_sec = float(
        args.startup_ramp_sec if args.startup_ramp_sec is not None else safe_yaml.get("startup_ramp_sec", 2.5)
    )
    damping_hold_sec = float(
        args.damping_hold_sec if args.damping_hold_sec is not None else safe_yaml.get("damping_hold_sec", 0.50)
    )
    soft_limit_factor = float(safe_yaml.get("soft_joint_limit_factor", 0.90))
    tracker_hz = float(rt_yaml.get("tracker_hz", 50.0))
    control_dt = 1.0 / max(10.0, tracker_hz)

    enable_gen = args.level == "4_autonomous"
    enable_cam = (args.level in ("3_stand_vision", "4_autonomous") or args.check_ground_calib) and (not args.dry_run)

    # `--check_ground_calib` is pure perception/FK self-check under Unitree native controller (no policy needed unless present)
    if args.check_ground_calib:
        palm_off = box_cfg.get("box_center_from_palm_mid_m", [0.1054, 0.0, 0.0962])
        kin_engine = G1NumpyKinematics(box_center_from_palm_mid=palm_off)
        T_torso_opt = build_d435_optical_to_torso(
            calib_rpy_rad=tuple(math.radians(float(v)) for v in calib_rpy_deg),
            calib_xyz_m=tuple(float(v) for v in calib_xyz_m),
        )
        sdk_ro = UnitreeG1LowLevelBridge(net_if, dry_run=args.dry_run)
        sdk_ro.start(release_motion_switcher=False, read_only=True)
        fov_pair = d435_cfg.get("native_fov_deg", [87.0, 58.0])
        cam_ro = RealSenseDepthThread(
            width=int(d435_cfg.get("width", 424)),
            height=int(d435_cfg.get("height", 240)),
            fps=int(d435_cfg.get("fps", 30)),
            fovy_deg=float(fov_pair[1]),
            box_estimator=None,
        )
        cam_ro.start()
        try:
            time.sleep(0.4)
            _, q_sdk, _, quat_p, _ = sdk_ro.read_state()
            kin0 = kin_engine.compute_state(q_sdk, pelvis_quat_wxyz=quat_p)
            _, dep = cam_ro.read_latest()
            if dep is None:
                raise RuntimeError("No depth frame received from D435i.")
            rep = calibrate_d435_from_ground_plane(dep, cam_ro.intr, kin0, T_torso_opt)
            print(json.dumps(rep.__dict__, indent=2))
        finally:
            cam_ro.stop()
            sdk_ro.stop()
        return

    meta, tracker_fn, gen_fn, supports_stand = build_inference_backends(
        export_dir,
        args.tracker_ckpt,
        args.generator_ckpt,
        enable_generator=enable_gen,
        soft_limit_factor=soft_limit_factor,
    )

    pol_names = list(meta["joint_names"])
    pol_to_sdk = build_joint_permutation(pol_names, G1_29DOF_SDK_JOINT_NAMES)
    sdk_to_pol = build_joint_permutation(G1_29DOF_SDK_JOINT_NAMES, pol_names)
    def_q_pol = np.asarray(meta["default_joint_pos"], dtype=np.float64)
    scale_pol = np.asarray(meta["action_scale"], dtype=np.float64)
    def_q_sdk = def_q_pol[pol_to_sdk]
    kp_sdk = np.asarray(meta["kp"], dtype=np.float64)[pol_to_sdk]
    kd_sdk = np.asarray(meta["kd"], dtype=np.float64)[pol_to_sdk]
    lo_sdk = np.asarray(meta["soft_lower"], dtype=np.float64)[pol_to_sdk]
    hi_sdk = np.asarray(meta["soft_upper"], dtype=np.float64)[pol_to_sdk]

    box_dims = tuple(float(v) for v in box_cfg.get("dimensions_xyz_m", [0.34, 0.30, 0.28]))
    box_rest_z = float(box_cfg.get("rest_center_z_m", 0.14))
    palm_box_offset = tuple(float(v) for v in box_cfg.get("box_center_from_palm_mid_m", [0.1054, 0.0, 0.0962]))

    kin_engine = G1NumpyKinematics(box_center_from_palm_mid=palm_box_offset)
    T_torso_opt = build_d435_optical_to_torso(
        calib_rpy_rad=tuple(math.radians(float(v)) for v in calib_rpy_deg),
        calib_xyz_m=tuple(float(v) for v in calib_xyz_m),
    )
    box_estimator = DepthBoxEstimator(box_dims_xyz=box_dims, T_torso_from_opt=T_torso_opt)
    fusion_fsm = BoxPoseFusionFSM(
        box_rest_z_m=box_rest_z,
        fk_entry_dist_m=float(fsm_cfg.get("fk_entry_dist_m", 0.36)),
        fk_entry_contact_thresh=float(fsm_cfg.get("fk_entry_contact_thresh", 0.50)),
        fk_exit_contact_thresh=float(fsm_cfg.get("fk_exit_contact_thresh", 0.25)),
        reacquire_vision_frames=int(fsm_cfg.get("reacquire_vision_frames", 3)),
        max_vision_dropout_steps=int(fsm_cfg.get("max_vision_dropout_steps", 20)),
        gen_ema_alpha=float(fsm_cfg.get("generator_obs_ema_alpha", 0.40)),
        control_dt=control_dt,
    )
    lio_mapper = Mid360WorldMapper(
        inverted_roll_pi=bool(lio_cfg.get("physical_upside_down_roll_pi", True))
    )

    gain_scale = 0.20 if args.level == "1_hanging" else 1.0
    safety_cfg = SafetyConfig(
        startup_ramp_sec=startup_ramp_sec,
        max_roll_deg=float(safe_yaml.get("max_roll_deg", 45.0)),
        min_pitch_deg=float(safe_yaml.get("min_pitch_deg", -35.0)),
        max_pitch_deg=float(safe_yaml.get("max_pitch_deg", 95.0)),
        min_pelvis_height_m=float(safe_yaml.get("min_pelvis_height_fk_m", 0.36)),
        lowstate_timeout_sec=float(safe_yaml.get("lowstate_timeout_ms", 40.0)) * 1.0e-3,
        max_joint_step_rad=float(safe_yaml.get("max_joint_step_rad", 0.95)),
        max_joint_vel_rads=float(safe_yaml.get("max_joint_vel_rads", 28.0)),
        damping_kd_scale=float(safe_yaml.get("damping_kd_scale", 1.25)),
    )
    safety = SafetyGuard(
        safety_cfg,
        default_q_sdk=def_q_sdk,
        kp_sdk=kp_sdk,
        kd_sdk=kd_sdk,
        soft_lower_sdk=lo_sdk,
        soft_upper_sdk=hi_sdk,
        gain_scale=gain_scale,
    )

    rt_cfg = RuntimeConfig(
        control_dt=control_dt,
        generator_call_interval=int(rt_yaml.get("generator_interval_steps", 20)),
        supports_stand_start=supports_stand,
        cmd_lag_steps=int(rt_yaml.get("cmd_lag_steps", 5)),
        init_cmd_mode=str(rt_yaml.get("init_cmd_mode", "auto")),
        start_blend_steps=int(rt_yaml.get("start_blend_steps", 10)),
        crossfade_steps=int(rt_yaml.get("crossfade_steps", 4)),
        settle_latch_xy_thresh=float(rt_yaml.get("settle_latch_xy_thresh_m", 0.55)),
        settle_latch_pelvis_z_min=float(rt_yaml.get("settle_latch_pelvis_z_min_m", 0.58)),
        settle_latch_ankle_z_max=float(rt_yaml.get("settle_latch_ankle_z_max_m", 0.085)),
        rest_obj_z=box_rest_z,
    )
    runtime = PolicyRuntime(
        rt_cfg,
        policy_joint_names=pol_names,
        default_joint_pos_pol=def_q_pol,
        action_scale_pol=scale_pol,
        tracker_infer_fn=tracker_fn,
        generator_infer_fn=gen_fn if enable_gen else None,
    )

    sdk = UnitreeG1LowLevelBridge(
        net_if,
        dry_run=args.dry_run,
        default_q_sdk=def_q_sdk,
        kd_nominal_sdk=kd_sdk * gain_scale,
        damping_kd_scale=safety_cfg.damping_kd_scale,
        tx_hz=float(safe_yaml.get("lowcmd_tx_hz", 250.0)),
        cmd_watchdog_timeout_sec=float(safe_yaml.get("lowcmd_watchdog_timeout_ms", 50.0)) * 1.0e-3,
    )

    cam_thread: RealSenseDepthThread | None = None
    gen_pool: ThreadPoolExecutor | None = None
    lio_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    lio_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lio_sock.bind((lio_udp_host, lio_udp_port))
    lio_sock.setblocking(False)

    logs: dict[str, list[Any]] = {
        "t": [],
        "loop_dt_ms": [],
        "q_sdk": [],
        "q_cmd": [],
        "obj_pos_b": [],
        "fsm_state": [],
        "safety_mode": [],
    }

    try:
        # =====================================================================
        # PHASE 1: `PREFLIGHT_WAIT` (BEFORE releasing Unitree MotionSwitcher!)
        # =====================================================================
        sdk.connect_lowstate()
        rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

        if enable_cam:
            fov_pair = d435_cfg.get("native_fov_deg", [87.0, 58.0])
            cam_thread = RealSenseDepthThread(
                width=int(d435_cfg.get("width", 424)),
                height=int(d435_cfg.get("height", 240)),
                fps=int(d435_cfg.get("fps", 30)),
                fovy_deg=float(fov_pair[1]),
                box_estimator=box_estimator,
            )
            cam_thread.update_kinematics(kin_st, prev_obj_pos_b=None)
            cam_thread.start()
            time.sleep(0.4)

        if enable_gen and (not args.dry_run):
            _, T_wlio_mid_init = wait_for_initial_lio_packet(lio_sock, timeout_sec=lio_startup_timeout_sec)
        else:
            T_wlio_mid_init = np.eye(4, dtype=np.float64)

        rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
        g_in_wlio = compute_gravity_in_wlio(proj_grav, kin_st, lio_mapper, T_wlio_mid_init)
        lio_mapper.calibrate_startup_world(g_in_wlio, kin_st, T_wlio_mid_init)
        T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid_init)
        last_lio_rx_sec = time.monotonic()

        target_pos_w = np.asarray(args.target_pos_w, dtype=np.float64)
        yaw_r = math.radians(float(args.target_yaw_deg))
        raw_target_quat_w = np.array([math.cos(0.5 * yaw_r), 0.0, 0.0, math.sin(0.5 * yaw_r)], dtype=np.float64)
        target_quat_w = raw_target_quat_w.copy()

        gen_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="async_gen") if enable_gen else None
        pending_gen_future: tuple[int, Future] | None = None
        pending_init_gen_future: Future | None = None

        # Preflight passed -> release MotionSwitcher (if requested), start 250Hz LowCmd TX & begin STARTUP_RAMP!
        sdk.activate_lowcmd(release_motion_switcher=args.release_motion_switcher)
        t_ramp_start = time.monotonic()
        safety.reset(q_sdk, t_ramp_start)
        q_startup0_pol = q_sdk[sdk_to_pol].copy()

        # Grounded modes MUST keep 50Hz Tracker closed-loop balance active during 2.5s `STARTUP_RAMP`
        # (with Generator strictly frozen!) because ankle passive kp=28.5 is <25% of toppling stiffness M*g*h!
        is_grounded_mode = args.level != "1_hanging"
        if is_grounded_mode:
            stand_box_pos_b = np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z], dtype=np.float64)
            stand_init_obs = RuntimeObservation(
                base_ang_vel=gyro_p,
                project_gravity=proj_grav,
                q_pol=q_startup0_pol,
                qd_pol=qd_sdk[sdk_to_pol],
                tracker_obj_pos_b=stand_box_pos_b,
                tracker_obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
                gen_obj_pos_b=stand_box_pos_b,
                gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                target_obj_pos_b=stand_box_pos_b,
                target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                max_ankle_z_m=kin_st.max_ankle_height_m,
                obj_z_m=box_rest_z,
                obj_speed_mps=0.0,
                goal_dist_xy_m=0.0,
            )
            runtime.reset(stand_init_obs, initial_fixed_cmd_bfs=runtime.build_stand_cmd_bfs(q_startup0_pol))
            runtime.step_count = 0

        runtime_active = False
        fusion_initialized = False
        hold_safe_stand_no_box = False
        lio_timeout_warned = False
        fixed_stand_bfs: np.ndarray | None = None if enable_gen else runtime.build_stand_cmd_bfs(def_q_pol)
        last_cam_seq = -1
        last_det: BoxDetectionResult | None = None

        print(
            f"[G1 Onboard] Started level='{args.level}' | mode_machine={sdk.mode_machine} | "
            f"startup_ramp={startup_ramp_sec:.2f}s | dry_run={args.dry_run} | max_steps={args.max_steps}"
        )

        # =====================================================================
        # PHASE 2 (`STARTUP_RAMP`, PolicyRuntime frozen) -> PHASE 3 (`ACTIVE`)
        # =====================================================================
        for step_idx in range(int(args.max_steps)):
            t_tick = time.monotonic()

            # 1. Drain latest 10Hz FAST-LIO2 UDP packet (non-blocking)
            got_lio = False
            while True:
                try:
                    pkt, _ = lio_sock.recvfrom(256)
                    unpacked = unpack_lio_udp_packet(pkt)
                    if unpacked is not None:
                        _, T_wlio_mid = unpacked
                        T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid)
                        got_lio = True
                except (BlockingIOError, OSError):
                    break
            if got_lio:
                last_lio_rx_sec = t_tick
            elif args.dry_run and (step_idx % 5 == 0):
                T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid_init)
                last_lio_rx_sec = t_tick

            # 2. Read 500Hz LowState + run 29-DoF NumPy FK (< 0.15 ms)
            rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
            proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

            # 3. Publish kinematics snapshot to background camera worker & read latest detection (< 0.02 ms)
            has_new_cam = False
            if cam_thread is not None:
                prev_hint = fusion_fsm._last_pos_b if fusion_initialized else None
                cam_thread.update_kinematics(kin_st, prev_obj_pos_b=prev_hint)
                seq, det, _ = cam_thread.read_latest_detection()
                if det is not None and seq != last_cam_seq:
                    last_cam_seq = seq
                    has_new_cam = True
                    last_det = det
            elif args.dry_run:
                has_new_cam = (step_idx % 2 == 0)
                if has_new_cam or last_det is None:
                    last_det = BoxDetectionResult(
                        valid=True,
                        obj_pos_b=np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z], dtype=np.float64),
                        obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                        obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
                        confidence=0.95,
                        num_cluster_points=120,
                        mode="top_rect",
                        R_g_torso_at_capture=kin_st.R_g_torso.copy(),
                    )

            now_ramp_check = time.monotonic()
            in_startup_ramp = (
                (not safety.fault_latched)
                and (safety._startup_t0 is not None)
                and (safety_cfg.startup_ramp_sec > 1e-3)
                and ((now_ramp_check - safety._startup_t0) < safety_cfg.startup_ramp_sec)
            )

            # Throughout `STARTUP_RAMP`: keep `Generator` STRICTLY FROZEN!
            # - Hanging (`1_hanging`): open-loop cosine interpolation to `def_q_sdk`.
            # - Grounded (`2_stand..4_autonomous`): closed-loop 50Hz `Tracker` symmetric standing balance.
            if in_startup_ramp:
                if is_grounded_mode:
                    assert safety._startup_t0 is not None
                    u_r = min(1.0, max(0.0, (now_ramp_check - safety._startup_t0) / max(1e-3, safety_cfg.startup_ramp_sec)))
                    s_r = 0.5 * (1.0 - math.cos(math.pi * u_r))
                    q_ref_ramp_pol = (1.0 - s_r) * q_startup0_pol + s_r * def_q_pol
                    ramp_stand_bfs = runtime.build_stand_cmd_bfs(q_ref_ramp_pol)
                    stand_box_b = (
                        last_det.obj_pos_b
                        if (last_det is not None and last_det.valid)
                        else np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z], dtype=np.float64)
                    )
                    stand_ori_6d = (
                        last_det.obj_ori_6d
                        if (last_det is not None and last_det.valid)
                        else np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
                    )
                    ramp_obs = RuntimeObservation(
                        base_ang_vel=gyro_p,
                        project_gravity=proj_grav,
                        q_pol=q_sdk[sdk_to_pol],
                        qd_pol=qd_sdk[sdk_to_pol],
                        tracker_obj_pos_b=stand_box_b,
                        tracker_obj_ori_6d=stand_ori_6d,
                        gen_obj_pos_b=stand_box_b,
                        gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                        target_obj_pos_b=stand_box_b,
                        target_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                        pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                        max_ankle_z_m=kin_st.max_ankle_height_m,
                        obj_z_m=box_rest_z,
                        obj_speed_mps=0.0,
                        goal_dist_xy_m=0.0,
                    )
                    _, q_ramp_target_sdk, raw_ramp_act, _, _ = runtime.step(ramp_obs, override_cmd_bfs=ramp_stand_bfs)
                    runtime.advance_after_step(ramp_obs, raw_ramp_act, override_next_cmd_bfs=ramp_stand_bfs)
                    runtime.step_count = 0  # Autonomous planner step counter stays strictly at 0!
                else:
                    q_ramp_target_sdk = def_q_sdk

                safe_cmd = safety.filter_command(
                    now_sec=now_ramp_check,
                    last_lowstate_sec=rx_sec,
                    q_measured_sdk=q_sdk,
                    qd_measured_sdk=qd_sdk,
                    proj_grav_pelvis=proj_grav,
                    pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                    q_policy_target_sdk=q_ramp_target_sdk,
                    allow_ground_checks=is_grounded_mode,
                )
                sdk.send_command(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)
                logged_pos_b = (
                    last_det.obj_pos_b.astype(np.float32)
                    if (last_det is not None and last_det.valid)
                    else np.zeros(3, dtype=np.float32)
                )
                logs["t"].append(float(t_tick))
                logs["loop_dt_ms"].append(float((time.monotonic() - t_tick) * 1000.0))
                logs["q_sdk"].append(q_sdk.astype(np.float32))
                logs["q_cmd"].append(safe_cmd.q_cmd_sdk.astype(np.float32))
                logs["obj_pos_b"].append(logged_pos_b)
                logs["fsm_state"].append("STARTUP_RAMP")
                logs["safety_mode"].append(safe_cmd.mode)

                if safe_cmd.mode == "DAMPING_FAULT":
                    print(f"[SAFETY FAULT @ step={step_idx}] Tripped pure damping: {safe_cmd.fault_reason}")
                    break
                if not args.dry_run:
                    rem = control_dt - (time.monotonic() - t_tick)
                    if rem > 0.0:
                        time.sleep(rem)
                continue

            # Exact transition from `STARTUP_RAMP` -> `ACTIVE`: initialize `BoxPoseFusionFSM` + `PolicyRuntime`
            if not runtime_active:
                if not fusion_initialized:
                    ref_fwd_q = rotmat_to_quat_np(kin_st.R_g_torso.T)
                    if enable_gen and (last_det is None or not last_det.valid):
                        print(
                            "[G1 Onboard WARNING] STARTUP_RAMP finished without a valid D435i box detection! "
                            "Refusing autonomous walk -> holding symmetric Tracker safe stand."
                        )
                        hold_safe_stand_no_box = True
                        fixed_stand_bfs = runtime.build_stand_cmd_bfs(def_q_pol)
                        fusion_fsm.reset(ref_forward_quat_b=ref_fwd_q)
                    else:
                        init_pos = (
                            last_det.obj_pos_b
                            if (last_det is not None and last_det.valid)
                            else np.array([0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z], dtype=np.float64)
                        )
                        init_quat = (
                            last_det.obj_quat_b
                            if (last_det is not None and last_det.valid)
                            else ref_fwd_q
                        )
                        fusion_fsm.reset(init_pos_b=init_pos, init_quat_b=init_quat, ref_forward_quat_b=ref_fwd_q)
                        if enable_gen:
                            target_quat_w = synchronize_target_quat_c4(
                                raw_target_quat_w, T_W_torso, fusion_fsm._last_quat_b
                            )
                    fusion_initialized = True

                fused = fusion_fsm.update(
                    vision_det=last_det,
                    has_new_vision_frame=has_new_cam,
                    kin=kin_st,
                    contact_intent=0.0,
                    T_W_torso=T_W_torso,
                )
                t_pos_b, t_quat_b = lio_mapper.project_world_target_to_torso(T_W_torso, target_pos_w, target_quat_w)
                box_pos_w = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
                goal_dist_xy = float(np.linalg.norm(box_pos_w[:2] - target_pos_w[:2]))

                init_rt_obs = RuntimeObservation(
                    base_ang_vel=gyro_p,
                    project_gravity=proj_grav,
                    q_pol=q_sdk[sdk_to_pol],
                    qd_pol=qd_sdk[sdk_to_pol],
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
                    goal_dist_xy_m=goal_dist_xy,
                )

                # Pre-plan block 0 on `gen_pool` asynchronously so 50Hz loop never stalls > 50ms on activation!
                if enable_gen and (not hold_safe_stand_no_box) and gen_pool is not None and gen_fn is not None:
                    if pending_init_gen_future is None:
                        q_pol_init = q_sdk[sdk_to_pol]
                        if runtime._resolve_init_cmd_mode() == "zero_stand":
                            seed_cmd = runtime.build_stand_cmd_bfs(q_pol_init)
                        else:
                            seed_cmd = runtime.build_walk_guide_cmd_bfs(q_pol_init, init_rt_obs.gen_obj_pos_b)
                        runtime._init_cmd_exec_hist(seed_cmd)
                        runtime._fill_gen_obs_buffer(init_rt_obs)
                        snap_init = {k: v.copy() for k, v in runtime.gen_obs_buffer.items()}
                        pending_init_gen_future = gen_pool.submit(gen_fn, snap_init, runtime.default_seed)

                    if not pending_init_gen_future.done():
                        hold_bfs = runtime.build_stand_cmd_bfs(def_q_pol)
                        _, q_hold_sdk, raw_hold_act, _, _ = runtime.step(init_rt_obs, override_cmd_bfs=hold_bfs)
                        runtime.advance_after_step(init_rt_obs, raw_hold_act, override_next_cmd_bfs=hold_bfs)
                        runtime.step_count = 0
                        safe_cmd = safety.filter_command(
                            now_sec=time.monotonic(),
                            last_lowstate_sec=rx_sec,
                            q_measured_sdk=q_sdk,
                            qd_measured_sdk=qd_sdk,
                            proj_grav_pelvis=proj_grav,
                            pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                            q_policy_target_sdk=q_hold_sdk,
                            allow_ground_checks=is_grounded_mode,
                        )
                        sdk.send_command(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)
                        logs["t"].append(float(t_tick))
                        logs["loop_dt_ms"].append(float((time.monotonic() - t_tick) * 1000.0))
                        logs["q_sdk"].append(q_sdk.astype(np.float32))
                        logs["q_cmd"].append(safe_cmd.q_cmd_sdk.astype(np.float32))
                        logs["obj_pos_b"].append(fused.tracker_obj_pos_b.astype(np.float32))
                        logs["fsm_state"].append("ACTIVE_PREPLAN")
                        logs["safety_mode"].append(safe_cmd.mode)
                        if safe_cmd.mode == "DAMPING_FAULT":
                            print(f"[SAFETY FAULT @ step={step_idx}] Tripped pure damping: {safe_cmd.fault_reason}")
                            break
                        if not args.dry_run:
                            rem = control_dt - (time.monotonic() - t_tick)
                            if rem > 0.0:
                                time.sleep(rem)
                            continue
                        else:
                            init_plan_bfs = pending_init_gen_future.result()
                            pending_init_gen_future = None
                            rx_sec = sdk.read_state()[0]
                            runtime.activate_autonomous_from_stand(init_rt_obs, precomputed_init_plan_bfs=init_plan_bfs)
                            runtime_active = True
                    else:
                        init_plan_bfs = pending_init_gen_future.result()
                        pending_init_gen_future = None
                        runtime.activate_autonomous_from_stand(init_rt_obs, precomputed_init_plan_bfs=init_plan_bfs)
                        runtime_active = True
                else:
                    if not is_grounded_mode:
                        runtime.reset(init_rt_obs, initial_fixed_cmd_bfs=fixed_stand_bfs)
                    runtime_active = True
                rt_obs = init_rt_obs
            else:
                fused = fusion_fsm.update(
                    vision_det=last_det,
                    has_new_vision_frame=has_new_cam,
                    kin=kin_st,
                    contact_intent=float(runtime.current_cmd_36_pol[35]),
                    T_W_torso=T_W_torso,
                )
                if fused.vision_lost_timeout and enable_gen and (not hold_safe_stand_no_box):
                    runtime.trigger_safe_stand()

                t_pos_b, t_quat_b = lio_mapper.project_world_target_to_torso(T_W_torso, target_pos_w, target_quat_w)
                box_pos_w = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
                goal_dist_xy = float(np.linalg.norm(box_pos_w[:2] - target_pos_w[:2]))

                rt_obs = RuntimeObservation(
                    base_ang_vel=gyro_p,
                    project_gravity=proj_grav,
                    q_pol=q_sdk[sdk_to_pol],
                    qd_pol=qd_sdk[sdk_to_pol],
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
                    goal_dist_xy_m=goal_dist_xy,
                )

            # LIO 0.5s heartbeat watchdog in Level 4 autonomous mode
            if enable_gen and (not hold_safe_stand_no_box) and (not runtime.is_safe_standing):
                lio_age = t_tick - last_lio_rx_sec
                if lio_age > lio_watchdog_timeout_sec:
                    if not lio_timeout_warned:
                        print(
                            f"[G1 Onboard WARNING @ step={step_idx}] FAST-LIO2 heartbeat lost "
                            f"({lio_age*1000.0:.0f}ms > {lio_watchdog_timeout_sec*1000.0:.0f}ms) -> triggering TRACKER_SAFE_STAND!"
                        )
                        lio_timeout_warned = True
                    runtime.trigger_safe_stand()

            # 4. Compute 50Hz Tracker target & pass through SafetyGuard -> 250Hz LowCmd bridge
            _, q_target_sdk, raw_act_pol, _, _ = runtime.step(
                rt_obs, override_cmd_bfs=fixed_stand_bfs
            )
            safe_cmd = safety.filter_command(
                now_sec=time.monotonic(),
                last_lowstate_sec=rx_sec,
                q_measured_sdk=q_sdk,
                qd_measured_sdk=qd_sdk,
                proj_grav_pelvis=proj_grav,
                pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                q_policy_target_sdk=q_target_sdk,
                allow_ground_checks=(args.level != "1_hanging"),
            )
            sdk.send_command(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)

            # 5. Harvest or dispatch background async 2.5Hz Generator worker
            ready_async: tuple[int, np.ndarray] | None = None
            if (
                gen_pool is not None
                and gen_fn is not None
                and (not hold_safe_stand_no_box)
                and safe_cmd.mode == "ACTIVE"
            ):
                if pending_gen_future is not None and pending_gen_future[1].done():
                    trig_s, fut = pending_gen_future
                    pending_gen_future = None
                    ready_async = (trig_s, fut.result())
                if (
                    pending_gen_future is None
                    and (not runtime.is_latched)
                    and ((runtime.step_count + 1 - runtime.gen_plan_step) >= runtime.gen_interval)
                ):
                    snap_buf = {k: v.copy() for k, v in runtime.gen_obs_buffer.items()}
                    trig_step = runtime.step_count + 1
                    pending_gen_future = (trig_step, gen_pool.submit(gen_fn, snap_buf, None))

            # Advance history & command buffers (suppress synchronous internal Generator call when `gen_pool` is active)
            if gen_pool is not None and (not hold_safe_stand_no_box):
                saved_gen_fn = runtime.generator_infer_fn
                saved_interval = runtime.gen_interval
                runtime.generator_infer_fn = lambda _b, _s: runtime.gen_cmd_buffer_bfs.copy()
                runtime.gen_interval = 10**9
                runtime.advance_after_step(rt_obs, raw_act_pol, external_async_plan_ready=ready_async)
                runtime.gen_interval = saved_interval
                runtime.generator_infer_fn = saved_gen_fn
            else:
                runtime.advance_after_step(rt_obs, raw_act_pol, override_next_cmd_bfs=fixed_stand_bfs)

            logs["t"].append(float(t_tick))
            logs["loop_dt_ms"].append(float((time.monotonic() - t_tick) * 1000.0))
            logs["q_sdk"].append(q_sdk.astype(np.float32))
            logs["q_cmd"].append(safe_cmd.q_cmd_sdk.astype(np.float32))
            logs["obj_pos_b"].append(fused.tracker_obj_pos_b.astype(np.float32))
            logs["fsm_state"].append(fused.state)
            logs["safety_mode"].append(safe_cmd.mode)

            if safe_cmd.mode == "DAMPING_FAULT":
                print(f"[SAFETY FAULT @ step={step_idx}] Tripped pure damping: {safe_cmd.fault_reason}")
                break

            if not args.dry_run:
                rem = control_dt - (time.monotonic() - t_tick)
                if rem > 0.0:
                    time.sleep(rem)
    except KeyboardInterrupt:
        print("[G1 Onboard] Operator Ctrl+C -> entering 0.5s pure damping hold before exit.")
    finally:
        # =====================================================================
        # PHASE 4: `DAMPING_HOLD` (Guaranteed 0.5s `kp=0` pure damping exit)
        # =====================================================================
        damped_frames = sdk.enter_damping_and_hold(duration_sec=damping_hold_sec)
        if damped_frames > 0:
            print(f"[G1 Onboard] Transmitted {damped_frames} pure-damping (kp=0) LowCmd frames safely.")
        sdk.stop()
        if cam_thread is not None:
            cam_thread.stop()
        if gen_pool is not None:
            gen_pool.shutdown(wait=False)
        lio_sock.close()
        if logs["t"]:
            out_npz = Path(args.log_out).resolve()
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                str(out_npz),
                t=np.asarray(logs["t"]),
                loop_dt_ms=np.asarray(logs["loop_dt_ms"], dtype=np.float32),
                q_sdk=np.asarray(logs["q_sdk"]),
                q_cmd=np.asarray(logs["q_cmd"]),
                obj_pos_b=np.asarray(logs["obj_pos_b"]),
                fsm_state=np.asarray(logs["fsm_state"]),
                safety_mode=np.asarray(logs["safety_mode"]),
            )
            p99_ms = float(np.percentile(logs["loop_dt_ms"], 99.0))
            print(
                f"[G1 Onboard] Saved black-box log ({len(logs['t'])} steps, loop P99={p99_ms:.2f} ms) -> {out_npz}"
            )


if __name__ == "__main__":
    main()
