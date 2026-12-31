"""G1 deployment controller.

The startup blend keeps the grounded Tracker active. Autonomous planning requires
fresh perception, a confirmed initial box and a timely first plan. The TX worker
latches faults and attempts damping. A successful SDK write is not a device ACK.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from scripts.sim2real.depth_processor import (  # noqa: E402
    DEFAULT_G1_POLICY_CAMERA,
    DepthProcessor,
    FrameBuffer,
    RawDepthIntrinsics,
    TimedDepthFrame,
)
from scripts.sim2real.fastlio_udp_bridge import unpack_lio_udp_packet  # noqa: E402
from scripts.sim2real.generator_numpy_runtime import (  # noqa: E402
    NumpyDDIMGeneratorRuntime,
    TensorRT85EngineWrapper,
    load_onnxruntime_depth_tracker_fn,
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
    AsyncPlanner,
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


def valid_start_box(det: BoxDetectionResult | None, kin: OnboardKinematicsState, spec: dict) -> bool:
    if det is None or not det.valid or not 0.55 <= det.confidence <= 1.0:
        return False
    x, y, z = kin.R_g_torso @ det.obj_pos_b
    limits = spec.get("safe_initial_workspace", {})
    xmin, xmax = limits.get("x_range_m", [0.50, 1.20])
    ymin, ymax = limits.get("y_range_m", [-0.35, 0.35])
    return bool(
        xmin <= x <= xmax and ymin <= y <= ymax
        and abs(z - kin.z_floor_in_g_torso - spec.get("rest_center_z_m", 0.14)) <= 0.045
        and np.isfinite(det.obj_ori_6d).all() and np.isfinite(det.obj_quat_b).all()
    )


def read_new_lio(sock: socket.socket, last_stamp: float) -> tuple[float, np.ndarray] | None:
    """Bound work per tick. Only a strictly newer source timestamp refreshes the local heartbeat."""
    latest = None
    for _ in range(64):
        try:
            raw, _ = sock.recvfrom(256)
        except BlockingIOError:
            break
        packet = unpack_lio_udp_packet(raw)
        if packet is not None and packet[0] > last_stamp:
            latest = packet
            last_stamp = packet[0]
    return latest


def wait_for_initial_lio_packet(lio_sock: socket.socket, timeout_sec: float = 3.0) -> tuple[float, np.ndarray]:
    """Block during `PREFLIGHT_WAIT` until the first valid `FAST-LIO2` UDP pose packet arrives."""
    deadline = time.monotonic() + max(0.02, float(timeout_sec))
    while time.monotonic() < deadline:
        latest = read_new_lio(lio_sock, -math.inf)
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
        depth_processor: DepthProcessor | None = None,
        frame_buffer_len: int = 16,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.intr = DepthIntrinsics.from_fovy(self.width, self.height, fovy_deg=float(fovy_deg))
        self.lens_offset_in_link = (0.0, 0.0, 0.0)
        self.box_estimator = box_estimator
        self.depth_processor = depth_processor
        self.frame_buffer = FrameBuffer(length=int(frame_buffer_len))
        self._lock = threading.Lock()
        self._latest_kin: OnboardKinematicsState | None = None
        self._latest_prev_pos_b: np.ndarray | None = None
        self._latest_depth_m: np.ndarray | None = None
        self._latest_det: BoxDetectionResult | None = None
        self._latest_det_ms: float = 0.0
        self.error = ""
        self._latest_seq: int = 0
        self.last_capture_sec = -math.inf
        self._frame_ready = threading.Event()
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
        """Compute a detection, preserving receipt time rather than completion time."""
        capture_sec = time.monotonic()
        with self._lock:
            kin_snap = self._latest_kin
            prev_pos_snap = self._latest_prev_pos_b

        det: BoxDetectionResult | None = None
        det_ms = 0.0
        if self.box_estimator is not None and kin_snap is not None:
            t0 = time.perf_counter()
            det = self.box_estimator.detect(dep_m, self.intr, kin_snap, prev_obj_pos_b=prev_pos_snap)
            det.capture_sec = capture_sec
            det_ms = (time.perf_counter() - t0) * 1000.0

        with self._lock:
            self._latest_depth_m = dep_m
            self._latest_det = det
            self._latest_det_ms = det_ms
            self.last_capture_sec = capture_sec
            self._latest_seq += 1
            if self.depth_processor is not None:
                self.frame_buffer.append(TimedDepthFrame(stamp=capture_sec, depth=dep_m, scale=1.0))
            self._frame_ready.set()
        return det

    def read_depth_at_age(
        self,
        now_sec: float,
        target_age_sec: float = 0.05,
    ) -> tuple[int, np.ndarray | None, float]:
        """Fixed-age lookup (`now - target_age_sec`) resampled to `(1, 58, 87)` float32 in `[-0.5, +0.5]`."""
        with self._lock:
            seq = self._latest_seq
            frame = self.frame_buffer.nearest(float(now_sec) - float(target_age_sec))
            proc = self.depth_processor
        if frame is None or proc is None:
            return seq, None, math.inf
        return seq, proc(frame), max(0.0, float(now_sec) - float(frame.stamp))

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
        if self.depth_processor is not None:
            self.depth_processor = DepthProcessor(
                RawDepthIntrinsics(
                    width=int(rs_intr.width),
                    height=int(rs_intr.height),
                    fx=float(rs_intr.fx),
                    fy=float(rs_intr.fy),
                    cx=float(rs_intr.ppx),
                    cy=float(rs_intr.ppy),
                ),
                policy_camera=DEFAULT_G1_POLICY_CAMERA,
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
            except Exception as exc:
                self.error = f"camera_worker({type(exc).__name__})"
            finally:
                pipe.stop()

        self._thread = threading.Thread(target=_loop, name="d435_box_perception", daemon=True)
        self._thread.start()
        if not self._frame_ready.wait(timeout=2.0):
            self.stop()
            raise RuntimeError(self.error or "Camera did not deliver a frame")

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


def camera_fault(camera: RealSenseDepthThread, now: float, timeout: float) -> str:
    """A live camera may lose sight of the box in FK mode. A dead camera must never be ignored."""
    if camera.error:
        return camera.error
    age = now - camera.last_capture_sec
    return "camera_timeout" if not math.isfinite(age) or age >= timeout else ""


# -----------------------------------------------------------------------------
# Unitree SDK2 29-DoF Bridge (250Hz TX Watchdog + `mode_machine` + 0.5s Damping)
# -----------------------------------------------------------------------------

def require_idle_controller(msc: Any, release: bool) -> None:
    """Fail closed if motion ownership cannot be positively confirmed."""
    def active() -> bool:
        code, data = msc.CheckMode()
        if code != 0 or not isinstance(data, dict) or not isinstance(data.get("name"), str):
            raise RuntimeError("Cannot verify MotionSwitcher state")
        return data["name"] != ""

    if not active():
        return
    if not release or msc.ReleaseMode()[0] != 0:
        raise RuntimeError("Native motion controller not released")
    for _ in range(10):
        time.sleep(0.02)
        if not active():
            return
    raise RuntimeError("Native motion controller still active after release")


def validate_lowstate(q: np.ndarray, qd: np.ndarray, quat: np.ndarray, gyro: np.ndarray) -> None:
    if q.shape != (29,) or qd.shape != (29,):
        raise ValueError("invalid_joints")
    if not all(np.isfinite(x).all() for x in (q, qd, quat, gyro)):
        raise ValueError("nonfinite_lowstate")
    if quat.shape != (4,) or gyro.shape != (3,) or not 0.9 <= np.linalg.norm(quat) <= 1.1:
        raise ValueError("invalid_imu")


class UnitreeG1LowLevelBridge:
    """LowState subscription, controller handoff and a single hardware TX worker."""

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
        self.fault_reason = ""
        self.write_failures = 0
        self.last_success_sec = 0.0
        self._first_command_sec = 0.0
        if (not np.isfinite(self._kd_nominal_sdk).all() or
                not np.isfinite([tx_hz, cmd_watchdog_timeout_sec, self._damping_kd_scale]).all()):
            raise ValueError("Invalid damping metadata")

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

    def _latch_fault(self, reason: str) -> None:
        with self._lock:
            self.fault_reason = self.fault_reason or reason
            self._damping_latched = True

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
            try:
                q = np.array([msg.motor_state[i].q for i in range(29)], dtype=np.float64)
                qd = np.array([msg.motor_state[i].dq for i in range(29)], dtype=np.float64)
                raw_quat = np.asarray(msg.imu_state.quaternion, dtype=np.float64)
                gyro = np.asarray(msg.imu_state.gyroscope, dtype=np.float64).copy()
                mode_m = int(msg.mode_machine)
                validate_lowstate(q, qd, raw_quat, gyro)
            except (IndexError, TypeError, AttributeError, ValueError, OverflowError):
                self._latch_fault("invalid_lowstate")
                return  # Keep the last finite sample for damping.
            quat = quat_normalize_np(raw_quat)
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

        if self.fault_reason:
            raise RuntimeError(self.fault_reason)
        if not self.dry_run:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient  # type: ignore
            from unitree_sdk2py.core.channel import ChannelPublisher  # type: ignore
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_  # type: ignore
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_  # type: ignore
            from unitree_sdk2py.utils.crc import CRC  # type: ignore

            msc = MotionSwitcherClient()
            msc.SetTimeout(3.0)
            msc.Init()
            require_idle_controller(msc, release_motion_switcher)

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
                try:
                    self._write_lowcmd_once()
                except Exception as exc:
                    self._latch_fault(f"tx_exception({type(exc).__name__})")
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
                        self._damping_latched = True
                        self.fault_reason = self.fault_reason or "command_watchdog"
                    q_out = np.where(np.isfinite(self._q_sdk), self._q_sdk, 0.0)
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

            if not all(np.isfinite(v).all() for v in (q_out, kp_out, kd_out)):
                self._latch_fault("nonfinite_tx")
                return
            if not self.dry_run:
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
                if not self._sdk_pub.Write(cmd):
                    self.write_failures += 1
                    self._latch_fault("dds_write_failed")
                    return

            with self._lock:
                self.last_success_sec = time.monotonic()
                self.tx_packet_count += 1
                self.damping_packet_count += int(is_damping_pkt)
                self.last_tx_mode_machine = mode_machine
                self.last_tx_kp_sdk = kp_out.copy()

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
            if not all(np.isfinite(x).all() for x in (q_sdk, kp_sdk, kd_sdk)):
                self._damping_latched = True
                self.fault_reason = self.fault_reason or "invalid_command"
            if (self._cmd_armed and not self._damping_latched and
                    time.monotonic() - self._last_cmd_refresh_sec > self.cmd_watchdog_timeout_sec):
                self._watchdog_tripped = self._damping_latched = True
                self.fault_reason = self.fault_reason or "command_watchdog"
            self._cmd_q = np.asarray(q_sdk, dtype=np.float64).reshape(29).copy()
            self._cmd_kp = np.asarray(kp_sdk, dtype=np.float64).reshape(29).copy()
            self._cmd_kd = np.asarray(kd_sdk, dtype=np.float64).reshape(29).copy()
            self._last_cmd_refresh_sec = time.monotonic()
            if not self._cmd_armed:
                self._first_command_sec = self._last_cmd_refresh_sec
            self._cmd_armed = True
        # Hardware writes have a single owner. Do not block the control loop on DDS.
        if self.dry_run or self._tx_thread is None:
            self._write_lowcmd_once()
        elif not self._tx_thread.is_alive():
            self._latch_fault("tx_thread_stopped")
        elif time.monotonic() - (self.last_success_sec or self._first_command_sec) > self.cmd_watchdog_timeout_sec:
            self._latch_fault("tx_stalled")

    def enter_damping_and_hold(self, duration_sec: float = 0.5) -> int:
        """Attempt a damping hold. Return the number of writes accepted locally."""
        with self._lock:
            self._damping_latched = True
        self._tx_stop_evt.set()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=0.5)
            if self._tx_thread.is_alive():
                self._latch_fault("tx_blocked_during_shutdown")
                return 0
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
            try:
                self._write_lowcmd_once()
            except Exception as exc:
                self._latch_fault(f"damping_tx_exception({type(exc).__name__})")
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

def _load_onnxruntime_generator_fns(enc_onnx: Path, den_onnx: Path, use_depth: bool = False):
    import onnxruntime as ort  # type: ignore

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    enc_sess = ort.InferenceSession(str(enc_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    den_sess = ort.InferenceSession(str(den_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    if use_depth:
        def _encode(depth_img: np.ndarray, nobs_flat: np.ndarray) -> np.ndarray:
            return enc_sess.run(
                ["cond"],
                {
                    "depth_img": np.asarray(depth_img, dtype=np.float32),
                    "nobs_flat": np.asarray(nobs_flat, dtype=np.float32),
                },
            )[0]
    else:
        def _encode(nobs_flat: np.ndarray) -> np.ndarray:
            return enc_sess.run(["cond"], {"nobs_flat": np.asarray(nobs_flat, dtype=np.float32)})[0]

    ts_dtype = np.int64
    for inp in den_sess.get_inputs():
        if inp.name == "timestep" and "float" in str(inp.type).lower():
            ts_dtype = np.float32
            break

    def _denoise(sample: np.ndarray, timestep: np.ndarray, cond: np.ndarray) -> np.ndarray:
        return den_sess.run(
            ["eps_pred"],
            {
                "sample": np.asarray(sample, dtype=np.float32),
                "timestep": np.asarray(timestep, dtype=ts_dtype),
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
    perception_mode: str = "legacy_pose",
    enable_flow_rtc: bool = False,
    rtc_mode: str = "inpaint",
    rtc_delay_50hz: int = 1,
    rtc_overlap_steps: int = 4,
):
    is_e2e_depth = str(perception_mode).lower() == "e2e_depth"
    meta_path = export_dir / "tracker_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not math.isclose(float(meta.get("soft_limit_factor", 0.90)), soft_limit_factor):
            raise ValueError("Configured soft limits differ from the exported tracker metadata")
    elif tracker_ckpt is not None:
        from scripts.sim2sim.policy_runner import load_tracker_checkpoint
        from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params

        b = load_tracker_checkpoint(tracker_ckpt, device="cpu")
        ap = build_g1_actuator_params(b.joint_names, soft_limit_factor=float(soft_limit_factor), device="cpu")
        c_img = max(1, int(getattr(b.policy, "depth_in_channels", 1)))
        meta = {
            "policy_arch": getattr(b.policy, "policy_arch", "enc_dec"),
            "history_len": int(getattr(b.policy, "history_len", 10 if is_e2e_depth else 5)),
            "depth_in_channels": c_img,
            "depth_shape": [c_img, 58, 87],
            "depth_stack_stride": int(getattr(b.policy, "depth_stack_stride", 4)),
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

    history_len = int(meta.get("history_len", 10 if is_e2e_depth else 5))
    depth_shape_meta = meta.get("depth_shape", [1, 58, 87])
    depth_in_channels = max(
        1,
        int(
            meta.get(
                "depth_in_channels",
                depth_shape_meta[0] if isinstance(depth_shape_meta, (list, tuple)) and len(depth_shape_meta) >= 3 else 1,
            )
        ),
    )
    trk_stem = "depth_tracker_58x87" if is_e2e_depth else "tracker_510d"
    trk_eng = export_dir / f"{trk_stem}_fp16.engine"
    trk_onnx = export_dir / f"{trk_stem}.onnx"
    trk_jit = export_dir / f"{trk_stem}.jit.pt"
    tracker_fn = None

    if is_e2e_depth and trk_eng.is_file():
        trt_trk = TensorRT85EngineWrapper(trk_eng)
        tracker_fn = lambda d, c, p: trt_trk.run(
            {
                "depth_img": np.asarray(d, dtype=np.float32).reshape(1, depth_in_channels, 58, 87),
                "cmd_36": np.asarray(c, dtype=np.float32).reshape(1, 36),
                "proprio_hist": np.asarray(p, dtype=np.float32).reshape(1, -1),
            }
        )["raw_action"][0]
    elif trk_onnx.is_file():
        try:
            tracker_fn = (
                load_onnxruntime_depth_tracker_fn(trk_onnx, num_threads=2)
                if is_e2e_depth
                else load_onnxruntime_tracker_fn(trk_onnx, num_threads=2)
            )
        except ImportError:
            tracker_fn = None

    if tracker_fn is None and trk_jit.is_file() and tracker_ckpt is None:
        import torch

        jit_trk = torch.jit.load(str(trk_jit), map_location="cpu").eval()
        if is_e2e_depth:
            tracker_fn = lambda d, c, p: jit_trk(
                torch.as_tensor(d, dtype=torch.float32).view(1, depth_in_channels, 58, 87),
                torch.as_tensor(c, dtype=torch.float32).view(1, 36),
                torch.as_tensor(p, dtype=torch.float32).view(1, -1),
            ).detach().cpu().numpy()[0]
        else:
            tracker_fn = lambda obs_510: jit_trk(
                torch.as_tensor(obs_510, dtype=torch.float32).view(1, -1)
            ).detach().cpu().numpy()[0]

    if tracker_fn is None:
        import torch
        from scripts.sim2sim.policy_runner import load_tracker_checkpoint

        ckpt_src = tracker_ckpt or meta.get("ckpt_source")
        trk_b = load_tracker_checkpoint(ckpt_src, device="cpu")
        if is_e2e_depth:
            tracker_fn = lambda d, c, p: trk_b.policy.act_inference(
                torch.as_tensor(d, dtype=torch.float32).view(1, depth_in_channels, 58, 87),
                torch.as_tensor(c, dtype=torch.float32).view(1, 36),
                torch.as_tensor(p, dtype=torch.float32).view(1, -1),
            ).detach().cpu().numpy()[0]
        else:
            tracker_fn = lambda obs_510: trk_b.policy.act_inference(
                torch.from_numpy(obs_510)
            ).detach().cpu().numpy()[0]

    gen_fn = None
    supports_stand = False

    def _wrap_numpy_runtime(runtime):
        def _gen(buf, sd, **kwargs):
            if enable_flow_rtc and kwargs.get("prev_chunk_50hz") is not None and runtime.gen_mode == "flow_matching":
                return runtime.predict_rtc(
                    buf,
                    prev_chunk_50hz=kwargs["prev_chunk_50hz"],
                    exec_advance_50hz=int(kwargs.get("exec_advance_50hz", 20)),
                    rtc_mode=str(kwargs.get("rtc_mode", rtc_mode)),
                    rtc_delay_50hz=int(kwargs.get("rtc_delay_50hz", rtc_delay_50hz)),
                    rtc_overlap_steps=int(kwargs.get("rtc_overlap_steps", rtc_overlap_steps)),
                    seed=sd,
                )
            return runtime.predict(buf, seed=sd)

        _gen.supports_rtc = bool(enable_flow_rtc)
        _gen.depth_in_channels = int(getattr(runtime, "gen_depth_in_channels", 1))
        return _gen
    if enable_generator:
        enc_stem = "depth_gen_obs_encoder" if is_e2e_depth else "generator_obs_encoder"
        norm_npz = export_dir / "generator_norm_cfg.npz"
        enc_eng = export_dir / f"{enc_stem}_fp16.engine"
        den_eng = export_dir / "generator_denoiser_step_fp16.engine"
        enc_onnx = export_dir / f"{enc_stem}.onnx"
        den_onnx = export_dir / "generator_denoiser_step.onnx"
        enc_jit = export_dir / f"{enc_stem}.jit.pt"
        den_jit = export_dir / "generator_denoiser_step.jit.pt"
        if norm_npz.is_file() and enc_eng.is_file() and den_eng.is_file():
            trt_enc = TensorRT85EngineWrapper(enc_eng)
            trt_den = TensorRT85EngineWrapper(den_eng)
            enc_call = (
                (lambda d, x: trt_enc.run({"depth_img": d, "nobs_flat": x})["cond"])
                if is_e2e_depth
                else (lambda x: trt_enc.run({"nobs_flat": x})["cond"])
            )
            np_gen = NumpyDDIMGeneratorRuntime(
                norm_npz,
                encode_fn=enc_call,
                denoise_step_fn=lambda s, t, c: trt_den.run({"sample": s, "timestep": t, "cond": c})["eps_pred"],
            )
            supports_stand = np_gen.supports_stand_start
            gen_fn = _wrap_numpy_runtime(np_gen)
        elif norm_npz.is_file() and enc_onnx.is_file() and den_onnx.is_file():
            try:
                ort_enc, ort_den = _load_onnxruntime_generator_fns(enc_onnx, den_onnx, use_depth=is_e2e_depth)
                np_gen = NumpyDDIMGeneratorRuntime(norm_npz, encode_fn=ort_enc, denoise_step_fn=ort_den)
                supports_stand = np_gen.supports_stand_start
                gen_fn = _wrap_numpy_runtime(np_gen)
            except ImportError:
                gen_fn = None

        if gen_fn is None and norm_npz.is_file() and enc_jit.is_file() and den_jit.is_file() and generator_ckpt is None:
            import torch

            jit_enc = torch.jit.load(str(enc_jit), map_location="cpu").eval()
            jit_den = torch.jit.load(str(den_jit), map_location="cpu").eval()
            enc_call = (
                (
                    lambda d, x: jit_enc(
                        torch.as_tensor(d, dtype=torch.float32),
                        torch.as_tensor(x, dtype=torch.float32),
                    ).detach().cpu().numpy()
                )
                if is_e2e_depth
                else (lambda x: jit_enc(torch.as_tensor(x, dtype=torch.float32)).detach().cpu().numpy())
            )
            np_gen = NumpyDDIMGeneratorRuntime(
                norm_npz,
                encode_fn=enc_call,
                denoise_step_fn=lambda s, t, c: jit_den(
                    torch.as_tensor(s, dtype=torch.float32),
                    torch.as_tensor(t, dtype=torch.float32 if np.issubdtype(np.asarray(t).dtype, np.floating) else torch.long),
                    torch.as_tensor(c, dtype=torch.float32),
                ).detach().cpu().numpy(),
            )
            supports_stand = np_gen.supports_stand_start
            gen_fn = _wrap_numpy_runtime(np_gen)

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
                gen_fn.depth_in_channels = int(getattr(gw, "depth_in_channels", 1))
            else:
                raise FileNotFoundError(
                    "Autonomous Level 4 requires TRT 8.5 `.engine` (or `.onnx` + onnxruntime) in `--export_dir` or `--generator_ckpt`."
                )

    # Warm up before DDS handoff and reject invalid inference outputs.
    for _ in range(2):
        if is_e2e_depth:
            action = tracker_fn(
                np.zeros((1, depth_in_channels, 58, 87), dtype=np.float32),
                np.zeros((1, 36), dtype=np.float32),
                np.zeros((1, history_len * 93), dtype=np.float32),
            )
        else:
            action = tracker_fn(np.zeros((1, 510), dtype=np.float32))
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("Invalid tracker warmup output")
    if gen_fn is not None:
        dummy_gen_buf: dict[str, np.ndarray] = {
            "joint_pos": np.zeros((1, 1, 29), dtype=np.float32),
            "project_gravity": np.array([[[0.0, 0.0, -1.0]]], dtype=np.float32),
            "target_obj_pos_b": np.zeros((1, 1, 3), dtype=np.float32),
            "target_obj_ori_b": np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32),
            "last_command": np.zeros((1, 1, 36), dtype=np.float32),
        }
        if is_e2e_depth:
            gen_depth_c = int(getattr(gen_fn, "depth_in_channels", 1))
            dummy_gen_buf["depth_img"] = np.zeros((1, 1, gen_depth_c, 58, 87), dtype=np.float32)
        else:
            dummy_gen_buf["obj_pos_b"] = np.zeros((1, 1, 3), dtype=np.float32)
            dummy_gen_buf["obj_ori_b"] = np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32)

        def warmup_generator() -> float:
            t0 = time.perf_counter()
            result = gen_fn(dummy_gen_buf, 0)
            if result.shape != (1, 36, 36) or not np.isfinite(result).all():
                raise ValueError("Invalid generator warmup output")
            return time.perf_counter() - t0

        for _ in range(2):
            warmup_generator()
        gen_fn.worker_warmup = warmup_generator

    return meta, tracker_fn, gen_fn, supports_stand


# -----------------------------------------------------------------------------
# Main 50Hz Real-Time Lifecycle Controller
# -----------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unitree G1_edu_u2 ROS-Free 50Hz Onboard Controller (v6.0).")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_YAML), help="Path to `g1edu_u2_v6_onboard.yaml`.")
    p.add_argument("--level", choices=["1_hanging", "2_stand", "3_stand_vision", "4_autonomous"], default="2_stand")
    p.add_argument(
        "--perception_mode",
        choices=["legacy_pose", "e2e_depth"],
        default="legacy_pose",
        help="`legacy_pose`: DepthBoxEstimator + BoxPoseFusionFSM -> 510D; `e2e_depth`: direct 58x87 depth CNN.",
    )
    p.add_argument(
        "--depth_target_age_sec",
        type=float,
        default=0.05,
        help="Fixed-age FrameBuffer lookup delay in `e2e_depth` mode (default: 0.05s = 2-3 control steps).",
    )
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
    p.add_argument("--enable_flow_rtc", action="store_true", help="Opt-in NumPy Flow-Matching RTC for async generator planning.")
    p.add_argument("--rtc_mode", choices=["inpaint"], default="inpaint")
    p.add_argument("--rtc_delay_50hz", type=int, default=1)
    p.add_argument("--rtc_overlap_steps", type=int, default=4)
    p.add_argument("--enable_contact_hysteresis", action="store_true")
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

    is_e2e_depth = args.perception_mode == "e2e_depth"
    meta, tracker_fn, gen_fn, supports_stand = build_inference_backends(
        export_dir,
        args.tracker_ckpt,
        args.generator_ckpt,
        enable_generator=enable_gen,
        soft_limit_factor=soft_limit_factor,
        perception_mode=args.perception_mode,
        enable_flow_rtc=bool(args.enable_flow_rtc),
        rtc_mode=str(args.rtc_mode),
        rtc_delay_50hz=max(0, int(args.rtc_delay_50hz)),
        rtc_overlap_steps=max(0, int(args.rtc_overlap_steps)),
    )
    history_len = int(meta.get("history_len", 10 if is_e2e_depth else 5))
    depth_shape_meta = meta.get("depth_shape", [1, 58, 87])
    depth_in_channels = max(
        1,
        int(
            meta.get(
                "depth_in_channels",
                depth_shape_meta[0] if isinstance(depth_shape_meta, (list, tuple)) and len(depth_shape_meta) >= 3 else 1,
            )
        ),
    )
    depth_stack_stride = max(1, int(meta.get("depth_stack_stride", 4)))

    pol_names = list(meta["joint_names"])
    pol_to_sdk = build_joint_permutation(pol_names, G1_29DOF_SDK_JOINT_NAMES)
    sdk_to_pol = build_joint_permutation(G1_29DOF_SDK_JOINT_NAMES, pol_names)
    def_q_pol = np.asarray(meta["default_joint_pos"], dtype=np.float64)
    scale_pol = np.asarray(meta["action_scale"], dtype=np.float64)
    if scale_pol.shape != (29,) or not np.isfinite(scale_pol).all():
        raise ValueError("Invalid tracker action scales")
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
        perception_mode=args.perception_mode,
        history_len=history_len,
        depth_in_channels=depth_in_channels,
        generator_depth_in_channels=int(getattr(gen_fn, "depth_in_channels", 1)) if gen_fn is not None else 1,
        depth_stack_stride=depth_stack_stride,
        rtc_mode=(str(args.rtc_mode) if args.enable_flow_rtc else "off"),
        rtc_delay_50hz=(max(0, int(args.rtc_delay_50hz)) if args.enable_flow_rtc else -1),
        rtc_overlap_steps=max(0, int(args.rtc_overlap_steps)),
        contact_hysteresis_enabled=bool(args.enable_contact_hysteresis),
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
    if enable_gen and not args.dry_run:
        lio_sock.bind((lio_udp_host, lio_udp_port))
    lio_sock.setblocking(False)

    planner = None
    max_delay = int(rt_yaml.get("max_planner_delay_steps", 4))
    if args.max_steps < 1 or tracker_hz != 50 or runtime.gen_interval < 1:
        raise ValueError("The v6 controller requires 50 Hz and positive step counts")
    if not args.dry_run and (startup_ramp_sec <= 0 or damping_hold_sec <= 0):
        raise ValueError("A positive ramp and damping hold are required for hardware")
    if not args.dry_run and max_delay > 4:
        raise ValueError("Hardware planner deadline exceeds four control periods")
    if not 1 <= max_delay < runtime.act_buf_len - runtime.gen_interval:
        raise ValueError("Insufficient reserve for async Generator")
    if not np.isfinite([*args.target_pos_w, args.target_yaw_deg, tracker_hz, startup_ramp_sec,
                        damping_hold_sec, lio_watchdog_timeout_sec, lio_startup_timeout_sec]).all():
        raise ValueError("Nonfinite target or timing")
    fault = ""
    first_block_ready = False
    camera_streak = 0
    last_good_camera = -math.inf
    previous_action = None
    last_lio_stamp = -math.inf
    camera_timeout = fusion_fsm.max_vision_dropout_steps * control_dt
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
        if enable_gen and gen_fn is not None:
            gen_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="async_gen")
            planner = AsyncPlanner(gen_pool, gen_fn, max_delay, control_dt)
            worker_warmup = getattr(gen_fn, "worker_warmup", None)
            if worker_warmup is not None:
                # Exercise the real worker thread, including the CUDA context, before DDS handoff.
                gen_pool.submit(worker_warmup).result(timeout=10.0)
                warmup_sec = gen_pool.submit(worker_warmup).result(timeout=10.0)
                print(f"[G1 Onboard] Generator worker warmup {warmup_sec * 1000:.1f} ms")
                if not args.dry_run and warmup_sec >= max_delay * control_dt:
                    raise RuntimeError("Generator missed its preflight deadline")
        sdk.connect_lowstate()
        rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

        if enable_cam:
            fov_pair = d435_cfg.get("native_fov_deg", [87.0, 58.0])
            w_cam = int(d435_cfg.get("width", 424))
            h_cam = int(d435_cfg.get("height", 240))
            intr0 = DepthIntrinsics.from_fovy(w_cam, h_cam, fovy_deg=float(fov_pair[1]))
            dep_proc = (
                DepthProcessor(
                    RawDepthIntrinsics(w_cam, h_cam, intr0.fx, intr0.fy, intr0.cx, intr0.cy),
                    policy_camera=DEFAULT_G1_POLICY_CAMERA,
                )
                if is_e2e_depth
                else None
            )
            cam_thread = RealSenseDepthThread(
                width=w_cam,
                height=h_cam,
                fps=int(d435_cfg.get("fps", 30)),
                fovy_deg=float(fov_pair[1]),
                box_estimator=None if is_e2e_depth else box_estimator,
                depth_processor=dep_proc,
            )
            if not is_e2e_depth:
                cam_thread.update_kinematics(kin_st, prev_obj_pos_b=None)
            cam_thread.start()
            time.sleep(0.4)

        if enable_gen and (not args.dry_run):
            last_lio_stamp, T_wlio_mid_init = wait_for_initial_lio_packet(lio_sock, timeout_sec=lio_startup_timeout_sec)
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

        if cam_thread is not None:
            camera_error = camera_fault(cam_thread, time.monotonic(), camera_timeout)
            if camera_error:
                raise RuntimeError(camera_error)
        rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
        if enable_gen and not args.dry_run and time.monotonic() - last_lio_rx_sec >= lio_watchdog_timeout_sec:
            raise RuntimeError("LIO expired before takeover")
        if time.monotonic() - rx_sec > safety_cfg.lowstate_timeout_sec:
            raise RuntimeError("LowState expired before takeover")
        validate_lowstate(q_sdk, qd_sdk, quat_p, gyro_p)

        # Preflight passed -> release MotionSwitcher (if requested), start 250Hz LowCmd TX & begin STARTUP_RAMP!
        sdk.activate_lowcmd(release_motion_switcher=args.release_motion_switcher)
        rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
        proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0])
        kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)
        t_ramp_start = time.monotonic()
        safety.reset(q_sdk, t_ramp_start)
        q_startup0_pol = q_sdk[sdk_to_pol].copy()

        # Grounded modes MUST keep 50Hz Tracker closed-loop balance active during 2.5s `STARTUP_RAMP`
        # (with Generator strictly frozen!) because ankle passive kp=28.5 is <25% of toppling stiffness M*g*h!
        is_grounded_mode = args.level != "1_hanging"
        last_depth_58x87 = np.full((1, 58, 87), 0.5, dtype=np.float32)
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
                obj_z_m=float("nan") if is_e2e_depth else box_rest_z,
                obj_speed_mps=float("nan") if is_e2e_depth else 0.0,
                goal_dist_xy_m=float("nan") if is_e2e_depth else 0.0,
                depth_img=last_depth_58x87 if is_e2e_depth else None,
            )
            runtime.reset(stand_init_obs, initial_fixed_cmd_bfs=runtime.build_stand_cmd_bfs(q_startup0_pol))
            runtime.step_count = 0

        runtime_active = False
        fusion_initialized = False
        hold_safe_stand_no_box = False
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
            packet = read_new_lio(lio_sock, last_lio_stamp) if enable_gen and not args.dry_run else None
            if packet is not None:
                last_lio_stamp, T_wlio_mid = packet
                T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid)
                last_lio_rx_sec = t_tick
            elif args.dry_run and (step_idx % 5 == 0):
                T_W_torso = lio_mapper.map_lio_pose_to_torso_world(T_wlio_mid_init)
                last_lio_rx_sec = t_tick

            if getattr(sdk, "fault_reason", ""):
                fault = sdk.fault_reason
                break
            # 2. Read 500Hz LowState + run 29-DoF NumPy FK (< 0.15 ms)
            rx_sec, q_sdk, qd_sdk, quat_p, gyro_p = sdk.read_state()
            proj_grav = quat_to_rotmat_np(quat_p).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            kin_st = kin_engine.compute_state(q_sdk, project_gravity_pelvis=proj_grav)

            # 3. Publish kinematics snapshot to background camera worker & read latest detection (< 0.02 ms)
            has_new_cam = False
            if is_e2e_depth:
                if cam_thread is not None:
                    seq, dep_58, dep_age = cam_thread.read_depth_at_age(
                        t_tick, target_age_sec=float(args.depth_target_age_sec)
                    )
                    if dep_58 is not None:
                        last_depth_58x87 = dep_58
                        if seq != last_cam_seq:
                            last_cam_seq = seq
                            has_new_cam = True
                        if dep_age < camera_timeout:
                            last_good_camera = t_tick - dep_age
                elif args.dry_run:
                    has_new_cam = True
                    last_good_camera = t_tick
            elif cam_thread is not None:
                prev_hint = fusion_fsm._last_pos_b if fusion_initialized else None
                cam_thread.update_kinematics(kin_st, prev_obj_pos_b=prev_hint)
                seq, det, _ = cam_thread.read_latest_detection()
                if det is not None and seq != last_cam_seq:
                    last_cam_seq = seq
                    has_new_cam = True
                    last_det = det
            elif args.dry_run:
                has_new_cam = True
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
            camera_error = camera_fault(cam_thread, now_ramp_check, camera_timeout) if cam_thread is not None else ""
            if camera_error:
                # Record even a transient stream failure during ramp or Level 3.
                fault = fault or camera_error
            if last_det is not None and last_det.capture_sec is not None:
                if now_ramp_check - last_det.capture_sec >= camera_timeout:
                    last_det = None
                    has_new_cam = False
            if has_new_cam:
                if not fusion_initialized:
                    camera_streak = camera_streak + 1 if valid_start_box(last_det, kin_st, box_cfg) else 0
                if last_det is not None and last_det.valid and last_det.confidence >= 0.35:
                    last_good_camera = last_det.capture_sec if last_det.capture_sec is not None else now_ramp_check
            vision_stale = now_ramp_check - last_good_camera >= camera_timeout
            if vision_stale:
                camera_streak = 0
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
                        obj_z_m=float("nan") if is_e2e_depth else box_rest_z,
                        obj_speed_mps=float("nan") if is_e2e_depth else 0.0,
                        goal_dist_xy_m=float("nan") if is_e2e_depth else 0.0,
                        depth_img=last_depth_58x87 if is_e2e_depth else None,
                    )
                    if previous_action is not None:
                        runtime.advance_after_step(ramp_obs, previous_action, override_next_cmd_bfs=ramp_stand_bfs)
                        runtime.step_count = 0
                    _, q_ramp_target_sdk, previous_action, _, _ = runtime.step(ramp_obs, override_cmd_bfs=ramp_stand_bfs)
                else:
                    q_ramp_target_sdk = def_q_sdk

                safe_cmd = safety.filter_command(
                    now_sec=time.monotonic(),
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
                rem = control_dt - (time.monotonic() - t_tick)
                if rem > 0.0:
                    time.sleep(rem)
                continue

            # Build one observation per tick. The just-read state and previous action
            # belong to the same history update, as in the post-physics simulator.
            if is_e2e_depth:
                t_pos_b, t_quat_b = lio_mapper.project_world_target_to_torso(T_W_torso, target_pos_w, target_quat_w)
                zeros3 = np.zeros(3, dtype=np.float64)
                rt_obs = RuntimeObservation(
                    base_ang_vel=gyro_p,
                    project_gravity=proj_grav,
                    q_pol=q_sdk[sdk_to_pol],
                    qd_pol=qd_sdk[sdk_to_pol],
                    tracker_obj_pos_b=zeros3,
                    tracker_obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
                    gen_obj_pos_b=zeros3,
                    gen_obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    target_obj_pos_b=t_pos_b,
                    target_obj_quat_b=t_quat_b,
                    pelvis_z_m=kin_st.pelvis_height_above_floor_m,
                    max_ankle_z_m=kin_st.max_ankle_height_m,
                    obj_z_m=float("nan"),
                    obj_speed_mps=float("nan"),
                    goal_dist_xy_m=float("nan"),
                    depth_img=last_depth_58x87,
                )
                fsm_state_label = "E2E_DEPTH"
                logged_obj_pos = zeros3.astype(np.float32)
                if enable_gen and not hold_safe_stand_no_box and not runtime.is_safe_standing:
                    reason = ""
                    if fault:
                        reason = fault
                    elif t_tick - last_lio_rx_sec >= lio_watchdog_timeout_sec:
                        reason = "lio_timeout"
                    elif vision_stale:
                        reason = "depth_stream_timeout"
                    if reason:
                        fault = fault or reason
                        if runtime_active:
                            runtime.trigger_safe_stand()
                        else:
                            hold_safe_stand_no_box = True
                            fixed_stand_bfs = runtime.build_stand_cmd_bfs(def_q_pol)
            else:
                if not fusion_initialized:
                    ref_fwd_q = rotmat_to_quat_np(kin_st.R_g_torso.T)
                    if enable_gen and (camera_streak < fusion_fsm.reacquire_vision_frames or vision_stale
                                       or not valid_start_box(last_det, kin_st, box_cfg)):
                        hold_safe_stand_no_box = True
                        fault = "initial_box_unconfirmed"
                        fixed_stand_bfs = runtime.build_stand_cmd_bfs(def_q_pol)
                        print("[G1 Onboard] Box not confirmed, autonomous start refused.")
                    confirmed = last_det is not None and last_det.valid and not hold_safe_stand_no_box
                    fusion_fsm.reset(
                        init_pos_b=last_det.obj_pos_b if confirmed else np.array(
                            [0.60, 0.0, kin_st.z_floor_in_g_torso + box_rest_z]
                        ),
                        init_quat_b=last_det.obj_quat_b if confirmed else ref_fwd_q,
                        ref_forward_quat_b=ref_fwd_q,
                    )
                    if enable_gen:
                        target_quat_w = synchronize_target_quat_c4(raw_target_quat_w, T_W_torso, fusion_fsm._last_quat_b)
                    fusion_initialized = True

                fused = fusion_fsm.update(
                    vision_det=last_det,
                    has_new_vision_frame=has_new_cam,
                    kin=kin_st,
                    contact_intent=float(runtime.current_cmd_36_pol[35]),
                    T_W_torso=T_W_torso,
                    settled=runtime.is_latched and not runtime.is_safe_standing,
                )
                t_pos_b, t_quat_b = lio_mapper.project_world_target_to_torso(T_W_torso, target_pos_w, target_quat_w)
                box_pos_w = T_W_torso[:3, :3] @ fused.tracker_obj_pos_b + T_W_torso[:3, 3]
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
                    goal_dist_xy_m=float(np.linalg.norm(box_pos_w[:2] - target_pos_w[:2])),
                )
                fsm_state_label = fused.state
                logged_obj_pos = fused.tracker_obj_pos_b.astype(np.float32)

                if enable_gen and not hold_safe_stand_no_box and not runtime.is_safe_standing:
                    reason = ""
                    if fault:
                        reason = fault
                    elif t_tick - last_lio_rx_sec >= lio_watchdog_timeout_sec:
                        reason = "lio_timeout"
                    elif fused.state != "BLIND_FK_LOCK" and (vision_stale or fused.vision_lost_timeout):
                        reason = "vision_timeout"
                    elif not runtime_active and not valid_start_box(last_det, kin_st, box_cfg):
                        reason = "box_lost_during_preplan"
                    if reason:
                        fault = fault or reason
                        if runtime_active:
                            runtime.trigger_safe_stand()
                        else:
                            hold_safe_stand_no_box = True
                            fixed_stand_bfs = runtime.build_stand_cmd_bfs(def_q_pol)

            if previous_action is not None:
                if runtime_active:
                    runtime.advance_after_step(
                        rt_obs, previous_action, override_next_cmd_bfs=fixed_stand_bfs, planner=planner
                    )
                else:
                    runtime.advance_after_step(
                        rt_obs, previous_action, override_next_cmd_bfs=runtime.build_stand_cmd_bfs(def_q_pol)
                    )
                    runtime.step_count = 0
            elif not is_grounded_mode:
                runtime.reset(rt_obs, initial_fixed_cmd_bfs=fixed_stand_bfs)

            if not runtime_active:
                if planner is not None and not hold_safe_stand_no_box:
                    if planner.pending is None:
                        seed_cmd = runtime.build_stand_cmd_bfs(rt_obs.q_pol)
                        if runtime._resolve_init_cmd_mode() != "zero_stand":
                            seed_cmd = runtime.build_walk_guide_cmd_bfs(rt_obs.q_pol, rt_obs.gen_obj_pos_b)
                        runtime._init_cmd_exec_hist(seed_cmd)
                        runtime._fill_gen_obs_buffer(rt_obs)
                        planner.request(step_idx, runtime.gen_obs_buffer, runtime.default_seed)
                    result = planner.poll(step_idx, runtime.act_buf_len)
                    if result is not None:
                        runtime.activate_autonomous_from_stand(rt_obs, precomputed_init_plan_bfs=result[1])
                        first_block_ready = True
                        runtime_active = True
                    elif planner.error:
                        hold_safe_stand_no_box = True
                        fixed_stand_bfs = runtime.build_stand_cmd_bfs(def_q_pol)
                else:
                    runtime_active = True
            if planner is not None and planner.error:
                fault = fault or planner.error

            _, q_target_sdk, previous_action, _, _ = runtime.step(
                rt_obs, override_cmd_bfs=fixed_stand_bfs if runtime_active else runtime.build_stand_cmd_bfs(def_q_pol)
            )
            safe_cmd = safety.filter_command(
                now_sec=time.monotonic(),
                last_lowstate_sec=rx_sec,
                q_measured_sdk=q_sdk,
                qd_measured_sdk=qd_sdk,
                proj_grav_pelvis=proj_grav,
                pelvis_height_fk_m=kin_st.pelvis_height_above_floor_m,
                q_policy_target_sdk=q_target_sdk,
                allow_ground_checks=is_grounded_mode,
            )
            sdk.send_command(safe_cmd.q_cmd_sdk, safe_cmd.kp_cmd_sdk, safe_cmd.kd_cmd_sdk)

            logs["t"].append(float(t_tick))
            logs["loop_dt_ms"].append(float((time.monotonic() - t_tick) * 1000.0))
            logs["q_sdk"].append(q_sdk.astype(np.float32))
            logs["q_cmd"].append(safe_cmd.q_cmd_sdk.astype(np.float32))
            logs["obj_pos_b"].append(logged_obj_pos)
            logs["fsm_state"].append(fsm_state_label if runtime_active else "ACTIVE_PREPLAN")
            logs["safety_mode"].append(safe_cmd.mode)

            if safe_cmd.mode == "DAMPING_FAULT":
                print(f"[SAFETY FAULT @ step={step_idx}] Tripped pure damping: {safe_cmd.fault_reason}")
                break

            rem = control_dt - (time.monotonic() - t_tick)
            if rem > 0.0:
                time.sleep(rem)
    except KeyboardInterrupt:
        fault = "operator_interrupt"
        print("[G1 Onboard] Operator Ctrl+C -> entering damping hold before exit.")
    except Exception as exc:
        fault = fault or f"controller_exception({type(exc).__name__})"
        raise
    finally:
        # =====================================================================
        # PHASE 4: attempt the configured damping hold and record any write failures
        # =====================================================================
        damped_frames = sdk.enter_damping_and_hold(duration_sec=damping_hold_sec)
        fault = getattr(sdk, "fault_reason", "") or safety.fault_reason or fault
        if enable_gen and not first_block_ready:
            fault = fault or "no_autonomous_plan_executed"
        elif enable_gen and not args.dry_run and not runtime.is_latched:
            fault = fault or "task_incomplete"
        if damped_frames > 0:
            print(f"[G1 Onboard] {damped_frames} pure-damping (kp=0) writes accepted locally (dry_run={args.dry_run}).")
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
                fault_reason=np.asarray(fault),
                damping_writes=np.asarray(damped_frames),
                write_failures=np.asarray(getattr(sdk, "write_failures", 0)),
                task_latched=np.asarray(runtime.is_latched and not runtime.is_safe_standing),
                planner_requests=np.asarray(planner.requests if planner is not None else 0),
                planner_worker_ms=np.asarray(planner.worker_ms if planner is not None else []),
                planner_delivery_ms=np.asarray(planner.latencies_ms if planner is not None else []),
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

    if fault:
        raise RuntimeError(f"Onboard run aborted: {fault}")


if __name__ == "__main__":
    main()
