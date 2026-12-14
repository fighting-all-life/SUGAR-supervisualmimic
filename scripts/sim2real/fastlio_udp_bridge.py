"""Isolated `FAST-LIO2` <-> Local UDP Bridge & Mid-360 Upside-Down / Self-Crop Utility.

Implements Section 2.1 & Section 3.3 of `docs/G1_ONBOARD_VISION_LIDAR_PLAN.md` (v2.0):
- Runs in a completely separate OS process from the 50Hz `unitree_sdk2` real-time controller.
- Supports BOTH `ROS 1 Noetic` and `ROS 2 Foxy` (auto-detected or `--ros_version {ros1, ros2}`).
- **DDS Domain Guard**: When running under `ROS 2 Foxy`, refuses to start on `ROS_DOMAIN_ID=0`
  unless `ROS_LOCALHOST_ONLY=1` is set, preventing DDS interference with Unitree `LowState/LowCmd`!
- Modes:
  1. `--emit_fastlio_yaml <path>`: Write G1-ready `mid360_g1_onboard.yaml` with official
     `extrinsic_T: [-0.011, -0.02329, 0.04412]`, `extrinsic_est_en: false`, `blind: 0.55`.
  2. `--check_inversion`: Capture 1 raw Livox cloud frame and verify whether ground points sit at
     `z ~ +1.2 m` (confirming physical upside-down `Roll = 180°`).
  3. Default bridge mode: Subscribe to `/Odometry` (`10 Hz`) from `FAST-LIO2` and forward
     `(timestamp_sec, pos_wlio_xyz, quat_wlio_wxyz)` over localhost UDP (`127.0.0.1:28510`),
     plus optional raw pointcloud self/box cropping publisher (`/livox/lidar_cropped`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import struct
import sys

import numpy as np

_FUSION_ROOT = Path(__file__).resolve().parents[2]
if str(_FUSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_FUSION_ROOT))

from scripts.sim2real.depth_box_perception import Mid360WorldMapper  # noqa: E402
from scripts.sim2real.kinematics_np import LIVOX_MID360_EXT_T_IMU, make_se3, quat_to_rotmat_np  # noqa: E402

# Compact binary UDP packet: magic `b"GLIO"` (4B) + float64 timestamp (8B) + 7x float64 (tx,ty,tz, qw,qx,qy,qz) = 68 bytes
UDP_LIO_STRUCT = struct.Struct("<4sd7d")
UDP_LIO_MAGIC = b"GLIO"


def lidar_origin(pos_xyz: np.ndarray, quat_wxyz: np.ndarray, frame: str) -> np.ndarray:
    """UDP always carries the LiDAR pose. The emitted config assumes identity extrinsic_R."""
    if frame == "imu":
        return pos_xyz + quat_to_rotmat_np(quat_wxyz) @ LIVOX_MID360_EXT_T_IMU
    if frame != "lidar":
        raise ValueError("Expected imu or lidar odometry origin")
    return pos_xyz


def pack_lio_udp_packet(timestamp_sec: float, pos_xyz: np.ndarray, quat_wxyz: np.ndarray) -> bytes:
    return UDP_LIO_STRUCT.pack(
        UDP_LIO_MAGIC,
        float(timestamp_sec),
        float(pos_xyz[0]),
        float(pos_xyz[1]),
        float(pos_xyz[2]),
        float(quat_wxyz[0]),
        float(quat_wxyz[1]),
        float(quat_wxyz[2]),
        float(quat_wxyz[3]),
    )


def unpack_lio_udp_packet(raw: bytes) -> tuple[float, np.ndarray] | None:
    """Unpack 68-byte UDP packet into `(timestamp_sec, T_wlio_from_mid_raw 4x4)`."""
    if len(raw) != UDP_LIO_STRUCT.size:
        return None
    vals = UDP_LIO_STRUCT.unpack(raw)
    if vals[0] != UDP_LIO_MAGIC:
        return None
    ts = float(vals[1])
    pos = np.array(vals[2:5], dtype=np.float64)
    quat = np.array(vals[5:9], dtype=np.float64)
    if not np.isfinite(vals[1:]).all() or ts < 0.0 or not 0.9 <= np.linalg.norm(quat) <= 1.1:
        return None
    return ts, make_se3(quat_to_rotmat_np(quat), pos)


def emit_g1_fastlio_config_yaml(
    out_path: str | Path,
    *,
    lid_topic: str = "/livox/lidar",
    blind_radius_m: float = 0.65,
    ros_version: str = "ros1",
) -> Path:
    """Write G1-calibrated `FAST-LIO2` Mid-360 YAML (raw unflipped cloud + raw IMU + `extrinsic_est_en: false`)."""
    tx, ty, tz = (float(x) for x in LIVOX_MID360_EXT_T_IMU)
    content = f"""# Auto-generated FAST-LIO2 configuration for Unitree G1_edu_u2 (Livox Mid-360)
# IMPORTANT: Keep BOTH raw Livox pointcloud and built-in IMU in raw sensor frame (do NOT flip cloud alone in driver!).
common:
  lid_topic: "{lid_topic}"            # KISS direct Livox CustomMsg topic (near-field torso/box filtered via blind={blind_radius_m:.2f}m)
  imu_topic: "/livox/imu"
  time_sync_en: false
  time_offset_lidar_to_imu: 0.0

preprocess:
  lidar_type: 1                       # 1 for Livox CustomMsg
  scan_line: 4
  blind: {float(blind_radius_m):.2f}                         # Crop near-field head/shoulder/chest-held-box reflections (< 0.65m)

mapping:
  acc_cov: 0.1
  gyr_cov: 0.1
  b_acc_cov: 0.0001
  b_gyr_cov: 0.0001
  fov_degree: 360.0
  det_range: 60.0
  extrinsic_est_en: false             # Locked to official Mid-360 CAD LiDAR->IMU offset
  extrinsic_T: [{tx:.5f}, {ty:.5f}, {tz:.5f}]
  extrinsic_R: [1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0]

publish:
  path_en: false
  scan_publish_en: false
  dense_publish_en: false
  scan_bodyframe_pub_en: false
"""
    if ros_version == "ros2":
        import textwrap

        content = "/**:\n  ros__parameters:\n" + textwrap.indent(content, "    ")
    elif ros_version != "ros1":
        raise ValueError(f"Unknown ROS version {ros_version}")
    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def _assert_ros2_dds_isolated() -> None:
    domain_id = os.environ.get("ROS_DOMAIN_ID", "0").strip()
    localhost_only = os.environ.get("ROS_LOCALHOST_ONLY", "0").strip()
    if domain_id in ("", "0") and localhost_only != "1":
        raise RuntimeError(
            "SAFETY BLOCK: Unitree internal `unitree_sdk2` uses DDS Domain 0! "
            "Before launching ROS 2 Foxy perception nodes, export `ROS_DOMAIN_ID=42` "
            "(and/or `ROS_LOCALHOST_ONLY=1`) so ROS 2 DDS never collides with LowState/LowCmd."
        )


def _run_ros2_foxy_bridge(args: argparse.Namespace) -> None:
    _assert_ros2_dds_isolated()
    import rclpy  # type: ignore
    from nav_msgs.msg import Odometry  # type: ignore

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dst = (args.udp_host, int(args.udp_port))
    rclpy.init()
    node = rclpy.create_node("g1_fastlio_udp_bridge")

    def _odom_cb(msg: Odometry) -> None:
        ts = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)
        if not np.isfinite(ts) or ts <= 0.0:
            return  # No synthetic freshness for missing source stamps.
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        quat = np.array([q.w, q.x, q.y, q.z], dtype=np.float64)
        pos = lidar_origin(np.array([p.x, p.y, p.z]), quat, args.odom_frame)
        pkt = pack_lio_udp_packet(ts, pos, quat)
        sock.sendto(pkt, dst)

    node.create_subscription(Odometry, args.odom_topic, _odom_cb, 10)
    print(f"[FAST-LIO2 ROS2 Foxy Bridge] Forwarding {args.odom_topic} -> udp://{dst[0]}:{dst[1]}")
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _run_ros1_noetic_bridge(args: argparse.Namespace) -> None:
    import rospy  # type: ignore
    from nav_msgs.msg import Odometry  # type: ignore

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dst = (args.udp_host, int(args.udp_port))
    rospy.init_node("g1_fastlio_udp_bridge", anonymous=True)

    def _odom_cb(msg: Odometry) -> None:
        ts = float(msg.header.stamp.to_sec())
        if not np.isfinite(ts) or ts <= 0.0:
            return  # No synthetic freshness for missing source stamps.
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        quat = np.array([q.w, q.x, q.y, q.z], dtype=np.float64)
        pos = lidar_origin(np.array([p.x, p.y, p.z]), quat, args.odom_frame)
        pkt = pack_lio_udp_packet(ts, pos, quat)
        sock.sendto(pkt, dst)

    rospy.Subscriber(args.odom_topic, Odometry, _odom_cb, queue_size=10)
    print(f"[FAST-LIO2 ROS1 Noetic Bridge] Forwarding {args.odom_topic} -> udp://{dst[0]}:{dst[1]}")
    rospy.spin()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone FAST-LIO2 -> UDP bridge for Unitree G1_edu_u2.")
    p.add_argument("--ros_version", choices=["auto", "ros1", "ros2"], default="auto")
    p.add_argument("--odom_frame", choices=["imu", "lidar"], default="lidar",
                   help="Odometry origin. Use imu for upstream FAST-LIO body odometry.")
    p.add_argument("--odom_topic", type=str, default="/Odometry")
    p.add_argument("--udp_host", type=str, default="127.0.0.1")
    p.add_argument("--udp_port", type=int, default=28510)
    p.add_argument("--emit_fastlio_yaml", type=str, default=None, help="Write calibrated FAST-LIO2 Mid-360 YAML and exit.")
    p.add_argument("--check_inversion_npy", type=str, default=None, help="Verify upside-down Roll=180° from a saved `(N,3)` raw pointcloud `.npy`.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    mode = args.ros_version
    if mode == "auto":
        mode = "ros2" if os.environ.get("ROS_VERSION") == "2" or os.environ.get("ROS_DISTRO") == "foxy" else "ros1"
    if args.emit_fastlio_yaml:
        out = emit_g1_fastlio_config_yaml(args.emit_fastlio_yaml, ros_version=mode)
        print(f"[FAST-LIO2 Config] Wrote G1 Mid-360 config -> {out}")
        return

    if args.check_inversion_npy:
        pts = np.load(args.check_inversion_npy)
        rep = Mid360WorldMapper.check_raw_pointcloud_upside_down(pts)
        print(json.dumps(rep, indent=2))
        return

    if mode == "ros2":
        _run_ros2_foxy_bridge(args)
    else:
        _run_ros1_noetic_bridge(args)


if __name__ == "__main__":
    main()
