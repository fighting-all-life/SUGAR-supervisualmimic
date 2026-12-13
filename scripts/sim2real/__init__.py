""" Onboard Unitree G1 (`G1_edu_u2`) Sim-to-Real & Virtual-Sensor Verification Package.

Modules:
- `kinematics_np`           : Zero-PyTorch/ROS NumPy 29-DoF forward kinematics, gravity alignment, leg floor height,
                              bilateral palm FK box estimator, and sensor extrinsics (`d435_link`, `mid360_link`).
- `depth_box_perception`    : Zero-tag pure-depth 3D box pose estimator (top-face minAreaRect + L-shape fallback),
                              zero-tool ground-plane RANSAC extrinsic checker, and Mid-360 LIO frame mapper.
- `pose_fusion_fsm`         : 50Hz blind-zone state machine (`VISION_TRACK` <-> `BLIND_FK_LOCK` <-> `RELEASE_HOLD`)
                              with C4 yaw continuity and split Tracker/Generator filtering.
- `policy_runtime`          : Shared `PolicyRuntime` glue layer (used identically by MuJoCo Sim2Sim and G1 onboard)
                              with async Generator phase alignment and in-loop `TRACKER_SAFE_STAND`.
- `generator_numpy_runtime` : Pure-NumPy `LinearNormalizer` + 16-step `DDIMScheduler` + 10->50Hz linear interpolation.
- `export_onboard_models`   : Export `tracker.pt` & `generator.ckpt` to ONNX (opset 17) + TRT 8.5 build scripts.
- `safety_guard`            : Asymmetric tilt guard (forward pitch 95 deg), soft limits, watchdogs, damping fallback.
- `deploy_g1_onboard`       : ROS-free 50Hz real-time onboard control process (`unitree_sdk2` + staged Level 1-4).
- `fastlio_udp_bridge`      : Standalone ROS 1 Noetic / ROS 2 Foxy isolated bridge for `FAST-LIO2` -> 10Hz UDP pose.
"""

from __future__ import annotations

