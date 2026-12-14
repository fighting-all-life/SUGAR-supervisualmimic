"""Zero-Tag Pure-Depth 3D Box Estimator, Ground-Plane Self-Calibrator & Mid-360 World Mapper.

Implements Sections 3 & 4 of `docs/G1_ONBOARD_VISION_LIDAR_PLAN.md` (v2.0):
1. `DepthBoxEstimator`:
   - Uses native D435i depth stream (`87°x58°`, zero RGB/YOLO/LIO dependency)
   - 500Hz `pelvis IMU + waist FK` gravity alignment & `support-leg FK` floor height
   - Arm capsule/sphere self-occlusion filtering
   - Primary: Top-face slice (`z_above in [0.23, 0.33] m`) Euclidean clustering + 2D `minAreaRect`
     with frustum-clipping inward edge compensation
   - Fallback: Side-face slice (`z_above in [0.04, 0.25] m`) known-size `[0.34, 0.30] m` L-shape /
     single-face camera-facing boundary inward half-thickness offset
2. `calibrate_d435_from_ground_plane`:
   - Zero-tool extrinsic verification comparing RANSAC depth floor plane vs `IMU + leg FK` prediction
3. `Mid360WorldMapper`:
   - Upside-down (`z_ground ~ +1.2m`) check, startup gravity alignment `R_align`, leg-FK `h_0` origin,
     robot/held-box self-point cropping (`blind >= 0.5m` + FK), and 10Hz `T_W_torso -> target_obj_b`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .kinematics_np import (
    LIVOX_MID360_EXT_T_IMU,
    OnboardKinematicsState,
    T_TORSO_MID360_LINK,
    T_TORSO_MID360_RAW_INVERTED,
    build_d435_optical_to_torso,
    gravity_alignment_rotmat,
    invert_se3,
    make_se3,
    rotmat_to_quat_np,
    rpy_to_rotmat_np,
    subtract_frame_transforms_np,
    sugar_rot6d_from_rotmat_np,
)


# -----------------------------------------------------------------------------
# Camera Intrinsics & Depth Deprojection
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class DepthIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fovy(cls, width: int = 424, height: int = 240, fovy_deg: float = 58.0) -> "DepthIntrinsics":
        """Construct pinhole intrinsics matching MuJoCo OpenGL `<camera fovy='58'/>` (424x240 -> 88.2°x58°)."""
        fy = (0.5 * float(height)) / math.tan(0.5 * math.radians(float(fovy_deg)))
        fx = fy
        # OpenGL pixel centers sit at (u + 0.5, v + 0.5), so principal point in 0-based index is (W-1)/2, (H-1)/2
        cx = 0.5 * (float(width) - 1.0)
        cy = 0.5 * (float(height) - 1.0)
        return cls(width=int(width), height=int(height), fx=fx, fy=fy, cx=cx, cy=cy)


def deproject_depth_to_optical_points(
    depth_m: np.ndarray,
    intr: DepthIntrinsics,
    *,
    stride: int = 2,
    min_depth_m: float = 0.25,
    max_depth_m: float = 2.40,
    border_crop_px: int = 3,
) -> np.ndarray:
    """Deproject `depth_m` (H, W) into optical-frame 3D points `(N, 3)` (`+Z` forward, `+X` right, `+Y` down)."""
    H, W = depth_m.shape[:2]
    b = max(0, int(border_crop_px))
    s = max(1, int(stride))
    sub = depth_m[b : H - b : s, b : W - b : s]
    valid = np.isfinite(sub) & (sub >= min_depth_m) & (sub <= max_depth_m)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64)

    vs = np.arange(b, H - b, s, dtype=np.float64)
    us = np.arange(b, W - b, s, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)

    z = sub[valid].astype(np.float64)
    x = (uu[valid] - intr.cx) * z / intr.fx
    y = (vv[valid] - intr.cy) * z / intr.fy
    return np.column_stack([x, y, z])


# -----------------------------------------------------------------------------
# Zero-Tool Ground Plane Extrinsic Self-Check (Section 3.2 / Review Item #10)
# -----------------------------------------------------------------------------

@dataclass
class GroundCalibrationReport:
    valid: bool
    num_inliers: int
    measured_floor_z_in_g_torso: float
    fk_floor_z_in_g_torso: float
    height_error_m: float
    tilt_error_deg: float
    suggested_delta_roll_rad: float
    suggested_delta_pitch_rad: float


def calibrate_d435_from_ground_plane(
    depth_m: np.ndarray,
    intr: DepthIntrinsics,
    kin: OnboardKinematicsState,
    T_torso_from_opt: np.ndarray | None = None,
    *,
    ransac_iters: int = 80,
    inlier_thresh_m: float = 0.015,
    seed: int = 42,
) -> GroundCalibrationReport:
    """Compare RANSAC ground plane from raw depth against 500Hz `pelvis IMU + leg/waist FK` floor prediction."""
    T_t_opt = build_d435_optical_to_torso() if T_torso_from_opt is None else T_torso_from_opt
    pts_opt = deproject_depth_to_optical_points(depth_m, intr, stride=3, min_depth_m=0.35, max_depth_m=2.20)
    if pts_opt.shape[0] < 100:
        return GroundCalibrationReport(False, 0, 0.0, kin.z_floor_in_g_torso, 0.0, 999.0, 0.0, 0.0)

    pts_torso = (pts_opt @ T_t_opt[:3, :3].T) + T_t_opt[:3, 3]
    pts_gt = pts_torso @ kin.R_g_torso.T

    # Candidate ground region: near predicted FK floor height (+/- 12 cm)
    cand_mask = np.abs(pts_gt[:, 2] - kin.z_floor_in_g_torso) < 0.12
    cand = pts_gt[cand_mask]
    if cand.shape[0] < 80:
        return GroundCalibrationReport(False, int(cand.shape[0]), 0.0, kin.z_floor_in_g_torso, 0.0, 999.0, 0.0, 0.0)

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(0, dtype=np.int64)
    n_pts = cand.shape[0]

    for _ in range(ransac_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = cand[idx[0]], cand[idx[1]], cand[idx[2]]
        n_vec = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n_vec))
        if nn < 1e-8:
            continue
        n_vec /= nn
        if n_vec[2] < 0.0:
            n_vec = -n_vec
        if n_vec[2] < 0.85:
            continue
        dists = np.abs((cand - p0) @ n_vec)
        inl = np.flatnonzero(dists < inlier_thresh_m)
        if inl.size > best_inliers.size:
            best_inliers = inl

    if best_inliers.size < 60:
        return GroundCalibrationReport(False, int(best_inliers.size), 0.0, kin.z_floor_in_g_torso, 0.0, 999.0, 0.0, 0.0)

    inl_pts = cand[best_inliers]
    centroid = np.mean(inl_pts, axis=0)
    _, _, vh = np.linalg.svd(inl_pts - centroid, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0.0:
        normal = -normal

    tilt_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(normal[2])))))
    meas_z = float(centroid[2])
    h_err = meas_z - kin.z_floor_in_g_torso
    # Small-angle residual tilt in gravity-aligned torso frame: normal ~ [-d_pitch, d_roll, 1]
    d_pitch = float(math.atan2(normal[0], normal[2]))
    d_roll = float(-math.atan2(normal[1], normal[2]))
    return GroundCalibrationReport(
        valid=True,
        num_inliers=int(best_inliers.size),
        measured_floor_z_in_g_torso=meas_z,
        fk_floor_z_in_g_torso=kin.z_floor_in_g_torso,
        height_error_m=h_err,
        tilt_error_deg=tilt_err_deg,
        suggested_delta_roll_rad=d_roll,
        suggested_delta_pitch_rad=d_pitch,
    )


# -----------------------------------------------------------------------------
# Pure-Depth 3D Box Estimator (Top-Face minAreaRect + L-Shape Fallback)
# -----------------------------------------------------------------------------

@dataclass
class BoxDetectionResult:
    valid: bool
    obj_pos_b: np.ndarray        # (3,) in `torso_link` at capture instant
    obj_quat_b: np.ndarray       # (4,) `wxyz` in `torso_link` at capture instant
    obj_ori_6d: np.ndarray       # (6,) SUGAR column-6D in `torso_link`
    confidence: float            # [0, 1]
    num_cluster_points: int
    mode: str                    # "top_rect" | "side_lshape" | "none"
    R_g_torso_at_capture: np.ndarray | None = None
    capture_sec: float | None = None
    side_rest_center_z_m: float | None = None


def _cluster_2d_points(xy: np.ndarray, radius_m: float = 0.045, min_pts: int = 25) -> list[np.ndarray]:
    """Fast C-level 2D connected-component Euclidean clustering via `cKDTree.sparse_distance_matrix`."""
    n = xy.shape[0]
    if n < min_pts:
        return []
    if n > 1200:
        step = max(1, n // 1200)
        xy = xy[::step]

    tree = cKDTree(xy)
    adj = tree.sparse_distance_matrix(tree, max_distance=float(radius_m), output_type="coo_matrix")
    n_comp, labels = connected_components(adj, directed=False)
    counts = np.bincount(labels, minlength=n_comp)
    return [xy[labels == cid] for cid in np.flatnonzero(counts >= min_pts)]


class DepthBoxEstimator:
    """Zero-tag pure-depth box pose estimator directly in `torso_link` frame (no LIO round-trip)."""

    def __init__(
        self,
        box_dims_xyz: tuple[float, float, float] = (0.34, 0.30, 0.28),
        T_torso_from_opt: np.ndarray | None = None,
        *,
        stride: int = 2,
        arm_filter_radius_m: float = 0.088,
        work_x_range: tuple[float, float] = (0.18, 2.05),
        work_y_limit: float = 0.95,
    ) -> None:
        self.lx = float(box_dims_xyz[0])
        self.ly = float(box_dims_xyz[1])
        self.lz = float(box_dims_xyz[2])
        self.T_torso_opt = build_d435_optical_to_torso() if T_torso_from_opt is None else np.asarray(T_torso_from_opt, dtype=np.float64)
        self.stride = int(stride)
        self.arm_filter_radius_sq = float(arm_filter_radius_m) ** 2
        self.work_x_range = (float(work_x_range[0]), float(work_x_range[1]))
        self.work_y_limit = float(work_y_limit)

    def side_rest_center_z(self, top_height: float, face_xy: np.ndarray) -> float | None:
        """Check both the exposed face and the height before inferring a box on its side."""
        for height, width in ((self.lx, self.ly), (self.ly, self.lx)):
            if abs(top_height - height) > 0.012 or abs(height - self.lz) < 0.015:
                continue
            spans = sorted(cv2.minAreaRect(face_xy.astype(np.float32))[1])
            if max(abs(a - b) for a, b in zip(spans, sorted((width, self.lz)))) <= 0.018:
                return top_height - 0.5 * height
        return None

    def _filter_self_arms_in_torso(self, pts_torso: np.ndarray, arm_spheres_torso: np.ndarray) -> np.ndarray:
        """Remove points belonging to the robot's own arms/wrists/rubber hands + torso chest column."""
        if pts_torso.shape[0] == 0:
            return pts_torso
        # 1. Core torso/pelvis cylinder exclusion (`x < 0.13m` and `|y| < 0.17m`)
        keep = ~((pts_torso[:, 0] < 0.13) & (np.abs(pts_torso[:, 1]) < 0.17))
        pts = pts_torso[keep]
        if pts.shape[0] == 0 or arm_spheres_torso.shape[0] == 0:
            return pts

        # 2. Sphere + forearm segment midpoint exclusion around all arm FK joints/palms
        # Interpolate midpoints along left (0..3, 8) and right (4..7, 9) kinematic chains so forearms don't leak
        centers = [arm_spheres_torso]
        if arm_spheres_torso.shape[0] >= 10:
            l_chain = arm_spheres_torso[[0, 1, 2, 3, 8]]
            r_chain = arm_spheres_torso[[4, 5, 6, 7, 9]]
            centers.append(0.5 * (l_chain[:-1] + l_chain[1:]))
            centers.append(0.5 * (r_chain[:-1] + r_chain[1:]))
        all_c = np.vstack(centers)  # (M, 3)

        diff = pts[:, None, :] - all_c[None, :, :]
        min_d2 = np.min(np.sum(diff * diff, axis=-1), axis=1)
        return pts[min_d2 > self.arm_filter_radius_sq]

    def _fit_known_box_xy(
        self,
        xy: np.ndarray,
        cam_xy_gt: np.ndarray,
        *,
        is_top_face: bool,
    ) -> tuple[np.ndarray, float, float]:
        """Fit known `(lx, ly)` rectangle in gravity-aligned XY plane, compensating partial/frustum occlusion.

        Returns `(center_xy, yaw_rad, score_in_0_1)`.
        """
        pts32 = xy.astype(np.float32)
        (cx_r, cy_r), (w_r, h_r), angle_deg = cv2.minAreaRect(pts32)
        w_max = max(float(w_r), float(h_r))
        w_min = min(float(w_r), float(h_r))

        # Fast path: complete top rectangle cleanly visible!
        if is_top_face and (0.27 <= w_max <= 0.40) and (0.23 <= w_min <= 0.36):
            th_base = math.radians(float(angle_deg))
            # OpenCV `minAreaRect`: `w_r` corresponds to axis `[cos(th), sin(th)]`, `h_r` to `[-sin(th), cos(th)]`
            yaw = th_base if w_r >= h_r else (th_base + 0.5 * math.pi)
            # Refine center with symmetric p2/p98 quantiles along `yaw` so single edge outliers cannot shift center
            c, s = math.cos(yaw), math.sin(yaw)
            u = c * xy[:, 0] + s * xy[:, 1]
            v = -s * xy[:, 0] + c * xy[:, 1]
            uc = 0.5 * float(np.percentile(u, 2.0) + np.percentile(u, 98.0))
            vc = 0.5 * float(np.percentile(v, 2.0) + np.percentile(v, 98.0))
            xc = c * uc - s * vc
            yc = s * uc + c * vc
            size_err = abs(w_max - self.lx) + abs(w_min - self.ly)
            conf = max(0.55, min(1.0, 1.0 - 2.5 * size_err))
            return np.array([xc, yc], dtype=np.float64), yaw, conf

        # Vectorized L-shape / camera-facing boundary inward half-extent search over theta in [0, pi/2)
        thetas = np.linspace(0.0, 0.5 * math.pi, 45, endpoint=False)
        cos_t = np.cos(thetas)  # (K,)
        sin_t = np.sin(thetas)  # (K,)
        U = np.outer(cos_t, xy[:, 0]) + np.outer(sin_t, xy[:, 1])   # (K, N)
        V = np.outer(-sin_t, xy[:, 0]) + np.outer(cos_t, xy[:, 1])  # (K, N)

        u_lo = np.percentile(U, 3.0, axis=1)
        u_hi = np.percentile(U, 97.0, axis=1)
        v_lo = np.percentile(V, 3.0, axis=1)
        v_hi = np.percentile(V, 97.0, axis=1)
        span_u = u_hi - u_lo
        span_v = v_hi - v_lo

        u_cam = cos_t * cam_xy_gt[0] + sin_t * cam_xy_gt[1]
        v_cam = -sin_t * cam_xy_gt[0] + cos_t * cam_xy_gt[1]
        u_mid = 0.5 * (u_lo + u_hi)
        v_mid = 0.5 * (v_lo + v_hi)

        best_loss = 1e9
        best_center = np.array([cx_r, cy_r], dtype=np.float64)
        best_yaw = 0.0

        for assign_idx, (Lu, Lv, yaw_offset) in enumerate(
            ((self.lx, self.ly, 0.0), (self.ly, self.lx, 0.5 * math.pi))
        ):
            # Penalize spans exceeding physical box dimensions + 5cm margin
            over_pen = np.maximum(0.0, span_u - (Lu + 0.045)) + np.maximum(0.0, span_v - (Lv + 0.045))

            # Anchor each axis either by midpoint (if full span >= 85% visible) or from camera-facing edge inward
            full_u = span_u >= 0.86 * Lu
            uc_from_near = np.where(u_cam <= u_mid, u_lo + 0.5 * Lu, u_hi - 0.5 * Lu)
            uc = np.where(full_u, u_mid, uc_from_near)

            full_v = span_v >= 0.86 * Lv
            vc_from_near = np.where(v_cam <= v_mid, v_lo + 0.5 * Lv, v_hi - 0.5 * Lv)
            vc = np.where(full_v, v_mid, vc_from_near)

            if is_top_face:
                # Top-face points lie INSIDE rectangle `|U - uc| <= Lu/2, |V - vc| <= Lv/2` with sharp boundary fit
                out_u = np.maximum(0.0, np.abs(U - uc[:, None]) - 0.5 * Lu)
                out_v = np.maximum(0.0, np.abs(V - vc[:, None]) - 0.5 * Lv)
                loss = np.mean(out_u + out_v, axis=1) + 0.20 * (span_u + span_v) * 0.0 + 2.0 * over_pen
                # Prefer tight bounding area among valid orientations
                loss = loss + 0.15 * (np.maximum(span_u, Lu) * np.maximum(span_v, Lv))
            else:
                # Side-face points lie ON the perimeter `max(|U-uc|-Lu/2, |V-vc|-Lv/2) == 0`
                du = np.abs(np.abs(U - uc[:, None]) - 0.5 * Lu)
                dv = np.abs(np.abs(V - vc[:, None]) - 0.5 * Lv)
                on_u_wall = np.abs(V - vc[:, None]) <= (0.5 * Lv + 0.03)
                on_v_wall = np.abs(U - uc[:, None]) <= (0.5 * Lu + 0.03)
                d_edge = np.minimum(
                    np.where(on_u_wall, du, du + 0.2),
                    np.where(on_v_wall, dv, dv + 0.2),
                )
                # Disambiguate `0.34 vs 0.30` when a full side width is visible
                span_match = np.minimum(np.abs(span_u - Lu), np.abs(span_v - Lv))
                loss = np.mean(d_edge, axis=1) + 0.25 * span_match + 2.0 * over_pen

            k_best = int(np.argmin(loss))
            if float(loss[k_best]) < best_loss:
                best_loss = float(loss[k_best])
                th = float(thetas[k_best])
                c, s = math.cos(th), math.sin(th)
                best_center = np.array(
                    [c * float(uc[k_best]) - s * float(vc[k_best]), s * float(uc[k_best]) + c * float(vc[k_best])],
                    dtype=np.float64,
                )
                best_yaw = th + yaw_offset

        conf = max(0.0, min(0.92, 1.0 - 4.0 * best_loss))
        return best_center, best_yaw, conf

    def detect(
        self,
        depth_m: np.ndarray,
        intr: DepthIntrinsics,
        kin: OnboardKinematicsState,
        *,
        prev_obj_pos_b: np.ndarray | None = None,
    ) -> BoxDetectionResult:
        """Estimate `(obj_pos_b, obj_quat_b, obj_ori_6d)` directly in `torso_link` from a single depth frame."""
        empty = BoxDetectionResult(
            valid=False,
            obj_pos_b=np.zeros(3, dtype=np.float64),
            obj_quat_b=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            obj_ori_6d=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
            confidence=0.0,
            num_cluster_points=0,
            mode="none",
        )

        pts_opt = deproject_depth_to_optical_points(depth_m, intr, stride=self.stride)
        if pts_opt.shape[0] < 35:
            return empty

        pts_torso = (pts_opt @ self.T_torso_opt[:3, :3].T) + self.T_torso_opt[:3, 3]
        pts_torso = self._filter_self_arms_in_torso(pts_torso, kin.arm_sphere_centers_torso)
        if pts_torso.shape[0] < 35:
            return empty

        # Transform into 500Hz gravity-aligned torso frame (+Z strictly vertical up) & compute height above floor
        pts_gt = pts_torso @ kin.R_g_torso.T
        z_above = pts_gt[:, 2] - kin.z_floor_in_g_torso

        in_work = (
            (pts_gt[:, 0] >= self.work_x_range[0])
            & (pts_gt[:, 0] <= self.work_x_range[1])
            & (np.abs(pts_gt[:, 1]) <= self.work_y_limit)
        )
        pts_gt = pts_gt[in_work]
        z_above = z_above[in_work]
        if pts_gt.shape[0] < 30:
            return empty

        # Robot body origin in gravity-aligned torso XY is `(0, 0)` (always behind the front box face even when head pitches 80° over box!)
        ref_origin_xy = np.zeros(2, dtype=np.float64)
        prev_gt = (kin.R_g_torso @ np.asarray(prev_obj_pos_b, dtype=np.float64)) if prev_obj_pos_b is not None else None
        prev_xy_gt = prev_gt[:2] if prev_gt is not None else None

        def _pick_best_cluster_3d(pts_sub: np.ndarray, min_pts: int = 30, max_span: float = 0.52) -> np.ndarray | None:
            if pts_sub.shape[0] < min_pts:
                return None
            if pts_sub.shape[0] > 1400:
                step = max(1, pts_sub.shape[0] // 1400)
                pts_sub = pts_sub[::step]
            tree = cKDTree(pts_sub)
            adj = tree.sparse_distance_matrix(tree, max_distance=0.055, output_type="coo_matrix")
            n_comp, labels = connected_components(adj, directed=False)
            counts = np.bincount(labels, minlength=n_comp)
            clusters_idx = [pts_sub[labels == cid] for cid in np.flatnonzero(counts >= min_pts)]

            valid_c: list[tuple[float, np.ndarray]] = []
            for cl in clusters_idx:
                ext_xy = np.ptp(cl[:, :2], axis=0)
                if float(np.max(ext_xy)) > max_span or float(np.max(ext_xy)) < 0.09:
                    continue
                cen_xy = np.mean(cl[:, :2], axis=0)
                if prev_xy_gt is not None:
                    dist_cost = float(np.linalg.norm(cen_xy - prev_xy_gt))
                    if dist_cost > 0.42:
                        continue
                    score = -dist_cost + 0.0005 * cl.shape[0]
                else:
                    score = float(cl.shape[0]) - 0.15 * float(np.linalg.norm(cen_xy))
                valid_c.append((score, cl))
            if not valid_c:
                return None
            valid_c.sort(key=lambda item: item[0], reverse=True)
            return valid_c[0][1]

        # Track box both on the floor (`z_above in [0.05, 0.34]m`) AND while lifted in mid-air (`z_above` up to `0.95m`)!
        if prev_gt is not None:
            exp_z_above = max(0.5 * self.lz, float(prev_gt[2] - kin.z_floor_in_g_torso))
            z_lo = max(0.045, exp_z_above - 0.5 * self.lz - 0.12)
            z_hi = min(1.05, exp_z_above + 0.5 * self.lz + 0.14)
        else:
            z_lo, z_hi = 0.045, self.lz + 0.08
        cand_pts = pts_gt[(z_above >= z_lo) & (z_above <= z_hi)]
        box_3d = _pick_best_cluster_3d(cand_pts, min_pts=30)
        if box_3d is None and prev_gt is not None:
            # Wide recovery window if box dropped back to floor
            cand_pts = pts_gt[(z_above >= 0.045) & (z_above <= self.lz + 0.08)]
            box_3d = _pick_best_cluster_3d(cand_pts, min_pts=30)
        if box_3d is None:
            return empty

        z_top_95 = float(np.percentile(box_3d[:, 2], 95.0))
        top_slice = box_3d[box_3d[:, 2] >= (z_top_95 - 0.045)]
        if top_slice.shape[0] >= 28:
            is_top = True
            fit_xy = top_slice[:, :2]
            z_center_gt = float(np.median(top_slice[:, 2])) - 0.5 * self.lz
        else:
            is_top = False
            fit_xy = box_3d[:, :2]
            z_center_gt = max(kin.z_floor_in_g_torso + 0.5 * self.lz, z_top_95 - 0.5 * self.lz)

        center_xy_gt, yaw_gt, conf = self._fit_known_box_xy(fit_xy, ref_origin_xy, is_top_face=is_top)
        if prev_gt is None:
            # Startup requires positive evidence for a full grounded box.
            spans = sorted(cv2.minAreaRect(fit_xy.astype(np.float32))[1])
            if (not is_top or abs(z_center_gt - kin.z_floor_in_g_torso - 0.5 * self.lz) > 0.045
                    or max(abs(a - b) for a, b in zip(spans, sorted((self.lx, self.ly)))) > 0.065):
                return empty
        center_gt = np.array([center_xy_gt[0], center_xy_gt[1], z_center_gt], dtype=np.float64)
        R_gt_box = rpy_to_rotmat_np(0.0, 0.0, yaw_gt)

        pos_b = kin.R_g_torso.T @ center_gt
        R_b_box = kin.R_g_torso.T @ R_gt_box
        quat_b = rotmat_to_quat_np(R_b_box)
        ori_6d = sugar_rot6d_from_rotmat_np(R_b_box)

        return BoxDetectionResult(
            valid=True,
            obj_pos_b=pos_b,
            obj_quat_b=quat_b,
            obj_ori_6d=ori_6d,
            confidence=conf,
            num_cluster_points=int(fit_xy.shape[0]),
            mode="top_rect" if is_top else "side_lshape",
            R_g_torso_at_capture=kin.R_g_torso.copy(),
            side_rest_center_z_m=(
                self.side_rest_center_z(z_center_gt + 0.5 * self.lz - kin.z_floor_in_g_torso, fit_xy)
                if is_top and prev_gt is not None else None
            ),
        )


# -----------------------------------------------------------------------------
# Mid-360 / FAST-LIO2 World Coordinate Chain & Self-Point Cropping (Section 3.3)
# -----------------------------------------------------------------------------

class Mid360WorldMapper:
    """Complete `FAST-LIO2` raw frame -> upright ground world `W` (`z_W=0`) -> `torso_link` mapper."""

    def __init__(self, inverted_roll_pi: bool = True) -> None:
        self.inverted_roll_pi = bool(inverted_roll_pi)
        self.T_torso_mid_raw = T_TORSO_MID360_RAW_INVERTED if self.inverted_roll_pi else T_TORSO_MID360_LINK
        self.T_mid_raw_torso = invert_se3(self.T_torso_mid_raw)
        self.T_W_from_Wlio = np.eye(4, dtype=np.float64)
        self.is_calibrated = False
        self.livox_imu_ext_t = LIVOX_MID360_EXT_T_IMU.copy()

    @staticmethod
    def check_raw_pointcloud_upside_down(points_mid_raw: np.ndarray) -> dict[str, float | bool]:
        """Verify physical upside-down (`Roll=180°`) mounting: ground plane appears around `z ~ +1.1..+1.35 m`."""
        pts = np.asarray(points_mid_raw, dtype=np.float64)
        far = pts[np.linalg.norm(pts[:, :2], axis=1) > 1.1]
        if far.shape[0] < 30:
            return {"valid": False, "is_inverted": False, "dominant_ground_z_m": 0.0}
        z_p90 = float(np.percentile(far[:, 2], 90.0))
        z_p10 = float(np.percentile(far[:, 2], 10.0))
        is_inv = (z_p90 > 0.85) and (abs(z_p90) > abs(z_p10) or z_p10 > -0.60)
        return {
            "valid": True,
            "is_inverted": bool(is_inv),
            "dominant_ground_z_m": z_p90 if is_inv else z_p10,
        }

    def calibrate_startup_world(
        self,
        gravity_vec_in_wlio: np.ndarray,
        kin_init: OnboardKinematicsState,
        T_wlio_mid_raw_init: np.ndarray | None = None,
    ) -> np.ndarray:
        """Align `W_lio` (initial IMU frame at ~1.22m height) to level ground world `W` (`+Z_W` up, `z_W=0`, `+X_W` torso fwd)."""
        T_init = np.eye(4, dtype=np.float64) if T_wlio_mid_raw_init is None else np.asarray(T_wlio_mid_raw_init, dtype=np.float64)
        g_lio = np.asarray(gravity_vec_in_wlio, dtype=np.float64).reshape(3)
        up_in_wlio = -g_lio  # World +Z expressed in W_lio

        # Project initial `torso_link` +X forward axis into W_lio so +X_W faces initial robot heading
        T_wlio_torso0 = T_init @ self.T_mid_raw_torso
        torso_fwd_in_wlio = T_wlio_torso0[:3, :3] @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        R_align = gravity_alignment_rotmat(up_in_wlio, forward_hint_in_frame=torso_fwd_in_wlio)

        # Determine initial LiDAR origin height `h_0` above support foot sole via leg/waist FK
        p_torso0_w = R_align @ T_wlio_torso0[:3, 3]
        torso_height_above_floor = -float(kin_init.z_floor_in_g_torso)
        offset_w = np.array(
            [-p_torso0_w[0], -p_torso0_w[1], torso_height_above_floor - p_torso0_w[2]],
            dtype=np.float64,
        )
        self.T_W_from_Wlio = make_se3(R_align, offset_w)
        self.is_calibrated = True
        return self.T_W_from_Wlio.copy()

    def map_lio_pose_to_torso_world(self, T_wlio_from_mid_raw: np.ndarray) -> np.ndarray:
        """Convert 10Hz `FAST-LIO2` raw odometry `T_{W_lio <- mid_raw}` into `T_{W <- torso}`."""
        return self.T_W_from_Wlio @ np.asarray(T_wlio_from_mid_raw, dtype=np.float64) @ self.T_mid_raw_torso

    @staticmethod
    def project_world_target_to_torso(
        T_W_torso: np.ndarray,
        target_pos_w: Sequence[float] | np.ndarray,
        target_quat_w_wxyz: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project fixed world goal `(target_pos_w, target_quat_w)` into `torso_link` `(target_obj_pos_b, target_obj_ori_b)`."""
        torso_pos_w = T_W_torso[:3, 3]
        torso_quat_w = rotmat_to_quat_np(T_W_torso[:3, :3])
        return subtract_frame_transforms_np(
            torso_pos_w,
            torso_quat_w,
            np.asarray(target_pos_w, dtype=np.float64),
            np.asarray(target_quat_w_wxyz, dtype=np.float64),
        )

    def crop_self_and_box_points(
        self,
        points_mid_raw: np.ndarray,
        kin: OnboardKinematicsState | None = None,
        *,
        blind_radius_m: float = 0.55,
        holding_box: bool = False,
    ) -> np.ndarray:
        """Filter out near-field body (`blind >= 0.5m`), robot arms, and held box from Mid-360 scans before LIO."""
        pts = np.asarray(points_mid_raw, dtype=np.float64)
        if pts.shape[0] == 0:
            return pts
        r2 = np.sum(pts[:, :3] ** 2, axis=1)
        keep = r2 >= (float(blind_radius_m) ** 2)
        pts = pts[keep]
        if pts.shape[0] == 0:
            return pts

        # Transform remaining points to `torso_link` to crop lower body/arms/held box envelope
        pts_t = (pts[:, :3] @ self.T_torso_mid_raw[:3, :3].T) + self.T_torso_mid_raw[:3, 3]
        # Exclude robot torso/arms & front carried-box corridor (`x in [-0.25, 0.65], |y| < 0.38, z in [-0.68, 0.35]`)
        # while preserving surrounding floor points (`z_torso ~ -0.79m`) for FAST-LIO2 vertical Z constraint!
        x_max_crop = 0.65 if holding_box else 0.38
        in_self_box = (
            (pts_t[:, 0] >= -0.25)
            & (pts_t[:, 0] <= x_max_crop)
            & (np.abs(pts_t[:, 1]) <= 0.38)
            & (pts_t[:, 2] >= -0.68)
            & (pts_t[:, 2] <= 0.35)
        )
        keep_t = ~in_self_box

        if kin is not None and np.any(keep_t):
            rem_t = pts_t[keep_t]
            diff = rem_t[:, None, :] - kin.arm_sphere_centers_torso[None, :, :]
            arm_hit = np.min(np.sum(diff * diff, axis=-1), axis=1) < (0.11 ** 2)
            idx_kept = np.flatnonzero(keep_t)
            keep_t[idx_kept[arm_hit]] = False

        return pts[keep_t]
