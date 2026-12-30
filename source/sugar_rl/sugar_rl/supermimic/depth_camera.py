"""Analytical 6-DoF Ray-Box + G1-Capsule Depth Camera & RealSense D435i Noise Engine.

Adapted from SuperVisualMimic (`terrain/depth.py` & `terrain/depth_noise.py`) for
dynamic 6-DoF object manipulation (Unitree G1 `d435_link`, 58x87):
  - Zero OpenGL / IsaacLab renderer overhead: single-kernel fused closed-form PyTorch
    ray-OBB (arbitrary 3D rotation), ground plane, random clutter boxes, and G1 limb
    self-occlusion capsules — zero intermediate `(B, R, 3)` DRAM materialization.
  - Consumes `FKResult` directly from `FastTreeKinematics`, enabling real-time depth synthesis
    at every step of 32-step World-Model BPTT imagination AND on-the-fly during Generator training
    with zero offline depth-image storage.
  - Includes `DepthPoseRing` for compact lagged + Zero-Order-Hold (ZOH) depth delivery
    matching real 30 Hz D435i transport latency (40-60 ms) at 50 Hz policy rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .rotations import mat_mul, mat_vec, quat_from_euler_xyz, quat_to_rotmat
from .urdf_kinematics import FKResult

_NO_HIT: float = 1.0e3
EPISODE_NOISE_DIM: int = 7  # [shift_x, shift_y, shift_z, roll, pitch, yaw, depth_offset] in (-1, 1)

# Sobel & hole thresholds matching SuperVisualMimic / PHP D435i model
_EDGE: float = 1.0
_FAR_EDGE: float = 0.6
_BACKGROUND: float = 2.5
_BORDER: int = 3
_HOLE_RANGE: tuple[float, float] = (0.20, 2.00)
_HOLE_LATTICE: tuple[int, int] = (4, 5)


@dataclass(frozen=True)
class DepthNoiseCfg:
    """RealSense D435i depth degradation parameters (matching SuperVisualMimic / PHP)."""

    enabled: bool = True
    pixel_std: float = 0.03
    offset_std: float = 0.03
    edge_shuffle: float = 0.90
    edge_dropout: float = 0.70
    hole_share: float = 0.013
    mount_shift: float = 0.025
    mount_tilt: tuple[float, float, float] = (
        math.radians(2.5),
        math.radians(3.0),
        math.radians(2.5),
    )


@dataclass(frozen=True)
class G1DepthCameraCfg:
    """Unitree G1 head RealSense D435i native depth frustum (`87°x58°` -> `58x87`)."""

    # Exact URDF `d435_link` mount relative to `torso_link` (`g1_29dof_rev_1_0_with_rubber_hand.urdf`)
    mount_pos: tuple[float, float, float] = (0.05762, 0.01753, 0.42987)
    mount_pitch_rad: float = 0.8307767239493009  # 47.6 deg downward tilt (matches scene_builder.py)
    height: int = 58
    width: int = 87
    # Native D435i depth FOV (`fovy=58 deg`, aspect `424/240 -> 88.2 deg H`) projected to `58x87`
    # `fy = 58 / (2 * tan(29 deg)) = 52.317`, `fx = fy * (87 / 58) / (424 / 240) = 44.420` (or `45.844` for 87 deg H)
    focal: tuple[float, float] = (45.844, 52.317)
    center: tuple[float, float] = (43.5, 29.0)
    near: float = 0.28
    far: float = 3.00
    sees_robot: bool = True
    num_bg_boxes: int = 3
    box_size_rand_scale: float = 0.15
    nominal_box_size_xyz: tuple[float, float, float] = (0.34, 0.30, 0.28)
    noise: DepthNoiseCfg = field(default_factory=DepthNoiseCfg)


def _image_offset_from_ep_noise(episode_noise: Tensor) -> Tensor:
    return math.sqrt(2.0) * torch.erfinv(episode_noise[:, 6].clamp(-0.999999, 0.999999))


class DepthNoise(nn.Module):
    """D435i depth noise (Sobel edge shuffle/dropout, smooth bicubic holes, Gaussian + episode offset)."""

    _sobel: Tensor
    _inner: Tensor
    _rows: Tensor
    _cols: Tensor

    def __init__(self, cfg: DepthNoiseCfg, far: float, image_shape: tuple[int, int]) -> None:
        super().__init__()
        self.cfg = cfg
        self._far = float(far)
        height, width = int(image_shape[0]), int(image_shape[1])

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        kernels = torch.stack([sobel_x, sobel_x.T]).unsqueeze(1)
        self.register_buffer("_sobel", kernels, persistent=False)

        inner = torch.zeros((height, width), dtype=torch.bool)
        inner[_BORDER:-_BORDER, _BORDER:-_BORDER] = True
        self.register_buffer("_inner", inner, persistent=False)
        self.register_buffer("_rows", torch.arange(height, dtype=torch.long).view(1, height, 1), persistent=False)
        self.register_buffer("_cols", torch.arange(width, dtype=torch.long).view(1, 1, width), persistent=False)

        self._hole_level = -math.inf
        if cfg.hole_share > 0.0:
            gen = torch.Generator().manual_seed(0)
            lattice = torch.randn(4096, 1, *_HOLE_LATTICE, generator=gen)
            field_img = F.interpolate(lattice, size=image_shape, mode="bicubic", align_corners=True)
            self._hole_level = float(torch.quantile(field_img.flatten()[::16], cfg.hole_share).item())

    def forward(self, depth: Tensor, offset: Tensor) -> Tensor:
        """Apply realistic D435i noise to `depth (B, H, W)` in metres with episode `offset (B,)`."""
        cfg, far = self.cfg, self._far
        batch, height, width = depth.shape
        device = depth.device
        grad = F.conv2d(depth.unsqueeze(1), self._sobel, padding=1).norm(dim=1)
        chance = torch.rand_like(depth)

        # Edge pixels swap with random 3x3 neighbour
        swaps = (grad > _EDGE) & self._inner & (chance < cfg.edge_shuffle)
        swaps = F.max_pool2d(swaps.float().unsqueeze(1), 3, stride=1, padding=1) > 0.0
        rows = (self._rows + torch.randint(-1, 2, depth.shape, device=device)) % height
        cols = (self._cols + torch.randint(-1, 2, depth.shape, device=device)) % width
        neighbour = depth.flatten(1).gather(1, (rows * width + cols).flatten(1))
        depth = torch.where(swaps.squeeze(1), neighbour.view_as(depth), depth)

        # Background edges & smooth bicubic blobs report `far` (invalid reading)
        reach = F.max_pool2d(depth.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
        at_bg = (grad > _FAR_EDGE) & self._inner & (reach > _BACKGROUND)
        lost = at_bg & (chance < cfg.edge_dropout)
        lattice = torch.randn(batch, 1, *_HOLE_LATTICE, device=device)
        blob = F.interpolate(lattice, size=(height, width), mode="bicubic", align_corners=True).squeeze(1)
        in_range = (depth > _HOLE_RANGE[0]) & (depth < _HOLE_RANGE[1])
        lost = lost | ((blob < self._hole_level) & in_range)
        depth = torch.where(lost, far, depth)

        depth = depth + torch.randn_like(depth) * cfg.pixel_std
        return depth + (offset * cfg.offset_std).view(batch, 1, 1)


def _fused_raycast_scene(
    rays_local: Tensor,      # (R, 3) unit rays in un-tilted torso frame
    ray_cos: Tensor,         # (R,)
    origin_z: Tensor,        # (B, 1)
    cam_z_row: Tensor,       # (B, 3) bottom row of cam_rot
    box_orig_loc: Tensor,    # (B, K, 3) origin in each box frame
    box_dir_mat: Tensor,     # (B, K, 3, 3) R_box^T @ cam_rot
    box_half: Tensor,        # (B, K, 3)
    cap_o_cam: Tensor | None,    # (B, C, 3)
    cap_a_cam: Tensor | None,    # (B, C, 3)
    cap_axis_sq: Tensor | None,  # (B, C)
    cap_axis_orig: Tensor | None,# (B, C)
    cap_c_cyl: Tensor | None,    # (B, C)
    cap_c0_sph: Tensor | None,   # (B, C)
    cap_c1_sph: Tensor | None,   # (B, C)
    near: float,
    far: float,
) -> Tensor:
    """Zero-intermediate fused ray-cast against floor + K 6-DoF OBBs + C G1 limb capsules.

    Every primitive is tested in camera-local coordinates against the tiny shared `(R, 3)` ray
    table so `torch.compile` fuses all K boxes + C capsules into ONE single register-resident
    GPU kernel writing only the final `(B, R)` depth tensor to DRAM.
    """
    rx = rays_local[None, :, 0]  # (1, R)
    ry = rays_local[None, :, 1]
    rz = rays_local[None, :, 2]

    # 1. Floor z = 0
    down = cam_z_row[:, 0:1] * rx + cam_z_row[:, 1:2] * ry + cam_z_row[:, 2:3] * rz
    nearest = torch.where(
        down < -1e-6,
        (-origin_z / down.clamp(max=-1e-6)).clamp(min=0.0),
        _NO_HIT,
    )

    # 2. K 6-DoF Oriented Bounding Boxes (target box + static clutter boxes)
    num_boxes = box_orig_loc.shape[1]
    for k in range(num_boxes):
        ox = box_orig_loc[:, k, 0:1]
        oy = box_orig_loc[:, k, 1:2]
        oz = box_orig_loc[:, k, 2:3]
        hx = box_half[:, k, 0:1]
        hy = box_half[:, k, 1:2]
        hz = box_half[:, k, 2:3]
        m = box_dir_mat[:, k]  # (B, 3, 3)

        dx = m[:, 0, 0:1] * rx + m[:, 0, 1:2] * ry + m[:, 0, 2:3] * rz
        dy = m[:, 1, 0:1] * rx + m[:, 1, 1:2] * ry + m[:, 1, 2:3] * rz
        dz = m[:, 2, 0:1] * rx + m[:, 2, 1:2] * ry + m[:, 2, 2:3] * rz

        inv_x = 1.0 / torch.where(dx.abs() < 1e-9, 1e-9, dx)
        inv_y = 1.0 / torch.where(dy.abs() < 1e-9, 1e-9, dy)
        inv_z = 1.0 / torch.where(dz.abs() < 1e-9, 1e-9, dz)

        tx1, tx2 = (-hx - ox) * inv_x, (hx - ox) * inv_x
        ty1, ty2 = (-hy - oy) * inv_y, (hy - oy) * inv_y
        tz1, tz2 = (-hz - oz) * inv_z, (hz - oz) * inv_z

        ex = torch.minimum(tx1, tx2)
        lx = torch.maximum(tx1, tx2)
        ey = torch.minimum(ty1, ty2)
        ly = torch.maximum(ty1, ty2)
        ez = torch.minimum(tz1, tz2)
        lz = torch.maximum(tz1, tz2)

        enter = torch.maximum(torch.maximum(ex, ey), ez).clamp(min=0.0)
        leave = torch.minimum(torch.minimum(lx, ly), lz)
        nearest = torch.minimum(nearest, torch.where(leave >= enter, enter, _NO_HIT))

    # 3. C Robot Limb Self-Occlusion Capsules (pre-projected into camera frame)
    if (
        cap_o_cam is not None
        and cap_a_cam is not None
        and cap_axis_sq is not None
        and cap_axis_orig is not None
        and cap_c_cyl is not None
        and cap_c0_sph is not None
        and cap_c1_sph is not None
    ):
        num_caps = cap_o_cam.shape[1]
        for ci in range(num_caps):
            ax = cap_a_cam[:, ci, 0:1]
            ay = cap_a_cam[:, ci, 1:2]
            az = cap_a_cam[:, ci, 2:3]
            ox = cap_o_cam[:, ci, 0:1]
            oy = cap_o_cam[:, ci, 1:2]
            oz = cap_o_cam[:, ci, 2:3]

            axis_sq = cap_axis_sq[:, ci : ci + 1]
            axis_orig = cap_axis_orig[:, ci : ci + 1]
            c_cyl = cap_c_cyl[:, ci : ci + 1]
            c0 = cap_c0_sph[:, ci : ci + 1]
            c1 = cap_c1_sph[:, ci : ci + 1]

            axis_dir = ax * rx + ay * ry + az * rz
            orig_dir = ox * rx + oy * ry + oz * rz

            # Cylinder body
            a = axis_sq - axis_dir * axis_dir
            b = axis_sq * orig_dir - axis_orig * axis_dir
            h = b * b - a * c_cyl
            t = (-b - h.clamp(min=0.0).sqrt()) / a.clamp(min=1e-12)
            along = axis_orig + t * axis_dir
            on_side = (h >= 0.0) & (a > 1e-6 * axis_sq) & (t > 0.0) & (along > 0.0) & (along < axis_sq)
            nearest = torch.minimum(nearest, torch.where(on_side, t, _NO_HIT))

            # Start & end cap spheres
            h0 = orig_dir * orig_dir - c0
            r0 = h0.clamp(min=0.0).sqrt()
            m0 = (h0 >= 0.0) & (r0 >= orig_dir)
            nearest = torch.minimum(nearest, torch.where(m0, (-orig_dir - r0).clamp(min=0.0), _NO_HIT))

            end_dir = orig_dir - axis_dir
            h1 = end_dir * end_dir - c1
            r1 = h1.clamp(min=0.0).sqrt()
            m1 = (h1 >= 0.0) & (r1 >= end_dir)
            nearest = torch.minimum(nearest, torch.where(m1, (-end_dir - r1).clamp(min=0.0), _NO_HIT))

    return (nearest * ray_cos[None, :]).clamp(near, far)


# Standalone public helpers retained for unit tests & direct geometric queries
def cast_rays_6dof(
    origin: Tensor,
    directions: Tensor,
    box_pos: Tensor,
    box_rotmat: Tensor,
    box_half: Tensor,
) -> Tensor:
    """Analytical ray intersection against `K` 6-DoF boxes + `z=0` ground plane."""
    down = directions[..., 2]
    nearest = torch.where(
        down < -1e-6,
        (-origin[:, None, 2] / down.clamp(max=-1e-6)).clamp(min=0.0),
        _NO_HIT,
    )
    for k in range(box_pos.shape[1]):
        rel = origin - box_pos[:, k]
        R = box_rotmat[:, k]
        o_loc = torch.bmm(rel.unsqueeze(1), R).squeeze(1)
        d_loc = torch.bmm(directions, R)
        hx, hy, hz = box_half[:, k, 0:1], box_half[:, k, 1:2], box_half[:, k, 2:3]
        inv_x = 1.0 / torch.where(d_loc[..., 0].abs() < 1e-9, 1e-9, d_loc[..., 0])
        inv_y = 1.0 / torch.where(d_loc[..., 1].abs() < 1e-9, 1e-9, d_loc[..., 1])
        inv_z = 1.0 / torch.where(d_loc[..., 2].abs() < 1e-9, 1e-9, d_loc[..., 2])
        tx1, tx2 = (-hx - o_loc[:, 0:1]) * inv_x, (hx - o_loc[:, 0:1]) * inv_x
        ty1, ty2 = (-hy - o_loc[:, 1:2]) * inv_y, (hy - o_loc[:, 1:2]) * inv_y
        tz1, tz2 = (-hz - o_loc[:, 2:3]) * inv_z, (hz - o_loc[:, 2:3]) * inv_z
        enter = torch.maximum(torch.maximum(torch.minimum(tx1, tx2), torch.minimum(ty1, ty2)), torch.minimum(tz1, tz2)).clamp(min=0.0)
        leave = torch.minimum(torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2)), torch.maximum(tz1, tz2))
        nearest = torch.minimum(nearest, torch.where(leave >= enter, enter, _NO_HIT))
    return nearest


def cast_rays_at_capsules(
    origin: Tensor,
    directions: Tensor,
    start: Tensor,
    end: Tensor,
    radius: Tensor,
) -> Tensor:
    """Analytical ray intersection against `C` capsules `(B, C, 3)` + radii `(C,)`."""
    nearest = torch.full(directions.shape[:2], _NO_HIT, dtype=directions.dtype, device=directions.device)
    ox_all, oy_all, oz_all = origin[:, 0:1], origin[:, 1:2], origin[:, 2:3]
    dx, dy, dz = directions[..., 0], directions[..., 1], directions[..., 2]
    for ci in range(start.shape[1]):
        sx, sy, sz = start[:, ci, 0:1], start[:, ci, 1:2], start[:, ci, 2:3]
        ax, ay, az = end[:, ci, 0:1] - sx, end[:, ci, 1:2] - sy, end[:, ci, 2:3] - sz
        ox, oy, oz = ox_all - sx, oy_all - sy, oz_all - sz
        r_sq = radius[ci] * radius[ci]
        axis_sq = ax * ax + ay * ay + az * az
        axis_orig = ax * ox + ay * oy + az * oz
        orig_sq = ox * ox + oy * oy + oz * oz
        axis_dir = ax * dx + ay * dy + az * dz
        orig_dir = ox * dx + oy * dy + oz * dz
        a = axis_sq - axis_dir * axis_dir
        b = axis_sq * orig_dir - axis_orig * axis_dir
        c = axis_sq * orig_sq - axis_orig * axis_orig - r_sq * axis_sq
        h = b * b - a * c
        t = (-b - h.clamp(min=0.0).sqrt()) / a.clamp(min=1e-12)
        along = axis_orig + t * axis_dir
        on_side = (h >= 0.0) & (a > 1e-6 * axis_sq) & (t > 0.0) & (along > 0.0) & (along < axis_sq)
        nearest = torch.minimum(nearest, torch.where(on_side, t, _NO_HIT))
        h0 = orig_dir * orig_dir - (orig_sq - r_sq)
        r0 = h0.clamp(min=0.0).sqrt()
        nearest = torch.minimum(nearest, torch.where((h0 >= 0.0) & (r0 >= orig_dir), (-orig_dir - r0).clamp(min=0.0), _NO_HIT))
        end_dir = orig_dir - axis_dir
        end_sq = orig_sq - 2.0 * axis_orig + axis_sq
        h1 = end_dir * end_dir - (end_sq - r_sq)
        r1 = h1.clamp(min=0.0).sqrt()
        nearest = torch.minimum(nearest, torch.where((h1 >= 0.0) & (r1 >= end_dir), (-end_dir - r1).clamp(min=0.0), _NO_HIT))
    return nearest


def extract_g1_capsules_from_fk(fk_res: FKResult) -> tuple[Tensor, Tensor]:
    """Extract 10 G1 limb capsules `(start, end)` of shape `(B, 10, 3)` directly from `FKResult`.

    Tracked body indices (`SUGAR_TRACKED_BODY_NAMES`):
      1:L_hip, 2:L_knee, 3:L_ankle, 4:R_hip, 5:R_knee, 6:R_ankle,
      8:L_shoulder, 9:L_elbow, 10:L_wrist_yaw, 11:R_shoulder, 12:R_elbow, 13:R_wrist_yaw
    """
    tp = fk_res.tracked_pos_w
    tm = fk_res.tracked_rotmat_w
    hand_tip_loc = torch.tensor([0.135, 0.0, 0.0], dtype=tp.dtype, device=tp.device).view(1, 3)
    l_hand_tip = tp[:, 10] + mat_vec(tm[:, 10], hand_tip_loc.expand(tp.shape[0], -1))
    r_hand_tip = tp[:, 13] + mat_vec(tm[:, 13], hand_tip_loc.expand(tp.shape[0], -1))

    starts = torch.stack(
        [
            tp[:, 8], tp[:, 9], tp[:, 10],   # L arm + hand
            tp[:, 11], tp[:, 12], tp[:, 13], # R arm + hand
            tp[:, 1], tp[:, 2],              # L leg
            tp[:, 4], tp[:, 5],              # R leg
        ],
        dim=1,
    )
    ends = torch.stack(
        [
            tp[:, 9], tp[:, 10], l_hand_tip,
            tp[:, 12], tp[:, 13], r_hand_tip,
            tp[:, 2], tp[:, 3],
            tp[:, 5], tp[:, 6],
        ],
        dim=1,
    )
    return starts, ends


G1_CAPSULE_RADII: tuple[float, ...] = (
    0.052, 0.044, 0.044,  # L arm + hand
    0.052, 0.044, 0.044,  # R arm + hand
    0.068, 0.052,         # L leg
    0.068, 0.052,         # R leg
)


@dataclass
class DepthEpisodeContext:
    """Episode-constant depth camera randomization + static background clutter boxes."""

    episode_noise: Tensor              # (B, 7) in (-1, 1)
    target_box_half: Tensor            # (B, 3) half-extents of the target box
    bg_pos: Tensor | None = None       # (B, K_bg, 3)
    bg_rotmat: Tensor | None = None    # (B, K_bg, 3, 3)
    bg_half: Tensor | None = None      # (B, K_bg, 3)

    def slice_batch(self, idx: slice | Tensor) -> "DepthEpisodeContext":
        return DepthEpisodeContext(
            episode_noise=self.episode_noise[idx],
            target_box_half=self.target_box_half[idx],
            bg_pos=self.bg_pos[idx] if self.bg_pos is not None else None,
            bg_rotmat=self.bg_rotmat[idx] if self.bg_rotmat is not None else None,
            bg_half=self.bg_half[idx] if self.bg_half is not None else None,
        )

    def copy_from_(self, env_ids: Tensor, src: "DepthEpisodeContext") -> None:
        self.episode_noise[env_ids] = src.episode_noise
        self.target_box_half[env_ids] = src.target_box_half
        if self.bg_pos is not None and src.bg_pos is not None:
            self.bg_pos[env_ids] = src.bg_pos
        if self.bg_rotmat is not None and src.bg_rotmat is not None:
            self.bg_rotmat[env_ids] = src.bg_rotmat
        if self.bg_half is not None and src.bg_half is not None:
            self.bg_half[env_ids] = src.bg_half


class DynamicBoxDepthCamera(nn.Module):
    """Zero-renderer analytical D435i depth camera (`58x87`) for 6-DoF CarryBox training & eval."""

    _rays: Tensor
    _ray_cos: Tensor
    _mount_pos: Tensor
    _mount_tilt: Tensor
    _capsule_r_sq: Tensor
    _nom_box_half: Tensor

    def __init__(self, cfg: G1DepthCameraCfg | None = None, compile_kernels: bool = True) -> None:
        super().__init__()
        self.cfg = cfg = cfg or G1DepthCameraCfg()
        self.num_pixels = cfg.height * cfg.width

        # Camera pixel rays: +X along optical axis, +Y left, +Z up (matching SuperVisualMimic & URDF d435_link)
        (fx, fy), (cx, cy) = cfg.focal, cfg.center
        v, u = torch.meshgrid(
            torch.arange(cfg.height, dtype=torch.float32) + 0.5,
            torch.arange(cfg.width, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        rays = torch.stack([torch.ones_like(u), -(u - cx) / fx, -(v - cy) / fy], dim=-1).reshape(-1, 3)
        ray_cos = 1.0 / rays.norm(dim=-1)
        rays = rays * ray_cos[:, None]

        # Rotate rays from optical frame into `torso_link` (pitched downward by `mount_pitch_rad` about +Y)
        c, s = math.cos(cfg.mount_pitch_rad), math.sin(cfg.mount_pitch_rad)
        mount_rot = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float32)

        self.register_buffer("_rays", (rays @ mount_rot.T).contiguous(), persistent=False)
        self.register_buffer("_ray_cos", ray_cos.contiguous(), persistent=False)
        self.register_buffer("_mount_pos", torch.tensor(cfg.mount_pos, dtype=torch.float32), persistent=False)
        self.register_buffer("_mount_tilt", torch.tensor(cfg.noise.mount_tilt, dtype=torch.float32), persistent=False)
        radii = torch.tensor(G1_CAPSULE_RADII, dtype=torch.float32)
        self.register_buffer("_capsule_r_sq", (radii * radii).contiguous(), persistent=False)
        nom_half = [0.5 * float(x) for x in cfg.nominal_box_size_xyz]
        self.register_buffer("_nom_box_half", torch.tensor(nom_half, dtype=torch.float32), persistent=False)

        self._noise = (
            DepthNoise(cfg.noise, cfg.far, (cfg.height, cfg.width))
            if cfg.noise.enabled
            else None
        )
        self._raycast_fn = _fused_raycast_scene
        self._noise_fn = self._noise
        if compile_kernels and hasattr(torch, "compile"):
            self._raycast_fn = torch.compile(_fused_raycast_scene, dynamic=True)
            if self._noise is not None:
                self._noise_fn = torch.compile(self._noise, dynamic=True)

    @torch.no_grad()
    def sample_episode_context(
        self,
        batch_size: int,
        anchor_pos_w: Tensor | None = None,
        obj_pos_w: Tensor | None = None,
        *,
        randomize_box_size: bool = True,
        include_bg: bool = True,
        device: torch.device | str | None = None,
    ) -> DepthEpisodeContext:
        """Sample per-episode camera extrinsics bias, target box size scale, and clutter boxes."""
        dev = torch.device(device) if device is not None else self._rays.device
        ep_noise = torch.rand((batch_size, EPISODE_NOISE_DIM), device=dev) * 2.0 - 1.0

        nom_half = self._nom_box_half.to(dev).unsqueeze(0).expand(batch_size, -1)
        if randomize_box_size and self.cfg.box_size_rand_scale > 0.0:
            s = float(self.cfg.box_size_rand_scale)
            scale = 1.0 + (torch.rand((batch_size, 3), device=dev) * 2.0 - 1.0) * s
            box_half = nom_half * scale
        else:
            box_half = nom_half.clone()

        k_bg = int(self.cfg.num_bg_boxes) if include_bg else 0
        if k_bg <= 0:
            return DepthEpisodeContext(ep_noise, box_half, None, None, None)

        ref_xy = (
            obj_pos_w[:, :2].to(dev)
            if obj_pos_w is not None
            else (anchor_pos_w[:, :2].to(dev) if anchor_pos_w is not None else torch.zeros((batch_size, 2), device=dev))
        )
        angles = torch.rand((batch_size, k_bg), device=dev) * (2.0 * math.pi)
        radii = 1.35 + torch.rand((batch_size, k_bg), device=dev) * 1.45  # 1.35 .. 2.80 m away
        bg_half = torch.stack(
            [
                0.15 + torch.rand((batch_size, k_bg), device=dev) * 0.45,
                0.15 + torch.rand((batch_size, k_bg), device=dev) * 0.45,
                0.20 + torch.rand((batch_size, k_bg), device=dev) * 0.75,
            ],
            dim=-1,
        )
        bg_x = ref_xy[:, 0:1] + radii * torch.cos(angles)
        bg_y = ref_xy[:, 1:2] + radii * torch.sin(angles)
        bg_z = bg_half[..., 2]
        bg_pos = torch.stack([bg_x, bg_y, bg_z], dim=-1)

        yaw = torch.rand((batch_size, k_bg), device=dev) * (2.0 * math.pi)
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        zeros = torch.zeros_like(cy)
        ones = torch.ones_like(cy)
        bg_rotmat = torch.stack(
            [
                torch.stack([cy, -sy, zeros], dim=-1),
                torch.stack([sy, cy, zeros], dim=-1),
                torch.stack([zeros, zeros, ones], dim=-1),
            ],
            dim=-2,
        )
        return DepthEpisodeContext(ep_noise, box_half, bg_pos, bg_rotmat, bg_half)

    @torch.no_grad()
    def render_from_poses(
        self,
        torso_pos_w: Tensor,
        torso_rotmat_w: Tensor,
        obj_pos_w: Tensor,
        obj_rotmat_w: Tensor,
        cap_starts_w: Tensor | None = None,
        cap_ends_w: Tensor | None = None,
        ctx: DepthEpisodeContext | None = None,
        *,
        apply_noise: bool | None = None,
    ) -> Tensor:
        """Render `(B, 1, H, W)` normalized depth images in `[-0.5, +0.5]` from explicit pose tensors."""
        B = obj_pos_w.shape[0]
        dev = obj_pos_w.device
        use_noise = (self._noise is not None) if apply_noise is None else (bool(apply_noise) and self._noise is not None)

        mount_pos = self._mount_pos.to(dev).unsqueeze(0).expand(B, -1)
        cam_rot = torso_rotmat_w  # (B, 3, 3)

        if use_noise and ctx is not None:
            ep_n = ctx.episode_noise.to(dev)
            mount_pos = mount_pos + ep_n[:, 0:3] * float(self.cfg.noise.mount_shift)
            tilt = ep_n[:, 3:6] * self._mount_tilt.to(dev)
            tilt_q = quat_from_euler_xyz(tilt[:, 0], tilt[:, 1], tilt[:, 2])
            tilt_R = quat_to_rotmat(tilt_q)
            cam_rot = mat_mul(torso_rotmat_w, tilt_R)

        origin = torso_pos_w + mat_vec(torso_rotmat_w, mount_pos)  # (B, 3)

        if ctx is not None:
            t_half = ctx.target_box_half.to(dev)
        else:
            t_half = self._nom_box_half.to(dev).unsqueeze(0).expand(B, -1)

        if ctx is not None and ctx.bg_pos is not None and ctx.bg_rotmat is not None and ctx.bg_half is not None:
            box_pos = torch.cat([obj_pos_w.unsqueeze(1), ctx.bg_pos.to(dev)], dim=1)
            box_rot = torch.cat([obj_rotmat_w.unsqueeze(1), ctx.bg_rotmat.to(dev)], dim=1)
            box_half = torch.cat([t_half.unsqueeze(1), ctx.bg_half.to(dev)], dim=1)
        else:
            box_pos = obj_pos_w.unsqueeze(1)
            box_rot = obj_rotmat_w.unsqueeze(1)
            box_half = t_half.unsqueeze(1)

        # Precompute box transforms in `(B, K, 3, 3)` & `(B, K, 3)` (~150 KB!)
        box_rot_T = box_rot.transpose(-1, -2)
        box_orig_loc = torch.matmul(box_rot_T, (origin.unsqueeze(1) - box_pos).unsqueeze(-1)).squeeze(-1)
        box_dir_mat = torch.matmul(box_rot_T, cam_rot.unsqueeze(1))

        # Precompute robot limb capsules in camera-local frame (~120 KB!)
        cap_o_cam = cap_a_cam = cap_axis_sq = cap_axis_orig = cap_c_cyl = cap_c0_sph = cap_c1_sph = None
        if self.cfg.sees_robot and cap_starts_w is not None and cap_ends_w is not None:
            cam_rot_T = cam_rot.transpose(-1, -2).unsqueeze(1)  # (B, 1, 3, 3)
            cap_a_cam = torch.matmul(cam_rot_T, (cap_ends_w - cap_starts_w).unsqueeze(-1)).squeeze(-1)
            cap_o_cam = torch.matmul(cam_rot_T, (origin.unsqueeze(1) - cap_starts_w).unsqueeze(-1)).squeeze(-1)
            r_sq = self._capsule_r_sq.to(dev).unsqueeze(0)  # (1, C)
            cap_axis_sq = (cap_a_cam * cap_a_cam).sum(dim=-1)
            cap_axis_orig = (cap_a_cam * cap_o_cam).sum(dim=-1)
            orig_sq = (cap_o_cam * cap_o_cam).sum(dim=-1)
            end_sq = orig_sq - 2.0 * cap_axis_orig + cap_axis_sq
            cap_c_cyl = cap_axis_sq * orig_sq - cap_axis_orig * cap_axis_orig - r_sq * cap_axis_sq
            cap_c0_sph = orig_sq - r_sq
            cap_c1_sph = end_sq - r_sq

        depth_flat = self._raycast_fn(
            self._rays.to(dev),
            self._ray_cos.to(dev),
            origin[:, 2:3],
            cam_rot[:, 2, :],
            box_orig_loc,
            box_dir_mat,
            box_half,
            cap_o_cam,
            cap_a_cam,
            cap_axis_sq,
            cap_axis_orig,
            cap_c_cyl,
            cap_c0_sph,
            cap_c1_sph,
            float(self.cfg.near),
            float(self.cfg.far),
        )
        depth_img = depth_flat.view(B, self.cfg.height, self.cfg.width)

        if use_noise and self._noise_fn is not None:
            offset = (
                _image_offset_from_ep_noise(ctx.episode_noise.to(dev))
                if ctx is not None
                else torch.zeros(B, device=dev)
            )
            depth_img = self._noise_fn(depth_img, offset)

        norm_img = (depth_img - self.cfg.near) / (self.cfg.far - self.cfg.near) - 0.5
        return norm_img.unsqueeze(1)  # (B, 1, H, W)

    @torch.no_grad()
    def render_from_fk(
        self,
        fk_res: FKResult,
        obj_pos_w: Tensor,
        obj_rotmat_w: Tensor,
        ctx: DepthEpisodeContext | None = None,
        *,
        apply_noise: bool | None = None,
    ) -> Tensor:
        """Render `(B, 1, H, W)` normalized depth images directly from `FKResult`."""
        cap_s, cap_e = extract_g1_capsules_from_fk(fk_res) if self.cfg.sees_robot else (None, None)
        return self.render_from_poses(
            fk_res.anchor_pos_w,
            fk_res.anchor_rotmat_w,
            obj_pos_w,
            obj_rotmat_w,
            cap_s,
            cap_e,
            ctx,
            apply_noise=apply_noise,
        )


class DepthPoseRing:
    """Compact pose ring buffer simulating real 30 Hz D435i transport lag (40-60 ms) + ZOH,
    with optional V2.2 short-horizon temporal frame stacking `(B, stack_frames, H, W)`.

    Stores lightweight pose tensors `(84 floats/env/slot)` so lagged depth synthesis skips
    redundant ray-casts on ZOH steps, plus a compact fp16 image ring when `stack_frames > 1`
    so temporal stacking incurs **zero extra ray-casts** per step.
    """

    def __init__(
        self,
        batch_size: int,
        camera: DynamicBoxDepthCamera,
        *,
        lag_min: int = 2,
        lag_max: int = 3,
        zoh_period: int = 2,
        stack_frames: int = 1,
        stack_stride: int = 4,
        device: torch.device | str = "cuda",
    ) -> None:
        self.batch_size = int(batch_size)
        self.camera = camera
        self.lag_min = max(0, int(lag_min))
        self.lag_max = max(self.lag_min, int(lag_max))
        self.zoh_period = max(1, int(zoh_period))
        self.stack_frames = max(1, int(stack_frames))
        self.stack_stride = max(1, int(stack_stride))
        self.img_ring_len = (self.stack_frames - 1) * self.stack_stride + 1
        self.ring_len = self.lag_max + 1
        self.device = torch.device(device)
        H, W = camera.cfg.height, camera.cfg.width

        self._torso_pos = torch.zeros((self.ring_len, self.batch_size, 3), device=self.device)
        self._torso_rot = torch.eye(3, device=self.device).view(1, 1, 3, 3).expand(self.ring_len, self.batch_size, 3, 3).clone()
        self._obj_pos = torch.zeros((self.ring_len, self.batch_size, 3), device=self.device)
        self._obj_rot = torch.eye(3, device=self.device).view(1, 1, 3, 3).expand(self.ring_len, self.batch_size, 3, 3).clone()
        self._cap_s = torch.zeros((self.ring_len, self.batch_size, 10, 3), device=self.device)
        self._cap_e = torch.zeros((self.ring_len, self.batch_size, 10, 3), device=self.device)

        self._head = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self._lag = torch.full((self.batch_size,), self.lag_min, dtype=torch.long, device=self.device)
        self._step_cnt = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self._zoh_phase = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self._needs_render = torch.ones((self.batch_size,), dtype=torch.bool, device=self.device)
        self._cached_img = torch.zeros((self.batch_size, 1, H, W), device=self.device)
        self._batch_idx = torch.arange(self.batch_size, dtype=torch.long, device=self.device)

        if self.stack_frames > 1:
            self._img_ring: Tensor | None = torch.zeros(
                (self.batch_size, self.img_ring_len, H, W), dtype=torch.float16, device=self.device
            )
            self._img_head: Tensor | None = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
            self._img_initialized: Tensor | None = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
            # Chronological oldest -> newest channel offsets (e.g. [8, 4, 0] for C=3, stride=4)
            self._stack_offsets: Tensor | None = torch.tensor(
                [(self.stack_frames - 1 - k) * self.stack_stride for k in range(self.stack_frames)],
                dtype=torch.long,
                device=self.device,
            )
        else:
            self._img_ring = None
            self._img_head = None
            self._img_initialized = None
            self._stack_offsets = None

    @torch.no_grad()
    def get_stacked_depth(self) -> Tensor:
        """Return `(B, stack_frames, H, W)` fp32 depth tensor ordered oldest -> newest."""
        if self.stack_frames <= 1 or self._img_ring is None or self._img_head is None or self._stack_offsets is None:
            return self._cached_img
        slots = (self._img_head.unsqueeze(1) - self._stack_offsets.unsqueeze(0)) % self.img_ring_len  # (B, C)
        return self._img_ring[self._batch_idx.unsqueeze(1), slots].float()

    @torch.no_grad()
    def seed_from_state_history(
        self,
        task: Any,
        hist_states: Tensor,
        ctx: DepthEpisodeContext | None = None,
        *,
        apply_noise: bool | None = None,
        sync_zoh_phase: int | None = None,
    ) -> Tensor:
        """Initialize both pose ring and temporal image stack from true historical states `(B, L, 84)`.

        Populates the temporal stack with true ZOH-quantized past frames `[t - (C-1)*S - lag, ..., t - lag]`
        so `tau=0` in BPTT imagination immediately observes real box velocity and occlusion history.
        """
        B, L, _ = hist_states.shape
        assert B == self.batch_size, f"Expected batch {self.batch_size}, got {B}"
        all_ids = self._batch_idx
        r_len = self.ring_len
        seed_len = min(r_len, L)
        s0 = hist_states[:, -seed_len]
        fk0 = task.run_fk(s0, with_quat=False, with_anchor_quat=False)
        self.reset_envs(
            all_ids,
            fk0,
            s0[:, 71:74],
            quat_to_rotmat(s0[:, 74:78]),
            ctx,
            apply_noise=apply_noise,
            sync_zoh_phase=sync_zoh_phase,
            render_now=False,
        )
        for k_s in range(1, seed_len):
            s_k = hist_states[:, -seed_len + k_s]
            fk_k = task.run_fk(s_k, with_quat=False, with_anchor_quat=False)
            self._head = (self._head + 1) % r_len
            cap_sk, cap_ek = extract_g1_capsules_from_fk(fk_k)
            self._torso_pos[self._head, all_ids] = fk_k.anchor_pos_w
            self._torso_rot[self._head, all_ids] = fk_k.anchor_rotmat_w
            self._obj_pos[self._head, all_ids] = s_k[:, 71:74]
            self._obj_rot[self._head, all_ids] = quat_to_rotmat(s_k[:, 74:78])
            self._cap_s[self._head, all_ids] = cap_sk
            self._cap_e[self._head, all_ids] = cap_ek

        if self.stack_frames <= 1 or self._img_ring is None or self._img_head is None or self._img_initialized is None:
            slot0 = (self._head - self._lag) % r_len
            self._cached_img = self.camera.render_from_poses(
                self._torso_pos[slot0, all_ids],
                self._torso_rot[slot0, all_ids],
                self._obj_pos[slot0, all_ids],
                self._obj_rot[slot0, all_ids],
                self._cap_s[slot0, all_ids],
                self._cap_e[slot0, all_ids],
                ctx,
                apply_noise=apply_noise,
            )
            self._needs_render.fill_(False)
            return self._cached_img

        # Render only ZOH-unique historical ages across `[0 .. img_ring_len - 1]` (e.g. 5 renders for C=3, S=4, ZOH=2)
        step_gap = max(1, min(self.zoh_period, self.stack_stride))
        age_to_slots: dict[int, list[int]] = {}
        for ring_slot in range(self.img_ring_len):
            age = (self.img_ring_len - 1) - ring_slot
            q_age = (age // step_gap) * step_gap
            age_to_slots.setdefault(q_age, []).append(ring_slot)

        latest_img: Tensor | None = None
        for q_age, slots_for_age in sorted(age_to_slots.items(), reverse=True):
            h_idx = (L - 1 - (q_age + self._lag)).clamp(0, L - 1)
            s_q = hist_states[all_ids, h_idx]
            fk_q = task.run_fk(s_q, with_quat=False, with_anchor_quat=False)
            cap_sq, cap_eq = extract_g1_capsules_from_fk(fk_q)
            img_q = self.camera.render_from_poses(
                fk_q.anchor_pos_w,
                fk_q.anchor_rotmat_w,
                s_q[:, 71:74],
                quat_to_rotmat(s_q[:, 74:78]),
                cap_sq,
                cap_eq,
                ctx,
                apply_noise=apply_noise,
            )
            img_q_fp16 = img_q[:, 0].to(torch.float16)
            for s_idx in slots_for_age:
                self._img_ring[:, s_idx] = img_q_fp16
            if q_age == 0:
                latest_img = img_q

        assert latest_img is not None
        self._cached_img = latest_img
        self._img_head.fill_(self.img_ring_len - 1)
        self._img_initialized.fill_(True)
        self._needs_render.fill_(False)
        return self.get_stacked_depth()

    @torch.no_grad()
    def reset_envs(
        self,
        env_ids: Tensor,
        fk_res: FKResult,
        obj_pos_w: Tensor,
        obj_rotmat_w: Tensor,
        ctx: DepthEpisodeContext | None = None,
        *,
        apply_noise: bool | None = None,
        sync_zoh_phase: int | None = None,
        render_now: bool = True,
    ) -> Tensor:
        """Initialize ring slots for `env_ids` (subset or full batch) and render initial frame."""
        if env_ids.numel() == 0:
            return self.get_stacked_depth()
        tp = fk_res.anchor_pos_w
        tr = fk_res.anchor_rotmat_w
        cap_s, cap_e = extract_g1_capsules_from_fk(fk_res)

        # Support passing either full-batch tensors or already-sliced `env_ids` tensors
        if tp.shape[0] == self.batch_size and env_ids.numel() < self.batch_size:
            tp = tp[env_ids]
            tr = tr[env_ids]
            obj_pos_w = obj_pos_w[env_ids]
            obj_rotmat_w = obj_rotmat_w[env_ids]
            cap_s = cap_s[env_ids]
            cap_e = cap_e[env_ids]

        self._torso_pos[:, env_ids] = tp.unsqueeze(0)
        self._torso_rot[:, env_ids] = tr.unsqueeze(0)
        self._obj_pos[:, env_ids] = obj_pos_w.unsqueeze(0)
        self._obj_rot[:, env_ids] = obj_rotmat_w.unsqueeze(0)
        self._cap_s[:, env_ids] = cap_s.unsqueeze(0)
        self._cap_e[:, env_ids] = cap_e.unsqueeze(0)

        self._head[env_ids] = 0
        self._step_cnt[env_ids] = 0
        if self.lag_max > self.lag_min:
            self._lag[env_ids] = torch.randint(self.lag_min, self.lag_max + 1, (env_ids.numel(),), device=self.device)
        else:
            self._lag[env_ids] = self.lag_min
        if sync_zoh_phase is not None:
            self._zoh_phase[env_ids] = int(sync_zoh_phase) % self.zoh_period
        elif self.zoh_period > 1:
            self._zoh_phase[env_ids] = torch.randint(0, self.zoh_period, (env_ids.numel(),), device=self.device)
        else:
            self._zoh_phase[env_ids] = 0

        if self._img_head is not None and self._img_initialized is not None:
            self._img_head[env_ids] = 0
            self._img_initialized[env_ids] = False

        if not render_now:
            self._needs_render[env_ids] = True
            return self.get_stacked_depth()
        ctx_sub = ctx.slice_batch(env_ids) if (ctx is not None and ctx.episode_noise.shape[0] == self.batch_size and env_ids.numel() < self.batch_size) else ctx
        init_img = self.camera.render_from_poses(
            tp, tr, obj_pos_w, obj_rotmat_w, cap_s, cap_e, ctx_sub, apply_noise=apply_noise
        )
        self._cached_img[env_ids] = init_img
        self._needs_render[env_ids] = False
        if self._img_ring is not None and self._img_initialized is not None:
            self._img_ring[env_ids] = init_img.to(torch.float16).expand(-1, self.img_ring_len, -1, -1)
            self._img_initialized[env_ids] = True
        return self.get_stacked_depth()

    @torch.no_grad()
    def _push_img_ring(self, active_mask: Tensor | None = None) -> Tensor:
        if self.stack_frames <= 1 or self._img_ring is None or self._img_head is None or self._img_initialized is None:
            return self._cached_img
        # Any env that just rendered its first valid frame broadcasts it across the stack (zero stale zeros)
        first_valid = (~self._img_initialized) & (~self._needs_render)
        if active_mask is not None:
            first_valid = first_valid & active_mask.bool()
        if bool(first_valid.any().item()):
            fv_idx = torch.nonzero(first_valid, as_tuple=False).squeeze(-1)
            self._img_ring[fv_idx] = self._cached_img[fv_idx].to(torch.float16).expand(-1, self.img_ring_len, -1, -1)
            self._img_head[fv_idx] = 0
            self._img_initialized[fv_idx] = True

        cont = self._img_initialized & (~first_valid)
        if active_mask is not None:
            cont = cont & active_mask.bool()
        if bool(cont.all().item()):
            self._img_head = (self._img_head + 1) % self.img_ring_len
            self._img_ring[self._batch_idx, self._img_head] = self._cached_img[:, 0].to(torch.float16)
        elif bool(cont.any().item()):
            c_idx = torch.nonzero(cont, as_tuple=False).squeeze(-1)
            self._img_head[c_idx] = (self._img_head[c_idx] + 1) % self.img_ring_len
            self._img_ring[c_idx, self._img_head[c_idx]] = self._cached_img[c_idx, 0].to(torch.float16)
        return self.get_stacked_depth()

    @torch.no_grad()
    def step_and_render(
        self,
        fk_res: FKResult,
        obj_pos_w: Tensor,
        obj_rotmat_w: Tensor,
        ctx: DepthEpisodeContext | None = None,
        *,
        apply_noise: bool | None = None,
        batch_sync_zoh: bool = False,
        env_mask: Tensor | None = None,
    ) -> Tensor:
        """Push current poses into ring and return lagged (+ZOH, +optional stack) `(B, C, H, W)` depth images."""
        self._head = (self._head + 1) % self.ring_len
        self._step_cnt += 1
        h = self._head
        b = self._batch_idx

        cap_s, cap_e = extract_g1_capsules_from_fk(fk_res)
        self._torso_pos[h, b] = fk_res.anchor_pos_w
        self._torso_rot[h, b] = fk_res.anchor_rotmat_w
        self._obj_pos[h, b] = obj_pos_w
        self._obj_rot[h, b] = obj_rotmat_w
        self._cap_s[h, b] = cap_s
        self._cap_e[h, b] = cap_e

        refresh: Tensor | None = None
        if self.zoh_period > 1:
            refresh = ((self._step_cnt % self.zoh_period) == self._zoh_phase) | self._needs_render
            if batch_sync_zoh and env_mask is None and not bool(refresh[0].item()) and not bool(self._needs_render.any().item()):
                return self._push_img_ring(env_mask)
        if env_mask is not None:
            refresh = env_mask.bool() if refresh is None else (refresh & env_mask.bool())
        if refresh is not None and not bool(refresh.any().item()):
            return self._push_img_ring(env_mask)

        slot = (h - self._lag) % self.ring_len
        if refresh is None or bool(refresh.all().item()):
            self._cached_img = self.camera.render_from_poses(
                self._torso_pos[slot, b],
                self._torso_rot[slot, b],
                self._obj_pos[slot, b],
                self._obj_rot[slot, b],
                self._cap_s[slot, b],
                self._cap_e[slot, b],
                ctx,
                apply_noise=apply_noise,
            )
            self._needs_render.fill_(False)
            return self._push_img_ring(env_mask)

        # Partial refresh (only envs whose ZOH phase ticks this step)
        idx = torch.nonzero(refresh, as_tuple=False).squeeze(-1)
        s_sub = slot[idx]
        ctx_sub = ctx.slice_batch(idx) if ctx is not None else None
        img_sub = self.camera.render_from_poses(
            self._torso_pos[s_sub, idx],
            self._torso_rot[s_sub, idx],
            self._obj_pos[s_sub, idx],
            self._obj_rot[s_sub, idx],
            self._cap_s[s_sub, idx],
            self._cap_e[s_sub, idx],
            ctx_sub,
            apply_noise=apply_noise,
        )
        self._cached_img[idx] = img_sub
        self._needs_render[idx] = False
        return self._push_img_ring(env_mask)
