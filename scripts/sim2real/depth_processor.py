"""RealSense D435i -> Policy 58x87 Median-Resampling DepthProcessor & Fixed-Age FrameBuffer.

Ported from SuperVisualMimic (`robot/g1_deploy/depth.py`) and aligned with Unitree G1's
`d435_link` frustum (`G1DepthCameraCfg`: 58x87, near=0.28m, far=3.00m, [-0.5, +0.5]).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class RawDepthIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class TimedDepthFrame:
    stamp: float            # Seconds (monotonic or global hardware timestamp)
    depth: np.ndarray       # (H, W) uint16 or float32
    scale: float = 0.001    # Multiply `depth` by `scale` to obtain metres (1.0 if already float metres)


DEFAULT_G1_POLICY_CAMERA: dict = {
    "height": 58,
    "width": 87,
    "focal": [45.844, 52.317],
    "center": [43.5, 29.0],
    "near": 0.28,
    "far": 3.00,
}


class DepthProcessor:
    """Resamples a real/MuJoCo D435i frame `(H_raw, W_raw)` to the policy's `(58, 87)` pinhole grid
    using per-cell median over valid depth pixels (robust against RealSense speckles/holes).
    """

    def __init__(
        self,
        raw: RawDepthIntrinsics,
        policy_camera: dict | None = None,
        samples: int = 5,
    ) -> None:
        cam = DEFAULT_G1_POLICY_CAMERA if policy_camera is None else policy_camera
        self.near = float(cam["near"])
        self.far = float(cam["far"])
        self.height = int(cam["height"])
        self.width = int(cam["width"])
        (fx, fy) = cam["focal"]
        (cx, cy) = cam["center"]

        across = max(float(raw.fx) / float(fx), float(raw.fy) / float(fy))
        count = int(min(samples, max(1, round(across))))
        inside = (np.arange(count, dtype=np.float64) + 0.5) / float(count)
        v, u, dv, du = np.meshgrid(
            np.arange(self.height, dtype=np.float64),
            np.arange(self.width, dtype=np.float64),
            inside,
            inside,
            indexing="ij",
        )
        cols = np.rint((u + du - float(cx)) / float(fx) * float(raw.fx) + float(raw.cx)).astype(np.int64)
        rows = np.rint((v + dv - float(cy)) / float(fy) * float(raw.fy) + float(raw.cy)).astype(np.int64)

        self._inside = (
            (cols >= 0) & (cols < int(raw.width)) & (rows >= 0) & (rows < int(raw.height))
        ).reshape(self.height * self.width, -1)
        self._index = (
            rows.clip(0, int(raw.height) - 1) * int(raw.width) + cols.clip(0, int(raw.width) - 1)
        ).reshape(self.height * self.width, -1)
        self._shape = (int(raw.height), int(raw.width))
        self.covered = float(self._inside.any(axis=1).mean())

    def metres(self, frame: TimedDepthFrame) -> np.ndarray:
        """Return `(58, 87)` float32 depth in metres clipped to `[near, far]`."""
        if frame.depth.shape[:2] != self._shape:
            raise ValueError(f"Expected depth frame {self._shape}, got {frame.depth.shape[:2]}")
        depth = frame.depth.reshape(-1)[self._index].astype(np.float32) * float(frame.scale)
        known = self._inside & np.isfinite(depth) & (depth > 0.0)
        count = known.sum(axis=1)
        ordered = np.sort(np.where(known, depth, np.inf), axis=1)
        rows = np.arange(len(ordered))
        low = ordered[rows, np.maximum(count - 1, 0) // 2]
        high = ordered[rows, count // 2 - (count == depth.shape[1])]
        median = 0.5 * (low + np.where(count % 2 == 1, low, high))
        reads = (2 * count) > depth.shape[1]
        out = np.where(reads, median, self.far).clip(self.near, self.far)
        return out.reshape(self.height, self.width).astype(np.float32)

    def __call__(self, frame: TimedDepthFrame) -> np.ndarray:
        """Return `(1, 58, 87)` float32 depth normalized to `[-0.5, +0.5]`."""
        m = self.metres(frame)
        norm = (m - self.near) / (self.far - self.near) - 0.5
        return norm[None, :, :].astype(np.float32)


class FrameBuffer:
    """Ring buffer returning the depth frame closest to `now - target_age` (locks hardware latency)."""

    def __init__(self, length: int = 16) -> None:
        self._frames: List[TimedDepthFrame] = []
        self._length = max(1, int(length))

    def append(self, frame: TimedDepthFrame) -> None:
        self._frames.append(frame)
        if len(self._frames) > self._length:
            self._frames = self._frames[-self._length :]

    def extend(self, frames: Sequence[TimedDepthFrame]) -> None:
        if frames:
            self._frames = (self._frames + list(frames))[-self._length :]

    def clear(self) -> None:
        self._frames = []

    @property
    def newest(self) -> Optional[TimedDepthFrame]:
        return self._frames[-1] if self._frames else None

    def nearest(self, target_stamp: float) -> Optional[TimedDepthFrame]:
        if not self._frames:
            return None
        return min(
            self._frames,
            key=lambda f: (round(abs(f.stamp - target_stamp), 4), f.stamp),
        )
