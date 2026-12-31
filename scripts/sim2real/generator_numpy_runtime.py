"""Zero-PyTorch Pure-NumPy Runtime for 54-D Diffusion `Generator` (`DDIMScheduler` + `LinearNormalizer`).

Runs identically on Jetson Orin NX (`Python 3.8 + TensorRT 8.5.2 / ONNXRuntime + NumPy`) without
installing `torch`, `diffusers`, `omegaconf`, or `dill` onboard.

Reproduces `sugar_il_wrapper.GeneratorWrapper.predict` bit-for-bit (`max_abs_err < 1e-5` in FP32):
1. `quat_to_6d_rotation_col` (`wxyz -> [r00, r01, r10, r11, r20, r21]`) + `::DOWNSAMPLE_RATE` slicing
2. Exact `LinearNormalizer` (`x * scale + offset` and `(y - offset) / scale`)
3. Packed flat encoder tensor `nobs_flat` -> `obs_encoder` -> `cond (B, N_tok, 256)`
4. Exact 16-step `DDIMScheduler` (`num_train_timesteps=50`, `squaredcos_cap_v2` / `linear`,
   `clip_sample=True`, `set_alpha_to_one=True`, `timestep_spacing='leading'`, `prediction_type='epsilon'`)
5. Slice `[:, n_obs_steps - 1:, :]` + exact 1D `align_corners=True` linear interpolation (`10Hz -> 50Hz`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np


def quat_to_6d_rotation_col_np(quat_wxyz: np.ndarray) -> np.ndarray:
    """Exact NumPy replica of `GeneratorWrapper.quat_to_6d_rotation_col`."""
    q = np.asarray(quat_wxyz, dtype=np.float32)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + z * w)
    r20 = 2.0 * (x * z - y * w)
    r01 = 2.0 * (x * y - z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r21 = 2.0 * (y * z + x * w)
    return np.stack([r00, r01, r10, r11, r20, r21], axis=-1)


def interpolate_1d_align_corners_np(x: np.ndarray, out_steps: int) -> np.ndarray:
    """Exact NumPy replica of `F.interpolate(x.transpose(1,2), size=out_steps, mode='linear', align_corners=True)`."""
    B, T_in, D = x.shape
    if T_in == out_steps or T_in == 1:
        return np.repeat(x, out_steps, axis=1) if T_in == 1 else x.copy()
    pos = np.linspace(0.0, float(T_in - 1), int(out_steps), dtype=np.float32)
    idx0 = np.floor(pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, T_in - 1)
    w1 = (pos - idx0.astype(np.float32)).reshape(1, out_steps, 1)
    return ((1.0 - w1) * x[:, idx0, :] + w1 * x[:, idx1, :]).astype(np.float32)


def _betas_for_alpha_bar_squaredcos_cap_v2(num_diffusion_timesteps: int, max_beta: float = 0.999) -> np.ndarray:
    """Exact `diffusers` `squaredcos_cap_v2` beta schedule."""
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        a1 = math.cos((t1 + 0.008) / 1.008 * math.pi / 2.0) ** 2
        a2 = math.cos((t2 + 0.008) / 1.008 * math.pi / 2.0) ** 2
        betas.append(min(1.0 - a2 / a1, max_beta))
    return np.asarray(betas, dtype=np.float32)


class NumpyDDIMScheduler:
    """Pure-NumPy `diffusers.DDIMScheduler` matching `train_generator_workspace.yaml`."""

    def __init__(
        self,
        num_train_timesteps: int = 50,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "squaredcos_cap_v2",
        clip_sample: bool = True,
        clip_sample_range: float = 1.0,
        set_alpha_to_one: bool = True,
        steps_offset: int = 0,
        prediction_type: str = "epsilon",
        timestep_spacing: str = "leading",
    ) -> None:
        self.num_train_timesteps = int(num_train_timesteps)
        self.clip_sample = bool(clip_sample)
        self.clip_sample_range = float(clip_sample_range)
        self.prediction_type = str(prediction_type)
        self.steps_offset = int(steps_offset)
        self.timestep_spacing = str(timestep_spacing)

        if beta_schedule == "squaredcos_cap_v2":
            betas = _betas_for_alpha_bar_squaredcos_cap_v2(self.num_train_timesteps)
        elif beta_schedule == "linear":
            betas = np.linspace(float(beta_start), float(beta_end), self.num_train_timesteps, dtype=np.float32)
        elif beta_schedule == "scaled_linear":
            betas = (np.linspace(beta_start**0.5, beta_end**0.5, self.num_train_timesteps, dtype=np.float32)) ** 2
        else:
            raise ValueError(f"Unsupported beta_schedule: {beta_schedule}")

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0).astype(np.float32)
        self.final_alpha_cumprod = np.float32(1.0 if set_alpha_to_one else self.alphas_cumprod[0])
        self.timesteps = np.arange(self.num_train_timesteps - 1, -1, -1, dtype=np.int64)
        self.num_inference_steps = self.num_train_timesteps

    def set_timesteps(self, num_inference_steps: int) -> None:
        self.num_inference_steps = int(num_inference_steps)
        if self.timestep_spacing == "leading":
            step_ratio = self.num_train_timesteps // self.num_inference_steps
            ts = (np.arange(0, self.num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.int64)
            ts += self.steps_offset
        elif self.timestep_spacing == "linspace":
            ts = np.linspace(0, self.num_train_timesteps - 1, self.num_inference_steps).round()[::-1].copy().astype(np.int64)
        else:
            step_ratio = self.num_train_timesteps / self.num_inference_steps
            ts = np.round(np.arange(self.num_train_timesteps, 0, -step_ratio)).astype(np.int64) - 1
        self.timesteps = ts

    def step(
        self,
        model_output: np.ndarray,
        timestep: int,
        sample: np.ndarray,
        eta: float = 0.0,
    ) -> np.ndarray:
        prev_t = int(timestep) - (self.num_train_timesteps // self.num_inference_steps)
        alpha_prod_t = float(self.alphas_cumprod[int(timestep)])
        alpha_prod_t_prev = float(self.alphas_cumprod[prev_t]) if prev_t >= 0 else float(self.final_alpha_cumprod)
        beta_prod_t = 1.0 - alpha_prod_t

        if self.prediction_type == "epsilon":
            pred_original_sample = (sample - math.sqrt(beta_prod_t) * model_output) / math.sqrt(alpha_prod_t)
            pred_epsilon = model_output
        elif self.prediction_type == "sample":
            pred_original_sample = model_output
            pred_epsilon = (sample - math.sqrt(alpha_prod_t) * pred_original_sample) / math.sqrt(beta_prod_t)
        elif self.prediction_type == "v_prediction":
            pred_original_sample = math.sqrt(alpha_prod_t) * sample - math.sqrt(beta_prod_t) * model_output
            pred_epsilon = math.sqrt(alpha_prod_t) * model_output + math.sqrt(beta_prod_t) * sample
        else:
            raise ValueError(f"Unsupported prediction_type: {self.prediction_type}")

        if self.clip_sample:
            pred_original_sample = np.clip(pred_original_sample, -self.clip_sample_range, self.clip_sample_range)

        variance = 0.0
        if eta > 0.0:
            var_raw = (1.0 - alpha_prod_t_prev) / (1.0 - alpha_prod_t) * (1.0 - alpha_prod_t / alpha_prod_t_prev)
            variance = (eta**2) * max(0.0, var_raw)
        pred_sample_direction = math.sqrt(max(0.0, 1.0 - alpha_prod_t_prev - variance)) * pred_epsilon
        prev_sample = math.sqrt(alpha_prod_t_prev) * pred_original_sample + pred_sample_direction
        return prev_sample.astype(np.float32)


class NumpyDDIMGeneratorRuntime:
    """Self-contained NumPy Generator runtime supporting TensorRT 8.5, ONNXRuntime, or PyTorch callables."""

    def __init__(
        self,
        norm_cfg_npz_path: str | Path,
        *,
        encode_fn: Callable[[np.ndarray], np.ndarray],
        denoise_step_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    ) -> None:
        data = np.load(str(norm_cfg_npz_path), allow_pickle=False)
        self.n_obs_steps = int(data["n_obs_steps"])
        self.n_action_steps = int(data["n_action_steps"])
        self.action_horizon = int(data["action_horizon"])
        self.action_dim = int(data["action_dim"])
        self.downsample_rate = int(data["downsample_rate"])
        self.num_inference_steps = int(data["num_inference_steps"])
        self.use_last_action = bool(data["use_last_action"])
        self.use_target = bool(data["use_target"])
        self.use_proprio = bool(data["use_proprio"])
        self.use_depth = bool(data["use_depth"]) if "use_depth" in data.files else False
        self.supports_stand_start = bool(data["supports_stand_start"])
        self.gen_mode = str(data["gen_mode"].item()) if "gen_mode" in data.files else "diffusion"
        self.flow_time_scale = float(data["flow_time_scale"]) if "flow_time_scale" in data.files else 100.0
        self.clip_sample = bool(data["clip_sample"])
        self.clip_sample_range = float(data["clip_sample_range"]) if "clip_sample_range" in data.files else 1.0
        # V3.0 HLO-AMP onboard parity interface (goal observation clipping + empirical LL command envelope)
        self.obs_goal_clip_m = max(0.0, float(data["obs_goal_clip_m"])) if "obs_goal_clip_m" in data.files else 0.0
        if "cmd_env_min" in data.files and "cmd_env_max" in data.files:
            self.cmd_env_min: np.ndarray | None = data["cmd_env_min"].astype(np.float32).reshape(1, 1, -1)
            self.cmd_env_max: np.ndarray | None = data["cmd_env_max"].astype(np.float32).reshape(1, 1, -1)
        else:
            self.cmd_env_min = None
            self.cmd_env_max = None

        self.scales: dict[str, np.ndarray] = {}
        self.offsets: dict[str, np.ndarray] = {}
        for k in data.files:
            if k.startswith("scale__"):
                field = k[len("scale__") :]
                self.scales[field] = data[k].astype(np.float32)
                self.offsets[field] = data[f"offset__{field}"].astype(np.float32)

        self.scheduler = NumpyDDIMScheduler(
            num_train_timesteps=int(data["num_train_timesteps"]),
            beta_start=float(data["beta_start"]),
            beta_end=float(data["beta_end"]),
            beta_schedule=str(data["beta_schedule"].item()),
            clip_sample=bool(data["clip_sample"]),
            set_alpha_to_one=bool(data["set_alpha_to_one"]),
            steps_offset=int(data["steps_offset"]),
            prediction_type=str(data["prediction_type"].item()),
            timestep_spacing=str(data["timestep_spacing"].item()),
        )
        self.scheduler.set_timesteps(self.num_inference_steps)
        self.encode_fn = encode_fn
        self.denoise_step_fn = denoise_step_fn
        self._rng = np.random.default_rng(42)

    def _norm(self, field: str, arr: np.ndarray) -> np.ndarray:
        sc = self.scales[field]
        off = self.offsets[field]
        src_shape = arr.shape
        flat = arr.astype(np.float32).reshape(-1, sc.shape[0])
        return (flat * sc + off).reshape(src_shape)

    def _unnorm_action(self, arr: np.ndarray) -> np.ndarray:
        sc = self.scales["action"]
        off = self.offsets["action"]
        src_shape = arr.shape
        flat = arr.astype(np.float32).reshape(-1, sc.shape[0])
        return ((flat - off) / sc).reshape(src_shape)

    def pack_normalized_obs(self, gen_obs_buffer: dict[str, np.ndarray]) -> np.ndarray:
        """Convert raw `gen_obs_buffer` (`wxyz` quats) into packed `nobs_flat (B, T_obs, D_flat)`."""
        ds = self.downsample_rate
        parts: list[np.ndarray] = []
        if not self.use_depth:
            obj_pos = self._norm("obj_pos_b", gen_obs_buffer["obj_pos_b"][:, ::ds, :])
            obj_ori = self._norm("obj_ori_b", quat_to_6d_rotation_col_np(gen_obs_buffer["obj_ori_b"])[:, ::ds, :])
            parts.extend([obj_pos, obj_ori])

        if self.use_last_action:
            parts.append(self._norm("last_action", gen_obs_buffer["last_command"][:, ::ds, :]))
        else:
            parts.append(self._norm("joint_pos", gen_obs_buffer["joint_pos"][:, ::ds, :]))
            parts.append(self._norm("project_gravity", gen_obs_buffer["project_gravity"][:, ::ds, :]))

        if self.use_target:
            t_pos_raw = gen_obs_buffer["target_obj_pos_b"][:, ::ds, :]
            if self.obs_goal_clip_m > 0.0:
                t_pos_raw = np.clip(t_pos_raw, -self.obs_goal_clip_m, self.obs_goal_clip_m)
            t_pos = self._norm("target_obj_pos_b", t_pos_raw)
            t_ori = self._norm("target_obj_ori_b", quat_to_6d_rotation_col_np(gen_obs_buffer["target_obj_ori_b"])[:, ::ds, :])
            parts.extend([t_pos, t_ori])

        if self.use_last_action and self.use_proprio:
            parts.append(self._norm("joint_pos", gen_obs_buffer["joint_pos"][:, ::ds, :]))
            parts.append(self._norm("project_gravity", gen_obs_buffer["project_gravity"][:, ::ds, :]))

        return np.concatenate(parts, axis=-1).astype(np.float32)

    def predict(
        self,
        gen_obs_buffer: dict[str, np.ndarray],
        seed: int | None = None,
        *,
        initial_noise: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run 16-step DDIM denoising + 10->50Hz interpolation; returns `(B, act_buf_len, 36)` in BFS order."""
        if seed is not None:
            self._rng = np.random.default_rng(int(seed) % (2**32 - 1))

        nobs_flat = self.pack_normalized_obs(gen_obs_buffer)
        B = nobs_flat.shape[0]
        if self.use_depth:
            depth_img = np.asarray(gen_obs_buffer["depth_img"][:, :: self.downsample_rate], dtype=np.float32)
            cond = self.encode_fn(depth_img, nobs_flat)  # type: ignore[call-arg]
        else:
            cond = self.encode_fn(nobs_flat)

        if initial_noise is not None:
            traj = np.asarray(initial_noise, dtype=np.float32).copy()
        else:
            traj = self._rng.standard_normal(size=(B, self.action_horizon, self.action_dim)).astype(np.float32)

        if self.gen_mode == "flow_matching":
            K = max(1, int(self.num_inference_steps))
            dt = np.float32(1.0 / float(K))
            for k in range(K):
                t_val = np.float32((float(k) / float(K)) * self.flow_time_scale)
                t_arr = np.full((B,), t_val, dtype=np.float32)
                v_pred = self.denoise_step_fn(traj, t_arr, cond)
                traj = (traj + dt * v_pred).astype(np.float32)
            if self.clip_sample:
                traj = np.clip(traj, -self.clip_sample_range, self.clip_sample_range).astype(np.float32)
        else:
            for t in self.scheduler.timesteps:
                t_arr = np.full((B,), int(t), dtype=np.int64)
                eps_pred = self.denoise_step_fn(traj, t_arr, cond)
                traj = self.scheduler.step(eps_pred, int(t), traj)

        action_full = self._unnorm_action(traj)
        act_slice = action_full[:, self.n_obs_steps - 1 :, :]
        if self.cmd_env_min is not None and self.cmd_env_max is not None:
            act_slice = np.clip(act_slice, self.cmd_env_min, self.cmd_env_max).astype(np.float32)
        out_steps = (act_slice.shape[1] - 1) * self.downsample_rate + 1
        return interpolate_1d_align_corners_np(act_slice, out_steps)


# -----------------------------------------------------------------------------
# Optional Onboard ONNXRuntime & TensorRT 8.5.2 Engine Loaders (Orin NX)
# -----------------------------------------------------------------------------

def load_onnxruntime_tracker_fn(onnx_path: str | Path, num_threads: int = 2) -> Callable[[np.ndarray], np.ndarray]:
    """Load `tracker_510d.onnx` on CPU with intra-op threads pinned (zero GPU context contention)."""
    import onnxruntime as ort  # type: ignore

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(num_threads))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    def _infer(obs_510: np.ndarray) -> np.ndarray:
        x = np.asarray(obs_510, dtype=np.float32).reshape(1, -1)
        return sess.run([out_name], {in_name: x})[0][0]

    return _infer


def load_onnxruntime_depth_tracker_fn(
    onnx_path: str | Path, num_threads: int = 2
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Load 3-input `depth_tracker_58x87.onnx` on CPU/ORT (`(depth_img, cmd_36, proprio_hist) -> action_29`)."""
    import onnxruntime as ort  # type: ignore

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(num_threads))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    out_name = sess.get_outputs()[0].name
    depth_in_channels = 1
    for inp in sess.get_inputs():
        if inp.name == "depth_img" and len(inp.shape) >= 2 and isinstance(inp.shape[1], int) and inp.shape[1] >= 1:
            depth_in_channels = int(inp.shape[1])
            break

    def _infer(depth_img: np.ndarray, cmd_36: np.ndarray, proprio_hist: np.ndarray) -> np.ndarray:
        return sess.run(
            [out_name],
            {
                "depth_img": np.asarray(depth_img, dtype=np.float32).reshape(1, depth_in_channels, 58, 87),
                "cmd_36": np.asarray(cmd_36, dtype=np.float32).reshape(1, 36),
                "proprio_hist": np.asarray(proprio_hist, dtype=np.float32).reshape(1, -1),
            },
        )[0][0]

    return _infer


class TensorRT85EngineWrapper:
    """Lightweight TensorRT 8.5 (`libnvinfer8` + `cuda.cudart` / `pycuda`) runner for Jetson Orin NX."""

    def __init__(self, engine_path: str | Path) -> None:
        import tensorrt as trt  # type: ignore
        import pycuda.driver as cuda  # type: ignore
        import pycuda.autoinit  # noqa: F401  # type: ignore

        self._trt = trt
        self._cuda = cuda
        self.cuda_context = pycuda.autoinit.context
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Could not deserialize {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.bindings: list[int] = [0] * self.engine.num_bindings
        self.host_Bufs: dict[str, np.ndarray] = {}
        self.dev_bufs: dict[str, object] = {}
        self.input_names: list[str] = []
        self.output_names: list[str] = []

        for idx in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(idx)
            dtype = trt.nptype(self.engine.get_binding_dtype(idx))
            shape = tuple(int(s) for s in self.engine.get_binding_shape(idx))
            host_mem = cuda.pagelocked_empty(shape, dtype)
            dev_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings[idx] = int(dev_mem)
            self.host_Bufs[name] = host_mem
            self.dev_bufs[name] = dev_mem
            if self.engine.binding_is_input(idx):
                self.input_names.append(name)
            else:
                self.output_names.append(name)

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        # The planner runs in one worker thread. CUDA's current context is per thread.
        self.cuda_context.push()
        try:
            return self._run_current(inputs)
        finally:
            self.cuda_context.pop()

    def _run_current(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        cuda = self._cuda
        for name, arr in inputs.items():
            np.copyto(self.host_Bufs[name], np.asarray(arr, dtype=self.host_Bufs[name].dtype))
            cuda.memcpy_htod_async(self.dev_bufs[name], self.host_Bufs[name], self.stream)
        if not self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle):
            raise RuntimeError("TensorRT enqueue failed")
        for name in self.output_names:
            cuda.memcpy_dtoh_async(self.host_Bufs[name], self.dev_bufs[name], self.stream)
        self.stream.synchronize()
        return {name: self.host_Bufs[name].copy() for name in self.output_names}
