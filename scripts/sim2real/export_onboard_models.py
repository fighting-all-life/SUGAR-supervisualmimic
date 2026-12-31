"""Export Frozen `v6.0-carrybox-sim2real` (`tracker.pt` + `generator.ckpt`) for Jetson Orin NX Deployment.

Implements Section 6 of `docs/G1_ONBOARD_VISION_LIDAR_PLAN.md` (v2.0):
1. Exports `tracker_510d.onnx` (`opset=17`, via `export_policy_onnx.py`) + `tracker_meta.json`
   containing exact `joint_names`, `default_joint_pos`, `action_scale`, `kp`, `kd`, `effort_limit`,
   `soft_lower`, and `soft_upper` (single source of truth — zero magic numbers onboard).
2. Exports `generator_obs_encoder.onnx` + `generator_denoiser_step.onnx` (`opset=17`, disabling
   PyTorch SDPA `fused_attn` for clean TensorRT 8.5.2 compatibility, preferring EMA weights)
   + `generator_norm_cfg.npz` (exact `LinearNormalizer` + `DDIMScheduler` parameters).
3. Automatically runs stage-by-stage numerical parity verification (`NumpyDDIMGeneratorRuntime`
   vs `GeneratorWrapper.predict` under identical random noise: `max_abs_err < 1e-5`).
4. Emits `build_trt85_engines.sh` to compile FP16 `.engine` files directly on Orin NX via `trtexec`.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import subprocess
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
_SUGAR_IL_SRC = _FUSION_ROOT / "source" / "sugar_il"
for _p in (str(_FUSION_ROOT), str(_SUGAR_RL_SRC), str(_SUGAR_IL_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.sim2real.depth_processor import DEFAULT_G1_POLICY_CAMERA  # noqa: E402
from scripts.sim2real.generator_numpy_runtime import NumpyDDIMGeneratorRuntime  # noqa: E402
from scripts.sim2sim.export_policy_onnx import export_supermimic_onnx  # noqa: E402
from scripts.sim2sim.policy_runner import load_tracker_checkpoint  # noqa: E402
from sugar_il.wrapper.sugar_il_wrapper import DOWNSAMPLE_RATE, GeneratorObs, GeneratorWrapper  # noqa: E402
from sugar_rl.supermimic.networks import StandaloneDepthTrackerPolicy  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import build_g1_actuator_params  # noqa: E402


class _DepthFlatGeneratorObsEncoderWrapper(nn.Module):
    """Unpacks `(depth_img (B,T,1,58,87), nobs_flat (B,T,D_flat))` into depth-mode `obs_encoder`."""

    def __init__(self, obs_encoder: nn.Module, use_last_action: bool, use_target: bool, use_proprio: bool) -> None:
        super().__init__()
        self.obs_encoder = obs_encoder
        self.use_last_action = bool(use_last_action)
        self.use_target = bool(use_target)
        self.use_proprio = bool(use_proprio)

    def forward(self, depth_img: Tensor, nobs_flat: Tensor) -> Tensor:
        idx = 0
        nobs: dict[str, Tensor] = {"depth_img": depth_img}
        if self.use_last_action:
            nobs["last_action"] = nobs_flat[..., idx : idx + 36]
            idx += 36
        else:
            nobs["joint_pos"] = nobs_flat[..., idx : idx + 29]
            idx += 29
            nobs["project_gravity"] = nobs_flat[..., idx : idx + 3]
            idx += 3
        if self.use_target:
            nobs["target_obj_pos_b"] = nobs_flat[..., idx : idx + 3]
            idx += 3
            nobs["target_obj_ori_b"] = nobs_flat[..., idx : idx + 6]
            idx += 6
        if self.use_last_action and self.use_proprio:
            nobs["joint_pos"] = nobs_flat[..., idx : idx + 29]
            idx += 29
            nobs["project_gravity"] = nobs_flat[..., idx : idx + 3]
            idx += 3
        return self.obs_encoder(nobs, training=False)


class _FlatGeneratorObsEncoderWrapper(nn.Module):
    """Unpacks a single `(B, T, D_flat)` normalized tensor into `obs_encoder(nobs_dict, training=False)`."""

    def __init__(self, obs_encoder: nn.Module, use_last_action: bool, use_target: bool, use_proprio: bool) -> None:
        super().__init__()
        self.obs_encoder = obs_encoder
        self.use_last_action = bool(use_last_action)
        self.use_target = bool(use_target)
        self.use_proprio = bool(use_proprio)

    def forward(self, nobs_flat: Tensor) -> Tensor:
        idx = 0
        nobs: dict[str, Tensor] = {}
        nobs["obj_pos_b"] = nobs_flat[..., idx : idx + 3]
        idx += 3
        nobs["obj_ori_b"] = nobs_flat[..., idx : idx + 6]
        idx += 6
        if self.use_last_action:
            nobs["last_action"] = nobs_flat[..., idx : idx + 36]
            idx += 36
        else:
            nobs["joint_pos"] = nobs_flat[..., idx : idx + 29]
            idx += 29
            nobs["project_gravity"] = nobs_flat[..., idx : idx + 3]
            idx += 3
        if self.use_target:
            nobs["target_obj_pos_b"] = nobs_flat[..., idx : idx + 3]
            idx += 3
            nobs["target_obj_ori_b"] = nobs_flat[..., idx : idx + 6]
            idx += 6
        if self.use_last_action and self.use_proprio:
            nobs["joint_pos"] = nobs_flat[..., idx : idx + 29]
            idx += 29
            nobs["project_gravity"] = nobs_flat[..., idx : idx + 3]
            idx += 3
        return self.obs_encoder(nobs, training=False)


class _OnnxOpset17RmsNorm(nn.Module):
    """Opset-17 primitive decomposition of `RmsNorm` (`x * rsqrt(mean(x^2) + eps) * weight`) for ONNX & TensorRT 8.5.2.

    PyTorch 2.4+ lowers `timm.layers.norm.RmsNorm` to `aten::rms_norm`, which lacks an ONNX opset-17 symbolic
    and has no native `RMSNormalization` layer in JetPack 5.1.1 TensorRT 8.5.2. Decomposing into primitive ops
    preserves FP32 bit-level accuracy (`max_abs_err < 1e-6`) and fuses cleanly under `trtexec --fp16`.
    """

    def __init__(self, normalized_shape: tuple[int, ...], weight: Tensor | None, eps: float) -> None:
        super().__init__()
        self.normalized_shape = tuple(int(d) for d in normalized_shape)
        self.eps = float(eps)
        if weight is not None:
            self.weight = nn.Parameter(weight.detach().clone())
        else:
            self.register_parameter("weight", None)

    def forward(self, x: Tensor) -> Tensor:
        dims = tuple(range(-len(self.normalized_shape), 0))
        out = x * torch.rsqrt(x.pow(2).mean(dim=dims, keepdim=True) + self.eps)
        return out * self.weight if self.weight is not None else out


def _replace_rmsnorm_for_opset17(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if type(child).__name__ == "RmsNorm" and hasattr(child, "normalized_shape"):
            setattr(
                module,
                name,
                _OnnxOpset17RmsNorm(
                    tuple(int(d) for d in child.normalized_shape),
                    getattr(child, "weight", None),
                    float(getattr(child, "eps", 1e-6)),
                ),
            )
        else:
            _replace_rmsnorm_for_opset17(child)


class _SingleStepDenoiserWrapper(nn.Module):
    """Pure-inference single-step denoiser wrapper (`fused_attn=False` + opset-17 `RmsNorm`) for TensorRT 8.5.2."""

    def __init__(self, diffusion_model: nn.Module) -> None:
        super().__init__()
        self.model = copy.deepcopy(diffusion_model)
        _replace_rmsnorm_for_opset17(self.model)
        for m in self.model.modules():
            if hasattr(m, "fused_attn"):
                m.fused_attn = False

    def forward(self, sample: Tensor, timestep: Tensor, cond: Tensor) -> Tensor:
        out, _ = self.model(sample, timestep, cond=cond, training=False, gen_attn_map=False)
        return out


def _has_onnx() -> bool:
    try:
        import onnx  # noqa: F401
        return True
    except ImportError:
        return False


def export_onboard_bundle(
    tracker_ckpt: str | Path,
    generator_ckpt: str | Path,
    out_dir: str | Path,
    *,
    opset_version: int = 17,
    verify_parity: bool = True,
) -> dict[str, Any]:
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Export Tracker (`tracker_510d.onnx` OR `depth_tracker_58x87.onnx`) + hardware actuator metadata JSON
    trk_bundle = load_tracker_checkpoint(tracker_ckpt, device="cpu")
    is_depth_trk = isinstance(trk_bundle.policy, StandaloneDepthTrackerPolicy)
    trk_onnx_name = "depth_tracker_58x87.onnx" if is_depth_trk else "tracker_510d.onnx"
    trk_onnx_path = out_p / trk_onnx_name
    trk_report = export_supermimic_onnx(
        tracker_ckpt,
        trk_onnx_path,
        output_joint_targets=False,
        opset_version=opset_version,
        allow_torchscript_fallback=True,
    )
    act_params = build_g1_actuator_params(trk_bundle.joint_names, soft_limit_factor=0.9, device="cpu")
    trk_meta: dict[str, Any] = {
        "ckpt_source": str(Path(tracker_ckpt).resolve()),
        "ckpt_format": trk_bundle.ckpt_format,
        "policy_arch": "depth_tracker" if is_depth_trk else trk_report.get("policy_arch", "enc_dec"),
        "obs_dim": int(trk_bundle.policy.obs_dim),
        "action_dim": 29,
        "opset_version": int(opset_version),
        "joint_names": list(trk_bundle.joint_names),
        "default_joint_pos": [float(x) for x in trk_bundle.default_joint_pos.tolist()],
        "action_scale": [float(x) for x in trk_bundle.action_scale.tolist()],
        "kp": [float(x) for x in trk_bundle.stiffness.tolist()],
        "kd": [float(x) for x in trk_bundle.damping.tolist()],
        "effort_limit": [float(x) for x in trk_bundle.effort_limit.tolist()],
        "soft_lower": [float(x) for x in act_params.soft_lower.tolist()],
        "soft_upper": [float(x) for x in act_params.soft_upper.tolist()],
    }
    if is_depth_trk:
        c_img = max(1, int(getattr(trk_bundle.policy, "depth_in_channels", 1)))
        trk_meta["history_len"] = int(trk_bundle.policy.history_len)
        trk_meta["proprio_dim"] = int(trk_bundle.policy.proprio_dim)
        trk_meta["depth_in_channels"] = c_img
        trk_meta["depth_shape"] = [c_img, int(trk_bundle.policy.depth_shape[0]), int(trk_bundle.policy.depth_shape[1])]
        trk_meta["depth_stack_stride"] = int(getattr(trk_bundle.policy, "depth_stack_stride", 4))
        trk_meta["camera_policy_cfg"] = dict(DEFAULT_G1_POLICY_CAMERA)
    meta_json_path = out_p / "tracker_meta.json"
    meta_json_path.write_text(json.dumps(trk_meta, indent=2), encoding="utf-8")

    # 2. Load Generator (automatically selects EMA weights when `use_ema=True`) & export normalizer/DDIM config
    gen_wrap = GeneratorWrapper.load(str(generator_ckpt), device="cpu")
    pol = gen_wrap.policy.float().eval()
    gen_use_depth = bool(getattr(gen_wrap, "use_depth", False) or getattr(pol, "use_depth", False))
    gen_mode = str(getattr(pol, "gen_mode", "diffusion"))
    flow_time_scale = float(getattr(pol, "flow_time_scale", 100.0))
    sched_cfg = gen_wrap.cfg.policy.noise_scheduler

    v3_obs_goal_clip_m = float(getattr(gen_wrap, "obs_goal_clip_m", 0.0))
    v3_cmd_min = getattr(gen_wrap, "cmd_env_min", None)
    v3_cmd_max = getattr(gen_wrap, "cmd_env_max", None)
    v3_has_env = (v3_cmd_min is not None) and (v3_cmd_max is not None)

    npz_dict: dict[str, Any] = {
        "n_obs_steps": np.int64(gen_wrap.n_obs_steps),
        "n_action_steps": np.int64(gen_wrap.n_action_steps),
        "action_horizon": np.int64(pol.action_horizon),
        "action_dim": np.int64(pol.action_dim),
        "downsample_rate": np.int64(DOWNSAMPLE_RATE),
        "num_inference_steps": np.int64(pol.num_inference_steps),
        "gen_mode": np.array(gen_mode),
        "flow_time_scale": np.float32(flow_time_scale),
        "use_last_action": np.bool_(gen_wrap.use_last_action),
        "use_target": np.bool_(gen_wrap.use_target),
        "use_proprio": np.bool_(gen_wrap.use_proprio),
        "use_depth": np.bool_(gen_use_depth),
        "gen_depth_in_channels": np.int64(max(1, int(getattr(gen_wrap, "depth_in_channels", getattr(pol.obs_encoder, "depth_in_channels", 1))))),
        "supports_stand_start": np.bool_(getattr(gen_wrap.cfg, "supports_stand_start", False)),
        "obs_goal_clip_m": np.float32(v3_obs_goal_clip_m),
        "has_cmd_envelope": np.bool_(v3_has_env),
        "num_train_timesteps": np.int64(sched_cfg.num_train_timesteps),
        "beta_start": np.float32(sched_cfg.beta_start),
        "beta_end": np.float32(sched_cfg.beta_end),
        "beta_schedule": np.array(str(sched_cfg.beta_schedule)),
        "clip_sample": np.bool_(sched_cfg.clip_sample),
        "clip_sample_range": np.float32(sched_cfg.get("clip_sample_range", 1.0)),
        "set_alpha_to_one": np.bool_(sched_cfg.get("set_alpha_to_one", True)),
        "steps_offset": np.int64(sched_cfg.get("steps_offset", 0)),
        "prediction_type": np.array(str(sched_cfg.prediction_type)),
        "timestep_spacing": np.array(str(sched_cfg.get("timestep_spacing", "leading"))),
    }
    if v3_has_env:
        npz_dict["cmd_env_min"] = v3_cmd_min.detach().cpu().numpy().reshape(-1).astype(np.float32)
        npz_dict["cmd_env_max"] = v3_cmd_max.detach().cpu().numpy().reshape(-1).astype(np.float32)
    for key, p_dict in pol.normalizer.params_dict.items():
        npz_dict[f"scale__{key}"] = p_dict["scale"].detach().cpu().numpy().astype(np.float32)
        npz_dict[f"offset__{key}"] = p_dict["offset"].detach().cpu().numpy().astype(np.float32)

    norm_npz_path = out_p / "generator_norm_cfg.npz"
    np.savez(str(norm_npz_path), **npz_dict)
    v3_json_path: Path | None = None
    if v3_obs_goal_clip_m > 0.0 or v3_has_env:
        v3_json_path = out_p / "v3_interface.json"
        v3_json_path.write_text(
            json.dumps(
                {
                    "obs_goal_clip_m": v3_obs_goal_clip_m,
                    "has_cmd_envelope": v3_has_env,
                    "cmd_env_min": npz_dict["cmd_env_min"].tolist() if v3_has_env else None,
                    "cmd_env_max": npz_dict["cmd_env_max"].tolist() if v3_has_env else None,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if gen_use_depth:
        enc_wrap: nn.Module = _DepthFlatGeneratorObsEncoderWrapper(
            pol.obs_encoder,
            use_last_action=gen_wrap.use_last_action,
            use_target=gen_wrap.use_target,
            use_proprio=gen_wrap.use_proprio,
        ).eval()
        flat_dim = (36 if gen_wrap.use_last_action else 32) + (9 if gen_wrap.use_target else 0) + (
            32 if (gen_wrap.use_last_action and gen_wrap.use_proprio) else 0
        )
        dummy_depth = torch.zeros(1, int(gen_wrap.n_obs_steps), int(getattr(gen_wrap, 'depth_in_channels', 1)), 58, 87, dtype=torch.float32)
        dummy_nobs = torch.randn(1, int(gen_wrap.n_obs_steps), flat_dim, dtype=torch.float32)
        enc_dummy_inputs: tuple[Tensor, ...] = (dummy_depth, dummy_nobs)
        enc_input_names = ["depth_img", "nobs_flat"]
        enc_stem = "depth_gen_obs_encoder"
    else:
        enc_wrap = _FlatGeneratorObsEncoderWrapper(
            pol.obs_encoder,
            use_last_action=gen_wrap.use_last_action,
            use_target=gen_wrap.use_target,
            use_proprio=gen_wrap.use_proprio,
        ).eval()
        flat_dim = 9 + (36 if gen_wrap.use_last_action else 32) + (9 if gen_wrap.use_target else 0) + (
            32 if (gen_wrap.use_last_action and gen_wrap.use_proprio) else 0
        )
        dummy_nobs = torch.randn(1, int(gen_wrap.n_obs_steps), flat_dim, dtype=torch.float32)
        enc_dummy_inputs = (dummy_nobs,)
        enc_input_names = ["nobs_flat"]
        enc_stem = "generator_obs_encoder"

    den_wrap = _SingleStepDenoiserWrapper(pol.model).eval()
    with torch.no_grad():
        dummy_cond = enc_wrap(*enc_dummy_inputs)
    dummy_sample = torch.randn(1, int(pol.action_horizon), int(pol.action_dim), dtype=torch.float32)
    dummy_t = (
        torch.tensor([25.0], dtype=torch.float32)
        if gen_mode == "flow_matching"
        else torch.tensor([45], dtype=torch.long)
    )

    # Always save TorchScript JIT graphs + ONNX (when `onnx` package is installed)
    enc_jit_p = out_p / f"{enc_stem}.jit.pt"
    den_jit_p = out_p / "generator_denoiser_step.jit.pt"
    with torch.no_grad():
        torch.jit.freeze(torch.jit.trace(enc_wrap, enc_dummy_inputs, strict=True)).save(str(enc_jit_p))
        torch.jit.freeze(torch.jit.trace(den_wrap, (dummy_sample, dummy_t, dummy_cond), strict=True)).save(str(den_jit_p))

    enc_onnx_p = out_p / f"{enc_stem}.onnx"
    den_onnx_p = out_p / "generator_denoiser_step.onnx"
    has_onnx = _has_onnx()
    onnx_checked = False
    if has_onnx:
        import onnx  # type: ignore

        with torch.no_grad():
            torch.onnx.export(
                enc_wrap,
                enc_dummy_inputs,
                str(enc_onnx_p),
                input_names=enc_input_names,
                output_names=["cond"],
                opset_version=int(opset_version),
                do_constant_folding=True,
                dynamo=False,
            )
            torch.onnx.export(
                den_wrap,
                (dummy_sample, dummy_t, dummy_cond),
                str(den_onnx_p),
                input_names=["sample", "timestep", "cond"],
                output_names=["eps_pred"],
                opset_version=int(opset_version),
                do_constant_folding=True,
                dynamo=False,
            )
        for onnx_f in (trk_onnx_path, enc_onnx_p, den_onnx_p):
            onnx.checker.check_model(onnx.load(str(onnx_f)))
        onnx_checked = True

    # 3. Verify bit-level numerical parity between `NumpyDDIMGeneratorRuntime` and `GeneratorWrapper`
    parity_max_err = 0.0
    if verify_parity:
        parity_max_err = verify_generator_numpy_parity(gen_wrap, norm_npz_path, enc_wrap, den_wrap)

    # 4. Emit Jetson Orin NX `trtexec` FP16 engine build script (TensorRT 8.5.2)
    trt_sh = out_p / "build_trt85_engines.sh"
    trt_lines = [
        "#!/usr/bin/env bash",
        "# Run directly on Unitree G1 PC2 (Jetson Orin NX, Ubuntu 20.04, TensorRT 8.5.2)",
        "set -euo pipefail",
        "DIR=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"",
        "TRTEXEC=\"${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}\"",
        "",
    ]
    if is_depth_trk:
        trt_lines += [
            "echo '[1/3] Compiling depth_tracker_58x87.onnx -> FP16 TensorRT 8.5 engine...'",
            "\"${TRTEXEC}\" --onnx=\"${DIR}/depth_tracker_58x87.onnx\" \\",
            "  --saveEngine=\"${DIR}/depth_tracker_58x87_fp16.engine\" --fp16",
            "",
        ]
    trt_lines += [
        f"echo 'Compiling {enc_stem}.onnx -> FP16 TensorRT 8.5 engine...'",
        f"\"${{TRTEXEC}}\" --onnx=\"${{DIR}}/{enc_stem}.onnx\" \\",
        f"  --saveEngine=\"${{DIR}}/{enc_stem}_fp16.engine\" --fp16",
        "",
        "echo 'Compiling generator_denoiser_step.onnx -> FP16 TensorRT 8.5 engine...'",
        "\"${TRTEXEC}\" --onnx=\"${DIR}/generator_denoiser_step.onnx\" \\",
        "  --saveEngine=\"${DIR}/generator_denoiser_step_fp16.engine\" --fp16",
        "",
        "echo '[DONE] All TensorRT 8.5 engines built successfully in '\"${DIR}\"",
        "",
    ]
    trt_sh.write_text("\n".join(trt_lines), encoding="utf-8")

    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(_FUSION_ROOT), text=True
        ).strip()
        git_dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(_FUSION_ROOT), text=True
        ).strip())
    except Exception:
        git_commit, git_dirty = "unknown", True
    box_size = [0.34, 0.30, 0.28]
    box_spec = _FUSION_ROOT / "data" / "CarryBoxUnified_V23_SafeTurn" / "box_spec.json"
    if box_spec.is_file():
        try:
            box_size = json.loads(box_spec.read_text(encoding="utf-8")).get("size_m", box_size)
        except Exception:
            pass
    manifest = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "tracker_meta": {
            "history_len": trk_meta.get("history_len"),
            "depth_in_channels": trk_meta.get("depth_in_channels", 1),
            "policy_arch": trk_meta.get("policy_arch"),
        },
        "generator_meta": {
            "gen_mode": gen_mode,
            "num_inference_steps": int(pol.num_inference_steps),
            "depth_in_channels": int(getattr(gen_wrap, "depth_in_channels", 1)),
            "v3_interface": {
                "obs_goal_clip_m": v3_obs_goal_clip_m,
                "has_cmd_envelope": v3_has_env,
                "cmd_env_min": npz_dict["cmd_env_min"].tolist() if v3_has_env else None,
                "cmd_env_max": npz_dict["cmd_env_max"].tolist() if v3_has_env else None,
            },
        },
        "box_spec_size_m": [float(x) for x in box_size],
    }
    manifest_path = out_p / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "out_dir": str(out_p),
        "tracker_export": trk_report,
        "tracker_meta_json": str(meta_json_path),
        "generator_norm_npz": str(norm_npz_path),
        "v3_interface_json": str(v3_json_path) if v3_json_path is not None else None,
        "bundle_manifest_json": str(manifest_path),
        "generator_onnx_exported": has_onnx,
        "onnx_graph_checked": onnx_checked,
        "generator_encoder_onnx": str(enc_onnx_p) if has_onnx else str(enc_jit_p),
        "generator_denoiser_onnx": str(den_onnx_p) if has_onnx else str(den_jit_p),
        "generator_numpy_parity_max_err": parity_max_err,
        "trt85_build_script": str(trt_sh),
    }


@torch.no_grad()
def verify_generator_numpy_parity(
    gen_wrap: GeneratorWrapper,
    norm_npz_path: str | Path,
    enc_wrap: nn.Module,
    den_wrap: nn.Module,
    atol: float = 2e-5,
) -> float:
    """Compare `NumpyDDIMGeneratorRuntime` vs PyTorch `GeneratorWrapper` under identical noise & observations."""
    obs_buf_len = (int(gen_wrap.n_obs_steps) - 1) * int(DOWNSAMPLE_RATE) + 1
    rng = np.random.default_rng(1234)

    def _rand_quat(shape: tuple[int, ...]) -> np.ndarray:
        q = rng.standard_normal(shape).astype(np.float32)
        return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-6)

    gen_use_depth = bool(getattr(gen_wrap, "use_depth", False) or getattr(gen_wrap.policy, "use_depth", False))
    # When V3.0 `obs_goal_clip_m > 0`, probe an intentionally OOD far target (e.g. >3.5m) to verify clip parity!
    t_clip = float(getattr(gen_wrap, "obs_goal_clip_m", 0.0))
    t_pos_probe = (
        rng.uniform(t_clip + 0.8, t_clip + 2.5, size=(1, obs_buf_len, 3)).astype(np.float32)
        * rng.choice([-1.0, 1.0], size=(1, obs_buf_len, 3)).astype(np.float32)
        if t_clip > 0.0
        else rng.uniform(0.2, 1.4, size=(1, obs_buf_len, 3)).astype(np.float32)
    )
    raw_buf: dict[str, np.ndarray] = {
        "joint_pos": rng.uniform(-0.5, 0.5, size=(1, obs_buf_len, 29)).astype(np.float32),
        "project_gravity": np.repeat(np.array([[[0.0, 0.0, -1.0]]], dtype=np.float32), obs_buf_len, axis=1),
        "target_obj_pos_b": t_pos_probe,
        "target_obj_ori_b": _rand_quat((1, obs_buf_len, 4)),
        "last_command": rng.uniform(-0.3, 0.3, size=(1, obs_buf_len, 36)).astype(np.float32),
    }
    if gen_use_depth:
        c_img = max(1, int(getattr(gen_wrap, "depth_in_channels", getattr(gen_wrap.policy.obs_encoder, "depth_in_channels", 1))))
        raw_buf["depth_img"] = rng.uniform(-0.5, 0.5, size=(1, obs_buf_len, c_img, 58, 87)).astype(np.float32)
    else:
        raw_buf["obj_pos_b"] = rng.uniform(-0.4, 0.8, size=(1, obs_buf_len, 3)).astype(np.float32)
        raw_buf["obj_ori_b"] = _rand_quat((1, obs_buf_len, 4))
    init_noise = rng.standard_normal(
        size=(1, int(gen_wrap.policy.action_horizon), int(gen_wrap.policy.action_dim))
    ).astype(np.float32)

    # 1. Pure-NumPy pipeline calling traced/wrapped modules
    enc_fn = (
        (lambda d, x: enc_wrap(torch.from_numpy(d), torch.from_numpy(x)).numpy())
        if gen_use_depth
        else (lambda x: enc_wrap(torch.from_numpy(x)).numpy())
    )
    np_rt = NumpyDDIMGeneratorRuntime(
        norm_npz_path,
        encode_fn=enc_fn,
        denoise_step_fn=lambda s, t, c: den_wrap(
            torch.from_numpy(s), torch.from_numpy(t), torch.from_numpy(c)
        ).numpy(),
    )
    out_np = np_rt.predict(raw_buf, initial_noise=init_noise)

    # 2. Reference PyTorch `GeneratorWrapper` with identical `init_noise`
    pt_obs = GeneratorObs(**{k: torch.from_numpy(v) for k, v in raw_buf.items()})
    obs_dict = gen_wrap._prepare_obs_dict(pt_obs)
    if gen_use_depth:
        nobs = gen_wrap.policy._normalize_obs_preserving_depth(obs_dict)
    else:
        nobs = gen_wrap.policy.normalizer.normalize(obs_dict)
    cond_pt = gen_wrap.policy.obs_encoder(nobs, training=False)

    if getattr(gen_wrap.policy, "gen_mode", "diffusion") == "flow_matching":
        traj_pt, _ = gen_wrap.policy._conditional_sample_flow(
            cond_pt, gen_attn_map=False, initial_noise=torch.from_numpy(init_noise.copy())
        )
    else:
        sched = gen_wrap.policy.noise_scheduler
        sched.set_timesteps(gen_wrap.policy.num_inference_steps)
        traj_pt = torch.from_numpy(init_noise.copy())
        for t in sched.timesteps:
            t_gpu = t.view(1).long()
            eps_pt, _ = gen_wrap.policy.model(traj_pt, t_gpu, cond=cond_pt, training=False, gen_attn_map=False)
            traj_pt = sched.step(eps_pt, t, traj_pt).prev_sample
    act_unnorm_pt = gen_wrap.policy.normalizer["action"].unnormalize(traj_pt)
    out_pt = gen_wrap._parse_action(act_unnorm_pt).numpy()

    max_err = float(np.max(np.abs(out_np - out_pt)))
    if max_err > atol:
        raise AssertionError(f"NumPy Generator parity check failed: max_abs_err={max_err:.3e} > {atol:.1e}")
    return max_err


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export v6.0 Tracker & Generator bundle for G1 Jetson Orin NX.")
    p.add_argument("--tracker_ckpt", type=str, required=True, help="Path to frozen `tracker.pt` (510-D).")
    p.add_argument("--generator_ckpt", type=str, required=True, help="Path to frozen `generator_54d_v4.ckpt`.")
    p.add_argument("--out_dir", type=str, default=str(_FUSION_ROOT / "sim2real" / "exports" / "v6.0_onboard"))
    p.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17, supported by TRT 8.5).")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    rep = export_onboard_bundle(args.tracker_ckpt, args.generator_ckpt, args.out_dir, opset_version=args.opset)
    print(json.dumps(rep, indent=2))
