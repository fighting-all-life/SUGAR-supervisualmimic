"""Process Stage 4 Tracker rollout `.npz` trajectories into 10 Hz `sugar_il` Zarr dataset.

Supports Phase II (`M2.1` + `M2.2`) offline reconstruction:
- Diagnostic summary of terminal `ref_root_lin_vel_b`, `ref_root_ang_vel_b`, and original target errors.
- `--hindsight_relabel`: Physics-only completion gating + Hindsight Experience Replay (HER)
  goal relabeling strictly on terminal rollout windows (never backfilling prior sliding windows).
- `--zero_pad_vel`: Zero out reference velocity/contact dims `[29:36]` on the 10 terminal `end_padding` frames
  and shift `last_action` consistently.
- `--prepend_stand_start`: Prepend 3 static-start ramp frames (`[q_stand, 0*6, 0]` -> `action[0]`)
  on `rollout_start == 0` windows so `Generator` learns static standing start.
- `--base_generator_ckpt` + `--export_union_normalizer`: Export a `normalizer.pkl` taking the
  elementwise union of `[min, max]` across the pretrained checkpoint and new dataset.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x):
        return x

_FUSION_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _FUSION_ROOT / "source" / "sugar_rl"
_SUGAR_IL_SRC = _FUSION_ROOT / "source" / "sugar_il"
for _p in (_FUSION_ROOT, _SUGAR_RL_SRC, _SUGAR_IL_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.sim2sim.scene_builder import G1_ISAACLAB_BFS_JOINT_NAMES  # noqa: E402
from sugar_rl.supermimic.urdf_kinematics import FastTreeKinematics, build_g1_actuator_params  # noqa: E402


def matrix_from_quat_np(quaternions: np.ndarray) -> np.ndarray:
    # w, x, y, z
    r, i, j, k = np.moveaxis(quaternions, -1, 0)
    two_s = 2.0 / np.clip(np.sum(quaternions**2, axis=-1), 1e-12, None)

    o = np.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        axis=-1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def quat_conjugate_np(q: np.ndarray) -> np.ndarray:
    q_conj = q.copy()
    q_conj[..., 1:] *= -1
    return q_conj


def quat_inv_np(q: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return quat_conjugate_np(q) / np.clip(np.sum(q**2, axis=-1, keepdims=True), eps, None)


def quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    if q1.shape != q2.shape:
        raise ValueError(f"Shape mismatch: {q1.shape} != {q2.shape}")

    orig_shape = q1.shape
    q1 = q1.reshape(-1, 4)
    q2 = q2.reshape(-1, 4)

    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]

    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))

    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)

    return np.stack([w, x, y, z], axis=-1).reshape(orig_shape)


def quat_apply_np(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    orig_shape = vec.shape
    quat = quat.reshape(-1, 4)
    vec = vec.reshape(-1, 3)

    xyz = quat[:, 1:]
    t = np.cross(xyz, vec) * 2
    res = vec + quat[:, 0:1] * t + np.cross(xyz, t)
    return res.reshape(orig_shape)


def subtract_frame_transforms_np(t01: np.ndarray, q01: np.ndarray, t02: np.ndarray | None = None, q02: np.ndarray | None = None):
    q10 = quat_inv_np(q01)
    q12 = quat_mul_np(q10, q02) if q02 is not None else q10

    diff_t = (t02 - t01) if t02 is not None else -t01
    t12 = quat_apply_np(q10, diff_t)
    return t12, q12


def collect_npz_files(input_dir: str, *, allow_recursive: bool = False) -> list[str]:
    """Collect all NPZ files from input directory (non-recursive by default to prevent cross-run mix-ins)."""
    pattern = os.path.join(input_dir, "*.npz")
    files = sorted(glob.glob(pattern))

    if len(files) == 0 and allow_recursive:
        pattern = os.path.join(input_dir, "**", "*.npz")
        files = sorted(glob.glob(pattern, recursive=True))

    return files


def check_terminal_robot_upright(data: Any) -> tuple[bool, str]:
    """Verify the robot finishes a terminal rollout window upright and stable (not crouched or falling)."""
    pg_z_seq = np.asarray(data["project_gravity"], dtype=np.float64)[:, 2]
    pg_z = float(pg_z_seq[-1])
    if pg_z >= -0.90:
        return False, f"robot_tilted(pg_z={pg_z:.3f})"
    w_pg = min(10, pg_z_seq.size)
    if w_pg >= 2:
        tail_max_pg_z = float(np.max(pg_z_seq[-w_pg:]))
        if tail_max_pg_z >= -0.86:
            return False, f"robot_unstable_tail(max_pg_z={tail_max_pg_z:.3f})"

    if "root_pos_w" in data:
        rz = np.asarray(data["root_pos_w"], dtype=np.float64)[:, 2]
        if float(rz[-1]) < 0.58:
            return False, f"robot_not_upright(end_z={float(rz[-1]):.3f})"
        w_rz = min(10, rz.size)
        if float(np.min(rz[-w_rz:])) < 0.52:
            return False, f"robot_crouched_tail(min_z={float(np.min(rz[-w_rz:])):.3f})"

    if "root_lin_vel_w" in data:
        end_vz = float(np.asarray(data["root_lin_vel_w"], dtype=np.float64)[-1, 2])
        if end_vz < -0.35:
            return False, f"robot_falling_end(vz={end_vz:.3f})"

    return True, "ok"


def check_terminal_physics_gate(data: Any) -> tuple[bool, str]:
    """Physics-only completion gate for terminal rollout windows (`rollout_end >= max_t - 1`)."""
    has_anchor_goal = all(k in data for k in ("anchor_pos_w", "anchor_quat_w", "target_obj_pos_b"))
    if has_anchor_goal:
        anc_p_last = np.asarray(data["anchor_pos_w"][-1], dtype=np.float64)
        anc_q_last = np.asarray(data["anchor_quat_w"][-1], dtype=np.float64)
        goal_p_w = anc_p_last + quat_apply_np(
            anc_q_last, np.asarray(data["target_obj_pos_b"][-1], dtype=np.float64)
        )
        z_max_landed = float(goal_p_w[2]) + 0.025
    else:
        z_max_landed = 0.195

    R_obj_last = matrix_from_quat_np(np.asarray(data["obj_quat_w"][-1], dtype=np.float64))
    if "anchor_quat_w" in data and "target_obj_quat_b" in data:
        anc_q_last = np.asarray(data["anchor_quat_w"][-1], dtype=np.float64)
        goal_q_w = quat_mul_np(anc_q_last, np.asarray(data["target_obj_quat_b"][-1], dtype=np.float64))
        R_goal_last = matrix_from_quat_np(goal_q_w)
        obj_up_align = float(np.dot(R_obj_last[:, 2], R_goal_last[:, 2]))
    else:
        obj_up_align = float(R_obj_last[2, 2])
    if obj_up_align < 0.94:
        return False, f"box_tilted(up_align={obj_up_align:.3f})"

    obj_z_last = float(data["obj_pos_w"][-1, 2])
    if obj_z_last > z_max_landed:
        return False, f"box_not_landed(z={obj_z_last:.3f}, max={z_max_landed:.3f})"

    obj_v_last = float(np.linalg.norm(data["obj_lin_vel_w"][-1]))
    if obj_v_last > 0.08:
        return False, f"box_moving(v={obj_v_last:.3f})"

    hands_c = bool(np.asarray(data["hands_contact_label"][-1]).item())
    if hands_c:
        return False, "hands_still_in_contact"

    return check_terminal_robot_upright(data)


def process_data_to_dict(
    npz_path: str,
    hindsight_relabel: bool = False,
    zero_pad_vel: bool = False,
    prepend_stand_start: bool = False,
    q_stand_bfs: np.ndarray | None = None,
    fk_stand: FastTreeKinematics | None = None,
    upright_filter: bool = True,
    box_size_xyz: tuple[float, float, float] = (0.34, 0.30, 0.28),
) -> tuple[dict[str, np.ndarray] | None, bool, bool, str]:
    """Convert one 50 Hz rollout `.npz` to 10 Hz `sugar_il` episode dict."""
    with np.load(npz_path, allow_pickle=True) as data:
        stride = 5

        rollout_start = int(data["rollout_start"])
        rollout_end = int(data["rollout_end"])
        original_max_timestep = int(data["original_max_timestep"])
        is_terminal = rollout_end >= (original_max_timestep - 1)

        if is_terminal:
            if hindsight_relabel:
                ok_phys, gate_reason = check_terminal_physics_gate(data)
                if not ok_phys:
                    return None, False, False, gate_reason
            elif upright_filter:
                ok_up, up_reason = check_terminal_robot_upright(data)
                if not ok_up:
                    return None, False, False, up_reason

        action_full = np.concatenate(
            [
                data["ref_joint_pos"],  # T, 29
                data["ref_root_lin_vel_b"],  # T, 3
                data["ref_root_ang_vel_b"],  # T, 3
                data["ref_contact_label"][:, None],  # T, 1
            ],
            axis=-1,
        ).astype(np.float32)

        t_total = int(action_full.shape[0])
        idx_10 = np.arange(0, t_total, stride, dtype=np.int64)
        if is_terminal and len(idx_10) > 0 and idx_10[-1] != (t_total - 1):
            if (t_total - 1) - int(idx_10[-1]) >= 3:
                idx_10 = np.append(idx_10, t_total - 1)
            else:
                idx_10[-1] = t_total - 1

        action_10 = action_full[idx_10]
        last_action_10 = np.concatenate([action_10[0:1], action_10[:-1]], axis=0)

        target_pos_b = data["target_obj_pos_b"][idx_10].astype(np.float32)
        target_ori_b = matrix_from_quat_np(data["target_obj_quat_b"])[idx_10, :, :2].reshape(-1, 6).astype(np.float32)

        goal_p_w_single: np.ndarray | None = None
        goal_q_w_single: np.ndarray | None = None
        # M2.1 HER: Strictly terminal windows only, recomputed in anchor frame using final settled box pose
        if hindsight_relabel and is_terminal:
            anchor_p = data["anchor_pos_w"][idx_10].astype(np.float64)
            anchor_q = data["anchor_quat_w"][idx_10].astype(np.float64)
            goal_p_w_single = data["obj_pos_w"][-1:].astype(np.float64)
            goal_q_w_single = data["obj_quat_w"][-1:].astype(np.float64)
            goal_p_w = np.broadcast_to(goal_p_w_single, anchor_p.shape)
            goal_q_w = np.broadcast_to(goal_q_w_single, anchor_q.shape)
            her_pos_b, her_quat_b = subtract_frame_transforms_np(anchor_p, anchor_q, goal_p_w, goal_q_w)
            target_pos_b = her_pos_b.astype(np.float32)
            target_ori_b = matrix_from_quat_np(her_quat_b)[:, :, :2].reshape(-1, 6).astype(np.float32)
        elif "anchor_pos_w" in data and "anchor_quat_w" in data and "target_obj_quat_b" in data:
            anc_p0 = np.asarray(data["anchor_pos_w"][0:1], dtype=np.float64)
            anc_q0 = np.asarray(data["anchor_quat_w"][0:1], dtype=np.float64)
            goal_p_w_single = anc_p0 + quat_apply_np(anc_q0, np.asarray(data["target_obj_pos_b"][0:1], dtype=np.float64))
            goal_q_w_single = quat_mul_np(anc_q0, np.asarray(data["target_obj_quat_b"][0:1], dtype=np.float64))

        episode_data: dict[str, np.ndarray] = {
            "obj_pos_b": data["obj_pos_b"][idx_10].astype(np.float32),
            "obj_ori_b": matrix_from_quat_np(data["obj_quat_b"])[idx_10, :, :2].reshape(-1, 6).astype(np.float32),
            "joint_pos": data["joint_pos"][idx_10].astype(np.float32),
            "project_gravity": data["project_gravity"][idx_10].astype(np.float32),
            "target_obj_pos_b": target_pos_b,
            "target_obj_ori_b": target_ori_b,
            "action": action_10,
            "last_action": last_action_10,
        }
        # Persist 17 geometric floats for zero-storage online GPU depth synthesis during Depth Generator training
        if all(k in data for k in ("root_pos_w", "root_quat_w", "obj_pos_w", "obj_quat_w")):
            episode_data["root_pos_w"] = data["root_pos_w"][idx_10].astype(np.float32)
            episode_data["root_quat_w"] = data["root_quat_w"][idx_10].astype(np.float32)
            episode_data["obj_pos_w"] = data["obj_pos_w"][idx_10].astype(np.float32)
            episode_data["obj_quat_w"] = data["obj_quat_w"][idx_10].astype(np.float32)
            episode_data["box_size"] = np.broadcast_to(
                np.asarray(box_size_xyz, dtype=np.float32).reshape(1, 3), (len(idx_10), 3)
            ).copy()

        start_padded = False
        end_padded = False

        if rollout_start == 0:
            if prepend_stand_start:
                if q_stand_bfs is None:
                    q_stand_bfs = build_g1_actuator_params(G1_ISAACLAB_BFS_JOINT_NAMES, device="cpu").default_joint_pos.numpy()
                q_stand_row = q_stand_bfs.astype(np.float32).reshape(1, 29)
                a_stand = np.zeros((1, 36), dtype=np.float32)
                a_stand[0, :29] = q_stand_row[0]
                a0 = episode_data["action"][0:1]
                alphas = np.array([0.25, 0.50, 0.75], dtype=np.float32)[:, None]
                obs_alphas = np.array([0.0, 0.25, 0.50], dtype=np.float32)[:, None]
                pre_actions = (1.0 - alphas) * a_stand + alphas * a0  # (3, 36)
                pre_last_actions = np.concatenate([a_stand, pre_actions[:-1]], axis=0)
                pre_joint_pos = (1.0 - obs_alphas) * q_stand_row + obs_alphas * episode_data["joint_pos"][0:1]

                pg_stand = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
                pre_pg_raw = (1.0 - obs_alphas) * pg_stand + obs_alphas * episode_data["project_gravity"][0:1]
                pre_pg = pre_pg_raw / np.clip(np.linalg.norm(pre_pg_raw, axis=-1, keepdims=True), 1e-8, None)

                # Recompute physically consistent anchor-relative `obj_*_b` & `target_obj_*_b` when world root pose exists
                pre_kin: dict[str, np.ndarray] = {}
                if all(k in data for k in ("root_pos_w", "root_quat_w", "obj_pos_w", "obj_quat_w")):
                    if fk_stand is None:
                        urdf_p = _FUSION_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
                        fk_stand = FastTreeKinematics(
                            urdf_or_xml_path=urdf_p if urdf_p.is_file() else None,
                            env_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES,
                            tracked_body_names=["torso_link"],
                            device="cpu",
                        )
                    r_p0 = np.asarray(data["root_pos_w"][0], dtype=np.float64)
                    r_q0 = np.asarray(data["root_quat_w"][0], dtype=np.float64)
                    r_q0 = r_q0 / np.clip(np.linalg.norm(r_q0), 1e-12, None)
                    yaw0 = float(np.arctan2(2.0 * (r_q0[0] * r_q0[3] + r_q0[1] * r_q0[2]), 1.0 - 2.0 * (r_q0[2] ** 2 + r_q0[3] ** 2)))
                    rq_stand = np.array([np.cos(0.5 * yaw0), 0.0, 0.0, np.sin(0.5 * yaw0)], dtype=np.float64)
                    if float(np.dot(rq_stand, r_q0)) < 0.0:
                        rq_stand = -rq_stand
                    oa64 = obs_alphas.astype(np.float64)
                    rq_pre = (1.0 - oa64) * rq_stand[None, :] + oa64 * r_q0[None, :]
                    rq_pre /= np.clip(np.linalg.norm(rq_pre, axis=-1, keepdims=True), 1e-12, None)
                    v_b_pre = pre_actions[:, 29:32].astype(np.float64)
                    v_w_pre = quat_apply_np(rq_pre, v_b_pre)
                    dt_10 = 0.10
                    rp_pre = np.zeros((3, 3), dtype=np.float64)
                    cur_p = r_p0.copy()
                    for k_back in (2, 1, 0):
                        cur_p = cur_p - v_w_pre[k_back] * dt_10
                        rp_pre[k_back] = cur_p
                    rp_pre[:, 2] = (1.0 - oa64[:, 0]) * 0.76 + oa64[:, 0] * float(r_p0[2])
                    with torch.no_grad():
                        fk_pre = fk_stand(
                            torch.from_numpy(rp_pre.astype(np.float32)),
                            torch.from_numpy(rq_pre.astype(np.float32)),
                            torch.from_numpy(pre_joint_pos),
                        )
                    anc_p_pre = fk_pre.tracked_pos_w[:, 0, :].numpy().astype(np.float64)
                    anc_q_pre = fk_pre.tracked_quat_w[:, 0, :].numpy().astype(np.float64)
                    op0 = np.broadcast_to(np.asarray(data["obj_pos_w"][0:1], dtype=np.float64), (3, 3))
                    oq0 = np.broadcast_to(np.asarray(data["obj_quat_w"][0:1], dtype=np.float64), (3, 4))
                    ob_p, ob_q = subtract_frame_transforms_np(anc_p_pre, anc_q_pre, op0, oq0)
                    pre_kin["obj_pos_b"] = ob_p.astype(np.float32)
                    pre_kin["obj_ori_b"] = matrix_from_quat_np(ob_q)[:, :, :2].reshape(3, 6).astype(np.float32)
                    pre_kin["root_pos_w"] = rp_pre.astype(np.float32)
                    pre_kin["root_quat_w"] = rq_pre.astype(np.float32)
                    pre_kin["obj_pos_w"] = op0.astype(np.float32)
                    pre_kin["obj_quat_w"] = oq0.astype(np.float32)
                    if goal_p_w_single is not None and goal_q_w_single is not None:
                        gp3 = np.broadcast_to(goal_p_w_single, (3, 3))
                        gq3 = np.broadcast_to(goal_q_w_single, (3, 4))
                        tb_p, tb_q = subtract_frame_transforms_np(anc_p_pre, anc_q_pre, gp3, gq3)
                        pre_kin["target_obj_pos_b"] = tb_p.astype(np.float32)
                        pre_kin["target_obj_ori_b"] = matrix_from_quat_np(tb_q)[:, :, :2].reshape(3, 6).astype(np.float32)

                for key in episode_data.keys():
                    if key == "action":
                        episode_data[key] = np.concatenate([pre_actions, episode_data[key]], axis=0)
                    elif key == "last_action":
                        episode_data[key][0:1] = pre_actions[-1:]
                        episode_data[key] = np.concatenate([pre_last_actions, episode_data[key]], axis=0)
                    elif key == "joint_pos":
                        episode_data[key] = np.concatenate([pre_joint_pos, episode_data[key]], axis=0)
                    elif key == "project_gravity":
                        episode_data[key] = np.concatenate([pre_pg.astype(np.float32), episode_data[key]], axis=0)
                    elif key in pre_kin:
                        episode_data[key] = np.concatenate([pre_kin[key], episode_data[key]], axis=0)
                    else:
                        first_frame = episode_data[key][0:1]
                        episode_data[key] = np.concatenate([np.repeat(first_frame, 3, axis=0), episode_data[key]], axis=0)
            else:
                for key in episode_data.keys():
                    first_frame = episode_data[key][0:1]
                    episode_data[key] = np.concatenate([first_frame, episode_data[key]], axis=0)
            start_padded = True

        if is_terminal:
            # Pad 10 frames (`horizon + 2` for `horizon=8, pad_after=0`) so `SequenceSampler` genuinely samples
            # both the braking frame `idx=M` and zero-velocity stationary fixed-point frames `idx=M+1, M+2` as `obs`!
            n_end_pad = 10
            orig_last_action = episode_data["action"][-1:].copy()
            for key in episode_data.keys():
                last_frame = episode_data[key][-1:]
                padding = np.repeat(last_frame, n_end_pad, axis=0)
                if zero_pad_vel and key == "action":
                    padding[:, 29:36] = 0.0
                elif zero_pad_vel and key == "last_action":
                    pad_act = orig_last_action.copy()
                    pad_act[:, 29:36] = 0.0
                    padding[0:1] = orig_last_action
                    padding[1:] = np.repeat(pad_act, n_end_pad - 1, axis=0)
                episode_data[key] = np.concatenate([episode_data[key], padding], axis=0)
            end_padded = True

        return episode_data, start_padded, end_padded, "ok"


def export_union_normalizer(
    combined_by_key: dict[str, np.ndarray],
    base_ckpt_path: str | Path,
    out_normalizer_path: str | Path,
    quantile_clip: float = 1.0,
) -> Any:
    """Build & save a `LinearNormalizer` whose `[min, max]` is the union of base ckpt & new dataset.

    When `0.5 < quantile_clip < 1.0` (e.g. `0.999`), new-dataset extremes are computed via
    `[1 - q, q]` quantiles before taking the union with the base checkpoint so single outlier spikes
    (such as transient yaw-rate bursts) do not blow up normalization scales.
    """
    import dill
    from sugar_il.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer

    with open(base_ckpt_path, "rb") as f:
        payload = torch.load(f, pickle_module=dill, map_location="cpu")

    sd = payload["state_dicts"]["model"]
    old_stats: dict[str, dict[str, torch.Tensor]] = {}
    prefix = "normalizer.params_dict."
    for k, v in sd.items():
        if not k.startswith(prefix):
            continue
        rest = k[len(prefix) :]
        parts = rest.split(".")
        if len(parts) == 3 and parts[1] == "input_stats":
            field, stat_name = parts[0], parts[2]
            old_stats.setdefault(field, {})[stat_name] = v.detach().cpu().float().clone()

    if not old_stats:
        raise ValueError(f"No `normalizer.params_dict.*.input_stats.*` found in `{base_ckpt_path}`.")

    union_norm = LinearNormalizer()
    output_min, output_max, range_eps = -1.0, 1.0, 1e-4

    use_q = 0.5 < float(quantile_clip) < 1.0
    q_hi = float(quantile_clip)
    q_lo = 1.0 - q_hi
    tag = f"quantile=[{q_lo:.4g}, {q_hi:.4g}]" if use_q else "exact min/max"
    print(f"\n[Normalizer Union Protection] Comparing base ckpt vs new dataset ranges ({tag}):")
    _GEOM_SKIP = {"root_pos_w", "root_quat_w", "obj_pos_w", "obj_quat_w", "box_size"}
    for field, arr in combined_by_key.items():
        if field in _GEOM_SKIP:
            continue
        arr_2d = np.asarray(arr, dtype=np.float32).reshape(-1, arr.shape[-1])
        t_arr = torch.from_numpy(arr_2d)
        if use_q and arr_2d.shape[0] >= 16:
            qs = np.quantile(arr_2d, [q_lo, q_hi], axis=0).astype(np.float32)
            new_min = torch.from_numpy(qs[0])
            new_max = torch.from_numpy(qs[1])
        else:
            new_min = t_arr.min(dim=0).values
            new_max = t_arr.max(dim=0).values
        new_mean = t_arr.mean(dim=0)
        new_std = t_arr.std(dim=0)

        if field in old_stats and "min" in old_stats[field] and "max" in old_stats[field]:
            old_min = old_stats[field]["min"]
            old_max = old_stats[field]["max"]
            u_min = torch.minimum(old_min, new_min)
            u_max = torch.maximum(old_max, new_max)
            min_shift = float((old_min - u_min).abs().max().item())
            max_shift = float((u_max - old_max).abs().max().item())
            print(f"  {field:18s}: expand_low={min_shift:.4f} | expand_high={max_shift:.4f}")
        else:
            u_min, u_max = new_min, new_max
            print(f"  {field:18s}: (no old stats, using new dataset min/max)")

        input_range = u_max - u_min
        ignore_dim = input_range < range_eps
        eff_range = input_range.clone()
        eff_range[ignore_dim] = output_max - output_min
        scale = (output_max - output_min) / eff_range
        offset = output_min - scale * u_min
        offset[ignore_dim] = (output_max + output_min) / 2.0 - u_min[ignore_dim]

        union_norm[field] = SingleFieldLinearNormalizer.create_manual(
            scale=scale.float(),
            offset=offset.float(),
            input_stats_dict={
                "min": u_min.float(),
                "max": u_max.float(),
                "mean": new_mean.float(),
                "std": new_std.float(),
            },
        )

    first_arr = next(iter(combined_by_key.values()))
    union_norm.requires_grad_(False)
    union_norm._dataset_meta = {"kind": "union", "total_frames": int(first_arr.shape[0])}

    out_p = Path(out_normalizer_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f_out:
        pickle.dump(union_norm, f_out)
    print(f"[Normalizer Union Protection] Saved union normalizer -> {out_p}")
    return union_norm


def print_rollout_diagnostics(npz_file_paths: list[str]) -> None:
    """Print terminal velocity leakage & original target error statistics across rollout `.npz` files."""
    term_lin_norms: list[float] = []
    term_ang_norms: list[float] = []
    term_goal_errs: list[float] = []
    term_phys_pass = 0
    term_total = 0

    for p in npz_file_paths:
        with np.load(p, allow_pickle=True) as d:
            rollout_end = int(d["rollout_end"])
            max_t = int(d["original_max_timestep"])
            if rollout_end >= max_t - 1:
                term_total += 1
                term_lin_norms.append(float(np.linalg.norm(d["ref_root_lin_vel_b"][-1])))
                term_ang_norms.append(float(np.linalg.norm(d["ref_root_ang_vel_b"][-1])))
                term_goal_errs.append(float(np.linalg.norm(d["obj_pos_b"][-1, :2] - d["target_obj_pos_b"][-1, :2])))
                ok, _ = check_terminal_physics_gate(d)
                term_phys_pass += int(ok)

    if term_total > 0:
        lv = np.asarray(term_lin_norms, dtype=np.float64)
        av = np.asarray(term_ang_norms, dtype=np.float64)
        ge = np.asarray(term_goal_errs, dtype=np.float64)
        print("\n[Tracker Rollout Diagnostics (Terminal Windows)]")
        print(f"  Terminal windows           : {term_total}/{len(npz_file_paths)} (physics-gate pass={term_phys_pass}/{term_total})")
        print(f"  ref_root_lin_vel_b[-1] norm: median={np.median(lv):.4f} m/s | p90={np.percentile(lv, 90):.4f} | max={lv.max():.4f}")
        print(f"  ref_root_ang_vel_b[-1] norm: median={np.median(av):.4f} rad/s | p90={np.percentile(av, 90):.4f} | max={av.max():.4f}")
        print(f"  orig target xy error[-1]   : median={np.median(ge):.4f} m | p90={np.percentile(ge, 90):.4f} | max={ge.max():.4f}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--out_zarr_name", type=str, default="il_dataset", help="Output Zarr directory name under `--data_dir`.")
    parser.add_argument("--hindsight_relabel", action="store_true", help="M2.1: Physics-only gate + HER relabel on terminal windows.")
    parser.add_argument("--zero_pad_vel", action="store_true", help="M2.1: Zero action[29:36] on terminal 10-frame end_padding.")
    parser.add_argument("--prepend_stand_start", action="store_true", help="M2.1: Prepend 3 static-stand ramp frames on t=0 windows.")
    parser.add_argument("--base_generator_ckpt", type=str, default=None, help="M2.2: Base generator.ckpt for union normalizer.")
    parser.add_argument("--export_union_normalizer", type=str, default=None, help="M2.2: Output path for union normalizer.pkl.")
    parser.add_argument(
        "--normalizer_quantile",
        type=float,
        default=1.0,
        help="Optional quantile clip in (0.5, 1.0) (e.g. 0.999) on new-dataset bounds before union normalizer (1.0 = exact min/max).",
    )
    parser.add_argument("--rl_dataset_dir", type=str, default=None, help="Optional Stage 2 `rl_dataset` dir to map re-indexed `motion_id` back to root motion ID.")
    parser.add_argument(
        "--no_upright_filter",
        action="store_true",
        help="Disable default terminal upright stand-up filtering when `--hindsight_relabel` is not set.",
    )
    parser.add_argument(
        "--box_size",
        type=str,
        default="0.34,0.30,0.28",
        help="Nominal box XYZ dimensions in metres stored as `box_size` in Zarr for online depth synthesis.",
    )
    parser.add_argument(
        "--allow_recursive",
        action="store_true",
        help="Explicitly allow recursive subdirectory `.npz` search when top-level directories are empty.",
    )
    args = parser.parse_args()
    box_size_xyz = tuple(float(x) for x in args.box_size.split(","))
    assert len(box_size_xyz) == 3, f"Expected 3 floats for --box_size, got {args.box_size}"

    rec = bool(args.allow_recursive)
    npz_file_paths = collect_npz_files(f"{args.data_dir}/raw_npz/trajectory_complete", allow_recursive=rec)
    if not npz_file_paths:
        npz_file_paths = collect_npz_files(f"{args.data_dir}/trajectory_complete", allow_recursive=rec)
    if not npz_file_paths:
        npz_file_paths = collect_npz_files(args.data_dir, allow_recursive=rec)
    if not npz_file_paths:
        raise SystemExit(
            f"No complete tracker rollouts under {args.data_dir}/raw_npz/trajectory_complete "
            f"or {args.data_dir}/trajectory_complete"
        )

    rl_ds_cand = Path(args.rl_dataset_dir) if args.rl_dataset_dir else (Path(args.data_dir).resolve().parent / "refiner" / "rl_dataset")
    root_mid_map: list[int] | None = None
    if rl_ds_cand.is_dir():
        sub_folders = sorted([d.name for d in rl_ds_cand.iterdir() if d.is_dir() and d.name.startswith("data_")])
        parsed_ids: list[int] = []
        for sname in sub_folders:
            parts = sname.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                parsed_ids.append(int(parts[1]))
            else:
                parsed_ids = []
                break
        if parsed_ids:
            root_mid_map = parsed_ids

    print_rollout_diagnostics(npz_file_paths)

    q_stand_bfs = (
        build_g1_actuator_params(G1_ISAACLAB_BFS_JOINT_NAMES, device="cpu").default_joint_pos.numpy()
        if args.prepend_stand_start
        else None
    )
    urdf_p = _FUSION_ROOT / "descriptions" / "robots" / "g1" / "g1_29dof_rev_1_0_with_rubber_hand.urdf"
    fk_stand = (
        FastTreeKinematics(
            urdf_or_xml_path=urdf_p if urdf_p.is_file() else None,
            env_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES,
            tracked_body_names=["torso_link"],
            device="cpu",
        )
        if args.prepend_stand_start
        else None
    )

    all_episode_data: list[dict[str, np.ndarray]] = []
    episode_ends: list[int] = []
    episode_motion_ids: list[int] = []
    current_end = 0
    start_padding_count = 0
    end_padding_count = 0
    rejected_reasons: dict[str, int] = {}

    print(f"Processing {len(npz_file_paths)} files...")
    for npz_path in tqdm(npz_file_paths):
        e_data, start_padded, end_padded, reason = process_data_to_dict(
            npz_path,
            hindsight_relabel=args.hindsight_relabel,
            zero_pad_vel=args.zero_pad_vel,
            prepend_stand_start=args.prepend_stand_start,
            q_stand_bfs=q_stand_bfs,
            fk_stand=fk_stand,
            upright_filter=not args.no_upright_filter,
            box_size_xyz=box_size_xyz,
        )
        if e_data is None:
            rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
            continue
        with np.load(npz_path, allow_pickle=True) as d_meta:
            m_id = int(d_meta["motion_id"]) if "motion_id" in d_meta else -1
        if root_mid_map is not None and 0 <= m_id < len(root_mid_map):
            m_id = root_mid_map[m_id]
        all_episode_data.append(e_data)
        episode_motion_ids.append(m_id)
        if start_padded:
            start_padding_count += 1
        if end_padded:
            end_padding_count += 1
        current_end += e_data["action"].shape[0]
        episode_ends.append(current_end)

    if not all_episode_data:
        raise SystemExit(f"All rollouts were filtered out! Rejections: {rejected_reasons}")

    keys = list(all_episode_data[0].keys())
    combined_by_key: dict[str, np.ndarray] = {
        key: np.concatenate([d[key] for d in all_episode_data], axis=0) for key in keys
    }

    if args.export_union_normalizer:
        if not args.base_generator_ckpt:
            raise ValueError("`--base_generator_ckpt` is required when `--export_union_normalizer` is set.")
        export_union_normalizer(
            combined_by_key=combined_by_key,
            base_ckpt_path=args.base_generator_ckpt,
            out_normalizer_path=args.export_union_normalizer,
            quantile_clip=float(args.normalizer_quantile),
        )

    import zarr

    out_zarr_path = os.path.join(args.data_dir, args.out_zarr_name)
    zroot = zarr.open(out_zarr_path, mode="w", zarr_version=2)
    data_group = zroot.create_group("data")
    meta_group = zroot.create_group("meta")

    for key, combined_data in combined_by_key.items():
        shape = combined_data.shape
        if combined_data.ndim == 2:
            chunks = (1000, shape[1])
        elif combined_data.ndim == 3:
            chunks = (1000, shape[1], shape[2])
        else:
            raise ValueError(f"Unsupported ndim: {combined_data.ndim}")
        data_group.create_dataset(name=key, data=combined_data, chunks=chunks, overwrite=True)

    meta_group.create_dataset(
        name="episode_ends",
        data=np.array(episode_ends, dtype=np.int64),
        overwrite=True,
    )
    meta_group.create_dataset(
        name="motion_ids",
        data=np.array(episode_motion_ids, dtype=np.int64),
        overwrite=True,
    )

    print(f"Successfully saved {len(all_episode_data)} episodes to {out_zarr_path}")
    if rejected_reasons:
        print(f"  Terminal gate rejections: {rejected_reasons}")
    print("\nPadding Statistics:")
    print(f"  Start padding (t=0): {start_padding_count}/{len(all_episode_data)} trajectories")
    print(f"  End padding (t=max): {end_padding_count}/{len(all_episode_data)} trajectories")


if __name__ == "__main__":
    main()
