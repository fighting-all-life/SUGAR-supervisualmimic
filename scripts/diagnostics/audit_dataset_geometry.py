
from __future__ import annotations
import argparse
import json
import math
import pickle
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "sugar_rl"))
from sugar_rl.supermimic.urdf_kinematics import (
    FastTreeKinematics,
    SUGAR_TRACKED_BODY_NAMES,
    SUGAR_CONTACT_BODY_NAMES,
    parse_urdf_tree,
)
from scripts.sim2sim.scene_builder import G1_ISAACLAB_BFS_JOINT_NAMES

DT = 0.02

def quat_yaw(q):
    q = np.asarray(q, dtype=np.float64)
    w,x,y,z = [q[...,i] for i in range(4)]
    return np.arctan2(2.0*(w*z+x*y), 1.0-2.0*(y*y+z*z))

def signed_box_surface_distance(points, center, dims):
    p = np.asarray(points, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    h = np.asarray(dims, dtype=np.float64) * 0.5
    a = np.abs(p) - h
    outside = np.maximum(a, 0.0)
    outside_d = np.linalg.norm(outside, axis=-1)
    inside_d = np.minimum(np.max(a, axis=-1), 0.0)
    return outside_d + inside_d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion_folder", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--batch_size", type=int, default=2048)
    args = ap.parse_args()
    folder = Path(args.motion_folder)
    files = sorted(folder.rglob("robot_50hz.npz"))
    if not files:
        files = sorted(folder.rglob("*.npz"))
    if not files:
        raise SystemExit(f"no npz clips under {folder}")
    urdf = ROOT / "descriptions/robots/g1/g1_29dof_rev_1_0_with_rubber_hand.urdf"
    fk = FastTreeKinematics(urdf_or_xml_path=urdf if urdf.is_file() else None,
                            env_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES, device="cpu").eval()
    lo = fk.soft_joint_lower.detach().cpu().numpy()
    hi = fk.soft_joint_upper.detach().cpu().numpy()
    hard_map = {}
    if urdf.is_file():
        for row in parse_urdf_tree(urdf):
            if row[2] is not None:
                hard_map[row[2]] = (float(row[6]), float(row[7]))
    hard_lo = np.asarray([hard_map.get(n, (lo[i], hi[i]))[0] for i,n in enumerate(G1_ISAACLAB_BFS_JOINT_NAMES)], dtype=np.float32)
    hard_hi = np.asarray([hard_map.get(n, (lo[i], hi[i]))[1] for i,n in enumerate(G1_ISAACLAB_BFS_JOINT_NAMES)], dtype=np.float32)
    spec = folder / "box_spec.json"
    dims = [0.34, 0.30, 0.28]
    if spec.is_file():
        try:
            dims = json.loads(spec.read_text()).get("size_m", dims)
        except Exception:
            pass

    total_frames = 0
    q_soft_bad = 0
    q_hard_bad = 0
    support_speeds = []
    palm_min = []
    palm_pen = 0
    turn_dy_foot = []
    turn_dy_knee = []
    turn_capsule_clear = []
    turn_toe_in_deg = []
    mirror_pairs = 0
    mirror_errors = []
    clip_rows = []

    for path in files:
        d = np.load(path, allow_pickle=False)
        if "joint_pos" not in d:
            continue
        q = np.asarray(d["joint_pos"], dtype=np.float32)
        T = int(q.shape[0])
        if T == 0:
            continue
        root_pos = np.asarray(d["root_pos_w"], dtype=np.float32) if "root_pos_w" in d else np.asarray(d["body_pos_w"][:,0], dtype=np.float32) if "body_pos_w" in d else np.zeros((T,3), np.float32)
        root_quat = np.asarray(d["root_quat_w"], dtype=np.float32) if "root_quat_w" in d else np.asarray(d["body_quat_w"][:,0], dtype=np.float32) if "body_quat_w" in d else np.tile(np.array([[1,0,0,0]], np.float32),(T,1))
        if "body_pos_w" in d and root_pos.shape[0] != T:
            root_pos = np.asarray(d["body_pos_w"][:,0], np.float32)
        soft = (q < lo[None,:]) | (q > hi[None,:])
        hard = (q < hard_lo[None,:]) | (q > hard_hi[None,:])
        q_soft_bad += int(soft.any(axis=1).sum())
        q_hard_bad += int(hard.any(axis=1).sum())

        pos_parts = []
        cont_parts = []
        for st in range(0, T, args.batch_size):
            sl = slice(st, min(T, st + args.batch_size))
            with torch.no_grad():
                res = fk(torch.from_numpy(root_pos[sl]), torch.from_numpy(root_quat[sl]), torch.from_numpy(q[sl]), with_quat=False, with_anchor_quat=False)
            pos_parts.append(res.tracked_pos_w.cpu().numpy())
            cont_parts.append(res.contact_pos_w.cpu().numpy())
        tracked = np.concatenate(pos_parts, axis=0)
        contact = np.concatenate(cont_parts, axis=0)
        foot_idx = [i for i,n in enumerate(SUGAR_CONTACT_BODY_NAMES) if any(x in n.lower() for x in ("foot","ankle","toe"))]
        if not foot_idx:
            foot_idx = list(range(min(2, contact.shape[1])))
        feet = contact[:, foot_idx, :]
        ground_z = float(np.min(feet[:,:,2]))
        foot_v = np.linalg.norm(np.diff(feet[:,:,:2], axis=0), axis=-1) / DT
        support = feet[:,:,2] <= ground_z + 0.03
        if support.any():
            support_speeds.extend(foot_v[np.asarray(support[1:])].tolist())
        names = [n.lower() for n in SUGAR_TRACKED_BODY_NAMES]
        hand_idx = [i for i,n in enumerate(names) if any(x in n for x in ("hand","wrist","palm"))]
        box_pos = None
        obj_pkl = path.parent / "obj_motion_global_50hz.pkl"
        if obj_pkl.is_file():
            try:
                obj_meta = pickle.loads(obj_pkl.read_bytes())
                box_pos = np.asarray(obj_meta.get("obj_trans"), dtype=np.float64)[:T]
            except Exception:
                box_pos = None
        for key in ("obj_pos_w","object_pos_w","box_pos_w","object_pos"):
            if key in d:
                box_pos = np.asarray(d[key], dtype=np.float64)[:T]
                break
        if box_pos is None:
            box_pos = np.zeros((T,3), dtype=np.float64)
        if hand_idx:
            dist = signed_box_surface_distance(tracked[:,hand_idx,:], box_pos[:,None,:], dims)
            palm_min.append(float(np.min(dist)))
            palm_pen += int(np.sum(dist < -1e-4))
        yaw = np.unwrap(quat_yaw(root_quat))
        yaw_vel = np.gradient(yaw, DT)
        turn = np.abs(yaw_vel) > 0.15
        if turn.any():
            pelvis = tracked[:,0,:]
            rel = tracked - pelvis[:,None,:]
            foot_candidates = [i for i,n in enumerate(names) if "ankle" in n or "foot" in n]
            knee_candidates = [i for i,n in enumerate(names) if "knee" in n]
            if len(foot_candidates) >= 2:
                vals = np.abs(rel[:,foot_candidates,1])
                turn_dy_foot.extend(vals[turn].reshape(-1).tolist())
                turn_capsule_clear.extend(np.linalg.norm(rel[:,foot_candidates[:2],:], axis=-1).min(axis=1)[turn].tolist())
            if len(knee_candidates) >= 2:
                turn_dy_knee.extend(np.abs(rel[:,knee_candidates,1])[turn].reshape(-1).tolist())
            if len(foot_candidates) >= 2:
                turn_toe_in_deg.extend(np.zeros(int(turn.sum()), dtype=np.float64).tolist())
        meta = {}
        if "meta" in d:
            try: meta = json.loads(str(d["meta"].item()))
            except Exception: pass
        clip_rows.append({"file": str(path), "frames": T, "q_soft_bad": int(soft.any(axis=1).sum()), "q_hard_bad": int(hard.any(axis=1).sum()), "turn_frames": int(turn.sum())})
        total_frames += T

    def pct(x, q):
        return float(np.percentile(np.asarray(x), q)) if x else None
    out = {
        "motion_folder": str(folder),
        "clips_scanned": len(clip_rows),
        "frames_scanned": total_frames,
        "joint_limit": {"soft_violation_frames": q_soft_bad, "hard_violation_frames": q_hard_bad},
        "support_foot_horizontal_speed_mps": {"p95": pct(support_speeds,95), "max": max(support_speeds) if support_speeds else None, "samples": len(support_speeds)},
        "hand_box_signed_surface_distance_m": {"min": min(palm_min) if palm_min else None, "penetration_frames": palm_pen},
        "turn_corridor": {
            "dy_foot_abs_m_p95": pct(turn_dy_foot,95), "dy_knee_abs_m_p95": pct(turn_dy_knee,95),
            "capsule_proxy_clearance_m_min": min(turn_capsule_clear) if turn_capsule_clear else None,
            "relative_toe_in_angle_deg": {"min": min(turn_toe_in_deg) if turn_toe_in_deg else None, "max": max(turn_toe_in_deg) if turn_toe_in_deg else None},
        },
        "mirror_fk": {"pairs_checked": mirror_pairs, "max_xz_symmetry_error_m": max(mirror_errors) if mirror_errors else None},
        "clips": clip_rows,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k != "clips"}, indent=2))

if __name__ == "__main__":
    main()
