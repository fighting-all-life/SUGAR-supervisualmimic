#!/usr/bin/env python3
"""Build Unified CarryBox v3/v4/v5 dataset, frozen scenarios, stratified DR & manifest.

Supports both OmniRetarget archives and deterministic canonical C2 synthesis for
calibrated CarryBox cycles (approach -> grasp -> lift -> carry -> soft place + retreat).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SUGAR_RL_SRC = _REPO_ROOT / "source" / "sugar_rl"
if _SUGAR_RL_SRC.is_dir() and str(_SUGAR_RL_SRC) not in sys.path:
    sys.path.insert(0, str(_SUGAR_RL_SRC))

from sugar_rl.carrybox.mirror import mirror_synthesized_clip
from sugar_rl.carrybox.names import BoxSpec, SUBJECT_SPLITS, sha256_file
from sugar_rl.carrybox.retarget import (
    export_motion_clip,
    infer_subject_split,
    parse_omniretarget_qpos,
    synthesize_full_cycle_carrybox_clip,
)
from sugar_rl.carrybox.scene import (
    ScenarioRegistry,
    ScenarioSpec,
    build_default_autonomous_scenarios,
    generate_stratified_dr_table,
    save_stratified_dr_table,
)


def _check_calibration_signoff(calibration_path: Path | None, box_spec: BoxSpec) -> dict[str, Any]:
    if calibration_path is None:
        return {"present": False, "passed": False, "sha256": None, "reason": "no_calibration_file"}
    if not calibration_path.is_file():
        return {"present": False, "passed": False, "sha256": None, "reason": f"missing:{calibration_path}"}
    data = json.loads(calibration_path.read_text(encoding="utf-8"))
    passed = bool(data.get("passed", False))
    spec_match = data.get("box_spec_sha256") in (None, box_spec.sha256())
    return {
        "present": True,
        "passed": passed and spec_match,
        "sha256": sha256_file(calibration_path),
        "spec_match": spec_match,
        "reason": "ok" if (passed and spec_match) else "calibration_failed_or_spec_mismatch",
    }


def _sample_signed_band(rng: random.Random, lo: float, hi: float) -> float:
    sign = -1.0 if rng.random() < 0.5 else 1.0
    return sign * rng.uniform(lo, hi)


_V5_FEATURE_SPEC: tuple[tuple[str, float, float, float], ...] = (
    # (param_key, lo, hi, weight) — excludes global box_yaw_rad for rotation-invariant deduplication
    ("approach_d", 0.48, 3.20, 1.0),
    ("approach_lat", -1.25, 1.25, 1.2),
    ("init_yaw_off", -1.20, 1.20, 1.2),
    ("carry_d", 0.25, 3.00, 1.0),
    ("carry_lat", -1.45, 1.45, 1.2),
    ("target_yaw_delta", -1.45, 1.45, 1.3),
    ("carry_h", 0.815, 0.845, 0.5),
    ("cadence", 0.84, 1.22, 0.5),
)


def _sample_v5_clip_params(idx: int, rng: random.Random) -> dict[str, Any]:
    """Stratified 8-regime sampler covering expanded CarryBox task & kinematic ranges."""
    # Balanced 20-slot schedule across 8 regimes:
    # 2 nominal, 3 curved_approach, 3 angled_approach, 3 wide_turn, 2 short_place,
    # 2 close_recovery, 3 sharp_pivot_carry, 2 long_sweep_multiturn
    regimes = (
        "nominal_straight",
        "curved_lateral_approach",
        "angled_turn_approach",
        "wide_turn_carry",
        "sharp_pivot_carry",
        "long_sweep_multiturn",
        "curved_lateral_approach",
        "short_precision_place",
        "close_push_recovery",
        "angled_turn_approach",
        "wide_turn_carry",
        "sharp_pivot_carry",
        "nominal_straight",
        "curved_lateral_approach",
        "short_precision_place",
        "long_sweep_multiturn",
        "angled_turn_approach",
        "wide_turn_carry",
        "close_push_recovery",
        "sharp_pivot_carry",
    )
    regime = regimes[idx % len(regimes)]
    carry_h = round(rng.uniform(0.815, 0.845), 3)
    cadence = round(rng.uniform(0.84, 1.22), 3)
    box_yaw = round(rng.uniform(-math.pi, math.pi), 3)

    if regime == "nominal_straight":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(0.80, 2.80), 3),
            approach_lat=0.0,
            init_yaw_off=0.0,
            carry_d=round(rng.uniform(0.85, 2.60), 3),
            carry_lat=round(rng.uniform(-0.50, 0.50), 3),
            target_yaw_delta=0.0,
            box_yaw=box_yaw,
            carry_h=carry_h,
            cadence=cadence,
        )
    if regime == "curved_lateral_approach":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(0.95, 3.00), 3),
            approach_lat=round(_sample_signed_band(rng, 0.35, 1.25), 3),
            init_yaw_off=round(rng.uniform(-0.65, 0.65), 3),
            carry_d=round(rng.uniform(0.80, 2.40), 3),
            carry_lat=round(rng.uniform(-0.90, 0.90), 3),
            target_yaw_delta=round(rng.uniform(-0.65, 0.65), 3),
            box_yaw=box_yaw,
            carry_h=carry_h,
            cadence=cadence,
        )
    if regime == "angled_turn_approach":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(1.00, 2.80), 3),
            approach_lat=round(rng.uniform(-1.00, 1.00), 3),
            init_yaw_off=round(_sample_signed_band(rng, 0.45, 1.20), 3),
            carry_d=round(rng.uniform(0.80, 2.40), 3),
            carry_lat=round(rng.uniform(-0.90, 0.90), 3),
            target_yaw_delta=round(rng.uniform(-0.75, 0.75), 3),
            box_yaw=box_yaw,
            carry_h=carry_h,
            cadence=cadence,
        )
    if regime == "wide_turn_carry":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(0.80, 2.50), 3),
            approach_lat=round(rng.uniform(-0.85, 0.85), 3),
            init_yaw_off=round(rng.uniform(-0.65, 0.65), 3),
            carry_d=round(rng.uniform(0.95, 2.75), 3),
            carry_lat=round(_sample_signed_band(rng, 0.55, 1.45), 3),
            target_yaw_delta=round(_sample_signed_band(rng, 0.45, 1.35), 3),
            box_yaw=box_yaw,
            carry_h=carry_h,
            cadence=cadence,
        )
    if regime == "short_precision_place":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(0.65, 2.00), 3),
            approach_lat=round(rng.uniform(-0.65, 0.65), 3),
            init_yaw_off=round(rng.uniform(-0.55, 0.55), 3),
            carry_d=round(rng.uniform(0.25, 0.90), 3),
            carry_lat=round(rng.uniform(-0.55, 0.55), 3),
            target_yaw_delta=round(rng.uniform(-0.70, 0.70), 3),
            box_yaw=box_yaw,
            carry_h=carry_h,
            cadence=cadence,
        )
    if regime == "close_push_recovery":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(0.48, 1.05), 3),
            approach_lat=round(_sample_signed_band(rng, 0.15, 0.62), 3),
            init_yaw_off=round(rng.uniform(-0.75, 0.75), 3),
            carry_d=round(rng.uniform(0.70, 2.10), 3),
            carry_lat=round(rng.uniform(-0.95, 0.95), 3),
            target_yaw_delta=round(rng.uniform(-0.85, 0.85), 3),
            box_yaw=box_yaw,
            carry_h=carry_h,
            cadence=cadence,
        )
    if regime == "sharp_pivot_carry":
        return dict(
            regime=regime,
            approach_d=round(rng.uniform(0.75, 2.10), 3),
            approach_lat=round(rng.uniform(-0.85, 0.85), 3),
            init_yaw_off=round(rng.uniform(-0.80, 0.80), 3),
            carry_d=round(rng.uniform(0.35, 1.15), 3),
            carry_lat=round(_sample_signed_band(rng, 0.35, 1.15), 3),
            target_yaw_delta=round(_sample_signed_band(rng, 0.85, 1.45), 3),
            box_yaw=box_yaw,
            carry_h=carry_h,
            cadence=cadence,
        )
    # long_sweep_multiturn
    return dict(
        regime=regime,
        approach_d=round(rng.uniform(1.80, 3.20), 3),
        approach_lat=round(_sample_signed_band(rng, 0.50, 1.25), 3),
        init_yaw_off=round(_sample_signed_band(rng, 0.40, 1.10), 3),
        carry_d=round(rng.uniform(1.80, 3.00), 3),
        carry_lat=round(_sample_signed_band(rng, 0.60, 1.45), 3),
        target_yaw_delta=round(_sample_signed_band(rng, 0.55, 1.30), 3),
        box_yaw=box_yaw,
        carry_h=carry_h,
        cadence=cadence,
    )


def _v5_param_feature_vec(p: dict[str, Any]) -> tuple[float, ...]:
    """8-D weighted normalized descriptor (excluding global ``box_yaw_rad``)."""
    return tuple(
        w * ((float(p.get(k, 0.0)) - lo) / max(1e-9, hi - lo))
        for k, lo, hi, w in _V5_FEATURE_SPEC
    )


def _v5_geom6_vec(p: dict[str, Any]) -> tuple[float, ...]:
    """6-D unweighted normalized geometric path descriptor into ``[0, 1]^6``."""
    return tuple(
        (float(p.get(k, 0.0)) - lo) / max(1e-9, hi - lo)
        for k, lo, hi, _ in _V5_FEATURE_SPEC[:6]
    )


def _mirror_v5_params(p: dict[str, Any]) -> dict[str, Any]:
    out = dict(p)
    out["approach_lat"] = -float(p.get("approach_lat", 0.0))
    out["init_yaw_off"] = -float(p.get("init_yaw_off", 0.0))
    out["carry_lat"] = -float(p.get("carry_lat", 0.0))
    out["target_yaw_delta"] = -float(p.get("target_yaw_delta", 0.0))
    out["box_yaw"] = -float(p.get("box_yaw", 0.0))
    return out


def _vec_l2_sq(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum((x - y) * (x - y) for x, y in zip(a, b))


def _v5_boundary_anchors(rng: random.Random) -> list[dict[str, Any]]:
    """Deterministic extreme corner anchors ensuring train covers every verified bound."""
    specs = [
        ("close_push_recovery", 0.48, 0.60, -0.75, 0.70, -0.80, 0.65, 0.64, 1.05),
        ("short_precision_place", 0.75, -0.40, 0.45, 0.25, 0.25, -0.65, 0.86, 1.22),
        ("long_sweep_multiturn", 3.20, 1.15, -1.00, 3.00, -1.40, -1.20, 0.64, 0.84),
        ("long_sweep_multiturn", 3.15, -1.25, 1.15, 2.95, 1.45, 1.30, 0.86, 0.86),
        ("curved_lateral_approach", 1.80, 1.25, -1.20, 1.50, 0.60, 0.55, 0.72, 1.00),
        ("angled_turn_approach", 1.60, -1.10, 1.20, 1.40, -0.90, -0.80, 0.84, 0.90),
        ("sharp_pivot_carry", 1.10, 0.45, -0.45, 0.35, 0.65, 1.45, 0.74, 1.12),
        ("sharp_pivot_carry", 0.95, -0.75, 0.75, 0.85, -1.10, -1.45, 0.66, 0.92),
        ("wide_turn_carry", 1.50, -0.75, 0.70, 2.30, 1.45, 1.38, 0.70, 0.95),
        ("wide_turn_carry", 1.35, 0.80, -0.65, 2.40, -1.45, -1.35, 0.85, 1.15),
        ("nominal_straight", 0.85, 0.00, 0.00, 0.90, 0.00, 0.00, 0.64, 0.84),
        ("nominal_straight", 2.75, 0.00, 0.00, 2.55, 0.00, 0.00, 0.86, 1.22),
        ("close_push_recovery", 0.50, -0.62, 0.75, 1.95, 0.90, -0.85, 0.82, 0.88),
        ("curved_lateral_approach", 2.90, 1.22, 0.55, 1.10, -1.00, 0.85, 0.65, 1.18),
        ("angled_turn_approach", 1.25, 0.95, -1.18, 2.15, -1.25, 1.10, 0.78, 0.86),
        ("short_precision_place", 1.90, 0.60, -0.50, 0.28, -0.50, 0.68, 0.64, 1.20),
    ]
    return [
        dict(
            regime=rg,
            approach_d=ad,
            approach_lat=al,
            init_yaw_off=iy,
            carry_d=cd,
            carry_lat=cl,
            target_yaw_delta=ty,
            box_yaw=round(rng.uniform(-math.pi, math.pi), 3),
            carry_h=round(0.815 + max(0.0, min(1.0, (ch - 0.64) / 0.22)) * 0.030, 3),
            cadence=cad,
        )
        for rg, ad, al, iy, cd, cl, ty, ch, cad in specs
    ]


def _select_diverse_v5_params(
    split: str,
    target_base: int,
    rng: random.Random,
    *,
    do_mirror: bool,
    oversample: int = 20,
    min_dist: float = 0.26,
    mirror_min_asym: float = 0.26,
    min_geom6_dist: float = 0.16,
) -> tuple[list[tuple[dict[str, Any], bool]], dict[str, Any]]:
    """Select diverse non-duplicate trajectories via 8-D/6-D FPS, mirror dedup & regime balance."""
    pool_size = max(320, int(oversample) * max(1, int(target_base)))
    pool: list[dict[str, Any]] = []
    if split == "train":
        pool.extend(_v5_boundary_anchors(rng))
    while len(pool) < pool_size:
        pool.append(_sample_v5_clip_params(len(pool), rng))

    vecs = [_v5_param_feature_vec(p) for p in pool]
    mvecs = [_v5_param_feature_vec(_mirror_v5_params(p)) for p in pool]
    mirror_asym = [math.sqrt(_vec_l2_sq(v, mv)) for v, mv in zip(vecs, mvecs)]

    vecs6 = [_v5_geom6_vec(p) for p in pool]
    mvecs6 = [_v5_geom6_vec(_mirror_v5_params(p)) for p in pool]
    mirror_asym6 = [math.sqrt(_vec_l2_sq(v, mv)) for v, mv in zip(vecs6, mvecs6)]

    # Start from the candidate farthest from the normalized feature centroid
    centroid = tuple(0.5 * w for _, _, _, w in _V5_FEATURE_SPEC)
    first_idx = max(range(len(pool)), key=lambda i: _vec_l2_sq(vecs[i], centroid))

    used = [False] * len(pool)
    selected_items: list[tuple[dict[str, Any], bool]] = []
    selected_vecs: list[tuple[float, ...]] = []
    selected_vecs6: list[tuple[float, ...]] = []

    d2_orig = [1e18] * len(pool)
    d2_mir = [1e18] * len(pool)
    d2_6_orig = [1e18] * len(pool)
    d2_6_mir = [1e18] * len(pool)

    eff_mirror_asym = max(float(mirror_min_asym), float(min_dist))
    min_d2_thresh = float(min_dist) ** 2
    min_g6 = float(min_geom6_dist)
    min_g6_sq = min_g6 ** 2

    all_regimes = (
        "nominal_straight",
        "curved_lateral_approach",
        "angled_turn_approach",
        "wide_turn_carry",
        "short_precision_place",
        "close_push_recovery",
        "sharp_pivot_carry",
        "long_sweep_multiturn",
    )
    regime_base_counts: dict[str, int] = {rg: 0 for rg in all_regimes}
    min_per_regime = max(1, target_base // 14)
    max_per_regime = max(3, int(math.ceil(target_base * 0.20)))

    def _can_mirror(idx: int) -> bool:
        if not do_mirror:
            return False
        # V2.0 strict 100% mirror balance mode (mirror_min_asym <= 0.0): ALWAYS emit exact mirror twin
        # (even for straight paths, mirroring flips first footstep L<->R and guarantees zero L/R bias!)
        if float(mirror_min_asym) <= 0.0:
            return True
        return bool(
            mirror_asym[idx] >= eff_mirror_asym
            and mirror_asym6[idx] >= min_g6
            and d2_mir[idx] >= min_d2_thresh
            and d2_6_mir[idx] >= min_g6_sq
        )

    def _accept(idx: int) -> None:
        used[idx] = True
        use_mirror = _can_mirror(idx)
        selected_items.append((pool[idx], use_mirror))
        rg = str(pool[idx].get("regime", "nominal_straight"))
        regime_base_counts[rg] = regime_base_counts.get(rg, 0) + 1
        new_vecs = [vecs[idx], mvecs[idx]] if use_mirror else [vecs[idx]]
        new_vecs6 = [vecs6[idx], mvecs6[idx]] if use_mirror else [vecs6[idx]]
        selected_vecs.extend(new_vecs)
        selected_vecs6.extend(new_vecs6)
        for j in range(len(pool)):
            if used[j]:
                continue
            vj, mvj = vecs[j], mvecs[j]
            for sv in new_vecs:
                do = _vec_l2_sq(vj, sv)
                if do < d2_orig[j]:
                    d2_orig[j] = do
                dm = _vec_l2_sq(mvj, sv)
                if dm < d2_mir[j]:
                    d2_mir[j] = dm
            vj6, mvj6 = vecs6[j], mvecs6[j]
            for sv6 in new_vecs6:
                do6 = _vec_l2_sq(vj6, sv6)
                if do6 < d2_6_orig[j]:
                    d2_6_orig[j] = do6
                dm6 = _vec_l2_sq(mvj6, sv6)
                if dm6 < d2_6_mir[j]:
                    d2_6_mir[j] = dm6

    _accept(first_idx)
    while len(selected_items) < target_base:
        # Tier 0: regimes below min_per_regime; Tier 1: regimes below max_per_regime; Tier 2: any eligible
        best_by_tier = [(-1, -1.0), (-1, -1.0), (-1, -1.0)]
        for j in range(len(pool)):
            if used[j]:
                continue
            if d2_orig[j] < min_d2_thresh or d2_6_orig[j] < min_g6_sq:
                continue
            use_m_j = _can_mirror(j)
            sc_d2 = min(d2_orig[j], d2_mir[j]) if use_m_j else d2_orig[j]
            rg_cnt = regime_base_counts.get(str(pool[j].get("regime", "nominal_straight")), 0)
            tier = 0 if rg_cnt < min_per_regime else (1 if rg_cnt < max_per_regime else 2)
            if sc_d2 > best_by_tier[tier][1]:
                best_by_tier[tier] = (j, sc_d2)
        chosen = next((idx for idx, _ in best_by_tier if idx >= 0), -1)
        if chosen < 0:
            break
        _accept(chosen)

    def _nn_stats(vs: list[tuple[float, ...]]) -> list[float]:
        out: list[float] = []
        n_v = len(vs)
        for i in range(n_v):
            vi = vs[i]
            best = 1e18
            for j in range(n_v):
                if i == j:
                    continue
                d2 = _vec_l2_sq(vi, vs[j])
                if d2 < best:
                    best = d2
            out.append(math.sqrt(best) if best < 1e18 else 0.0)
        return sorted(out)

    nn_sorted = _nn_stats(selected_vecs)
    nn6_sorted = _nn_stats(selected_vecs6)

    # Parameter ranges over all kept clips (originals + mirrors)
    all_params: list[dict[str, Any]] = []
    for p, m_flag in selected_items:
        all_params.append(p)
        if m_flag:
            all_params.append(_mirror_v5_params(p))
    param_ranges = {
        k: [round(min(float(p[k]) for p in all_params), 3), round(max(float(p[k]) for p in all_params), 3)]
        for k, _, _, _ in _V5_FEATURE_SPEC
    }
    param_ranges["box_yaw"] = [
        round(min(float(p["box_yaw"]) for p in all_params), 3),
        round(max(float(p["box_yaw"]) for p in all_params), 3),
    ]

    skipped_mirrors = sum(1 for _, m_flag in selected_items if do_mirror and not m_flag)
    stats = {
        "pool_size": len(pool),
        "selected_base": len(selected_items),
        "final_clips": len(all_params),
        "skipped_redundant_mirrors": skipped_mirrors,
        "min_nn_dist": round(nn_sorted[0], 4) if nn_sorted else 0.0,
        "median_nn_dist": round(nn_sorted[len(nn_sorted) // 2], 4) if nn_sorted else 0.0,
        "p95_nn_dist": round(nn_sorted[int(0.95 * (len(nn_sorted) - 1))], 4) if nn_sorted else 0.0,
        "min_geom6_nn_dist": round(nn6_sorted[0], 4) if nn6_sorted else 0.0,
        "median_geom6_nn_dist": round(nn6_sorted[len(nn6_sorted) // 2], 4) if nn6_sorted else 0.0,
        "param_ranges": param_ranges,
    }
    return selected_items, stats


def _clean_stale_clip_dirs(out_dir: Path) -> int:
    removed = 0
    for base in (out_dir, out_dir / "train", out_dir / "val", out_dir / "test"):
        if not base.is_dir():
            continue
        for child in base.iterdir():
            if child.is_dir() and child.name.startswith("data_"):
                shutil.rmtree(child)
                removed += 1
    return removed


def _clip_result_entry(
    clip: Any,
    job: dict[str, Any],
    *,
    clip_name: str,
    scenario_suffix: str,
    box_yaw: float,
    mirrored: bool,
    mirror_source_clip: str | None = None,
) -> dict[str, Any]:
    sign = -1.0 if mirrored else 1.0
    init_yaw = box_yaw + sign * float(job.get("init_yaw_off", 0.0))
    tgt_yaw = box_yaw + sign * float(job.get("target_yaw_delta", 0.0))
    return {
        "split": job["split"],
        "clip_record": {
            "clip_name": clip_name,
            "split": job["split"],
            "subject": job["sub"],
            "parent_id": clip.parent_id,
            "regime": job.get("regime", "nominal"),
            "num_frames": len(clip.joint_pos),
            "feasible_ratio": round(clip.feasible_ratio, 4),
            "approach_dist_m": job["approach_d"],
            "approach_lateral_m": round(sign * float(job.get("approach_lat", 0.0)), 3),
            "robot_init_yaw_offset_rad": round(sign * float(job.get("init_yaw_off", 0.0)), 3),
            "carry_dist_m": job["carry_d"],
            "carry_lateral_m": round(sign * float(job["carry_lat"]), 3),
            "target_yaw_delta_rad": round(sign * float(job.get("target_yaw_delta", 0.0)), 3),
            "mirrored": mirrored,
            "mirror_source_clip": mirror_source_clip,
            "box_face_flip": False,
            "fixed_target_pos": list(clip.fixed_target_pos),
        },
        "ref_scenario": (
            ScenarioSpec(
                scenario_id=f"{job['split']}_ref_{job['idx']:04d}{scenario_suffix}",
                split=f"{job['split']}_reference",
                mode="reference",
                clip_name=clip_name,
                robot_start_pos=clip.body_pos_w[0][0],
                robot_start_yaw=init_yaw,
                box_start_pos=clip.obj_pos_w[0],
                box_start_yaw=box_yaw,
                target_pos=clip.fixed_target_pos,
                target_yaw=tgt_yaw,
                approach_dist_m=job["approach_d"],
                carry_dist_m=job["carry_d"],
                seed=job["seed"],
                parent_id=clip.parent_id,
            ).to_dict()
            if job["split"] in ("train", "val")
            else None
        ),
    }


def _build_one_clip_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker entrypoint for deterministic parallel clip synthesis, DiPLO mirror & export."""
    box_spec = BoxSpec.from_dict(job["box_spec"])
    src_prior = None
    parent_id = job["parent_id"]
    if job["archive_path"]:
        try:
            parsed = parse_omniretarget_qpos(job["archive_path"])
            src_prior = [float(x) for x in parsed["joint_pos"][0]]
            parent_id = Path(job["archive_path"]).stem
        except Exception:
            src_prior = None

    clip = synthesize_full_cycle_carrybox_clip(
        clip_name=job["clip_name"],
        box_spec=box_spec,
        split=job["split"],
        parent_id=parent_id,
        approach_dist_m=job["approach_d"],
        carry_dist_m=job["carry_d"],
        carry_lateral_m=job["carry_lat"],
        carry_height_m=job["carry_h"],
        box_yaw_rad=job["box_yaw"],
        seed=job["seed"],
        source_joint_prior=src_prior,
        approach_lateral_m=float(job.get("approach_lat", 0.0)),
        robot_init_yaw_offset_rad=float(job.get("init_yaw_off", 0.0)),
        target_yaw_delta_rad=float(job.get("target_yaw_delta", 0.0)),
        step_cadence_scale=float(job.get("cadence", 1.0)),
        regime=str(job.get("regime", "nominal")),
    )
    clip.metadata["mirrored"] = False
    clip.metadata["box_face_flip"] = False
    compressed = bool(job.get("compressed", False))

    if not job["no_export_arrays"]:
        export_motion_clip(clip, Path(job["clip_parent_dir"]) / job["clip_name"], compressed=compressed)

    entries = [
        _clip_result_entry(
            clip,
            job,
            clip_name=job["clip_name"],
            scenario_suffix="",
            box_yaw=job["box_yaw"],
            mirrored=False,
        )
    ]

    if job.get("mirror_clip_name"):
        m_name = str(job["mirror_clip_name"])
        m_clip = mirror_synthesized_clip(clip, new_clip_name=m_name)
        if not job["no_export_arrays"]:
            export_motion_clip(m_clip, Path(job["clip_parent_dir"]) / m_name, compressed=compressed)
        entries.append(
            _clip_result_entry(
                m_clip,
                job,
                clip_name=m_name,
                scenario_suffix="_mirror",
                box_yaw=-job["box_yaw"],
                mirrored=True,
                mirror_source_clip=job["clip_name"],
            )
        )

    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Unified CarryBox v3/v4/v5 dataset & frozen scenarios.")
    parser.add_argument("--version", choices=["candidate", "v3", "v4", "v5"], default="v4")
    parser.add_argument("--output-dir", type=str, default="data/CarryBoxUnified", help="Output directory (default: single flat data/CarryBoxUnified).")
    parser.add_argument("--split-dirs", action="store_true", help="Optional: place clips into train/val/test subdirs instead of a single flat SUGAR folder.")
    parser.add_argument("--archive", type=str, default=None, help="Optional OmniRetarget qpos archive directory.")
    parser.add_argument("--box-spec", type=str, default=None, help="Optional calibrated box_spec.json path.")
    parser.add_argument("--calibration", type=str, default=None, help="Optional calibration_signoff.json path.")
    parser.add_argument("--lift-cycles", type=int, default=1, help="Number of lift-carry-place cycles per take.")
    parser.add_argument("--grasp-candidate", type=str, default="bilateral_y_palm")
    parser.add_argument("--drive-trace", type=str, default=None, help="Optional drive-trace metadata directory.")
    parser.add_argument("--hold-dir", type=str, default=None, help="Optional hold-test verification directory.")
    parser.add_argument("--num-train", type=int, default=None, help="Base train clips before mirror (default: 58 for v4, 140 for v5 -> ~260 diverse deduplicated clips).")
    parser.add_argument("--num-val", type=int, default=None, help="Base val clips before mirror (default: 12 for v4, 20 for v5).")
    parser.add_argument("--num-test", type=int, default=None, help="Base test clips before mirror (default: 7 for v4, 15 for v5).")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--compressed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write compressed .npz files (default: True for v5, False for v3/v4).",
    )
    parser.add_argument(
        "--mirror-splits",
        type=str,
        default="all",
        help="DiPLO bilateral XZ-plane mirror augmentation (no box face flipping): 'all', 'none', or comma-separated splits (e.g. 'train,val').",
    )
    parser.add_argument("--no-mirror-augment", action="store_true", help="Disable DiPLO bilateral mirror augmentation.")
    parser.add_argument("--diversity-oversample", type=int, default=20, help="Candidate oversampling multiplier for v5 FPS deduplication.")
    parser.add_argument("--min-diversity-dist", type=float, default=None, help="Minimum normalized 8-D L2 spacing for v5 FPS pruning (default: 0.26 for v5, 0.0 for v3/v4).")
    parser.add_argument("--mirror-min-asym", type=float, default=None, help="Minimum left-right asymmetry distance to emit mirror twin (default: 0.26 for v5, 0.0 for v3/v4).")
    parser.add_argument("--min-geom6-dist", type=float, default=None, help="Minimum unweighted 6-D geometric L2 spacing for v5 pruning (default: 0.16 for v5, 0.0 for v3/v4).")
    parser.add_argument(
        "--clean-output",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Remove stale data_* clip dirs under output-dir before rebuilding (default: True for v5, False for v3/v4).",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="Parallel worker processes.")
    parser.add_argument("--no-export-arrays", action="store_true", help="Skip numpy/pkl clip writing (metadata-only smoke).")
    args = parser.parse_args()

    is_v5 = args.version == "v5"
    num_train = int(args.num_train) if args.num_train is not None else (140 if is_v5 else 58)
    num_val = int(args.num_val) if args.num_val is not None else (20 if is_v5 else 12)
    num_test = int(args.num_test) if args.num_test is not None else (15 if is_v5 else 7)
    use_compressed = bool(is_v5) if args.compressed is None else bool(args.compressed)
    min_div_dist = float(args.min_diversity_dist) if args.min_diversity_dist is not None else (0.26 if is_v5 else 0.0)
    mirror_min_asym = float(args.mirror_min_asym) if args.mirror_min_asym is not None else 0.0
    min_geom6_dist = float(args.min_geom6_dist) if args.min_geom6_dist is not None else (0.16 if is_v5 else 0.0)
    clean_output = bool(is_v5) if args.clean_output is None else bool(args.clean_output)

    if args.no_mirror_augment or args.mirror_splits.strip().lower() == "none":
        mirror_splits: set[str] = set()
    elif args.mirror_splits.strip().lower() == "all":
        mirror_splits = {"train", "val", "test"}
    else:
        mirror_splits = {s.strip().lower() for s in args.mirror_splits.split(",") if s.strip()}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if clean_output and not args.no_export_arrays:
        removed_stale = _clean_stale_clip_dirs(out_dir)
        if removed_stale:
            print(f"[CarryBoxUnified] Cleaned {removed_stale} stale clip dir(s) under {out_dir}")

    box_spec = BoxSpec.load(args.box_spec) if args.box_spec else BoxSpec.default_carrybox()
    box_spec_path = box_spec.save(out_dir / "box_spec.json")

    cal_info = _check_calibration_signoff(Path(args.calibration) if args.calibration else None, box_spec)
    # Only promote training_candidate=True for v3/v4/v5 when calibration signoff passed
    training_candidate = bool(args.version in ("v3", "v4", "v5") and cal_info["passed"])

    # Discover optional OmniRetarget archive clips
    archive_clips: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    if args.archive:
        arch = Path(args.archive)
        if arch.is_dir():
            for fp in sorted(list(arch.rglob("*.npz")) + list(arch.rglob("*.pkl"))):
                split = infer_subject_split(fp.stem)
                archive_clips[split].append(fp)

    split_targets = {"train": num_train, "val": num_val, "test": num_test}
    total_expected = sum(cnt * (2 if sp in mirror_splits else 1) for sp, cnt in split_targets.items())
    idx_width = 4 if (is_v5 or total_expected >= 1000) else 3

    rng = random.Random(args.seed)
    clip_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    ref_scenarios: dict[str, list[ScenarioSpec]] = {"train": [], "val": []}
    diversity_summary: dict[str, Any] = {}

    # Pre-sample all clip specs deterministically on the main process before parallel synthesis
    jobs: list[dict[str, Any]] = []
    box_spec_dict = box_spec.to_dict()
    global_idx = 0
    src_counter = 0
    for split, count in split_targets.items():
        if args.split_dirs:
            parent_dir = out_dir / split
            parent_dir.mkdir(parents=True, exist_ok=True)
        else:
            parent_dir = out_dir
        subjects = SUBJECT_SPLITS[split]
        do_mirror = split in mirror_splits
        if is_v5:
            selected_specs, div_stats = _select_diverse_v5_params(
                split,
                count,
                rng,
                do_mirror=do_mirror,
                oversample=args.diversity_oversample,
                min_dist=min_div_dist,
                mirror_min_asym=mirror_min_asym,
                min_geom6_dist=min_geom6_dist,
            )
            diversity_summary[split] = div_stats
        else:
            selected_specs = [
                (
                    dict(
                        regime="nominal",
                        approach_d=round(rng.uniform(1.0, 2.5), 3),
                        approach_lat=0.0,
                        init_yaw_off=0.0,
                        carry_d=round(rng.uniform(1.0, 2.2), 3),
                        carry_lat=round(rng.uniform(-0.45, 0.45), 3),
                        target_yaw_delta=0.0,
                        box_yaw=round(rng.uniform(-0.25, 0.25), 3),
                        carry_h=round(rng.uniform(0.83, 0.90), 3),
                        cadence=1.0,
                    ),
                    do_mirror,
                )
                for _ in range(count)
            ]

        for idx, (params, use_mirror_clip) in enumerate(selected_specs):
            sub = subjects[idx % len(subjects)]
            if args.split_dirs:
                clip_name = f"data_{idx:0{idx_width}d}_{sub}_carrybox_{args.version}"
                mirror_clip_name = f"data_{idx:0{idx_width}d}_{sub}_carrybox_{args.version}_mirror" if use_mirror_clip else None
            else:
                clip_name = f"data_{global_idx:0{idx_width}d}"
                global_idx += 1
                if use_mirror_clip:
                    mirror_clip_name = f"data_{global_idx:0{idx_width}d}"
                    global_idx += 1
                else:
                    mirror_clip_name = None

            jobs.append(
                {
                    "split": split,
                    "clip_parent_dir": str(parent_dir),
                    "idx": idx,
                    "sub": sub,
                    "clip_name": clip_name,
                    "mirror_clip_name": mirror_clip_name,
                    "parent_id": f"{sub}_clip_{idx:04d}",
                    "archive_path": str(archive_clips[split][idx]) if idx < len(archive_clips[split]) else None,
                    **params,
                    "seed": args.seed + src_counter * 13,
                    "box_spec": box_spec_dict,
                    "compressed": use_compressed,
                    "no_export_arrays": bool(args.no_export_arrays),
                }
            )
            src_counter += 1

    workers = max(1, int(args.workers))
    if workers == 1 or len(jobs) <= 2:
        grouped_results = [_build_one_clip_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            grouped_results = list(pool.map(_build_one_clip_job, jobs))

    for res_group in grouped_results:
        for res in res_group:
            sp = res["split"]
            clip_records[sp].append(res["clip_record"])
            if res["ref_scenario"] is not None:
                ref_scenarios[sp].append(ScenarioSpec.from_dict(res["ref_scenario"]))

    # Save frozen scenario registries
    ScenarioRegistry("train_reference", box_spec.sha256(), ref_scenarios["train"]).save(out_dir / "train_reference.json")
    ScenarioRegistry("val_reference", box_spec.sha256(), ref_scenarios["val"]).save(out_dir / "val_reference.json")
    build_default_autonomous_scenarios(
        box_spec, "val_autonomous", [c["clip_name"] for c in clip_records["val"]], seed=args.seed + 1000
    ).save(out_dir / "val_autonomous.json")
    build_default_autonomous_scenarios(
        box_spec, "test_autonomous", [c["clip_name"] for c in clip_records["test"]], seed=args.seed + 2000
    ).save(out_dir / "test_autonomous.json")

    dr_table = generate_stratified_dr_table(box_spec, num_samples=24, seed=args.seed)
    dr_path = save_stratified_dr_table(dr_table, out_dir / "stratified_dr.json")

    # Verify zero subject overlap across train / val / test
    train_subs = {c["subject"] for c in clip_records["train"]}
    val_subs = {c["subject"] for c in clip_records["val"]}
    test_subs = {c["subject"] for c in clip_records["test"]}
    if (train_subs & val_subs) or (train_subs & test_subs) or (val_subs & test_subs):
        raise RuntimeError("Subject leakage detected across train/val/test splits!")

    regime_counts: dict[str, int] = {}
    for sp_list in clip_records.values():
        for rec in sp_list:
            rg = str(rec.get("regime", "nominal"))
            regime_counts[rg] = regime_counts.get(rg, 0) + 1

    manifest = {
        "schema_version": "unified_carrybox_manifest_v1",
        "version": args.version,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "training_candidate": training_candidate,
        "compressed_npz": use_compressed,
        "regime_counts": regime_counts,
        "diversity_summary": diversity_summary,
        "mirror_augmentation": {
            "enabled": bool(mirror_splits),
            "method": "diplo_xz_plane_bilateral_mirror",
            "mirror_splits": sorted(list(mirror_splits)),
            "box_face_flip": False,
        },
        "box_spec_path": str(box_spec_path),
        "box_spec_sha256": box_spec.sha256(),
        "calibration": cal_info,
        "lift_cycles": int(args.lift_cycles),
        "grasp_candidate": args.grasp_candidate,
        "drive_trace": args.drive_trace,
        "hold_dir": args.hold_dir,
        "stratified_dr_path": str(dr_path),
        "stratified_dr_sha256": dr_table["sha256"],
        "split_counts": {k: len(v) for k, v in clip_records.items()},
        "subject_splits": {k: sorted(list(v)) for k, v in SUBJECT_SPLITS.items()},
        "subject_disjoint_verified": True,
        "clips": clip_records,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"[CarryBoxUnified] Built {args.version} at {out_dir} | "
        f"counts={manifest['split_counts']} | training_candidate={training_candidate}"
    )


if __name__ == "__main__":
    main()
