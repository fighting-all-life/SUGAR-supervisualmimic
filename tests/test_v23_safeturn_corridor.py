#!/usr/bin/env python3
"""Unit tests for V2.3 3-Layer Safe-Turn Lateral Leg Corridor & Anti-Scissoring Guards."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "source" / "sugar_rl"))
sys.path.insert(0, str(ROOT / "source" / "sugar_il"))

from sugar_rl.supermimic.hoi_task import SugarHOITask
from sugar_rl.supermimic.rotations import axis_angle_to_quat, quat_to_rotmat
from sugar_rl.supermimic.urdf_kinematics import FKResult, FastTreeKinematics
from scripts.sim2sim.scene_builder import G1_ISAACLAB_BFS_JOINT_NAMES


def _make_synthetic_fk(
    l_foot_p, r_foot_p, l_knee_p, r_knee_p, l_yaw=0.0, r_yaw=0.0, pel_yaw=0.0, requires_grad=False
) -> FKResult:
    """Build a synthetic 14-body FKResult in world frame for exact geometric unit tests."""
    tp = torch.zeros((1, 14, 3), dtype=torch.float32)
    tm = torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3).repeat(1, 14, 1, 1)

    def _Rz(yaw: float) -> torch.Tensor:
        c, s = math.cos(yaw), math.sin(yaw)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)

    R_pel = _Rz(pel_yaw)
    tm[0, 0] = R_pel
    tm[0, 3] = R_pel @ _Rz(l_yaw)
    tm[0, 6] = R_pel @ _Rz(r_yaw)

    # Rotate local pelvis coordinates into world frame
    def _to_w(p):
        return (R_pel @ torch.tensor(p, dtype=torch.float32)).view(3)

    tp[0, 0] = torch.tensor([0.0, 0.0, 0.77])
    # Real Unitree G1 URDF hip_roll Y offset is +-0.1185 m
    tp[0, 1] = tp[0, 0] + _to_w([0.0, +0.1185, -0.05])
    tp[0, 4] = tp[0, 0] + _to_w([0.0, -0.1185, -0.05])
    tp[0, 2] = tp[0, 0] + _to_w(l_knee_p)
    tp[0, 5] = tp[0, 0] + _to_w(r_knee_p)
    tp[0, 3] = tp[0, 0] + _to_w(l_foot_p)
    tp[0, 6] = tp[0, 0] + _to_w(r_foot_p)

    if requires_grad:
        tp = tp.clone().detach().requires_grad_(True)

    z_lin = torch.zeros((1, 14, 3))
    return FKResult(
        tracked_pos_w=tp,
        tracked_rotmat_w=tm,
        tracked_quat_w=None,
        tracked_lin_vel_w=z_lin,
        tracked_ang_vel_w=z_lin,
        contact_pos_w=torch.zeros((1, 7, 3)),
        contact_lin_vel_w=torch.zeros((1, 7, 3)),
        anchor_pos_w=tp[:, 7],
        anchor_rotmat_w=tm[:, 7],
        anchor_quat_w=None,
        anchor_lin_vel_w=torch.zeros((1, 3)),
        anchor_ang_vel_w=torch.zeros((1, 3)),
        root_rotmat_w=tm[:, 0],
    )


def test_v23_safeturn_corridor_all() -> None:
    fk = FastTreeKinematics(env_joint_names=G1_ISAACLAB_BFS_JOINT_NAMES, device="cpu")
    task = SugarHOITask(
        fk,
        task_name_or_id="CarryBox",
        leg_clearance_weight=3.0,
        leg_clearance_margin=0.065,
        leg_lat_corridor_weight=4.0,
        leg_lat_foot_margin=0.14,
        leg_lat_knee_margin=0.13,
        leg_turn_boost=0.8,
        leg_toe_in_weight=1.5,
    )

    # Test 1: Healthy straight walk & healthy parallel left/right turns must incur ZERO penalty!
    for pel_yaw in (0.0, 0.8, -1.7):
        fk_ok = _make_synthetic_fk(
            l_foot_p=[+0.12, +0.13, -0.73],
            r_foot_p=[-0.12, -0.13, -0.73],
            l_knee_p=[+0.06, +0.11, -0.40],
            r_knee_p=[-0.06, -0.11, -0.40],
            l_yaw=+0.08,
            r_yaw=-0.08,
            pel_yaw=pel_yaw,
        )
        p_ok = task.compute_leg_safety_penalty(fk_ok, root_ang_vel_w=torch.tensor([[0.0, 0.0, 0.6]]))
        assert float(p_ok.item()) == 0.0, f"Expected 0.0 on healthy wide stance, got {p_ok.item()}"

        # Parallel left turn (both feet turned left together: l_yaw=+0.25, r_yaw=+0.18 -> NOT pigeon-toed!)
        fk_turn_ok = _make_synthetic_fk(
            l_foot_p=[+0.10, +0.14, -0.73],
            r_foot_p=[-0.10, -0.14, -0.73],
            l_knee_p=[+0.05, +0.11, -0.40],
            r_knee_p=[-0.05, -0.11, -0.40],
            l_yaw=+0.25,
            r_yaw=+0.18,
            pel_yaw=pel_yaw,
        )
        p_turn_ok = task.compute_leg_safety_penalty(fk_turn_ok, root_ang_vel_w=torch.tensor([[0.0, 0.0, 0.5]]))
        assert float(p_turn_ok.item()) == 0.0, f"Expected 0.0 on parallel left turn, got {p_turn_ok.item()}"
    print("[PASS] Test 1: Healthy walk & parallel turns incur exact 0.0 penalty (SE(2)-invariant).")

    # Test 2: Fore-aft staggered crossover blindspot (`dx=0.32m`, `dy=0.05m` -> 3D gap > 0.065m, old barrier blind!)
    fk_stag = _make_synthetic_fk(
        l_foot_p=[+0.16, +0.025, -0.73],
        r_foot_p=[-0.16, -0.025, -0.73],
        l_knee_p=[+0.08, +0.030, -0.40],
        r_knee_p=[-0.08, -0.030, -0.40],
        requires_grad=True,
    )
    cap_gaps = task.compute_leg_clearance_gaps(fk_stag)
    min_cap = float(cap_gaps.min().item())
    p_old_v22 = task.compute_leg_safety_penalty(
        fk_stag, cap_weight=2.5, cap_margin=0.05, lat_weight=0.0, turn_boost=0.0, toe_in_weight=0.0
    )
    p_new_straight = task.compute_leg_safety_penalty(fk_stag, root_ang_vel_w=torch.zeros((1, 3)))
    p_new_turning = task.compute_leg_safety_penalty(fk_stag, root_ang_vel_w=torch.tensor([[0.0, 0.0, 0.7]]))
    assert min_cap > 0.05 and float(p_old_v22.item()) == 0.0, "Setup should trigger old 3D blindspot"
    assert float(p_new_straight.item()) > 1.0, f"New lateral corridor must catch staggered narrow stance, got {p_new_straight.item()}"
    assert float(p_new_turning.item()) > 1.75 * float(p_new_straight.item()), "Turn boost must amplify penalty during turns"
    p_new_straight.backward()
    g_tp = fk_stag.tracked_pos_w.grad
    assert g_tp is not None and torch.isfinite(g_tp).all()
    # Gradient of penalty w.r.t. left foot/knee Y must be NEGATIVE (so gradient descent pushes left leg +Y outward!)
    assert float(g_tp[0, 3, 1].item()) < -1.0 and float(g_tp[0, 6, 1].item()) > +1.0
    assert float(g_tp[0, 2, 1].item()) < -1.0 and float(g_tp[0, 5, 1].item()) > +1.0
    print(
        f"[PASS] Test 2: Staggered blindspot closed! min_3d_gap={min_cap*100:.1f}cm -> "
        f"old_V22={p_old_v22.item():.3f} vs V23_straight={p_new_straight.item():.3f} vs V23_turn={p_new_turning.item():.3f}; "
        f"grad_L_y={g_tp[0,3,1].item():.2f}, grad_R_y={g_tp[0,6,1].item():.2f}"
    )

    # Test 3: Bilateral pigeon-toe ("内八交叉") penalty
    fk_pigeon = _make_synthetic_fk(
        l_foot_p=[0.0, +0.15, -0.73],
        r_foot_p=[0.0, -0.15, -0.73],
        l_knee_p=[0.0, +0.14, -0.40],
        r_knee_p=[0.0, -0.14, -0.40],
        l_yaw=-0.28,  # left toes inward
        r_yaw=+0.28,  # right toes inward
    )
    p_pigeon = task.compute_leg_safety_penalty(fk_pigeon, cap_weight=0.0, lat_weight=0.0, toe_in_weight=1.5)
    assert float(p_pigeon.item()) > 0.5, f"Expected pigeon-toe penalty > 0.5, got {p_pigeon.item()}"
    print(f"[PASS] Test 3: Bilateral relative toe-in caught cleanly (pen={p_pigeon.item():.3f}).")

    # Test 4: Exact XZ-plane mirror symmetry on real FK
    torch.manual_seed(7)
    s = torch.zeros((8, 84), dtype=torch.float32)
    s[:, 2] = 0.76
    s[:, 3] = 1.0
    s[:, 7:36] = fk.default_joint_pos.unsqueeze(0) + 0.18 * torch.randn((8, 29))
    s[:, 39:42] = 0.5 * torch.randn((8, 3))
    s_mir = s.clone()
    # Mirror root orientation & angular vel (w_x -> -w_x, w_y -> +w_y, w_z -> -w_z) and joints
    s_mir[:, 7:36] = task.mirror_action(s[:, 7:36])
    s_mir[:, 39:42] = s[:, 39:42] * torch.tensor([[-1.0, 1.0, -1.0]])
    fk_a = task.run_fk(s, with_quat=False, with_anchor_quat=False)
    fk_b = task.run_fk(s_mir, with_quat=False, with_anchor_quat=False)
    pen_a = task.compute_leg_safety_penalty(fk_a, root_ang_vel_w=s[:, 39:42])
    pen_b = task.compute_leg_safety_penalty(fk_b, root_ang_vel_w=s_mir[:, 39:42])
    diff_mir = float((pen_a - pen_b).abs().max().item())
    assert diff_mir < 1e-5, f"Mirror invariance failed: max_diff={diff_mir}"
    print(f"[PASS] Test 4: Exact XZ-plane mirror invariance verified (max_diff={diff_mir:.2e}).")

    # Test 5: Exact V2.2 backward compatibility when new V2.3 weights == 0.0
    task_v22 = SugarHOITask(fk, task_name_or_id="CarryBox", leg_clearance_weight=2.5, leg_clearance_margin=0.05)
    leg_gaps_ref = task_v22.compute_leg_clearance_gaps(fk_a)
    u_ref = ((0.05 - leg_gaps_ref) / 0.05).clamp(0.0, 4.0)
    expected_v22 = 2.5 * torch.where(u_ref <= 1.0, 0.5 * (u_ref ** 2), u_ref - 0.5).sum(dim=-1)
    actual_v22 = task_v22.compute_leg_safety_penalty(fk_a, root_ang_vel_w=s[:, 39:42])
    diff_compat = float((expected_v22 - actual_v22).abs().max().item())
    assert diff_compat < 1e-6, f"V2.2 backward-compat diff={diff_compat}"
    print(f"[PASS] Test 5: Bit-for-bit V2.2 backward compatibility verified (max_diff={diff_compat:.2e}).")

    # Test 6: FrozenTrackerRLEnvCfg & high-level corridor config check
    from sugar_il.rl.frozen_tracker_env import FrozenTrackerRLEnvCfg
    ecfg = FrozenTrackerRLEnvCfg()
    assert ecfg.w_leg_corridor_pen > 0.0 and ecfg.leg_lat_foot_margin == 0.14 and ecfg.leg_lat_knee_margin == 0.13
    print(
        f"[PASS] Test 6: PASSAGE C2 FrozenTrackerRLEnvCfg safe-turn corridor ready "
        f"(w={ecfg.w_leg_corridor_pen}, cap={ecfg.leg_clearance_margin}, foot={ecfg.leg_lat_foot_margin}, knee={ecfg.leg_lat_knee_margin})."
    )
    print("\nALL 6 V2.3 SAFE-TURN CORRIDOR TESTS PASSED!")


def main() -> None:
    test_v23_safeturn_corridor_all()


if __name__ == "__main__":
    main()
