"""Step C2: PASSAGE-Style Frozen-Tracker ReinFlow PPO Post-Training for Depth Flow Generator.

Loads:
1. Frozen 50 Hz `StandaloneDepthTrackerPolicy` (`--tracker_ckpt`, supports V2.1 C=1/L=10 & V2.2 C=3/L=16)
2. Step-C1 supervised 4-step Flow Matching `Generator` (`--generator_ckpt`)

Runs online closed-loop PPO (`ReinFlowPPOTrainer`) in parallel IsaacLab PhysX with active mid-approach
box shoves/rotations, wide mass/CoM DR, and optional robot Sim2Real DR. Saves 100% standard
`GeneratorWrapper.load`-compatible `.ckpt` files (zero deployment overhead!).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

_FUSION_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_FUSION_ROOT), str(_FUSION_ROOT / "source" / "sugar_rl"), str(_FUSION_ROOT / "source" / "sugar_il")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="PASSAGE Frozen-Tracker ReinFlow PPO Post-Training for Flow Generator.")
parser.add_argument("--task", type=str, default="Sugar-G129dof-CarryBox-Refiner")
parser.add_argument("--tracker_ckpt", type=str, required=True, help="Frozen 50 Hz StandaloneDepthTrackerPolicy .pt")
parser.add_argument("--generator_ckpt", type=str, required=True, help="Step-C1 Flow Matching Generator .ckpt")
parser.add_argument("--motion_folder", type=str, required=True, help="Motion folder with box_spec.json")
parser.add_argument("--out_dir", type=str, required=True, help="Output directory for RL-tuned Generator checkpoints")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--total_iters", type=int, default=300)
parser.add_argument("--rollout_steps", type=int, default=16, help="High-level 2.5Hz steps per PPO rollout (16=6.4s)")
parser.add_argument("--save_interval", type=int, default=25)
parser.add_argument("--seed", type=int, default=42)
# ReinFlow PPO hyperparameters
parser.add_argument("--num_flow_steps", type=int, default=4)
parser.add_argument("--actor_lr", type=float, default=2.0e-5)
parser.add_argument("--critic_lr", type=float, default=3.0e-4)
parser.add_argument("--prior_kl_coef", type=float, default=0.08)
parser.add_argument("--smooth_coef", type=float, default=0.02)
parser.add_argument("--ppo_epochs", type=int, default=4)
parser.add_argument("--minibatch_size", type=int, default=256)
parser.add_argument("--freeze_obs_encoder", action="store_true", default=False)
parser.add_argument("--sigma_min", type=float, default=0.02)
parser.add_argument("--sigma_max", type=float, default=0.22)
parser.add_argument("--init_sigma", type=float, default=0.08)
# Disturbance & Sim2Real DR
parser.add_argument("--box_disturb_prob", type=float, default=0.45)
parser.add_argument("--box_disturb_xy_m", type=float, default=0.22)
parser.add_argument("--box_disturb_yaw_deg", type=float, default=35.0)
parser.add_argument("--obj_mass_range", type=str, default="0.4,3.0")
parser.add_argument("--obj_com_range", type=float, default=0.04)
parser.add_argument("--robot_sim2real_dr", action="store_true", default=False)
parser.add_argument("--action_delay_prob", type=float, default=0.35)
parser.add_argument("--depth_bg_boxes", type=int, default=2)
parser.add_argument("--depth_box_size_rand", type=float, default=0.10)
parser.add_argument("--w_leg_corridor_pen", type=float, default=0.25, help="V2.3 high-level safe-turn leg corridor penalty weight.")
# V3.0 HLO-AMP x PASSAGE closed-loop extensions (opt-in -> 100% V2.x compatible)
parser.add_argument("--reward_mode", type=str, default="legacy", choices=["legacy", "hlo_amp_v3"])
parser.add_argument("--use_cmd_envelope_clip", action="store_true", default=False)
parser.add_argument("--cmd_envelope_slack", type=float, default=0.03)
parser.add_argument("--w_action_clip_pen", type=float, default=2.0)
parser.add_argument("--w_hl_ll_mismatch", type=float, default=0.25)
parser.add_argument("--obs_goal_clip_m", type=float, default=0.0)
parser.add_argument("--hl_rsi_prob", type=float, default=0.0)
parser.add_argument("--carry_push_prob", type=float, default=0.0)
parser.add_argument("--carry_push_vel", type=float, default=0.30)
parser.add_argument("--robot_push_prob", type=float, default=0.0)
parser.add_argument("--robot_push_vel", type=float, default=0.35)
parser.add_argument("--pickup_timeout_steps", type=int, default=32)
parser.add_argument("--gen_async_delay_max", type=int, default=0, help="V3.1 opt-in random 50Hz async delay upper bound.")
parser.add_argument("--contact_hysteresis", action="store_true", default=False)
parser.add_argument("--contact_hysteresis_hi", type=float, default=0.60)
parser.add_argument("--contact_hysteresis_lo", type=float, default=0.40)
parser.add_argument("--pickup_surface_z", type=float, default=None)
parser.add_argument("--place_surface_z", type=float, default=None)
parser.add_argument("--internal_slosh_prob", type=float, default=0.0)
parser.add_argument("--disturb_curriculum_warmup_frac", type=float, default=0.0, help="V3.1 Plan-2 2-stage disturbance curriculum warmup fraction (e.g. 0.40).")
parser.add_argument("--disturb_curriculum_min_scale", type=float, default=0.15, help="V3.1 Plan-2 light disturbance scale during warmup stage.")
parser.add_argument("--w_torso_backlean_pen", type=float, default=0.0, help="V3.1 Plan-2 upper-torso backward-lean penalty weight (0 disables).")
parser.add_argument("--torso_backlean_limit_deg", type=float, default=8.0, help="V3.1 Plan-2 backward-lean deadzone in degrees.")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
hydra_args.append("hydra.run.dir=.")
hydra_args.append("hydra.output_subdir=null")

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import sugar_rl.tasks  # noqa: F401
import sugar_rl.tasks.locomanip.mdp as locomanip_mdp
from sugar_rl.assets.objects.objects import apply_dataset_box_spec
from sugar_rl.supermimic.env_bridge import scale_physx_cfg_for_num_envs
from sugar_rl.supermimic.trainer import load_supermimic_policy
from sugar_il.rl.frozen_tracker_env import (
    FrozenTrackerCarryBoxRLEnv,
    FrozenTrackerRLEnvCfg,
    extract_cmd_envelope_from_generator,
)
from sugar_il.rl.reinflow_ppo import ReinFlowActorCritic, ReinFlowPPOCfg, ReinFlowPPOTrainer
from sugar_il.wrapper.sugar_il_wrapper import GeneratorWrapper

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _disable_tracking_terminations(env_cfg: ManagerBasedRLEnvCfg) -> None:
    """Disable offline-clip tracking terminations so Generator can replan freely during PASSAGE RL."""
    env_cfg.episode_length_s = 1e9
    if hasattr(env_cfg, "terminations") and env_cfg.terminations is not None:
        for name in ("trajectory_complete", "anchor_ori", "ee_body_pos", "obj_pos", "obj_ori", "anchor_pos", "time_out"):
            if hasattr(env_cfg.terminations, name):
                setattr(env_cfg.terminations, name, None)
    if hasattr(env_cfg, "events") and env_cfg.events is not None:
        if hasattr(env_cfg.events, "push_robot"):
            env_cfg.events.push_robot = None
        if hasattr(env_cfg.events, "push_object"):
            env_cfg.events.push_object = None


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, _agent_cfg) -> None:
    torch.manual_seed(int(args_cli.seed))
    env_cfg.scene.num_envs = int(args_cli.num_envs)
    scale_physx_cfg_for_num_envs(env_cfg)
    env_cfg.seed = int(args_cli.seed)
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion"):
        env_cfg.commands.motion.motion_folder = args_cli.motion_folder
        apply_dataset_box_spec(env_cfg, env_cfg.commands.motion.motion_folder, None)

    # Wide box mass & CoM DR
    if args_cli.obj_mass_range and hasattr(env_cfg, "events") and hasattr(env_cfg.events, "obj_mass"):
        lo_m, hi_m = [float(x.strip()) for x in args_cli.obj_mass_range.split(",")]
        env_cfg.events.obj_mass.params["operation"] = "abs"
        env_cfg.events.obj_mass.params["mass_distribution_params"] = (lo_m, hi_m)
        env_cfg.events.obj_mass.params["distribution"] = "uniform"
        env_cfg.events.obj_mass.params["recompute_inertia"] = True
    if float(args_cli.obj_com_range) > 0.0 and hasattr(env_cfg, "events"):
        rc = float(args_cli.obj_com_range)
        env_cfg.events.obj_com = EventTerm(
            func=locomanip_mdp.randomize_rigid_object_com,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("obj"), "com_range": {"x": (-rc, rc), "y": (-rc, rc), "z": (-rc, rc)}},
        )
    if bool(args_cli.robot_sim2real_dr) and hasattr(env_cfg, "events"):
        env_cfg.events.add_joint_default_pos = EventTerm(
            func=locomanip_mdp.randomize_joint_default_pos,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]), "pos_distribution_params": (-0.01, 0.01), "operation": "add"},
        )
        env_cfg.events.base_com = EventTerm(
            func=locomanip_mdp.randomize_rigid_body_com,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link"), "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)}},
        )
        env_cfg.events.robot_mass = EventTerm(
            func=locomanip_mdp.randomize_rigid_body_mass,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"), "operation": "scale", "mass_distribution_params": (0.92, 1.08), "distribution": "uniform", "recompute_inertia": True},
        )
        env_cfg.events.robot_pd_gains = EventTerm(
            func=locomanip_mdp.randomize_actuator_gains,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]), "stiffness_distribution_params": (0.88, 1.12), "damping_distribution_params": (0.88, 1.12), "operation": "scale", "distribution": "uniform"},
        )
        env_cfg.events.robot_joint_friction_armature = EventTerm(
            func=locomanip_mdp.randomize_g1_joint_friction_and_armature,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot"), "leg_friction_range": (0.15, 0.65), "arm_friction_range": (0.04, 0.20), "armature_scale_range": (0.90, 1.10)},
        )

    _disable_tracking_terminations(env_cfg)

    out_dir = Path(args_cli.out_dir).resolve()
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = str(env_cfg.sim.device)

    print(f"[PASSAGE ReinFlow PPO] Loading frozen 50Hz Depth Tracker: {args_cli.tracker_ckpt}")
    frozen_tracker = load_supermimic_policy(args_cli.tracker_ckpt, device=device)

    print(f"[PASSAGE ReinFlow PPO] Loading Step-C1 Flow Generator: {args_cli.generator_ckpt}")
    gen_wrap = GeneratorWrapper.load(args_cli.generator_ckpt, device=device)
    gen_pol = gen_wrap.policy
    if gen_pol.gen_mode != "flow_matching":
        raise ValueError(
            f"Step C2 ReinFlow PPO requires a Flow-Matching Generator (`policy.gen_mode=flow_matching`), "
            f"got '{gen_pol.gen_mode}' in {args_cli.generator_ckpt}."
        )

    cmd_env_min, cmd_env_max = (None, None)
    if bool(args_cli.use_cmd_envelope_clip):
        cmd_env_min, cmd_env_max = extract_cmd_envelope_from_generator(
            gen_pol, slack=float(args_cli.cmd_envelope_slack), device=device
        )
        print(
            f"[V3.0 HLO-AMP] Extracted 36-D empirical LL dataset envelope (slack={args_cli.cmd_envelope_slack:.2f}): "
            f"q_span=[{(cmd_env_max[:29]-cmd_env_min[:29]).min():.2f}, {(cmd_env_max[:29]-cmd_env_min[:29]).max():.2f}] rad"
        )

    isaac_env = gym.make(args_cli.task, cfg=env_cfg)
    rl_env_cfg = FrozenTrackerRLEnvCfg(
        box_disturb_prob=float(args_cli.box_disturb_prob),
        box_disturb_xy_m=float(args_cli.box_disturb_xy_m),
        box_disturb_yaw_deg=float(args_cli.box_disturb_yaw_deg),
        action_delay_prob=float(args_cli.action_delay_prob),
        depth_bg_boxes=int(args_cli.depth_bg_boxes),
        depth_box_size_rand=float(args_cli.depth_box_size_rand),
        w_leg_corridor_pen=max(0.0, float(args_cli.w_leg_corridor_pen)),
        use_depth_gen=bool(gen_wrap.use_depth),
        use_target=bool(gen_wrap.use_target),
        use_proprio=bool(gen_wrap.use_proprio),
        use_last_action=bool(gen_wrap.use_last_action),
        reward_mode=str(args_cli.reward_mode),
        use_cmd_envelope_clip=bool(args_cli.use_cmd_envelope_clip),
        cmd_envelope_slack=float(args_cli.cmd_envelope_slack),
        w_action_clip_pen=float(args_cli.w_action_clip_pen),
        w_hl_ll_mismatch=float(args_cli.w_hl_ll_mismatch),
        obs_goal_clip_m=max(0.0, float(args_cli.obs_goal_clip_m)),
        hl_rsi_prob=max(0.0, min(1.0, float(args_cli.hl_rsi_prob))),
        carry_push_prob=max(0.0, min(1.0, float(args_cli.carry_push_prob))),
        carry_push_vel_xy=max(0.0, float(args_cli.carry_push_vel)),
        robot_push_prob=max(0.0, min(1.0, float(args_cli.robot_push_prob))),
        robot_push_vel_xy=max(0.0, float(args_cli.robot_push_vel)),
        pickup_timeout_steps=max(0, int(args_cli.pickup_timeout_steps)),
        gen_async_delay_max=max(0, int(args_cli.gen_async_delay_max)),
        contact_hysteresis_enabled=bool(args_cli.contact_hysteresis),
        contact_hysteresis_hi=float(args_cli.contact_hysteresis_hi),
        contact_hysteresis_lo=float(args_cli.contact_hysteresis_lo),
        pickup_surface_z=args_cli.pickup_surface_z,
        place_surface_z=args_cli.place_surface_z,
        internal_slosh_prob=max(0.0, min(1.0, float(args_cli.internal_slosh_prob))),
        disturb_curriculum_warmup_frac=max(0.0, min(1.0, float(args_cli.disturb_curriculum_warmup_frac))),
        disturb_curriculum_min_scale=max(0.0, min(1.0, float(args_cli.disturb_curriculum_min_scale))),
        w_torso_backlean_pen=max(0.0, float(args_cli.w_torso_backlean_pen)),
        torso_backlean_limit_deg=max(0.0, float(args_cli.torso_backlean_limit_deg)),
    )
    rl_env = FrozenTrackerCarryBoxRLEnv(
        isaac_env, frozen_tracker, rl_env_cfg, cmd_env_min=cmd_env_min, cmd_env_max=cmd_env_max
    )

    ppo_cfg = ReinFlowPPOCfg(
        num_flow_steps=int(args_cli.num_flow_steps),
        actor_lr=float(args_cli.actor_lr),
        critic_lr=float(args_cli.critic_lr),
        prior_kl_coef=float(args_cli.prior_kl_coef),
        smooth_coef=float(args_cli.smooth_coef),
        ppo_epochs=int(args_cli.ppo_epochs),
        minibatch_size=int(args_cli.minibatch_size),
        freeze_obs_encoder=bool(args_cli.freeze_obs_encoder),
        sigma_min=float(args_cli.sigma_min),
        sigma_max=float(args_cli.sigma_max),
        init_sigma=float(args_cli.init_sigma),
    )
    ac = ReinFlowActorCritic(
        gen_pol,
        priv_dim=rl_env.priv_obs_dim,
        num_flow_steps=ppo_cfg.num_flow_steps,
        sigma_min=ppo_cfg.sigma_min,
        sigma_max=ppo_cfg.sigma_max,
        init_sigma=ppo_cfg.init_sigma,
        keep_prior_copy=(ppo_cfg.prior_kl_coef > 0.0),
    ).to(device)
    trainer = ReinFlowPPOTrainer(ac, ppo_cfg, base_payload_cfg=gen_wrap.cfg)

    v3_interface_meta: dict | None = None
    if rl_env_cfg.obs_goal_clip_m > 0.0 or (cmd_env_min is not None and cmd_env_max is not None):
        v3_interface_meta = {
            "reward_mode": rl_env_cfg.reward_mode,
            "obs_goal_clip_m": float(rl_env_cfg.obs_goal_clip_m),
            "cmd_env_min": cmd_env_min.detach().cpu().tolist() if cmd_env_min is not None else None,
            "cmd_env_max": cmd_env_max.detach().cpu().tolist() if cmd_env_max is not None else None,
        }

    obs, priv = rl_env.reset()
    T = int(args_cli.rollout_steps)
    N = rl_env.num_envs
    K = ppo_cfg.num_flow_steps
    H, D = gen_pol.action_horizon, gen_pol.action_dim

    print(
        f"[PASSAGE ReinFlow PPO] Started | mode={rl_env_cfg.reward_mode} | envs={N} | priv_dim={rl_env.priv_obs_dim} | "
        f"rollout_T={T} ({T * 0.4:.1f}s) | flow_steps={K} | disturb={rl_env_cfg.box_disturb_prob:.2f} | "
        f"carry_push={rl_env_cfg.carry_push_prob:.2f} | rob_push={rl_env_cfg.robot_push_prob:.2f} | "
        f"hl_rsi={rl_env_cfg.hl_rsi_prob:.2f} | env_clip={rl_env_cfg.use_cmd_envelope_clip} | "
        f"goal_clip={rl_env_cfg.obs_goal_clip_m:.1f}m | prior_kl={ppo_cfg.prior_kl_coef:.3f} | "
        f"sig=[{ppo_cfg.sigma_min:.2f},{ppo_cfg.init_sigma:.2f},{ppo_cfg.sigma_max:.2f}] | "
        f"curr_wf={rl_env_cfg.disturb_curriculum_warmup_frac:.2f} | "
        f"bl_w={rl_env_cfg.w_torso_backlean_pen:.2f}(>{rl_env_cfg.torso_backlean_limit_deg:.0f}deg) | out={out_dir}"
    )

    for it in range(int(args_cli.total_iters)):
        cur_scale = rl_env.set_curriculum_progress(float(it) / float(max(1, int(args_cli.total_iters) - 1)))
        t0 = time.perf_counter()
        obs_buf = {k: torch.empty((T, *v.shape), dtype=v.dtype, device=device) for k, v in obs.items()}
        priv_buf = torch.empty((T, N, rl_env.priv_obs_dim), dtype=torch.float32, device=device)
        chain_buf = torch.empty((T, N, K + 1, H, D), dtype=torch.float32, device=device)
        logp_buf = torch.empty((T, N), dtype=torch.float32, device=device)
        val_buf = torch.empty((T, N), dtype=torch.float32, device=device)
        rew_buf = torch.empty((T, N), dtype=torch.float32, device=device)
        done_buf = torch.empty((T, N), dtype=torch.bool, device=device)

        sigma_acc = 0.0
        lift_acc = 0.0
        succ_acc = 0.0
        recov_acc = 0.0
        drop_acc = 0.0
        fall_acc = 0.0
        gdist_acc = 0.0
        ood_acc = 0.0
        leg_acc = 0.0
        bl_deg_acc = 0.0

        for t in range(T):
            for k_obs, v_obs in obs.items():
                obs_buf[k_obs][t] = v_obs
            priv_buf[t] = priv
            act_10hz, x_chain, logp, val, sig = ac.act(
                obs,
                priv,
                deterministic=False,
                apply_sample_clip=(not rl_env_cfg.use_cmd_envelope_clip),
            )
            next_obs, next_priv, rew, done, info = rl_env.step_chunk(act_10hz)
            chain_buf[t] = x_chain
            logp_buf[t] = logp
            val_buf[t] = val
            rew_buf[t] = rew
            done_buf[t] = done

            sigma_acc += float(sig.mean().item())
            lift_acc += info["lift_rate"]
            succ_acc += info["success_rate"]
            recov_acc += info.get("recovery_rate", 0.0)
            drop_acc += info.get("drop_rate", 0.0)
            fall_acc += info["fall_rate"]
            gdist_acc += info["goal_dist_mean"]
            ood_acc += info.get("ood_cmd_frac", 0.0)
            leg_acc += info.get("leg_corridor_pen", 0.0)
            bl_deg_acc += info.get("backlean_deg", 0.0)
            obs, priv = next_obs, next_priv

        with torch.no_grad():
            last_val = ac.critic(priv)
        t_roll = time.perf_counter() - t0

        t1 = time.perf_counter()
        ppo_stats = trainer.update(obs_buf, priv_buf, chain_buf, logp_buf, val_buf, rew_buf, done_buf, last_val)
        t_upd = time.perf_counter() - t1

        mean_r = float(rew_buf.mean().item())
        print(
            f"[PASSAGE RL] iter {it + 1}/{args_cli.total_iters} | rew={mean_r:+.3f} | "
            f"lift={lift_acc / T:.2f} | succ={succ_acc / T:.3f} | recov={recov_acc / T:.3f} | "
            f"drop={drop_acc / T:.3f} | fall={fall_acc / T:.3f} | gdist={gdist_acc / T:.2f}m | "
            f"ood={ood_acc / T:.3f} | leg={leg_acc / T:.3f} | bl={bl_deg_acc / T:.1f}deg | "
            f"curr={cur_scale:.2f} | sig={sigma_acc / T:.3f} | "
            f"kl={ppo_stats['approx_kl']:.4f} | prior={ppo_stats['prior_mse']:.4f} | "
            f"vloss={ppo_stats['value_loss']:.3f} | t(roll/upd)={t_roll:.1f}/{t_upd:.1f}s",
            flush=True,
        )

        if ((it + 1) % int(args_cli.save_interval) == 0) or (it + 1 == int(args_cli.total_iters)):
            m_save = {
                "rew": mean_r, "lift": lift_acc / T, "succ": succ_acc / T,
                "recov": recov_acc / T, "drop": drop_acc / T, "ood": ood_acc / T,
                "backlean_deg": bl_deg_acc / T, "curriculum_scale": cur_scale, **ppo_stats
            }
            p_ep = trainer.save_generator_checkpoint(
                ckpt_dir / f"rl_iter={it + 1:04d}.ckpt", extra_metrics=m_save, v3_interface=v3_interface_meta
            )
            p_lat = trainer.save_generator_checkpoint(
                ckpt_dir / "latest.ckpt", extra_metrics=m_save, v3_interface=v3_interface_meta
            )
            print(f"[PASSAGE RL] Saved deploy-ready Flow Generator -> {p_ep} & {p_lat}", flush=True)

    isaac_env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
