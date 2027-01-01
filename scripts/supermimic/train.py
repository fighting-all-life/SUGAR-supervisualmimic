"""Train SUGAR Stage 1 (Refiner) or Stage 2 (Tracker) using SuperMimic differentiable World-Model BPTT.

Drop-in CLI replacement for `scripts/sugar_rl/train.py`:
- Stage 1 Refiner:
    python -u scripts/supermimic/train.py \
      --task Sugar-G129dof-CarryBox-Refiner \
      --num_envs 2048 \
      --log_dir outputs/CarryBox_sm/logs/refiner \
      --max_iterations 5001 \
      --motion_folder data/OmniCarryBox \
      --headless

- Stage 2 Tracker (with frozen SuperMimic Refiner Teacher):
    python -u scripts/supermimic/train.py \
      --task Sugar-G129dof-CarryBox-Tracker \
      --num_envs 2048 \
      --teacher_ckpt outputs/CarryBox_sm/ckpts/refiner.pt \
      --motion_folder outputs/CarryBox_sm/rollout_datasets/refiner/rl_dataset \
      --teacher_motion_folder data/OmniCarryBox \
      --log_dir outputs/CarryBox_sm/logs/tracker \
      --max_iterations 5001 \
      --headless
"""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import sys
from datetime import datetime

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from list_envs import import_packages  # noqa: F401
sys.path.pop(0)

import gymnasium as gym
from isaaclab.app import AppLauncher

tasks = [
    spec.id
    for spec in gym.registry.values()
    if "Sugar" in spec.id and "Isaac" not in spec.id
]

parser = argparse.ArgumentParser(description="Train SUGAR Refiner / Tracker with SuperMimic WM-BPTT.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of recorded video in steps.")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of parallel IsaacLab environments.")
parser.add_argument("--task", type=str, required=True, choices=tasks, help="SUGAR Gymnasium task ID.")
parser.add_argument("--seed", type=int, default=42, help="Random seed.")
parser.add_argument("--max_iterations", type=int, default=5001, help="Number of SuperMimic training iterations.")
parser.add_argument("--log_dir", type=str, default=None, help="Directory to store checkpoints and TensorBoard logs.")
parser.add_argument("--resume_ckpt", type=str, default=None, help="Optional SuperMimic checkpoint to resume from.")
parser.add_argument(
    "--auto_resume",
    action="store_true",
    default=False,
    help="Automatically resume from model_latest.pt (or latest model_<iter>.pt) in --log_dir if present.",
)

# SUGAR motion & Teacher distillation arguments
parser.add_argument("--motion_folder", type=str, default=None, help="Path to reference motion dataset folder.")
parser.add_argument(
    "--teacher_motion_folder", type=str, default=None, help="Path to raw teacher motion folder (Stage 2 Tracker)."
)
parser.add_argument(
    "--teacher_ckpt", type=str, default=None, help="Path to Stage 1 SuperMimic Refiner `.pt` checkpoint."
)

# SuperMimic algorithm hyperparameters (v2 anti-chatter & high-UTD defaults)
parser.add_argument("--horizon", type=int, default=32, help="Differentiable imagination rollout horizon H.")
parser.add_argument("--wm_seq_len", type=int, default=8, help="Autoregressive world-model training sequence length k.")
parser.add_argument("--wm_updates", type=int, default=16, help="World model gradient updates per iteration.")
parser.add_argument("--policy_updates", type=int, default=8, help="Policy BPTT updates per iteration.")
parser.add_argument("--wm_batch_size", type=int, default=2048, help="Minibatch size for world-model updates.")
parser.add_argument("--policy_batch_size", type=int, default=2048, help="Batch size of 32-step imagination rollouts.")
parser.add_argument("--replay_capacity", type=int, default=256, help="Ring replay buffer steps per environment.")
parser.add_argument(
    "--policy_arch",
    type=str,
    default="enc_dec",
    choices=["multi_enc_depth", "enc_dec", "mlp"],
    help="Actor architecture: 'multi_enc_depth' (SuperVisualMimic unified Anchor+Depth), 'enc_dec', or 'mlp'.",
)
parser.add_argument(
    "--stage",
    type=str,
    default="auto",
    choices=["auto", "refiner", "tracker", "unified_depth"],
    help="Training stage override ('unified_depth' merges Stage 1 Refiner + Stage 3 Depth Tracker).",
)
parser.add_argument("--history_len", type=int, default=5, help="Proprioception history window length (10 for unified_depth).")
parser.add_argument("--use_box_sdf", action="store_true", default=False, help="Enable analytical 6-DoF box SDF probes in WM (15->183D or 18->195D).")
parser.add_argument("--box_sdf_probes", type=int, default=15, choices=[15, 18], help="Box SDF probe count: 15 (183D V2.1) or 18 (195D V2.2 +pelvis+thighs).")
parser.add_argument("--use_delay_xi", action="store_true", default=False, help="Enable explicit actuator delay channel (+1D) in WM xi.")
parser.add_argument("--depth_feat_dim", type=int, default=128, help="Depth CNN feature dimension for unified_depth.")
parser.add_argument("--depth_hidden", type=str, default="1024,512,256", help="DepthGoalEncoder MLP hidden widths.")
parser.add_argument("--anchor_warmup_iters", type=int, default=450, help="Initial 100%% Anchor warmup iters before Anchor/Depth mix.")
parser.add_argument("--anchor_mix_frac", type=float, default=0.50, help="Anchor env fraction after warmup in unified_depth.")
parser.add_argument("--anchor_anneal_start_iter", type=int, default=0, help="V2.2 P0-1: iter to begin annealing anchor_frac (<=0 disables).")
parser.add_argument("--anchor_anneal_end_iter", type=int, default=2700, help="V2.2 P0-1: iter reaching anchor_final_frac.")
parser.add_argument("--anchor_final_frac", type=float, default=0.15, help="V2.2 P0-1: anchor_frac after main annealing stage.")
parser.add_argument("--anchor_tail_end_iter", type=int, default=3000, help="V2.2 P0-1: tail iter reaching anchor_tail_frac.")
parser.add_argument("--anchor_tail_frac", type=float, default=0.05, help="V2.2 P0-1: final tail anchor_frac.")
parser.add_argument("--latent_bc_weight", type=float, default=0.25, help="Latent alignment weight ||z_depth - sg(z_anchor)||^2.")
parser.add_argument("--depth_lag_min", type=int, default=2, help="Min D435i transport lag steps (50Hz).")
parser.add_argument("--depth_lag_max", type=int, default=3, help="Max D435i transport lag steps (50Hz).")
parser.add_argument("--depth_zoh_period", type=int, default=2, help="Depth camera ZOH refresh period in 50Hz steps.")
parser.add_argument("--depth_stack_frames", type=int, default=1, help="V2.2 P0-2: stacked depth frames along channel dim (1 or 3).")
parser.add_argument("--depth_stack_stride", type=int, default=4, help="V2.2 P0-2: 50Hz step spacing between stacked depth frames.")
parser.add_argument("--depth_mirror_cam_y", type=float, default=0.0, help="V2.2 P0-3: D435i +Y mount offset (0.01753m) for parallax-exact L_sym.")
parser.add_argument("--mirror_sym_stride", type=int, default=0, help="V2.2 P0-3: BPTT step stride for L_sym (0=auto).")
parser.add_argument("--aux_load_weight", type=float, default=0.0, help="V2.2 P1-1: training-only aux load (mass+CoM) Smooth-L1 weight.")
parser.add_argument("--obj_mass_range", type=str, default=None, help="V2.2 P1-1: override box mass uniform abs range in kg, e.g. '0.4,3.0'.")
parser.add_argument("--obj_com_range", type=float, default=0.0, help="V2.2 P1-1: eccentric box CoM +-range in meters (e.g. 0.04 for +-4cm).")
parser.add_argument(
    "--robot_sim2real_dr",
    action="store_true",
    default=False,
    help="Mount full G1 robot-hardware Sim2Real startup DR (joint_default_pos +-0.01rad, torso_com, robot_mass 0.92-1.08x, PD gains 0.88-1.12x, gearbox friction/armature).",
)
parser.add_argument("--depth_bg_boxes", type=int, default=3, help="Random clutter boxes in analytical depth camera.")
parser.add_argument("--depth_box_size_rand", type=float, default=0.15, help="Target box size +-scale randomization in depth camera.")
parser.add_argument("--no_depth_noise", action="store_true", default=False, help="Disable D435i depth noise.")
parser.add_argument("--no_depth_sees_robot", action="store_true", default=False, help="Disable G1 limb capsules in depth.")
parser.add_argument("--no_compile_depth_camera", action="store_true", default=False, help="Disable torch.compile on depth camera.")
parser.add_argument("--actor_latent_dim", type=int, default=32, help="MotionEncoder tanh latent dimension.")
parser.add_argument(
    "--wm_hidden",
    type=str,
    default="1024,1024,1024",
    help="World model hidden widths (PartyMimic 1024x3 with 0.625 4-substep trapezoidal integration).",
)
parser.add_argument(
    "--policy_hidden",
    type=str,
    default="2048,1024,512,256",
    help="Policy hidden widths (applied to MotionEncoder & Decoder when --policy_arch=enc_dec).",
)
parser.add_argument(
    "--optimizer",
    type=str,
    default="muon",
    choices=["muon", "adamw"],
    help="Optimizer for WM & Policy ('muon': Newton-Schulz on internal 2D weights + AdamW; or pure 'adamw').",
)
parser.add_argument("--muon_wd", type=float, default=0.10, help="Decoupled weight decay for Muon 2D matrices.")
parser.add_argument(
    "--policy_ema_decay",
    type=float,
    default=0.995,
    help="Polyak EMA decay for deterministic eval/rollout/exported policy weights (<=0 disables EMA).",
)
parser.add_argument(
    "--term_mode",
    type=str,
    default="hybrid",
    choices=["hybrid", "learned", "analytic"],
    help="Imagination termination probability mode ('hybrid' = max(learned term_head, analytic OOD envelope)).",
)
parser.add_argument(
    "--wm_loss_guard",
    type=float,
    default=5.0,
    help="Skip single WM step when total loss exceeds guard * running_ema (<=0 disables spike guard).",
)
parser.add_argument(
    "--critic_loss_guard",
    type=float,
    default=5.0,
    help="Skip single Critic minibatch step when loss exceeds guard * running_ema (<=0 disables spike guard).",
)
parser.add_argument(
    "--imag_microbatches",
    type=int,
    default=1,
    help="Split --policy_batch_size into M gradient-accumulated imagination microbatches to save VRAM.",
)
parser.add_argument(
    "--freeze_wm_norm_iters",
    type=int,
    default=1000,
    help="Freeze World Model running normalizers after N iterations (<=0 keeps updating).",
)
parser.add_argument(
    "--no_init_wm_from_teacher",
    action="store_true",
    default=False,
    help="Disable Stage 1 -> Stage 3 JointWorldModel warm-start from --teacher_ckpt.",
)
parser.add_argument("--wm_lr", type=float, default=1e-3, help="World model learning rate.")
parser.add_argument("--policy_lr", type=float, default=3e-4, help="Policy BPTT learning rate.")
parser.add_argument("--critic_lr", type=float, default=5e-4, help="Critic learning rate.")
parser.add_argument(
    "--residual_rate_weight",
    type=float,
    default=None,
    help="Override 1st-order residual rate smoothness weight (defaults to SuperMimicTrainCfg).",
)
parser.add_argument(
    "--residual_jerk_weight",
    type=float,
    default=None,
    help="Override 2nd-order residual jerk smoothness weight (defaults to SuperMimicTrainCfg).",
)
parser.add_argument(
    "--torso_sway_weight",
    type=float,
    default=0.0,
    help="Extra local torso roll/pitch sway penalty weight during BPTT imagination (e.g. 0.08 for Tracker fine-tuning).",
)
parser.add_argument(
    "--stand_still_weight",
    type=float,
    default=0.0,
    help="Static stance anti-tiptoe foot-grounding penalty weight when reference motion is stationary (e.g. 0.8).",
)
parser.add_argument(
    "--stand_still_ratio",
    type=float,
    default=0.0,
    help="Fraction of synthetic zero-velocity upright standing clips appended in-memory during training (e.g. 0.18).",
)
parser.add_argument(
    "--flat_feet_weight",
    type=float,
    default=0.0,
    help="Stance foot sole roll/pitch alignment penalty weight against reference during BPTT (e.g. 12.0).",
)
parser.add_argument(
    "--action_delay_prob",
    type=float,
    default=0.0,
    help="Per-rollout probability of 1-step (20ms) causal action delay in Tracker BPTT (e.g. 0.50 for 0~1 step DR).",
)
parser.add_argument(
    "--action_delay2_prob",
    type=float,
    default=0.0,
    help="Per-rollout probability of 2-step (40ms) causal action delay in Tracker BPTT (must satisfy p1 + p2 <= 1.0).",
)
parser.add_argument(
    "--delay_warmup_iters",
    type=int,
    default=None,
    help="Iterations to linearly ramp causal delay probs from 0 (defaults to 400 on long runs >=500 iters, else 0).",
)
parser.add_argument(
    "--cmd_noise_scale",
    type=float,
    default=1.0,
    help="Multiplier on Tracker 36-D command observation noise during imagination (e.g. 2.5 for Generator robustness).",
)
parser.add_argument(
    "--palm_slip_weight",
    type=float,
    default=0.35,
    help="Tangential palm-on-box zero-slip penalty weight during contact in BPTT (eliminates stick-slip re-grasping).",
)
parser.add_argument("--load_acc_weight", type=float, default=0.0, help="V2.0 world-frame box linear acc penalty during contact.")
parser.add_argument("--load_jerk_weight", type=float, default=0.0, help="V2.0 world-frame box jerk*dt penalty during contact.")
parser.add_argument("--load_tilt_weight", type=float, default=0.0, help="V2.0 box local roll/pitch angular velocity wobble damping.")
parser.add_argument("--load_vz_weight", type=float, default=0.0, help="V2.0 box vertical velocity oscillation attenuation.")
parser.add_argument("--palm_sym_weight", type=float, default=0.0, help="V2.0 bilateral palm-sync & equal-height symmetry weight.")
parser.add_argument("--wrist_sat_weight", type=float, default=0.0, help="V2.0 4010 wrist pitch/yaw soft saturation guard (|a|>6).")
parser.add_argument("--upper_smooth_mult", type=float, default=1.0, help="V2.0 upper-body+waist rate/jerk multiplier during contact.")
parser.add_argument("--upper_posture_weight", type=float, default=0.0, help="V2.2 non-saturating Pseudo-Huber upper-body/waist/torso-tilt fidelity weight.")
parser.add_argument("--posture_huber_delta", type=float, default=0.45, help="V3.1 Plan-2 opt-in Pseudo-Huber knee in rad (default 0.45; tighten to 0.20 for fine-tune).")
parser.add_argument("--asym_backlean_scale", type=float, default=1.0, help="V3.1 Plan-2 opt-in asymmetric backward-lean multiplier (default 1.0; set 2.5 for fine-tune).")
parser.add_argument("--asym_backlean_margin_deg", type=float, default=4.0, help="V3.1 Plan-2 backward-lean deadzone in degrees before asymmetric boost (default 4.0).")
parser.add_argument("--lower_posture_weight", type=float, default=0.0, help="V3.1 Plan-2 opt-in mild hip_pitch/knee fidelity weight (default 0.0; set 0.35 for fine-tune).")
parser.add_argument("--elbow_pos_weight", type=float, default=0.0, help="V2.2 non-saturating torso-frame bilateral elbow_link position fidelity weight.")
parser.add_argument("--leg_clearance_weight", type=float, default=0.0, help="V2.2 analytical 3x3 inter-leg capsule clearance barrier weight (thigh/shin/foot).")
parser.add_argument("--leg_clearance_margin", type=float, default=0.05, help="V2.2 inter-leg surface clearance margin in meters (default 0.05m = 5cm).")
parser.add_argument("--leg_lat_corridor_weight", type=float, default=0.0, help="V2.3 pelvis-frame lateral no-cross corridor penalty weight (feet & knees).")
parser.add_argument("--leg_lat_foot_margin", type=float, default=0.14, help="V2.3 min pelvis-Y foot separation (heel/ankle/toe) in meters (default 0.14m).")
parser.add_argument("--leg_lat_knee_margin", type=float, default=0.13, help="V2.3 min pelvis-Y knee separation in meters (default 0.13m).")
parser.add_argument("--leg_turn_boost", type=float, default=0.0, help="V2.3 turning multiplier boost on leg barriers when |yaw_vel|>0.15 rad/s (e.g. 0.8).")
parser.add_argument("--leg_toe_in_weight", type=float, default=0.0, help="V2.3 bilateral relative toe-in (pigeon-toe) convergence penalty weight (e.g. 1.5).")
parser.add_argument("--imag_loco_noise_std", type=float, default=0.0, help="V2.2 reparameterized BPTT leg-only execution noise std (0 on arms/wrists/waist).")
parser.add_argument("--mirror_sym_weight", type=float, default=0.0, help="V2.0 online BPTT XZ-plane mirror equivariance loss weight.")
parser.add_argument("--mirror_sym_frac", type=float, default=0.25, help="V2.0 depth batch fraction for online mirror symmetry loss.")
parser.add_argument(
    "--cam_delay2_prob",
    type=float,
    default=0.50,
    help="Per-rollout prob of 2-step (40ms) G1 onboard camera pose delay in Tracker BPTT.",
)
parser.add_argument(
    "--cam_delay3_prob",
    type=float,
    default=0.35,
    help="Per-rollout prob of 3-step (60ms) G1 onboard camera pose delay in Tracker BPTT.",
)
parser.add_argument(
    "--cam_zoh_period",
    type=int,
    default=2,
    help="G1 onboard camera refresh period in 50Hz steps (2 = 25Hz zero-order hold; <=1 refreshes every step).",
)
parser.add_argument(
    "--cam_occlusion_prob",
    type=float,
    default=0.25,
    help="Probability of near-chest camera blindspot (<0.36m in contact) falling back to bilateral palm FK.",
)
parser.add_argument(
    "--wm_warmup_iters",
    type=int,
    default=None,
    help="Initial iterations before enabling BPTT (defaults to 32 for scratch Refiner >=200 iters, else 8).",
)
parser.add_argument(
    "--explore_std_scale",
    type=float,
    default=1.0,
    help="Multiplier on initial rollout exploration std (use <1.0 e.g. 0.45 for warm-start fine-tuning).",
)
parser.add_argument(
    "--finetune_reset_iter",
    action="store_true",
    default=False,
    help="When initializing from --resume_ckpt, reset iteration to 0 and start fresh optimizer/LR schedules.",
)
parser.add_argument("--bc_coef", type=float, default=1.0, help="Initial Teacher BC weight in Tracker mode.")
parser.add_argument(
    "--bc_min_coef",
    type=float,
    default=0.0,
    help="Minimum Teacher BC weight floor after annealing (default 0.0 unshackles physical balance).",
)
parser.add_argument(
    "--bc_anneal_iters",
    type=int,
    default=None,
    help="Iterations to anneal Teacher BC weight (defaults to 70%% of --max_iterations, e.g. 3500 for 5001).",
)
parser.add_argument("--save_interval", type=int, default=500, help="Checkpoint save interval (iterations).")
parser.add_argument(
    "--ref_residual",
    action="store_true",
    default=False,
    help="Enable reference joint feed-forward residual bias (disabled by default for enc_dec).",
)
parser.add_argument("--no_ref_residual", action="store_true", default=False, help="Disable reference joint residual bias.")
parser.add_argument(
    "--legs_residual",
    action="store_true",
    default=False,
    help="Enable reference joint residual bias on leg joints (disabled by default).",
)
parser.add_argument(
    "--no_legs_residual",
    action="store_true",
    default=False,
    help="Disable reference joint residual bias on leg joints.",
)
parser.add_argument("--no_verify_obs", action="store_true", default=False, help="Skip startup obs alignment assertion.")
parser.add_argument(
    "--no_verify_reward",
    action="store_true",
    default=False,
    help="Skip startup analytical reward & hard termination parity assertion.",
)
parser.add_argument(
    "--obs_verify_atol",
    type=float,
    default=5e-3,
    help="Max allowed per-dimension absolute difference in startup 890-D privileged obs check.",
)
parser.add_argument("--compile", action="store_true", default=False, help="Enable whole-step torch.compile fusion.")
parser.add_argument(
    "--compile_mode",
    type=str,
    default="default",
    help="torch.compile inductor mode ('default' is safe with IsaacLab; 'reduce-overhead' enables CUDA Graphs).",
)
parser.add_argument(
    "--pipeline",
    action="store_true",
    default=False,
    help="Enable 2-GPU async Actor-Learner pipeline (Actor+WM on cuda:0 || 32-step BPTT+Critic on cuda:1).",
)
parser.add_argument(
    "--learner_device",
    type=str,
    default=None,
    help="Optional explicit PyTorch device for async Learner worker when --pipeline is enabled (defaults to cuda:1).",
)

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
hydra_args.append("hydra.run.dir=.")
hydra_args.append("hydra.output_subdir=null")

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Post-Omniverse imports
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils.hydra import hydra_task_config

import sugar_rl.tasks  # noqa: F401
from sugar_rl.supermimic.env_bridge import SugarEnvBridge, scale_physx_cfg_for_num_envs
from sugar_rl.supermimic.trainer import SuperMimicTrainCfg, SuperMimicTrainer

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, _agent_cfg) -> None:
    torch.manual_seed(args_cli.seed)
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    scale_physx_cfg_for_num_envs(env_cfg)
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    if args_cli.motion_folder is not None and hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion"):
        env_cfg.commands.motion.motion_folder = args_cli.motion_folder
    if args_cli.stand_still_ratio > 0.0 and hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion"):
        env_cfg.commands.motion.stand_still_ratio = float(args_cli.stand_still_ratio)

    if (
        args_cli.teacher_motion_folder is not None
        and hasattr(env_cfg, "commands")
        and hasattr(env_cfg.commands, "motion")
    ):
        env_cfg.commands.motion.teacher_motion_folder = args_cli.teacher_motion_folder

    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "motion"):
        from sugar_rl.assets.objects.objects import apply_dataset_box_spec

        apply_dataset_box_spec(
            env_cfg,
            env_cfg.commands.motion.motion_folder,
            env_cfg.commands.motion.teacher_motion_folder,
        )

    # V2.2 P1-1: Wide box mass DR (e.g. [0.4, 3.0] kg) & eccentric CoM DR (e.g. +-4 cm)
    if args_cli.obj_mass_range is not None and hasattr(env_cfg, "events") and hasattr(env_cfg.events, "obj_mass"):
        parts = [float(x.strip()) for x in str(args_cli.obj_mass_range).split(",") if x.strip()]
        if len(parts) != 2 or parts[0] <= 0.0 or parts[1] < parts[0]:
            raise ValueError(f"Invalid --obj_mass_range='{args_cli.obj_mass_range}' (expected 'min_kg,max_kg').")
        env_cfg.events.obj_mass.params["operation"] = "abs"
        env_cfg.events.obj_mass.params["mass_distribution_params"] = (parts[0], parts[1])
        env_cfg.events.obj_mass.params["distribution"] = "uniform"
        env_cfg.events.obj_mass.params["recompute_inertia"] = True
        print(f"[SuperMimic V2.2] Box mass DR overridden -> uniform abs [{parts[0]:.2f}, {parts[1]:.2f}] kg")

    if float(args_cli.obj_com_range) > 0.0 and hasattr(env_cfg, "events"):
        from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
        import sugar_rl.tasks.locomanip.mdp as locomanip_mdp

        r_com = float(args_cli.obj_com_range)
        env_cfg.events.obj_com = EventTerm(
            func=locomanip_mdp.randomize_rigid_object_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("obj"),
                "com_range": {"x": (-r_com, r_com), "y": (-r_com, r_com), "z": (-r_com, r_com)},
            },
        )
        print(f"[SuperMimic V2.2] Eccentric box CoM DR enabled -> uniform +-({r_com * 100.0:.1f} cm) xyz")

    # V2.2 Sim2Real: Mount G1 robot-side hardware DR from BaseTracker EventCfg onto unified_depth (Refiner base)
    if bool(args_cli.robot_sim2real_dr) and hasattr(env_cfg, "events"):
        from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
        import sugar_rl.tasks.locomanip.mdp as locomanip_mdp

        if getattr(env_cfg.events, "add_joint_default_pos", None) is None:
            env_cfg.events.add_joint_default_pos = EventTerm(
                func=locomanip_mdp.randomize_joint_default_pos,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
                    "pos_distribution_params": (-0.01, 0.01),
                    "operation": "add",
                },
            )
        if getattr(env_cfg.events, "base_com", None) is None:
            env_cfg.events.base_com = EventTerm(
                func=locomanip_mdp.randomize_rigid_body_com,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                    "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
                },
            )
        if getattr(env_cfg.events, "robot_mass", None) is None:
            env_cfg.events.robot_mass = EventTerm(
                func=locomanip_mdp.randomize_rigid_body_mass,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                    "operation": "scale",
                    "mass_distribution_params": (0.92, 1.08),
                    "distribution": "uniform",
                    "recompute_inertia": True,
                },
            )
        if getattr(env_cfg.events, "robot_pd_gains", None) is None:
            env_cfg.events.robot_pd_gains = EventTerm(
                func=locomanip_mdp.randomize_actuator_gains,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
                    "stiffness_distribution_params": (0.88, 1.12),
                    "damping_distribution_params": (0.88, 1.12),
                    "operation": "scale",
                    "distribution": "uniform",
                },
            )
        if getattr(env_cfg.events, "robot_joint_friction_armature", None) is None:
            env_cfg.events.robot_joint_friction_armature = EventTerm(
                func=locomanip_mdp.randomize_g1_joint_friction_and_armature,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "leg_friction_range": (0.15, 0.65),
                    "arm_friction_range": (0.04, 0.20),
                    "armature_scale_range": (0.90, 1.10),
                },
            )
        print(
            "[SuperMimic V2.2] Robot Sim2Real DR enabled -> "
            "joint_default_pos(+-0.01rad), torso_com(x+-2.5cm,yz+-5cm), "
            "robot_mass(0.92-1.08x), pd_gains(0.88-1.12x), joint_friction_armature"
        )

    if args_cli.log_dir is not None:
        log_dir = os.path.abspath(args_cli.log_dir)
    else:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_dir = os.path.abspath(os.path.join("logs", "supermimic", args_cli.task, stamp))
    os.makedirs(log_dir, exist_ok=True)
    print(f"[SuperMimic] Logging to: {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[SuperMimic] Recording training videos:")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # Scale batch sizes gracefully when running small smoke tests (e.g. --num_envs 64 or 512)
    total_ring_transitions = env.unwrapped.num_envs * args_cli.replay_capacity
    wm_bs = min(args_cli.wm_batch_size, max(64, total_ring_transitions // 8))
    pol_bs = min(args_cli.policy_batch_size, max(32, env.unwrapped.num_envs))

    bc_anneal_iters = (
        args_cli.bc_anneal_iters
        if args_cli.bc_anneal_iters is not None
        else max(100, int(0.7 * args_cli.max_iterations))
    )

    def _dims(text: str) -> tuple[int, ...]:
        return tuple(int(x) for x in text.split(",") if x.strip())

    default_sm_cfg = SuperMimicTrainCfg()
    pol_dims = _dims(args_cli.policy_hidden)
    if args_cli.policy_arch in ("enc_dec", "multi_enc_depth") or args_cli.stage == "unified_depth":
        use_ref_res = bool(args_cli.ref_residual and not args_cli.no_ref_residual)
        use_legs_res = bool(args_cli.legs_residual and not args_cli.no_legs_residual)
    else:
        use_ref_res = not bool(args_cli.no_ref_residual)
        use_legs_res = bool(args_cli.legs_residual and not args_cli.no_legs_residual)

    if args_cli.wm_warmup_iters is not None:
        wm_warmup_iters = int(args_cli.wm_warmup_iters)
    elif args_cli.teacher_ckpt is None and args_cli.resume_ckpt is None and args_cli.max_iterations >= 200:
        wm_warmup_iters = 32  # 512 WM updates before 32-step BPTT when training Stage 1 Refiner from scratch
    else:
        wm_warmup_iters = 8

    if args_cli.delay_warmup_iters is not None:
        delay_warmup_iters = int(args_cli.delay_warmup_iters)
    elif args_cli.max_iterations >= 500 and (args_cli.action_delay_prob > 0.0 or args_cli.action_delay2_prob > 0.0):
        delay_warmup_iters = 400  # Let early Teacher BC run unmasked before ramping up 20/40ms causal lag
    else:
        delay_warmup_iters = 0

    sm_cfg = SuperMimicTrainCfg(
        stage=args_cli.stage,
        replay_capacity=args_cli.replay_capacity,
        history_len=max(1, int(args_cli.history_len)),
        use_box_sdf=bool(args_cli.use_box_sdf),
        box_sdf_probes=int(args_cli.box_sdf_probes),
        use_delay_xi=bool(args_cli.use_delay_xi),
        depth_feat_dim=int(args_cli.depth_feat_dim),
        depth_hidden_dims=_dims(args_cli.depth_hidden),
        anchor_warmup_iters=int(args_cli.anchor_warmup_iters),
        anchor_mix_frac=float(args_cli.anchor_mix_frac),
        anchor_anneal_start_iter=int(args_cli.anchor_anneal_start_iter),
        anchor_anneal_end_iter=int(args_cli.anchor_anneal_end_iter),
        anchor_final_frac=float(args_cli.anchor_final_frac),
        anchor_tail_end_iter=int(args_cli.anchor_tail_end_iter),
        anchor_tail_frac=float(args_cli.anchor_tail_frac),
        latent_bc_weight=float(args_cli.latent_bc_weight),
        depth_lag_min=int(args_cli.depth_lag_min),
        depth_lag_max=int(args_cli.depth_lag_max),
        depth_zoh_period=int(args_cli.depth_zoh_period),
        depth_stack_frames=max(1, int(args_cli.depth_stack_frames)),
        depth_stack_stride=max(1, int(args_cli.depth_stack_stride)),
        depth_mirror_cam_y=float(args_cli.depth_mirror_cam_y),
        mirror_sym_stride=max(0, int(args_cli.mirror_sym_stride)),
        aux_load_weight=max(0.0, float(args_cli.aux_load_weight)),
        depth_bg_boxes=int(args_cli.depth_bg_boxes),
        depth_box_size_rand=float(args_cli.depth_box_size_rand),
        depth_noise_enabled=not bool(args_cli.no_depth_noise),
        depth_sees_robot=not bool(args_cli.no_depth_sees_robot),
        compile_depth_camera=not bool(args_cli.no_compile_depth_camera),
        wm_hidden_dims=_dims(args_cli.wm_hidden),
        wm_seq_len=args_cli.wm_seq_len,
        wm_updates_per_iter=args_cli.wm_updates,
        wm_batch_size=wm_bs,
        wm_lr=args_cli.wm_lr,
        wm_loss_guard=args_cli.wm_loss_guard,
        freeze_wm_norm_iters=args_cli.freeze_wm_norm_iters,
        term_mode=args_cli.term_mode,
        use_learned_termination=(args_cli.term_mode != "analytic"),
        init_wm_from_teacher=not args_cli.no_init_wm_from_teacher,
        wm_warmup_iters=wm_warmup_iters,
        policy_arch=args_cli.policy_arch,
        actor_latent_dim=args_cli.actor_latent_dim,
        actor_hidden_dims=pol_dims,
        policy_hidden_dims=pol_dims,
        explore_std_scale=args_cli.explore_std_scale,
        imagination_horizon=args_cli.horizon,
        imag_microbatches=max(1, int(args_cli.imag_microbatches)),
        policy_updates_per_iter=args_cli.policy_updates,
        policy_batch_size=pol_bs,
        residual_rate_weight=(
            args_cli.residual_rate_weight
            if args_cli.residual_rate_weight is not None
            else default_sm_cfg.residual_rate_weight
        ),
        residual_jerk_weight=(
            args_cli.residual_jerk_weight
            if args_cli.residual_jerk_weight is not None
            else default_sm_cfg.residual_jerk_weight
        ),
        torso_sway_weight=args_cli.torso_sway_weight,
        stand_still_weight=args_cli.stand_still_weight,
        flat_feet_weight=args_cli.flat_feet_weight,
        action_delay_prob=max(0.0, min(1.0, float(args_cli.action_delay_prob))),
        action_delay2_prob=max(0.0, min(1.0, float(args_cli.action_delay2_prob))),
        delay_warmup_iters=delay_warmup_iters,
        cmd_noise_scale=args_cli.cmd_noise_scale,
        palm_slip_weight=args_cli.palm_slip_weight,
        load_acc_weight=args_cli.load_acc_weight,
        load_jerk_weight=args_cli.load_jerk_weight,
        load_tilt_weight=args_cli.load_tilt_weight,
        load_vz_weight=args_cli.load_vz_weight,
        palm_sym_weight=args_cli.palm_sym_weight,
        wrist_sat_weight=args_cli.wrist_sat_weight,
        upper_smooth_mult=args_cli.upper_smooth_mult,
        upper_posture_weight=args_cli.upper_posture_weight,
        posture_huber_delta=max(0.05, float(args_cli.posture_huber_delta)),
        asym_backlean_scale=max(1.0, float(args_cli.asym_backlean_scale)),
        asym_backlean_margin_rad=math.radians(max(0.0, float(args_cli.asym_backlean_margin_deg))),
        lower_posture_weight=max(0.0, float(args_cli.lower_posture_weight)),
        elbow_pos_weight=args_cli.elbow_pos_weight,
        leg_clearance_weight=max(0.0, float(args_cli.leg_clearance_weight)),
        leg_clearance_margin=max(1e-3, float(args_cli.leg_clearance_margin)),
        leg_lat_corridor_weight=max(0.0, float(args_cli.leg_lat_corridor_weight)),
        leg_lat_foot_margin=max(1e-3, float(args_cli.leg_lat_foot_margin)),
        leg_lat_knee_margin=max(1e-3, float(args_cli.leg_lat_knee_margin)),
        leg_turn_boost=max(0.0, float(args_cli.leg_turn_boost)),
        leg_toe_in_weight=max(0.0, float(args_cli.leg_toe_in_weight)),
        imag_loco_noise_std=max(0.0, float(args_cli.imag_loco_noise_std)),
        mirror_sym_weight=args_cli.mirror_sym_weight,
        mirror_sym_frac=args_cli.mirror_sym_frac,
        cam_delay2_prob=args_cli.cam_delay2_prob,
        cam_delay3_prob=args_cli.cam_delay3_prob,
        cam_zoh_period=args_cli.cam_zoh_period,
        cam_occlusion_prob=args_cli.cam_occlusion_prob,
        optimizer=args_cli.optimizer,
        muon_wd=args_cli.muon_wd,
        policy_ema_decay=args_cli.policy_ema_decay,
        policy_lr=args_cli.policy_lr,
        critic_lr=args_cli.critic_lr,
        critic_loss_guard=args_cli.critic_loss_guard,
        use_ref_residual=use_ref_res,
        legs_use_residual=use_legs_res,
        bc_init_coef=args_cli.bc_coef,
        bc_min_coef=args_cli.bc_min_coef,
        bc_anneal_iters=bc_anneal_iters,
        save_interval=args_cli.save_interval,
        compile_models=args_cli.compile,
        compile_mode=args_cli.compile_mode,
        pipeline=bool(args_cli.pipeline),
        learner_device=args_cli.learner_device,
    )

    bridge = SugarEnvBridge(
        env=env,
        task_name_or_id=args_cli.task,
        verify_obs_on_init=not args_cli.no_verify_obs,
        obs_verify_atol=args_cli.obs_verify_atol,
        verify_reward_on_init=not args_cli.no_verify_reward,
        use_box_sdf=bool(args_cli.use_box_sdf),
        box_sdf_probes=int(args_cli.box_sdf_probes),
        history_len=max(1, int(args_cli.history_len)),
        use_delay_xi=bool(args_cli.use_delay_xi),
    )
    if bool(args_cli.robot_sim2real_dr):
        joff_max = float(bridge.env_xi[:, 5:34].abs().max().item())
        tcom_max = float(bridge.env_xi[:, 34:37].abs().max().item())
        omass_lo = float(bridge.env_xi[:, 4].min().item())
        omass_hi = float(bridge.env_xi[:, 4].max().item())
        print(
            f"[SuperMimic V2.2] Live xi DR verified -> "
            f"max|jpos_off|={joff_max:.4f} rad, max|torso_com|={tcom_max * 100.0:.2f} cm, "
            f"obj_mass_ratio=[{omass_lo:.2f}, {omass_hi:.2f}]"
        )
    trainer = SuperMimicTrainer(
        bridge=bridge,
        log_dir=log_dir,
        cfg=sm_cfg,
        teacher_ckpt=args_cli.teacher_ckpt,
    )

    resumed_local = trainer.auto_resume() if args_cli.auto_resume else None
    if resumed_local is None and args_cli.resume_ckpt is not None:
        reset_ft = bool(args_cli.finetune_reset_iter)
        resumed_it = trainer.load_checkpoint(
            args_cli.resume_ckpt, reset_iter=reset_ft, load_optimizers=not reset_ft
        )
        mode_tag = "Fine-tuned (iter reset to 0)" if reset_ft else f"Resumed at iteration {resumed_it}"
        print(f"[SuperMimic] {mode_tag} from {args_cli.resume_ckpt}")

    final_ckpt = trainer.learn(max_iterations=args_cli.max_iterations)
    print(f"[SuperMimic] Training complete! Final checkpoint saved at: {final_ckpt}")
    bridge.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
