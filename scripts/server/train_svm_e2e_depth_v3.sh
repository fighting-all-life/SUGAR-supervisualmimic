#!/usr/bin/env bash
# SUGAR x SuperVisualMimic V3.0 Full Pipeline (Step A V3.0 Safe-Turn Heavy-Load Tracker -> Step B..D PASSAGE x HLO-AMP)
# Step A uses boosted bounded uniform command noise (`--cmd_noise_scale 2.0`, HLO-AMP Table 3) + wide `[0.4, 5.0] kg` payload
# + `+-25%` box size DR + V2.3 3-layer safe-turn leg corridor + 5-term Robot Sim2Real DR.
set -euo pipefail

STAGE="${1:-all}"
GPU_ID="${2:-7}"

WS_ROOT="/home/airsea/users/zhangxingming/sugar-supervisualmimic"
SCRIPT_FUSION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FUSION_DIR="${FUSION_DIR:-${SCRIPT_FUSION_DIR}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
source "${WS_ROOT}/env.sh" "${GPU_ID}"
export FUSION_ROOT="${FUSION_DIR}"
export PYTHONPATH="${FUSION_DIR}:${FUSION_DIR}/source/sugar_rl:${FUSION_DIR}/source/sugar_il"
cd "${FUSION_DIR}"

OUT_ROOT="${OUT_ROOT:-outputs/CarryBox_svm_v30_full_195d}"
MOTION_DIR="${MOTION_DIR:-data/CarryBoxUnified_V23_SafeTurn}"
TEST_MOTION_DIR="${TEST_MOTION_DIR:-data/CarryBoxUnified_V23_SafeTurn_test}"
UNIFIED_DIR="${OUT_ROOT}/unified_depth"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITERS="${MAX_ITERS:-3001}"
# V3.1 Plan-2 opt-in Step A posture fine-tune switches (defaults keep bit-exact V3.1;
# for fine-tune preset use: POSTURE_HUBER_DELTA=0.20 ASYM_BACKLEAN_SCALE=2.5 LOWER_POSTURE_WEIGHT=0.35)
POSTURE_HUBER_DELTA="${POSTURE_HUBER_DELTA:-0.45}"
ASYM_BACKLEAN_SCALE="${ASYM_BACKLEAN_SCALE:-1.0}"
ASYM_BACKLEAN_MARGIN_DEG="${ASYM_BACKLEAN_MARGIN_DEG:-4.0}"
LOWER_POSTURE_WEIGHT="${LOWER_POSTURE_WEIGHT:-0.0}"
PYTHON_BIN="${PYTHON_BIN:-${WS_ROOT}/bin/zxm_svm_v30_hlo}"

run_stage1() {
  mkdir -p "${UNIFIED_DIR}"
  "${PYTHON_BIN}" -u scripts/supermimic/train.py \
    --task Sugar-G129dof-CarryBox-Refiner \
    --stage unified_depth \
    --policy_arch multi_enc_depth \
    --motion_folder "${MOTION_DIR}" \
    --log_dir "${UNIFIED_DIR}" \
    --num_envs "${NUM_ENVS}" \
    --wm_batch_size 2048 \
    --policy_batch_size 2048 \
    --history_len 16 \
    --use_box_sdf \
    --box_sdf_probes 18 \
    --use_delay_xi \
    --max_iterations "${MAX_ITERS}" \
    --wm_warmup_iters 32 \
    --anchor_warmup_iters 450 \
    --anchor_mix_frac 0.50 \
    --anchor_anneal_start_iter 2000 \
    --anchor_anneal_end_iter 2700 \
    --anchor_final_frac 0.15 \
    --anchor_tail_end_iter 3000 \
    --anchor_tail_frac 0.05 \
    --latent_bc_weight 0.25 \
    --depth_stack_frames 3 \
    --depth_stack_stride 4 \
    --depth_mirror_cam_y 0.01753 \
    --mirror_sym_weight 0.12 \
    --mirror_sym_frac 0.50 \
    --mirror_sym_stride 4 \
    --obj_mass_range 0.4,5.0 \
    --obj_com_range 0.04 \
    --aux_load_weight 0.05 \
    --action_delay_prob 0.40 \
    --action_delay2_prob 0.10 \
    --delay_warmup_iters 600 \
    --depth_lag_min 2 \
    --depth_lag_max 3 \
    --depth_zoh_period 2 \
    --depth_bg_boxes 3 \
    --depth_box_size_rand 0.25 \
    --stand_still_weight 0.8 \
    --stand_still_ratio 0.18 \
    --flat_feet_weight 12.0 \
    --palm_slip_weight 0.35 \
    --cmd_noise_scale 2.0 \
    --torso_sway_weight 0.25 \
    --load_acc_weight 0.06 \
    --load_jerk_weight 0.05 \
    --load_tilt_weight 0.15 \
    --load_vz_weight 0.40 \
    --palm_sym_weight 5.0 \
    --wrist_sat_weight 0.05 \
    --upper_posture_weight 1.0 \
    --posture_huber_delta "${POSTURE_HUBER_DELTA}" \
    --asym_backlean_scale "${ASYM_BACKLEAN_SCALE}" \
    --asym_backlean_margin_deg "${ASYM_BACKLEAN_MARGIN_DEG}" \
    --lower_posture_weight "${LOWER_POSTURE_WEIGHT}" \
    --elbow_pos_weight 20.0 \
    --leg_clearance_weight 3.0 \
    --leg_clearance_margin 0.065 \
    --leg_lat_corridor_weight 4.0 \
    --leg_lat_foot_margin 0.14 \
    --leg_lat_knee_margin 0.13 \
    --leg_turn_boost 0.8 \
    --leg_toe_in_weight 1.5 \
    --imag_loco_noise_std 0.025 \
    --residual_rate_weight 0.12 \
    --residual_jerk_weight 0.12 \
    --upper_smooth_mult 2.5 \
    --robot_sim2real_dr \
    --save_interval 500 \
    --compile \
    --auto_resume \
    --headless
}

case "${STAGE}" in
  stage1) run_stage1 ;;
  all)
    run_stage1
    OUT_ROOT="${OUT_ROOT}" \
      TRACKER_CKPT="${UNIFIED_DIR}/depth_tracker_latest.pt" \
      MOTION_DIR="${MOTION_DIR}" \
      TEST_MOTION_DIR="${TEST_MOTION_DIR}" \
      PYTHON_BIN="${PYTHON_BIN}" \
      bash scripts/server/train_generator_rl_v3.sh full "${GPU_ID}"
    ;;
  *)
    OUT_ROOT="${OUT_ROOT}" \
      TRACKER_CKPT="${UNIFIED_DIR}/depth_tracker_latest.pt" \
      MOTION_DIR="${MOTION_DIR}" \
      TEST_MOTION_DIR="${TEST_MOTION_DIR}" \
      PYTHON_BIN="${PYTHON_BIN}" \
      bash scripts/server/train_generator_rl_v3.sh "${STAGE}" "${GPU_ID}"
    ;;
esac
