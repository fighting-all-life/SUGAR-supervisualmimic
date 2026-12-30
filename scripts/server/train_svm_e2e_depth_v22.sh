#!/usr/bin/env bash
# SUGAR x SuperVisualMimic V2.2 End-to-End Depth-Perceptive CarryBox Pipeline (P0 + P1 Architecture Upgrade)
# Upgrades over V2.1:
#   P0-1: Two-stage anc_ratio late annealing (0.50 -> 0.15 @ 2000..2700 -> 0.05 @ 2700..3000) to close depth_succ gap
#   P0-2: 3-frame short-horizon temporal depth stack `(3, 58, 87)` with stride=4 (0.08 s spacing, 0.16 s velocity/occlusion window)
#   P0-3: Exact D435i `y=+1.753 cm` optical-center parallax warp in L_sym + boosted bilateral symmetry (`mirror_sym=0.12, frac=0.50, stride=4, palm_sym=5.0`)
#   P1-1: Wide dynamic load mass DR `[0.4, 3.0] kg` + eccentric CoM DR `+-4 cm` + `history_len=16` (0.32 s) + training-only `aux_load_head` (0 deploy cost)
#   P1-2: Real-hardware async-delay-aware RTC (`gen_async_delay_steps=3`, `rtc_delay_50hz=3` -> zero boundary seam jump at 60 ms latency)
#
# Usage:
#   bash scripts/server/train_svm_e2e_depth_v22.sh stage1    [GPU_ID]
#   bash scripts/server/train_svm_e2e_depth_v22.sh rollout   [GPU_ID]
#   bash scripts/server/train_svm_e2e_depth_v22.sh generator [GPU_ID]
#   bash scripts/server/train_svm_e2e_depth_v22.sh eval      [GPU_ID]
#   bash scripts/server/train_svm_e2e_depth_v22.sh export    [GPU_ID]
#   bash scripts/server/train_svm_e2e_depth_v22.sh all       [GPU_ID]
set -euo pipefail

STAGE="${1:-all}"
GPU_ID="${2:-0}"

WS_ROOT="/home/airsea/users/zhangxingming/sugar-supervisualmimic"
FUSION_DIR="${WS_ROOT}/fusion"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
source "${WS_ROOT}/env.sh" "${GPU_ID}"
cd "${FUSION_DIR}"

OUT_ROOT="${OUT_ROOT:-outputs/CarryBox_svm_e2e_depth_v22_195d}"
MOTION_DIR="${MOTION_DIR:-data/CarryBoxUnified_V21_AbdomenCarry}"
TEST_MOTION_DIR="${TEST_MOTION_DIR:-data/CarryBoxUnified_V21_AbdomenCarry_test}"
UNIFIED_DIR="${OUT_ROOT}/unified_depth"
ROLLOUT_DIR="${OUT_ROOT}/rollout_datasets/depth_tracker"
GEN_DIR="${OUT_ROOT}/depth_generator"
EXPORT_DIR="${OUT_ROOT}/export_e2e_depth"
EVAL_JSON="${OUT_ROOT}/eval_depth_e2e_mujoco_rtc_async3.json"

NUM_ENVS="${NUM_ENVS:-4096}"
WM_BATCH_SIZE="${WM_BATCH_SIZE:-2048}"
POLICY_BATCH_SIZE="${POLICY_BATCH_SIZE:-2048}"
MAX_ITERS="${MAX_ITERS:-3001}"
GEN_EPOCHS="${GEN_EPOCHS:-601}"
RTC_MODE="${RTC_MODE:-inpaint}"
GEN_ASYNC_DELAY="${GEN_ASYNC_DELAY:-3}"
ROBOT_SIM2REAL_DR="${ROBOT_SIM2REAL_DR:-0}"
PYTHON_BIN="${PYTHON_BIN:-${WS_ROOT}/bin/zxm_svm_v22_195d}"

run_stage1() {
  local extra_dr_args=()
  if [[ "${ROBOT_SIM2REAL_DR}" == "1" ]]; then
    extra_dr_args+=(--robot_sim2real_dr)
  fi
  echo "================================================================"
  echo "[V2.2 Step A] Unified 195-D (18-Probe Full Front Envelope) Depth Tracker (GPU ${GPU_ID})"
  echo "  motion_folder=${MOTION_DIR} | num_envs=${NUM_ENVS} | max_iterations=${MAX_ITERS} | robot_sim2real_dr=${ROBOT_SIM2REAL_DR}"
  echo "  log_dir=${UNIFIED_DIR}"
  echo "================================================================"
  mkdir -p "${UNIFIED_DIR}"
  "${PYTHON_BIN}" -u scripts/supermimic/train.py \
    --task Sugar-G129dof-CarryBox-Refiner \
    --stage unified_depth \
    --policy_arch multi_enc_depth \
    --motion_folder "${MOTION_DIR}" \
    --log_dir "${UNIFIED_DIR}" \
    --num_envs "${NUM_ENVS}" \
    --wm_batch_size "${WM_BATCH_SIZE}" \
    --policy_batch_size "${POLICY_BATCH_SIZE}" \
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
    --obj_mass_range 0.4,3.0 \
    --obj_com_range 0.04 \
    --aux_load_weight 0.05 \
    --action_delay_prob 0.40 \
    --action_delay2_prob 0.10 \
    --delay_warmup_iters 600 \
    --depth_lag_min 2 \
    --depth_lag_max 3 \
    --depth_zoh_period 2 \
    --depth_bg_boxes 3 \
    --depth_box_size_rand 0.15 \
    --stand_still_weight 0.8 \
    --stand_still_ratio 0.18 \
    --flat_feet_weight 12.0 \
    --palm_slip_weight 0.35 \
    --cmd_noise_scale 1.2 \
    --torso_sway_weight 0.25 \
    --load_acc_weight 0.06 \
    --load_jerk_weight 0.05 \
    --load_tilt_weight 0.15 \
    --load_vz_weight 0.40 \
    --palm_sym_weight 5.0 \
    --wrist_sat_weight 0.05 \
    --upper_posture_weight 1.0 \
    --elbow_pos_weight 20.0 \
    --leg_clearance_weight 2.5 \
    --leg_clearance_margin 0.05 \
    --imag_loco_noise_std 0.025 \
    --residual_rate_weight 0.12 \
    --residual_jerk_weight 0.12 \
    --upper_smooth_mult 2.5 \
    --save_interval 500 \
    --compile \
    --auto_resume \
    "${extra_dr_args[@]}" \
    --headless
}

run_rollout() {
  local ckpt="${UNIFIED_DIR}/depth_tracker_latest.pt"
  if [[ ! -f "${ckpt}" ]]; then
    echo "[ERROR] Missing standalone depth tracker checkpoint: ${ckpt}" >&2
    exit 1
  fi
  echo "================================================================"
  echo "[V2.2 Step B] 3-Frame Depth-Tracker Rollout + 17-Float Zero-Storage Zarr"
  echo "  checkpoint=${ckpt} -> ${ROLLOUT_DIR}"
  echo "================================================================"
  mkdir -p "${ROLLOUT_DIR}"
  "${PYTHON_BIN}" -u scripts/supermimic/play.py \
    --task Sugar-G129dof-CarryBox-Tracker-Rollout \
    --checkpoint "${ckpt}" \
    --motion_folder "${MOTION_DIR}" \
    --teacher_motion_folder "${MOTION_DIR}" \
    --rollout_dir "${ROLLOUT_DIR}" \
    --num_envs 512 \
    --action_delay_prob 0.40 \
    --depth_lag_min 2 \
    --depth_lag_max 3 \
    --depth_zoh_period 2 \
    --depth_bg_boxes 2 \
    --headless

  "${PYTHON_BIN}" -u scripts/sugar_rl/process_tracker_rollout.py \
    --data_dir "${ROLLOUT_DIR}" \
    --hindsight_relabel \
    --zero_pad_vel \
    --prepend_stand_start \
    --box_size 0.34,0.30,0.28
}

run_generator() {
  local zarr_dir="${ROLLOUT_DIR}/il_dataset"
  if [[ ! -d "${zarr_dir}" ]]; then
    echo "[ERROR] Missing Zarr dataset: ${zarr_dir}" >&2
    exit 1
  fi
  echo "================================================================"
  echo "[V2.2 Step C] Zero-Storage Depth Diffusion Generator (C1/C2 Smooth + Async RTC Ready)"
  echo "  dataset=${zarr_dir} -> ${GEN_DIR}"
  echo "================================================================"
  mkdir -p "${GEN_DIR}"
  "${PYTHON_BIN}" -u scripts/sugar_il/train.py \
    --config-name=train_generator_workspace \
    task=CarryBox \
    use_depth=True \
    use_proprio=True \
    use_target=True \
    supports_stand_start=True \
    terminal_upsample_steps=16 \
    terminal_upsample_factor=4 \
    num_epochs="${GEN_EPOCHS}" \
    dataset_path="${FUSION_DIR}/${zarr_dir}" \
    log_path="${FUSION_DIR}/${GEN_DIR}" \
    training.use_ema=True \
    training.checkpoint_every=50 \
    policy.last_action_noise_std=0.05 \
    policy.vel_loss_weight=0.15 \
    policy.acc_loss_weight=0.05
}

run_eval() {
  local trk_ckpt="${UNIFIED_DIR}/depth_tracker_latest.pt"
  local gen_ckpt="${GEN_DIR}/checkpoints/latest.ckpt"
  echo "================================================================"
  echo "[V2.2 Step D1] 500Hz MuJoCo E2E Depth + Async-${GEN_ASYNC_DELAY} RTC (${RTC_MODE}) Eval (S1~S8)"
  echo "================================================================"
  export MUJOCO_GL=egl
  "${PYTHON_BIN}" -u scripts/sim2real/eval_depth_e2e_mujoco.py \
    --tracker_ckpt "${trk_ckpt}" \
    --generator_ckpt "${gen_ckpt}" \
    --motion_folder "${TEST_MOTION_DIR}" \
    --action_delay_steps 1 \
    --gen_async_delay_steps "${GEN_ASYNC_DELAY}" \
    --rtc_delay_50hz "${GEN_ASYNC_DELAY}" \
    --cam_target_age_s 0.05 \
    --rtc_mode "${RTC_MODE}" \
    --rtc_overlap_steps 4 \
    --rtc_guidance_weight 1.0 \
    --out_json "${EVAL_JSON}"
}

run_export() {
  local trk_ckpt="${UNIFIED_DIR}/depth_tracker_latest.pt"
  local gen_ckpt="${GEN_DIR}/checkpoints/latest.ckpt"
  echo "================================================================"
  echo "[V2.2 Step D2] Exporting 3-Frame Depth Tracker ONNX + Async RTC Bundle"
  echo "================================================================"
  "${PYTHON_BIN}" -u scripts/sim2real/export_onboard_models.py \
    --tracker_ckpt "${trk_ckpt}" \
    --generator_ckpt "${gen_ckpt}" \
    --out_dir "${EXPORT_DIR}" \
    --opset 17
}

case "${STAGE}" in
  stage1)    run_stage1 ;;
  rollout)   run_rollout ;;
  generator) run_generator ;;
  eval)      run_eval ;;
  export)    run_export ;;
  cd)
    run_generator
    run_eval
    run_export
    ;;
  bcd)
    run_rollout
    run_generator
    run_eval
    run_export
    ;;
  all)
    run_stage1
    run_rollout
    run_generator
    run_eval
    run_export
    ;;
  *)
    echo "Unknown stage '${STAGE}'. Use: stage1 | rollout | generator | eval | export | cd | bcd | all" >&2
    exit 2
    ;;
esac
