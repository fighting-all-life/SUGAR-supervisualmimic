#!/usr/bin/env bash
# PASSAGE-Style Depth Flow Generator Pipeline (Step C1 Supervised Flow Matching -> Step C2 Frozen-Tracker ReinFlow PPO -> Step D Eval/Export)
# Completely standalone from `train_svm_e2e_depth_v22.sh` so running Step A jobs on GPU 2/3 are never touched.
#
# Usage:
#   OUT_ROOT=outputs/CarryBox_svm_e2e_depth_v22_195d_sim2real \
#     bash scripts/server/train_generator_rl_passage.sh [rollout|c1|c2|eval|export|all|full] [GPU_ID]
set -euo pipefail

STAGE="${1:-all}"
GPU_ID="${2:-4}"

WS_ROOT="/home/airsea/users/zhangxingming/sugar-supervisualmimic"
FUSION_DIR="${WS_ROOT}/fusion"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
source "${WS_ROOT}/env.sh" "${GPU_ID}"
cd "${FUSION_DIR}"

OUT_ROOT="${OUT_ROOT:-outputs/CarryBox_svm_e2e_depth_v22_195d_sim2real}"
MOTION_DIR="${MOTION_DIR:-data/CarryBoxUnified_V21_AbdomenCarry}"
TEST_MOTION_DIR="${TEST_MOTION_DIR:-data/CarryBoxUnified_V21_AbdomenCarry_test}"
TRACKER_CKPT="${TRACKER_CKPT:-${OUT_ROOT}/unified_depth/depth_tracker_latest.pt}"
ROLLOUT_DIR="${ROLLOUT_DIR:-${OUT_ROOT}/rollout_datasets/depth_tracker}"
GEN_C1_DIR="${GEN_C1_DIR:-${OUT_ROOT}/depth_flow_generator_c1}"
GEN_C2_DIR="${GEN_C2_DIR:-${OUT_ROOT}/depth_flow_generator_c2_rl}"
EXPORT_DIR="${EXPORT_DIR:-${OUT_ROOT}/export_e2e_depth_passage_rl}"
EVAL_JSON="${EVAL_JSON:-${OUT_ROOT}/eval_depth_e2e_mujoco_passage_rl.json}"

FLOW_STEPS="${FLOW_STEPS:-4}"
ROLLOUT_NUM_ENVS="${ROLLOUT_NUM_ENVS:-512}"
C1_EPOCHS="${C1_EPOCHS:-601}"
C2_NUM_ENVS="${C2_NUM_ENVS:-256}"
C2_ITERS="${C2_ITERS:-300}"
C2_ROLLOUT_STEPS="${C2_ROLLOUT_STEPS:-16}"
BOX_DISTURB_PROB="${BOX_DISTURB_PROB:-0.45}"
OBJ_MASS_RANGE="${OBJ_MASS_RANGE:-0.4,3.0}"
OBJ_COM_RANGE="${OBJ_COM_RANGE:-0.04}"
ROBOT_SIM2REAL_DR="${ROBOT_SIM2REAL_DR:-1}"
RTC_MODE="${RTC_MODE:-inpaint}"
GEN_ASYNC_DELAY="${GEN_ASYNC_DELAY:-1}"  # 4-step Flow Matching (~12 ms on Orin NX -> 1 control step!)
PYTHON_BIN="${PYTHON_BIN:-/home/airsea/miniconda3/envs/yxm_fusion/bin/python}"

run_rollout() {
  if [[ ! -f "${TRACKER_CKPT}" ]]; then
    echo "[ERROR] Missing Depth Tracker checkpoint: ${TRACKER_CKPT}" >&2
    exit 1
  fi
  echo "================================================================"
  echo "[PASSAGE Step B] Depth-Tracker Rollout + 17-Float Zero-Storage Zarr (GPU ${GPU_ID})"
  echo "  tracker=${TRACKER_CKPT} -> ${ROLLOUT_DIR}"
  echo "================================================================"
  mkdir -p "${ROLLOUT_DIR}"
  "${PYTHON_BIN}" -u scripts/supermimic/play.py \
    --task Sugar-G129dof-CarryBox-Tracker-Rollout \
    --checkpoint "${TRACKER_CKPT}" \
    --motion_folder "${MOTION_DIR}" \
    --teacher_motion_folder "${MOTION_DIR}" \
    --rollout_dir "${ROLLOUT_DIR}" \
    --num_envs "${ROLLOUT_NUM_ENVS}" \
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

run_c1() {
  local zarr_dir="${ROLLOUT_DIR}/il_dataset"
  if [[ ! -d "${zarr_dir}" ]]; then
    echo "[ERROR] Missing Step B Zarr dataset: ${zarr_dir}" >&2
    exit 1
  fi
  echo "================================================================"
  echo "[PASSAGE Step C1] 4-Step Rectified Flow Matching Supervised Pretrain (GPU ${GPU_ID})"
  echo "  dataset=${zarr_dir} -> ${GEN_C1_DIR}"
  echo "================================================================"
  mkdir -p "${GEN_C1_DIR}"
  "${PYTHON_BIN}" -u scripts/sugar_il/train.py \
    --config-name=train_generator_workspace \
    task=CarryBox \
    use_depth=True \
    use_proprio=True \
    use_target=True \
    supports_stand_start=True \
    terminal_upsample_steps=16 \
    terminal_upsample_factor=4 \
    num_epochs="${C1_EPOCHS}" \
    dataset_path="${FUSION_DIR}/${zarr_dir}" \
    log_path="${FUSION_DIR}/${GEN_C1_DIR}" \
    training.use_ema=True \
    training.checkpoint_every=50 \
    policy.gen_mode=flow_matching \
    policy.num_inference_steps="${FLOW_STEPS}" \
    policy.flow_time_scale=100.0 \
    policy.last_action_noise_std=0.05 \
    policy.vel_loss_weight=0.15 \
    policy.acc_loss_weight=0.05
}

run_c2() {
  local c1_ckpt="${GEN_C1_DIR}/checkpoints/latest.ckpt"
  if [[ ! -f "${TRACKER_CKPT}" ]]; then
    echo "[ERROR] Missing frozen Tracker ckpt: ${TRACKER_CKPT}" >&2
    exit 1
  fi
  if [[ ! -f "${c1_ckpt}" ]]; then
    echo "[ERROR] Missing Step C1 Flow Generator ckpt: ${c1_ckpt}" >&2
    exit 1
  fi
  local dr_args=()
  if [[ "${ROBOT_SIM2REAL_DR}" == "1" ]]; then
    dr_args+=(--robot_sim2real_dr)
  fi
  echo "================================================================"
  echo "[PASSAGE Step C2] Frozen-Tracker ReinFlow PPO Closed-Loop Post-Training (GPU ${GPU_ID})"
  echo "  frozen_tracker=${TRACKER_CKPT}"
  echo "  c1_prior=${c1_ckpt} -> ${GEN_C2_DIR}"
  echo "================================================================"
  mkdir -p "${GEN_C2_DIR}"
  "${PYTHON_BIN}" -u scripts/sugar_il/train_generator_rl.py \
    --task Sugar-G129dof-CarryBox-Refiner \
    --tracker_ckpt "${TRACKER_CKPT}" \
    --generator_ckpt "${c1_ckpt}" \
    --motion_folder "${MOTION_DIR}" \
    --out_dir "${GEN_C2_DIR}" \
    --num_envs "${C2_NUM_ENVS}" \
    --total_iters "${C2_ITERS}" \
    --rollout_steps "${C2_ROLLOUT_STEPS}" \
    --num_flow_steps "${FLOW_STEPS}" \
    --box_disturb_prob "${BOX_DISTURB_PROB}" \
    --obj_mass_range "${OBJ_MASS_RANGE}" \
    --obj_com_range "${OBJ_COM_RANGE}" \
    "${dr_args[@]}" \
    --headless
}

run_eval() {
  local gen_ckpt="${GEN_C2_DIR}/checkpoints/latest.ckpt"
  echo "================================================================"
  echo "[PASSAGE Step D1] 500Hz MuJoCo E2E Depth + 4-Step Flow RTC Eval"
  echo "================================================================"
  export MUJOCO_GL=egl
  "${PYTHON_BIN}" -u scripts/sim2real/eval_depth_e2e_mujoco.py \
    --tracker_ckpt "${TRACKER_CKPT}" \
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
  local gen_ckpt="${GEN_C2_DIR}/checkpoints/latest.ckpt"
  echo "================================================================"
  echo "[PASSAGE Step D2] Exporting 4-Step Flow Generator + 3-Frame Depth Tracker ONNX"
  echo "================================================================"
  "${PYTHON_BIN}" -u scripts/sim2real/export_onboard_models.py \
    --tracker_ckpt "${TRACKER_CKPT}" \
    --generator_ckpt "${gen_ckpt}" \
    --out_dir "${EXPORT_DIR}" \
    --opset 17
}

case "${STAGE}" in
  rollout) run_rollout ;;
  c1)      run_c1 ;;
  c2)      run_c2 ;;
  eval)    run_eval ;;
  export)  run_export ;;
  all)
    run_c1
    run_c2
    run_eval
    run_export
    ;;
  full)
    run_rollout
    run_c1
    run_c2
    run_eval
    run_export
    ;;
  *)
    echo "Unknown stage '${STAGE}'. Use: rollout | c1 | c2 | eval | export | all | full" >&2
    exit 2
    ;;
esac
