#!/usr/bin/env bash
# V3.0 PASSAGE x HLO-AMP Onboard-Depth Closed-Loop Pipeline
# Fuses our zero-MoCap 3-frame D435i depth closed-loop stack with all 5 real-hardware-validated HLO-AMP mechanisms:
#   1. HL->LL Interface Double Insurance: empirical dataset [c_min, c_max] envelope hard-clipping + pre-clip OOD penalty + HL/LL mismatch
#   2. Phase-Blind 5-Stage Task Scheduler (`0..4`) with Drop-Fallback Edge (`Phase 2 -> 0`) + velocity-projected bounded rewards
#   3. Per-axis Hard-Clipped Goal Observation (`obs_goal_clip_m=2.2`) for arbitrary-distance OOD extrapolation
#   4. Targeted HL RSI (`hl_rsi_prob=0.30`) + Periodic Impulsive Box/Robot Push Curriculum (triggers real drop-recovery!)
#   5. Heavy Payload (`0.4..5.0 kg`) + Multi-Size Box Geometry DR (`+-25%`) + 5-Term Robot Sim2Real DR + V2.3 Safe-Turn Leg Corridor
#
# Usage:
#   bash scripts/server/train_generator_rl_v3.sh [rollout|c1|c2|eval|export|all|full] [GPU_ID]
set -euo pipefail

STAGE="${1:-full}"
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

OUT_ROOT="${OUT_ROOT:-outputs/CarryBox_svm_v30_hlo_passage_195d}"
MOTION_DIR="${MOTION_DIR:-data/CarryBoxUnified_V23_SafeTurn}"
TEST_MOTION_DIR="${TEST_MOTION_DIR:-data/CarryBoxUnified_V23_SafeTurn_test}"
# Default frozen 50 Hz 195-D 3-frame-depth Tracker (override with V2.3 model_3000 once finished)
TRACKER_CKPT="${TRACKER_CKPT:-outputs/CarryBox_svm_e2e_depth_v22_195d/unified_depth/model_2500_depth_tracker.pt}"
ROLLOUT_DIR="${ROLLOUT_DIR:-${OUT_ROOT}/rollout_datasets/depth_tracker}"
GEN_C1_DIR="${GEN_C1_DIR:-${OUT_ROOT}/depth_flow_generator_c1}"
GEN_C2_DIR="${GEN_C2_DIR:-${OUT_ROOT}/depth_flow_generator_c2_hlo_v3}"
EXPORT_DIR="${EXPORT_DIR:-${OUT_ROOT}/export_e2e_depth_v30_hlo}"
EVAL_JSON="${EVAL_JSON:-${OUT_ROOT}/eval_depth_e2e_mujoco_v30_hlo.json}"

FLOW_STEPS="${FLOW_STEPS:-4}"
ROLLOUT_NUM_ENVS="${ROLLOUT_NUM_ENVS:-512}"
C1_EPOCHS="${C1_EPOCHS:-301}"
C2_NUM_ENVS="${C2_NUM_ENVS:-256}"
C2_ITERS="${C2_ITERS:-250}"
C2_ROLLOUT_STEPS="${C2_ROLLOUT_STEPS:-16}"
BOX_DISTURB_PROB="${BOX_DISTURB_PROB:-0.45}"
OBJ_MASS_RANGE="${OBJ_MASS_RANGE:-0.4,5.0}"
OBJ_COM_RANGE="${OBJ_COM_RANGE:-0.04}"
DEPTH_BOX_SIZE_RAND="${DEPTH_BOX_SIZE_RAND:-0.25}"
ROBOT_SIM2REAL_DR="${ROBOT_SIM2REAL_DR:-1}"
RTC_MODE="${RTC_MODE:-inpaint}"
GEN_ASYNC_DELAY="${GEN_ASYNC_DELAY:-1}"
GEN_ASYNC_DELAY_MAX="${GEN_ASYNC_DELAY_MAX:-2}"
CONTACT_HYSTERESIS="${CONTACT_HYSTERESIS:-1}"
INTERNAL_SLOSH_PROB="${INTERNAL_SLOSH_PROB:-0.20}"
SIGMA_MIN="${SIGMA_MIN:-0.02}"
SIGMA_MAX="${SIGMA_MAX:-0.12}"
INIT_SIGMA="${INIT_SIGMA:-0.06}"
CURRIC_WARMUP_FRAC="${CURRIC_WARMUP_FRAC:-0.40}"
CURRIC_MIN_SCALE="${CURRIC_MIN_SCALE:-0.15}"
W_TORSO_BACKLEAN_PEN="${W_TORSO_BACKLEAN_PEN:-1.5}"
TORSO_BACKLEAN_LIMIT_DEG="${TORSO_BACKLEAN_LIMIT_DEG:-8.0}"
ENABLE_V3_STRESS_SUITE="${ENABLE_V3_STRESS_SUITE:-1}"
PYTHON_BIN="${PYTHON_BIN:-${WS_ROOT}/bin/zxm_svm_v30_hlo}"

check_tracker_meta() {
  "${PYTHON_BIN}" -c "
import torch, sys
p = sys.argv[1]
d = torch.load(p, map_location='cpu', weights_only=False)
print(f'[V3.0 Tracker Metadata Check] {p} -> arch={d.get(\"policy_arch\")}, history_len={d.get(\"history_len\")}, depth_in_channels={d.get(\"depth_in_channels\", 1)}, depth_stack_stride={d.get(\"depth_stack_stride\", 4)}, format={d.get(\"format\")}')
" "${TRACKER_CKPT}"
}

run_rollout() {
  if [[ ! -f "${TRACKER_CKPT}" ]]; then
    echo "[ERROR] Missing Depth Tracker checkpoint: ${TRACKER_CKPT}" >&2
    exit 1
  fi
  check_tracker_meta
  echo "================================================================"
  echo "[V3.0 Step B] 3-Frame Depth-Tracker Rollout + Zero-Storage Zarr (GPU ${GPU_ID})"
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
  echo "[V3.0 Step C1] 4-Step Rectified Flow Matching Supervised Prior (GPU ${GPU_ID})"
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
  check_tracker_meta
  local dr_args=()
  if [[ "${ROBOT_SIM2REAL_DR}" == "1" ]]; then
    dr_args+=(--robot_sim2real_dr)
  fi
  if [[ "${CONTACT_HYSTERESIS}" == "1" ]]; then
    dr_args+=(--contact_hysteresis)
  fi
  echo "================================================================"
  echo "[V3.1 Step C2] PASSAGE x HLO-AMP Closed-Loop ReinFlow PPO (GPU ${GPU_ID})"
  echo "  frozen_tracker=${TRACKER_CKPT}"
  echo "  c1_prior=${c1_ckpt} -> ${GEN_C2_DIR}"
  echo "  V3.1 HLO-AMP: 5-phase drop-fallback | envelope-clip | goal-clip=2.2m | hl_rsi=0.30 | async_delay=0..${GEN_ASYNC_DELAY_MAX} | hyst=${CONTACT_HYSTERESIS} | slosh=${INTERNAL_SLOSH_PROB} | push(box=0.50,rob=0.40) | mass=${OBJ_MASS_RANGE}kg | size=+-${DEPTH_BOX_SIZE_RAND}"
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
    --reward_mode hlo_amp_v3 \
    --use_cmd_envelope_clip \
    --cmd_envelope_slack 0.03 \
    --w_action_clip_pen 2.0 \
    --w_hl_ll_mismatch 0.25 \
    --obs_goal_clip_m 2.2 \
    --hl_rsi_prob 0.30 \
    --box_disturb_prob "${BOX_DISTURB_PROB}" \
    --carry_push_prob 0.50 \
    --carry_push_vel 0.30 \
    --robot_push_prob 0.40 \
    --robot_push_vel 0.35 \
    --pickup_timeout_steps 32 \
    --w_leg_corridor_pen 0.25 \
    --gen_async_delay_max "${GEN_ASYNC_DELAY_MAX}" \
    --internal_slosh_prob "${INTERNAL_SLOSH_PROB}" \
    --sigma_min "${SIGMA_MIN}" \
    --sigma_max "${SIGMA_MAX}" \
    --init_sigma "${INIT_SIGMA}" \
    --disturb_curriculum_warmup_frac "${CURRIC_WARMUP_FRAC}" \
    --disturb_curriculum_min_scale "${CURRIC_MIN_SCALE}" \
    --w_torso_backlean_pen "${W_TORSO_BACKLEAN_PEN}" \
    --torso_backlean_limit_deg "${TORSO_BACKLEAN_LIMIT_DEG}" \
    --obj_mass_range "${OBJ_MASS_RANGE}" \
    --obj_com_range "${OBJ_COM_RANGE}" \
    --depth_box_size_rand "${DEPTH_BOX_SIZE_RAND}" \
    "${dr_args[@]}" \
    --headless
}

run_eval() {
  local gen_ckpt="${GEN_C2_DIR}/checkpoints/latest.ckpt"
  echo "================================================================"
  echo "[V3.0 Step D1] 500Hz MuJoCo E2E Depth + 4-Step Flow RTC Eval"
  echo "================================================================"
  local stress_args=()
  if [[ "${ENABLE_V3_STRESS_SUITE}" == "1" ]]; then
    stress_args+=(--enable_v3_stress_suite)
  fi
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
    "${stress_args[@]}" \
    --out_json "${EVAL_JSON}"
}

run_export() {
  local gen_ckpt="${GEN_C2_DIR}/checkpoints/latest.ckpt"
  echo "================================================================"
  echo "[V3.0 Step D2] Exporting Onboard 3-Frame Depth Tracker + 4-Step Flow V3.0 Bundle"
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
