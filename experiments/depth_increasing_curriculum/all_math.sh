#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

ENV_ACTIVATE="${ENV_ACTIVATE:-${CONDA_PREFIX:-$HOME/miniconda3/envs/curriculum}/bin/activate}"
if [[ ! -f "$ENV_ACTIVATE" ]]; then
  echo "ERROR: ENV_ACTIVATE not found: $ENV_ACTIVATE" >&2
  exit 1
fi
source "$ENV_ACTIVATE"

LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/outputs/all_math.log}"
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

TRAIN_GPU_IDS="${TRAIN_GPU_IDS:-4,5,6,7}"
TEST_GPU_IDS="${TEST_GPU_IDS:-1,2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"
STATE_DIR="${STATE_DIR:-$PROJECT_ROOT/outputs/.all_math_state}"
mkdir -p "$STATE_DIR"

MODEL_KEY="${MODEL_KEY:-qwen1.5b}"
TASK_KEY="${TASK_KEY:-math}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
PASSK_DIR="${PASSK_DIR:-$PROJECT_ROOT/outputs/passk_math_compare}"

E2H_MATH_OUTPUT_DIR="${E2H_MATH_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Math_cosine}"
UFT_MATH_OUTPUT_DIR="${UFT_MATH_OUTPUT_DIR:-$PROJECT_ROOT/outputs/qwen1.5b_math_uft_cosine}"
NO_CURR_MATH_OUTPUT_DIR="${NO_CURR_MATH_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Math_balanced}"

COUNTDOWN_NO_CURR_LOG="${COUNTDOWN_NO_CURR_LOG:-$PROJECT_ROOT/outputs/no_curriculum_countdown.log}"
CHECKPOINT_SAVE_STEPS="${CHECKPOINT_SAVE_STEPS:-100}"
EVAL_TP_SIZE="${EVAL_TP_SIZE:-2}"
E2H_VLLM_PORT="${E2H_VLLM_PORT:-29100}"
UFT_VLLM_PORT="${UFT_VLLM_PORT:-29110}"
NO_CURR_VLLM_PORT="${NO_CURR_VLLM_PORT:-29120}"
VLLM_HEALTH_MAX_WAIT_SEC="${VLLM_HEALTH_MAX_WAIT_SEC:-1800}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-true}"

IFS=',' read -r -a TRAIN_GPU_ARR <<<"$TRAIN_GPU_IDS"
if [[ "${#TRAIN_GPU_ARR[@]}" -lt 2 ]]; then
  echo "ERROR: TRAIN_GPU_IDS must include at least 2 GPUs (vLLM + train)." >&2
  exit 1
fi
VLLM_GPU_ID="${VLLM_GPU_ID:-${TRAIN_GPU_ARR[0]}}"
if [[ -z "${TRAIN_WORKER_GPU_IDS:-}" ]]; then
  if [[ "${#TRAIN_GPU_ARR[@]}" -ge 3 ]]; then
    TRAIN_WORKER_GPU_IDS="${TRAIN_GPU_ARR[1]},${TRAIN_GPU_ARR[2]}"
  else
    TRAIN_WORKER_GPU_IDS="${TRAIN_GPU_ARR[1]}"
  fi
fi
IFS=',' read -r -a TRAIN_WORKER_GPU_ARR <<<"$TRAIN_WORKER_GPU_IDS"
TRAIN_NUM_PROCESSES="${TRAIN_NUM_PROCESSES:-${#TRAIN_WORKER_GPU_ARR[@]}}"
TRAIN_PER_DEVICE_BATCH_SIZE="${TRAIN_PER_DEVICE_BATCH_SIZE:-16}"

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "WARNING: WANDB_API_KEY is not set in current shell. Training will continue with tensorboard-only unless scripts inject wandb env."
fi

wait_for_gpus() {
  local ids_csv="$1"
  local min_free="$2"
  local ok=0
  while [[ "$ok" -eq 0 ]]; do
    ok=1
    IFS=',' read -r -a ids <<<"$ids_csv"
    for id in "${ids[@]}"; do
      local free
      free="$(nvidia-smi --id="$id" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
      if [[ -z "$free" || "$free" -lt "$min_free" ]]; then
        ok=0
      fi
    done
    if [[ "$ok" -eq 1 ]]; then
      break
    fi
    echo "[$(date '+%F %T')] Waiting GPUs [$ids_csv] free >= ${min_free}MiB ..."
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits || true
    sleep "$CHECK_INTERVAL_SEC"
  done
}

has_rg() {
  command -v rg >/dev/null 2>&1
}

match_stream() {
  local pattern="$1"
  if has_rg; then
    rg -q "$pattern"
  else
    grep -Eq "$pattern"
  fi
}

match_file() {
  local pattern="$1"
  local file="$2"
  if has_rg; then
    rg -q "$pattern" "$file"
  else
    grep -Eq "$pattern" "$file"
  fi
}

wait_countdown_no_curriculum_done() {
  echo "[$(date '+%F %T')] Waiting running countdown no-curriculum job to finish ..."
  while true; do
    local busy=0
    if screen -ls 2>/dev/null | match_stream '\.no_curriculum_countdown[[:space:]]'; then
      busy=1
    fi
    if pgrep -af 'no_curriculum_screen.sh|no_curriculum_countdown_screen.sh|qwen1.5b_countdown_no_curriculum|TASK_KEY=countdown' >/dev/null 2>&1; then
      busy=1
    fi
    if [[ "$busy" -eq 0 ]]; then
      break
    fi
    sleep "$CHECK_INTERVAL_SEC"
  done
  if [[ -f "$COUNTDOWN_NO_CURR_LOG" ]]; then
    if match_file 'Training finished; stopping vLLM server' "$COUNTDOWN_NO_CURR_LOG"; then
      echo "[$(date '+%F %T')] Detected countdown no-curriculum completion marker."
    else
      echo "[$(date '+%F %T')] Countdown no-curriculum log found but no completion marker yet; continuing as no active process detected."
    fi
  fi
}

latest_checkpoint() {
  local out_dir="$1"
  if [[ ! -d "$out_dir" ]]; then
    return
  fi
  find "$out_dir" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1
}

stage_done() {
  local stage="$1"
  [[ -f "$STATE_DIR/${stage}.done" ]]
}

mark_stage_done() {
  local stage="$1"
  touch "$STATE_DIR/${stage}.done"
}

echo "[$(date '+%F %T')] all_math pipeline started."
echo "TRAIN_GPU_IDS=$TRAIN_GPU_IDS TEST_GPU_IDS=$TEST_GPU_IDS MIN_FREE_MIB=$MIN_FREE_MIB"
echo "STATE_DIR=$STATE_DIR"
echo "VLLM_GPU_ID=$VLLM_GPU_ID TRAIN_WORKER_GPU_IDS=$TRAIN_WORKER_GPU_IDS TRAIN_NUM_PROCESSES=$TRAIN_NUM_PROCESSES"
echo "VLLM_PORTS: E2H=$E2H_VLLM_PORT UFT=$UFT_VLLM_PORT NO_CURR=$NO_CURR_VLLM_PORT"
echo "VLLM_HEALTH_MAX_WAIT_SEC=$VLLM_HEALTH_MAX_WAIT_SEC VLLM_ENFORCE_EAGER=$VLLM_ENFORCE_EAGER"

wait_countdown_no_curriculum_done
wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"

if stage_done "01_e2h_math"; then
  echo "[$(date '+%F %T')] Stage 1/6 already done; skipping."
else
  E2H_CKPT="$(latest_checkpoint "$E2H_MATH_OUTPUT_DIR" || true)"
  E2H_EXTRA_OVERRIDES="algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2"
  if [[ -n "${E2H_CKPT:-}" ]]; then
    E2H_EXTRA_OVERRIDES="${E2H_EXTRA_OVERRIDES} +algorithm.args.resume_from_checkpoint=${E2H_CKPT}"
    echo "[$(date '+%F %T')] Resuming E2H from checkpoint: $E2H_CKPT"
  fi
  echo "[$(date '+%F %T')] Stage 1/6: Train E2H on Math"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  OUTPUT_DIR="$E2H_MATH_OUTPUT_DIR" \
  CURRICULUM_SCHEDULE=cosine \
  RUN_NAME=qwen1.5b_math_e2h_cosine \
  WANDB_GROUP_NAME=qwen1.5b_math_curriculum_compare \
  VLLM_GPU_ID="$VLLM_GPU_ID" \
  VLLM_PORT="$E2H_VLLM_PORT" \
  VLLM_HEALTH_MAX_WAIT_SEC="$VLLM_HEALTH_MAX_WAIT_SEC" \
  VLLM_ENFORCE_EAGER="$VLLM_ENFORCE_EAGER" \
  TRAIN_GPU_IDS_STR="$TRAIN_WORKER_GPU_IDS" \
  TRAIN_NUM_PROCESSES="$TRAIN_NUM_PROCESSES" \
  TRAIN_PER_DEVICE_BATCH_SIZE="$TRAIN_PER_DEVICE_BATCH_SIZE" \
  EVAL_TP_SIZE="$EVAL_TP_SIZE" \
  EXTRA_TRAIN_OVERRIDES="$E2H_EXTRA_OVERRIDES" \
  LOG_FILE="$PROJECT_ROOT/outputs/e2h_math.log" \
  bash "$PROJECT_ROOT/e2h_screen.sh"
  mark_stage_done "01_e2h_math"
fi

wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"

if stage_done "02_uft_math"; then
  echo "[$(date '+%F %T')] Stage 2/6 already done; skipping."
else
  UFT_CKPT="$(latest_checkpoint "$UFT_MATH_OUTPUT_DIR" || true)"
  UFT_EXTRA_OVERRIDES="algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2"
  if [[ -n "${UFT_CKPT:-}" ]]; then
    UFT_EXTRA_OVERRIDES="${UFT_EXTRA_OVERRIDES} +algorithm.args.resume_from_checkpoint=${UFT_CKPT}"
    echo "[$(date '+%F %T')] Resuming UFT from checkpoint: $UFT_CKPT"
  fi
  echo "[$(date '+%F %T')] Stage 2/6: Train UFT on Math (hint-decreasing, cosine)"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  CURRICULUM_SCHEDULE=cosine \
  RUN_NAME=qwen1.5b_math_uft_cosine \
  OUTPUT_DIR="$UFT_MATH_OUTPUT_DIR" \
  UFT_LOWER_PROB=0.05 \
  UFT_UPPER_PROB=0.95 \
  UFT_NUM_SLICES=5 \
  UFT_SFT_LOSS_COEF=0.001 \
  UFT_ENTROPY_COEFF=0.0 \
  WANDB_GROUP_NAME=qwen1.5b_math_curriculum_compare \
  VLLM_GPU_ID="$VLLM_GPU_ID" \
  VLLM_PORT="$UFT_VLLM_PORT" \
  VLLM_HEALTH_MAX_WAIT_SEC="$VLLM_HEALTH_MAX_WAIT_SEC" \
  VLLM_ENFORCE_EAGER="$VLLM_ENFORCE_EAGER" \
  TRAIN_GPU_IDS_STR="$TRAIN_WORKER_GPU_IDS" \
  TRAIN_NUM_PROCESSES="$TRAIN_NUM_PROCESSES" \
  TRAIN_PER_DEVICE_BATCH_SIZE="$TRAIN_PER_DEVICE_BATCH_SIZE" \
  EVAL_TP_SIZE="$EVAL_TP_SIZE" \
  EXTRA_TRAIN_OVERRIDES="$UFT_EXTRA_OVERRIDES" \
  LOG_FILE="$PROJECT_ROOT/outputs/uft_math.log" \
  bash "$PROJECT_ROOT/uft_screen.sh"
  mark_stage_done "02_uft_math"
fi

wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"

if stage_done "03_no_curr_math"; then
  echo "[$(date '+%F %T')] Stage 3/6 already done; skipping."
else
  NO_CURR_CKPT="$(latest_checkpoint "$NO_CURR_MATH_OUTPUT_DIR" || true)"
  NO_CURR_EXTRA_OVERRIDES="algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2"
  if [[ -n "${NO_CURR_CKPT:-}" ]]; then
    NO_CURR_EXTRA_OVERRIDES="${NO_CURR_EXTRA_OVERRIDES} +algorithm.args.resume_from_checkpoint=${NO_CURR_CKPT}"
    echo "[$(date '+%F %T')] Resuming No-Curriculum from checkpoint: $NO_CURR_CKPT"
  fi
  echo "[$(date '+%F %T')] Stage 3/6: Train No-Curriculum baseline on Math"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  OUTPUT_DIR="$NO_CURR_MATH_OUTPUT_DIR" \
  CURRICULUM_SCHEDULE=balanced \
  RUN_NAME=qwen1.5b_math_no_curriculum \
  WANDB_GROUP_NAME=qwen1.5b_math_curriculum_compare \
  VLLM_GPU_ID="$VLLM_GPU_ID" \
  VLLM_PORT="$NO_CURR_VLLM_PORT" \
  VLLM_HEALTH_MAX_WAIT_SEC="$VLLM_HEALTH_MAX_WAIT_SEC" \
  VLLM_ENFORCE_EAGER="$VLLM_ENFORCE_EAGER" \
  TRAIN_GPU_IDS_STR="$TRAIN_WORKER_GPU_IDS" \
  TRAIN_NUM_PROCESSES="$TRAIN_NUM_PROCESSES" \
  TRAIN_PER_DEVICE_BATCH_SIZE="$TRAIN_PER_DEVICE_BATCH_SIZE" \
  EVAL_TP_SIZE="$EVAL_TP_SIZE" \
  EXTRA_TRAIN_OVERRIDES="$NO_CURR_EXTRA_OVERRIDES" \
  LOG_FILE="$PROJECT_ROOT/outputs/no_curriculum_math.log" \
  bash "$PROJECT_ROOT/e2h_screen.sh"
  mark_stage_done "03_no_curr_math"
fi

if stage_done "04_eval_base_e2h_uft"; then
  echo "[$(date '+%F %T')] Stage 4/6 and 5/6 already done; skipping."
else
  echo "[$(date '+%F %T')] Stage 4/6: Wait eval GPUs [$TEST_GPU_IDS]"
  wait_for_gpus "$TEST_GPU_IDS" "$MIN_FREE_MIB"
  mkdir -p "$PASSK_DIR"
  echo "[$(date '+%F %T')] Stage 5/6: Evaluate Base + E2H + UFT pass@K on Math"
  CUDA_VISIBLE_DEVICES="$TEST_GPU_IDS" \
  python "$PROJECT_ROOT/scripts/eval_and_plot_passk.py" \
    --task math \
    --base_model_path "$BASE_MODEL_PATH" \
    --e2h_adapter_path "$E2H_MATH_OUTPUT_DIR" \
    --uft_adapter_path "$UFT_MATH_OUTPUT_DIR" \
    --output_dir "$PASSK_DIR" \
    --output_prefix passk_math_e2h_vs_uft_vs_base \
    --title "Math pass@K Comparison" \
    --ks 1 2 4 8 16 32 64 128 256 \
    --max_k 256 \
    --tensor_parallel_size 2 \
    --test_size 1024 \
    --test_levels 0 1 2 3 4 \
    --gpu_memory_utilization 0.82 \
    --max_num_seqs 128 \
    --max_num_batched_tokens 8192 \
    --max_completion_tokens 256
  mark_stage_done "04_eval_base_e2h_uft"
fi

if stage_done "05_eval_add_no_curr"; then
  echo "[$(date '+%F %T')] Stage 6/6 already done; skipping."
else
  echo "[$(date '+%F %T')] Stage 6/6: Evaluate No-Curriculum and merge into 4-curve figure"
  CUDA_VISIBLE_DEVICES="$TEST_GPU_IDS" \
  python "$PROJECT_ROOT/scripts/eval_add_curve_passk.py" \
    --task math \
    --base_model_path "$BASE_MODEL_PATH" \
    --existing_json "$PASSK_DIR/passk_math_e2h_vs_uft_vs_base.json" \
    --output_dir "$PASSK_DIR" \
    --new_curve_label "No-Curriculum" \
    --new_adapter_path "$NO_CURR_MATH_OUTPUT_DIR" \
    --ks 1 2 4 8 16 32 64 128 256 \
    --max_k 256 \
    --tensor_parallel_size 2 \
    --test_size 1024 \
    --test_levels 0 1 2 3 4 \
    --seed 42 \
    --gpu_memory_utilization 0.82 \
    --max_num_seqs 128 \
    --max_num_batched_tokens 8192 \
    --max_completion_tokens 256
  mark_stage_done "05_eval_add_no_curr"
fi

echo "[$(date '+%F %T')] all_math pipeline finished successfully."
echo "Final files:"
echo "  $PASSK_DIR/passk_math_e2h_vs_uft_vs_base.json"
echo "  $PASSK_DIR/passk_math_e2h_vs_uft_vs_base.csv"
echo "  $PASSK_DIR/passk_math_e2h_vs_uft_vs_base.png"
echo "  $PASSK_DIR/passk_math_4curves.json"
echo "  $PASSK_DIR/passk_math_4curves.csv"
echo "  $PASSK_DIR/passk_math_4curves.png"
