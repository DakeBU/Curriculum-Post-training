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

LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/outputs/all_gsm8k.log}"
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

TRAIN_GPU_IDS="${TRAIN_GPU_IDS:-1,2,3}"
TEST_GPU_IDS="${TEST_GPU_IDS:-1,2,3}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"
CHECKPOINT_SAVE_STEPS="${CHECKPOINT_SAVE_STEPS:-100}"
REQUIRE_EMPTY_GPU_PROCS="${REQUIRE_EMPTY_GPU_PROCS:-true}"
E2H_VLLM_PORT="${E2H_VLLM_PORT:-18200}"
UFT_VLLM_PORT="${UFT_VLLM_PORT:-18201}"
NO_CURR_VLLM_PORT="${NO_CURR_VLLM_PORT:-18202}"

MODEL_KEY="${MODEL_KEY:-qwen1.5b}"
TASK_KEY="${TASK_KEY:-gsm8k}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
PASSK_DIR="${PASSK_DIR:-$PROJECT_ROOT/outputs/passk_gsm8k_compare}"

E2H_GSM8K_OUTPUT_DIR="${E2H_GSM8K_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Gsm8K_cosine}"
UFT_GSM8K_OUTPUT_DIR="${UFT_GSM8K_OUTPUT_DIR:-$PROJECT_ROOT/outputs/qwen1.5b_gsm8k_uft_cosine}"
NO_CURR_GSM8K_OUTPUT_DIR="${NO_CURR_GSM8K_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Gsm8K_balanced}"

WANDB_GROUP_NAME="${WANDB_GROUP_NAME:-qwen1.5b_gsm8k_curriculum_compare}"
STATE_DIR="${STATE_DIR:-$PROJECT_ROOT/outputs/.all_gsm8k_state}"

PASSK_TP_SIZE="${PASSK_TP_SIZE:-2}"
PASSK_TEST_SIZE="${PASSK_TEST_SIZE:-1319}"
PASSK_GPU_MEM_UTIL="${PASSK_GPU_MEM_UTIL:-0.75}"
PASSK_MAX_NUM_SEQS="${PASSK_MAX_NUM_SEQS:-64}"
PASSK_MAX_BATCHED_TOKENS="${PASSK_MAX_BATCHED_TOKENS:-4096}"
PASSK_MAX_COMPLETION_TOKENS="${PASSK_MAX_COMPLETION_TOKENS:-256}"
UFT_BASE_SAMPLER_SCHEDULE="${UFT_BASE_SAMPLER_SCHEDULE:-natural}"

# GSM8K level mapping in this benchmark:
# 0: Trivial (0.0-0.3), 1: Easy (0.3-0.5), 2: Medium (0.5-0.7), 3: Hard (0.7-1.0)
ALL_LEVELS="[0,1,2,3]"
HARD_ONLY_LEVELS="[3]"

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "WARNING: WANDB_API_KEY is not set in current shell. Training may log tensorboard-only."
fi

mkdir -p "$PASSK_DIR" "$STATE_DIR"

latest_checkpoint() {
  local out_dir="$1"
  if [[ ! -d "$out_dir" ]]; then
    return
  fi
  find "$out_dir" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1
}

stage_done() {
  local stage_name="$1"
  [[ -f "$STATE_DIR/${stage_name}.done" ]]
}

mark_stage_done() {
  local stage_name="$1"
  date '+%F %T' > "$STATE_DIR/${stage_name}.done"
}

cleanup_gsm8k_processes() {
  echo "[$(date '+%F %T')] Cleaning stale GSM8K/vLLM processes ..."
  pkill -u "$USER" -f "$PROJECT_ROOT/e2h_screen.sh.*gsm8k" 2>/dev/null || true
  pkill -u "$USER" -f "$PROJECT_ROOT/uft_screen.sh.*gsm8k" 2>/dev/null || true
  pkill -u "$USER" -f "$PROJECT_ROOT/main.py.*task=gsm8k" 2>/dev/null || true
  pkill -u "$USER" -f 'scripts/eval_and_plot_passk.py.*gsm8k' 2>/dev/null || true
  pkill -u "$USER" -f 'scripts/eval_add_curve_passk.py.*gsm8k' 2>/dev/null || true
  if command -v lsof >/dev/null 2>&1; then
    for port in "$E2H_VLLM_PORT" "$UFT_VLLM_PORT" "$NO_CURR_VLLM_PORT"; do
      while IFS= read -r pid; do
        [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
      done < <(lsof -ti TCP:"$port" 2>/dev/null || true)
    done
  fi
  sleep 3
}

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
      if [[ "$REQUIRE_EMPTY_GPU_PROCS" == "true" ]]; then
        local pids
        pids="$(nvidia-smi --id="$id" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' || true)"
        if [[ -n "$pids" ]]; then
          ok=0
        fi
      fi
    done
    if [[ "$ok" -eq 1 ]]; then
      break
    fi
    echo "[$(date '+%F %T')] Waiting GPUs [$ids_csv] free >= ${min_free}MiB ..."
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits || true
    if [[ "$REQUIRE_EMPTY_GPU_PROCS" == "true" ]]; then
      nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader 2>/dev/null || true
    fi
    sleep "$CHECK_INTERVAL_SEC"
  done
}

run_split_eval() {
  local split_tag="$1"
  local split_title="$2"
  local split_levels="$3"

  local prefix_four="passk_gsm8k_${split_tag}_4curves"

  wait_for_gpus "$TEST_GPU_IDS" "$MIN_FREE_MIB"
  CUDA_VISIBLE_DEVICES="$TEST_GPU_IDS" \
  python "$PROJECT_ROOT/scripts/eval_and_plot_passk.py" \
    --task gsm8k \
    --base_model_path "$BASE_MODEL_PATH" \
    --e2h_adapter_path "$E2H_GSM8K_OUTPUT_DIR" \
    --uft_adapter_path "$UFT_GSM8K_OUTPUT_DIR" \
    --no_curr_adapter_path "$NO_CURR_GSM8K_OUTPUT_DIR" \
    --output_dir "$PASSK_DIR" \
    --output_prefix "$prefix_four" \
    --title "$split_title" \
    --ks 1 2 4 8 16 32 64 128 256 \
    --max_k 256 \
    --tensor_parallel_size "$PASSK_TP_SIZE" \
    --test_size "$PASSK_TEST_SIZE" \
    --test_levels $split_levels \
    --seed 42 \
    --gpu_memory_utilization "$PASSK_GPU_MEM_UTIL" \
    --max_num_seqs "$PASSK_MAX_NUM_SEQS" \
    --max_num_batched_tokens "$PASSK_MAX_BATCHED_TOKENS" \
    --max_completion_tokens "$PASSK_MAX_COMPLETION_TOKENS"
}

echo "[$(date '+%F %T')] all_gsm8k pipeline started."
echo "TRAIN_GPU_IDS=$TRAIN_GPU_IDS TEST_GPU_IDS=$TEST_GPU_IDS MIN_FREE_MIB=$MIN_FREE_MIB"
echo "PASSK_DIR=$PASSK_DIR"
echo "VLLM_PORTS: E2H=$E2H_VLLM_PORT UFT=$UFT_VLLM_PORT NO_CURR=$NO_CURR_VLLM_PORT"
echo "STATE_DIR=$STATE_DIR"
echo "UFT_BASE_SAMPLER_SCHEDULE=$UFT_BASE_SAMPLER_SCHEDULE"

echo "[$(date '+%F %T')] Computing GSM8K hard-train sample count (level=3)..."
HARD_TRAIN_SIZE="$(
  python - <<'PY'
from datasets import load_dataset

ds = load_dataset("divelab/gsm8k")["train"]
count = sum(1 for level in ds["level"] if int(level) == 3)
print(count)
PY
)"
if [[ -z "$HARD_TRAIN_SIZE" || "$HARD_TRAIN_SIZE" -le 0 ]]; then
  echo "ERROR: failed to compute HARD_TRAIN_SIZE from divelab/gsm8k." >&2
  exit 1
fi
echo "[$(date '+%F %T')] HARD_TRAIN_SIZE=$HARD_TRAIN_SIZE (used for all three algorithms to enforce equal training data size)."

COMMON_TEST_OVERRIDES="task.args.test_levels=${ALL_LEVELS}"
E2H_TRAIN_OVERRIDES="task.args.train_levels=${ALL_LEVELS} task.args.train_size=${HARD_TRAIN_SIZE}"
UFT_TRAIN_OVERRIDES="task.args.train_levels=${ALL_LEVELS} task.args.train_size=${HARD_TRAIN_SIZE}"
NO_CURR_TRAIN_OVERRIDES="task.args.train_levels=${HARD_ONLY_LEVELS} task.args.train_size=${HARD_TRAIN_SIZE}"

E2H_CKPT="$(latest_checkpoint "$E2H_GSM8K_OUTPUT_DIR" || true)"
if [[ -n "${E2H_CKPT:-}" ]]; then
  E2H_TRAIN_OVERRIDES="${E2H_TRAIN_OVERRIDES} +algorithm.args.resume_from_checkpoint=${E2H_CKPT}"
fi
E2H_TRAIN_OVERRIDES="${E2H_TRAIN_OVERRIDES} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2"

UFT_CKPT="$(latest_checkpoint "$UFT_GSM8K_OUTPUT_DIR" || true)"
if [[ -n "${UFT_CKPT:-}" ]]; then
  UFT_TRAIN_OVERRIDES="${UFT_TRAIN_OVERRIDES} +algorithm.args.resume_from_checkpoint=${UFT_CKPT}"
fi
UFT_TRAIN_OVERRIDES="${UFT_TRAIN_OVERRIDES} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2"

NO_CURR_CKPT="$(latest_checkpoint "$NO_CURR_GSM8K_OUTPUT_DIR" || true)"
if [[ -n "${NO_CURR_CKPT:-}" ]]; then
  NO_CURR_TRAIN_OVERRIDES="${NO_CURR_TRAIN_OVERRIDES} +algorithm.args.resume_from_checkpoint=${NO_CURR_CKPT}"
fi
NO_CURR_TRAIN_OVERRIDES="${NO_CURR_TRAIN_OVERRIDES} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2"

if ! stage_done "01_train_e2h"; then
  cleanup_gsm8k_processes
  wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
  echo "[$(date '+%F %T')] Stage 1/8: Train E2H on GSM8K (cosine depth-increasing, capped data size)"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  CURRICULUM_SCHEDULE=cosine \
  VLLM_PORT="$E2H_VLLM_PORT" \
  RUN_NAME=qwen1.5b_gsm8k_e2h_cosine \
  WANDB_GROUP_NAME="$WANDB_GROUP_NAME" \
  OUTPUT_DIR="$E2H_GSM8K_OUTPUT_DIR" \
  EXTRA_TRAIN_OVERRIDES="$E2H_TRAIN_OVERRIDES" \
  EXTRA_TEST_OVERRIDES="$COMMON_TEST_OVERRIDES" \
  LOG_FILE="$PROJECT_ROOT/outputs/e2h_gsm8k.log" \
  bash "$PROJECT_ROOT/e2h_screen.sh"
  cleanup_gsm8k_processes
  mark_stage_done "01_train_e2h"
else
  echo "[$(date '+%F %T')] Stage 1/8 already done; skipping."
fi

if ! stage_done "02_train_uft"; then
  cleanup_gsm8k_processes
  wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
  echo "[$(date '+%F %T')] Stage 2/8: Train UFT on GSM8K (hint-decreasing cosine, same data size)"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  CURRICULUM_SCHEDULE=cosine \
  UFT_BASE_SAMPLER_SCHEDULE="$UFT_BASE_SAMPLER_SCHEDULE" \
  VLLM_PORT="$UFT_VLLM_PORT" \
  RUN_NAME=qwen1.5b_gsm8k_uft_cosine \
  OUTPUT_DIR="$UFT_GSM8K_OUTPUT_DIR" \
  UFT_LOWER_PROB=0.05 \
  UFT_UPPER_PROB=0.95 \
  UFT_NUM_SLICES=5 \
  UFT_SFT_LOSS_COEF=0.001 \
  UFT_ENTROPY_COEFF=0.0 \
  WANDB_GROUP_NAME="$WANDB_GROUP_NAME" \
  EXTRA_TRAIN_OVERRIDES="$UFT_TRAIN_OVERRIDES" \
  EXTRA_TEST_OVERRIDES="$COMMON_TEST_OVERRIDES" \
  LOG_FILE="$PROJECT_ROOT/outputs/uft_gsm8k.log" \
  bash "$PROJECT_ROOT/uft_screen.sh"
  cleanup_gsm8k_processes
  mark_stage_done "02_train_uft"
else
  echo "[$(date '+%F %T')] Stage 2/8 already done; skipping."
fi

if ! stage_done "03_train_no_curr"; then
  cleanup_gsm8k_processes
  wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
  echo "[$(date '+%F %T')] Stage 3/8: Train No-Curriculum on GSM8K Hard-only (0.7-1.0)"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  CURRICULUM_SCHEDULE=balanced \
  VLLM_PORT="$NO_CURR_VLLM_PORT" \
  RUN_NAME=qwen1.5b_gsm8k_no_curriculum_hard_only \
  WANDB_GROUP_NAME="$WANDB_GROUP_NAME" \
  OUTPUT_DIR="$NO_CURR_GSM8K_OUTPUT_DIR" \
  EXTRA_TRAIN_OVERRIDES="$NO_CURR_TRAIN_OVERRIDES" \
  EXTRA_TEST_OVERRIDES="$COMMON_TEST_OVERRIDES" \
  LOG_FILE="$PROJECT_ROOT/outputs/no_curriculum_gsm8k.log" \
  bash "$PROJECT_ROOT/e2h_screen.sh"
  cleanup_gsm8k_processes
  mark_stage_done "03_train_no_curr"
else
  echo "[$(date '+%F %T')] Stage 3/8 already done; skipping."
fi

if ! stage_done "04_eval_overall"; then
  cleanup_gsm8k_processes
  echo "[$(date '+%F %T')] Stage 4/8: Evaluate overall Gsm8k pass@K (4 curves)"
  run_split_eval "overall" "Gsm8k pass@K Comparison" "0 1 2 3"
  cleanup_gsm8k_processes
  mark_stage_done "04_eval_overall"
else
  echo "[$(date '+%F %T')] Stage 4/8 already done; skipping."
fi

if ! stage_done "05_eval_trivial"; then
  cleanup_gsm8k_processes
  echo "[$(date '+%F %T')] Stage 5/8: Evaluate Trivial split pass@K"
  run_split_eval "trivial_0_0.3" "Trivial (0.0-0.3) Gsm8k pass@K Comparison" "0"
  cleanup_gsm8k_processes
  mark_stage_done "05_eval_trivial"
else
  echo "[$(date '+%F %T')] Stage 5/8 already done; skipping."
fi

if ! stage_done "06_eval_easy"; then
  cleanup_gsm8k_processes
  echo "[$(date '+%F %T')] Stage 6/8: Evaluate Easy split pass@K"
  run_split_eval "easy_0.3_0.5" "Easy (0.3-0.5) Gsm8k pass@K Comparison" "1"
  cleanup_gsm8k_processes
  mark_stage_done "06_eval_easy"
else
  echo "[$(date '+%F %T')] Stage 6/8 already done; skipping."
fi

if ! stage_done "07_eval_medium"; then
  cleanup_gsm8k_processes
  echo "[$(date '+%F %T')] Stage 7/8: Evaluate Medium split pass@K"
  run_split_eval "medium_0.5_0.7" "Medium (0.5-0.7) Gsm8k pass@K Comparison" "2"
  cleanup_gsm8k_processes
  mark_stage_done "07_eval_medium"
else
  echo "[$(date '+%F %T')] Stage 7/8 already done; skipping."
fi

if ! stage_done "08_eval_hard"; then
  cleanup_gsm8k_processes
  echo "[$(date '+%F %T')] Stage 8/8: Evaluate Hard split pass@K"
  run_split_eval "hard_0.7_1.0" "Hard (0.7-1.0) Gsm8k pass@K Comparison" "3"
  cleanup_gsm8k_processes
  mark_stage_done "08_eval_hard"
else
  echo "[$(date '+%F %T')] Stage 8/8 already done; skipping."
fi

echo "[$(date '+%F %T')] all_gsm8k pipeline finished successfully."
echo "Key outputs:"
echo "  $PASSK_DIR/passk_gsm8k_overall_4curves.png"
echo "  $PASSK_DIR/passk_gsm8k_trivial_0_0.3_4curves.png"
echo "  $PASSK_DIR/passk_gsm8k_easy_0.3_0.5_4curves.png"
echo "  $PASSK_DIR/passk_gsm8k_medium_0.5_0.7_4curves.png"
echo "  $PASSK_DIR/passk_gsm8k_hard_0.7_1.0_4curves.png"
