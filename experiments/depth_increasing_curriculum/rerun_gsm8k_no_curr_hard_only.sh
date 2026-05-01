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

LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/outputs/rerun_gsm8k_no_curr_hard_only.log}"
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

TRAIN_GPU_IDS="${TRAIN_GPU_IDS:-1,2,3}"
TEST_GPU_IDS="${TEST_GPU_IDS:-1,2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-30}"
REQUIRE_EMPTY_GPU_PROCS="${REQUIRE_EMPTY_GPU_PROCS:-true}"
VLLM_PORT="${VLLM_PORT:-18212}"
CHECKPOINT_SAVE_STEPS="${CHECKPOINT_SAVE_STEPS:-100}"

MODEL_KEY="${MODEL_KEY:-qwen1.5b}"
TASK_KEY="${TASK_KEY:-gsm8k}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
PASSK_DIR="${PASSK_DIR:-$PROJECT_ROOT/outputs/passk_gsm8k_compare}"
STATE_DIR="${STATE_DIR:-$PROJECT_ROOT/outputs/.gsm8k_no_curr_hard_only_state}"
NO_CURR_OUTPUT_DIR="${NO_CURR_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Gsm8K_hard_only_rerun}"
NO_CURR_RUN_NAME="${NO_CURR_RUN_NAME:-qwen1.5b_gsm8k_no_curriculum_hard_only_rerun}"
WANDB_GROUP_NAME="${WANDB_GROUP_NAME:-qwen1.5b_gsm8k_curriculum_compare}"

E2H_OUTPUT_DIR="${E2H_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Gsm8K_cosine}"
UFT_OUTPUT_DIR="${UFT_OUTPUT_DIR:-$PROJECT_ROOT/outputs/qwen1.5b_gsm8k_uft_cosine}"

PASSK_TP_SIZE="${PASSK_TP_SIZE:-2}"
PASSK_TEST_SIZE="${PASSK_TEST_SIZE:-1319}"
PASSK_GPU_MEM_UTIL="${PASSK_GPU_MEM_UTIL:-0.75}"
PASSK_MAX_NUM_SEQS="${PASSK_MAX_NUM_SEQS:-64}"
PASSK_MAX_BATCHED_TOKENS="${PASSK_MAX_BATCHED_TOKENS:-4096}"
PASSK_MAX_COMPLETION_TOKENS="${PASSK_MAX_COMPLETION_TOKENS:-256}"

mkdir -p "$PASSK_DIR" "$STATE_DIR"

stage_done() {
  [[ -f "$STATE_DIR/$1.done" ]]
}

mark_stage_done() {
  date '+%F %T' > "$STATE_DIR/$1.done"
}

latest_checkpoint() {
  local out_dir="$1"
  if [[ ! -d "$out_dir" ]]; then
    return
  fi
  find "$out_dir" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1
}

cleanup_gsm8k_processes() {
  echo "[$(date '+%F %T')] Cleaning stale GSM8K/vLLM processes ..."
  pkill -u "$USER" -f "$PROJECT_ROOT/e2h_screen.sh.*gsm8k" 2>/dev/null || true
  pkill -u "$USER" -f "$PROJECT_ROOT/main.py.*task=gsm8k" 2>/dev/null || true
  pkill -u "$USER" -f 'scripts/eval_and_plot_passk.py.*gsm8k' 2>/dev/null || true
  pkill -u "$USER" -f 'scripts/eval_add_curve_passk.py.*gsm8k' 2>/dev/null || true
  if command -v lsof >/dev/null 2>&1; then
    while IFS= read -r pid; do
      [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    done < <(lsof -ti TCP:"$VLLM_PORT" 2>/dev/null || true)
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
    sleep "$CHECK_INTERVAL_SEC"
  done
}

echo "[$(date '+%F %T')] GSM8K hard-only no-curriculum rerun started."
echo "TRAIN_GPU_IDS=$TRAIN_GPU_IDS TEST_GPU_IDS=$TEST_GPU_IDS"
echo "PASSK_DIR=$PASSK_DIR"
echo "STATE_DIR=$STATE_DIR"

HARD_TRAIN_SIZE="$(
  python - <<'PY'
from datasets import load_dataset
ds = load_dataset("divelab/gsm8k")["train"]
print(sum(1 for level in ds["level"] if int(level) == 3))
PY
)"
if [[ -z "$HARD_TRAIN_SIZE" || "$HARD_TRAIN_SIZE" -le 0 ]]; then
  echo "ERROR: failed to compute HARD_TRAIN_SIZE" >&2
  exit 1
fi
echo "[$(date '+%F %T')] HARD_TRAIN_SIZE=$HARD_TRAIN_SIZE"

if ! stage_done "01_train_no_curr_hard"; then
  cleanup_gsm8k_processes
  wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
  NO_CURR_OVERRIDES="task.args.train_levels=[3] task.args.train_size=${HARD_TRAIN_SIZE} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2"
  NO_CURR_CKPT="$(latest_checkpoint "$NO_CURR_OUTPUT_DIR" || true)"
  if [[ -n "${NO_CURR_CKPT:-}" ]]; then
    NO_CURR_OVERRIDES="${NO_CURR_OVERRIDES} +algorithm.args.resume_from_checkpoint=${NO_CURR_CKPT}"
    echo "[$(date '+%F %T')] Resuming no-curr hard-only from $NO_CURR_CKPT"
  fi
  echo "[$(date '+%F %T')] Stage 1/2: Train fresh No-Curriculum (Hard-only) on GSM8K"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  CURRICULUM_SCHEDULE=balanced \
  VLLM_PORT="$VLLM_PORT" \
  RUN_NAME="$NO_CURR_RUN_NAME" \
  WANDB_GROUP_NAME="$WANDB_GROUP_NAME" \
  OUTPUT_DIR="$NO_CURR_OUTPUT_DIR" \
  RUN_FINAL_TEST=false \
  EXTRA_TRAIN_OVERRIDES="$NO_CURR_OVERRIDES" \
  EXTRA_TEST_OVERRIDES="task.args.test_levels=[3]" \
  LOG_FILE="$PROJECT_ROOT/outputs/no_curriculum_gsm8k_hard_only_rerun.log" \
  bash "$PROJECT_ROOT/e2h_screen.sh"
  cleanup_gsm8k_processes
  mark_stage_done "01_train_no_curr_hard"
else
  echo "[$(date '+%F %T')] Stage 1/2 already done; skipping."
fi

if ! stage_done "02_eval_hard_four_curves"; then
  cleanup_gsm8k_processes
  wait_for_gpus "$TEST_GPU_IDS" "$MIN_FREE_MIB"
  echo "[$(date '+%F %T')] Stage 2/2: Evaluate Base + E2H + UFT + hard-only No-Curriculum on GSM8K Hard"
  CUDA_VISIBLE_DEVICES="$TEST_GPU_IDS" \
  python "$PROJECT_ROOT/scripts/eval_and_plot_passk.py" \
    --task gsm8k \
    --base_model_path "$BASE_MODEL_PATH" \
    --e2h_adapter_path "$E2H_OUTPUT_DIR" \
    --uft_adapter_path "$UFT_OUTPUT_DIR" \
    --no_curr_adapter_path "$NO_CURR_OUTPUT_DIR" \
    --output_dir "$PASSK_DIR" \
    --output_prefix passk_gsm8k_hard_4curves \
    --title "Hard (0.7-1.0) Gsm8k pass@K Comparison" \
    --no_curr_curve_label "No-Curriculum (Hard-only)" \
    --ks 1 2 4 8 16 32 64 128 256 \
    --max_k 256 \
    --tensor_parallel_size "$PASSK_TP_SIZE" \
    --test_size "$PASSK_TEST_SIZE" \
    --test_levels 3 \
    --seed 42 \
    --gpu_memory_utilization "$PASSK_GPU_MEM_UTIL" \
    --max_num_seqs "$PASSK_MAX_NUM_SEQS" \
    --max_num_batched_tokens "$PASSK_MAX_BATCHED_TOKENS" \
    --max_completion_tokens "$PASSK_MAX_COMPLETION_TOKENS"
  cleanup_gsm8k_processes
  mark_stage_done "02_eval_hard_four_curves"
else
  echo "[$(date '+%F %T')] Stage 2/2 already done; skipping."
fi

date '+%F %T' > "$STATE_DIR/03_eval_hard_four_curves.done"

echo "[$(date '+%F %T')] Done."
echo "Outputs:"
echo "  $NO_CURR_OUTPUT_DIR"
echo "  $PASSK_DIR/passk_gsm8k_hard_4curves.json"
echo "  $PASSK_DIR/passk_gsm8k_hard_4curves.csv"
echo "  $PASSK_DIR/passk_gsm8k_hard_4curves.png"
