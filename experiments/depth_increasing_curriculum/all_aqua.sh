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

LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/outputs/all_aqua.log}"
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

TRAIN_GPU_IDS="${TRAIN_GPU_IDS:-1,2,6}"
TEST_GPU_IDS="${TEST_GPU_IDS:-1,2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"
CHECKPOINT_SAVE_STEPS="${CHECKPOINT_SAVE_STEPS:-100}"
REQUIRE_EMPTY_GPU_PROCS="${REQUIRE_EMPTY_GPU_PROCS:-true}"
E2H_VLLM_PORT="${E2H_VLLM_PORT:-18300}"
UFT_VLLM_PORT="${UFT_VLLM_PORT:-18301}"
NO_CURR_VLLM_PORT="${NO_CURR_VLLM_PORT:-18302}"

MODEL_KEY="${MODEL_KEY:-qwen1.5b}"
TASK_KEY="${TASK_KEY:-aqua}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
PASSK_DIR="${PASSK_DIR:-$PROJECT_ROOT/outputs/passk_aqua_compare}"

E2H_AQUA_OUTPUT_DIR="${E2H_AQUA_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Aqua_cosine}"
UFT_AQUA_OUTPUT_DIR="${UFT_AQUA_OUTPUT_DIR:-$PROJECT_ROOT/outputs/qwen1.5b_aqua_uft_cosine}"
NO_CURR_AQUA_OUTPUT_DIR="${NO_CURR_AQUA_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Aqua_balanced}"

WANDB_GROUP_NAME="${WANDB_GROUP_NAME:-qwen1.5b_aqua_curriculum_compare}"
STATE_DIR="${STATE_DIR:-$PROJECT_ROOT/outputs/.all_aqua_state}"

PASSK_TP_SIZE="${PASSK_TP_SIZE:-2}"
PASSK_TEST_SIZE="${PASSK_TEST_SIZE:-254}"
PASSK_GPU_MEM_UTIL="${PASSK_GPU_MEM_UTIL:-0.75}"
PASSK_MAX_NUM_SEQS="${PASSK_MAX_NUM_SEQS:-64}"
PASSK_MAX_BATCHED_TOKENS="${PASSK_MAX_BATCHED_TOKENS:-4096}"
PASSK_MAX_COMPLETION_TOKENS="${PASSK_MAX_COMPLETION_TOKENS:-512}"
UFT_BASE_SAMPLER_SCHEDULE="${UFT_BASE_SAMPLER_SCHEDULE:-balanced}"

ALL_LEVELS="[0,1,2,3]"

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

cleanup_aqua_processes() {
  echo "[$(date '+%F %T')] Cleaning stale AQUA/vLLM processes ..."
  pkill -u "$USER" -f "$PROJECT_ROOT/e2h_screen.sh.*aqua" 2>/dev/null || true
  pkill -u "$USER" -f "$PROJECT_ROOT/uft_screen.sh.*aqua" 2>/dev/null || true
  pkill -u "$USER" -f "$PROJECT_ROOT/main.py.*task=aqua" 2>/dev/null || true
  pkill -u "$USER" -f 'scripts/eval_and_plot_passk.py.*aqua' 2>/dev/null || true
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
  local prefix_four="passk_aqua_${split_tag}_4curves"

  wait_for_gpus "$TEST_GPU_IDS" "$MIN_FREE_MIB"
  CUDA_VISIBLE_DEVICES="$TEST_GPU_IDS" \
  python "$PROJECT_ROOT/scripts/eval_and_plot_passk.py" \
    --task aqua \
    --base_model_path "$BASE_MODEL_PATH" \
    --e2h_adapter_path "$E2H_AQUA_OUTPUT_DIR" \
    --uft_adapter_path "$UFT_AQUA_OUTPUT_DIR" \
    --no_curr_adapter_path "$NO_CURR_AQUA_OUTPUT_DIR" \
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

echo "[$(date '+%F %T')] all_aqua pipeline started."
echo "TRAIN_GPU_IDS=$TRAIN_GPU_IDS TEST_GPU_IDS=$TEST_GPU_IDS MIN_FREE_MIB=$MIN_FREE_MIB"
echo "PASSK_DIR=$PASSK_DIR"
echo "VLLM_PORTS: E2H=$E2H_VLLM_PORT UFT=$UFT_VLLM_PORT NO_CURR=$NO_CURR_VLLM_PORT"
echo "STATE_DIR=$STATE_DIR"
echo "UFT_BASE_SAMPLER_SCHEDULE=$UFT_BASE_SAMPLER_SCHEDULE"

COMMON_OVERRIDES="task.args.train_levels=${ALL_LEVELS} task.args.test_levels=${ALL_LEVELS} task.args.train_size=5000 task.args.test_size=254 algorithm.args.eval_strategy=no algorithm.args.log_completions=false algorithm.args.wandb_log_unique_prompts=false"

E2H_TRAIN_OVERRIDES="${COMMON_OVERRIDES} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2"
UFT_TRAIN_OVERRIDES="${COMMON_OVERRIDES} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2"
NO_CURR_TRAIN_OVERRIDES="${COMMON_OVERRIDES} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2"

E2H_CKPT="$(latest_checkpoint "$E2H_AQUA_OUTPUT_DIR" || true)"
if [[ -n "${E2H_CKPT:-}" ]]; then
  E2H_TRAIN_OVERRIDES="${E2H_TRAIN_OVERRIDES} +algorithm.args.resume_from_checkpoint=${E2H_CKPT}"
fi

UFT_CKPT="$(latest_checkpoint "$UFT_AQUA_OUTPUT_DIR" || true)"
if [[ -n "${UFT_CKPT:-}" ]]; then
  UFT_TRAIN_OVERRIDES="${UFT_TRAIN_OVERRIDES} +algorithm.args.resume_from_checkpoint=${UFT_CKPT}"
fi

NO_CURR_CKPT="$(latest_checkpoint "$NO_CURR_AQUA_OUTPUT_DIR" || true)"
if [[ -n "${NO_CURR_CKPT:-}" ]]; then
  NO_CURR_TRAIN_OVERRIDES="${NO_CURR_TRAIN_OVERRIDES} +algorithm.args.resume_from_checkpoint=${NO_CURR_CKPT}"
fi

if ! stage_done "01_train_e2h"; then
  cleanup_aqua_processes
  wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
  echo "[$(date '+%F %T')] Stage 1/8: Train E2H on AQUA"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  CURRICULUM_SCHEDULE=cosine \
  VLLM_PORT="$E2H_VLLM_PORT" \
  RUN_NAME=qwen1.5b_aqua_e2h_cosine \
  WANDB_GROUP_NAME="$WANDB_GROUP_NAME" \
  OUTPUT_DIR="$E2H_AQUA_OUTPUT_DIR" \
  RUN_FINAL_TEST=false \
  EXTRA_TRAIN_OVERRIDES="$E2H_TRAIN_OVERRIDES" \
  EXTRA_TEST_OVERRIDES="task.args.test_levels=${ALL_LEVELS}" \
  LOG_FILE="$PROJECT_ROOT/outputs/e2h_aqua.log" \
  bash "$PROJECT_ROOT/e2h_screen.sh"
  cleanup_aqua_processes
  mark_stage_done "01_train_e2h"
else
  echo "[$(date '+%F %T')] Stage 1/8 already done; skipping."
fi

if ! stage_done "02_train_uft"; then
  cleanup_aqua_processes
  wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
  echo "[$(date '+%F %T')] Stage 2/8: Train UFT on AQUA"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  CURRICULUM_SCHEDULE=cosine \
  UFT_BASE_SAMPLER_SCHEDULE="$UFT_BASE_SAMPLER_SCHEDULE" \
  VLLM_PORT="$UFT_VLLM_PORT" \
  RUN_NAME=qwen1.5b_aqua_uft_cosine \
  OUTPUT_DIR="$UFT_AQUA_OUTPUT_DIR" \
  UFT_LOWER_PROB=0.05 \
  UFT_UPPER_PROB=0.95 \
  UFT_NUM_SLICES=5 \
  UFT_SFT_LOSS_COEF=0.001 \
  UFT_ENTROPY_COEFF=0.0 \
  WANDB_GROUP_NAME="$WANDB_GROUP_NAME" \
  RUN_FINAL_TEST=false \
  EXTRA_TRAIN_OVERRIDES="$UFT_TRAIN_OVERRIDES" \
  EXTRA_TEST_OVERRIDES="task.args.test_levels=${ALL_LEVELS}" \
  LOG_FILE="$PROJECT_ROOT/outputs/uft_aqua.log" \
  bash "$PROJECT_ROOT/uft_screen.sh"
  cleanup_aqua_processes
  mark_stage_done "02_train_uft"
else
  echo "[$(date '+%F %T')] Stage 2/8 already done; skipping."
fi

if ! stage_done "03_train_no_curr"; then
  cleanup_aqua_processes
  wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
  echo "[$(date '+%F %T')] Stage 3/8: Train No-Curriculum on AQUA"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  CURRICULUM_SCHEDULE=balanced \
  VLLM_PORT="$NO_CURR_VLLM_PORT" \
  RUN_NAME=qwen1.5b_aqua_no_curriculum \
  WANDB_GROUP_NAME="$WANDB_GROUP_NAME" \
  OUTPUT_DIR="$NO_CURR_AQUA_OUTPUT_DIR" \
  RUN_FINAL_TEST=false \
  EXTRA_TRAIN_OVERRIDES="$NO_CURR_TRAIN_OVERRIDES" \
  EXTRA_TEST_OVERRIDES="task.args.test_levels=${ALL_LEVELS}" \
  LOG_FILE="$PROJECT_ROOT/outputs/no_curriculum_aqua.log" \
  bash "$PROJECT_ROOT/e2h_screen.sh"
  cleanup_aqua_processes
  mark_stage_done "03_train_no_curr"
else
  echo "[$(date '+%F %T')] Stage 3/8 already done; skipping."
fi

if ! stage_done "04_eval_overall"; then
  cleanup_aqua_processes
  echo "[$(date '+%F %T')] Stage 4/8: Evaluate overall Aqua pass@K (4 curves)"
  run_split_eval "overall" "Aqua pass@K Comparison" "0 1 2 3"
  cleanup_aqua_processes
  mark_stage_done "04_eval_overall"
else
  echo "[$(date '+%F %T')] Stage 4/8 already done; skipping."
fi

if ! stage_done "05_eval_level0"; then
  cleanup_aqua_processes
  echo "[$(date '+%F %T')] Stage 5/8: Evaluate Level 0 split pass@K"
  run_split_eval "level0" "Aqua pass@K Comparison (Level 0)" "0"
  cleanup_aqua_processes
  mark_stage_done "05_eval_level0"
else
  echo "[$(date '+%F %T')] Stage 5/8 already done; skipping."
fi

if ! stage_done "06_eval_level1"; then
  cleanup_aqua_processes
  echo "[$(date '+%F %T')] Stage 6/8: Evaluate Level 1 split pass@K"
  run_split_eval "level1" "Aqua pass@K Comparison (Level 1)" "1"
  cleanup_aqua_processes
  mark_stage_done "06_eval_level1"
else
  echo "[$(date '+%F %T')] Stage 6/8 already done; skipping."
fi

if ! stage_done "07_eval_level2"; then
  cleanup_aqua_processes
  echo "[$(date '+%F %T')] Stage 7/8: Evaluate Level 2 split pass@K"
  run_split_eval "level2" "Aqua pass@K Comparison (Level 2)" "2"
  cleanup_aqua_processes
  mark_stage_done "07_eval_level2"
else
  echo "[$(date '+%F %T')] Stage 7/8 already done; skipping."
fi

if ! stage_done "08_eval_level3"; then
  cleanup_aqua_processes
  echo "[$(date '+%F %T')] Stage 8/8: Evaluate Level 3 split pass@K"
  run_split_eval "level3" "Aqua pass@K Comparison (Level 3)" "3"
  cleanup_aqua_processes
  mark_stage_done "08_eval_level3"
else
  echo "[$(date '+%F %T')] Stage 8/8 already done; skipping."
fi

echo "[$(date '+%F %T')] all_aqua pipeline finished successfully."
echo "Key outputs:"
echo "  $PASSK_DIR/passk_aqua_overall_4curves.png"
echo "  $PASSK_DIR/passk_aqua_level0_4curves.png"
echo "  $PASSK_DIR/passk_aqua_level1_4curves.png"
echo "  $PASSK_DIR/passk_aqua_level2_4curves.png"
echo "  $PASSK_DIR/passk_aqua_level3_4curves.png"
