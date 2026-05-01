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

LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/outputs/rerun_blocksworld_uft_hardonly.log}"
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

TRAIN_GPU_IDS="${TRAIN_GPU_IDS:-0,3,4,7}"
VLLM_GPU_ID="${VLLM_GPU_ID:-0}"
TRAIN_WORKER_GPU_IDS="${TRAIN_WORKER_GPU_IDS:-3}"
TRAIN_NUM_PROCESSES="${TRAIN_NUM_PROCESSES:-1}"
TEST_GPU_IDS="${TEST_GPU_IDS:-0,4}"
PASSK_TP_SIZE="${PASSK_TP_SIZE:-2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-30}"
REQUIRE_EMPTY_GPU_PROCS="${REQUIRE_EMPTY_GPU_PROCS:-true}"

MODEL_KEY="${MODEL_KEY:-qwen1.5b}"
TASK_KEY="${TASK_KEY:-blocksworld}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
PASSK_DIR="${PASSK_DIR:-$PROJECT_ROOT/outputs/passk_blocksworld_compare_hardonly}"
E2H_OUTPUT_DIR="${E2H_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Blocksworld_e2h_gaussian_alllevels_hardref}"
NO_CURR_OUTPUT_DIR="${NO_CURR_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Blocksworld_no_curriculum_level4_hardref}"
UFT_OUTPUT_DIR="${UFT_OUTPUT_DIR:-$PROJECT_ROOT/outputs/qwen1.5b_blocksworld_uft_level4_answerprefix_hardref}"
UFT_RUN_NAME="${UFT_RUN_NAME:-qwen1.5b_blocksworld_uft_level4_answerprefix_hardref}"
WANDB_GROUP_NAME="${WANDB_GROUP_NAME:-qwen1.5b_blocksworld_hardonly_compare}"

TRAIN_MAX_STEPS="${TRAIN_MAX_STEPS:-1200}"
TRAIN_PER_DEVICE_BATCH_SIZE="${TRAIN_PER_DEVICE_BATCH_SIZE:-8}"
TRAIN_VLLM_GPU_MEMORY_UTILIZATION="${TRAIN_VLLM_GPU_MEMORY_UTILIZATION:-0.25}"
VLLM_PORT="${VLLM_PORT:-19410}"
MAIN_PROCESS_IP="${MAIN_PROCESS_IP:-127.0.0.1}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29540}"
VLLM_HEALTH_MAX_WAIT_SEC="${VLLM_HEALTH_MAX_WAIT_SEC:-1800}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-true}"
CHECKPOINT_SAVE_STEPS="${CHECKPOINT_SAVE_STEPS:-100}"

UFT_HINT_CURRICULUM_SCHEDULE="${UFT_HINT_CURRICULUM_SCHEDULE:-cosine}"
UFT_BASE_SAMPLER_SCHEDULE="${UFT_BASE_SAMPLER_SCHEDULE:-natural}"
UFT_LOWER_PROB="${UFT_LOWER_PROB:-0.05}"
UFT_UPPER_PROB="${UFT_UPPER_PROB:-0.95}"
UFT_NUM_SLICES="${UFT_NUM_SLICES:-8}"
UFT_SFT_LOSS_COEF="${UFT_SFT_LOSS_COEF:-0.001}"
UFT_ENTROPY_COEFF="${UFT_ENTROPY_COEFF:-0.0}"

PASSK_TEST_SIZE="${PASSK_TEST_SIZE:-482}"
PASSK_GPU_MEM_UTIL="${PASSK_GPU_MEM_UTIL:-0.78}"
PASSK_MAX_NUM_SEQS="${PASSK_MAX_NUM_SEQS:-32}"
PASSK_MAX_BATCHED_TOKENS="${PASSK_MAX_BATCHED_TOKENS:-4096}"
PASSK_MAX_COMPLETION_TOKENS="${PASSK_MAX_COMPLETION_TOKENS:-512}"
PASSK_TEMPERATURE="${PASSK_TEMPERATURE:-0.7}"
PASSK_TOP_P="${PASSK_TOP_P:-0.9}"
PASSK_TOP_K="${PASSK_TOP_K:-50}"
NO_CURR_CURVE_LABEL="${NO_CURR_CURVE_LABEL:-No-Curriculum (Hard-only)}"

mkdir -p "$PASSK_DIR"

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
      if [[ "${REQUIRE_EMPTY_GPU_PROCS}" == "true" ]]; then
        local gpu_pids
        gpu_pids="$(nvidia-smi --id="$id" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' || true)"
        if [[ -n "$gpu_pids" ]]; then
          ok=0
        fi
      fi
    done
    if [[ "$ok" -eq 1 ]]; then
      break
    fi
    echo "[$(date '+%F %T')] Waiting GPUs [$ids_csv] free >= ${min_free}MiB and no compute processes ..."
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits || true
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader || true
    sleep "$CHECK_INTERVAL_SEC"
  done
}

latest_checkpoint() {
  local out_dir="$1"
  if [[ ! -d "$out_dir" ]]; then
    return
  fi
  find "$out_dir" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1
}

cleanup_stale_blocksworld_eval() {
  pkill -u "$USER" -f 'scripts/eval_and_plot_passk.py.*blocksworld' 2>/dev/null || true
  pkill -u "$USER" -f 'scripts/eval_add_curve_passk.py.*blocksworld' 2>/dev/null || true
  sleep 2
}

PASSK_SPLITS=(
  "all|0 1 2 3 4|passk_blocksworld_4curves|Blocksworld pass@K Comparison (All Levels)"
  "level0|0|passk_blocksworld_level0_4curves|Blocksworld pass@K Comparison (Level 0)"
  "level1|1|passk_blocksworld_level1_4curves|Blocksworld pass@K Comparison (Level 1)"
  "level2|2|passk_blocksworld_level2_4curves|Blocksworld pass@K Comparison (Level 2)"
  "level3|3|passk_blocksworld_level3_4curves|Blocksworld pass@K Comparison (Level 3)"
  "level4|4|passk_blocksworld_level4_4curves|Blocksworld pass@K Comparison (Level 4)"
)

echo "[$(date '+%F %T')] Rerunning Blocksworld UFT only with answer-prefix hints"
echo "TRAIN_GPU_IDS=$TRAIN_GPU_IDS VLLM_GPU_ID=$VLLM_GPU_ID TRAIN_WORKER_GPU_IDS=$TRAIN_WORKER_GPU_IDS TRAIN_NUM_PROCESSES=$TRAIN_NUM_PROCESSES"
echo "TEST_GPU_IDS=$TEST_GPU_IDS PASSK_TP_SIZE=$PASSK_TP_SIZE"
echo "UFT_OUTPUT_DIR=$UFT_OUTPUT_DIR"
echo "PASSK_DIR=$PASSK_DIR"

wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
UFT_CKPT="$(latest_checkpoint "$UFT_OUTPUT_DIR" || true)"
UFT_EXTRA_OVERRIDES="task.args.max_steps=${TRAIN_MAX_STEPS} task.args.train_levels=[4] algorithm.args.num_generations=8 algorithm.args.steps_per_generation=1 +algorithm.args.vllm_gpu_memory_utilization=${TRAIN_VLLM_GPU_MEMORY_UTILIZATION} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2 algorithm.args.eval_strategy=no algorithm.args.log_completions=false algorithm.args.wandb_log_unique_prompts=false algorithm.args.logging_steps=50 task.args.max_completion_length=512"
if [[ -n "${UFT_CKPT:-}" ]]; then
  UFT_EXTRA_OVERRIDES="${UFT_EXTRA_OVERRIDES} +algorithm.args.resume_from_checkpoint=${UFT_CKPT}"
  echo "[$(date '+%F %T')] Resuming UFT from checkpoint: $UFT_CKPT"
fi

GPU_IDS_STR="$TRAIN_GPU_IDS" \
MIN_FREE_MIB="$MIN_FREE_MIB" \
MODEL_KEY="$MODEL_KEY" \
TASK_KEY="$TASK_KEY" \
CURRICULUM_SCHEDULE="$UFT_HINT_CURRICULUM_SCHEDULE" \
UFT_BASE_SAMPLER_SCHEDULE="$UFT_BASE_SAMPLER_SCHEDULE" \
RUN_NAME="$UFT_RUN_NAME" \
OUTPUT_DIR="$UFT_OUTPUT_DIR" \
UFT_LOWER_PROB="$UFT_LOWER_PROB" \
UFT_UPPER_PROB="$UFT_UPPER_PROB" \
UFT_NUM_SLICES="$UFT_NUM_SLICES" \
UFT_SFT_LOSS_COEF="$UFT_SFT_LOSS_COEF" \
UFT_ENTROPY_COEFF="$UFT_ENTROPY_COEFF" \
WANDB_GROUP_NAME="$WANDB_GROUP_NAME" \
VLLM_GPU_ID="$VLLM_GPU_ID" \
VLLM_PORT="$VLLM_PORT" \
MAIN_PROCESS_IP="$MAIN_PROCESS_IP" \
MAIN_PROCESS_PORT="$MAIN_PROCESS_PORT" \
VLLM_HEALTH_MAX_WAIT_SEC="$VLLM_HEALTH_MAX_WAIT_SEC" \
VLLM_ENFORCE_EAGER="$VLLM_ENFORCE_EAGER" \
VLLM_GPU_MEMORY_UTILIZATION="$TRAIN_VLLM_GPU_MEMORY_UTILIZATION" \
TRAIN_GPU_IDS_STR="$TRAIN_WORKER_GPU_IDS" \
TRAIN_NUM_PROCESSES="$TRAIN_NUM_PROCESSES" \
TRAIN_PER_DEVICE_BATCH_SIZE="$TRAIN_PER_DEVICE_BATCH_SIZE" \
RUN_FINAL_TEST=false \
EVAL_TP_SIZE="$PASSK_TP_SIZE" \
EXTRA_TRAIN_OVERRIDES="$UFT_EXTRA_OVERRIDES" \
LOG_FILE="$PROJECT_ROOT/outputs/uft_blocksworld_answerprefix.log" \
bash "$PROJECT_ROOT/uft_screen.sh"

cleanup_stale_blocksworld_eval

for split_spec in "${PASSK_SPLITS[@]}"; do
  IFS='|' read -r split_name split_levels out4 title <<<"$split_spec"
  read -r -a levels_arr <<<"$split_levels"
  wait_for_gpus "$TEST_GPU_IDS" "$MIN_FREE_MIB"
  CUDA_VISIBLE_DEVICES="$TEST_GPU_IDS" \
  python "$PROJECT_ROOT/scripts/eval_and_plot_passk.py" \
    --task blocksworld \
    --base_model_path "$BASE_MODEL_PATH" \
    --e2h_adapter_path "$E2H_OUTPUT_DIR" \
    --uft_adapter_path "$UFT_OUTPUT_DIR" \
    --no_curr_adapter_path "$NO_CURR_OUTPUT_DIR" \
    --output_dir "$PASSK_DIR" \
    --output_prefix "$out4" \
    --title "$title" \
    --no_curr_curve_label "$NO_CURR_CURVE_LABEL" \
    --ks 1 2 4 8 16 32 64 128 256 \
    --max_k 256 \
    --tensor_parallel_size "$PASSK_TP_SIZE" \
    --test_size "$PASSK_TEST_SIZE" \
    --test_levels "${levels_arr[@]}" \
    --temperature "$PASSK_TEMPERATURE" \
    --top_p "$PASSK_TOP_P" \
    --top_k "$PASSK_TOP_K" \
    --seed 42 \
    --gpu_memory_utilization "$PASSK_GPU_MEM_UTIL" \
    --max_num_seqs "$PASSK_MAX_NUM_SEQS" \
    --max_num_batched_tokens "$PASSK_MAX_BATCHED_TOKENS" \
    --max_completion_tokens "$PASSK_MAX_COMPLETION_TOKENS"
  echo "[$(date '+%F %T')] Refreshed split=$split_name -> $PASSK_DIR/${out4}.png"
done

echo "[$(date '+%F %T')] Blocksworld UFT-only rerun and 4-curve refresh finished."
