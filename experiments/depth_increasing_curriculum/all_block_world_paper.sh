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

LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/outputs/all_block_world_paper.log}"
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-30}"
MAX_PIPELINE_RESTARTS="${MAX_PIPELINE_RESTARTS:-4}"
RETRY_SLEEP_SEC="${RETRY_SLEEP_SEC:-45}"
REQUIRE_IDLE_GPU_COUNT="${REQUIRE_IDLE_GPU_COUNT:-4}"

validate_single_gpu_id() {
  local name="$1"
  local value="$2"
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    echo "ERROR: ${name} must be a single GPU id, got: ${value}" >&2
    exit 1
  fi
}

validate_gpu_csv() {
  local name="$1"
  local value="$2"
  if [[ ! "$value" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "ERROR: ${name} must be a comma-separated GPU id list, got: ${value}" >&2
    exit 1
  fi
}

wait_for_idle_gpu_pool() {
  local need_count="$1"
  while true; do
    mapfile -t idle_gpu_ids < <(
      nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | while IFS=, read -r gpu_id free_mib; do
        gpu_id="$(echo "$gpu_id" | tr -d ' ')"
        free_mib="$(echo "$free_mib" | tr -d ' ')"
        gpu_pids="$(nvidia-smi --id="$gpu_id" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' || true)"
        if [[ -z "$gpu_pids" && "${free_mib:-0}" -ge "$MIN_FREE_MIB" ]]; then
          echo "$gpu_id"
        fi
      done
    )
    if (( ${#idle_gpu_ids[@]} >= need_count )); then
      return 0
    fi
    echo "[$(date '+%F %T')] Waiting for ${need_count} idle GPUs with free >= ${MIN_FREE_MIB} MiB ..."
    nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits || true
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader || true
    sleep "$CHECK_INTERVAL_SEC"
  done
}

pick_default_gpu_layout() {
  wait_for_idle_gpu_pool "$REQUIRE_IDLE_GPU_COUNT"
  local vllm_gpu="${idle_gpu_ids[0]}"
  local train_gpu="${idle_gpu_ids[1]}"
  local test_gpu_a="${idle_gpu_ids[2]}"
  local test_gpu_b="${idle_gpu_ids[3]}"
  echo "${vllm_gpu}|${train_gpu}|${test_gpu_a},${test_gpu_b}"
}

kill_pid_if_owned_and_matching() {
  local pid="$1"
  [[ -z "$pid" ]] && return 0
  if ! kill -0 "$pid" 2>/dev/null; then
    return 0
  fi

  local owner cmd
  owner="$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
  cmd="$(ps -o args= -p "$pid" 2>/dev/null || true)"

  if [[ "$owner" != "$USER" ]]; then
    return 0
  fi

  if [[ "$cmd" == *"$PROJECT_ROOT"* ]] || [[ "$cmd" == *"trl vllm-serve"* ]] || { [[ "$cmd" == *"accelerate launch"* ]] && [[ "$cmd" == *"main.py"* ]]; }; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 10); do
      if ! kill -0 "$pid" 2>/dev/null; then
        return 0
      fi
      sleep 1
    done
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

cleanup_blocksworld_processes() {
  local gpu_csv="$1"
  local ports_csv="$2"
  echo "[$(date '+%F %T')] Cleaning stale vLLM processes"

  IFS=',' read -r -a gpu_ids <<<"$gpu_csv"
  for gpu_id in "${gpu_ids[@]}"; do
    [[ -z "$gpu_id" ]] && continue
    while IFS= read -r pid; do
      pid="$(echo "$pid" | tr -d ' ')"
      [[ -z "$pid" ]] && continue
      kill_pid_if_owned_and_matching "$pid"
    done < <(nvidia-smi --id="$gpu_id" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)
  done

  if command -v lsof >/dev/null 2>&1; then
    IFS=',' read -r -a ports <<<"$ports_csv"
    for port in "${ports[@]}"; do
      [[ -z "$port" ]] && continue
      while IFS= read -r pid; do
        pid="$(echo "$pid" | tr -d ' ')"
        [[ -z "$pid" ]] && continue
        kill_pid_if_owned_and_matching "$pid"
      done < <(lsof -ti TCP:"$port" 2>/dev/null || true)
    done
  fi

  pkill -u "$USER" -f "$PROJECT_ROOT/e2h_screen.sh" 2>/dev/null || true
  pkill -u "$USER" -f "$PROJECT_ROOT/uft_screen.sh" 2>/dev/null || true
  pkill -u "$USER" -f "$PROJECT_ROOT/main.py" 2>/dev/null || true
}

PIPELINE_GPU_LAYOUT="${GPU_LAYOUT:-}"
if [[ -z "$PIPELINE_GPU_LAYOUT" ]]; then
  if [[ -n "${VLLM_GPU_ID:-}" || -n "${TRAIN_WORKER_GPU_IDS:-}" || -n "${TEST_GPU_IDS:-}" ]]; then
    : "${VLLM_GPU_ID:?VLLM_GPU_ID must be set when overriding GPU layout}"
    : "${TRAIN_WORKER_GPU_IDS:?TRAIN_WORKER_GPU_IDS must be set when overriding GPU layout}"
    : "${TEST_GPU_IDS:?TEST_GPU_IDS must be set when overriding GPU layout}"
    PIPELINE_GPU_LAYOUT="${VLLM_GPU_ID}|${TRAIN_WORKER_GPU_IDS}|${TEST_GPU_IDS}"
  else
    PIPELINE_GPU_LAYOUT="$(pick_default_gpu_layout)"
  fi
fi

IFS='|' read -r DEFAULT_VLLM_GPU DEFAULT_TRAIN_GPU DEFAULT_TEST_GPUS <<<"$PIPELINE_GPU_LAYOUT"

VLLM_GPU_ID="${VLLM_GPU_ID:-$DEFAULT_VLLM_GPU}"
TRAIN_WORKER_GPU_IDS="${TRAIN_WORKER_GPU_IDS:-$DEFAULT_TRAIN_GPU}"
TRAIN_GPU_IDS="${TRAIN_GPU_IDS:-${VLLM_GPU_ID},${TRAIN_WORKER_GPU_IDS}}"
TEST_GPU_IDS="${TEST_GPU_IDS:-$DEFAULT_TEST_GPUS}"
validate_single_gpu_id "VLLM_GPU_ID" "$VLLM_GPU_ID"
validate_gpu_csv "TRAIN_WORKER_GPU_IDS" "$TRAIN_WORKER_GPU_IDS"
validate_gpu_csv "TRAIN_GPU_IDS" "$TRAIN_GPU_IDS"
validate_gpu_csv "TEST_GPU_IDS" "$TEST_GPU_IDS"
ALL_USED_GPU_IDS="${ALL_USED_GPU_IDS:-${VLLM_GPU_ID},${TRAIN_WORKER_GPU_IDS},${TEST_GPU_IDS}}"

echo "[$(date '+%F %T')] Blocksworld paper-style pipeline GPUs"
echo "  VLLM_GPU_ID=$VLLM_GPU_ID"
echo "  TRAIN_WORKER_GPU_IDS=$TRAIN_WORKER_GPU_IDS"
echo "  TEST_GPU_IDS=$TEST_GPU_IDS"

attempt=1
while (( attempt <= MAX_PIPELINE_RESTARTS )); do
  echo "[$(date '+%F %T')] Pipeline attempt ${attempt}/${MAX_PIPELINE_RESTARTS}"
  cleanup_blocksworld_processes "$ALL_USED_GPU_IDS" "19300,19310,19320"
  sleep 5

  set +e
  TRAIN_GPU_IDS="$TRAIN_GPU_IDS" \
  TRAIN_WORKER_GPU_IDS="$TRAIN_WORKER_GPU_IDS" \
  TRAIN_NUM_PROCESSES="${TRAIN_NUM_PROCESSES:-1}" \
  TRAIN_PER_DEVICE_BATCH_SIZE="${TRAIN_PER_DEVICE_BATCH_SIZE:-8}" \
  STEPS_PER_GENERATION="${STEPS_PER_GENERATION:-1}" \
  NUM_GENERATIONS="${NUM_GENERATIONS:-8}" \
  VLLM_GPU_ID="$VLLM_GPU_ID" \
  TEST_GPU_IDS="$TEST_GPU_IDS" \
  PASSK_TP_SIZE="${PASSK_TP_SIZE:-2}" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  CHECK_INTERVAL_SEC="$CHECK_INTERVAL_SEC" \
  REQUIRE_EMPTY_GPU_PROCS="${REQUIRE_EMPTY_GPU_PROCS:-true}" \
  STATE_DIR="${STATE_DIR:-$PROJECT_ROOT/outputs/.all_block_world_paper_state}" \
  LOG_FILE="${INNER_LOG_FILE:-$PROJECT_ROOT/outputs/all_block_world_paper_inner.log}" \
  PASSK_DIR="${PASSK_DIR:-$PROJECT_ROOT/outputs/passk_blocksworld_compare_paper}" \
  E2H_CURRICULUM_SCHEDULE="${E2H_CURRICULUM_SCHEDULE:-gaussian}" \
  UFT_HINT_CURRICULUM_SCHEDULE="${UFT_HINT_CURRICULUM_SCHEDULE:-cosine}" \
  UFT_BASE_SAMPLER_SCHEDULE="${UFT_BASE_SAMPLER_SCHEDULE:-natural}" \
  NO_CURR_SAMPLER_SCHEDULE="${NO_CURR_SAMPLER_SCHEDULE:-natural}" \
  E2H_OUTPUT_DIR="${E2H_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Blocksworld_gaussian_paper}" \
  UFT_OUTPUT_DIR="${UFT_OUTPUT_DIR:-$PROJECT_ROOT/outputs/qwen1.5b_blocksworld_uft_stepwise_paper}" \
  NO_CURR_OUTPUT_DIR="${NO_CURR_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Blocksworld_natural_paper}" \
  E2H_RUN_NAME="${E2H_RUN_NAME:-qwen1.5b_blocksworld_e2h_gaussian_paper}" \
  UFT_RUN_NAME="${UFT_RUN_NAME:-qwen1.5b_blocksworld_uft_stepwise_paper}" \
  NO_CURR_RUN_NAME="${NO_CURR_RUN_NAME:-qwen1.5b_blocksworld_no_curriculum_natural_paper}" \
  WANDB_GROUP_NAME="${WANDB_GROUP_NAME:-qwen1.5b_blocksworld_paper_compare}" \
  TRAIN_MAX_STEPS="${TRAIN_MAX_STEPS:-1200}" \
  BLOCKSWORLD_TRAIN_MAX_COMPLETION_LENGTH="${BLOCKSWORLD_TRAIN_MAX_COMPLETION_LENGTH:-512}" \
  PASSK_MAX_COMPLETION_TOKENS="${PASSK_MAX_COMPLETION_TOKENS:-512}" \
  PASSK_MAX_NUM_SEQS="${PASSK_MAX_NUM_SEQS:-32}" \
  PASSK_MAX_BATCHED_TOKENS="${PASSK_MAX_BATCHED_TOKENS:-4096}" \
  TRAIN_VLLM_GPU_MEMORY_UTILIZATION="${TRAIN_VLLM_GPU_MEMORY_UTILIZATION:-0.25}" \
  PASSK_GPU_MEM_UTIL="${PASSK_GPU_MEM_UTIL:-0.78}" \
  UFT_NUM_SLICES="${UFT_NUM_SLICES:-8}" \
  UFT_LOWER_PROB="${UFT_LOWER_PROB:-0.05}" \
  UFT_UPPER_PROB="${UFT_UPPER_PROB:-0.95}" \
  UFT_SFT_LOSS_COEF="${UFT_SFT_LOSS_COEF:-0.001}" \
  UFT_ENTROPY_COEFF="${UFT_ENTROPY_COEFF:-0.0}" \
  bash "$PROJECT_ROOT/all_block_world.sh"
  rc=$?
  set -e

  if [[ "$rc" -eq 0 ]]; then
    echo "[$(date '+%F %T')] Blocksworld paper-style pipeline finished successfully."
    exit 0
  fi

  echo "[$(date '+%F %T')] Pipeline attempt ${attempt} failed with exit code ${rc}"
  cleanup_blocksworld_processes "$ALL_USED_GPU_IDS" "19300,19310,19320"

  if (( attempt == MAX_PIPELINE_RESTARTS )); then
    echo "[$(date '+%F %T')] ERROR: pipeline failed after ${MAX_PIPELINE_RESTARTS} attempts." >&2
    exit "$rc"
  fi

  echo "[$(date '+%F %T')] Sleeping ${RETRY_SLEEP_SEC}s before retry ..."
  sleep "$RETRY_SLEEP_SEC"
  attempt=$((attempt + 1))
done
