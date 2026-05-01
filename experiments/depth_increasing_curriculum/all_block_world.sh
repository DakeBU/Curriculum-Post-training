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

LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/outputs/all_block_world.log}"
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

TRAIN_GPU_IDS="${TRAIN_GPU_IDS:-}"
TEST_GPU_IDS="${TEST_GPU_IDS:-}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"
STATE_DIR="${STATE_DIR:-$PROJECT_ROOT/outputs/.all_block_world_state}"
mkdir -p "$STATE_DIR"

MODEL_KEY="${MODEL_KEY:-qwen1.5b}"
TASK_KEY="${TASK_KEY:-blocksworld}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
PASSK_DIR="${PASSK_DIR:-$PROJECT_ROOT/outputs/passk_blocksworld_compare}"

E2H_CURRICULUM_SCHEDULE="${E2H_CURRICULUM_SCHEDULE:-cosine}"
UFT_HINT_CURRICULUM_SCHEDULE="${UFT_HINT_CURRICULUM_SCHEDULE:-cosine}"
UFT_BASE_SAMPLER_SCHEDULE="${UFT_BASE_SAMPLER_SCHEDULE:-balanced}"
NO_CURR_SAMPLER_SCHEDULE="${NO_CURR_SAMPLER_SCHEDULE:-balanced}"
WANDB_GROUP_NAME="${WANDB_GROUP_NAME:-qwen1.5b_blocksworld_curriculum_compare}"
E2H_RUN_NAME="${E2H_RUN_NAME:-qwen1.5b_blocksworld_e2h_${E2H_CURRICULUM_SCHEDULE}}"
UFT_RUN_NAME="${UFT_RUN_NAME:-qwen1.5b_blocksworld_uft_${UFT_HINT_CURRICULUM_SCHEDULE}}"
NO_CURR_RUN_NAME="${NO_CURR_RUN_NAME:-qwen1.5b_blocksworld_no_curriculum_${NO_CURR_SAMPLER_SCHEDULE}}"

E2H_OUTPUT_DIR="${E2H_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Blocksworld_${E2H_CURRICULUM_SCHEDULE}}"
UFT_OUTPUT_DIR="${UFT_OUTPUT_DIR:-$PROJECT_ROOT/outputs/qwen1.5b_blocksworld_uft_${UFT_HINT_CURRICULUM_SCHEDULE}}"
NO_CURR_OUTPUT_DIR="${NO_CURR_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Blocksworld_${NO_CURR_SAMPLER_SCHEDULE}}"
E2H_TRAIN_LEVELS="${E2H_TRAIN_LEVELS:-0 1 2 3 4}"
UFT_TRAIN_LEVELS="${UFT_TRAIN_LEVELS:-0 1 2 3 4}"
NO_CURR_TRAIN_LEVELS="${NO_CURR_TRAIN_LEVELS:-0 1 2 3 4}"
NO_CURR_CURVE_LABEL="${NO_CURR_CURVE_LABEL:-No-Curriculum}"

CHECKPOINT_SAVE_STEPS="${CHECKPOINT_SAVE_STEPS:-100}"
E2H_VLLM_PORT="${E2H_VLLM_PORT:-19300}"
UFT_VLLM_PORT="${UFT_VLLM_PORT:-19310}"
NO_CURR_VLLM_PORT="${NO_CURR_VLLM_PORT:-19320}"
VLLM_HEALTH_MAX_WAIT_SEC="${VLLM_HEALTH_MAX_WAIT_SEC:-1800}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-true}"
TRAIN_VLLM_GPU_MEMORY_UTILIZATION="${TRAIN_VLLM_GPU_MEMORY_UTILIZATION:-0.2}"
VLLM_MIN_FREE_MIB="${VLLM_MIN_FREE_MIB:-60000}"

PASSK_TP_SIZE="${PASSK_TP_SIZE:-2}"
PASSK_TEST_SIZE="${PASSK_TEST_SIZE:-482}"
PASSK_GPU_MEM_UTIL="${PASSK_GPU_MEM_UTIL:-0.82}"
PASSK_MAX_NUM_SEQS="${PASSK_MAX_NUM_SEQS:-64}"
PASSK_MAX_BATCHED_TOKENS="${PASSK_MAX_BATCHED_TOKENS:-8192}"
PASSK_MAX_COMPLETION_TOKENS="${PASSK_MAX_COMPLETION_TOKENS:-512}"
PASSK_TEMPERATURE="${PASSK_TEMPERATURE:-0.7}"
PASSK_TOP_P="${PASSK_TOP_P:-0.9}"
PASSK_TOP_K="${PASSK_TOP_K:-50}"
REQUIRE_EMPTY_GPU_PROCS="${REQUIRE_EMPTY_GPU_PROCS:-true}"
BLOCKSWORLD_TRAIN_MAX_COMPLETION_LENGTH="${BLOCKSWORLD_TRAIN_MAX_COMPLETION_LENGTH:-192}"
BLOCKSWORLD_LOGGING_STEPS="${BLOCKSWORLD_LOGGING_STEPS:-50}"
EXTRA_E2H_TRAIN_OVERRIDES="${EXTRA_E2H_TRAIN_OVERRIDES:-}"
EXTRA_UFT_TRAIN_OVERRIDES="${EXTRA_UFT_TRAIN_OVERRIDES:-}"
EXTRA_NO_CURR_TRAIN_OVERRIDES="${EXTRA_NO_CURR_TRAIN_OVERRIDES:-}"
UFT_LOWER_PROB="${UFT_LOWER_PROB:-0.05}"
UFT_UPPER_PROB="${UFT_UPPER_PROB:-0.95}"
UFT_NUM_SLICES="${UFT_NUM_SLICES:-5}"
UFT_SFT_LOSS_COEF="${UFT_SFT_LOSS_COEF:-0.001}"
UFT_ENTROPY_COEFF="${UFT_ENTROPY_COEFF:-0.0}"

# Default training settings. These can be relaxed to a single training GPU
# for stability when Blocksworld UFT hits persistent NCCL stalls.
TRAIN_MAX_STEPS="${TRAIN_MAX_STEPS:-1600}"
TRAIN_PER_DEVICE_BATCH_SIZE="${TRAIN_PER_DEVICE_BATCH_SIZE:-2}"
STEPS_PER_GENERATION="${STEPS_PER_GENERATION:-2}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"

pick_top_gpu_ids() {
  local num="${1:-3}"
  local ids
  ids="$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits | tr -d ' ' | sort -n | tail -n "$num" | paste -sd, -)"
  echo "$ids"
}

if [[ -z "$TRAIN_GPU_IDS" || "$TRAIN_GPU_IDS" == "auto_top3" ]]; then
  TRAIN_GPU_IDS="$(pick_top_gpu_ids 3)"
fi

IFS=',' read -r -a TRAIN_GPU_ARR <<<"$TRAIN_GPU_IDS"
if [[ "${#TRAIN_GPU_ARR[@]}" -lt 2 ]]; then
  echo "ERROR: TRAIN_GPU_IDS must include at least 2 GPUs (1 for vLLM + >=1 for train)." >&2
  exit 1
fi
VLLM_GPU_ID="${VLLM_GPU_ID:-${TRAIN_GPU_ARR[0]}}"
if [[ -z "${TRAIN_WORKER_GPU_IDS:-}" ]]; then
  TRAIN_WORKER_GPU_IDS="$(IFS=','; echo "${TRAIN_GPU_ARR[*]:1}")"
fi
IFS=',' read -r -a TRAIN_WORKER_GPU_ARR <<<"$TRAIN_WORKER_GPU_IDS"
if [[ "${#TRAIN_WORKER_GPU_ARR[@]}" -lt 1 ]]; then
  echo "ERROR: TRAIN_WORKER_GPU_IDS must contain at least 1 training GPU." >&2
  exit 1
fi
TRAIN_NUM_PROCESSES="${TRAIN_NUM_PROCESSES:-${#TRAIN_WORKER_GPU_ARR[@]}}"
if (( TRAIN_NUM_PROCESSES < 1 )); then
  echo "ERROR: TRAIN_NUM_PROCESSES must be >= 1." >&2
  exit 1
fi
if (( TRAIN_NUM_PROCESSES > ${#TRAIN_WORKER_GPU_ARR[@]} )); then
  echo "ERROR: TRAIN_NUM_PROCESSES=$TRAIN_NUM_PROCESSES exceeds available TRAIN_WORKER_GPU_IDS (${#TRAIN_WORKER_GPU_ARR[@]})." >&2
  exit 1
fi
if [[ -z "${TEST_GPU_IDS}" ]]; then
  TEST_GPU_IDS="$TRAIN_WORKER_GPU_IDS"
fi
IFS=',' read -r -a TEST_GPU_ARR <<<"$TEST_GPU_IDS"
if [[ "${#TEST_GPU_ARR[@]}" -lt 1 ]]; then
  echo "ERROR: TEST_GPU_IDS resolved empty." >&2
  exit 1
fi
if (( PASSK_TP_SIZE > ${#TEST_GPU_ARR[@]} )); then
  echo "[$(date '+%F %T')] NOTE: PASSK_TP_SIZE=$PASSK_TP_SIZE exceeds TEST_GPU_IDS count=${#TEST_GPU_ARR[@]}; clamping."
  PASSK_TP_SIZE="${#TEST_GPU_ARR[@]}"
fi
if (( PASSK_TP_SIZE < 1 )); then
  echo "ERROR: PASSK_TP_SIZE must be >= 1." >&2
  exit 1
fi

adjust_batch_size_for_generations() {
  local processes="$1"
  local batch_size="$2"
  local generations="$3"
  if (( processes <= 0 || generations <= 0 || batch_size <= 0 )); then
    echo "$batch_size"
    return
  fi
  # TRL/GRPO groups rewards by `num_generations` over the prompt batch.
  # The strict requirement is on (num_processes * per_device_batch_size),
  # not multiplied by steps_per_generation.
  local effective=$((processes * batch_size))
  if (( effective % generations == 0 )); then
    echo "$batch_size"
    return
  fi
  local candidate
  for ((candidate=batch_size; candidate>=1; candidate--)); do
    if ((((processes * candidate) % generations) == 0)); then
      echo "$candidate"
      return
    fi
  done
  echo "$batch_size"
}

adjust_num_generations_for_batch() {
  local processes="$1"
  local batch_size="$2"
  local generations="$3"
  if (( processes <= 0 || batch_size <= 0 || generations <= 0 )); then
    echo "1"
    return
  fi
  local effective=$((processes * batch_size))
  local candidate
  for ((candidate=generations; candidate>=1; candidate--)); do
    if (( effective % candidate == 0 )); then
      echo "$candidate"
      return
    fi
  done
  echo "1"
}

levels_to_hydra_list() {
  local levels_str="$1"
  read -r -a levels_arr <<<"$levels_str"
  if [[ "${#levels_arr[@]}" -eq 0 ]]; then
    echo "[]"
    return
  fi
  local joined
  joined="$(IFS=,; echo "${levels_arr[*]}")"
  echo "[${joined}]"
}

E2H_TRAIN_LEVELS_HYDRA="$(levels_to_hydra_list "$E2H_TRAIN_LEVELS")"
UFT_TRAIN_LEVELS_HYDRA="$(levels_to_hydra_list "$UFT_TRAIN_LEVELS")"
NO_CURR_TRAIN_LEVELS_HYDRA="$(levels_to_hydra_list "$NO_CURR_TRAIN_LEVELS")"

ORIG_TRAIN_PER_DEVICE_BATCH_SIZE="$TRAIN_PER_DEVICE_BATCH_SIZE"
TRAIN_PER_DEVICE_BATCH_SIZE="$(adjust_batch_size_for_generations "$TRAIN_NUM_PROCESSES" "$TRAIN_PER_DEVICE_BATCH_SIZE" "$NUM_GENERATIONS")"
if [[ "$TRAIN_PER_DEVICE_BATCH_SIZE" != "$ORIG_TRAIN_PER_DEVICE_BATCH_SIZE" ]]; then
  echo "[$(date '+%F %T')] NOTE: Adjust TRAIN_PER_DEVICE_BATCH_SIZE ${ORIG_TRAIN_PER_DEVICE_BATCH_SIZE} -> ${TRAIN_PER_DEVICE_BATCH_SIZE} to satisfy (num_processes * batch_size) % num_generations == 0."
fi

ORIG_NUM_GENERATIONS="$NUM_GENERATIONS"
NUM_GENERATIONS="$(adjust_num_generations_for_batch "$TRAIN_NUM_PROCESSES" "$TRAIN_PER_DEVICE_BATCH_SIZE" "$NUM_GENERATIONS")"
if [[ "$NUM_GENERATIONS" != "$ORIG_NUM_GENERATIONS" ]]; then
  echo "[$(date '+%F %T')] NOTE: Adjust NUM_GENERATIONS ${ORIG_NUM_GENERATIONS} -> ${NUM_GENERATIONS} to satisfy (num_processes * batch_size) % num_generations == 0."
fi

GENERATION_BATCH_SIZE="$((TRAIN_NUM_PROCESSES * TRAIN_PER_DEVICE_BATCH_SIZE * STEPS_PER_GENERATION))"

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "WARNING: WANDB_API_KEY is not set in current shell. Training may log tensorboard-only."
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

stage_done() {
  local stage="$1"
  [[ -f "$STATE_DIR/$stage.done" ]]
}

mark_stage_done() {
  local stage="$1"
  date '+%F %T' > "$STATE_DIR/$stage.done"
}

latest_checkpoint() {
  local out_dir="$1"
  if [[ ! -d "$out_dir" ]]; then
    return
  fi
  find "$out_dir" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1
}

validate_blocksworld_uft_data() {
  echo "[$(date '+%F %T')] Validating blocksworld dataset schema for UFT..."
  python - <<'PY'
from datasets import load_dataset

ds = load_dataset("divelab/blocksworld")
required = {"question", "answer", "solution", "level"}
for split in ("train", "test"):
    cols = set(ds[split].column_names)
    missing = required - cols
    if missing:
        raise SystemExit(f"Missing columns in {split}: {sorted(missing)}")

train = ds["train"]
num_non_empty_solution = sum(1 for s in train["solution"] if str(s).strip())
if num_non_empty_solution == 0:
    raise SystemExit("Train split has no non-empty `solution`; UFT teacher prefix cannot be constructed.")

print(f"blocksworld schema OK: train={len(train)} test={len(ds['test'])} non_empty_solution={num_non_empty_solution}")
PY
}

mkdir -p "$PASSK_DIR"

TRAIN_STABILITY_OVERRIDES="algorithm.args.eval_strategy=no algorithm.args.log_completions=false algorithm.args.wandb_log_unique_prompts=false algorithm.args.logging_steps=${BLOCKSWORLD_LOGGING_STEPS} task.args.max_completion_length=${BLOCKSWORLD_TRAIN_MAX_COMPLETION_LENGTH}"

echo "[$(date '+%F %T')] all_block_world pipeline started."
echo "TRAIN_GPU_IDS=$TRAIN_GPU_IDS TEST_GPU_IDS=$TEST_GPU_IDS MIN_FREE_MIB=$MIN_FREE_MIB"
echo "STATE_DIR=$STATE_DIR"
echo "SCHEDULES: E2H=$E2H_CURRICULUM_SCHEDULE UFT_HINT=$UFT_HINT_CURRICULUM_SCHEDULE UFT_BASE=$UFT_BASE_SAMPLER_SCHEDULE NO_CURR=$NO_CURR_SAMPLER_SCHEDULE"
echo "TRAIN_LEVELS: E2H=$E2H_TRAIN_LEVELS_HYDRA UFT=$UFT_TRAIN_LEVELS_HYDRA NO_CURR=$NO_CURR_TRAIN_LEVELS_HYDRA"
echo "VLLM_GPU_ID=$VLLM_GPU_ID TRAIN_WORKER_GPU_IDS=$TRAIN_WORKER_GPU_IDS TRAIN_NUM_PROCESSES=$TRAIN_NUM_PROCESSES"
echo "VLLM_PORTS: E2H=$E2H_VLLM_PORT UFT=$UFT_VLLM_PORT NO_CURR=$NO_CURR_VLLM_PORT"
echo "VLLM_MEMORY: util=$TRAIN_VLLM_GPU_MEMORY_UTILIZATION vllm_gpu_min_free_mib=$VLLM_MIN_FREE_MIB"
echo "PASSK: TP=$PASSK_TP_SIZE TEST_SIZE=$PASSK_TEST_SIZE T=$PASSK_TEMPERATURE TOP_P=$PASSK_TOP_P TOP_K=$PASSK_TOP_K MAX_COMPLETION_TOKENS=$PASSK_MAX_COMPLETION_TOKENS"
echo "TRAIN: max_steps=$TRAIN_MAX_STEPS num_processes=$TRAIN_NUM_PROCESSES per_device_batch_size=$TRAIN_PER_DEVICE_BATCH_SIZE steps_per_generation=$STEPS_PER_GENERATION generation_batch_size=$GENERATION_BATCH_SIZE num_generations=$NUM_GENERATIONS"

validate_blocksworld_uft_data
wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
wait_for_gpus "$VLLM_GPU_ID" "$VLLM_MIN_FREE_MIB"

if stage_done "01_e2h_blocksworld"; then
  echo "[$(date '+%F %T')] Stage 1/5 already done; skipping."
else
  E2H_CKPT="$(latest_checkpoint "$E2H_OUTPUT_DIR" || true)"
  E2H_EXTRA_OVERRIDES="task.args.max_steps=${TRAIN_MAX_STEPS} task.args.train_levels=${E2H_TRAIN_LEVELS_HYDRA} algorithm.args.num_generations=${NUM_GENERATIONS} algorithm.args.steps_per_generation=${STEPS_PER_GENERATION} +algorithm.args.vllm_gpu_memory_utilization=${TRAIN_VLLM_GPU_MEMORY_UTILIZATION} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2 ${TRAIN_STABILITY_OVERRIDES} ${EXTRA_E2H_TRAIN_OVERRIDES}"
  if [[ -n "${E2H_CKPT:-}" ]]; then
    E2H_EXTRA_OVERRIDES="${E2H_EXTRA_OVERRIDES} +algorithm.args.resume_from_checkpoint=${E2H_CKPT}"
    echo "[$(date '+%F %T')] Resuming E2H from checkpoint: $E2H_CKPT"
  fi
  echo "[$(date '+%F %T')] Stage 1/5: Train E2H on Blocksworld (train_levels=${E2H_TRAIN_LEVELS_HYDRA})"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  OUTPUT_DIR="$E2H_OUTPUT_DIR" \
  CURRICULUM_SCHEDULE="$E2H_CURRICULUM_SCHEDULE" \
  RUN_NAME="$E2H_RUN_NAME" \
  WANDB_GROUP_NAME="$WANDB_GROUP_NAME" \
  VLLM_GPU_ID="$VLLM_GPU_ID" \
  VLLM_PORT="$E2H_VLLM_PORT" \
  VLLM_HEALTH_MAX_WAIT_SEC="$VLLM_HEALTH_MAX_WAIT_SEC" \
  VLLM_ENFORCE_EAGER="$VLLM_ENFORCE_EAGER" \
  VLLM_GPU_MEMORY_UTILIZATION="$TRAIN_VLLM_GPU_MEMORY_UTILIZATION" \
  TRAIN_GPU_IDS_STR="$TRAIN_WORKER_GPU_IDS" \
  TRAIN_NUM_PROCESSES="$TRAIN_NUM_PROCESSES" \
  TRAIN_PER_DEVICE_BATCH_SIZE="$TRAIN_PER_DEVICE_BATCH_SIZE" \
  RUN_FINAL_TEST=false \
  EVAL_TP_SIZE="$PASSK_TP_SIZE" \
  EXTRA_TRAIN_OVERRIDES="$E2H_EXTRA_OVERRIDES" \
  LOG_FILE="$PROJECT_ROOT/outputs/e2h_blocksworld.log" \
  bash "$PROJECT_ROOT/e2h_screen.sh"
  mark_stage_done "01_e2h_blocksworld"
fi

wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
wait_for_gpus "$VLLM_GPU_ID" "$VLLM_MIN_FREE_MIB"

if stage_done "02_uft_blocksworld"; then
  echo "[$(date '+%F %T')] Stage 2/5 already done; skipping."
else
  UFT_CKPT="$(latest_checkpoint "$UFT_OUTPUT_DIR" || true)"
  UFT_EXTRA_OVERRIDES="task.args.max_steps=${TRAIN_MAX_STEPS} task.args.train_levels=${UFT_TRAIN_LEVELS_HYDRA} algorithm.args.num_generations=${NUM_GENERATIONS} algorithm.args.steps_per_generation=${STEPS_PER_GENERATION} +algorithm.args.vllm_gpu_memory_utilization=${TRAIN_VLLM_GPU_MEMORY_UTILIZATION} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2 ${TRAIN_STABILITY_OVERRIDES} ${EXTRA_UFT_TRAIN_OVERRIDES}"
  if [[ -n "${UFT_CKPT:-}" ]]; then
    UFT_EXTRA_OVERRIDES="${UFT_EXTRA_OVERRIDES} +algorithm.args.resume_from_checkpoint=${UFT_CKPT}"
    echo "[$(date '+%F %T')] Resuming UFT from checkpoint: $UFT_CKPT"
  fi
  echo "[$(date '+%F %T')] Stage 2/5: Train UFT on Blocksworld (hint-decreasing=${UFT_HINT_CURRICULUM_SCHEDULE}, base-sampler=${UFT_BASE_SAMPLER_SCHEDULE}, train_levels=${UFT_TRAIN_LEVELS_HYDRA})"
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
  VLLM_PORT="$UFT_VLLM_PORT" \
  VLLM_HEALTH_MAX_WAIT_SEC="$VLLM_HEALTH_MAX_WAIT_SEC" \
  VLLM_ENFORCE_EAGER="$VLLM_ENFORCE_EAGER" \
  VLLM_GPU_MEMORY_UTILIZATION="$TRAIN_VLLM_GPU_MEMORY_UTILIZATION" \
  TRAIN_GPU_IDS_STR="$TRAIN_WORKER_GPU_IDS" \
  TRAIN_NUM_PROCESSES="$TRAIN_NUM_PROCESSES" \
  TRAIN_PER_DEVICE_BATCH_SIZE="$TRAIN_PER_DEVICE_BATCH_SIZE" \
  RUN_FINAL_TEST=false \
  EVAL_TP_SIZE="$PASSK_TP_SIZE" \
  EXTRA_TRAIN_OVERRIDES="$UFT_EXTRA_OVERRIDES" \
  LOG_FILE="$PROJECT_ROOT/outputs/uft_blocksworld.log" \
  bash "$PROJECT_ROOT/uft_screen.sh"
  mark_stage_done "02_uft_blocksworld"
fi

wait_for_gpus "$TRAIN_GPU_IDS" "$MIN_FREE_MIB"
wait_for_gpus "$VLLM_GPU_ID" "$VLLM_MIN_FREE_MIB"

if stage_done "03_no_curr_blocksworld"; then
  echo "[$(date '+%F %T')] Stage 3/5 already done; skipping."
else
  NO_CURR_CKPT="$(latest_checkpoint "$NO_CURR_OUTPUT_DIR" || true)"
  NO_CURR_EXTRA_OVERRIDES="task.args.max_steps=${TRAIN_MAX_STEPS} task.args.train_levels=${NO_CURR_TRAIN_LEVELS_HYDRA} algorithm.args.num_generations=${NUM_GENERATIONS} algorithm.args.steps_per_generation=${STEPS_PER_GENERATION} +algorithm.args.vllm_gpu_memory_utilization=${TRAIN_VLLM_GPU_MEMORY_UTILIZATION} algorithm.args.save_strategy=steps +algorithm.args.save_steps=${CHECKPOINT_SAVE_STEPS} +algorithm.args.save_total_limit=2 ${TRAIN_STABILITY_OVERRIDES} ${EXTRA_NO_CURR_TRAIN_OVERRIDES}"
  if [[ -n "${NO_CURR_CKPT:-}" ]]; then
    NO_CURR_EXTRA_OVERRIDES="${NO_CURR_EXTRA_OVERRIDES} +algorithm.args.resume_from_checkpoint=${NO_CURR_CKPT}"
    echo "[$(date '+%F %T')] Resuming No-Curriculum from checkpoint: $NO_CURR_CKPT"
  fi
  echo "[$(date '+%F %T')] Stage 3/5: Train No-Curriculum baseline on Blocksworld (train_levels=${NO_CURR_TRAIN_LEVELS_HYDRA})"
  GPU_IDS_STR="$TRAIN_GPU_IDS" \
  MIN_FREE_MIB="$MIN_FREE_MIB" \
  MODEL_KEY="$MODEL_KEY" \
  TASK_KEY="$TASK_KEY" \
  OUTPUT_DIR="$NO_CURR_OUTPUT_DIR" \
  CURRICULUM_SCHEDULE="$NO_CURR_SAMPLER_SCHEDULE" \
  RUN_NAME="$NO_CURR_RUN_NAME" \
  WANDB_GROUP_NAME="$WANDB_GROUP_NAME" \
  VLLM_GPU_ID="$VLLM_GPU_ID" \
  VLLM_PORT="$NO_CURR_VLLM_PORT" \
  VLLM_HEALTH_MAX_WAIT_SEC="$VLLM_HEALTH_MAX_WAIT_SEC" \
  VLLM_ENFORCE_EAGER="$VLLM_ENFORCE_EAGER" \
  VLLM_GPU_MEMORY_UTILIZATION="$TRAIN_VLLM_GPU_MEMORY_UTILIZATION" \
  TRAIN_GPU_IDS_STR="$TRAIN_WORKER_GPU_IDS" \
  TRAIN_NUM_PROCESSES="$TRAIN_NUM_PROCESSES" \
  TRAIN_PER_DEVICE_BATCH_SIZE="$TRAIN_PER_DEVICE_BATCH_SIZE" \
  RUN_FINAL_TEST=false \
  EVAL_TP_SIZE="$PASSK_TP_SIZE" \
  EXTRA_TRAIN_OVERRIDES="$NO_CURR_EXTRA_OVERRIDES" \
  LOG_FILE="$PROJECT_ROOT/outputs/no_curriculum_blocksworld.log" \
  bash "$PROJECT_ROOT/e2h_screen.sh"
  mark_stage_done "03_no_curr_blocksworld"
fi

PASSK_SPLITS=(
  "all|0 1 2 3 4|passk_blocksworld_e2h_vs_uft_vs_base|passk_blocksworld_4curves|Blocksworld pass@K Comparison (All Levels)"
  "level0|0|passk_blocksworld_level0_e2h_vs_uft_vs_base|passk_blocksworld_level0_4curves|Blocksworld pass@K Comparison (Level 0)"
  "level1|1|passk_blocksworld_level1_e2h_vs_uft_vs_base|passk_blocksworld_level1_4curves|Blocksworld pass@K Comparison (Level 1)"
  "level2|2|passk_blocksworld_level2_e2h_vs_uft_vs_base|passk_blocksworld_level2_4curves|Blocksworld pass@K Comparison (Level 2)"
  "level3|3|passk_blocksworld_level3_e2h_vs_uft_vs_base|passk_blocksworld_level3_4curves|Blocksworld pass@K Comparison (Level 3)"
  "level4|4|passk_blocksworld_level4_e2h_vs_uft_vs_base|passk_blocksworld_level4_4curves|Blocksworld pass@K Comparison (Level 4)"
)

eval_passk_four_curves() {
  local split_name="$1"
  local split_levels="$2"
  local output_prefix="$3"
  local title="$4"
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
    --output_prefix "$output_prefix" \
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
  echo "[$(date '+%F %T')] pass@K 4-curve done: split=$split_name prefix=$output_prefix"
}

if stage_done "04_eval_base_e2h_uft_blocksworld_v2"; then
  echo "[$(date '+%F %T')] Stage 4/5 already done; skipping."
else
  echo "[$(date '+%F %T')] Stage 4/5: Evaluate Base + E2H + UFT + No-Curriculum pass@K (overall + each level)"
  for split_spec in "${PASSK_SPLITS[@]}"; do
    IFS='|' read -r split_name split_levels _ out4 title <<<"$split_spec"
    if [[ -f "$PASSK_DIR/${out4}.json" ]]; then
      echo "[$(date '+%F %T')] Skipping existing 4-curve output: $PASSK_DIR/${out4}.json"
      continue
    fi
    eval_passk_four_curves "$split_name" "$split_levels" "$out4" "$title"
  done
  mark_stage_done "04_eval_base_e2h_uft_blocksworld_v2"
  mark_stage_done "05_eval_add_no_curr_blocksworld_v2"
fi

if stage_done "05_eval_add_no_curr_blocksworld_v2"; then
  echo "[$(date '+%F %T')] Stage 5/5 already done; skipping."
else
  echo "[$(date '+%F %T')] Stage 5/5: Legacy backfill for direct 4-curve figures"
  for split_spec in "${PASSK_SPLITS[@]}"; do
    IFS='|' read -r split_name split_levels _ out4 title <<<"$split_spec"
    if [[ -f "$PASSK_DIR/${out4}.json" ]]; then
      continue
    fi
    eval_passk_four_curves "$split_name" "$split_levels" "$out4" "$title"
  done
  mark_stage_done "05_eval_add_no_curr_blocksworld_v2"
fi

echo "[$(date '+%F %T')] all_block_world pipeline finished successfully."
echo "Key outputs (overall):"
echo "  $PASSK_DIR/passk_blocksworld_4curves.json"
echo "  $PASSK_DIR/passk_blocksworld_4curves.csv"
echo "  $PASSK_DIR/passk_blocksworld_4curves.png"
echo "Per-level outputs:"
for lvl in 0 1 2 3 4; do
  echo "  $PASSK_DIR/passk_blocksworld_level${lvl}_4curves.json"
done
