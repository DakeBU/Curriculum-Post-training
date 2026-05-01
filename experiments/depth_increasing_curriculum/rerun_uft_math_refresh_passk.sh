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

TRAIN_GPU_IDS_STR="${TRAIN_GPU_IDS_STR:-0,5,6,7}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"

MODEL_KEY="${MODEL_KEY:-qwen1.5b}"
TASK_KEY="math"
CURRICULUM_SCHEDULE="cosine"

UFT_RUN_NAME="${UFT_RUN_NAME:-qwen1.5b_math_uft_cosine_rerun}"
UFT_OUTPUT_DIR="${UFT_OUTPUT_DIR:-$PROJECT_ROOT/outputs/${UFT_RUN_NAME}}"
UFT_LOG_FILE="${UFT_LOG_FILE:-$PROJECT_ROOT/outputs/${UFT_RUN_NAME}.log}"

PASSK_DIR="${PASSK_DIR:-$PROJECT_ROOT/outputs/passk_math_compare}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"

TP_SIZE="${TP_SIZE:-4}"
TEST_SIZE="${TEST_SIZE:-1024}"
SEED="${SEED:-42}"
KS_STR="${KS_STR:-1 2 4 8 16 32 64 128 256}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-256}"

IFS=',' read -r -a RUN_GPU_IDS <<<"$TRAIN_GPU_IDS_STR"
if [[ "${#RUN_GPU_IDS[@]}" -lt 2 ]]; then
  echo "ERROR: TRAIN_GPU_IDS_STR must include >=2 GPUs (1 for vLLM + >=1 for training)." >&2
  exit 1
fi
VLLM_GPU_ID="${VLLM_GPU_ID:-${RUN_GPU_IDS[0]}}"
TRAIN_WORKER_GPU_IDS_STR="${TRAIN_WORKER_GPU_IDS_STR:-$(IFS=','; echo "${RUN_GPU_IDS[*]:1}")}"
IFS=',' read -r -a TRAIN_WORKER_GPU_IDS <<<"$TRAIN_WORKER_GPU_IDS_STR"
if [[ "${#TRAIN_WORKER_GPU_IDS[@]}" -lt 1 ]]; then
  echo "ERROR: TRAIN_WORKER_GPU_IDS_STR resolved empty." >&2
  exit 1
fi
TRAIN_NUM_PROCESSES="${TRAIN_NUM_PROCESSES:-${#TRAIN_WORKER_GPU_IDS[@]}}"

mkdir -p "$PASSK_DIR"
mkdir -p "$(dirname "$UFT_LOG_FILE")"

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

replace_uft_curve() {
  local existing_json="$1"
  local output_prefix="$2"
  local title="$3"
  local levels="$4"

  if [[ ! -f "$existing_json" ]]; then
    echo "[$(date '+%F %T')] Skip missing file: $existing_json"
    return 0
  fi

  echo "[$(date '+%F %T')] Refreshing UFT curve in $(basename "$existing_json")"
  wait_for_gpus "$TRAIN_GPU_IDS_STR" "$MIN_FREE_MIB"
  CUDA_VISIBLE_DEVICES="$TRAIN_GPU_IDS_STR" python scripts/eval_add_curve_passk.py \
    --task math \
    --base_model_path "$BASE_MODEL_PATH" \
    --existing_json "$existing_json" \
    --output_dir "$PASSK_DIR" \
    --output_prefix "$output_prefix" \
    --title "$title" \
    --new_curve_label "Hint-Decreasing Curriculum" \
    --new_adapter_path "$UFT_OUTPUT_DIR" \
    --ks $KS_STR \
    --max_k 256 \
    --tensor_parallel_size "$TP_SIZE" \
    --seed "$SEED" \
    --test_size "$TEST_SIZE" \
    --test_levels $levels \
    --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION" \
    --max_num_seqs "$MAX_NUM_SEQS" \
    --max_num_batched_tokens "$MAX_NUM_BATCHED_TOKENS" \
    --max_completion_tokens "$MAX_COMPLETION_TOKENS"
}

echo "[$(date '+%F %T')] Step 1/2: Rerun UFT training on Math with GPUs $TRAIN_GPU_IDS_STR"
wait_for_gpus "$TRAIN_GPU_IDS_STR" "$MIN_FREE_MIB"
GPU_IDS_STR="$TRAIN_GPU_IDS_STR" \
VLLM_GPU_ID="$VLLM_GPU_ID" \
TRAIN_GPU_IDS_STR="$TRAIN_WORKER_GPU_IDS_STR" \
TRAIN_NUM_PROCESSES="$TRAIN_NUM_PROCESSES" \
MIN_FREE_MIB="$MIN_FREE_MIB" \
MODEL_KEY="$MODEL_KEY" \
TASK_KEY="$TASK_KEY" \
CURRICULUM_SCHEDULE="$CURRICULUM_SCHEDULE" \
RUN_NAME="$UFT_RUN_NAME" \
OUTPUT_DIR="$UFT_OUTPUT_DIR" \
UFT_LOWER_PROB=0.05 \
UFT_UPPER_PROB=0.95 \
UFT_NUM_SLICES=5 \
UFT_SFT_LOSS_COEF=0.001 \
UFT_ENTROPY_COEFF=0.0 \
EVAL_TP_SIZE="$TP_SIZE" \
LOG_FILE="$UFT_LOG_FILE" \
bash "$PROJECT_ROOT/uft_screen.sh"

echo "[$(date '+%F %T')] Step 2/2: Replace old UFT curves in passk_math_compare"
replace_uft_curve "$PASSK_DIR/passk_math_trivial_1_e2h_vs_uft_vs_base.json" "passk_math_trivial_1_e2h_vs_uft_vs_base" "Trivial (1) Math pass@K Comparison" "0"
replace_uft_curve "$PASSK_DIR/passk_math_trivial_1_4curves.json" "passk_math_trivial_1_4curves" "Trivial (1) Math pass@K Comparison" "0"

replace_uft_curve "$PASSK_DIR/passk_math_easy_2_e2h_vs_uft_vs_base.json" "passk_math_easy_2_e2h_vs_uft_vs_base" "Easy (2) Math pass@K Comparison" "1"
replace_uft_curve "$PASSK_DIR/passk_math_easy_2_4curves.json" "passk_math_easy_2_4curves" "Easy (2) Math pass@K Comparison" "1"

replace_uft_curve "$PASSK_DIR/passk_math_medium_3_e2h_vs_uft_vs_base.json" "passk_math_medium_3_e2h_vs_uft_vs_base" "Medium (3) Math pass@K Comparison" "2"
replace_uft_curve "$PASSK_DIR/passk_math_medium_3_4curves.json" "passk_math_medium_3_4curves" "Medium (3) Math pass@K Comparison" "2"

replace_uft_curve "$PASSK_DIR/passk_math_hard_4_e2h_vs_uft_vs_base.json" "passk_math_hard_4_e2h_vs_uft_vs_base" "Hard (4) Math pass@K Comparison" "3"
replace_uft_curve "$PASSK_DIR/passk_math_hard_4_4curves.json" "passk_math_hard_4_4curves" "Hard (4) Math pass@K Comparison" "3"

replace_uft_curve "$PASSK_DIR/passk_math_ood_5_e2h_vs_uft_vs_base.json" "passk_math_ood_5_e2h_vs_uft_vs_base" "OOD (5) Math pass@K Comparison" "4"
replace_uft_curve "$PASSK_DIR/passk_math_ood_5_4curves.json" "passk_math_ood_5_4curves" "OOD (5) Math pass@K Comparison" "4"

replace_uft_curve "$PASSK_DIR/passk_math_e2h_vs_uft_vs_base.json" "passk_math_e2h_vs_uft_vs_base" "Math pass@K Comparison" "0 1 2 3 4"
replace_uft_curve "$PASSK_DIR/passk_math_4curves.json" "passk_math_4curves" "Math pass@K Comparison" "0 1 2 3 4"

echo "[$(date '+%F %T')] Done. Updated files under: $PASSK_DIR"
