#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

TASK="${TASK:-countdown}"
GPU_IDS_STR="${GPU_IDS_STR:-1,2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"
TP_SIZE="${TP_SIZE:-2}"
SEED="${SEED:-42}"
TEST_SIZE="${TEST_SIZE:-1024}"
KS_STR="${KS_STR:-1 2 4 8 16 32 64 128 256}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"

case "$TASK" in
  countdown)
    E2H_ADAPTER_PATH="${E2H_ADAPTER_PATH:-$PROJECT_ROOT/outputs/Qwen-1.5B_Countdown_cosine}"
    UFT_ADAPTER_PATH="${UFT_ADAPTER_PATH:-$PROJECT_ROOT/outputs/qwen1.5b_countdown_uft_cosine}"
    NO_CURR_ADAPTER_PATH="${NO_CURR_ADAPTER_PATH:-$PROJECT_ROOT/outputs/Qwen-1.5B_Countdown_balanced}"
    OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/passk_countdown_compare}"
    ;;
  math)
    E2H_ADAPTER_PATH="${E2H_ADAPTER_PATH:-$PROJECT_ROOT/outputs/Qwen-1.5B_Math_cosine}"
    UFT_ADAPTER_PATH="${UFT_ADAPTER_PATH:-$PROJECT_ROOT/outputs/qwen1.5b_math_uft_cosine}"
    NO_CURR_ADAPTER_PATH="${NO_CURR_ADAPTER_PATH:-$PROJECT_ROOT/outputs/Qwen-1.5B_Math_balanced}"
    OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/passk_math_compare}"
    ;;
  *)
    echo "Unsupported TASK=$TASK. Supported: countdown, math" >&2
    exit 1
    ;;
esac

GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-256}"

ENV_ACTIVATE="${ENV_ACTIVATE:-${CONDA_PREFIX:-$HOME/miniconda3/envs/curriculum}/bin/activate}"
if [[ ! -f "$ENV_ACTIVATE" ]]; then
  echo "ERROR: ENV_ACTIVATE not found: $ENV_ACTIVATE" >&2
  exit 1
fi
source "$ENV_ACTIVATE"

for required_path in "$BASE_MODEL_PATH" "$E2H_ADAPTER_PATH" "$UFT_ADAPTER_PATH" "$NO_CURR_ADAPTER_PATH"; do
  if [[ ! -e "$required_path" ]]; then
    echo "required path not found: $required_path" >&2
    exit 1
  fi
done

mkdir -p "$OUTPUT_DIR"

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
    sleep "$CHECK_INTERVAL_SEC"
  done
}

run_one_split() {
  local split_tag="$1"
  local split_title="$2"
  local split_levels="$3"
  local prefix_three
  local prefix_four

  if [[ "$split_tag" == "overall" ]]; then
    prefix_three="passk_${TASK}_e2h_vs_uft_vs_base"
    prefix_four="passk_${TASK}_4curves"
  else
    prefix_three="passk_${TASK}_${split_tag}_e2h_vs_uft_vs_base"
    prefix_four="passk_${TASK}_${split_tag}_4curves"
  fi

  echo "[$(date '+%F %T')] Running split: ${split_tag}; levels=${split_levels}"
  wait_for_gpus "$GPU_IDS_STR" "$MIN_FREE_MIB"

  CUDA_VISIBLE_DEVICES="$GPU_IDS_STR" python scripts/eval_and_plot_passk.py \
    --task "$TASK" \
    --base_model_path "$BASE_MODEL_PATH" \
    --e2h_adapter_path "$E2H_ADAPTER_PATH" \
    --uft_adapter_path "$UFT_ADAPTER_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --output_prefix "$prefix_three" \
    --title "$split_title" \
    --ks $KS_STR \
    --max_k 256 \
    --tensor_parallel_size "$TP_SIZE" \
    --seed "$SEED" \
    --test_size "$TEST_SIZE" \
    --test_levels $split_levels \
    --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION" \
    --max_num_seqs "$MAX_NUM_SEQS" \
    --max_num_batched_tokens "$MAX_NUM_BATCHED_TOKENS" \
    --max_completion_tokens "$MAX_COMPLETION_TOKENS"

  wait_for_gpus "$GPU_IDS_STR" "$MIN_FREE_MIB"
  CUDA_VISIBLE_DEVICES="$GPU_IDS_STR" python scripts/eval_add_curve_passk.py \
    --task "$TASK" \
    --base_model_path "$BASE_MODEL_PATH" \
    --existing_json "$OUTPUT_DIR/${prefix_three}.json" \
    --output_dir "$OUTPUT_DIR" \
    --output_prefix "$prefix_four" \
    --title "$split_title" \
    --new_curve_label "No-Curriculum" \
    --new_adapter_path "$NO_CURR_ADAPTER_PATH" \
    --ks $KS_STR \
    --max_k 256 \
    --tensor_parallel_size "$TP_SIZE" \
    --seed "$SEED" \
    --test_size "$TEST_SIZE" \
    --test_levels $split_levels \
    --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION" \
    --max_num_seqs "$MAX_NUM_SEQS" \
    --max_num_batched_tokens "$MAX_NUM_BATCHED_TOKENS" \
    --max_completion_tokens "$MAX_COMPLETION_TOKENS"
}

case "$TASK" in
  countdown)
    run_one_split "trivial_2" "Trivial (2) Countdown pass@K Comparison" "0"
    run_one_split "easy_3" "Easy (3) Countdown pass@K Comparison" "1"
    run_one_split "medium_4" "Medium (4) Countdown pass@K Comparison" "2"
    run_one_split "hard_5" "Hard (5) Countdown pass@K Comparison" "3"
    run_one_split "ood_6" "OOD (6) Countdown pass@K Comparison" "4"
    run_one_split "overall" "Countdown pass@K Comparison" "0 1 2 3 4"
    ;;
  math)
    run_one_split "trivial_1" "Trivial (1) Math pass@K Comparison" "0"
    run_one_split "easy_2" "Easy (2) Math pass@K Comparison" "1"
    run_one_split "medium_3" "Medium (3) Math pass@K Comparison" "2"
    run_one_split "hard_4" "Hard (4) Math pass@K Comparison" "3"
    run_one_split "ood_5" "OOD (5) Math pass@K Comparison" "4"
    run_one_split "overall" "Math pass@K Comparison" "0 1 2 3 4"
    ;;
esac

echo "[$(date '+%F %T')] Done. Files are in: $OUTPUT_DIR"
