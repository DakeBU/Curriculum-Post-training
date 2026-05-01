#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

TASK="${TASK:-countdown}"
NEW_ALGO="${NEW_ALGO:-no_curriculum}"
GPU_IDS_STR="${GPU_IDS_STR:-1,2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"
TP_SIZE="${TP_SIZE:-2}"
SPLITS_MODE="${SPLITS_MODE:-auto}"         # auto|one|all
STRICT_SPLITS="${STRICT_SPLITS:-1}"        # 1: fail on missing split baseline json
AUTO_BUILD_MISSING_BASELINES="${AUTO_BUILD_MISSING_BASELINES:-0}"  # 1: run eval_and_plot_passk.py
SEED="${SEED:-42}"
TEST_SIZE="${TEST_SIZE:-1024}"
TEST_LEVELS="${TEST_LEVELS:-0 1 2 3 4}"
KS_STR="${KS_STR:-1 2 4 8 16 32 64 128 256}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
EXISTING_JSON="${EXISTING_JSON:-$PROJECT_ROOT/outputs/passk_countdown_compare/passk_countdown_e2h_vs_uft_vs_base.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/passk_countdown_compare}"
NO_CURR_ADAPTER_PATH="${NO_CURR_ADAPTER_PATH:-$PROJECT_ROOT/outputs/Qwen-1.5B_Countdown_balanced}"
NO_CURR_LOG="${NO_CURR_LOG:-$PROJECT_ROOT/outputs/no_curriculum_countdown.log}"
E2H_ADAPTER_PATH="${E2H_ADAPTER_PATH:-$PROJECT_ROOT/outputs/Qwen-1.5B_Countdown_cosine}"
UFT_ADAPTER_PATH="${UFT_ADAPTER_PATH:-$PROJECT_ROOT/outputs/qwen1.5b_countdown_uft_cosine}"

ENV_ACTIVATE="${ENV_ACTIVATE:-${CONDA_PREFIX:-$HOME/miniconda3/envs/curriculum}/bin/activate}"
if [[ ! -f "$ENV_ACTIVATE" ]]; then
  echo "ERROR: ENV_ACTIVATE not found: $ENV_ACTIVATE" >&2
  exit 1
fi
source "$ENV_ACTIVATE"

has_rg() {
  command -v rg >/dev/null 2>&1
}

match_file() {
  local pattern="$1"
  local file="$2"
  if has_rg; then
    rg -q "$pattern" "$file"
  else
    grep -E -q "$pattern" "$file"
  fi
}

if [[ "$NEW_ALGO" != "no_curriculum" ]]; then
  echo "for now NEW_ALGO supports only no_curriculum" >&2
  exit 1
fi

if [[ ! -d "$NO_CURR_ADAPTER_PATH" ]]; then
  echo "no curriculum adapter path not found: $NO_CURR_ADAPTER_PATH" >&2
  exit 1
fi

echo "[$(date '+%F %T')] Waiting no_curriculum training to finish..."
while true; do
  if [[ -f "$NO_CURR_LOG" ]] && match_file "Training finished; stopping vLLM server" "$NO_CURR_LOG"; then
    break
  fi
  sleep "$CHECK_INTERVAL_SEC"
done
echo "[$(date '+%F %T')] no_curriculum training finished."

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

wait_for_gpus "$GPU_IDS_STR" "$MIN_FREE_MIB"

build_missing_baseline() {
  local existing_json="$1"
  local output_prefix="$2"
  local title="$3"
  local levels="$4"

  echo "[$(date '+%F %T')] Building missing baseline json: $existing_json"
  wait_for_gpus "$GPU_IDS_STR" "$MIN_FREE_MIB"
  CUDA_VISIBLE_DEVICES="$GPU_IDS_STR" python scripts/eval_and_plot_passk.py \
    --task "$TASK" \
    --base_model_path "$BASE_MODEL_PATH" \
    --e2h_adapter_path "$E2H_ADAPTER_PATH" \
    --uft_adapter_path "$UFT_ADAPTER_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --output_prefix "$output_prefix" \
    --title "$title" \
    --ks $KS_STR \
    --max_k 256 \
    --tensor_parallel_size "$TP_SIZE" \
    --seed "$SEED" \
    --test_size "$TEST_SIZE" \
    --test_levels $levels \
    --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION" \
    --max_num_seqs "$MAX_NUM_SEQS" \
    --max_num_batched_tokens "$MAX_NUM_BATCHED_TOKENS" \
    --max_completion_tokens 256
}

run_add_curve() {
  local existing_json="$1"
  local output_prefix="$2"
  local title="$3"
  local levels="$4"
  local three_prefix="$5"

  if [[ ! -f "$existing_json" ]]; then
    if [[ "$AUTO_BUILD_MISSING_BASELINES" == "1" ]]; then
      build_missing_baseline "$existing_json" "$three_prefix" "$title" "$levels"
    fi
  fi
  if [[ ! -f "$existing_json" ]]; then
    if [[ "$STRICT_SPLITS" == "1" ]]; then
      echo "missing baseline json: $existing_json" >&2
      echo "Hint: set AUTO_BUILD_MISSING_BASELINES=1 or run test_passk.sh first." >&2
      exit 1
    fi
    echo "[$(date '+%F %T')] Skip missing split baseline: $existing_json"
    return 0
  fi

  echo "[$(date '+%F %T')] Add No-Curriculum curve -> $output_prefix"
  wait_for_gpus "$GPU_IDS_STR" "$MIN_FREE_MIB"
  CUDA_VISIBLE_DEVICES="$GPU_IDS_STR" python scripts/eval_add_curve_passk.py \
    --task "$TASK" \
    --base_model_path "$BASE_MODEL_PATH" \
    --existing_json "$existing_json" \
    --output_dir "$OUTPUT_DIR" \
    --output_prefix "$output_prefix" \
    --title "$title" \
    --new_curve_label "No-Curriculum" \
    --new_adapter_path "$NO_CURR_ADAPTER_PATH" \
    --ks $KS_STR \
    --max_k 256 \
    --tensor_parallel_size "$TP_SIZE" \
    --test_size "$TEST_SIZE" \
    --test_levels $levels \
    --seed "$SEED" \
    --gpu_memory_utilization "$GPU_MEMORY_UTILIZATION" \
    --max_num_seqs "$MAX_NUM_SEQS" \
    --max_num_batched_tokens "$MAX_NUM_BATCHED_TOKENS" \
    --max_completion_tokens 256
}

if [[ "$SPLITS_MODE" == "auto" ]]; then
  if [[ "$TASK" == "countdown" ]]; then
    SPLITS_MODE="all"
  else
    SPLITS_MODE="one"
  fi
fi

if [[ "$SPLITS_MODE" == "one" && ! -f "$EXISTING_JSON" ]]; then
  echo "existing json not found: $EXISTING_JSON" >&2
  exit 1
fi

echo "[$(date '+%F %T')] Start add-curve evaluation and merge. mode=${SPLITS_MODE}"
if [[ "$SPLITS_MODE" == "all" && "$TASK" == "countdown" ]]; then
  run_add_curve \
    "$OUTPUT_DIR/passk_countdown_trivial_2_e2h_vs_uft_vs_base.json" \
    "passk_countdown_trivial_2_4curves" \
    "Trivial (2) Countdown pass@K Comparison" \
    "0" \
    "passk_countdown_trivial_2_e2h_vs_uft_vs_base"
  run_add_curve \
    "$OUTPUT_DIR/passk_countdown_easy_3_e2h_vs_uft_vs_base.json" \
    "passk_countdown_easy_3_4curves" \
    "Easy (3) Countdown pass@K Comparison" \
    "1" \
    "passk_countdown_easy_3_e2h_vs_uft_vs_base"
  run_add_curve \
    "$OUTPUT_DIR/passk_countdown_medium_4_e2h_vs_uft_vs_base.json" \
    "passk_countdown_medium_4_4curves" \
    "Medium (4) Countdown pass@K Comparison" \
    "2" \
    "passk_countdown_medium_4_e2h_vs_uft_vs_base"
  run_add_curve \
    "$OUTPUT_DIR/passk_countdown_hard_5_e2h_vs_uft_vs_base.json" \
    "passk_countdown_hard_5_4curves" \
    "Hard (5) Countdown pass@K Comparison" \
    "3" \
    "passk_countdown_hard_5_e2h_vs_uft_vs_base"
  run_add_curve \
    "$OUTPUT_DIR/passk_countdown_ood_6_e2h_vs_uft_vs_base.json" \
    "passk_countdown_ood_6_4curves" \
    "OOD (6) Countdown pass@K Comparison" \
    "4" \
    "passk_countdown_ood_6_e2h_vs_uft_vs_base"
  run_add_curve \
    "$OUTPUT_DIR/passk_countdown_e2h_vs_uft_vs_base.json" \
    "passk_countdown_4curves" \
    "Countdown pass@K Comparison" \
    "0 1 2 3 4" \
    "passk_countdown_e2h_vs_uft_vs_base"
else
  run_add_curve \
    "$EXISTING_JSON" \
    "passk_${TASK}_4curves" \
    "${TASK^} pass@K Comparison" \
    "$TEST_LEVELS" \
    "passk_${TASK}_e2h_vs_uft_vs_base"
fi

echo "[$(date '+%F %T')] Done."
