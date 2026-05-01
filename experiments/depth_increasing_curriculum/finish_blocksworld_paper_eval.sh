#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

ENV_ACTIVATE="${ENV_ACTIVATE:-${CONDA_PREFIX:-$HOME/miniconda3/envs/curriculum}/bin/activate}"
source "$ENV_ACTIVATE"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
E2H_ADAPTER_PATH="${E2H_ADAPTER_PATH:-$PROJECT_ROOT/outputs/Qwen-1.5B_Blocksworld_gaussian_paper}"
UFT_ADAPTER_PATH="${UFT_ADAPTER_PATH:-$PROJECT_ROOT/outputs/qwen1.5b_blocksworld_uft_stepwise_paper}"
NO_CURR_ADAPTER_PATH="${NO_CURR_ADAPTER_PATH:-$PROJECT_ROOT/outputs/Qwen-1.5B_Blocksworld_natural_paper}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs/passk_blocksworld_compare_paper}"
STATE_DIR="${STATE_DIR:-$PROJECT_ROOT/outputs/.all_block_world_paper_state}"

MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
PASSK_TP_SIZE="${PASSK_TP_SIZE:-2}"
PASSK_TEST_SIZE="${PASSK_TEST_SIZE:-482}"
PASSK_GPU_MEM_UTIL="${PASSK_GPU_MEM_UTIL:-0.78}"
PASSK_MAX_NUM_SEQS="${PASSK_MAX_NUM_SEQS:-32}"
PASSK_MAX_BATCHED_TOKENS="${PASSK_MAX_BATCHED_TOKENS:-4096}"
PASSK_MAX_COMPLETION_TOKENS="${PASSK_MAX_COMPLETION_TOKENS:-512}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-30}"

mkdir -p "$OUTPUT_DIR" "$STATE_DIR"

pick_idle_test_gpus() {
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
    if (( ${#idle_gpu_ids[@]} >= PASSK_TP_SIZE )); then
      IFS=','; echo "${idle_gpu_ids[*]:0:PASSK_TP_SIZE}"
      return
    fi
    echo "[$(date '+%F %T')] Waiting for ${PASSK_TP_SIZE} idle GPUs with free >= ${MIN_FREE_MIB} MiB ..."
    nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits || true
    sleep "$CHECK_INTERVAL_SEC"
  done
}

cleanup_stale_evals() {
  pkill -u "$USER" -f 'scripts/eval_and_plot_passk.py.*passk_blocksworld_.*paper' 2>/dev/null || true
  pkill -u "$USER" -f 'scripts/eval_add_curve_passk.py.*passk_blocksworld_.*paper' 2>/dev/null || true
  sleep 2
}

run_four_curve() {
  local split_levels="$1"
  local output_prefix="$2"
  local title="$3"
  local gpu_ids="$4"
  read -r -a levels_arr <<<"$split_levels"
  CUDA_VISIBLE_DEVICES="$gpu_ids" \
  python "$PROJECT_ROOT/scripts/eval_and_plot_passk.py" \
    --task blocksworld \
    --base_model_path "$BASE_MODEL_PATH" \
    --e2h_adapter_path "$E2H_ADAPTER_PATH" \
    --uft_adapter_path "$UFT_ADAPTER_PATH" \
    --no_curr_adapter_path "$NO_CURR_ADAPTER_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --output_prefix "$output_prefix" \
    --title "$title" \
    --no_curr_curve_label "No-Curriculum" \
    --ks 1 2 4 8 16 32 64 128 256 \
    --max_k 256 \
    --tensor_parallel_size "$PASSK_TP_SIZE" \
    --test_size "$PASSK_TEST_SIZE" \
    --test_levels "${levels_arr[@]}" \
    --temperature 0.7 \
    --top_p 0.9 \
    --top_k 50 \
    --seed 42 \
    --gpu_memory_utilization "$PASSK_GPU_MEM_UTIL" \
    --max_num_seqs "$PASSK_MAX_NUM_SEQS" \
    --max_num_batched_tokens "$PASSK_MAX_BATCHED_TOKENS" \
    --max_completion_tokens "$PASSK_MAX_COMPLETION_TOKENS"
}

SPLITS=(
  "all|0 1 2 3 4|passk_blocksworld_4curves|Blocksworld pass@K Comparison (All Levels)"
  "level0|0|passk_blocksworld_level0_4curves|Blocksworld pass@K Comparison (Level 0)"
  "level1|1|passk_blocksworld_level1_4curves|Blocksworld pass@K Comparison (Level 1)"
  "level2|2|passk_blocksworld_level2_4curves|Blocksworld pass@K Comparison (Level 2)"
  "level3|3|passk_blocksworld_level3_4curves|Blocksworld pass@K Comparison (Level 3)"
  "level4|4|passk_blocksworld_level4_4curves|Blocksworld pass@K Comparison (Level 4)"
)

cleanup_stale_evals

for spec in "${SPLITS[@]}"; do
  IFS='|' read -r split_name split_levels out4 title <<<"$spec"
  if [[ -f "$OUTPUT_DIR/${out4}.json" ]]; then
    echo "[$(date '+%F %T')] 4-curve exists: $out4"
    continue
  fi
  TEST_GPU_IDS="${TEST_GPU_IDS:-$(pick_idle_test_gpus)}"
  echo "[$(date '+%F %T')] Running 4-curve split=${split_name} on GPUs ${TEST_GPU_IDS}"
  run_four_curve "$split_levels" "$out4" "$title" "$TEST_GPU_IDS"
done
date '+%F %T' > "$STATE_DIR/04_eval_base_e2h_uft_blocksworld_v2.done"
date '+%F %T' > "$STATE_DIR/05_eval_add_no_curr_blocksworld_v2.done"

echo "[$(date '+%F %T')] Blocksworld paper eval completion finished."
