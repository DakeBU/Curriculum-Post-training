#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# ============================================================
# User configuration — adjust these paths for your environment
# ============================================================
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
E2H_ADAPTER_PATH="${E2H_ADAPTER_PATH:-$PROJECT_ROOT/outputs/Qwen-1.5B_Countdown_cosine}"
UFT_ADAPTER_PATH="${UFT_ADAPTER_PATH:-$PROJECT_ROOT/outputs/qwen1.5b_countdown_uft_cosine}"
PASSK_OUT_DIR="${PASSK_OUT_DIR:-$PROJECT_ROOT/outputs/passk_countdown_compare}"
PASSK_LOG="${PASSK_OUT_DIR}/passk_eval_run.log"
NO_CURR_LOG="${NO_CURR_LOG:-$PROJECT_ROOT/outputs/no_curriculum_countdown.log}"

mkdir -p "$PASSK_OUT_DIR"
mkdir -p "$PROJECT_ROOT/outputs"

{
    echo "[$(date '+%F %T')] Starting full pass@K evaluation on GPUs 1,2,3,4"
    echo "[$(date '+%F %T')] Output dir: $PASSK_OUT_DIR"
} | tee -a "$PASSK_LOG"

set -o pipefail
CUDA_VISIBLE_DEVICES=1,2,3,4 python scripts/eval_and_plot_passk.py \
    --base_model_path "$BASE_MODEL_PATH" \
    --e2h_adapter_path "$E2H_ADAPTER_PATH" \
    --uft_adapter_path "$UFT_ADAPTER_PATH" \
    --output_dir "$PASSK_OUT_DIR" \
    --ks 1 2 4 8 16 32 64 128 256 \
    --max_k 256 \
    --tensor_parallel_size 4 \
    --max_completion_tokens 256 \
    --test_size 1024 \
    --test_levels 0 1 2 3 4 \
    --gpu_memory_utilization 0.82 \
    --max_num_seqs 128 \
    --max_num_batched_tokens 8192 \
    2>&1 | tee -a "$PASSK_LOG"
PASSK_EXIT=${PIPESTATUS[0]}
set +o pipefail

if [[ $PASSK_EXIT -ne 0 ]]; then
    echo "[$(date '+%F %T')] pass@K evaluation failed with exit code $PASSK_EXIT" | tee -a "$PASSK_LOG"
    exit $PASSK_EXIT
fi

echo "[$(date '+%F %T')] pass@K evaluation finished successfully." | tee -a "$PASSK_LOG"

if screen -ls | grep -q '\.no_curriculum_countdown[[:space:]]'; then
    echo "[$(date '+%F %T')] Screen no_curriculum_countdown already exists; skipping auto-launch." | tee -a "$PASSK_LOG"
    exit 0
fi

{
    echo "[$(date '+%F %T')] Launching no-curriculum training screen: no_curriculum_countdown"
    echo "[$(date '+%F %T')] Training log: $NO_CURR_LOG"
} | tee -a "$PASSK_LOG"

screen -dmS no_curriculum_countdown bash -lc "
cd $PROJECT_ROOT
GPU_IDS_STR=0,1,2,3,4,5,6,7 MIN_FREE_MIB=70000 bash no_curriculum_screen.sh >> '$NO_CURR_LOG' 2>&1
"

echo "[$(date '+%F %T')] no_curriculum_countdown screen started." | tee -a "$PASSK_LOG"
