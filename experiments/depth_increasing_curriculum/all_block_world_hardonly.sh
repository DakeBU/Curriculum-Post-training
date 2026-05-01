#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

export LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/outputs/all_block_world_hardonly.log}"
export INNER_LOG_FILE="${INNER_LOG_FILE:-$PROJECT_ROOT/outputs/all_block_world_hardonly_inner.log}"
export STATE_DIR="${STATE_DIR:-$PROJECT_ROOT/outputs/.all_block_world_hardonly_state}"
export PASSK_DIR="${PASSK_DIR:-$PROJECT_ROOT/outputs/passk_blocksworld_compare_hardonly}"

export E2H_CURRICULUM_SCHEDULE="${E2H_CURRICULUM_SCHEDULE:-gaussian}"
export UFT_HINT_CURRICULUM_SCHEDULE="${UFT_HINT_CURRICULUM_SCHEDULE:-cosine}"
export UFT_BASE_SAMPLER_SCHEDULE="${UFT_BASE_SAMPLER_SCHEDULE:-natural}"
export NO_CURR_SAMPLER_SCHEDULE="${NO_CURR_SAMPLER_SCHEDULE:-natural}"

export E2H_TRAIN_LEVELS="${E2H_TRAIN_LEVELS:-0 1 2 3 4}"
export UFT_TRAIN_LEVELS="${UFT_TRAIN_LEVELS:-4}"
export NO_CURR_TRAIN_LEVELS="${NO_CURR_TRAIN_LEVELS:-4}"
export NO_CURR_CURVE_LABEL="${NO_CURR_CURVE_LABEL:-No-Curriculum (Hard-only)}"

export E2H_OUTPUT_DIR="${E2H_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Blocksworld_e2h_gaussian_alllevels_hardref}"
export UFT_OUTPUT_DIR="${UFT_OUTPUT_DIR:-$PROJECT_ROOT/outputs/qwen1.5b_blocksworld_uft_level4_hintdec_hardref}"
export NO_CURR_OUTPUT_DIR="${NO_CURR_OUTPUT_DIR:-$PROJECT_ROOT/outputs/Qwen-1.5B_Blocksworld_no_curriculum_level4_hardref}"

export E2H_RUN_NAME="${E2H_RUN_NAME:-qwen1.5b_blocksworld_e2h_gaussian_alllevels_hardref}"
export UFT_RUN_NAME="${UFT_RUN_NAME:-qwen1.5b_blocksworld_uft_level4_hintdec_hardref}"
export NO_CURR_RUN_NAME="${NO_CURR_RUN_NAME:-qwen1.5b_blocksworld_no_curriculum_level4_hardref}"
export WANDB_GROUP_NAME="${WANDB_GROUP_NAME:-qwen1.5b_blocksworld_hardonly_compare}"

export TRAIN_MAX_STEPS="${TRAIN_MAX_STEPS:-1200}"
export BLOCKSWORLD_TRAIN_MAX_COMPLETION_LENGTH="${BLOCKSWORLD_TRAIN_MAX_COMPLETION_LENGTH:-512}"
export PASSK_MAX_COMPLETION_TOKENS="${PASSK_MAX_COMPLETION_TOKENS:-512}"
export PASSK_MAX_NUM_SEQS="${PASSK_MAX_NUM_SEQS:-32}"
export PASSK_MAX_BATCHED_TOKENS="${PASSK_MAX_BATCHED_TOKENS:-4096}"
export TRAIN_VLLM_GPU_MEMORY_UTILIZATION="${TRAIN_VLLM_GPU_MEMORY_UTILIZATION:-0.25}"
export PASSK_GPU_MEM_UTIL="${PASSK_GPU_MEM_UTIL:-0.78}"

export UFT_NUM_SLICES="${UFT_NUM_SLICES:-8}"
export UFT_LOWER_PROB="${UFT_LOWER_PROB:-0.05}"
export UFT_UPPER_PROB="${UFT_UPPER_PROB:-0.95}"
export UFT_SFT_LOSS_COEF="${UFT_SFT_LOSS_COEF:-0.001}"
export UFT_ENTROPY_COEFF="${UFT_ENTROPY_COEFF:-0.0}"

echo "[$(date '+%F %T')] Launching Blocksworld hard-only baseline pipeline"
echo "  E2H_TRAIN_LEVELS=$E2H_TRAIN_LEVELS"
echo "  UFT_TRAIN_LEVELS=$UFT_TRAIN_LEVELS"
echo "  NO_CURR_TRAIN_LEVELS=$NO_CURR_TRAIN_LEVELS"
echo "  PASSK_DIR=$PASSK_DIR"
echo "  STATE_DIR=$STATE_DIR"

exec bash "$PROJECT_ROOT/all_block_world_paper.sh"
