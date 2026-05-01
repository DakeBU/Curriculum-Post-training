#!/bin/bash
# Correct evaluation script using run.py --eval with different checkpoints
# This uses the library's native evaluation code (scripts/eval.sh)

set -e

OUTPUT_DIR="./eval_results_correct"
mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/evaluation.log"

echo "======================================================================" | tee "$LOG_FILE"
echo "UFT / DFT / RFT Checkpoint Evaluation (Using run.py --eval)" | tee -a "$LOG_FILE"
echo "======================================================================" | tee -a "$LOG_FILE"
echo "Method: python run.py --model {checkpoint} --data countdown --eval" | tee -a "$LOG_FILE"
echo "This matches the library's native evaluation code" | tee -a "$LOG_FILE"
echo "======================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# Function to evaluate one checkpoint
evaluate_checkpoint() {
    local algo=$1
    local step=$2
    local checkpoint_path=$3
    
    echo "Evaluating: $algo Step $step" | tee -a "$LOG_FILE"
    echo "  Checkpoint: $checkpoint_path" | tee -a "$LOG_FILE"
    
    # Use run.py --eval with the checkpoint path as model
    python run.py \
        --algo "$algo" \
        --model "$checkpoint_path" \
        --data countdown \
        --eval \
        --n_gpu 1 \
        --visible-devices "0" \
        2>&1 | tee -a "$LOG_FILE"
    
    echo "✅ Evaluation complete for $algo Step $step" | tee -a "$LOG_FILE"
    echo "" | tee -a "$LOG_FILE"
}

# Checkpoints mapping
CHECKPOINT_BASE="./checkpoints/UFT/countdown-Qwen"

# Define checkpoints
declare -A uft_checkpoints
uft_checkpoints[100]="$CHECKPOINT_BASE/Qwen2.5-0.5B-uft-m3sqsrgm/actor/global_step_100"
uft_checkpoints[200]="$CHECKPOINT_BASE/Qwen2.5-0.5B-uft-m3sqsrgm/actor/global_step_200"
uft_checkpoints[300]="$CHECKPOINT_BASE/Qwen2.5-0.5B-uft-m3sqsrgm/actor/global_step_300"
uft_checkpoints[400]="$CHECKPOINT_BASE/Qwen2.5-0.5B-uft-m3sqsrgm/actor/global_step_400"
uft_checkpoints[500]="$CHECKPOINT_BASE/Qwen2.5-0.5B-uft-m3sqsrgm/actor/global_step_500"

declare -A dft_checkpoints
dft_checkpoints[100]="$CHECKPOINT_BASE/Qwen2.5-0.5B-dft-o5le7mv0/actor/global_step_100"
dft_checkpoints[200]="$CHECKPOINT_BASE/Qwen2.5-0.5B-dft-o5le7mv0/actor/global_step_200"
dft_checkpoints[300]="$CHECKPOINT_BASE/Qwen2.5-0.5B-dft-o5le7mv0/actor/global_step_300"
dft_checkpoints[400]="$CHECKPOINT_BASE/Qwen2.5-0.5B-dft-o5le7mv0/actor/global_step_400"
dft_checkpoints[500]="$CHECKPOINT_BASE/Qwen2.5-0.5B-dft-rj528py9/actor/global_step_500"

declare -A rft_checkpoints
rft_checkpoints[100]="$CHECKPOINT_BASE/Qwen2.5-0.5B-rft-q1hucqaj/actor/global_step_100"
rft_checkpoints[200]="$CHECKPOINT_BASE/Qwen2.5-0.5B-rft-q1hucqaj/actor/global_step_200"
rft_checkpoints[300]="$CHECKPOINT_BASE/Qwen2.5-0.5B-rft-q1hucqaj/actor/global_step_300"
rft_checkpoints[400]="$CHECKPOINT_BASE/Qwen2.5-0.5B-rft-swbyzi6y/actor/global_step_400"
rft_checkpoints[500]="$CHECKPOINT_BASE/Qwen2.5-0.5B-rft-swbyzi6y/actor/global_step_500"

# Evaluate all checkpoints
echo "Starting evaluations..." | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

for step in 100 200 300 400 500; do
    echo "======================================================================" | tee -a "$LOG_FILE"
    echo "STEP $step" | tee -a "$LOG_FILE"
    echo "======================================================================" | tee -a "$LOG_FILE"
    
    # UFT
    if [ -d "${uft_checkpoints[$step]}" ]; then
        evaluate_checkpoint "uft" "$step" "${uft_checkpoints[$step]}"
    else
        echo "⚠️  UFT Step $step checkpoint not found: ${uft_checkpoints[$step]}" | tee -a "$LOG_FILE"
    fi
    
    # DFT
    if [ -d "${dft_checkpoints[$step]}" ]; then
        evaluate_checkpoint "dft" "$step" "${dft_checkpoints[$step]}"
    else
        echo "⚠️  DFT Step $step checkpoint not found: ${dft_checkpoints[$step]}" | tee -a "$LOG_FILE"
    fi
    
    # RFT
    if [ -d "${rft_checkpoints[$step]}" ]; then
        evaluate_checkpoint "rft" "$step" "${rft_checkpoints[$step]}"
    else
        echo "⚠️  RFT Step $step checkpoint not found: ${rft_checkpoints[$step]}" | tee -a "$LOG_FILE"
    fi
    
    echo "" | tee -a "$LOG_FILE"
done

echo "======================================================================" | tee -a "$LOG_FILE"
echo "EVALUATION COMPLETE" | tee -a "$LOG_FILE"
echo "======================================================================" | tee -a "$LOG_FILE"
echo "Log file: $LOG_FILE" | tee -a "$LOG_FILE"
