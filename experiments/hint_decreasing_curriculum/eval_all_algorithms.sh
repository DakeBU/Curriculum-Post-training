#!/bin/bash

# Evaluate UFT, DFT, and RFT checkpoints at steps 100-500 and generate comparison plot
# Uses the library's built-in evaluation code (run.py --eval)

set -e

# Configuration
CHECKPOINT_BASE="./checkpoints/UFT/countdown-Qwen"
DATA_DIR="./data/countdown"
OUTPUT_DIR="./eval_results"
RESULTS_FILE="./eval_results/all_results.csv"
MODEL_SIZE="0.5B"

# Algorithm display names in desired order
declare -A ALGO_DISPLAY_NAMES=(
    ["rft"]="No-Curriculum (RFT)"
    ["dft"]="Depth-Increasing Curriculum (DFT)"
    ["uft"]="Hint-Decreasing Curriculum (UFT)"
)

# Algorithm colors
declare -A ALGO_COLORS=(
    ["rft"]="#1f77b4"
    ["dft"]="#ff7f0e"
    ["uft"]="#2ca02c"
)

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Define checkpoint mappings
declare -A CHECKPOINTS=(
    # UFT
    ["uft-100"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-uft-m3sqsrgm/actor/global_step_100"
    ["uft-200"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-uft-m3sqsrgm/actor/global_step_200"
    ["uft-300"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-uft-m3sqsrgm/actor/global_step_300"
    ["uft-400"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-uft-m3sqsrgm/actor/global_step_400"
    ["uft-500"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-uft-m3sqsrgm/actor/global_step_500"
    
    # DFT
    ["dft-100"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-dft-o5le7mv0/actor/global_step_100"
    ["dft-200"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-dft-o5le7mv0/actor/global_step_200"
    ["dft-300"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-dft-o5le7mv0/actor/global_step_300"
    ["dft-400"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-dft-o5le7mv0/actor/global_step_400"
    ["dft-500"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-dft-rj528py9/actor/global_step_500"
    
    # RFT
    ["rft-100"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-rft-q1hucqaj/actor/global_step_100"
    ["rft-200"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-rft-q1hucqaj/actor/global_step_200"
    ["rft-300"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-rft-q1hucqaj/actor/global_step_300"
    ["rft-400"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-rft-swbyzi6y/actor/global_step_400"
    ["rft-500"]="$CHECKPOINT_BASE/Qwen2.5-0.5B-rft-swbyzi6y/actor/global_step_500"
)

# Initialize results file with display names
echo "Algorithm,Step,Accuracy,Errors_Invalid,Errors_Wrong" > "$RESULTS_FILE"

# Counter for progress
TOTAL=${#CHECKPOINTS[@]}
CURRENT=0

echo "════════════════════════════════════════════════════════════════"
echo "Evaluating Curriculum Algorithms (Qwen2.5-0.5B)"
echo "════════════════════════════════════════════════════════════════"
echo "Total evaluations: $TOTAL"
echo "Results will be saved to: $RESULTS_FILE"
echo ""

# Evaluate each checkpoint
for key in "${!CHECKPOINTS[@]}"; do
    CURRENT=$((CURRENT + 1))
    CHECKPOINT="${CHECKPOINTS[$key]}"
    ALGO=$(echo "$key" | cut -d'-' -f1)
    STEP=$(echo "$key" | cut -d'-' -f2)
    DISPLAY_NAME="${ALGO_DISPLAY_NAMES[$ALGO]}"

    # Check if checkpoint exists
    if [ ! -d "$CHECKPOINT" ]; then
        echo "❌ [$CURRENT/$TOTAL] $ALGO step $STEP - Checkpoint not found: $CHECKPOINT"
        echo "$DISPLAY_NAME,$STEP,ERROR,-,-" >> "$RESULTS_FILE"
        continue
    fi

    echo "📊 [$CURRENT/$TOTAL] Evaluating $ALGO step $STEP..."

    # Run evaluation using the library's eval script
    if python3 run.py \
        --model "Qwen/Qwen2.5-0.5B" \
        --data countdown \
        --algo "$ALGO" \
        --eval \
        --visible-devices 4 \
        2>&1 | grep -q "Global accuracy"; then

        # Extract accuracy from results directory
        RESULT_FILE="./results/Qwen2.5_0_5B/eval_countdown.json"
        if [ -f "$RESULT_FILE" ]; then
            ACCURACY=$(python3 << EOF
import json
try:
    with open('$RESULT_FILE', 'r') as f:
        data = json.load(f)
    countdown = data.get('countdown', {})
    invalid = len(countdown.get('Invalid equation', []))
    wrong = len(countdown.get('Wrong result', []))
    total_test = 1024
    correct = total_test - invalid - wrong
    acc = (correct / total_test) * 100
    print(f"{acc:.2f},{invalid},{wrong}")
except:
    print("ERROR,-,-")
EOF
)
            echo "✅ $ALGO step $STEP: $ACCURACY"
            echo "$DISPLAY_NAME,$STEP,$ACCURACY" >> "$RESULTS_FILE"
        fi
    else
        echo "❌ $ALGO step $STEP - Evaluation failed"
        echo "$DISPLAY_NAME,$STEP,ERROR,-,-" >> "$RESULTS_FILE"
    fi

    # Small delay between evaluations
    sleep 2
done

echo ""
echo "════════════════════════════════════════════════════════════════"
echo "✅ Evaluation Complete!"
echo "📊 Results: $RESULTS_FILE"
echo "════════════════════════════════════════════════════════════════"

# Generate visualization
echo ""
echo "Generating comparison plots..."
python3 << 'PYTHON_EOF'
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Read results
df = pd.read_csv('./eval_results/all_results.csv')

# Algorithm display names in desired order
algo_order = [
    "No-Curriculum (RFT)",
    "Depth-Increasing Curriculum (DFT)",
    "Hint-Decreasing Curriculum (UFT)"
]
algo_colors = {
    "No-Curriculum (RFT)": "#1f77b4",
    "Depth-Increasing Curriculum (DFT)": "#ff7f0e",
    "Hint-Decreasing Curriculum (UFT)": "#2ca02c"
}

# Set up matplotlib for better font rendering
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

# Plot for each algorithm in the specified order
for algo in algo_order:
    data = df[df['Algorithm'] == algo].copy()
    if len(data) > 0:
        data = data.sort_values('Step')
        ax.plot(
            data['Step'], data['Accuracy'],
            marker='o', linewidth=2.5, markersize=8,
            label=algo, color=algo_colors[algo]
        )

# Labels and title with bold font
ax.set_xlabel('Training Step', fontsize=14, fontweight='bold')
ax.set_ylabel('Test Accuracy (%)', fontsize=14, fontweight='bold')
ax.set_title('Test Accuracy Comparison', fontsize=16, fontweight='bold', pad=15)

# Legend with bold font
ax.legend(loc='lower right', fontsize=12, framealpha=0.9, prop={'weight': 'bold'})

# Grid
ax.grid(True, alpha=0.3, linestyle='--')

# X-axis ticks
ax.set_xticks([100, 200, 300, 400, 500])

# Y-axis limits
max_acc = df['Accuracy'].max() if len(df) > 0 else 5
ax.set_ylim(0, max(5, max_acc * 1.1))

plt.tight_layout()
plt.savefig('./eval_results/comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
print("✅ Plot saved to: ./eval_results/comparison.png")

plt.close()

# Print summary
print("\n" + "="*80)
print("EVALUATION SUMMARY")
print("="*80)

# Create pivot table for accuracy
pivot = df.pivot(index="Step", columns="Algorithm", values="Accuracy")
# Reorder columns
pivot = pivot[[c for c in algo_order if c in pivot.columns]]

print("\nAccuracy by Step and Algorithm:")
print("-" * 60)
print(pivot.to_string(formatter={'Accuracy': '{:.2f}%'.format}))
print("-" * 60)

print("\nBest Results by Algorithm:")
for algo in pivot.columns:
    algo_data = df[df['Algorithm'] == algo]
    best_row = algo_data.loc[algo_data['Accuracy'].idxmax()]
    print(f"  {algo}: Step {int(best_row['Step'])} ({best_row['Accuracy']:.2f}%)")

print("="*80)

PYTHON_EOF

