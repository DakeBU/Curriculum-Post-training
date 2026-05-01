#!/usr/bin/env python3
"""
Quick comparison script: evaluates performance of three algorithms on multiple checkpoints

Usage:
    cd experiments/hint_decreasing_curriculum
    python quick_compare.py --output-dir ./comparison_results_idx30
"""

import os
import sys
import json
import subprocess
import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Algorithm display names (in desired order)
ALGO_DISPLAY_NAMES = {
    "rft": "No-Curriculum (RFT)",
    "dft": "Depth-Increasing Curriculum (DFT)",
    "uft": "Hint-Decreasing Curriculum (UFT)",
}

# Color scheme for each algorithm
ALGO_COLORS = {
    "rft": "#1f77b4",  # Blue
    "dft": "#ff7f0e",  # Orange
    "uft": "#2ca02c",  # Green
}


class QuickComparator:
    """Quick comparison evaluator"""
    
    def __init__(self, 
                 checkpoint_base: str,
                 data_dir: str,
                 model: str = "Qwen/Qwen2.5-0.5B",
                 data_type: str = "countdown",
                 output_dir: str = "./comparison_results"):
        """
        Initialize the comparator
        
        Args:
            checkpoint_base: Base directory for checkpoints
            data_dir: Data directory  
            model: Model name
            data_type: Dataset type (countdown, math, kk_logic)
            output_dir: Output directory
        """
        self.checkpoint_base = Path(checkpoint_base)
        self.data_dir = Path(data_dir)
        self.model = model
        self.data_type = data_type
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Dataset parameters
        self.dataset_params = {
            "countdown": {"max_prompt": 256, "max_response": 1024},
            "math": {"max_prompt": 1024, "max_response": 1024},
            "kk_logic": {"max_prompt": 1024, "max_response": 1024},
        }
        
        # Results storage
        self.results = {}
        self.log_file = self.output_dir / "eval.log"
        self.results_csv_file = self.output_dir / "evaluation_results.csv"
        self.comparison_plot = self.output_dir / "comparison.png"
        
    def find_checkpoint_dirs(self) -> Dict[str, List[Path]]:
        """
        Find all checkpoint directories for each algorithm
        
        Note: Some algorithms have multiple processes:
        - DFT: Process 1 (o5le7mv0) has steps 100-400, Process 2 (rj528py9) has step 500
        - RFT: Process 1 (q1hucqaj) has steps 100-300, Process 2 (swbyzi6y) has steps 400-500
        
        Returns:
            {algo: [list of checkpoint_dirs sorted by modification time]}
        """
        model_name = self.model.split("/")[-1]
        algo_dirs = {}
        
        for algo in ["uft", "dft", "rft"]:
            pattern = f"{model_name}-{algo}-*"
            matches = list(self.checkpoint_base.glob(pattern))
            if matches:
                # Sort by modification time (earliest first)
                matches_sorted = sorted(matches, key=lambda p: p.stat().st_mtime)
                algo_dirs[algo] = matches_sorted
                print(f"✓ Found {algo.upper()}: {len(matches_sorted)} process(es)")
                for i, d in enumerate(matches_sorted, 1):
                    steps = self.get_available_steps(d)
                    print(f"    Process {i} ({d.name}): steps {steps}")
            else:
                print(f"✗ No checkpoints found for {algo.upper()}")
        
        return algo_dirs
    
    def get_available_steps(self, checkpoint_dir: Path) -> List[int]:
        """
        Get available steps in checkpoint directory
        
        Args:
            checkpoint_dir: Checkpoint directory
        
        Returns:
            List of step numbers
        """
        actor_dir = checkpoint_dir / "actor"
        if not actor_dir.exists():
            return []
        
        steps = []
        for item in actor_dir.iterdir():
            if item.is_dir() and item.name.startswith("global_step_"):
                step = int(item.name.split("_")[-1])
                steps.append(step)
        
        return sorted(steps)
    
    def run_eval_command(self, checkpoint_path: Path, algo: str, step: int) -> bool:
        """
        Run evaluation command for a single checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint
            algo: Algorithm name
            step: Step number
        
        Returns:
            Success status
        """
        dataset_param = self.dataset_params[self.data_type]
        max_prompt = dataset_param["max_prompt"]
        max_response = dataset_param["max_response"]
        
        experiment_name = f"{self.data_type}-{self.model.split('/')[-1]}-{algo}-step{step}"
        
        cmd = [
            "python3", "-m", "verl.trainer.main_eval",
            f"data.train_files={self.data_dir}/train.parquet",
            f"data.val_files={self.data_dir}/test.parquet",
            f"data.train_batch_size=256",
            f"data.val_batch_size=1312",
            f"data.max_prompt_length={max_prompt}",
            f"data.max_response_length={max_response}",
            f"actor_rollout_ref.model.path={checkpoint_path}",
            f"actor_rollout_ref.model.enable_gradient_checkpointing=True",
            f"actor_rollout_ref.actor.optim.lr=1e-6",
            f"actor_rollout_ref.actor.ppo_mini_batch_size=32",
            f"actor_rollout_ref.actor.ppo_micro_batch_size=2",
            f"actor_rollout_ref.actor.use_kl_loss=True",
            f"+actor_rollout_ref.actor.sft_loss_coef=0.0",
            f"actor_rollout_ref.rollout.log_prob_micro_batch_size=2",
            f"actor_rollout_ref.rollout.tensor_model_parallel_size=1",
            f"actor_rollout_ref.rollout.gpu_memory_utilization=0.4",
            f"actor_rollout_ref.rollout.n=4",
            f"actor_rollout_ref.ref.log_prob_micro_batch_size=2",
            f"critic.optim.lr=1e-5",
            f"critic.model.path={self.model}",
            f"critic.ppo_micro_batch_size=2",
            f"algorithm.kl_ctrl.kl_coef=0.001",
            f"algorithm.adv_estimator=grpo",
            f"trainer.seed=0",
            f"trainer.logger=[]",
            f"+trainer.val_before_train=True",
            f"trainer.n_gpus_per_node=1",
            f"trainer.nnodes=1",
            f"trainer.save_freq=100",
            f"trainer.test_freq=25",
            f"trainer.total_training_steps=500",
            f"trainer.total_training_steps_hint=300",
            f"trainer.experiment_name={experiment_name}",
            f"trainer.project_name=UFT-Comparison",
        ]
        
        # Log message
        log_msg = f"\n{'='*70}\nRunning: {algo.upper()} step {step}\n{'='*70}\n"
        print(log_msg)
        with open(self.log_file, "a") as f:
            f.write(log_msg)
        
        # Run evaluation
        try:
            result = subprocess.run(
                cmd,
                cwd=str(Path(__file__).parent),
                capture_output=False,
                text=True,
                timeout=3600  # 1 hour timeout
            )
            success = result.returncode == 0
            return success
        except subprocess.TimeoutExpired:
            print(f"⏱️  {algo.upper()} step {step} evaluation timeout")
            return False
        except Exception as e:
            print(f"❌ {algo.upper()} step {step} evaluation failed: {e}")
            return False
    
    def find_checkpoint_by_step(self, algo: str, step: int) -> Path:
        """
        Find the correct checkpoint directory and path for a given algorithm and step.
        
        Uses explicit checkpoint mapping for multi-process handling:
        - DFT: Steps 100-400 in dft-o5le7mv0, Step 500 in dft-rj528py9
        - RFT: Steps 100-300 in rft-q1hucqaj, Steps 400-500 in rft-swbyzi6y
        - UFT: All steps in uft-m3sqsrgm
        
        Args:
            algo: Algorithm name (uft, dft, rft)
            step: Target step number
        
        Returns:
            Path to the checkpoint, or None if not found
        """
        model_name = self.model.split("/")[-1]
        
        # Explicit checkpoint mapping for verified multi-process structure
        checkpoint_mapping = {
            "dft": {
                100: "dft-o5le7mv0",
                200: "dft-o5le7mv0",
                300: "dft-o5le7mv0",
                400: "dft-o5le7mv0",
                500: "dft-rj528py9",
            },
            "rft": {
                100: "rft-q1hucqaj",
                200: "rft-q1hucqaj",
                300: "rft-q1hucqaj",
                400: "rft-swbyzi6y",
                500: "rft-swbyzi6y",
            },
            "uft": {
                100: "uft-m3sqsrgm",
                200: "uft-m3sqsrgm",
                300: "uft-m3sqsrgm",
                400: "uft-m3sqsrgm",
                500: "uft-m3sqsrgm",
            }
        }
        
        # Use explicit mapping if available
        if algo in checkpoint_mapping and step in checkpoint_mapping[algo]:
            process_name = checkpoint_mapping[algo][step]
            checkpoint_path = self.checkpoint_base / process_name / "actor" / f"global_step_{step}"
            if checkpoint_path.exists():
                return checkpoint_path
        
        # Fallback: search through all process directories
        pattern = f"{model_name}-{algo}-*"
        matches = list(self.checkpoint_base.glob(pattern))
        
        if not matches:
            return None
        
        # Sort by modification time (earliest first) 
        matches = sorted(matches, key=lambda p: p.stat().st_mtime)
        
        # Search through all processes to find the checkpoint
        for checkpoint_dir in matches:
            checkpoint_path = checkpoint_dir / "actor" / f"global_step_{step}"
            if checkpoint_path.exists():
                return checkpoint_path
        
        return None
    
    def print_summary(self):
        """Print evaluation summary"""
        print("\n" + "="*70)
        print("Evaluation Complete!")
        print("="*70)
        print("\n✅ Available checkpoints:")
        
        algo_dirs = self.find_checkpoint_dirs()
        for algo, dir_paths in algo_dirs.items():
            for checkpoint_dir in dir_paths:
                steps = self.get_available_steps(checkpoint_dir)
                if steps:
                    print(f"  {algo.upper()} ({checkpoint_dir.name}): {steps}")
        
        print(f"\n📁 Results saved in: {self.output_dir}")
        print(f"📝 Log file: {self.log_file}")

    def parse_evaluation_results(self) -> pd.DataFrame:
        """
        Parse evaluation results from all algorithm result directories.

        Returns:
            DataFrame with columns: Algorithm, Step, Accuracy, Errors_Invalid, Errors_Wrong
        """
        results = []
        model_tag = self.model.split("/")[-1].replace(".", "_")

        for algo in ["uft", "dft", "rft"]:
            display_name = ALGO_DISPLAY_NAMES[algo]
            # Search for result files in ./results/<model_tag>/
            result_dir = Path("./results") / model_tag

            for step in [100, 200, 300, 400, 500]:
                # Look for evaluation files with different naming patterns
                patterns = [
                    f"eval_{self.data_type}__{self.data_type}-{model_tag}-{algo}-step{step}.json",
                    f"eval_{self.data_type}-{model_tag}-{algo}-step{step}.json",
                    f"eval_{self.data_type}.json",
                ]

                data = None
                for pattern in patterns:
                    result_file = result_dir / pattern
                    if result_file.exists():
                        try:
                            with open(result_file, 'r') as f:
                                data = json.load(f)
                            break
                        except Exception as e:
                            print(f"Warning: Failed to read {result_file}: {e}")
                            continue

                if data and self.data_type in data:
                    error_types = data[self.data_type]
                    invalid_count = len(error_types.get("Invalid equation", []))
                    wrong_count = len(error_types.get("Wrong result", []))
                    total_test = 1024  # Default test size
                    correct_count = total_test - invalid_count - wrong_count
                    accuracy = (correct_count / total_test) * 100

                    results.append({
                        "Algorithm": display_name,
                        "Step": step,
                        "Accuracy": accuracy,
                        "Errors_Invalid": invalid_count,
                        "Errors_Wrong": wrong_count,
                    })
                else:
                    # Result not found - mark as 0%
                    results.append({
                        "Algorithm": display_name,
                        "Step": step,
                        "Accuracy": 0.0,
                        "Errors_Invalid": -1,
                        "Errors_Wrong": -1,
                    })

        df = pd.DataFrame(results)
        # Sort by Algorithm order (RFT -> DFT -> UFT)
        algo_order = ["No-Curriculum (RFT)", "Depth-Increasing Curriculum (DFT)", "Hint-Decreasing Curriculum (UFT)"]
        df["Algorithm"] = pd.Categorical(df["Algorithm"], categories=algo_order, ordered=True)
        df = df.sort_values(["Algorithm", "Step"])
        return df

    def generate_comparison_plot(self, df: pd.DataFrame):
        """
        Generate accuracy comparison plot with new algorithm names.

        Args:
            df: DataFrame with evaluation results
        """
        # Set up matplotlib for better font rendering
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['axes.titlesize'] = 16
        plt.rcParams['axes.labelsize'] = 14
        plt.rcParams['legend.fontsize'] = 12
        plt.rcParams['xtick.labelsize'] = 12
        plt.rcParams['ytick.labelsize'] = 12

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))

        # Define display names and colors in the correct order
        algo_order = ["rft", "dft", "uft"]

        for algo in algo_order:
            algo_data = df[df["Algorithm"] == ALGO_DISPLAY_NAMES[algo]].copy()
            if len(algo_data) > 0:
                algo_data = algo_data.sort_values("Step")
                ax.plot(
                    algo_data["Step"],
                    algo_data["Accuracy"],
                    marker='o',
                    linewidth=2.5,
                    markersize=8,
                    label=ALGO_DISPLAY_NAMES[algo],
                    color=ALGO_COLORS[algo]
                )

        # Labels and title with bold font
        ax.set_xlabel("Training Step", fontsize=14, fontweight='bold')
        ax.set_ylabel("Test Accuracy (%)", fontsize=14, fontweight='bold')
        ax.set_title("Test Accuracy Comparison", fontsize=16, fontweight='bold', pad=15)

        # Legend
        ax.legend(loc='lower right', fontsize=12, framealpha=0.9, prop={'weight': 'bold'})

        # Grid
        ax.grid(True, alpha=0.3, linestyle='--')

        # X-axis ticks
        ax.set_xticks([100, 200, 300, 400, 500])

        # Y-axis limits
        ax.set_ylim(0, max(5, df["Accuracy"].max() * 1.1))

        # Tight layout
        plt.tight_layout()

        # Save plot
        plt.savefig(self.comparison_plot, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"\n✅ Plot saved to: {self.comparison_plot}")

        plt.close()

    def save_results_csv(self, df: pd.DataFrame):
        """Save results to CSV file."""
        df.to_csv(self.results_csv_file, index=False)
        print(f"✅ Results CSV saved to: {self.results_csv_file}")

    def print_evaluation_summary(self, df: pd.DataFrame):
        """Print evaluation summary table."""
        print("\n" + "="*80)
        print("EVALUATION SUMMARY")
        print("="*80)

        # Create pivot table for accuracy
        pivot = df.pivot(index="Step", columns="Algorithm", values="Accuracy")

        # Ensure column order
        algo_order = ["No-Curriculum (RFT)", "Depth-Increasing Curriculum (DFT)", "Hint-Decreasing Curriculum (UFT)"]
        algo_order = [c for c in algo_order if c in pivot.columns]
        pivot = pivot[algo_order]

        print("\nAccuracy by Step and Algorithm:")
        print("-" * 60)
        print(pivot.to_string(formatter={'Accuracy': '{:.2f}%'.format}))
        print("-" * 60)

        # Find best results
        print("\nBest Results by Algorithm:")
        for algo in algo_order:
            algo_data = df[df["Algorithm"] == algo]
            best_row = algo_data.loc[algo_data["Accuracy"].idxmax()]
            print(f"  {algo}: Step {int(best_row['Step'])} ({best_row['Accuracy']:.2f}%)")

        print("\n" + "="*80)

    def run_comparison(self, 
                      target_steps: List[int] = None,
                      algos: List[str] = None,
                      dry_run: bool = False):
        """
        Run complete comparison
        
        Args:
            target_steps: Target steps (default [100, 200, 300, 400, 500])
            algos: Algorithms to compare (default ['uft', 'dft', 'rft'])
            dry_run: Only print commands without running
        """
        if target_steps is None:
            target_steps = [100, 200, 300, 400, 500]
        if algos is None:
            algos = ["uft", "dft", "rft"]
        
        print("\n" + "="*70)
        print("🚀 Starting Comparison Evaluation")
        print("="*70)
        print(f"📊 Dataset: {self.data_type}")
        print(f"🎯 Target steps: {target_steps}")
        print(f"🔄 Algorithms: {algos}")
        print(f"💾 Output directory: {self.output_dir}")
        
        # Find all checkpoints first
        self.find_checkpoint_dirs()
        
        # Run evaluation
        total_evals = 0
        completed_evals = 0
        
        for algo in algos:
            print(f"\n📋 {algo.upper()}:")
            
            for step in target_steps:
                checkpoint_path = self.find_checkpoint_by_step(algo, step)
                
                if checkpoint_path is None:
                    print(f"  → step {step}... ⏭️  (not available)")
                    continue
                
                total_evals += 1
                print(f"  → step {step}...", end=" ", flush=True)
                
                if dry_run:
                    print("(skipped - dry_run mode)")
                    continue
                
                if self.run_eval_command(checkpoint_path, algo, step):
                    print("✅")
                    completed_evals += 1
                else:
                    print("❌")
        
        print("\n" + "="*70)
        print(f"📈 Complete: {completed_evals}/{total_evals}")
        print("="*70)

        # Parse results and generate comparison plot
        print("\n📊 Processing evaluation results...")
        df = self.parse_evaluation_results()
        self.save_results_csv(df)
        self.generate_comparison_plot(df)

        # Print summary table
        self.print_evaluation_summary(df)

        self.print_summary()


def main():
    parser = argparse.ArgumentParser(
        description="Quick comparison of UFT/DFT/RFT checkpoints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python quick_compare.py \\
      --checkpoint-base ./checkpoints/UFT/countdown-Qwen \\
      --data-dir ./data/countdown \\
      --data countdown \\
      --output-dir ./comparison_results_idx30

  python quick_compare.py \\
      --checkpoint-base ./checkpoints/UFT/countdown-Qwen \\
      --data-dir ./data/countdown \\
      --data countdown \\
      --steps 100 200 300 \\
      --dry-run  # Print commands without running
        """
    )
    
    parser.add_argument("--checkpoint-base", required=True, 
                       help="Base checkpoint directory")
    parser.add_argument("--data-dir", required=True, 
                       help="Data directory (contains train.parquet and test.parquet)")
    parser.add_argument("--data", default="countdown", 
                       choices=["countdown", "math", "kk_logic"],
                       help="Dataset type")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B",
                       help="Model name")
    parser.add_argument("--steps", type=int, nargs="+", 
                       default=[100, 200, 300, 400, 500],
                       help="Steps to evaluate")
    parser.add_argument("--algos", nargs="+", default=["uft", "dft", "rft"],
                       help="Algorithms to compare")
    parser.add_argument("--output-dir", default="./comparison_results",
                       help="Output directory")
    parser.add_argument("--dry-run", action="store_true",
                       help="Print commands without running")
    
    args = parser.parse_args()
    
    comparator = QuickComparator(
        checkpoint_base=args.checkpoint_base,
        data_dir=args.data_dir,
        model=args.model,
        data_type=args.data,
        output_dir=args.output_dir
    )
    
    comparator.run_comparison(
        target_steps=args.steps,
        algos=args.algos,
        dry_run=args.dry_run
    )


if __name__ == "__main__":
    main()
