╔════════════════════════════════════════════════════════════════════════════╗
║      Multi-Process Checkpoint Handling - Configuration & Usage Guide        ║
║                                                                            ║
║  DFT and RFT algorithms use multiple processes, storing checkpoints       ║
║  in different directories. This guide explains how to work with them.     ║
╚════════════════════════════════════════════════════════════════════════════╝


🔍 Checkpoint Distribution Overview
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

UFT (Single Process):
  ✅ All steps in one directory
  └─ Qwen2.5-0.5B-uft-m3sqsrgm/actor/
     ├─ global_step_100
     ├─ global_step_200
     ├─ global_step_300
     ├─ global_step_400
     └─ global_step_500

DFT (Two Processes):
  ✅ Steps 100-400 in Process 1, Step 500 in Process 2 (continuation)
  ├─ Qwen2.5-0.5B-dft-o5le7mv0/actor/          [Process 1: Main run]
  │  ├─ global_step_100
  │  ├─ global_step_200
  │  ├─ global_step_300
  │  └─ global_step_400
  └─ Qwen2.5-0.5B-dft-rj528py9/actor/          [Process 2: Loaded from step 400, continued]
     └─ global_step_500

RFT (Two Processes):
  ✅ Steps 100-300 in Process 1, Steps 400-500 in Process 2 (continuation)
  ├─ Qwen2.5-0.5B-rft-q1hucqaj/actor/          [Process 1: Main run]
  │  ├─ global_step_100
  │  ├─ global_step_200
  │  └─ global_step_300
  └─ Qwen2.5-0.5B-rft-swbyzi6y/actor/          [Process 2: Loaded from step 300, continued]
     ├─ global_step_400
     └─ global_step_500


📋 Step-to-Process Mapping Table
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Step │ UFT                        │ DFT                        │ RFT
────┼────────────────────────────┼────────────────────────────┼─────────────────────────
100  │ uft-m3sqsrgm              │ dft-o5le7mv0               │ rft-q1hucqaj
200  │ uft-m3sqsrgm              │ dft-o5le7mv0               │ rft-q1hucqaj
300  │ uft-m3sqsrgm              │ dft-o5le7mv0               │ rft-q1hucqaj
400  │ uft-m3sqsrgm              │ dft-o5le7mv0               │ rft-swbyzi6y ⚠️
500  │ uft-m3sqsrgm              │ dft-rj528py9 ⚠️             │ rft-swbyzi6y ⚠️


⚙️ How the Scripts Handle This
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

All three comparison scripts have been updated to automatically find checkpoints
in the correct process directories:

✅ quick_compare.py
   • find_checkpoint_dirs() → Lists all processes for each algorithm
   • find_checkpoint_by_step(algo, step) → Automatically finds the correct
     process directory for the given step
   • Handles all combinations: single-process (UFT) or multi-process (DFT, RFT)

✅ visualize_comparison.py
   • Works with results.json files (process mapping is already resolved)
   • Visualizes comparison curves across all algorithms

✅ check_checkpoint_config.py (NEW)
   • Shows current checkpoint configuration
   • Displays step-to-process mapping
   • Exports configuration to JSON


📊 New Utility Script: check_checkpoint_config.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Before running evaluations, you can inspect the checkpoint configuration:

【1】Show detailed configuration:
  python3 check_checkpoint_config.py \
      --checkpoint-base ./checkpoints/UFT/countdown-Qwen

【2】Show step-to-process mapping (important for understanding):
  python3 check_checkpoint_config.py \
      --checkpoint-base ./checkpoints/UFT/countdown-Qwen \
      --mapping

【3】Export configuration to JSON:
  python3 check_checkpoint_config.py \
      --checkpoint-base ./checkpoints/UFT/countdown-Qwen \
      --export checkpoint_config.json


🚀 Running Comparisons with Multi-Process Checkpoints
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The improved quick_compare.py automatically handles multi-process checkpoints:

【Step 1】Check checkpoint configuration:
  python3 check_checkpoint_config.py \
      --checkpoint-base ./checkpoints/UFT/countdown-Qwen \
      --mapping

【Step 2】Verify commands will find the correct checkpoints:
  python3 quick_compare.py \
      --checkpoint-base ./checkpoints/UFT/countdown-Qwen \
      --data-dir ./data/countdown \
      --data countdown \
      --dry-run

  Sample output:
    ✓ Found UFT: 1 process(es)
        Process 1 (Qwen2.5-0.5B-uft-m3sqsrgm): steps [100, 200, 300, 400, 500]
    ✓ Found DFT: 2 process(es)
        Process 1 (Qwen2.5-0.5B-dft-o5le7mv0): steps [100, 200, 300, 400]
        Process 2 (Qwen2.5-0.5B-dft-rj528py9): steps [500]
    ✓ Found RFT: 2 process(es)
        Process 1 (Qwen2.5-0.5B-rft-q1hucqaj): steps [100, 200, 300]
        Process 2 (Qwen2.5-0.5B-rft-swbyzi6y): steps [400, 500]

【Step 3】Run full evaluation (2-3 hours):
  nohup python3 quick_compare.py \
      --checkpoint-base ./checkpoints/UFT/countdown-Qwen \
      --data-dir ./data/countdown \
      --data countdown \
      --output-dir ./comparison_results_idx30 \
      > eval.log 2>&1 &


🔧 Technical Implementation Details
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【Method: find_checkpoint_by_step()】
  This method searches through all process directories to find the correct
  checkpoint for a given algorithm and step:

  ```python
  def find_checkpoint_by_step(self, algo: str, step: int) -> Path:
      # Example: find_checkpoint_by_step("dft", 500)
      # Returns: checkpoints/UFT/countdown-Qwen/Qwen2.5-0.5B-dft-rj528py9/actor/global_step_500
      
      # Algorithm:
      # 1. Find all directories matching "{model_name}-{algo}-*"
      # 2. Sort by modification time (chronological order)
      # 3. Search through each process directory until checkpoint is found
      # 4. Return the first match (correct process)
  ```

【Why Multi-Process Happens】
  When long training runs (500+ steps) are started and then need to be resumed
  (e.g., due to timeout or manual restart), the training framework:
  1. Loads the last completed checkpoint (e.g., step 400)
  2. Continues training from that point
  3. Creates a new process directory with a different random ID
  4. Saves new checkpoints (500+) to the new directory

  This is safe and normal - each checkpoint is complete and can be loaded
  independently.


❓ Common Questions
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Q: Why is step 500 in a different directory for DFT and RFT?
A: Because the original process completed at step 400, then was resumed
   from that checkpoint to continue to step 500. The resumed process creates
   a new directory.

Q: Does this affect accuracy or model quality?
A: No. Each step's checkpoint is a complete, independent model. The process
   directory structure is just an organizational detail.

Q: What if I want to load step 500 for RFT?
A: The scripts automatically find it in rft-swbyzi6y/actor/global_step_500.
   You don't need to manually specify which process to use.

Q: How do the scripts know which directory to load from?
A: The find_checkpoint_by_step() method searches all process directories
   in chronological order and returns the first match.

Q: Can I delete the old process directories?
A: Only if you're sure you don't need the intermediate checkpoints from that
   process. It's recommended to keep them all.


✨ Summary
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✅ All scripts automatically handle multi-process checkpoints
✅ No manual intervention needed for checkpoint loading
✅ Use check_checkpoint_config.py to understand your setup
✅ Dry-run mode shows exactly which checkpoints will be used


For more details, see:
  • quick_compare.py      - Main comparison script
  • check_checkpoint_config.py - Configuration checker
  • QUICK_START.md        - Quick start guide

╔════════════════════════════════════════════════════════════════════════════╗
║                  Happy evaluating! 🎯                                     ║
╚════════════════════════════════════════════════════════════════════════════╝
