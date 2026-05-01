# Parity Curriculum RL Experiments

This folder implements the parity-only experiments from the paper at https://arxiv.org/pdf/2511.07372, focusing on Theorem 3 (Curriculum RL Finetuning Avoids the Exponential Bottleneck). The code builds a minimal transformer-like policy that samples positional indices before applying a deterministic FFN-style XOR update, matching the paper's Equation (6) structure for positional sampling and Equation (8) parity FFN behavior. All comments are kept in English.

## Files
- `model.py`: Parity-specific transformer block that samples a positional index (including EOS) prior to an FFN XOR update.
- `algorithms.py`: Implementations of Algorithm 1 (No-Curriculum REINFORCE Finetuning A), Algorithm 2 (Depth-Increasing Curriculum B), and Algorithm 3 (Hint-Decreasing Curriculum C).
- `Parity_TestTimeScaling_Theorem4.ipynb`: Notebook for Theorem 4 test-time scaling (Algorithms 4–6).
- `run_experiments.py`: CLI entry to run the three algorithms and report sample complexity (samples needed to reach a target accuracy).
- `visualize.py`: Helpers to plot (1) attention softmax uniformity over legal index sets, (2) XOR FFN mapping table, and (3) training curves from `results.json`.

## Running
Use Python 3.10+ with PyTorch installed.

```bash
cd mark
python run_experiments.py --depth 32 --k_star 8 --n_total 1000000 --micro_batch 50000 --device cuda --target_acc 0.9
```

Key flags:
- `--depth`: Parity sequence length `d`.
- `--k_star`: Number of informative (secret) indices `k*`.
- `--n_total`: Total sample budget `n` (Algorithm A uses `n`; Algorithms B/C automatically use `n/(k*+1)` per stage).
- `--micro_batch`: Micro-batch size for gradient accumulation.
- `--target_acc`: Accuracy threshold used to declare success for each algorithm.
- `--device`: `cpu` or `cuda` if available.
- `--lr_A` / `--lr_BC`: Learning rates for Algorithm A vs. Algorithms B/C.
- `--secret_indices`: Comma-separated 0-based secret indices (default is `0..k_star-1`).
- `--artifacts_dir`: If set, saves `attn_W` snapshots and writes plots/heatmaps into that directory.
- `--sweep_A`: If set, reruns Algorithm A from scratch for n = n/(k*+1), 2n/(k*+1), ... until it reaches the target (or `--max_n_A`).
- `--max_n_A`: Upper limit for the Algorithm A sweep (default 1e12).

The script prints a summary table and writes `results.json` by default with per-step histories so the relative sample efficiency of the curricula versus no curriculum can be inspected or plotted.

## Theorem 4 (Test-time scaling)

Test-time scaling algorithms (paper pages 40–43) are implemented in `algorithms.py`:
- Algorithm 4: `theorem4_fxrs_rollout`
- Algorithm 5: `theorem4_algorithm5_bai_fxrs`
- Algorithm 6: `theorem4_algorithm6_ltar`

The easiest way to run them is via `Parity_TestTimeScaling_Theorem4.ipynb` using the `mark/env` kernel.

Outputs are saved under:
- `artifacts/plots/theorem4_test_accuracy.png`
- `artifacts/plots/theorem4_index_accuracy.png`
- `artifacts/theorem4_sweep_results.json`

### Visual checks
Verify the attention mask and XOR mapping follow the paper’s Eq. (6)/(8)/(76–78):

```bash
cd mark
python visualize.py attention --length 8 --output attention_uniform.png
python visualize.py xor --output xor_mapping.png
python visualize.py results --results_path ../results.json --metric terminal_parity_acc --output training_curves.png
```

`attention_uniform.png` should show a uniform distribution over the legal index set with illegal indices driven to ~0 probability by the mask; `xor_mapping.png` tabulates the deterministic FFN parity update.

Notes:
- If you omit `--output`, each subcommand writes to its default filename in the current working directory.
- For curriculum stage tracking, you may also plot `--metric sub_task_acc` to see per-stage subtask accuracy.
