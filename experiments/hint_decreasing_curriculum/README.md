# Hint-Decreasing Curriculum

Task-aware **Hint-Decreasing Curriculum (HDC)** implementation under GRPO, with [UFT](https://github.com/liumy2010/UFT) (Liu, Farina, Ozdaglar, [arXiv:2505.16984](https://arxiv.org/abs/2505.16984), Apache 2.0 License) used as the main conceptual reference for decreasing teacher guidance during RL fine-tuning. See [THIRD_PARTY_NOTICE](THIRD_PARTY_NOTICE) for third-party attribution.

This directory implements the **Hint-Decreasing Curriculum (HDC)** (Algorithm C in our [paper](https://arxiv.org/abs/2511.07372)), used to produce the "HDC (ours, UFT-inspired)" rows in Table 1.

## What differs from the original UFT repo

The original [UFT](https://github.com/liumy2010/UFT) motivates a transition from teacher-guided supervised behavior to RL. Our reported HDC is not an unchanged UFT run. It uses task-aware hint units: token/line prefixes for mathematical CoT, answer-prefix/action-line prefixes for Blocksworld-like planning, and other dataset-specific decompositions when fixed token prefixes would cut through an incomplete reasoning step. When adapting HDC, inspect the task's chain-of-thought first; do not blindly split hints by token count or newline.

### Added: DFT (Depth-From-Training) algorithm

The original repo supported `{sft, rft, stage, r3, uft}`. We added the `dft` algorithm variant:

- **`verl/utils/dataset/rl_dataset.py`**: Added a `dft` branch in `__getitem__` that computes `dft_k` via warmup + cosine ramp (k increases from 1 to max_steps over training). Unlike UFT, DFT does **not** prepend hints to the prompt — it uses step-level similarity as **reward shaping only**.
- **`verl/trainer/main_ppo.py`**: Added DFT reward shaping in `RewardManager.__call__` — when `algo == "dft"`, adds `w_sim * r_sim` with cosine decay of `sim_coef_max`, calling `countdown.compute_kth_step_similarity()` for step-k guidance.
- **`verl/utils/reward_score/countdown.py`**: New file implementing `compute_kth_step_similarity()` for DFT step-level reward.
- **`verl/trainer/ppo/ray_trainer.py`**: Added `dft_k` metrics (mean/max/min), resume step support, dataset timestep synchronization.

### Added: Robustness and operational improvements in `run.py`

The original `run.py` was a thin wrapper. We rewrote it with:

| Feature | Description |
|---|---|
| `--algo dft` | New DFT algorithm support |
| `--algo-seq "dft,rft"` | Sequential multi-algorithm runs |
| `--resume_from` / `--resume_step` | Checkpoint resume support |
| `--wait_gpu_free_mib` | Polite GPU memory waiting before launching |
| `--fast` | GPU-adaptive batch sizing for smaller GPUs |
| `_detect_vllm_attention_backend()` | Auto-detect FlashInfer vs. flash-attn |
| `_build_env_for_algo()` | Comprehensive env construction per algorithm |

### Modified: Numerical stability in `verl/workers/actor/dp_actor.py`

- Added logits clamping before CE loss: `torch.clamp(shift_logits, min=-100, max=100)`.
- Added logits diagnostics metrics (`actor/logits/min`, `actor/logits/max`, `actor/logits/mean`, `actor/logits/clipfrac`).
- Changed `dtype=torch.bfloat16` to `dtype=default_cuda_autocast_dtype()`.
- Changed `.view()` to `.reshape()` to fix non-contiguous tensor errors.

### Modified: Hint concatenation in `verl/utils/torch_functional.py`

- Added `hint_prompt=""` parameter to `tokenize_and_postprocess_data()`.
- Added hint token concatenation to input_ids and attention_mask.
- Added `hint_mask` construction and proper padding/truncation handling.
- Return value changed from `(input_ids, attention_mask)` to `(input_ids, attention_mask, hint_ids, hint_mask)`.

### Modified: Dataset handling in `verl/utils/dataset/rl_dataset.py`

- Added `_looks_preformatted()` helper for robust chat template detection.
- Added multi-turn chat support via `tokenizer.apply_chat_template`.
- Fixed `np.ndarray` normalization for chat fields loaded from parquet.

## How to run

### Setup

```bash
cd experiments/hint_decreasing_curriculum
bash install.sh
```

### Training (Hint-Decreasing / UFT-inspired)

```bash
# Countdown with Qwen2.5-1.5B
python run.py --model Qwen/Qwen2.5-1.5B --data countdown --algo uft --T_hint 300

# MATH
python run.py --model Qwen/Qwen2.5-1.5B --data math --algo uft --T_hint 300 --n_gpu 2 --visible-devices "0,1"

# Depth-From-Training (DFT) variant
python run.py --model Qwen/Qwen2.5-1.5B --data countdown --algo dft --T_hint 300 --dft_reward_coef 1.0
```

### Evaluation

```bash
python run.py --model Qwen/Qwen2.5-1.5B --data countdown --eval
```

### Hardware requirements

- `Qwen2.5-0.5/1.5B` / `Llama-3.2-1B`: 2x H100 (or 1x H100 with `--n_rollout 2`)
- `Qwen2.5-3B` / `Llama-3.2-3B`: 4x H100

## Core curriculum schedule: plug-and-play

The cosine hint-scheduling logic is extracted into [`../../curriculum_schedules.py`](../../curriculum_schedules.py) as `HintDecreasingSchedule`. The scheduler is framework-agnostic; the unit passed to it should be selected from the task's chain-of-thought structure rather than blindly treating every hint as raw token prefixes or newline-delimited text:

```python
from curriculum_schedules import HintDecreasingSchedule

hint_sched = HintDecreasingSchedule(total_hint_steps=300, upper_prob=0.95, lower_prob=0.05)
for step in range(500):
    hint_len = hint_sched.sample_hint_length(step, max_hint_tokens=100, num_slices=5)
    # Prepend first `hint_len` hint tokens to prompt. After step 300: hint_len == 0.
```

The combined loss computation (RL + SFT on hints) is in [`../../integrate_curriculum.py`](../../integrate_curriculum.py) as `compute_curriculum_loss()`. See the [top-level README](../../README.md) for the full plug-and-play guide.

## Citation

If you use this code, please cite our paper and UFT as the reference work for teacher-guided-to-RL fine-tuning:

```bibtex
@article{dake2025provable,
  title={Provable Sample Efficiency of Curriculum Post-Training for Transformer Reasoning},
  author={Dake Bu, Wei Huang, Andi Han, Atsushi Nitanda, Hau-San Wong, Qingfu Zhang, Taiji Suzuki},
  journal={arXiv preprint arXiv:2511.07372},
  year={2025}
}

@article{liu2025UFT,
  author={Liu, Mingyang and Farina, Gabriele and Ozdaglar, Asuman},
  title={UFT: Unifying Supervised and Reinforcement Fine-Tuning},
  journal={arXiv preprint arXiv:2505.16984},
  year={2025}
}
```

Reference repo: [https://github.com/liumy2010/UFT](https://github.com/liumy2010/UFT)
