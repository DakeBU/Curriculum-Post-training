# Depth-Increasing Curriculum

**Depth-Increasing Curriculum (DIC)** implementation under GRPO, with [E2H-Reasoning](https://github.com/divelab/E2H-Reasoning) (Parashar et al., [arXiv:2506.06632](https://arxiv.org/abs/2506.06632), MIT License) used as the main reference implementation for easy-to-hard GRPO. See [THIRD_PARTY_NOTICE](THIRD_PARTY_NOTICE) for third-party attribution.

This directory implements the **Depth-Increasing Curriculum (DIC)** (Algorithm B in our [paper](https://arxiv.org/abs/2511.07372)), used to produce the "DIC (ours, E2H-inspired)" rows in Table 1.

## What differs from the original E2H-Reasoning repo

The original [E2H-Reasoning](https://github.com/divelab/E2H-Reasoning) implements task-level curriculum sampling via `TaskSampler` (easy-to-hard difficulty progression) on top of GRPO. Our implementation keeps that idea as the reference point, but integrates it into our DIC/HDC experimental stack with task-specific datasets, reward functions, LoRA/vLLM rollout, pass@K evaluation, and additional curriculum variants.

### Added: task-aware Hint-Decreasing subsystem in `src/trainer.py`

The original E2H-Reasoning repo had **no hint-decreasing mechanism**. We added our task-aware HDC system into `CurriculumGRPOTrainer` so that both DIC and HDC can be run within the same GRPO trainer. UFT is cited as the conceptual reference for decreasing teacher guidance, but the implementation uses task-specific hint units rather than a fixed token-level UFT prefix. When adapting HDC, inspect the task's chain-of-thought and choose semantically complete units; do not rely only on token counts or newline boundaries.

| Added method | Purpose |
|---|---|
| `_get_uft_progress()` | Returns `global_step / total_hint_steps` as training progress ratio |
| `_get_uft_target_keep_prob()` | Cosine schedule for hint keep-probability (upper -> lower over T_hint steps) |
| `_sample_uft_hint_length()` | Bernoulli-samples how many teacher CoT segments to reveal |
| `_prepare_uft_prompts()` | Prepends sampled teacher hint tokens to the prompt before generation |
| `_build_uft_hint_mask()` | Constructs binary mask marking hint token positions |
| `_compute_uft_sft_loss()` | Cross-entropy SFT loss on hint positions only |
| `_compute_loss()` | Combines GRPO RL loss + `sft_coef * SFT_hint_loss` + optional entropy bonus |
| `_generate_and_score_completions()` override | Injects UFT hints and tracks hint metrics |

### Added: Teacher CoT extraction in `src/datasets.py`

| Added function | Purpose |
|---|---|
| `_extract_teacher_cot()` | Extracts chain-of-thought from a teacher field, strips answer suffixes |
| `_extract_teacher_cot_units()` | Splits CoT into granular units (line or step level) |
| `render_chat_prompt()` | Builds chat-formatted prompts from dataset fields |
| `build_uft_answer_prefix_prompt()` | Constructs UFT bridge text + answer prefix for completion |

### Modified: `TaskSampler` in `src/trainer.py`

- Added `_natural_schedule` and `_compute_empirical_probs()` for natural difficulty distribution sampling.
- Changed task level mapping to use sorted `local_task_id` instead of raw level values.

### Modified: `src/rewards.py`

- Added `BlocksworldCorrectnessReward`: a full blocksworld simulator for correctness evaluation.
- Modified `base_reward_fn` to handle `completion_prefix` for UFT answer-prefix prompts.

## How to run

### Setup

```bash
cd experiments/depth_increasing_curriculum
bash env/build_env.sh
```

### Training (Depth-Increasing, cosine schedule)

```bash
# MATH
CUDA_VISIBLE_DEVICES=0,1 \
accelerate launch --mixed_precision bf16 --num_processes 2 \
  --use_deepspeed --zero_stage 3 main.py \
  mode=train model=qwen1.5b task=math \
  algorithm.e2h_args.curriculum_schedule=cosine

# Countdown
CUDA_VISIBLE_DEVICES=0,1 \
accelerate launch --mixed_precision bf16 --num_processes 2 \
  --use_deepspeed --zero_stage 3 main.py \
  mode=train model=qwen1.5b task=countdown \
  algorithm.e2h_args.curriculum_schedule=cosine
```

### Training (Hint-Decreasing, cosine schedule via HDC)

```bash
# Pass hint params to enable task-aware HDC on top of the GRPO trainer.
# Internal config names still use `UFT_*` for backward compatibility.
bash uft_screen.sh
# or directly:
bash e2h_screen.sh \
  CURRICULUM_SCHEDULE=balanced \
  UFT_LOWER_PROB=0.05 UFT_UPPER_PROB=0.95 UFT_NUM_SLICES=5 \
  UFT_SFT_LOSS_COEF=0.001
```

### Evaluation

```bash
CUDA_VISIBLE_DEVICES=0,1 \
accelerate launch --mixed_precision bf16 \
  --num_processes 1 --dynamo_backend no main.py \
  mode=test model=qwen1.5b task=math
```

## Core curriculum schedule: plug-and-play

The actual scheduling logic is framework-agnostic and extracted into [`../../curriculum_schedules.py`](../../curriculum_schedules.py). You can use `DepthIncreasingSchedule` in your own training loop without depending on TRL, Hydra, or any other framework:

```python
from curriculum_schedules import DepthIncreasingSchedule

schedule = DepthIncreasingSchedule(num_levels=5, total_steps=1000, kind="cosine")
for step in range(1000):
    level_probs = schedule(step)          # {0: 0.4, 1: 0.3, ...}
    levels = schedule.sample_batch(step, batch_size=32)
```

See the [top-level README](../../README.md) for the full plug-and-play guide, including AI assistant prompting templates for integrating this into your own codebase.

## Citation

If you use this code, please cite our paper and E2H-Reasoning as the reference work for easy-to-hard GRPO curricula:

```bibtex
@article{dake2025provable,
  title={Provable Sample Efficiency of Curriculum Post-Training for Transformer Reasoning},
  author={Dake Bu, Wei Huang, Andi Han, Atsushi Nitanda, Hau-San Wong, Qingfu Zhang, Taiji Suzuki},
  journal={arXiv preprint arXiv:2511.07372},
  year={2025}
}

@article{parashar2025curriculum,
  title={Curriculum Reinforcement Learning from Easy to Hard Tasks Improves LLM Reasoning},
  author={Parashar, Shubham and Gui, Shurui and Li, Xiner and Ling, Hongyi
          and Vemuri, Sushil and Olson, Blake and Li, Eric and Zhang, Yu
          and Caverlee, James and Kalathil, Dileep and Ji, Shuiwang},
  journal={arXiv preprint arXiv:2506.06632},
  year={2025}
}
```

Reference repo: [https://github.com/divelab/E2H-Reasoning](https://github.com/divelab/E2H-Reasoning)
