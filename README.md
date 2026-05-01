# Curriculum Post-training: A Plug-and-Play Module for LLM Reasoning

[![Paper](https://img.shields.io/badge/arXiv-2511.07372-b31b1b.svg)](https://arxiv.org/abs/2511.07372)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Official implementation** of the paper *"[Provable Sample Efficiency of Curriculum Post-Training for Transformer Reasoning](https://arxiv.org/pdf/2511.07372)"*.

This repository provides:
1. **Synthetic parity experiments** — validating the theoretical sample-complexity results.
2. **Depth-Increasing Curriculum (DIC)** — our GRPO implementation of practical LLM fine-tuning that trains on tasks of progressively increasing difficulty.
3. **Hint-Decreasing Curriculum (HDC)** — our task-aware implementation of practical LLM fine-tuning that starts with expert hints and gradually removes them.
4. **Plug-and-play schedule library** — self-contained `curriculum_schedules.py` that you can drop into *any* transformer training pipeline.


---

## Table of Contents

- [Main Results](#main-results)
- [Repository Structure](#repository-structure)
- [Quick Start: Plug-and-Play Curriculum Schedules](#quick-start-plug-and-play-curriculum-schedules)
- [Experiment Details](#experiment-details)
- [How to Apply Curriculum Learning to Your Own LLM](#how-to-apply-curriculum-learning-to-your-own-llm)
- [Citation](#citation)
- [License](#license)
- [Attribution](#attribution)

---

## Main Results

Pass@K summary on Countdown, MATH, and Blocksworld for the base model (**Qwen2.5-1.5B-Instruct**). All values are in **%**. Best method per column is in **bold**.

### Countdown

| Method | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 | K=256 | Avg. | Lvl 1 | Lvl 2 | Lvl 3 | Lvl 4 | Lvl 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base Model | 0.3 | 0.5 | 2.1 | 6.2 | 11.3 | 21.9 | 31.0 | 42.3 | 50.7 | 18.5 | 45.1 | 31.2 | 12.0 | 4.2 | 0.8 |
| No-Curriculum (GRPO) | 5.2 | 9.2 | 18.8 | 28.5 | 37.8 | 46.3 | 52.7 | 59.5 | 66.3 | 36.0 | 68.8 | 61.1 | 32.6 | 11.9 | 3.8 |
| DIC (ours, E2H-inspired) | **9.4** | **14.2** | **24.4** | **33.8** | 42.8 | 49.9 | 56.2 | 63.6 | 70.6 | 40.5 | **79.0** | **66.5** | 36.4 | 14.3 | 5.2 |
| HDC (ours, UFT-inspired) | **9.4** | **14.2** | 20.9 | **33.8** | **43.6** | **53.6** | **62.8** | **69.6** | **75.7** | **42.6** | 77.9 | 62.2 | **41.0** | **22.6** | **9.4** |

### MATH

| Method | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 | K=256 | Avg. | Lvl 1 | Lvl 2 | Lvl 3 | Lvl 4 | Lvl 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base Model | 0.5 | 0.7 | 2.2 | 4.8 | 10.0 | 18.9 | 27.2 | 36.9 | 47.3 | 16.5 | 42.9 | 29.5 | 21.5 | 12.5 | 6.0 |
| No-Curriculum (GRPO) | 7.0 | 13.0 | 20.5 | 29.8 | 37.1 | 44.1 | 52.0 | 58.6 | 64.4 | 36.3 | 74.8 | 57.3 | 44.3 | 30.2 | 14.8 |
| DIC (ours, E2H-inspired) | **9.0** | **15.4** | **24.0** | **31.4** | **39.5** | **46.1** | **52.4** | 59.3 | 66.3 | **38.2** | **75.9** | **58.7** | **44.9** | **30.7** | 14.7 |
| HDC (ours, UFT-inspired) | 4.3 | 7.0 | 13.0 | 24.6 | 31.9 | 42.7 | 51.7 | **60.5** | **68.3** | 33.8 | 68.3 | 50.9 | 40.5 | 28.1 | **15.4** |

### Blocksworld

| Method | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 | K=256 | Avg. | Lvl 1 | Lvl 2 | Lvl 3 | Lvl 4 | Lvl 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base Model | 0.0 | 0.8 | 1.2 | 1.5 | 3.9 | 7.1 | 7.7 | 10.4 | 13.7 | 5.1 | 34.2 | 12.6 | 0.1 | 0.0 | 0.0 |
| No-Curriculum (GRPO) | 1.9 | 2.1 | 2.1 | 3.5 | 5.6 | 9.8 | **13.3** | **16.6** | 19.7 | 8.3 | **48.2** | 32.1 | 3.4 | 0.4 | 0.1 |
| DIC (ours, E2H-inspired) | 0.8 | 1.0 | 1.9 | 4.6 | 7.9 | 10.2 | 12.2 | **16.6** | **20.1** | 8.4 | 41.8 | 35.1 | 4.2 | **0.5** | **0.2** |
| HDC (ours, UFT-inspired) | **3.3** | **6.4** | **7.9** | **8.7** | **10.4** | **10.6** | 11.2 | 12.0 | 12.4 | **9.2** | 28.9 | **54.3** | **6.2** | 0.0 | 0.0 |

### Macro-Average (3 datasets)

| Method | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 | K=256 | Avg. | Lvl 1 | Lvl 2 | Lvl 3 | Lvl 4 | Lvl 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base Model | 0.3 | 0.7 | 1.8 | 4.2 | 8.4 | 16.0 | 22.0 | 29.9 | 37.2 | 13.4 | 40.7 | 24.5 | 11.2 | 5.6 | 2.3 |
| No-Curriculum (GRPO) | 4.7 | 8.1 | 13.8 | 20.6 | 26.8 | 33.4 | 39.3 | 44.9 | 50.1 | 26.9 | 63.9 | 50.2 | 26.8 | 14.2 | 6.2 |
| DIC (ours, E2H-inspired) | **6.4** | **10.2** | **16.8** | **23.3** | **30.0** | 35.4 | 40.3 | 46.5 | **52.3** | **29.0** | **65.6** | 53.4 | 28.5 | 15.1 | 6.7 |
| HDC (ours, UFT-inspired) | 5.7 | 9.2 | 13.9 | 22.4 | 28.6 | **35.6** | **41.9** | **47.4** | 52.1 | 28.5 | 58.3 | **55.8** | **29.2** | **16.9** | **8.3** |

> Levels 1--5 correspond to Trivial / Easy / Medium / Hard / OOD (Countdown & MATH) per [E2H-Reasoning](https://arxiv.org/abs/2506.06632), or Levels 0--4 (Blocksworld) per the same reference.

---

## Repository Structure

```
Curriculum_Post_training/
├── curriculum_schedules.py              # Plug-and-play schedule library (only depends on NumPy)
├── integrate_curriculum.py              # Integration helpers (sampler, hint builder, loss)
├── experiments/
│   ├── parity_synthetic/                # Parity experiments (Theorems 1--6)
│   │   ├── algorithms.py                #   Algorithms A/B/C and test-time scaling (Alg 4--6)
│   │   ├── model.py                     #   ParityTransformer model
│   │   ├── run_experiments.py           #   CLI runner
│   │   └── README.md
│   ├── depth_increasing_curriculum/     # Depth-Increasing Curriculum (Section 3.2)
│   │   ├── src/trainer.py               #   TaskSampler + CurriculumGRPOTrainer
│   │   ├── main.py                      #   Hydra entry point
│   │   ├── config/                      #   Hydra configs
│   │   └── THIRD_PARTY_NOTICE
│   └── hint_decreasing_curriculum/      # Hint-Decreasing Curriculum (Section 3.3)
│       ├── run.py                       #   Training entry point
│       ├── verl/                        #   VERL framework (modified)
│       └── THIRD_PARTY_NOTICE
├── LICENSE
└── README.md
```

---

## Quick Start: Plug-and-Play Curriculum Schedules

The file `curriculum_schedules.py` has **zero framework dependencies** beyond NumPy. Copy it directly into your project.

### Depth-Increasing Curriculum

Controls *which difficulty level* to train on at each step.

```python
from curriculum_schedules import DepthIncreasingSchedule

schedule = DepthIncreasingSchedule(
    num_levels=5,       # e.g. Trivial/Easy/Medium/Hard/OOD
    total_steps=1000,
    kind="cosine",      # or "classic", "gaussian", "balanced"
)

for step in range(1000):
    probs = schedule(step)            # {0: 0.4, 1: 0.3, 2: 0.2, 3: 0.08, 4: 0.02}
    levels = schedule.sample_batch(step, batch_size=32)
    # Use `levels` to select training examples of appropriate difficulty
```

### Hint-Decreasing Curriculum

Controls *how much expert hint content* to prepend to the prompt.  The hint unit should be chosen from the task's chain-of-thought structure.  For example, use complete reasoning steps, complete equations, answer-prefix segments, or complete Blocksworld action lines when those are the natural units; do not assume raw token counts or newline splits are semantically valid.

```python
from curriculum_schedules import HintDecreasingSchedule

hint_sched = HintDecreasingSchedule(
    total_hint_steps=300,  # over how many steps to decay hints
    upper_prob=0.95,       # prob of keeping hint at step 0
    lower_prob=0.05,       # prob of keeping hint at step T_hint
)

for step in range(500):
    hint_len = hint_sched.sample_hint_length(
        step=step,
        max_hint_tokens=100,  # upper bound after task-specific hint-unit construction
        num_slices=5,         # divide the task-specific hint units into 5 stages
    )
    # Prepend the first `hint_len` units/tokens produced by the task-specific hint builder.
    # After step 300: hint_len == 0 (no hints at all).
```

---

## Experiment Details

### 1. Parity Synthetic Experiments

The parity task is a controlled setting where a transformer must discover a sparse set of *k\** secret indices in a binary sequence and output their parity. This validates the paper's theoretical results:

- **Algorithm A** (No Curriculum): Direct REINFORCE on full trajectories.
- **Algorithm B** (Depth-Increasing): Curriculum from length-1 chains to full *k\*+1* chains.
- **Algorithm C** (Hint-Decreasing): Curriculum from full hints down to zero hints.

```bash
cd experiments/parity_synthetic
python run_experiments.py --depth 32 --k_star 8 --n_total 1000000 --device cuda --target_acc 0.9
```

See [experiments/parity_synthetic/README.md](experiments/parity_synthetic/README.md) for details.

### 2. Depth-Increasing Curriculum

Implemented as our **Depth-Increasing Curriculum (DIC)** under GRPO, with [E2H-Reasoning](https://github.com/divelab/E2H-Reasoning) ([Parashar et al., 2025](https://arxiv.org/abs/2506.06632)) used as the main reference for easy-to-hard task-level curriculum design. This is not a direct reproduction: we modify the trainer, dataset interfaces, reward functions, schedule variants, LoRA/vLLM rollout stack, and evaluation pipeline for our DIC experiments. See [experiments/depth_increasing_curriculum/README.md](experiments/depth_increasing_curriculum/README.md) for the full list of changes.

```bash
cd experiments/depth_increasing_curriculum
bash env/build_env.sh

# Depth-Increasing (cosine schedule on MATH)
CUDA_VISIBLE_DEVICES=0,1 \
accelerate launch --mixed_precision bf16 --num_processes 2 \
  --use_deepspeed --zero_stage 3 main.py \
  mode=train model=qwen1.5b task=math \
  algorithm.e2h_args.curriculum_schedule=cosine
```

### 3. Hint-Decreasing Curriculum

Implemented as our **Hint-Decreasing Curriculum (HDC)** under GRPO, with [UFT](https://github.com/liumy2010/UFT) ([Liu et al., 2025](https://arxiv.org/abs/2505.16984)) used as the conceptual reference for decreasing teacher guidance during the transition to RL. This is not the original UFT algorithm run unchanged: our hint schedule is task-aware and chooses stage units from the task's actual chain-of-thought, such as CoT segments, answer prefixes, operations, or action lines. Do not simply split by token count or newline, because those boundaries can cut through semantically incomplete reasoning steps. See [experiments/hint_decreasing_curriculum/README.md](experiments/hint_decreasing_curriculum/README.md) for the full list of changes.

```bash
cd experiments/hint_decreasing_curriculum
bash install.sh

# Hint-Decreasing (UFT-inspired schedule on Countdown)
python run.py --model Qwen/Qwen2.5-1.5B --data countdown --algo uft --T_hint 300
```

---

## How to Apply Curriculum Learning to Your Own LLM

This section guides you through adding either curriculum strategy to your own transformer training pipeline. The core logic is in `curriculum_schedules.py` (framework-agnostic) and `integrate_curriculum.py` (reference integration helpers).

### Option A: Copy the schedule library directly

```bash
cp curriculum_schedules.py /your/project/
cp integrate_curriculum.py /your/project/
```

Edit `integrate_curriculum.py` to remove the local import and import from your copy instead.

### Option B: Use an AI coding assistant (recommended)

The schedule functions are small and self-contained. Prompt an AI coding assistant (Claude, GPT Codex, GLM, etc.) to integrate them. Use the templates below.

#### For Depth-Increasing Curriculum

```
I want to add a depth-increasing curriculum to my LLM training loop.
I have a dataset where each example has a "difficulty_level" field (int 0–4).

Here is the schedule logic I want to use:

[PASTE THE CONTENTS OF curriculum_schedules.py — DepthIncreasingSchedule class]

Please integrate this into my training loop:
[PASTE YOUR TRAINING SCRIPT]

At each training step `t`, the sampler should select `batch_size` examples
weighted by the schedule probability for each difficulty level.
Early in training, easier examples should dominate; later, harder ones.
```

#### For Hint-Decreasing Curriculum

```
I want to add a hint-decreasing curriculum to my LLM training loop.
I have teacher chain-of-thought (CoT) solutions for each training example.
Before implementing the schedule, inspect the CoT format and define semantically complete hint units.
Do not blindly split by token count or newline; for planning/action tasks, use complete action or state-transition units.

Here is the hint-scheduling logic I want to use:

[PASTE THE CONTENTS OF curriculum_schedules.py — HintDecreasingSchedule class]

Here is the loss-combination logic:

[PASTE THE CONTENTS OF integrate_curriculum.py — compute_curriculum_loss function]

Please integrate this into my training loop:
[PASTE YOUR TRAINING SCRIPT]

At each step t:
1. Build task-specific hint units from the teacher CoT.
2. Sample hint_length from HintDecreasingSchedule.sample_hint_length(t, max_hint_units, num_slices=5).
3. Prepend the first hint_length units of the teacher CoT to the prompt.
4. Create a binary hint_mask marking which positions are hints.
5. Compute RL loss as usual, and add sft_loss_coef * CE(logits, hint_labels) on hint positions.
6. After T_hint steps, hints are fully removed and training is pure RL.
```

#### Key Integration Points

| Component | What to change | Where |
|---|---|---|
| **Data sampling** | Replace uniform sampler with `CurriculumLevelSampler` | DataLoader / Sampler |
| **Prompt construction** | Prepend truncated hint tokens before response | Tokenization step |
| **Loss function** | Add `compute_curriculum_loss` on top of RL loss | Training step |
| **Step counter** | Pass current `global_step` to schedule functions | Training loop |

---

## Citation

If you use this code or find the paper helpful, please cite:

```bibtex
@article{dake2025provable,
  title={Provable Sample Efficiency of Curriculum Post-Training for Transformer Reasoning},
  author={Dake Bu, Wei Huang, Andi Han, Atsushi Nitanda, Hau-San Wong, Qingfu Zhang, Taiji Suzuki},
  journal={arXiv preprint arXiv:2511.07372},
  year={2025}
}
```

If you use the **Depth-Increasing Curriculum** experiments, please also cite E2H-Reasoning as the reference work for easy-to-hard GRPO curricula:

```bibtex
@article{parashar2025curriculum,
  title={Curriculum Reinforcement Learning from Easy to Hard Tasks Improves LLM Reasoning},
  author={Parashar, Shubham and Gui, Shurui and Li, Xiner and Ling, Hongyi
          and Vemuri, Sushil and Olson, Blake and Li, Eric and Zhang, Yu
          and Caverlee, James and Kalathil, Dileep and Ji, Shuiwang},
  journal={arXiv preprint arXiv:2506.06632},
  year={2025}
}
```

If you use the **Hint-Decreasing Curriculum** experiments, please also cite UFT as the reference work for teacher-guided-to-RL fine-tuning:

```bibtex
@article{liu2025UFT,
  author={Liu, Mingyang and Farina, Gabriele and Ozdaglar, Asuman},
  title={UFT: Unifying Supervised and Reinforcement Fine-Tuning},
  journal={arXiv preprint arXiv:2505.16984},
  year={2025}
}
```

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Sub-components and third-party-derived utilities retain their original licenses:
- `experiments/depth_increasing_curriculum/` — DIC implementation with components and design references from [E2H-Reasoning](https://github.com/divelab/E2H-Reasoning) (MIT License)
- `experiments/hint_decreasing_curriculum/` — HDC implementation with components and design references from [UFT](https://github.com/liumy2010/UFT) (Apache License 2.0)

---

## Attribution

The Depth-Increasing Curriculum implementation in `experiments/depth_increasing_curriculum/` is our DIC/GRPO implementation, developed with [E2H-Reasoning](https://github.com/divelab/E2H-Reasoning) by Parashar et al. ([arXiv:2506.06632](https://arxiv.org/abs/2506.06632)) as the main external reference. We changed the sampler integration, task interfaces, reward/evaluation code, rollout stack, and schedule support. See `experiments/depth_increasing_curriculum/THIRD_PARTY_NOTICE` for third-party attribution details.

The Hint-Decreasing Curriculum implementation in `experiments/hint_decreasing_curriculum/` is our task-aware HDC/GRPO hint curriculum, developed with [UFT](https://github.com/liumy2010/UFT) by Liu, Farina, and Ozdaglar ([arXiv:2505.16984](https://arxiv.org/abs/2505.16984)) as the main conceptual reference. The released implementation uses task-specific hint units rather than treating UFT as an unchanged black-box algorithm. See `experiments/hint_decreasing_curriculum/THIRD_PARTY_NOTICE` for third-party attribution details.
