"""
Integration helpers: plug curriculum schedules into a transformer RL training loop.

This module provides thin wrappers that demonstrate how to integrate
``DepthIncreasingSchedule`` and ``HintDecreasingSchedule`` into common
LLM training patterns:

  1. **Difficulty-level sampling** — which examples to draw at each step.
  2. **Hint token prepending** — how many teacher-CoT tokens to show.
  3. **Loss computation** — combining RL reward loss with optional
     hint-supervision (SFT) loss.

These are *reference implementations* meant to be adapted to your
specific framework (TRL, VERL, custom, etc.) with the help of an
AI coding assistant.  See README.md for detailed prompting recipes.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from curriculum_schedules import DepthIncreasingSchedule, HintDecreasingSchedule


# ---------------------------------------------------------------------------
# Depth-Increasing: dataset sampler wrapper
# ---------------------------------------------------------------------------

class CurriculumLevelSampler:
    """Wraps a flat dataset with per-example difficulty levels into a
    curriculum-aware sampler.

    Parameters
    ----------
    dataset : list-like with a ``level`` field on each element.
    batch_size : int
    schedule : DepthIncreasingSchedule
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        schedule: DepthIncreasingSchedule,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.schedule = schedule

        # Pre-group indices by level
        self._indices_by_level: Dict[int, List[int]] = {}
        for idx, item in enumerate(dataset):
            level = int(item["level"]) if hasattr(item, "__getitem__") else int(getattr(item, "level", 0))
            self._indices_by_level.setdefault(level, []).append(idx)

    def __call__(self, step: int) -> List[int]:
        """Return *batch_size* dataset indices sampled by the curriculum."""
        level_indices = self.schedule.sample_batch(step, self.batch_size)
        out: List[int] = []
        rng = torch.Generator()
        rng.manual_seed(step)
        for level in level_indices:
            pool = self._indices_by_level.get(level, [])
            if pool:
                out.append(pool[torch.randint(len(pool), (1,), generator=rng).item()])
        return out


# ---------------------------------------------------------------------------
# Hint-Decreasing: prompt builder
# ---------------------------------------------------------------------------

def build_hint_prompt(
    base_prompt_tokens: List[int],
    hint_tokens: List[int],
    hint_length: int,
) -> Tuple[List[int], List[int]]:
    """Prepend *hint_length* hint tokens to the base prompt.

    Returns
    -------
    input_ids : list[int]
        Combined token sequence ``[base_prompt | hint[:hint_length]]``.
    hint_mask : list[int]
        Binary mask (1 = hint token, 0 = not hint), same length as *input_ids*.
    """
    truncated_hint = hint_tokens[:hint_length] if hint_length > 0 else []
    input_ids = base_prompt_tokens + truncated_hint
    hint_mask = [0] * len(base_prompt_tokens) + [1] * len(truncated_hint)
    return input_ids, hint_mask


# ---------------------------------------------------------------------------
# Hint-Decreasing: loss computation
# ---------------------------------------------------------------------------

def compute_curriculum_loss(
    rl_loss: torch.Tensor,
    logits: torch.Tensor,               # [batch, seq_len, vocab]
    hint_labels: torch.Tensor,          # [batch, seq_len]  (-100 for non-hint)
    hint_mask: torch.Tensor,            # [batch, seq_len]  (1 for hint, 0 for rest)
    sft_loss_coef: float = 0.1,
    entropy_coeff: float = 0.001,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Combine RL policy-gradient loss with optional hint SFT loss.

    The total objective is::

        L = L_RL  +  sft_loss_coef * CE(logits, hint_labels)
            - entropy_coeff * H(\\pi)

    Parameters
    ----------
    rl_loss : tensor
        Scalar RL loss (e.g. GRPO / PPO policy loss).
    logits : tensor [B, S, V]
        Model logits over the full sequence.
    hint_labels : tensor [B, S]
        Target token ids for hint positions; use ``-100`` to ignore.
    hint_mask : tensor [B, S]
        Binary mask indicating hint token positions.
    sft_loss_coef : float
        Weight for the cross-entropy SFT loss on hints.
    entropy_coeff : float
        Weight for the entropy regulariser (sign: subtracted).

    Returns
    -------
    total_loss : tensor
    info : dict
        Auxiliary scalars for logging.
    """
    # SFT loss on hint tokens only
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = hint_labels[:, 1:].contiguous()
    shift_mask = hint_mask[:, :-1].contiguous()

    sft_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    )
    sft_loss = (sft_loss * shift_mask.view(-1)).sum() / max(shift_mask.sum(), 1)

    # Entropy
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1).mean()

    total = rl_loss + sft_loss_coef * sft_loss - entropy_coeff * entropy

    info = {
        "rl_loss": rl_loss.item(),
        "sft_loss": sft_loss.item(),
        "entropy": entropy.item(),
        "total_loss": total.item(),
    }
    return total, info
