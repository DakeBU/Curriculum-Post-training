"""
Plug-and-play curriculum schedule functions for transformer LLM fine-tuning.

Implements the two curriculum strategies studied in:
  "Query and Sampling Complexity of Curriculum Reinforcement Learning for Transformers"
  (https://arxiv.org/abs/2511.07372)

Depth-Increasing Curriculum (Algorithm B / Section 3.2):
  Train on tasks of increasing reasoning depth, starting from easy
  (shallow chains) and progressively advancing to hard (deep chains).
  Used with E2H-Reasoning (https://arxiv.org/abs/2506.06632).

Hint-Decreasing Curriculum (Algorithm C / Section 3.3):
  Start with full expert hints (teacher chain-of-thought prefixes) and
  gradually reduce hint length via a cosine schedule until the model
  reasons independently.
  Used with UFT (https://arxiv.org/abs/2505.16984).

Usage:
    from curriculum_schedules import DepthIncreasingSchedule, HintDecreasingSchedule

    # Depth-Increasing: which difficulty level to train on at step t
    schedule = DepthIncreasingSchedule(num_levels=5, total_steps=1000, kind="cosine")
    level_probs = schedule(step=200)  # dict mapping level -> probability

    # Hint-Decreasing: how many hint tokens to reveal at step t
    hint_sched = HintDecreasingSchedule(total_hint_steps=300, upper_prob=0.95, lower_prob=0.05)
    hint_length = hint_sched.sample_hint_length(step=50, max_hint_tokens=100, num_slices=5)
"""

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Depth-Increasing Curriculum
# ---------------------------------------------------------------------------

class DepthIncreasingSchedule:
    """Task-level difficulty sampling schedule.

    At each training step *t*, returns a probability distribution over
    difficulty levels so that easy levels are sampled more often early in
    training and hard levels are sampled more often later.

    Parameters
    ----------
    num_levels : int
        Number of distinct difficulty levels (e.g. 5 for Trivial / Easy /
        Medium / Hard / OOD).
    total_steps : int
        Total number of training iterations ``T``.
    kind : str
        Schedule variant. One of:
        - ``"classic"`` — hard step function, one level at a time.
        - ``"cosine"``  — smooth cosine interpolation from easy-first to hard-first.
        - ``"gaussian"`` — Gaussian center sweeps from easy to hard.
        - ``"balanced"`` — uniform (no curriculum, baseline).
    mu_exp : float
        Exponent controlling Gaussian sweep speed (only for ``kind="gaussian"``).
    sigma : float
        Standard deviation of the Gaussian (only for ``kind="gaussian"``).
    seed : int | None
        RNG seed for reproducibility.
    """

    _VALID_KINDS = {"classic", "cosine", "gaussian", "balanced"}

    def __init__(
        self,
        num_levels: int,
        total_steps: int,
        kind: str = "cosine",
        mu_exp: float = 0.5,
        sigma: float = 0.5,
        seed: Optional[int] = None,
    ):
        if kind not in self._VALID_KINDS:
            raise ValueError(f"kind must be one of {self._VALID_KINDS}, got {kind!r}")
        self.num_levels = num_levels
        self.total_steps = total_steps
        self.kind = kind
        self.mu_exp = mu_exp
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)

    # -- public API --------------------------------------------------------

    def __call__(self, step: int) -> Dict[int, float]:
        """Return {level_index: probability} for the current step."""
        step = max(0, min(step, self.total_steps))
        dispatch = {
            "classic": self._classic,
            "balanced": self._balanced,
            "cosine": self._cosine,
            "gaussian": self._gaussian,
        }
        return dispatch[self.kind](step, self.total_steps, self.num_levels)

    def sample_batch(
        self, step: int, batch_size: int
    ) -> List[int]:
        """Sample *batch_size* level indices according to the schedule."""
        probs = self.__call__(step)
        levels = list(probs.keys())
        weights = [probs[l] for l in levels]
        return self.rng.choice(levels, size=batch_size, p=weights).tolist()

    # -- schedule implementations ------------------------------------------

    @staticmethod
    def _classic(t: int, T: int, n: int) -> Dict[int, float]:
        active = min(int(t * n / T), n - 1)
        return {i: float(i == active) for i in range(n)}

    @staticmethod
    def _balanced(_t: int, _T: int, n: int) -> Dict[int, float]:
        return {i: 1.0 / n for i in range(n)}

    @staticmethod
    def _cosine(t: int, T: int, n: int) -> Dict[int, float]:
        total = n * (n + 1) / 2.0
        early = {i: (n - i) / total for i in range(n)}
        late = {i: (i + 1) / total for i in range(n)}
        alpha = 0.5 * (1 + math.cos(math.pi * t / T))
        probs = {i: alpha * early[i] + (1 - alpha) * late[i] for i in range(n)}
        p_min = 2 / (n * (n + 1))
        probs = {i: max(probs[i], p_min) for i in probs}
        s = sum(probs.values())
        return {i: probs[i] / s for i in probs}

    def _gaussian(self, t: int, T: int, n: int) -> Dict[int, float]:
        mu = (t / T) ** self.mu_exp * (n - 1)
        base = [math.exp(-((i - mu) ** 2) / (2 * self.sigma ** 2)) for i in range(n)]
        s = sum(base)
        return {i: b / s for i, b in enumerate(base)}


# ---------------------------------------------------------------------------
# Hint-Decreasing Curriculum
# ---------------------------------------------------------------------------

class HintDecreasingSchedule:
    """Token-level hint-length schedule.

    At each training step *t*, decides how many expert hint tokens to
    prepend to the prompt.  The hint probability follows a cosine decay
    from *upper_prob* down to *lower_prob* over ``total_hint_steps``.
    After ``total_hint_steps``, no hints are given.

    Parameters
    ----------
    total_hint_steps : int
        Number of steps over which hints are gradually removed (``T_hint``).
    upper_prob : float
        Hint keep-probability at step 0 (close to 1.0 = almost full hint).
    lower_prob : float
        Hint keep-probability at step ``T_hint`` (close to 0.0 = almost no hint).
    seed : int | None
        RNG seed.
    """

    def __init__(
        self,
        total_hint_steps: int = 300,
        upper_prob: float = 0.95,
        lower_prob: float = 0.05,
        seed: Optional[int] = None,
    ):
        self.total_hint_steps = total_hint_steps
        self.upper_prob = upper_prob
        self.lower_prob = lower_prob
        self.rng = np.random.default_rng(seed)

    # -- public API --------------------------------------------------------

    def get_keep_prob(self, step: int) -> float:
        """Cosine-scheduled probability of keeping a hint segment at *step*."""
        if step >= self.total_hint_steps:
            return 0.0
        t = max(0.0, step)
        return (
            self.lower_prob
            + 0.5 * (self.upper_prob - self.lower_prob)
            * (1 + math.cos(math.pi * t / self.total_hint_steps))
        )

    def sample_hint_length(
        self,
        step: int,
        max_hint_tokens: int,
        num_slices: int = 5,
    ) -> int:
        """Sample how many hint tokens to reveal.

        The hint is divided into *num_slices* equal segments.  Each
        segment is independently kept with probability
        :meth:`get_keep_prob`.  The returned length is the cumulative
        token count of kept segments from the **beginning**.

        Parameters
        ----------
        step : int
            Current training step.
        max_hint_tokens : int
            Total number of hint tokens available.
        num_slices : int
            Number of equal segments to partition the hint into.

        Returns
        -------
        int
            Number of hint tokens to prepend (0 = no hint).
        """
        if step >= self.total_hint_steps or max_hint_tokens <= 0 or num_slices <= 0:
            return 0

        prob = self.get_keep_prob(step)
        num = min(num_slices, max_hint_tokens)
        separation = [round(s / num * max_hint_tokens) for s in range(num + 1)]
        separation[-1] = max_hint_tokens

        # Bernoulli trial for each separation point (except the last).
        keep = self.rng.choice(
            [0, 1],
            size=len(separation) - 1,
            p=[1.0 - prob, prob],
        )
        slice_idx = int(keep.sum())
        return separation[slice_idx]

    def get_hint_mask(
        self,
        step: int,
        hint_length: int,
        total_seq_len: int,
    ) -> List[int]:
        """Return a binary mask (0/1) marking hint token positions.

        The hint is assumed to occupy the *last* ``hint_length`` positions
        of the prompt portion of the sequence (i.e. positions
        ``total_seq_len - hint_length`` through ``total_seq_len - 1``).

        Returns
        -------
        list[int]
            Mask of length *total_seq_len*.  ``1`` at hint positions.
        """
        mask = [0] * total_seq_len
        start = total_seq_len - hint_length
        for i in range(start, total_seq_len):
            mask[i] = 1
        return mask
