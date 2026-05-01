#!/usr/bin/env python3
"""Sanity-check for DFT step-k similarity on Countdown.

This is a tiny, offline utility to verify that `mode="action_match"` behaves as intended:
- tolerant to whitespace / tags
- tolerant to commutativity for +/*
- strict for -/ and operand order
"""

from verl.utils.reward_score import countdown


def _run(model_line: str, hint_line: str) -> float:
    return countdown.compute_kth_step_similarity(
        f"<think>{model_line}</think>",
        hint_steps=[hint_line],
        k=1,
        mode="action_match",
    )


def main() -> None:
    cases = [
        ("83 + 95 = 178", "83 + 95 = 178", 1.0),
        ("95 + 83 = 178", "83 + 95 = 178", 1.0),  # commutative +
        ("83 * 95 = 7885", "95 * 83 = 7885", 1.0),  # commutative *
        ("178 - 90 = 88", "178 - 90 = 88", 1.0),
        ("90 - 178 = -88", "178 - 90 = 88", 0.0),  # non-commutative -
        ("88 = 178 - 90", "178 - 90 = 88", 1.0),  # swapped sides
    ]

    ok = 0
    for model_line, hint_line, expected in cases:
        got = _run(model_line, hint_line)
        passed = abs(got - expected) < 1e-9
        print(f"{'OK ' if passed else 'BAD'} got={got:.3f} expected={expected:.3f} | model={model_line!r} hint={hint_line!r}")
        ok += int(passed)

    print(f"\nPassed {ok}/{len(cases)} cases.")


if __name__ == "__main__":
    main()

