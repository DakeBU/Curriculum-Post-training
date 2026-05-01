#!/usr/bin/env python3
"""
Build lightweight parquet files for downstream analysis notebooks.

Why this exists
---------------
Curriculum_EoH uses HuggingFace Datasets at runtime (see `src/datasets.py`), so
the raw data is not stored as local parquet in this repo by default.

Our analysis notebooks (e.g. `mark/Countdown_CoverageCoefficient_Ratio.ipynb`)
operate over a simple, uniform schema:

  - prompt: str
  - hint_steps: list[str]   # step-wise expert trace
  - gt: str                 # ground-truth final answer (string)
  - task: str

This script downloads the same HF datasets used by Curriculum_EoH and writes
parquets in `mark/repos/Curriculum_EoH/data/<task>/<split>.parquet`.

Notes
-----
This is intentionally minimal and does NOT try to exactly reproduce chat-template
tokenization from training. It produces a plain-text prompt compatible with
analysis code.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from datasets import load_dataset


@dataclass(frozen=True)
class TaskSpec:
    hf_path: str
    prompt_builder: callable
    steps_builder: callable
    gt_builder: callable


def _normalize_lines(text: str) -> list[str]:
    lines = [ln.strip() for ln in (text or "").splitlines()]
    return [ln for ln in lines if ln]


def _prompt_eoh_generic(task: str, question: str) -> str:
    # Keep it plain-text; analysis notebooks will apply their own tokenization.
    if task == "gsm8k":
        return (
            "Solve the following math problem.\n"
            f"{question}\n\n"
            "Show your work in <think></think> and put the final answer in <answer></answer>.\n"
        )
    if task == "blocksworld":
        return (
            "I am playing with a set of blocks where I need to arrange the blocks into stacks.\n"
            f"Initial state: {question}\n"
            "Show your work in <think></think> and put the action sequence in <answer></answer>.\n"
        )
    return f"{question}\n"


def _steps_from_solution_field(solution: str) -> list[str]:
    # EoH datasets have a `solution` string with newline-separated steps.
    # For GSM8K it is chain-of-thought style lines + a final `####` line.
    # We keep only the reasoning lines, dropping the final answer marker if present.
    lines = _normalize_lines(solution)
    cleaned: list[str] = []
    for ln in lines:
        if ln.strip().startswith("####"):
            break
        cleaned.append(ln)
    return cleaned


def _gt_from_answer_field(answer: Any, solution: str) -> str:
    # GSM8K has both numeric `answer` and `solution` ending with `#### <final>`.
    # Blocksworld `answer` is a text goal state; still keep it as a string.
    if isinstance(answer, (int, float)) and not (isinstance(answer, bool)):
        return str(answer)
    # Try parse from `####` if present.
    if isinstance(solution, str) and "####" in solution:
        tail = solution.split("####", 1)[1].strip()
        if tail:
            return tail.splitlines()[0].strip()
    return str(answer)


def _make_task_specs() -> dict[str, TaskSpec]:
    return {
        "gsm8k": TaskSpec(
            hf_path="divelab/gsm8k",
            prompt_builder=lambda ex: _prompt_eoh_generic("gsm8k", ex["question"]),
            steps_builder=lambda ex: _steps_from_solution_field(ex.get("solution", "")),
            gt_builder=lambda ex: _gt_from_answer_field(ex.get("answer"), ex.get("solution", "")),
        ),
        "blocksworld": TaskSpec(
            hf_path="divelab/blocksworld",
            prompt_builder=lambda ex: _prompt_eoh_generic("blocksworld", ex["question"]),
            steps_builder=lambda ex: _steps_from_solution_field(ex.get("solution", "")),
            gt_builder=lambda ex: _gt_from_answer_field(ex.get("answer"), ex.get("solution", "")),
        ),
    }


def _iter_rows(ds: Iterable[dict[str, Any]], task: str, spec: TaskSpec) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ex in ds:
        prompt = spec.prompt_builder(ex)
        hint_steps = spec.steps_builder(ex)
        gt = spec.gt_builder(ex)
        rows.append({"task": task, "prompt": prompt, "hint_steps": hint_steps, "gt": gt})
    return rows


def main() -> None:
    specs = _make_task_specs()

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(specs.keys()), required=True)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[1] / "data"))
    parser.add_argument("--limit", type=int, default=0, help="Optional: limit number of rows (0 = no limit)")
    args = parser.parse_args()

    spec = specs[args.task]
    print(f"[build_hf_parquet] Loading HF dataset: {spec.hf_path} (split={args.split})")
    ds = load_dataset(spec.hf_path, split=args.split)
    if args.limit and args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    rows = _iter_rows(ds, args.task, spec)
    df = pd.DataFrame(rows)

    out_dir = Path(args.out_dir) / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.split}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"[build_hf_parquet] Wrote: {out_path} (rows={len(df)})")


if __name__ == "__main__":
    main()

