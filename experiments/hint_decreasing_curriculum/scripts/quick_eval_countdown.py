#!/usr/bin/env python3
"""
Quick sanity-check evaluator for the Countdown task.

This is meant to debug "0% accuracy" issues by evaluating:
  - a base HF model (e.g. Qwen/Qwen2.5-0.5B), and/or
  - a local checkpoint directory produced by this repo (e.g. checkpoints/.../actor/global_step_500)

It uses the repo's official scoring function: verl.utils.reward_score.countdown.compute_score.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from verl.utils.reward_score.countdown import compute_score


def _prompt_to_text(prompt_obj: Any) -> str:
    # In our parquet files, prompt is usually stored as numpy.ndarray (dtype=object) of dicts.
    if isinstance(prompt_obj, np.ndarray):
        prompt_obj = prompt_obj.tolist()
    if isinstance(prompt_obj, dict):
        prompt_obj = [prompt_obj]
    if isinstance(prompt_obj, (list, tuple)) and prompt_obj and isinstance(prompt_obj[0], dict):
        return str(prompt_obj[0].get("content", ""))
    return str(prompt_obj)


@dataclass(frozen=True)
class EvalResult:
    accuracy: float
    counts: dict[str, int]


@torch.inference_mode()
def evaluate(
    *,
    model_path: str,
    data_path: str,
    max_samples: int | None,
    max_new_tokens: int,
    device: str,
    dtype: str,
    seed: int,
    out_json: str | None,
) -> EvalResult:
    torch.manual_seed(seed)
    np.random.seed(seed)

    df = pd.read_parquet(data_path)
    if max_samples is not None:
        df = df.iloc[: max(int(max_samples), 0)]

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    torch_dtype = {
        "auto": "auto",
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[dtype]

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        device_map=None,
    ).to(device)
    model.eval()

    counts: Counter[str] = Counter()
    n_correct = 0

    for _, row in df.iterrows():
        prompt_text = _prompt_to_text(row["prompt"])
        ground_truth = row["reward_model"]["ground_truth"]

        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
        output_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )[0]
        out_text = tokenizer.decode(output_ids, skip_special_tokens=False)

        score, t = compute_score(
            solution_str=out_text,
            ground_truth=ground_truth,
            format_score=0.1,
            score=1.0,
            return_type=True,
        )
        counts[t] += 1
        if score >= 1.0 - 1e-6:
            n_correct += 1

    total = max(int(len(df)), 1)
    result = EvalResult(accuracy=n_correct / total, counts=dict(counts))

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps({"accuracy": result.accuracy, "counts": result.counts}, indent=2))

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="HF model id or local checkpoint dir")
    parser.add_argument("--data", default="data/countdown/test.parquet", help="Path to parquet (e.g. test.parquet)")
    parser.add_argument("--max-samples", type=int, default=128, help="Number of examples to evaluate (default: 128)")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Generation cap (default: 256)")
    parser.add_argument("--device", default="cuda", help="cuda / cpu")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-json", default="", help="Optional: write a small JSON summary")
    args = parser.parse_args()

    res = evaluate(
        model_path=args.model,
        data_path=args.data,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
        out_json=args.out_json or None,
    )

    print(f"Model: {args.model}")
    print(f"Data: {args.data}")
    print(f"Samples: {args.max_samples}")
    print(f"Accuracy: {res.accuracy * 100:.2f}%")
    print("Counts:")
    for k, v in sorted(res.counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

