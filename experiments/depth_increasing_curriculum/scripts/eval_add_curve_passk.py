#!/usr/bin/env python3
import argparse
import json
import os
import sys

from transformers import set_seed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rewards import get_reward_fn
from scripts.passk_utils import (
    build_llm_and_tokenizer,
    build_sampling_params,
    compute_passk_curve,
    ensure_dir,
    load_eval_dataset,
    load_task_args,
    plot_passk_curves,
    save_curves_json_csv,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", required=True)
    parser.add_argument("--existing_json", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--output_prefix", type=str, default=None)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--new_curve_label", required=True)
    parser.add_argument("--new_adapter_path", default=None)
    parser.add_argument("--task", default="countdown")
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--max_k", type=int, default=256)
    parser.add_argument("--tensor_parallel_size", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_completion_tokens", type=int, default=512)
    parser.add_argument("--test_size", type=int, default=1024)
    parser.add_argument("--test_levels", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.82)
    parser.add_argument("--max_num_seqs", type=int, default=128)
    parser.add_argument("--max_num_batched_tokens", type=int, default=8192)
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    set_seed(args.seed)
    ks = sorted(args.ks)
    if max(ks) != args.max_k:
        raise ValueError("--max_k must equal max(--ks)")

    with open(args.existing_json, "r", encoding="utf-8") as f:
        existing = json.load(f)

    cfg_task = load_task_args(args.task)
    llm, tokenizer = build_llm_and_tokenizer(
        model_path=args.base_model_path,
        cfg_task=cfg_task,
        tensor_parallel_size=args.tensor_parallel_size,
        seed=args.seed,
        enable_lora=bool(args.new_adapter_path),
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
    )

    dataset = load_eval_dataset(
        cfg_task=cfg_task,
        tokenizer=tokenizer,
        seed=args.seed,
        test_size=args.test_size,
        test_levels=args.test_levels,
    )
    base_prompt_field = cfg_task.get("passk_prompt_field", "prompt")
    base_completion_prefix_field = cfg_task.get("passk_completion_prefix_field", None)
    uft_prompt_field = cfg_task.get("uft_eval_prompt_field", base_prompt_field)
    uft_completion_prefix_field = cfg_task.get("uft_eval_completion_prefix_field", base_completion_prefix_field)

    if args.new_curve_label == "Hint-Decreasing Curriculum":
        prompt_field = uft_prompt_field
        completion_prefix_field = uft_completion_prefix_field
    else:
        prompt_field = base_prompt_field
        completion_prefix_field = base_completion_prefix_field

    sampling_params = build_sampling_params(
        ks=ks,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_completion_tokens=args.max_completion_tokens,
        seed=args.seed,
    )
    reward_fn = get_reward_fn(cfg_task)
    new_curve = compute_passk_curve(
        llm=llm,
        sampling_params=sampling_params,
        dataset=dataset,
        reward_fn=reward_fn,
        format_reward_threshold=float(cfg_task.format_reward),
        ks=ks,
        adapter_name="new_curve",
        adapter_path=args.new_adapter_path,
        lora_int_id=3,
        prompt_field=prompt_field,
        completion_prefix_field=completion_prefix_field,
    )

    curves = {
        "Base Model": existing.get("Base Model"),
        "No-Curriculum": existing.get("No-Curriculum"),
        "Depth-increasing Curriculum": existing.get("Depth-increasing Curriculum"),
        "Hint-Decreasing Curriculum": existing.get("Hint-Decreasing Curriculum"),
    }
    curves[args.new_curve_label] = new_curve
    meta = {
        "base_model_path": args.base_model_path,
        "new_curve_label": args.new_curve_label,
        "new_adapter_path": args.new_adapter_path,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
    }
    if args.title is None:
        args.title = f"{args.task.capitalize()} pass@K Comparison"
    if args.output_prefix is None:
        args.output_prefix = f"passk_{args.task}_4curves"

    json_path = os.path.join(args.output_dir, f"{args.output_prefix}.json")
    csv_path = os.path.join(args.output_dir, f"{args.output_prefix}.csv")
    png_path = os.path.join(args.output_dir, f"{args.output_prefix}.png")

    canonical_labels = [
        "Base Model",
        "No-Curriculum",
        args.new_curve_label,
        "Depth-increasing Curriculum",
        "Hint-Decreasing Curriculum",
    ]
    labels = []
    for label in canonical_labels:
        if label not in labels and isinstance(curves.get(label), dict):
            labels.append(label)
    for label, curve in curves.items():
        if label not in labels and isinstance(curve, dict):
            labels.append(label)

    marker_map = {
        "Base Model": "^",
        "No-Curriculum": "D",
        "Depth-increasing Curriculum": "o",
        "Hint-Decreasing Curriculum": "s",
    }
    if args.new_curve_label not in marker_map:
        marker_map[args.new_curve_label] = "D"

    payload = save_curves_json_csv(
        ks=ks,
        curves=curves,
        meta=meta,
        output_json_path=json_path,
        output_csv_path=csv_path,
        csv_label_order=labels,
    )

    plot_passk_curves(
        ks=ks,
        curves={k: v for k, v in payload.items() if isinstance(v, dict)},
        output_png=png_path,
        title=args.title,
        order=labels,
        markers=marker_map,
    )
    print(json_path)
    print(csv_path)
    print(png_path)


if __name__ == "__main__":
    main()
