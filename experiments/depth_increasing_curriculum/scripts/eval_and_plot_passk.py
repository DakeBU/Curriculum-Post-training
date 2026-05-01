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
    parser.add_argument("--task", type=str, default="countdown")
    parser.add_argument("--base_model_path", required=True)
    parser.add_argument("--e2h_adapter_path", required=True)
    parser.add_argument("--uft_adapter_path", required=True)
    parser.add_argument("--no_curr_adapter_path", default=None)
    parser.add_argument("--no_curr_curve_label", type=str, default="No-Curriculum")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--output_prefix", type=str, default=None)
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--max_k", type=int, default=256)
    parser.add_argument("--tensor_parallel_size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_completion_tokens", type=int, default=512)
    parser.add_argument("--title", type=str, default=None)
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

    cfg_task = load_task_args(args.task)
    if args.title is None:
        args.title = f"{args.task.capitalize()} pass@K Comparison"
    if args.output_prefix is None:
        if args.no_curr_adapter_path:
            if args.task == "countdown":
                args.output_prefix = "passk_countdown_4curves"
            else:
                args.output_prefix = f"passk_{args.task}_4curves"
        elif args.task == "countdown":
            args.output_prefix = "passk_countdown_e2h_vs_uft_vs_base"
        else:
            args.output_prefix = f"passk_{args.task}_e2h_vs_uft_vs_base"

    llm, tokenizer = build_llm_and_tokenizer(
        model_path=args.base_model_path,
        cfg_task=cfg_task,
        tensor_parallel_size=args.tensor_parallel_size,
        seed=args.seed,
        enable_lora=True,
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

    reward_fn = get_reward_fn(cfg_task)
    ks = sorted(args.ks)
    max_k = max(ks)
    if max_k != args.max_k:
        raise ValueError(f"--max_k ({args.max_k}) must equal max(--ks) ({max_k})")

    sampling_params = build_sampling_params(
        ks=ks,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_completion_tokens=args.max_completion_tokens,
        seed=args.seed,
    )

    e2h_passk = compute_passk_curve(
        llm=llm,
        sampling_params=sampling_params,
        dataset=dataset,
        reward_fn=reward_fn,
        format_reward_threshold=float(cfg_task.format_reward),
        ks=ks,
        adapter_name="e2h_adapter",
        adapter_path=args.e2h_adapter_path,
        lora_int_id=1,
        prompt_field=base_prompt_field,
        completion_prefix_field=base_completion_prefix_field,
    )

    uft_passk = compute_passk_curve(
        llm=llm,
        sampling_params=sampling_params,
        dataset=dataset,
        reward_fn=reward_fn,
        format_reward_threshold=float(cfg_task.format_reward),
        ks=ks,
        adapter_name="uft_adapter",
        adapter_path=args.uft_adapter_path,
        lora_int_id=2,
        prompt_field=uft_prompt_field,
        completion_prefix_field=uft_completion_prefix_field,
    )

    base_passk = compute_passk_curve(
        llm=llm,
        sampling_params=sampling_params,
        dataset=dataset,
        reward_fn=reward_fn,
        format_reward_threshold=float(cfg_task.format_reward),
        ks=ks,
        adapter_name="base_model",
        adapter_path=None,
        lora_int_id=0,
        prompt_field=base_prompt_field,
        completion_prefix_field=base_completion_prefix_field,
    )

    no_curr_passk = None
    if args.no_curr_adapter_path:
        no_curr_passk = compute_passk_curve(
            llm=llm,
            sampling_params=sampling_params,
            dataset=dataset,
            reward_fn=reward_fn,
            format_reward_threshold=float(cfg_task.format_reward),
            ks=ks,
            adapter_name="no_curr_adapter",
            adapter_path=args.no_curr_adapter_path,
            lora_int_id=3,
            prompt_field=base_prompt_field,
            completion_prefix_field=base_completion_prefix_field,
        )

    curves = {
        "Base Model": base_passk,
        "Depth-increasing Curriculum": e2h_passk,
        "Hint-Decreasing Curriculum": uft_passk,
    }
    if no_curr_passk is not None:
        curves[args.no_curr_curve_label] = no_curr_passk
    meta = {
        "base_model_path": args.base_model_path,
        "e2h_adapter_path": args.e2h_adapter_path,
        "uft_adapter_path": args.uft_adapter_path,
        "no_curr_adapter_path": args.no_curr_adapter_path,
        "no_curr_curve_label": args.no_curr_curve_label,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
    }
    json_path = os.path.join(args.output_dir, f"{args.output_prefix}.json")
    csv_path = os.path.join(args.output_dir, f"{args.output_prefix}.csv")
    canonical_labels = [
        "Base Model",
        args.no_curr_curve_label,
        "Depth-increasing Curriculum",
        "Hint-Decreasing Curriculum",
    ]
    csv_label_order = []
    for label in canonical_labels:
        if isinstance(curves.get(label), dict):
            csv_label_order.append(label)

    result = save_curves_json_csv(
        ks=ks,
        curves=curves,
        meta=meta,
        output_json_path=json_path,
        output_csv_path=csv_path,
        csv_label_order=csv_label_order,
    )

    png_path = os.path.join(args.output_dir, f"{args.output_prefix}.png")
    marker_map = {
        "Base Model": "^",
        "Depth-increasing Curriculum": "o",
        "Hint-Decreasing Curriculum": "s",
    }
    if no_curr_passk is not None:
        marker_map[args.no_curr_curve_label] = "D"
    plot_passk_curves(
        ks=ks,
        curves=curves,
        output_png=png_path,
        title=args.title,
        order=csv_label_order,
        markers=marker_map,
    )

    print("Saved:")
    print(json_path)
    print(csv_path)
    print(png_path)
    print("Results:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
