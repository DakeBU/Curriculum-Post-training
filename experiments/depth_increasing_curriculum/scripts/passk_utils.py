import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from omegaconf import OmegaConf
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.datasets import prompt_template


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_task_args(task):
    return OmegaConf.load(os.path.join(PROJECT_ROOT, "config", "task", f"{task}.yaml")).args


def build_llm_and_tokenizer(
    model_path,
    cfg_task,
    tensor_parallel_size,
    seed,
    enable_lora,
    gpu_memory_utilization,
    max_num_seqs,
    max_num_batched_tokens,
):
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        tensor_parallel_size=tensor_parallel_size,
        dtype="bfloat16",
        seed=seed,
        max_model_len=int(cfg_task.max_prompt_length + cfg_task.max_completion_length),
        task="generate",
        enable_lora=enable_lora,
        max_lora_rank=64,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    tokenizer = llm.get_tokenizer()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return llm, tokenizer


def load_eval_dataset(cfg_task, tokenizer, seed, test_size, test_levels):
    dataset = load_dataset(cfg_task.path)["test"]
    if test_levels:
        wanted_levels = set(test_levels)
        dataset = dataset.filter(lambda row: row["level"] in wanted_levels)
    if test_size is not None:
        dataset = dataset.select(range(min(test_size, len(dataset))))
    dataset = dataset.shuffle(seed=seed)
    dataset = dataset.map(
        prompt_template,
        fn_kwargs={
            "system_content": cfg_task.system_content,
            "user_content": cfg_task.user_content,
            "assistant_content": cfg_task.assistant_content,
            "tokenizer": tokenizer,
            "teacher_cot_field": cfg_task.get("teacher_cot_field", "solution"),
            "teacher_cot_granularity": cfg_task.get("teacher_cot_granularity", "token"),
            "uft_prefix_target": cfg_task.get("uft_prefix_target", "think"),
            "uft_bridge_text": cfg_task.get("uft_bridge_text", "I will now provide the action sequence."),
        },
    )
    return dataset


def build_sampling_params(ks, temperature, top_p, top_k, max_completion_tokens, seed):
    max_k = max(ks)
    return SamplingParams(
        n=max_k,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_completion_tokens,
        min_tokens=1,
        seed=seed,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )


def compute_passk_curve(
    llm,
    sampling_params,
    dataset,
    reward_fn,
    format_reward_threshold,
    ks,
    adapter_name,
    adapter_path,
    lora_int_id,
    prompt_field="prompt",
    completion_prefix_field=None,
):
    prompts = dataset[prompt_field]
    answers = dataset["answer"]
    questions = dataset["question"]
    solutions = dataset["solution"]
    if completion_prefix_field and completion_prefix_field in dataset.column_names:
        completion_prefixes = dataset[completion_prefix_field]
    else:
        completion_prefixes = [""] * len(prompts)
    max_k = max(ks)

    if adapter_path:
        outputs = llm.generate(
            prompts,
            sampling_params,
            lora_request=LoRARequest(adapter_name, lora_int_id, adapter_path),
        )
    else:
        outputs = llm.generate(prompts, sampling_params)

    pass_counts = {k: 0 for k in ks}
    for sample_idx, request_output in enumerate(tqdm(outputs, desc=f"Scoring {adapter_name}")):
        completions = [completion.text for completion in request_output.outputs]
        if len(completions) < max_k:
            completions = completions + [""] * (max_k - len(completions))
        elif len(completions) > max_k:
            completions = completions[:max_k]

        rewards = reward_fn(
            completions=completions,
            completion_prefix=[completion_prefixes[sample_idx]] * len(completions),
            answer=[answers[sample_idx]] * len(completions),
            question=[questions[sample_idx]] * len(completions),
            solution=[solutions[sample_idx]] * len(completions),
        )
        success = np.array([1 if r > format_reward_threshold else 0 for r in rewards], dtype=np.int32)
        success_prefix = np.maximum.accumulate(success)
        for k in ks:
            pass_counts[k] += int(success_prefix[k - 1] > 0)

    total = len(prompts)
    return {str(k): pass_counts[k] / total for k in ks}


def save_curves_json_csv(ks, curves, meta, output_json_path, output_csv_path, csv_label_order):
    payload = {"ks": ks}
    payload.update(curves)
    payload.update(meta)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    with open(output_csv_path, "w", encoding="utf-8") as f:
        f.write("k," + ",".join(csv_label_order) + "\n")
        for k in ks:
            row = [str(k)]
            for label in csv_label_order:
                value = payload.get(label, {}).get(str(k)) if isinstance(payload.get(label), dict) else None
                row.append("" if value is None else str(value))
            f.write(",".join(row) + "\n")

    return payload


def plot_passk_curves(ks, curves, output_png, title, order, markers):
    plt.rcParams["font.size"] = 20
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"

    x = np.arange(len(ks), dtype=np.int32)
    fig, ax = plt.subplots(figsize=(14, 9), dpi=180)
    for label in order:
        if label not in curves:
            continue
        y = np.array([curves[label][str(k)] for k in ks], dtype=np.float32)
        ax.plot(x, y, marker=markers.get(label, "o"), linewidth=3.2, markersize=9, label=label)

    ax.set_xlabel("K", fontsize=24, fontweight="bold")
    ax.set_ylabel("pass@K", fontsize=24, fontweight="bold")
    ax.set_title(title, fontsize=26, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in ks])
    ax.tick_params(axis="both", which="major", labelsize=20, width=2, length=8)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    legend = ax.legend(fontsize=18, frameon=True, loc="lower right")
    for txt in legend.get_texts():
        txt.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_linewidth(2)

    plt.tight_layout()
    fig.savefig(output_png)
    plt.close(fig)
