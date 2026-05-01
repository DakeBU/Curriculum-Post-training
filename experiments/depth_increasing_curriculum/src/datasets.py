import re

from datasets import load_dataset, DatasetDict


def _extract_teacher_cot(example, teacher_cot_field):
    if teacher_cot_field not in example:
        return ""

    raw_value = example.get(teacher_cot_field)
    if raw_value is None:
        return ""

    text = str(raw_value).strip()
    if not text:
        return ""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""

    def _strip_answer_suffix(line):
        answer_markers = ["\\boxed", "####", "</answer>", "final result:", "final answer:", "answer:"]
        lower = line.lower()
        for marker in answer_markers:
            idx = lower.find(marker)
            if idx != -1:
                return line[:idx].strip()
        return line.strip()

    # Keep only reasoning-like prefix text for teacher hints and drop explicit
    # final-answer lines/tails to avoid leaking the target answer as a hint.
    filtered = []
    for line in lines:
        stripped = _strip_answer_suffix(line)
        if stripped:
            filtered.append(stripped)

    return "\n".join(filtered if filtered else lines)


def _extract_teacher_cot_units(example, teacher_cot_field, teacher_cot_granularity):
    teacher_cot = _extract_teacher_cot(example, teacher_cot_field)
    if not teacher_cot:
        return []
    granularity = str(teacher_cot_granularity).lower()
    if granularity == "line":
        return [line.strip() for line in teacher_cot.splitlines() if line.strip()]
    if granularity == "step":
        return _extract_teacher_cot_steps(teacher_cot)
    return []


def _extract_teacher_cot_steps(teacher_cot):
    raw_lines = [line.strip() for line in teacher_cot.splitlines() if line.strip()]
    steps = []
    pending_prefix = ""

    for raw_line in raw_lines:
        line = re.sub(r"^\s*explanation\s*:\s*", "", raw_line, flags=re.IGNORECASE).strip()
        if not line:
            continue

        pieces = [line]
        if ". " in line or "; " in line:
            pieces = re.split(r"(?<=[.!?])\s+|;\s+", line)

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            piece = re.sub(r"\s+", " ", piece).strip()
            if not piece:
                continue
            if pending_prefix:
                piece = f"{pending_prefix} {piece}".strip()
                pending_prefix = ""
            if len(piece.split()) <= 2 and piece.endswith((",", ":")):
                pending_prefix = piece
                continue
            steps.append(piece)

    if pending_prefix:
        steps.append(pending_prefix)

    return steps


def render_chat_prompt(
    example,
    tokenizer,
    system_content,
    user_content,
    assistant_content,
):
    messages = [
        {
            "role": "system",
            "content": system_content.format(**example)
        },
        {
            "role": "user",
            "content": user_content.format(**example)
        },
        {
            "role": "assistant",
            "content": assistant_content.format(**example)
        },
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        continue_final_message=True
    )


def build_uft_answer_prefix_prompt(base_prompt, uft_bridge_text):
    bridge_text = str(uft_bridge_text).strip()
    if not bridge_text:
        bridge_text = "I will now provide the action sequence."
    completion_prefix = f"{bridge_text}\n</think>\n<answer>\n"
    return {
        "prompt_uft_answer_prefix": f"{base_prompt}{completion_prefix}",
        "completion_prefix_uft_answer_prefix": completion_prefix,
    }


def get_dataset(
    cfg,
    tokenizer,
    seed
):

    data = load_dataset(cfg.path)
    datasetdict = DatasetDict()

    teacher_cot_field = cfg.get("teacher_cot_field", "solution")
    teacher_cot_granularity = cfg.get("teacher_cot_granularity", "token")
    uft_prefix_target = cfg.get("uft_prefix_target", "think")
    uft_bridge_text = cfg.get("uft_bridge_text", "I will now provide the action sequence.")

    for split in ["train", "test"]:

        if split not in data:
            raise f"{split} split not in Dataset!!"
        dataset = data[split]

        if cfg.get(f"{split}_levels") is not None:
            dataset = dataset.filter(lambda example: example["level"] in cfg[f"{split}_levels"])
        if cfg.get(f"{split}_size") is not None:
            dataset = dataset.select(range(cfg[f"{split}_size"]))

        dataset = dataset.shuffle(seed=seed)

        dataset = dataset.map(
            prompt_template,
            fn_kwargs={
                    "system_content":cfg.system_content,
                    "user_content":cfg.user_content,
                    "assistant_content":cfg.assistant_content,
                    "tokenizer":tokenizer,
                    "teacher_cot_field": teacher_cot_field,
                    "teacher_cot_granularity": teacher_cot_granularity,
                    "uft_prefix_target": uft_prefix_target,
                    "uft_bridge_text": uft_bridge_text,
                }
        )

        datasetdict[split] = dataset

    return datasetdict


def prompt_template(
    example,
    system_content,
    user_content,
    assistant_content,
    tokenizer,
    teacher_cot_field,
    teacher_cot_granularity,
    uft_prefix_target,
    uft_bridge_text,
):
    example["prompt"] = render_chat_prompt(
        example=example,
        tokenizer=tokenizer,
        system_content=system_content,
        user_content=user_content,
        assistant_content=assistant_content,
    )
    example["teacher_cot"] = _extract_teacher_cot(example, teacher_cot_field)
    example["teacher_cot_units"] = _extract_teacher_cot_units(
        example,
        teacher_cot_field,
        teacher_cot_granularity,
    )
    if str(uft_prefix_target).lower() == "answer":
        example.update(build_uft_answer_prefix_prompt(example["prompt"], uft_bridge_text))
    return example
