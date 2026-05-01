import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from model import ParityTransformer


def _legal_mask(length: int, prev_index: int) -> torch.Tensor:
    idx = torch.arange(length + 1).unsqueeze(0)
    return idx > prev_index


def plot_attention_uniform(length: int, output: Path, eos_allowed_from_step: int | None = None):
    """
    Visualizes the attention softmax under the hard mask (Eq. 76-78):
    start: uniform over 1..d+1; after picking i_1=2: uniform over {3,...,d+1}.
    """
    model = ParityTransformer(length)
    root_query = model.positional[torch.tensor([length])]

    def maybe_disallow_eos(mask: torch.Tensor, t: int) -> torch.Tensor:
        if eos_allowed_from_step is None:
            return mask
        if t < eos_allowed_from_step:
            mask = mask.clone()
            mask[:, length] = False
        return mask

    masks = [
        ("start (legal 0..d)", maybe_disallow_eos(_legal_mask(length, prev_index=-1), t=0)),
        ("after picking i=2 (legal >2)", maybe_disallow_eos(_legal_mask(length, prev_index=2), t=1)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for ax, (title, mask) in zip(axes, masks):
        if "after picking" in title:
            query = model.positional[torch.tensor([2])]
        else:
            query = root_query
        logits = model._attention_logits(query, mask)
        probs = torch.softmax(logits.detach(), dim=-1)[0].cpu().numpy()
        ax.bar(np.arange(length + 1), probs)
        ax.set_title(title)
        ax.set_xlabel("position index (0-based, d=EOS)")
        ax.set_ylabel("p(i)")
        ax.set_ylim(0, probs.max() * 1.2 if probs.max() > 0 else 1.0)
    fig.suptitle("Attention softmax is uniform over the legal index set")
    fig.tight_layout()
    fig.savefig(output)
    print(f"[viz] wrote {output}")


def plot_xor_table(output: Path):
    """
    Shows the FFN parity mapping (Eq. 8):
    FFN_l(μ^0, μ^0/1) = μ^0, FFN_l(μ^1, μ^0/1) = μ^1, FFN_l(μ^{0/1}, μ^EOS) = μ^{0/1}
    """
    model = ParityTransformer(length=4)
    entries = []
    for parity in [0, 1]:
        for token in [0, 1, 2]:
            parity_bit = torch.tensor([parity], dtype=torch.float32)
            parity_feat = model._feature_embed(parity_bit)
            token_feat = model._bit_embed(torch.tensor([token], dtype=torch.float32))
            if token == 2:  # EOS leaves parity unchanged
                out_bit = parity_bit
            else:
                out_bit = model.xor_bit(parity_bit, torch.tensor([token], dtype=torch.float32))
            out_feat = model._feature_embed(out_bit)
            entries.append((parity, token, out_bit.item(), parity_feat.norm().item(), token_feat.norm().item(), out_feat.norm().item()))

    fig, ax = plt.subplots(figsize=(8, 2))
    ax.axis("off")
    col_labels = ["parity_in", "token", "parity_out", "||μ_parity||", "||μ_token||", "||μ_out||"]
    table = ax.table(
        cellText=entries,
        colLabels=col_labels,
        loc="center",
    )
    table.scale(1, 1.5)
    fig.suptitle("FFN parity XOR mapping (Eq. 8)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output)
    print(f"[viz] wrote {output}")


def plot_results(results_path: Path, output: Path, metric: str):
    data = json.loads(Path(results_path).read_text())
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, payload in data.items():
        steps = [h["samples_seen"] for h in payload["history"]]
        accs = [h.get(metric, float("nan")) for h in payload["history"]]
        if steps:
            ax.plot(steps, accs, label=name)
    ax.set_xlabel("samples seen")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} vs. samples (Algorithms A/B/C)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output)
    print(f"[viz] wrote {output}")


def main():
    parser = argparse.ArgumentParser(description="Visualization helpers for parity transformer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    attn = sub.add_parser("attention", help="Plot attention softmax over legal index sets.")
    attn.add_argument("--length", type=int, default=8)
    attn.add_argument("--output", type=Path, default=Path("attention_uniform.png"))
    attn.add_argument(
        "--eos_allowed_from_step",
        type=int,
        default=None,
        help="If set, disallow EOS (index d) before this step t (0-based).",
    )

    xor = sub.add_parser("xor", help="Plot XOR FFN mapping table.")
    xor.add_argument("--output", type=Path, default=Path("xor_mapping.png"))

    res = sub.add_parser("results", help="Plot training curves from results.json.")
    res.add_argument("--results_path", type=Path, default=Path("results.json"))
    res.add_argument("--output", type=Path, default=Path("training_curves.png"))
    res.add_argument(
        "--metric",
        type=str,
        default="eval_acc",
        choices=[
            "eval_acc",
            "sub_task_acc",
            "step_action_acc",
            "train_terminal_parity_acc",
            "train_full_path_acc",
            "test_terminal_parity_acc",
            "test_full_path_acc",
            "terminal_parity_acc",
            "full_path_acc",
            "prefix_k_acc",
            "eos_pos_eq_kplus1_rate",
            "full_path_eq_kplus1_acc",
            "mean_reward",
        ],
        help="Which metric to plot (field in each history record).",
    )

    args = parser.parse_args()
    if args.cmd == "attention":
        plot_attention_uniform(args.length, args.output, eos_allowed_from_step=args.eos_allowed_from_step)
    elif args.cmd == "xor":
        plot_xor_table(args.output)
    elif args.cmd == "results":
        plot_results(args.results_path, args.output, metric=args.metric)


if __name__ == "__main__":
    main()
