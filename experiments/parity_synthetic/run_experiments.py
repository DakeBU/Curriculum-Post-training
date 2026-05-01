import argparse
from pathlib import Path

import torch

from algorithms import (
    TrainConfig,
    save_results,
    train_depth_curriculum,
    train_hint_curriculum,
    train_no_curriculum,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Parity curriculum RL experiments (Algorithms A/B/C).")
    parser.add_argument("--depth", type=int, default=8, help="Parity sequence length d.")
    parser.add_argument("--k_star", type=int, default=3, help="Secret index set size k* (number of informative bits).")
    parser.add_argument(
        "--n_total",
        type=int,
        default=1_000_000,
        help="Total sample budget n (Algorithm A uses n; Algorithms B/C use n/(k*+1) per stage).",
    )
    parser.add_argument(
        "--micro_batch",
        type=int,
        default=50_000,
        help="Micro-batch size for gradient accumulation (lets you use large n_total without OOM).",
    )
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda.")
    parser.add_argument("--target_acc", type=float, default=0.9, help="Accuracy threshold for success.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--results_path", type=str, default="results.json", help="Where to write JSON results.")
    parser.add_argument("--beta", type=float, default=1.0, help="Softmax inverse temperature β (scales logits).")
    parser.add_argument(
        "--secret_indices",
        type=str,
        default="",
        help="Comma-separated 0-based secret indices; default is 0..k_star-1.",
    )
    parser.add_argument(
        "--lr_A",
        type=float,
        default=100_000,
        help="Learning rate for Algorithm A (direct / no-curriculum).",
    )
    parser.add_argument(
        "--lr_BC",
        type=float,
        default=100_000,
        help="Learning rate for Algorithms B/C (curricula).",
    )
    parser.add_argument(
        "--artifacts_dir",
        type=str,
        default="",
        help="If set, saves W snapshots and writes plots into this directory.",
    )
    parser.add_argument(
        "--sweep_A",
        action="store_true",
        help="Sweep Algorithm A over increasing n to produce a curve (reruns from scratch each time).",
    )
    parser.add_argument(
        "--max_n_A",
        type=int,
        default=1_000_000_000_000,
        help="Maximum n for Algorithm A sweep (default 1e12). Only used with --sweep_A.",
    )
    return parser.parse_args()


def _plot_metric(results: dict, metric: str, output: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, payload in results.items():
        steps = [h["samples_seen"] for h in payload["history"]]
        vals = [h.get(metric, float("nan")) for h in payload["history"]]
        if steps:
            ax.plot(steps, vals, label=name)
    ax.set_xlabel("samples seen")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} vs. samples")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _load_w(path: str | None):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        return torch.load(p, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(p, map_location="cpu")


def _plot_w_triptych(
    *,
    w_before,
    w_after,
    beta: float,
    title: str,
    output: Path,
    highlight_edges: list[tuple[int, int]] | None = None,
    label: str = "logit (beta * W[parent, child])",
):
    if w_before is None or w_after is None:
        return
    wb = (beta * w_before).float().cpu()
    wa = (beta * w_after).float().cpu()
    wd = wa - wb
    size = min(wb.shape[0], wb.shape[1])
    wb = wb[:size, :size]
    wa = wa[:size, :size]
    wd = wd[:size, :size]

    vmax = max(wb.abs().max().item(), wa.abs().max().item(), 1e-8)
    dvmax = max(wd.abs().max().item(), 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    ims = [
        axes[0].imshow(wb.numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax),
        axes[1].imshow(wa.numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax),
        axes[2].imshow(wd.numpy(), aspect="auto", cmap="coolwarm", vmin=-dvmax, vmax=dvmax),
    ]
    axes[0].set_title("before")
    axes[1].set_title("after")
    axes[2].set_title("after - before")
    for ax in axes:
        ax.set_xlabel("child index")
        ax.set_ylabel("parent index")
        if highlight_edges:
            ys = [p for (p, c) in highlight_edges]
            xs = [c for (p, c) in highlight_edges]
            ax.scatter(xs, ys, s=40, facecolors="none", edgecolors="black", linewidths=1.5)
    fig.suptitle(title)
    cbar = fig.colorbar(ims[2], ax=axes, shrink=0.9)
    cbar.set_label(label)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def _edges_for_stage(depth: int, secret_indices: list[int], tag: str) -> list[tuple[int, int]]:
    eos = depth
    if tag == "algo_A_one_shot":
        # Show the full correct chain edges.
        edges = [(eos, secret_indices[0])]
        for i in range(1, len(secret_indices)):
            edges.append((secret_indices[i - 1], secret_indices[i]))
        edges.append((secret_indices[-1], eos))
        return edges
    if tag.startswith("algo_B_stage_"):
        ell = int(tag.split("_")[-1])
        if ell <= len(secret_indices):
            parent = eos if ell == 1 else secret_indices[ell - 2]
            child = secret_indices[ell - 1]
            return [(parent, child)]
        return [(secret_indices[-1], eos)]
    if tag.startswith("algo_C_ell_"):
        # tag format: algo_C_ell_{ell}_t_{t}
        parts = tag.split("_")
        t = int(parts[-1])
        if t <= len(secret_indices):
            parent = eos if t == 1 else secret_indices[t - 2]
            child = secret_indices[t - 1]
            return [(parent, child)]
        return [(secret_indices[-1], eos)]
    return []


def main():
    args = parse_args()
    device = torch.device(args.device)

    if args.k_star < 1 or args.k_star > args.depth:
        raise SystemExit(f"--k_star must be in [1, depth], got k_star={args.k_star}, depth={args.depth}")

    secret_indices = []
    if args.secret_indices.strip():
        secret_indices = [int(tok) for tok in args.secret_indices.split(",") if tok.strip() != ""]
        if len(secret_indices) != args.k_star:
            raise SystemExit(f"--secret_indices must have length k_star={args.k_star}, got {len(secret_indices)}")
        if any(i < 0 or i >= args.depth for i in secret_indices):
            raise SystemExit(f"--secret_indices must be in [0, depth-1], got {secret_indices}")
        if len(set(secret_indices)) != len(secret_indices) or sorted(secret_indices) != secret_indices:
            raise SystemExit("--secret_indices must be unique and strictly increasing (monotone CoT legality).")

    base_cfg = TrainConfig(
        depth=args.depth,
        k_star=args.k_star,
        n_total=args.n_total,
        micro_batch=args.micro_batch,
        device=device,
        target_acc=args.target_acc,
        seed=args.seed,
        beta=args.beta,
        secret_indices=secret_indices,
        lr_A=args.lr_A,
        lr_BC=args.lr_BC,
        artifacts_dir=args.artifacts_dir or None,
    )

    def final_metrics(state):
        if not state.history:
            nan = float("nan")
            return {"eval_acc": nan, "terminal_parity_acc": nan, "full_path_acc": nan}
        last = state.history[-1]
        return {
            "eval_acc": last.get("eval_acc", float("nan")),
            "terminal_parity_acc": last.get("terminal_parity_acc", float("nan")),
            "full_path_acc": last.get("full_path_acc", float("nan")),
        }

    print("Running Algorithm B (Depth-Increasing Curriculum) ...")
    depth_curr = train_depth_curriculum(base_cfg)
    m = final_metrics(depth_curr)
    print(
        f"  Samples used: {depth_curr.samples_seen} (stage_acc {m['eval_acc']:.3f}, terminal_parity_acc {m['terminal_parity_acc']:.3f}, full_path_acc {m['full_path_acc']:.3f})"
    )

    print("Running Algorithm C (Hint-Decreasing Curriculum) ...")
    hint_curr = train_hint_curriculum(base_cfg)
    m = final_metrics(hint_curr)
    print(
        f"  Samples used: {hint_curr.samples_seen} (stage_acc {m['eval_acc']:.3f}, terminal_parity_acc {m['terminal_parity_acc']:.3f}, full_path_acc {m['full_path_acc']:.3f})"
    )

    per_stage = args.n_total // (args.k_star + 1)
    if per_stage <= 0:
        raise SystemExit("n_total too small for k_star; need n_total >= k_star+1")

    print(f"Running Algorithm A (No-Curriculum) on depth {args.depth} ...")
    if args.sweep_A:
        histories = []
        last_state = None
        n_a = per_stage
        while n_a <= args.max_n_A:
            cfg_a = TrainConfig(**{**base_cfg.__dict__, "n_total": n_a, "lr_A": args.lr_A})
            state_a = train_no_curriculum(cfg_a)
            last_state = state_a
            if state_a.history:
                histories.append(state_a.history[-1])
            m = final_metrics(state_a)
            print(f"  n={n_a}: terminal_parity_acc {m['terminal_parity_acc']:.3f}, full_path_acc {m['full_path_acc']:.3f}")
            if m["terminal_parity_acc"] >= args.target_acc and m["full_path_acc"] >= args.target_acc:
                break
            n_a += per_stage
        if last_state is None:
            raise RuntimeError("Algorithm A sweep produced no results")
        no_curr = last_state
        no_curr.history = histories
        no_curr.samples_seen = histories[-1]["samples_seen"] if histories else 0
    else:
        no_curr = train_no_curriculum(base_cfg)
        m = final_metrics(no_curr)
        print(
            f"  Samples used: {no_curr.samples_seen} (terminal_parity_acc {m['terminal_parity_acc']:.3f}, full_path_acc {m['full_path_acc']:.3f})"
        )

    results = {
        "no_curriculum": no_curr,
        "depth_curriculum": depth_curr,
        "hint_curriculum": hint_curr,
    }
    save_results(args.results_path, results)

    # Optional: auto-generate plots into artifacts_dir.
    if args.artifacts_dir:
        artifacts = Path(args.artifacts_dir)
        plots = artifacts / "plots"
        plots.mkdir(parents=True, exist_ok=True)
        json_payload = {k: {"samples_seen": v.samples_seen, "history": v.history} for k, v in results.items()}
        _plot_metric(json_payload, "sub_task_acc", plots / "sub_task_acc.png")
        _plot_metric(json_payload, "terminal_parity_acc", plots / "terminal_parity_acc.png")
        _plot_metric(json_payload, "full_path_acc", plots / "full_path_acc.png")
        _plot_metric(json_payload, "train_terminal_parity_acc", plots / "train_terminal_parity_acc.png")
        _plot_metric(json_payload, "train_full_path_acc", plots / "train_full_path_acc.png")

        # Heatmaps: one image per recorded stage/update.
        used_secret = base_cfg.secret_indices or list(range(args.k_star))
        for algo_name, state in results.items():
            for rec in state.history:
                tag = rec.get("tag", "")
                w_before = _load_w(rec.get("W_before_path"))
                w_after = _load_w(rec.get("W_after_path"))
                edges = _edges_for_stage(args.depth, used_secret, tag)
                out = plots / "W_heatmaps" / f"{algo_name}_{tag}.png"
                _plot_w_triptych(
                    w_before=w_before,
                    w_after=w_after,
                    beta=args.beta,
                    title=f"{algo_name}: {tag}",
                    output=out,
                    highlight_edges=edges,
                )

    print("\nSummary (samples seen until reaching target accuracy):")
    for name, state in results.items():
        m = final_metrics(state)
        achieved = m["terminal_parity_acc"]
        status = "hit" if achieved >= args.target_acc else "miss"
        print(
            f"- {name}: {state.samples_seen} samples, terminal_parity_acc {achieved:.3f}, full_path_acc {m['full_path_acc']:.3f} ({status})"
        )
    print(f"\nDetailed history stored in {Path(args.results_path).resolve()}")
    if args.artifacts_dir:
        print(f"Plots and snapshots stored in {Path(args.artifacts_dir).resolve()}")


if __name__ == "__main__":
    main()
