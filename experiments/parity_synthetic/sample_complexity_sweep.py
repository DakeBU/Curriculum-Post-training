import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from algorithms import TrainConfig, train_depth_curriculum, train_hint_curriculum, train_no_curriculum


def parse_args():
    p = argparse.ArgumentParser(description="Sweep batch size/sample complexity for parity curricula.")
    p.add_argument("--depth", type=int, default=32)
    p.add_argument("--k_star", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--target_acc", type=float, default=0.9)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_totals", type=str, default="10000,50000,100000,500000,1000000")
    p.add_argument("--micro_batch", type=int, default=50000)
    p.add_argument("--lr_A", type=float, default=100000)
    p.add_argument("--lr_BC", type=float, default=100000)
    p.add_argument("--out_json", type=Path, default=Path("sweep_results.json"))
    p.add_argument("--out_png", type=Path, default=Path("sweep_results.png"))
    return p.parse_args()


def run_one(cfg: TrainConfig):
    a = train_no_curriculum(cfg)
    b = train_depth_curriculum(cfg)
    c = train_hint_curriculum(cfg)
    return {"A": a, "B": b, "C": c}


def main():
    args = parse_args()
    device = torch.device(args.device)
    n_totals = [int(x) for x in args.n_totals.split(",") if x.strip()]

    rows = []
    for n_total in n_totals:
        cfg = TrainConfig(
            depth=args.depth,
            k_star=args.k_star,
            n_total=n_total,
            micro_batch=args.micro_batch,
            device=device,
            target_acc=args.target_acc,
            seed=args.seed,
            beta=args.beta,
            lr_A=args.lr_A,
            lr_BC=args.lr_BC,
        )
        results = run_one(cfg)
        row = {"n_total": n_total, "cfg": asdict(cfg), "results": {}}
        for name, state in results.items():
            last_acc = state.history[-1]["eval_acc"] if state.history else float("nan")
            row["results"][name] = {
                "samples_seen": state.samples_seen,
                "last_eval_acc": last_acc,
                "history": state.history,
            }
        rows.append(row)

    payload = {"depth": args.depth, "k_star": args.k_star, "beta": args.beta, "rows": rows}
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    xs = np.array([r["n_total"] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4))
    for algo, label in [("A", "no curriculum"), ("B", "depth curriculum"), ("C", "hint curriculum")]:
        ys = np.array([r["results"][algo]["last_eval_acc"] for r in rows], dtype=float)
        ax.plot(xs, ys, marker="o", label=label)
    ax.axhline(args.target_acc, color="k", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("n_total (total samples)")
    ax.set_ylabel("final eval accuracy (oracle)")
    ax.set_title(f"d={args.depth}, k*={args.k_star}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_png)
    print(f"[sweep] wrote {args.out_json}")
    print(f"[sweep] wrote {args.out_png}")


if __name__ == "__main__":
    main()
