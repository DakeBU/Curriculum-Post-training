#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

import pandas as pd
import wandb


def _guess_algo(run) -> str | None:
    name = (run.name or "").lower()
    for algo in ("dft", "uft", "rft", "sft", "stage", "r3"):
        if f"-{algo}" in name or name.endswith(algo):
            return algo

    # Try common config key patterns.
    for key in ("trainer.algo", "trainer/algo", "algo"):
        val = run.config.get(key)
        if isinstance(val, str) and val:
            return val.lower()

    trainer_cfg = run.config.get("trainer")
    if isinstance(trainer_cfg, dict):
        val = trainer_cfg.get("algo")
        if isinstance(val, str) and val:
            return val.lower()

    return None


def _safe_filename(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9_.-]+", "_", text)
    return text.strip("._-") or "run"


def main() -> int:
    ap = argparse.ArgumentParser(description="Export W&B run history to CSV for plotting in notebooks.")
    ap.add_argument("--entity", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--out_dir", default="wandb_exports", help="Output directory for CSV files.")
    ap.add_argument(
        "--metric",
        default="val/test_score/countdown/correctness_accuracy",
        help="History column to export (must exist in the run history).",
    )
    ap.add_argument(
        "--algos",
        default="rft,uft,dft",
        help="Comma-separated algos to export (matched against run name/config).",
    )
    ap.add_argument(
        "--name_contains",
        default="countdown",
        help="Only export runs whose run.name contains this substring (case-insensitive).",
    )
    ap.add_argument("--max_samples", type=int, default=100000, help="Max history rows to fetch per run.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    want_algos = {a.strip().lower() for a in args.algos.split(",") if a.strip()}
    needle = args.name_contains.lower().strip()

    api = wandb.Api()
    runs = api.runs(f"{args.entity}/{args.project}")

    exported = []
    for run in runs:
        if needle and needle not in (run.name or "").lower():
            continue
        algo = _guess_algo(run)
        if algo is None or (want_algos and algo not in want_algos):
            continue

        hist = run.history(keys=["_step", args.metric], samples=args.max_samples)
        if hist is None or hist.empty:
            continue

        # Add minimal metadata columns for convenience.
        hist = hist.copy()
        hist["run_id"] = run.id
        hist["run_name"] = run.name
        hist["algo"] = algo

        fname = _safe_filename(f"{algo}_{run.id}_{run.name or ''}") + ".csv"
        path = out_dir / fname
        hist.to_csv(path, index=False)
        exported.append(str(path))

    print(f"exported {len(exported)} runs to {out_dir}")
    for p in exported[:20]:
        print("-", p)
    if len(exported) > 20:
        print(f"... ({len(exported) - 20} more)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

