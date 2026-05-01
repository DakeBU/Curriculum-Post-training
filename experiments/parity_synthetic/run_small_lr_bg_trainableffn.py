#!/usr/bin/env python3
"""
Standalone small-LR finetuning experiments for the trainable-FFN parity model.

This mirrors ``run_small_lr_bg.py`` but replaces the fixed XOR FFN with a
trainable W1/W2 FFN, while keeping the A/B/C curriculum logic and the
multi-optimizer comparison.
"""
import sys
import json
import signal
import argparse
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import math
import numpy as np
import torch
from matplotlib import pyplot as plt

from model_trainable_ffn import TrainableFFNParityTransformer
from algorithms import (
    generate_batch, _actions_matrix, _first_eos_pos,
    _prefix_correct, _full_path_correct, _oracle_terminal_parity,
)

parser = argparse.ArgumentParser(description="Small LR finetuning experiments for trainable FFN")
parser.add_argument("--depth", type=int, default=8)
parser.add_argument("--k_star", type=int, default=3)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--batch_size", type=int, default=256)
parser.add_argument("--max_steps", type=int, default=100_000)
parser.add_argument("--eval_every", type=int, default=2048)
parser.add_argument("--stage_threshold", type=float, default=0.99)
parser.add_argument("--post_train_steps", type=int, default=200)
parser.add_argument("--n_trials", type=int, default=10)
parser.add_argument("--base_seed", type=int, default=0)
parser.add_argument("--ci_mult", type=float, default=1.0)
parser.add_argument("--thresh", type=float, default=0.99, help="Stopping threshold for final accuracy")
parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--cuda_index", type=int, default=None, help="Visible CUDA index; leave unset to use current device")
parser.add_argument("--gpu_mem_fraction", type=float, default=0.15)
parser.add_argument("--resume_dir", type=str, default=None)
parser.add_argument("--artifacts_dir", type=str, default=str(project_root / "artifacts" / "trainable_ffn_small_lr"))
parser.add_argument("--optimizers", nargs="+", default=["sgd", "adam", "muon", "adamw"])
args = parser.parse_args()

DEPTH = args.depth
K_STAR = args.k_star
LR = args.lr
BATCH_SIZE = args.batch_size
MAX_STEPS = args.max_steps
EVAL_EVERY = args.eval_every
STAGE_THRESHOLD = args.stage_threshold
POST_TRAIN_STEPS = args.post_train_steps
N_TRIALS = args.n_trials
BASE_SEED = args.base_seed
CI_MULT = args.ci_mult
STOP_THRESH = args.thresh
GPU_MEM_FRACTION = args.gpu_mem_fraction
RESUME_DIR = args.resume_dir
ARTIFACTS_DIR = Path(args.artifacts_dir)
CHECKPOINT_FILE = ARTIFACTS_DIR / "checkpoint_small_lr_trainableffn.json"

OPTS = [str(x).lower() for x in args.optimizers]
ALGOS = ["A", "B", "C"]

def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def make_optimizer(name, params, lr):
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "muon":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr)
    raise ValueError(name)

def mean_sem(vals):
    if not vals:
        return float("nan"), float("nan")
    m = float(sum(vals) / len(vals))
    if len(vals) == 1:
        return m, 0.0
    v = float(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))
    s = math.sqrt(v)
    return m, s / math.sqrt(len(vals))

@torch.no_grad()
def eval_terminal_and_index(model, test_bits, test_targets, depth, k_star, eos):
    model.eval()
    _, extra = model(test_bits, max_steps=depth + 1, greedy_eval=False)
    term = float(_oracle_terminal_parity(extra, test_targets).float().mean().item())
    actions = _actions_matrix(extra, steps=depth + 1)
    eos_pos = _first_eos_pos(actions, eos_index=eos)
    full = float((_full_path_correct(actions[:, :k_star + 1], list(range(k_star)), eos_index=eos) & (eos_pos == k_star)).float().mean().item())
    return term, full

@torch.no_grad()
def eval_stage_B(model, ell, eval_bits, depth, k_star, eos, secret):
    """Strict: stage-ell success under Algorithm-B truncation rule.
    Uses the same 8192 test bits as eval_terminal_and_index for consistency.
    """
    model.eval()
    _, extra = model(eval_bits, max_steps=depth + 1, greedy_eval=False)
    actions = _actions_matrix(extra, steps=depth + 1)
    eos_pos = _first_eos_pos(actions, eos_index=eos)

    if ell <= k_star:
        accept = eos_pos >= ell
        success = _prefix_correct(actions[:, :ell], secret[:ell]) & accept
        denom = accept.float().sum().item()
        return float(success.float().sum().item() / max(1.0, denom))
    else:
        # ell == k*+1: must finish with correct full path AND EOS first sampled at step k*+1
        accept = eos_pos >= k_star
        success = _full_path_correct(actions[:, :k_star + 1], secret, eos_index=eos) & (eos_pos == k_star) & accept
        denom = accept.float().sum().item()
        return float(success.float().sum().item() / max(1.0, denom))

@torch.no_grad()
def eval_stage_C(model, ell, eval_bits, depth, k_star, eos, secret):
    model.eval()
    t = k_star + 2 - ell
    forced_prefix = secret[: max(0, t - 1)]
    _, extra = model(eval_bits, max_steps=depth + 1, greedy_eval=False, forced_prefix=list(forced_prefix))
    actions = _actions_matrix(extra, steps=depth + 1)
    eos_pos = _first_eos_pos(actions, eos_index=eos)
    success = _full_path_correct(actions[:, :k_star + 1], secret, eos_index=eos) & (eos_pos == k_star)
    return float(success.float().mean().item())

def sample_accept_B(model, ell, want, depth, k_star, eos, secret, device):
    """Sample trajectories that accept EOS position >= ell.
    Returns: (bits, targets, logprob, actions, eos_pos)
    """
    got_bits, got_targets, got_logprob = [], [], []
    got_actions, got_eospos = [], []
    while sum(x.shape[0] for x in got_bits) < want:
        cand = max(want * 4, 1024)
        bits, targets = generate_batch(cand, depth, device, secret)
        _, extra = model(bits, max_steps=depth + 1, greedy_eval=False)
        actions = _actions_matrix(extra, steps=depth + 1)
        eos_pos = _first_eos_pos(actions, eos_index=eos)
        if ell <= k_star:
            accept = eos_pos >= ell
            lp = extra["logprobs"][ell - 1]
        else:
            accept = eos_pos >= k_star
            lp = extra["logprobs"][k_star]
        idx = torch.nonzero(accept, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        take = min(want - sum(x.shape[0] for x in got_bits), idx.numel())
        idx = idx[:take]
        got_bits.append(bits[idx])
        got_targets.append(targets[idx])
        got_logprob.append(lp[idx])
        got_actions.append(actions[idx])
        got_eospos.append(eos_pos[idx])
    return (torch.cat(got_bits, 0), torch.cat(got_targets, 0), torch.cat(got_logprob, 0),
            torch.cat(got_actions, 0), torch.cat(got_eospos, 0))

def step_update_A(model, opt, bits, targets):
    opt.zero_grad(set_to_none=True)
    _, extra = model(bits, max_steps=DEPTH + 1, greedy_eval=False)
    reward = _oracle_terminal_parity(extra, targets).float()
    sum_logprob = torch.stack(extra["logprobs"], dim=1).sum(dim=1)
    loss = -(reward.detach() * sum_logprob).mean()
    loss.backward()
    opt.step()

def step_update_B(model, opt, ell, batch_size, depth, k_star, eos, secret, device):
    bits, targets, logprob, actions, eos_pos = sample_accept_B(model, ell, batch_size, depth, k_star, eos, secret, device)
    # Use eos_pos from sample_accept_B (detached), don't recompute
    if ell <= k_star:
        reward = _prefix_correct(actions[:, :ell], secret[:ell]).float()
    else:
        # For ell=k*+1: reward requires EOS at step k* (eos_pos == k_star)
        # Detach eos_pos to prevent gradient flow through reward computation
        eos_pos_detached = (eos_pos == k_star).detach()
        reward = (_full_path_correct(actions[:, :k_star + 1], secret, eos_index=eos) & eos_pos_detached).float()
    opt.zero_grad(set_to_none=True)
    loss = -(reward.detach() * logprob).mean()
    loss.backward()
    opt.step()

def step_update_C(model, opt, ell, batch_size, depth, k_star, eos, secret, device):
    t = k_star + 2 - ell
    forced_prefix = secret[: max(0, t - 1)]
    bits, targets = generate_batch(batch_size, depth, device, secret)
    opt.zero_grad(set_to_none=True)
    _, extra = model(bits, max_steps=depth + 1, greedy_eval=False, forced_prefix=list(forced_prefix))
    actions = _actions_matrix(extra, steps=depth + 1)
    eos_pos = _first_eos_pos(actions, eos_index=eos)
    # Detach eos_pos to prevent gradient flow through reward computation
    eos_pos_detached = (eos_pos == k_star).detach()
    ok = _full_path_correct(actions[:, :k_star + 1], secret, eos_index=eos) & eos_pos_detached
    reward = ok.float()
    logprob_t = extra["logprobs"][t - 1]
    loss = -(reward.detach() * logprob_t).mean()
    loss.backward()
    opt.step()

def save_checkpoint(state, path):
    """Save checkpoint only for converged (accuracy=1.0) models."""
    checkpoint = {
        "trial": state["trial"],
        "step_count": state["step_count"],
        "metric_term": state["metric_term"],
        "metric_full": state["metric_full"],
        "stage_history": state.get("stage_history", {}),
    }

    def tensor_to_list(v):
        """Convert tensor to list recursively, leave other types unchanged."""
        if hasattr(v, 'cpu'):
            return v.cpu().numpy().tolist()
        elif isinstance(v, dict):
            return {k: tensor_to_list(val) for k, val in v.items()}
        elif isinstance(v, list):
            return [tensor_to_list(item) for item in v]
        return v

    for opt_name in OPTS:
        for algo in ALGOS:
            algo_state = state["runs"][opt_name][algo]
            # Only save if converged (accuracy = 1.0)
            if algo_state["converged"]:
                key = f"{opt_name}_{algo}_model"
                checkpoint[key] = {k: tensor_to_list(v) for k, v in algo_state["model"].state_dict().items()}
                checkpoint[f"{key}_opt"] = tensor_to_list(algo_state["opt"].state_dict())
                checkpoint[f"{opt_name}_{algo}_ell_B"] = algo_state["ell_B"]
                checkpoint[f"{opt_name}_{algo}_ell_C"] = algo_state["ell_C"]
                checkpoint[f"{opt_name}_{algo}_done_B"] = algo_state["done_B"]
                checkpoint[f"{opt_name}_{algo}_done_C"] = algo_state["done_C"]
                checkpoint[f"{opt_name}_{algo}_post_train_B"] = algo_state["post_train_B"]
                checkpoint[f"{opt_name}_{algo}_post_train_C"] = algo_state["post_train_C"]
                checkpoint[f"{opt_name}_{algo}_converged"] = algo_state["converged"]
    with open(path, "w") as f:
        json.dump(checkpoint, f)
    print(f"[CHECKPOINT] Saved to {path} (only converged models)", flush=True)

def load_checkpoint(path, device):
    """Load checkpoint - only converged models are saved."""
    with open(path, "r") as f:
        checkpoint = json.load(f)
    print(f"[CHECKPOINT] Loaded from {path} (converged models only)", flush=True)

    def list_to_tensor(v):
        """Convert list to tensor recursively, leave other types unchanged."""
        if isinstance(v, list):
            # Try to convert to tensor if it looks like a numeric array
            try:
                return torch.tensor(v, device=device)
            except (ValueError, TypeError):
                return [list_to_tensor(item) for item in v]
        elif isinstance(v, dict):
            return {k: list_to_tensor(val) for k, val in v.items()}
        return v

    # Convert lists back to tensors when loading
    for key in list(checkpoint.keys()):
        if key.endswith("_model") and isinstance(checkpoint[key], dict):
            for k, v in checkpoint[key].items():
                if isinstance(v, list):
                    checkpoint[key][k] = torch.tensor(v, device=device)
        elif key.endswith("_opt") and isinstance(checkpoint[key], dict):
            checkpoint[key] = list_to_tensor(checkpoint[key])
    return checkpoint


def plot_attention_heatmaps(runs, out_dir, depth, k_star, secret, device):
    """Plot attention weight heatmaps for each (algorithm, optimizer) pair."""
    LABEL_ALGO = {"A": "No Curriculum", "B": "Depth-Increasing Curriculum", "C": "Hint-Decreasing Curriculum"}

    for opt_name in OPTS:
        for algo in ALGOS:
            model = runs[opt_name][algo]["model"]
            model.eval()

            # Get attention weights - single 2D matrix (embed_dim, embed_dim)
            attn_W = model.attn_W.detach().cpu().numpy()  # shape: (embed_dim, embed_dim)

            fig, ax = plt.subplots(1, 1, figsize=(6, 5))
            im = ax.imshow(attn_W, cmap="viridis", aspect="auto", vmin=-0.5, vmax=0.5)
            ax.set_title(f"{opt_name.upper()} - {LABEL_ALGO[algo]}\nAttention Weight Matrix", fontsize=12, fontweight="bold")
            ax.set_xlabel("Input dim")
            ax.set_ylabel("Output dim")
            fig.colorbar(im, ax=ax, shrink=0.8, location="right")
            fig.tight_layout()

            out_file = out_dir / f"attention_{algo}_{opt_name}.png"
            fig.savefig(out_file)
            plt.close(fig)
            print(f"[SAVE] {out_file}", flush=True)

def plot_ffn_heatmaps(runs, out_dir):
    """Plot final trainable FFN W1/W2 heatmaps for each (algorithm, optimizer) pair."""
    LABEL_ALGO = {"A": "No Curriculum", "B": "Depth-Increasing Curriculum", "C": "Hint-Decreasing Curriculum"}

    for opt_name in OPTS:
        for algo in ALGOS:
            model = runs[opt_name][algo]["model"]
            w1 = model.ffn_W1.detach().cpu().numpy()
            w2 = model.ffn_W2.detach().cpu().numpy()

            fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
            im1 = axes[0].imshow(w1, cmap="coolwarm", aspect="auto")
            axes[0].set_title(f"{opt_name.upper()} - {LABEL_ALGO[algo]}\nFFN W1", fontsize=12, fontweight="bold")
            axes[0].set_xlabel("Input Channel")
            axes[0].set_ylabel("Hidden Channel")
            fig.colorbar(im1, ax=axes[0], shrink=0.8, location="right")

            im2 = axes[1].imshow(w2, cmap="coolwarm", aspect="auto")
            axes[1].set_title(f"{opt_name.upper()} - {LABEL_ALGO[algo]}\nFFN W2", fontsize=12, fontweight="bold")
            axes[1].set_xlabel("Hidden Channel")
            axes[1].set_ylabel("Output Channel")
            fig.colorbar(im2, ax=axes[1], shrink=0.8, location="right")

            out_file = out_dir / f"ffn_{algo}_{opt_name}.png"
            fig.savefig(out_file)
            plt.close(fig)
            print(f"[SAVE] {out_file}", flush=True)

def main():
    global CHECKPOINT_FILE

    # Setup device from current visible CUDA set. This works cleanly with
    # CUDA_VISIBLE_DEVICES=5, which will appear here as cuda:0.
    requested_device = torch.device(args.device)
    if requested_device.type == "cuda" and torch.cuda.is_available():
        if requested_device.index is not None:
            device = requested_device
        elif args.cuda_index is not None:
            device = torch.device(f"cuda:{args.cuda_index}")
        else:
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        cuda_idx = torch.cuda.current_device() if device.index is None else int(device.index)
        torch.cuda.set_device(cuda_idx)
        device = torch.device(f"cuda:{cuda_idx}")
        if GPU_MEM_FRACTION is not None:
            try:
                torch.cuda.set_per_process_memory_fraction(float(GPU_MEM_FRACTION), cuda_idx)
            except Exception:
                pass
        torch.cuda.empty_cache()

    print(f"[INFO] Device: {device}", flush=True)
    print(f"[INFO] Config: depth={DEPTH}, k_star={K_STAR}, lr={LR}, batch={BATCH_SIZE}, max_steps={MAX_STEPS}", flush=True)

    secret = list(range(K_STAR))
    eos = DEPTH

    metric_term = {opt: {algo: {} for algo in ALGOS} for opt in OPTS}
    metric_full = {opt: {algo: {} for algo in ALGOS} for opt in OPTS}
    # Track stage success iterations for B and C
    stage_history = {opt: {"B": {}, "C": {}} for opt in OPTS}

    # Check for existing checkpoint
    start_trial = 0
    CHECKPOINT_FILE = ensure_dir(CHECKPOINT_FILE.parent) / CHECKPOINT_FILE.name
    if RESUME_DIR:
        resume_path = Path(RESUME_DIR)
        if resume_path.is_dir():
            resume_path = resume_path / CHECKPOINT_FILE.name
        if resume_path.exists():
            cp = load_checkpoint(resume_path, device)
        else:
            cp = None
    else:
        cp = None
    if cp is not None:
        start_trial = cp["trial"] + 1
        metric_term = cp["metric_term"]
        metric_full = cp["metric_full"]

    for trial in range(start_trial, N_TRIALS):
        seed = BASE_SEED + trial
        torch.manual_seed(seed)
        print(f"\n[TRIAL {trial}/{N_TRIALS}] seed={seed}", flush=True)

        test_bits, test_targets = generate_batch(8192, DEPTH, device, secret)
        # Use different random seed for stage eval to avoid data leakage
        torch.manual_seed(seed + 10000)
        stage_eval_bits, _ = generate_batch(8192, DEPTH, device, secret)
        torch.manual_seed(seed)  # Restore seed

        runs = {}
        for opt_name in OPTS:
            runs[opt_name] = {}
            for algo in ALGOS:
                m = TrainableFFNParityTransformer(DEPTH).to(device)
                o = make_optimizer(opt_name, m.parameters(), LR)
                runs[opt_name][algo] = {
                    "model": m, "opt": o,
                    "ell_B": 1, "ell_C": 1,
                    "done_B": False, "done_C": False,
                    "post_train_B": 0, "post_train_C": 0,
                    "converged": False,  # Stop updating when accuracy reaches 1.0
                }

        # Load from checkpoint if exists
        if cp is not None and trial == start_trial:
            for opt_name in OPTS:
                for algo in ALGOS:
                    key = f"{opt_name}_{algo}_model"
                    if key in cp:
                        runs[opt_name][algo]["model"].load_state_dict(cp[key])
                        opt_key = f"{key}_opt"
                        if opt_key in cp:
                            runs[opt_name][algo]["opt"].load_state_dict(cp[opt_key])
                        runs[opt_name][algo]["ell_B"] = cp.get(f"{opt_name}_{algo}_ell_B", 1)
                        runs[opt_name][algo]["ell_C"] = cp.get(f"{opt_name}_{algo}_ell_C", 1)
                        runs[opt_name][algo]["done_B"] = cp.get(f"{opt_name}_{algo}_done_B", False)
                        runs[opt_name][algo]["done_C"] = cp.get(f"{opt_name}_{algo}_done_C", False)
                        runs[opt_name][algo]["post_train_B"] = cp.get(f"{opt_name}_{algo}_post_train_B", 0)
                        runs[opt_name][algo]["post_train_C"] = cp.get(f"{opt_name}_{algo}_post_train_C", 0)
                        runs[opt_name][algo]["converged"] = cp.get(f"{opt_name}_{algo}_converged", False)

        step_count = 0
        stop_reason = None
        bc_stop_samples = None  # Track when B and C both reach threshold
        a_stop_samples = None   # Track when A reaches threshold (final stop)

        header = f"{'samples':>10} | " + " ".join([f"{a}_{o[:3]:>8}" for a in ALGOS for o in OPTS])
        print("=" * len(header), flush=True)
        print(header, flush=True)
        print("-" * len(header), flush=True)

        def save_and_exit(signum, frame):
            save_checkpoint({"trial": trial, "step_count": step_count, "metric_term": metric_term, "metric_full": metric_full, "runs": runs}, CHECKPOINT_FILE)
            print(f"\n[INTERRUPT] Checkpoint saved. Resume with: python run_small_lr_bg_trainableffn.py --resume_dir {CHECKPOINT_FILE.parent}")
            sys.exit(0)

        signal.signal(signal.SIGINT, save_and_exit)

        while step_count < MAX_STEPS:
            bits, targets = generate_batch(BATCH_SIZE, DEPTH, device, secret)

            for opt_name in OPTS:
                # A: skip if converged
                if not runs[opt_name]["A"]["converged"]:
                    step_update_A(runs[opt_name]["A"]["model"], runs[opt_name]["A"]["opt"], bits, targets)

                # B: skip if converged
                stB = runs[opt_name]["B"]
                if not stB["converged"]:
                    if not stB["done_B"]:
                        step_update_B(stB["model"], stB["opt"], stB["ell_B"], BATCH_SIZE, DEPTH, K_STAR, eos, secret, device)
                        succ = eval_stage_B(stB["model"], stB["ell_B"], stage_eval_bits, DEPTH, K_STAR, eos, secret)
                        if succ >= STAGE_THRESHOLD:
                            # Record stage success iteration
                            stage_ell = stB["ell_B"]
                            if stage_ell not in stage_history[opt_name]["B"]:
                                stage_history[opt_name]["B"][stage_ell] = step_count
                                print(f"  [STAGE] B_{opt_name} stage {stage_ell} passed at step {step_count}", flush=True)
                            stB["ell_B"] += 1
                            if stB["ell_B"] > K_STAR + 1:
                                stB["done_B"] = True
                                stB["post_train_B"] = POST_TRAIN_STEPS
                    elif stB["post_train_B"] > 0:
                        step_update_B(stB["model"], stB["opt"], K_STAR + 1, BATCH_SIZE, DEPTH, K_STAR, eos, secret, device)
                        stB["post_train_B"] -= 1

                # C: skip if converged
                stC = runs[opt_name]["C"]
                if not stC["converged"]:
                    if not stC["done_C"]:
                        step_update_C(stC["model"], stC["opt"], stC["ell_C"], BATCH_SIZE, DEPTH, K_STAR, eos, secret, device)
                        succ = eval_stage_C(stC["model"], stC["ell_C"], stage_eval_bits, DEPTH, K_STAR, eos, secret)
                        if succ >= STAGE_THRESHOLD:
                            # Record stage success iteration
                            stage_ell = stC["ell_C"]
                            if stage_ell not in stage_history[opt_name]["C"]:
                                stage_history[opt_name]["C"][stage_ell] = step_count
                                print(f"  [STAGE] C_{opt_name} stage {stage_ell} passed at step {step_count}", flush=True)
                            stC["ell_C"] += 1
                            if stC["ell_C"] > K_STAR + 1:
                                stC["done_C"] = True
                                stC["post_train_C"] = POST_TRAIN_STEPS
                    elif stC["post_train_C"] > 0:
                        step_update_C(stC["model"], stC["opt"], 1, BATCH_SIZE, DEPTH, K_STAR, eos, secret, device)
                        stC["post_train_C"] -= 1

            step_count += 1
            samples_seen = step_count * BATCH_SIZE

            eval_period_steps = max(1, EVAL_EVERY // BATCH_SIZE)
            if step_count % eval_period_steps == 0 or step_count == MAX_STEPS:
                row_data = {"samples": samples_seen}
                for opt_name in OPTS:
                    tA, fA = eval_terminal_and_index(runs[opt_name]["A"]["model"], test_bits, test_targets, DEPTH, K_STAR, eos)
                    metric_term[opt_name]["A"].setdefault(samples_seen, []).append(tA)
                    metric_full[opt_name]["A"].setdefault(samples_seen, []).append(fA)
                    row_data[f"A_{opt_name}"] = tA

                    # B: ALWAYS evaluate real accuracy, don't fake it!
                    tB, fB = eval_terminal_and_index(runs[opt_name]["B"]["model"], test_bits, test_targets, DEPTH, K_STAR, eos)
                    metric_term[opt_name]["B"].setdefault(samples_seen, []).append(tB)
                    metric_full[opt_name]["B"].setdefault(samples_seen, []).append(fB)
                    row_data[f"B_{opt_name}"] = tB

                    # C: ALWAYS evaluate real accuracy
                    tC, fC = eval_terminal_and_index(runs[opt_name]["C"]["model"], test_bits, test_targets, DEPTH, K_STAR, eos)
                    metric_term[opt_name]["C"].setdefault(samples_seen, []).append(tC)
                    metric_full[opt_name]["C"].setdefault(samples_seen, []).append(fC)
                    row_data[f"C_{opt_name}"] = tC

                    # Mark as converged if accuracy == 1.0 (stop updating)
                    if tA >= 1.0:
                        runs[opt_name]["A"]["converged"] = True
                    if tB >= 1.0:
                        runs[opt_name]["B"]["converged"] = True
                    if tC >= 1.0:
                        runs[opt_name]["C"]["converged"] = True

                row_str = f"{samples_seen:>10} | "
                row_str += " ".join([f"{row_data.get(f'{a}_{o}', 0):>8.3f}" for a in ALGOS for o in OPTS])
                print(row_str, flush=True)

                # Track BC stop point (first time B and C both reach threshold)
                if bc_stop_samples is None:
                    ok_B = all(metric_term[opt]["B"][samples_seen][-1] >= STOP_THRESH for opt in OPTS)
                    ok_C = all(metric_term[opt]["C"][samples_seen][-1] >= STOP_THRESH for opt in OPTS)
                    if ok_B and ok_C:
                        bc_stop_samples = samples_seen
                        print("-" * len(header), flush=True)
                        print(f"[INFO] BC stop point reached at samples={samples_seen}", flush=True)

                # Check A stop condition
                ok_A = all(metric_term[opt]["A"][samples_seen][-1] >= STOP_THRESH for opt in OPTS)
                if ok_A:
                    a_stop_samples = samples_seen
                    stop_reason = f"A >= {STOP_THRESH} for all optimizers"
                    print("=" * len(header), flush=True)
                    print(f"[STOP] {stop_reason} at samples={samples_seen}", flush=True)
                    break

        if a_stop_samples is None:
            # Use max_samples if A never reached threshold
            a_stop_samples = samples_seen

        if device.type == "cuda":
            torch.cuda.empty_cache()

        if stop_reason is None:
            print("=" * len(header), flush=True)
            print(f"[STOP] Reached max_steps={MAX_STEPS} ({samples_seen} samples)", flush=True)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save final checkpoint (with stage history)
    save_checkpoint({"trial": N_TRIALS, "step_count": step_count, "metric_term": metric_term, "metric_full": metric_full, "runs": runs, "stage_history": stage_history}, CHECKPOINT_FILE)

    print("\n[PLOT] Generating plots...", flush=True)

    plots_root = ensure_dir(ARTIFACTS_DIR / "plots")
    base_name = f"finetune_small_lr_trainableffn_d{DEPTH}_k{K_STAR}_lr{LR}_bs{BATCH_SIZE}_trials{N_TRIALS}_ci{CI_MULT}"

    plt.rcParams.update({
        "font.size": 16, "font.weight": "bold",
        "axes.titlesize": 20, "axes.titleweight": "bold",
        "axes.labelsize": 18, "axes.labelweight": "bold",
        "legend.fontsize": 14, "figure.dpi": 180,
    })

    def bold_ticks(ax):
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontweight("bold")

    LABEL_ALGO = {"A": "No Curriculum", "B": "Depth-Increasing Curriculum", "C": "Hint-Decreasing Curriculum"}
    COLORS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
    # Marker shapes: circle / star / triangle (as requested).
    # Use modest sizes + white face for non-star markers so overlaps remain readable.
    MARKERS = {"A": "o", "B": "*", "C": "^"}
    MARKER_SIZES = {"A": 6.0, "B": 10.0, "C": 3.0}

    def plot_one(opt_name, metric_dict, title, y_label, filename, stop_samples, show_stages):
        """Plot with optional stop point and stage lines."""
        # Filter xs up to stop_samples
        xs = sorted(set().union(*[set(metric_dict[opt_name][a].keys()) for a in ALGOS]))
        xs = [x for x in xs if x <= stop_samples]

        fig, ax = plt.subplots(figsize=(8.6, 5.0))
        # Small horizontal jitter so overlapping markers remain visible.
        xs_u = xs
        dx = float(np.min(np.diff(xs_u))) if len(xs_u) >= 2 else 0.0
        d = 0.03 * dx
        xoff_map = {"A": -d, "B": 0.0, "C": +d}

        for algo in ALGOS:
            ys, lo, hi = [], [], []
            for x in xs:
                vals = metric_dict[opt_name][algo].get(x, [])
                m, sem = mean_sem(vals)
                ci = 0.0 if CI_MULT <= 0 else float(CI_MULT) * sem
                ys.append(m)
                lo.append(min(ci, m))
                hi.append(min(ci, 1.0 - m))
            ys = np.asarray(ys, dtype=float)
            # Only draw error bands if CI_MULT > 0 (meaning we have multiple trials)
            if CI_MULT > 0:
                lo = np.asarray(lo, dtype=float)
                hi = np.asarray(hi, dtype=float)
                ax.fill_between(xs, ys - lo, ys + hi, alpha=0.18, color=COLORS[algo])
            alpha = 1.0 if algo != "C" else 0.7  # Make C (Hint-Decreasing) slightly transparent
            xs_plot = [float(x) + float(xoff_map.get(algo, 0.0)) for x in xs]
            marker = MARKERS[algo]
            color = COLORS[algo]
            msize = MARKER_SIZES[algo]
            mface = color if marker == "*" else "white"
            ax.plot(
                xs_plot,
                ys,
                linestyle="-",
                marker=marker,
                linewidth=2.5,
                markersize=msize,
                markerfacecolor=mface,
                markeredgecolor=color,
                markeredgewidth=1.3,
                label=LABEL_ALGO[algo],
                color=color,
                alpha=alpha,
            )

        # Add vertical dashed red lines for B and C stage successes
        if show_stages:
            for algo, algo_label in [("B", "Depth Curriculum"), ("C", "Hint Curriculum")]:
                stages = stage_history.get(opt_name, {}).get(algo, {})
                for stage, step in sorted(stages.items()):
                    samples = step * BATCH_SIZE
                    if samples <= stop_samples:
                        ax.axvline(x=samples, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
                        ax.text(samples, 0.95, f"{algo}{stage}", fontsize=8, color="red", rotation=90, va="top", ha="right")
        ax.set_xlabel("Sample Size", fontweight="bold")
        ax.set_ylabel(y_label, fontweight="bold")
        ax.set_title(f"{title} - {opt_name.upper()}", fontweight="bold")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, linestyle="--", alpha=0.5)
        leg = ax.legend(loc="lower right", frameon=True)
        for txt in leg.get_texts():
            txt.set_fontweight("bold")
        bold_ticks(ax)
        fig.tight_layout()
        out = out_dir / filename
        fig.savefig(out)
        plt.close(fig)
        print(f"[SAVE] {out}", flush=True)

    # ===== Plot 1: BC-stop (with red stage lines) =====
    print(f"\n[PLOT] BC-stop figures (cut at {bc_stop_samples} samples, with stage lines)...", flush=True)
    out_dir_bc = plots_root / f"{base_name}_bc_stop"
    out_dir_bc.mkdir(parents=True, exist_ok=True)
    global out_dir  # For plot_one closure
    out_dir = out_dir_bc
    for opt_name in OPTS:
        plot_one(opt_name, metric_term, "Test Accuracy BC", "Accuracy",
                 f"test_accuracy_{opt_name}.png", bc_stop_samples, show_stages=True)
        plot_one(opt_name, metric_full, "Index Accuracy BC", "Index Accuracy",
                 f"index_accuracy_{opt_name}.png", bc_stop_samples, show_stages=True)

    # ===== Plot 2: A-stop (without stage lines) =====
    print(f"\n[PLOT] A-stop figures (cut at {a_stop_samples} samples, no stage lines)...", flush=True)
    out_dir_a = plots_root / f"{base_name}_a_stop"
    out_dir_a.mkdir(parents=True, exist_ok=True)
    out_dir = out_dir_a
    for opt_name in OPTS:
        plot_one(opt_name, metric_term, "Test Accuracy", "Accuracy",
                 f"test_accuracy_{opt_name}.png", a_stop_samples, show_stages=False)
        plot_one(opt_name, metric_full, "Index Accuracy", "Index Accuracy",
                 f"index_accuracy_{opt_name}.png", a_stop_samples, show_stages=False)

    # Plot attention heatmaps (from A-stop since it has more training)
    print("\n[PLOT] Generating attention heatmaps...", flush=True)
    attention_dir = out_dir_a / "attention_heatmaps"
    attention_dir.mkdir(parents=True, exist_ok=True)
    plot_attention_heatmaps(runs, attention_dir, DEPTH, K_STAR, secret, device)
    print("[PLOT] Generating FFN heatmaps...", flush=True)
    ffn_dir = out_dir_a / "ffn_heatmaps"
    ffn_dir.mkdir(parents=True, exist_ok=True)
    plot_ffn_heatmaps(runs, ffn_dir)

    payload = {
        "config": {
            "depth": DEPTH, "k_star": K_STAR, "lr": LR, "batch_size": BATCH_SIZE,
            "max_steps": MAX_STEPS, "eval_every": EVAL_EVERY,
            "stage_threshold": STAGE_THRESHOLD, "stop_threshold": STOP_THRESH,
            "n_trials": N_TRIALS, "base_seed": BASE_SEED, "ci_mult": CI_MULT, "device": str(device),
        },
        "bc_stop_samples": bc_stop_samples,
        "a_stop_samples": a_stop_samples,
        "metric_term": {opt: {a: {str(k): v for k, v in d.items()} for a, d in dd.items()} for opt, dd in metric_term.items()},
        "metric_full": {opt: {a: {str(k): v for k, v in d.items()} for a, d in dd.items()} for opt, dd in metric_full.items()},
        "stage_history": stage_history,  # Stage success iterations for B and C
        "out_dir_bc": str(out_dir_bc),
        "out_dir_a": str(out_dir_a),
    }
    out_json = out_dir_a / "small_lr_results_trainableffn.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[SAVE] {out_json}", flush=True)

    print("\n[FINISH] All done!", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
