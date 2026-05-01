import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import torch

from algorithms import _actions_matrix, _first_eos_pos, _full_path_correct, _prefix_correct, generate_batch
from model import ParityTransformer


@dataclass
class Edge:
    name: str
    parent: int
    child: int


def parse_args():
    p = argparse.ArgumentParser(description="Monte-Carlo population-gradient vs finite-sample gradient diagnostics.")
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--k_star", type=int, default=3)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_total", type=int, default=1000000, help="Finite-sample budget n used for diagnostics.")
    p.add_argument("--n_pop", type=int, default=200000, help="MC samples used as population-gradient proxy.")
    p.add_argument("--micro_batch", type=int, default=20000)
    p.add_argument("--lr_A", type=float, default=100000.0)
    p.add_argument("--lr_BC", type=float, default=100000.0)
    p.add_argument("--secret_indices", type=str, default="", help="Comma-separated 0-based indices; default 0..k*-1.")
    p.add_argument("--out_json", type=Path, default=None)
    return p.parse_args()


def _default_secret_indices(depth: int, k_star: int, override: str) -> List[int]:
    if override.strip():
        values = [int(tok) for tok in override.split(",") if tok.strip() != ""]
        if len(values) != k_star:
            raise SystemExit(f"--secret_indices must have length k_star={k_star}, got {len(values)}")
        if any(v < 0 or v >= depth for v in values):
            raise SystemExit(f"--secret_indices must be in [0, depth-1], got {values}")
        if len(set(values)) != len(values) or sorted(values) != values:
            raise SystemExit("--secret_indices must be unique and strictly increasing (monotone CoT legality).")
        return values
    return list(range(k_star))


def _edge_list(depth: int, secret: Sequence[int]) -> List[Edge]:
    eos = depth
    edges = [Edge(name="EOS->i1", parent=eos, child=secret[0])]
    for i in range(1, len(secret)):
        edges.append(Edge(name=f"i{i}->i{i+1}", parent=secret[i - 1], child=secret[i]))
    edges.append(Edge(name=f"i{len(secret)}->EOS", parent=secret[-1], child=eos))
    return edges


def _estimate_grad_A(
    model: ParityTransformer,
    *,
    depth: int,
    secret_indices: Sequence[int],
    n: int,
    micro_batch: int,
    device: torch.device,
) -> torch.Tensor:
    model.attn_W.grad = None
    seen = 0
    while seen < n:
        bsz = min(micro_batch, n - seen)
        bits, targets = generate_batch(bsz, depth, device, secret_indices)
        _, extra = model(bits, max_steps=depth + 1, greedy_eval=False)
        reward = (extra["final_parity_bit"] == targets).float().detach()
        sum_logprob = torch.stack(extra["logprobs"], dim=1).sum(dim=1)
        loss = -(reward * sum_logprob).sum() / float(n)
        loss.backward()
        seen += bsz
    grad = model.attn_W.grad.detach().clone()
    model.attn_W.grad = None
    return -grad


def _estimate_grad_B(
    model: ParityTransformer,
    *,
    depth: int,
    k_star: int,
    secret_indices: Sequence[int],
    ell: int,
    n: int,
    micro_batch: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Algorithm B stage-ell gradient estimator (updates only step ell).
    Uses rejection sampling to match paper external truncation: discard samples that terminate before step ell.
    """
    if ell < 1 or ell > k_star + 1:
        raise ValueError("ell out of range")
    model.attn_W.grad = None
    got = 0
    t_index = ell - 1
    while got < n:
        cand = min(micro_batch, max(1024, (n - got) * 4))
        bits, targets = generate_batch(cand, depth, device, secret_indices)
        _, extra = model(bits, max_steps=depth + 1, greedy_eval=False)
        actions = _actions_matrix(extra, steps=depth + 1)
        eos_pos = _first_eos_pos(actions, eos_index=depth)
        # For ell<=k*: discard if EOS appears within the first ell decisions => eos_pos < ell.
        # For ell=k*+1: we only need the (k*+1)-th decision to exist => eos_pos >= k*.
        accept = eos_pos >= (ell if ell <= k_star else k_star)
        idx = torch.nonzero(accept, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        take = min(n - got, idx.numel())
        idx = idx[:take]
        if ell <= k_star:
            ok = _prefix_correct(actions[idx, :ell], secret_indices[:ell])
        else:
            ok = _full_path_correct(actions[idx, : k_star + 1], secret_indices, eos_index=depth) & (eos_pos[idx] == k_star)
        reward = ok.float().detach()
        logprob = extra["logprobs"][t_index][idx]
        loss = -(reward * logprob).sum() / float(n)
        loss.backward()
        got += take
    grad = model.attn_W.grad.detach().clone()
    model.attn_W.grad = None
    return -grad


def _estimate_grad_C(
    model: ParityTransformer,
    *,
    depth: int,
    k_star: int,
    secret_indices: Sequence[int],
    t: int,
    n: int,
    micro_batch: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Algorithm C step-t gradient estimator (updates only step t), with forced hint prefix of length t-1.
    No rejection sampling: every sample counts; early EOS implies reward=0.
    """
    if t < 1 or t > k_star + 1:
        raise ValueError("t out of range")
    forced_prefix = list(secret_indices[: t - 1])
    model.attn_W.grad = None
    seen = 0
    while seen < n:
        bsz = min(micro_batch, n - seen)
        bits, targets = generate_batch(bsz, depth, device, secret_indices)
        _, extra = model(bits, max_steps=depth + 1, greedy_eval=False, forced_prefix=forced_prefix)
        actions = _actions_matrix(extra, steps=depth + 1)
        eos_pos = _first_eos_pos(actions, eos_index=depth)
        ok = _full_path_correct(actions[:, : k_star + 1], secret_indices, eos_index=depth) & (eos_pos == k_star)
        reward = ok.float().detach()
        logprob_t = extra["logprobs"][t - 1]
        loss = -(reward * logprob_t).sum() / float(n)
        loss.backward()
        seen += bsz
    grad = model.attn_W.grad.detach().clone()
    model.attn_W.grad = None
    return -grad


def _summarize_edges(g: torch.Tensor, edges: Sequence[Edge]) -> dict:
    out = {}
    for e in edges:
        out[e.name] = float(g[e.parent, e.child].item())
    return out


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    secret = _default_secret_indices(args.depth, args.k_star, args.secret_indices)
    edges = _edge_list(args.depth, secret)

    report = {
        "depth": args.depth,
        "k_star": args.k_star,
        "secret_indices": list(secret),
        "beta": args.beta,
        "n_total": args.n_total,
        "n_pop": args.n_pop,
        "micro_batch": args.micro_batch,
        "lr_A": args.lr_A,
        "lr_BC": args.lr_BC,
        "algorithms": {},
    }

    # Algorithm A: one-shot gradient
    model_A = ParityTransformer(args.depth, beta=args.beta).to(device)
    gA_hat = _estimate_grad_A(model_A, depth=args.depth, secret_indices=secret, n=args.n_total, micro_batch=args.micro_batch, device=device)
    gA_pop = _estimate_grad_A(model_A, depth=args.depth, secret_indices=secret, n=args.n_pop, micro_batch=args.micro_batch, device=device)
    report["algorithms"]["A"] = {
        "grad_hat_edges": _summarize_edges(gA_hat, edges),
        "grad_pop_edges": _summarize_edges(gA_pop, edges),
        "grad_diff_fro": float(torch.linalg.norm(gA_hat - gA_pop).item()),
    }

    # Algorithm B: stage-wise gradients (simulate sequential updates)
    model_B = ParityTransformer(args.depth, beta=args.beta).to(device)
    per_stage = args.n_total // (args.k_star + 1)
    report["algorithms"]["B"] = {"per_stage_n": per_stage, "stages": []}
    for ell in range(1, args.k_star + 2):
        g_hat = _estimate_grad_B(
            model_B,
            depth=args.depth,
            k_star=args.k_star,
            secret_indices=secret,
            ell=ell,
            n=per_stage,
            micro_batch=args.micro_batch,
            device=device,
        )
        g_pop = _estimate_grad_B(
            model_B,
            depth=args.depth,
            k_star=args.k_star,
            secret_indices=secret,
            ell=ell,
            n=args.n_pop,
            micro_batch=args.micro_batch,
            device=device,
        )
        stage = {
            "ell": ell,
            "grad_hat_edges": _summarize_edges(g_hat, edges),
            "grad_pop_edges": _summarize_edges(g_pop, edges),
            "grad_diff_fro": float(torch.linalg.norm(g_hat - g_pop).item()),
        }
        # Apply the finite-sample update to mimic training
        with torch.no_grad():
            model_B.attn_W.add_(args.lr_BC * g_hat)
        report["algorithms"]["B"]["stages"].append(stage)

    # Algorithm C: reverse schedule, simulate sequential updates
    model_C = ParityTransformer(args.depth, beta=args.beta).to(device)
    report["algorithms"]["C"] = {"per_stage_n": per_stage, "stages": []}
    for t in range(args.k_star + 1, 0, -1):
        g_hat = _estimate_grad_C(
            model_C,
            depth=args.depth,
            k_star=args.k_star,
            secret_indices=secret,
            t=t,
            n=per_stage,
            micro_batch=args.micro_batch,
            device=device,
        )
        g_pop = _estimate_grad_C(
            model_C,
            depth=args.depth,
            k_star=args.k_star,
            secret_indices=secret,
            t=t,
            n=args.n_pop,
            micro_batch=args.micro_batch,
            device=device,
        )
        stage = {
            "t": t,
            "grad_hat_edges": _summarize_edges(g_hat, edges),
            "grad_pop_edges": _summarize_edges(g_pop, edges),
            "grad_diff_fro": float(torch.linalg.norm(g_hat - g_pop).item()),
        }
        with torch.no_grad():
            model_C.attn_W.add_(args.lr_BC * g_hat)
        report["algorithms"]["C"]["stages"].append(stage)

    if args.out_json is not None:
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[grad] wrote {args.out_json}")
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
