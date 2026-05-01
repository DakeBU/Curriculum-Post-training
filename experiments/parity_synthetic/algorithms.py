# Part of the official implementation of:
# "Query and Sampling Complexity of Curriculum Reinforcement Learning
# for Transformers" (arXiv:2511.07372)
#
# Implements Algorithms A (No Curriculum), B (Depth-Increasing),
# and C (Hint-Decreasing) for the sparse parity task, plus test-time
# scaling algorithms 4--6 (Theorem 4).

import math
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import torch

from .model import ParityTransformer


def _parity(bits: torch.Tensor, indices: Sequence[int]) -> torch.Tensor:
    if not indices:
        return torch.zeros(bits.shape[0], device=bits.device, dtype=torch.float32)
    idx = torch.as_tensor(indices, device=bits.device, dtype=torch.long)
    return (bits.index_select(1, idx).sum(dim=1) % 2).float()


def generate_batch(
    batch_size: int,
    length: int,
    device: torch.device,
    secret_indices: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns bits in {0,1} and the parity targets for a sparse parity task.

    This matches the parity class in the paper: the label is parity of bits on a hidden
    secret index set S* of size k* (EOS is handled by the trajectory, not the target).
    """
    bits = torch.randint(0, 2, (batch_size, length), device=device, dtype=torch.float32)
    targets = _parity(bits, secret_indices)
    return bits, targets


@dataclass
class TrainConfig:
    depth: int
    k_star: int
    n_total: int
    micro_batch: int
    device: torch.device
    target_acc: float
    seed: int = 0
    beta: float = 1.0
    secret_indices: List[int] = field(default_factory=list)
    lr_A: float | None = None
    lr_BC: float | None = None
    artifacts_dir: str | None = None


@dataclass
class TrainState:
    model: ParityTransformer
    optimizer: torch.optim.Optimizer
    history: List[Dict] = field(default_factory=list)
    samples_seen: int = 0


def _artifacts_root(cfg: TrainConfig) -> Path | None:
    if not cfg.artifacts_dir:
        return None
    root = Path(cfg.artifacts_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _save_W_snapshot(cfg: TrainConfig, model: ParityTransformer, name: str) -> str | None:
    root = _artifacts_root(cfg)
    if root is None:
        return None
    snap_dir = root / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    path = snap_dir / f"{name}.pt"
    tensor = model.attn_W.detach().float().cpu()
    torch.save(tensor, path)
    return str(path)


def _stage_sample_counts(total: int, stages: int) -> List[int]:
    base = total // stages
    rem = total % stages
    return [base + (1 if i < rem else 0) for i in range(stages)]


def _actions_matrix(extra: Dict, steps: int) -> torch.Tensor:
    actions = extra["actions"]
    if not actions:
        return torch.full((0, steps), -1, dtype=torch.long)
    stacked = torch.stack(actions, dim=1)  # [B, T]
    if stacked.shape[1] >= steps:
        return stacked[:, :steps]
    pad = torch.full((stacked.shape[0], steps - stacked.shape[1]), -1, device=stacked.device, dtype=stacked.dtype)
    return torch.cat([stacked, pad], dim=1)


def _first_eos_pos(actions: torch.Tensor, eos_index: int) -> torch.Tensor:
    """
    actions: [B, T]
    Returns the first position of eos_index for each sample.
    Assumes EOS appears at least once in each row.
    """
    eos = actions == eos_index
    # argmax gives first True because values are 0/1 and True values become 1.
    return eos.float().argmax(dim=1)


def _prefix_correct(actions: torch.Tensor, secret_prefix: Sequence[int]) -> torch.Tensor:
    if not secret_prefix:
        return torch.ones(actions.shape[0], device=actions.device, dtype=torch.bool)
    prefix = torch.as_tensor(secret_prefix, device=actions.device, dtype=actions.dtype).unsqueeze(0)
    return (actions[:, : len(secret_prefix)] == prefix).all(dim=1)


def _full_path_correct(actions: torch.Tensor, secret_indices: Sequence[int], eos_index: int) -> torch.Tensor:
    secret_ok = _prefix_correct(actions, secret_indices)
    eos_ok = actions[:, len(secret_indices)] == eos_index
    return secret_ok & eos_ok


def _oracle_depth_stage(extra: Dict, *, secret_indices: Sequence[int], depth: int, ell: int, k_star: int) -> torch.Tensor:
    """
    Family oracle for depth-increasing curriculum.

    - For 1 <= ell <= k*: accept iff the first ell sampled indices equal the true secret prefix.
      EOS is externally appended by the algorithm in the paper (we don't require it here).
    - For ell == k*+1: accept iff the full chain is correct AND EOS is sampled at the final step.
    """
    if ell <= k_star:
        actions = _actions_matrix(extra, steps=ell)
        return _prefix_correct(actions, secret_indices[:ell])
    actions = _actions_matrix(extra, steps=k_star + 1)
    return _full_path_correct(actions, secret_indices, eos_index=depth)


def _oracle_terminal_parity(extra: Dict, targets: torch.Tensor) -> torch.Tensor:
    preds = extra["final_parity_bit"]
    return preds == targets


@torch.no_grad()
def _rollout(
    model: ParityTransformer,
    *,
    bits: torch.Tensor,
    depth: int,
    forced_prefix: Sequence[int] | None = None,
) -> Dict:
    _, extra = model(bits, max_steps=depth + 1, greedy_eval=False, forced_prefix=list(forced_prefix) if forced_prefix else None)
    return extra


@torch.no_grad()
def _collect_stage_batch(
    model: ParityTransformer,
    *,
    depth: int,
    device: torch.device,
    secret_indices: Sequence[int],
    k_star: int,
    want: int,
    forced_prefix: Sequence[int] | None,
    accept_fn,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """
    Collects `want` accepted samples according to accept_fn(extra, bits, targets) -> mask[batch].
    Returns bits, targets, and a packed dict containing:
      - actions: [want, T] where T=depth+1
      - logprobs: list length T with tensors [want]
      - final_parity_bit: [want]
      - eos_pos: [want]
    """
    bits_out = []
    targets_out = []
    actions_out = []
    logprobs_out: List[List[torch.Tensor]] = []
    parity_out = []
    eos_pos_out = []

    while sum(b.shape[0] for b in bits_out) < want:
        # Oversample a bit to reduce loops when acceptance is low.
        cand = max(1024, int((want - sum(b.shape[0] for b in bits_out)) * 2))
        bits, targets = generate_batch(cand, depth, device, secret_indices)
        extra = _rollout(model, bits=bits, depth=depth, forced_prefix=forced_prefix)

        actions = _actions_matrix(extra, steps=depth + 1)  # [cand, T]
        eos_pos = _first_eos_pos(actions, eos_index=depth)
        mask = accept_fn(extra, actions, eos_pos, targets)
        if not mask.any():
            continue

        take = min(want - sum(b.shape[0] for b in bits_out), int(mask.sum().item()))
        idx = torch.nonzero(mask, as_tuple=False).squeeze(1)[:take]
        bits_out.append(bits[idx])
        targets_out.append(targets[idx])
        actions_out.append(actions[idx])
        parity_out.append(extra["final_parity_bit"][idx])
        eos_pos_out.append(eos_pos[idx])

        if not logprobs_out:
            logprobs_out = [[] for _ in range(depth + 1)]
        for t, lp in enumerate(extra["logprobs"]):
            logprobs_out[t].append(lp[idx])

    bits_cat = torch.cat(bits_out, dim=0)
    targets_cat = torch.cat(targets_out, dim=0)
    packed = {
        "actions": torch.cat(actions_out, dim=0),
        "final_parity_bit": torch.cat(parity_out, dim=0),
        "eos_pos": torch.cat(eos_pos_out, dim=0),
        "logprobs": [torch.cat(chunks, dim=0) if chunks else torch.zeros(want, device=device) for chunks in logprobs_out],
    }
    return bits_cat, targets_cat, packed


@torch.no_grad()
def _diagnostics(
    model: ParityTransformer,
    *,
    bits: torch.Tensor,
    secret_indices: Sequence[int],
    k_star: int,
    depth: int,
) -> Dict[str, float]:
    extra = _rollout(model, bits=bits, depth=depth)
    actions_full = _actions_matrix(extra, steps=depth + 1)
    eos_pos = _first_eos_pos(actions_full, eos_index=depth)
    actions = actions_full[:, : k_star + 1]
    prefix_ok = _prefix_correct(actions[:, :k_star], secret_indices).float().mean().item()
    eos_at_k1 = (eos_pos == k_star).float().mean().item()
    full_path_ok = (_full_path_correct(actions, secret_indices, eos_index=depth) & (eos_pos == k_star)).float().mean().item()
    return {
        "prefix_k_acc": prefix_ok,
        "eos_pos_eq_kplus1_rate": eos_at_k1,
        "full_path_eq_kplus1_acc": full_path_ok,
    }


def _reinforce_update_accum(
    state: TrainState,
    *,
    total_samples: int,
    micro_batch: int,
    make_batch,
    compute_loss,
):
    """
    One gradient update with gradient accumulation to support very large n_total.
    """
    state.optimizer.zero_grad(set_to_none=True)
    seen = 0
    last_metrics: Dict[str, float] = {}
    while seen < total_samples:
        bsz = min(micro_batch, total_samples - seen)
        batch = make_batch(bsz)
        loss, metrics = compute_loss(batch, bsz, total_samples)
        loss.backward()
        last_metrics = metrics
        seen += bsz
    torch.nn.utils.clip_grad_norm_(state.model.parameters(), 1.0)
    state.optimizer.step()
    return last_metrics

@torch.no_grad()
def evaluate(
    model: ParityTransformer,
    depth: int,
    device: torch.device,
    secret_indices: Sequence[int],
    *,
    k_star: int,
    mode: str,
    ell: int | None = None,
    batches: int = 10,
    batch_size: int = 512,
) -> float:
    """
    Estimates oracle success probability under sampling (not greedy decoding).

    mode:
      - "terminal_parity": terminal parity correctness on the full task (can be ~0.5 under spurious success).
      - "depth_stage": depth-increasing family oracle at stage ell (1..k*+1), measuring prefix/EOS correctness.
      - "full_path": full correct path (all secret indices + EOS).
    """
    total = 0
    correct = 0
    for _ in range(batches):
        bits, targets = generate_batch(batch_size, depth, device, secret_indices)
        if mode == "terminal_parity":
            _, extra = model(bits, max_steps=depth + 1, greedy_eval=False)
            ok = _oracle_terminal_parity(extra, targets)
        elif mode == "depth_stage":
            if ell is None:
                raise ValueError("ell is required for mode=depth_stage")
            extra = _rollout(model, bits=bits, depth=depth)
            actions = _actions_matrix(extra, steps=depth + 1)
            eos_pos = _first_eos_pos(actions, eos_index=depth)
            if ell <= k_star:
                # External truncation: require EOS not in first ell steps.
                ok = (eos_pos >= ell) & _prefix_correct(actions[:, :ell], secret_indices[:ell])
            else:
                ok = _full_path_correct(actions[:, : k_star + 1], secret_indices, eos_index=depth) & (eos_pos == k_star)
        elif mode == "full_path":
            extra = _rollout(model, bits=bits, depth=depth)
            actions = _actions_matrix(extra, steps=depth + 1)
            eos_pos = _first_eos_pos(actions, eos_index=depth)
            ok = _full_path_correct(actions[:, : k_star + 1], secret_indices, eos_index=depth) & (eos_pos == k_star)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        acc = ok.float().mean().item()
        total += batch_size
        correct += acc * batch_size
    return correct / total


def log_history(state: TrainState, step: int, eval_acc: float, tag: str, extra: Dict | None = None):
    record = {
        "step": step,
        "samples_seen": state.samples_seen,
        "eval_acc": eval_acc,
        "tag": tag,
    }
    if extra:
        record.update(extra)
    state.history.append(record)


def _default_secret_indices(cfg: TrainConfig) -> List[int]:
    if cfg.secret_indices:
        return list(cfg.secret_indices)
    # Canonical choice: the first k* indices are the secret set.
    return list(range(cfg.k_star))


def _lr_or(cfg: TrainConfig, requested: float | None, fallback: float) -> float:
    if requested is not None:
        return requested
    return fallback


def build_state(cfg: TrainConfig, lr: float) -> TrainState:
    torch.manual_seed(cfg.seed)
    model = ParityTransformer(cfg.depth, beta=cfg.beta).to(cfg.device)
    optimizer = torch.optim.SGD([model.attn_W], lr=lr)
    return TrainState(model=model, optimizer=optimizer)


def train_no_curriculum(cfg: TrainConfig) -> TrainState:
    """
    Algorithm 1: No-Curriculum REINFORCE Finetuning (A).

    The paper uses a one-shot update: draw one batch of size n0, compute the
    empirical REINFORCE gradient over full trajectories, and update once.

    Pseudocode (paper Algorithm 1):
      1) Initialize W(0).
      2) Draw n0 samples: x^(s) ~ Unif([K]^d), τ^(s) ~ p_{W(0)}(.|x^(s)).
      3) ĝ = (1/n0) Σ_s R_x(τ^(s)) * Σ_{ℓ=1}^{k*+1} ∇_W log π_{W(0)}(i_ℓ^(s) | x^(s), ẑ_{1:ℓ}).
      4) W(1) = W(0) + η_A * ĝ.
      5) Return W(1).

    Code mapping:
      - We use a single batch of size cfg.batch_size as n0.
      - We update only the bilinear attention matrix W (model.attn_W), since the proof
        and Algorithms 1–3 focus on REINFORCE updates of per-step attention logit gaps.
    """
    secret_indices = _default_secret_indices(cfg)
    lr = _lr_or(cfg, cfg.lr_A, 100_000.0)
    state = build_state(cfg, lr=lr)
    n_total = cfg.n_total
    tag = f"algo_A_one_shot_n_{n_total}"
    w_before = _save_W_snapshot(cfg, state.model, f"algo_A_n_{n_total}_W_before")
    train_bits_eval: torch.Tensor | None = None
    train_targets_eval: torch.Tensor | None = None

    def make_batch(bsz: int):
        return generate_batch(bsz, cfg.depth, cfg.device, secret_indices)

    def compute_loss(batch, bsz: int, total: int):
        nonlocal train_bits_eval, train_targets_eval
        bits, targets = batch
        if train_bits_eval is None:
            take = min(8192, bits.shape[0])
            train_bits_eval = bits[:take].detach()
            train_targets_eval = targets[:take].detach()
        _, extra = state.model(bits, max_steps=cfg.depth + 1, greedy_eval=False)
        ok = _oracle_terminal_parity(extra, targets)
        reward = ok.float()
        sum_logprob = torch.stack(extra["logprobs"], dim=1).sum(dim=1)
        loss = -(reward.detach() * sum_logprob).sum() / float(total)
        return loss, {"mean_reward": reward.mean().item()}

    metrics = _reinforce_update_accum(
        state,
        total_samples=n_total,
        micro_batch=cfg.micro_batch,
        make_batch=make_batch,
        compute_loss=compute_loss,
    )
    w_after = _save_W_snapshot(cfg, state.model, f"algo_A_n_{n_total}_W_after")

    state.samples_seen += n_total
    test_terminal_parity = evaluate(
        state.model,
        cfg.depth,
        cfg.device,
        secret_indices,
        k_star=cfg.k_star,
        mode="terminal_parity",
    )
    test_full_path = evaluate(
        state.model,
        cfg.depth,
        cfg.device,
        secret_indices,
        k_star=cfg.k_star,
        mode="full_path",
    )
    train_terminal_parity = float("nan")
    train_full_path = float("nan")
    if train_bits_eval is not None and train_targets_eval is not None:
        with torch.no_grad():
            _, extra_train = state.model(train_bits_eval, max_steps=cfg.depth + 1, greedy_eval=False)
            train_terminal_parity = _oracle_terminal_parity(extra_train, train_targets_eval).float().mean().item()
            actions_train = _actions_matrix(extra_train, steps=cfg.depth + 1)
            eos_pos_train = _first_eos_pos(actions_train, eos_index=cfg.depth)
            ok_train = _full_path_correct(actions_train[:, : cfg.k_star + 1], secret_indices, eos_index=cfg.depth) & (
                eos_pos_train == cfg.k_star
            )
            train_full_path = ok_train.float().mean().item()
    diag_bits, _ = generate_batch(4096, cfg.depth, cfg.device, secret_indices)
    diags = _diagnostics(state.model, bits=diag_bits, secret_indices=secret_indices, k_star=cfg.k_star, depth=cfg.depth)
    log_history(
        state,
        step=1,
        eval_acc=test_terminal_parity,
        tag=tag,
        extra={
            "lr": lr,
            "k_star": cfg.k_star,
            "n_total": n_total,
            "mean_reward": metrics.get("mean_reward"),
            "sub_task_acc": test_terminal_parity,
            "train_terminal_parity_acc": train_terminal_parity,
            "train_full_path_acc": train_full_path,
            "test_terminal_parity_acc": test_terminal_parity,
            "test_full_path_acc": test_full_path,
            "terminal_parity_acc": test_terminal_parity,
            "full_path_acc": test_full_path,
            "W_before_path": w_before,
            "W_after_path": w_after,
            **diags,
        },
    )
    return state


def train_depth_curriculum(cfg: TrainConfig) -> TrainState:
    """
    Algorithm 2: Depth-Increasing Curriculum REINFORCE Finetuning (B).

    Parity-specific family oracle with external truncation:
    - For 1 <= ℓ <= k*: reward is 1 iff the first ℓ sampled indices equal the true secret prefix.
      Samples that terminate early (EOS appears within the first ℓ decisions) are discarded, matching
      Algorithm 2's truncation rule.
    - For ℓ == k*+1: reward is 1 iff the full chain is correct AND EOS is first sampled exactly at step k*+1.

    Pseudocode (paper Algorithm 2):
      1) Initialize W(0).
      2) For ℓ = 1..k*+1:
         a) Draw n_ℓ samples: x^(s) ~ Unif([K]^d), τ^(s) ~ p_{W(ℓ-1)}(.|x^(s)).
         b) If ℓ < k*+1, truncate each τ^(s) at length (ℓ+1):
            - If EOS appears at position <= ℓ, discard the sample.
            - Else append EOS to form τ_trunc^(s).
            If ℓ = k*+1, τ_trunc^(s) := τ^(s).
         c) ĝ_ℓ = (1/n_ℓ) Σ_s R_x^S*(τ_trunc^(s)) ∇_W log π_{W(ℓ-1)}(i_ℓ^(s) | x^(s), ẑ_{1:ℓ}).
         d) W(ℓ) = W(ℓ-1) + η_ℓ^B * ĝ_ℓ.
      3) Return W(k*+1).

    Code mapping:
      - We implement the paper's "discard if EOS appears within the first ℓ decisions" via rejection sampling
        using the first EOS position `eos_pos`.
      - We update ONLY the step-ℓ log-probability term (Algorithm 2, line 9–11).
    """
    secret_indices = _default_secret_indices(cfg)
    lr = _lr_or(cfg, cfg.lr_BC, 100_000.0)
    state = build_state(cfg, lr=lr)
    step = 0

    # One gradient step per stage, for stages ℓ=1..k*+1 (the last stage updates the EOS decision).
    per_stage = _stage_sample_counts(cfg.n_total, cfg.k_star + 1)
    for ell, n_ell in zip(range(1, cfg.k_star + 2), per_stage, strict=True):
        t_index = ell - 1
        w_before = _save_W_snapshot(cfg, state.model, f"algo_B_stage_{ell}_W_before")
        train_bits_eval: torch.Tensor | None = None
        train_targets_eval: torch.Tensor | None = None

        def make_batch(bsz: int):
            nonlocal train_bits_eval, train_targets_eval
            bits_chunks = []
            targets_chunks = []
            actions_chunks = []
            eos_chunks = []
            logprob_chunks = []
            got = 0
            while got < bsz:
                cand = max(1024, (bsz - got) * 4)
                bits, targets = generate_batch(cand, cfg.depth, cfg.device, secret_indices)
                _, extra = state.model(bits, max_steps=cfg.depth + 1, greedy_eval=False)
                actions = _actions_matrix(extra, steps=cfg.depth + 1)
                eos_pos = _first_eos_pos(actions, eos_index=cfg.depth)
                if ell <= cfg.k_star:
                    accept = eos_pos >= ell
                    reward_ok = _prefix_correct(actions[:, :ell], secret_indices[:ell])
                else:
                    accept = eos_pos >= cfg.k_star
                    reward_ok = _full_path_correct(actions[:, : cfg.k_star + 1], secret_indices, eos_index=cfg.depth) & (eos_pos == cfg.k_star)
                accept_idx = torch.nonzero(accept, as_tuple=False).squeeze(1)
                if accept_idx.numel() == 0:
                    continue
                take = min(bsz - got, accept_idx.numel())
                idx = accept_idx[:take]
                bits_chunks.append(bits[idx])
                targets_chunks.append(targets[idx])
                actions_chunks.append(actions[idx, : cfg.k_star + 1])
                eos_chunks.append(eos_pos[idx])
                logprob_chunks.append(extra["logprobs"][t_index][idx])
                got += take
                if train_bits_eval is None:
                    take_eval = min(8192, idx.numel())
                    train_bits_eval = bits[idx[:take_eval]].detach()
                    train_targets_eval = targets[idx[:take_eval]].detach()
            packed = {
                "actions": torch.cat(actions_chunks, dim=0),
                "eos_pos": torch.cat(eos_chunks, dim=0),
                "logprob": torch.cat(logprob_chunks, dim=0),
            }
            return torch.cat(bits_chunks, dim=0), torch.cat(targets_chunks, dim=0), packed

        def compute_loss(batch, bsz: int, total: int):
            bits, targets, packed = batch
            actions = packed["actions"]
            eos_pos = packed["eos_pos"]
            if ell <= cfg.k_star:
                ok = _prefix_correct(actions[:, :ell], secret_indices[:ell]) & (eos_pos >= ell)
            else:
                ok = _full_path_correct(actions, secret_indices, eos_index=cfg.depth) & (eos_pos == cfg.k_star)
            reward = ok.float()
            logprob = packed["logprob"]
            loss = -(reward.detach() * logprob).sum() / float(total)
            return loss, {"mean_reward": reward.mean().item()}

        metrics = _reinforce_update_accum(
            state,
            total_samples=n_ell,
            micro_batch=cfg.micro_batch,
            make_batch=make_batch,
            compute_loss=compute_loss,
        )
        w_after = _save_W_snapshot(cfg, state.model, f"algo_B_stage_{ell}_W_after")

        state.samples_seen += n_ell
        step += 1
        stage_acc = evaluate(
            state.model,
            cfg.depth,
            cfg.device,
            secret_indices,
            k_star=cfg.k_star,
            mode="depth_stage",
            ell=ell,
        )
        # Sub-task accuracy: conditional next-action correctness given the correct prefix so far.
        with torch.no_grad():
            bits_eval, _ = generate_batch(8192, cfg.depth, cfg.device, secret_indices)
            extra_eval = _rollout(state.model, bits=bits_eval, depth=cfg.depth)
            actions_eval = _actions_matrix(extra_eval, steps=cfg.depth + 1)
            eos_pos_eval = _first_eos_pos(actions_eval, eos_index=cfg.depth)
            if ell <= cfg.k_star:
                prefix_ok = _prefix_correct(actions_eval, secret_indices[: ell - 1])
                eligible = prefix_ok & (eos_pos_eval >= ell)
                target_action = secret_indices[ell - 1]
                if eligible.any():
                    sub_task_acc = (actions_eval[eligible, ell - 1] == target_action).float().mean().item()
                else:
                    sub_task_acc = 0.0
            else:
                prefix_ok = _prefix_correct(actions_eval, secret_indices)
                eligible = prefix_ok
                target_action = cfg.depth
                if eligible.any():
                    sub_task_acc = (actions_eval[eligible, cfg.k_star] == target_action).float().mean().item()
                else:
                    sub_task_acc = 0.0
        test_terminal_parity = evaluate(
            state.model,
            cfg.depth,
            cfg.device,
            secret_indices,
            k_star=cfg.k_star,
            mode="terminal_parity",
        )
        test_full_path = evaluate(
            state.model,
            cfg.depth,
            cfg.device,
            secret_indices,
            k_star=cfg.k_star,
            mode="full_path",
        )
        train_terminal_parity = float("nan")
        train_full_path = float("nan")
        if train_bits_eval is not None and train_targets_eval is not None:
            with torch.no_grad():
                _, extra_train = state.model(train_bits_eval, max_steps=cfg.depth + 1, greedy_eval=False)
                train_terminal_parity = _oracle_terminal_parity(extra_train, train_targets_eval).float().mean().item()
                actions_train = _actions_matrix(extra_train, steps=cfg.depth + 1)
                eos_pos_train = _first_eos_pos(actions_train, eos_index=cfg.depth)
                ok_train = _full_path_correct(actions_train[:, : cfg.k_star + 1], secret_indices, eos_index=cfg.depth) & (
                    eos_pos_train == cfg.k_star
                )
                train_full_path = ok_train.float().mean().item()
        diag_bits, _ = generate_batch(4096, cfg.depth, cfg.device, secret_indices)
        diags = _diagnostics(state.model, bits=diag_bits, secret_indices=secret_indices, k_star=cfg.k_star, depth=cfg.depth)
        log_history(
            state,
            step,
            stage_acc,
            tag=f"algo_B_stage_{ell}",
            extra={
                "lr": lr,
                "k_star": cfg.k_star,
                "n_stage": n_ell,
                "mean_reward": metrics.get("mean_reward"),
                "sub_task_acc": sub_task_acc,
                "train_terminal_parity_acc": train_terminal_parity,
                "train_full_path_acc": train_full_path,
                "test_terminal_parity_acc": test_terminal_parity,
                "test_full_path_acc": test_full_path,
                "terminal_parity_acc": test_terminal_parity,
                "full_path_acc": test_full_path,
                "W_before_path": w_before,
                "W_after_path": w_after,
                **diags,
            },
        )
    return state


def train_hint_curriculum(cfg: TrainConfig) -> TrainState:
    """
    Algorithm 3: Hint-Decreasing Curriculum REINFORCE Finetuning (C).

    Pseudocode (paper Algorithm 3):
      1) Initialize W(0).
      2) For ℓ = 1 down to k*+1 (reverse order in the paper):
         a) Draw n_ℓ samples: x^(s) ~ Unif([K]^d), τ^(s) ~ p_{W(k*+1-ℓ)}(.|x^(s)).
         b) Provide hint prefix of length (k*+1-ℓ):
            h^(s) = (i*_1, i*_2, ..., i*_{k*+1-ℓ}) (the correct prefix).
         c) Sample the remaining suffix τ_hint^(s) from W(k*+1-ℓ) conditioned on h^(s).
         d) ĝ_ℓ = (1/n_ℓ) Σ_s R_x^S*(τ_hint^(s)) ∇_W log π_{W(k*+1-ℓ)}(i_ℓ^(s) | x^(s), ẑ_{1:ℓ}).
         e) W(k*+2-ℓ) = W(k*+1-ℓ) + η_ℓ^C * ĝ_ℓ.
      3) Return W(k*+1).

    Implementation details (explicit ℓ ↔ t mapping):
      - Our sampler indexes decisions by t = 1..k*+1 (t=k*+1 is the EOS decision).
      - The paper's loop variable ℓ refers to "which decision is being updated" under a reverse schedule.
        We implement the same schedule using:
          t := k* + 2 - ℓ
        so:
          ℓ = 1      => t = k*+1 (update EOS decision first)
          ℓ = k*+1   => t = 1    (update first decision last)
      - Hint prefix length is (t-1) = (k*+1-ℓ), matching Algorithm 3 line 5-7.
      - We clamp the first (t-1) actions to the hinted prefix using `forced_prefix`.
      - We update ONLY log π(i_t | ...) for that t (Algorithm 3 line 8-10).

    Parity specialization:
      - Correct chain is i*_1..i*_{k*} = secret_indices and i*_{k*+1} = EOS.
      - Reward oracle is full-path correctness (all secret indices in order, and EOS first sampled at step k*+1).
        Conditioning on the correct hint prefix isolates the gradient signal for the currently-updated step.
    """
    secret_indices = _default_secret_indices(cfg)
    lr = _lr_or(cfg, cfg.lr_BC, 100_000.0)
    state = build_state(cfg, lr=lr)
    step = 0
    k_star = cfg.k_star
    # Iterate ℓ = 1,2,...,k*+1 (reverse indexing in the paper); map to step t = k*+2-ℓ.
    per_stage = _stage_sample_counts(cfg.n_total, cfg.k_star + 1)
    for ell, n_ell in zip(range(1, k_star + 2), per_stage, strict=True):
        t = k_star + 2 - ell
        # Provide hint prefix of length t-1 (Algorithm 3, line 5-7).
        forced_prefix = list(secret_indices[: t - 1])
        w_before = _save_W_snapshot(cfg, state.model, f"algo_C_ell_{ell}_t_{t}_W_before")
        train_bits_eval: torch.Tensor | None = None
        train_targets_eval: torch.Tensor | None = None

        def make_batch(bsz: int):
            nonlocal train_bits_eval, train_targets_eval
            bits, targets = generate_batch(bsz, cfg.depth, cfg.device, secret_indices)
            if train_bits_eval is None:
                take = min(8192, bits.shape[0])
                train_bits_eval = bits[:take].detach()
                train_targets_eval = targets[:take].detach()
            _, extra = state.model(bits, max_steps=cfg.depth + 1, greedy_eval=False, forced_prefix=forced_prefix)
            actions = _actions_matrix(extra, steps=cfg.depth + 1)
            eos_pos = _first_eos_pos(actions, eos_index=cfg.depth)
            packed = {
                "actions": actions[:, : k_star + 1],
                "eos_pos": eos_pos,
                "logprob": extra["logprobs"][t - 1],
            }
            return bits, targets, packed

        def compute_loss(batch, bsz: int, total: int):
            bits, targets, packed = batch
            actions = packed["actions"]
            eos_pos = packed["eos_pos"]
            ok = _full_path_correct(actions, secret_indices, eos_index=cfg.depth) & (eos_pos == cfg.k_star)
            reward = ok.float()
            logprob_t = packed["logprob"]
            loss = -(reward.detach() * logprob_t).sum() / float(total)
            return loss, {"mean_reward": reward.mean().item()}

        metrics = _reinforce_update_accum(
            state,
            total_samples=n_ell,
            micro_batch=cfg.micro_batch,
            make_batch=make_batch,
            compute_loss=compute_loss,
        )
        w_after = _save_W_snapshot(cfg, state.model, f"algo_C_ell_{ell}_t_{t}_W_after")

        state.samples_seen += n_ell
        step += 1
        # Stage metric: correctness of the action at the currently-trained step t under the hinted prefix.
        with torch.no_grad():
            bits_eval, _ = generate_batch(8192, cfg.depth, cfg.device, secret_indices)
            _, extra_eval = state.model(bits_eval, max_steps=cfg.depth + 1, greedy_eval=False, forced_prefix=forced_prefix)
            actions_eval = _actions_matrix(extra_eval, steps=cfg.depth + 1)
            target_action = cfg.depth if t == k_star + 1 else secret_indices[t - 1]
            step_action_acc = (actions_eval[:, t - 1] == target_action).float().mean().item()
        stage_acc = step_action_acc
        test_terminal_parity = evaluate(
            state.model,
            cfg.depth,
            cfg.device,
            secret_indices,
            k_star=k_star,
            mode="terminal_parity",
        )
        test_full_path = evaluate(
            state.model,
            cfg.depth,
            cfg.device,
            secret_indices,
            k_star=k_star,
            mode="full_path",
        )
        train_terminal_parity = float("nan")
        train_full_path = float("nan")
        if train_bits_eval is not None and train_targets_eval is not None:
            with torch.no_grad():
                _, extra_train = state.model(train_bits_eval, max_steps=cfg.depth + 1, greedy_eval=False)
                train_terminal_parity = _oracle_terminal_parity(extra_train, train_targets_eval).float().mean().item()
                actions_train = _actions_matrix(extra_train, steps=cfg.depth + 1)
                eos_pos_train = _first_eos_pos(actions_train, eos_index=cfg.depth)
                ok_train = _full_path_correct(actions_train[:, : k_star + 1], secret_indices, eos_index=cfg.depth) & (
                    eos_pos_train == cfg.k_star
                )
                train_full_path = ok_train.float().mean().item()
        diag_bits, _ = generate_batch(4096, cfg.depth, cfg.device, secret_indices)
        diags = _diagnostics(state.model, bits=diag_bits, secret_indices=secret_indices, k_star=k_star, depth=cfg.depth)
        log_history(
            state,
            step,
            stage_acc,
            tag=f"algo_C_ell_{ell}_t_{t}",
            extra={
                "lr": lr,
                "k_star": k_star,
                "n_stage": n_ell,
                "mean_reward": metrics.get("mean_reward"),
                "sub_task_acc": step_action_acc,
                "train_terminal_parity_acc": train_terminal_parity,
                "train_full_path_acc": train_full_path,
                "test_terminal_parity_acc": test_terminal_parity,
                "test_full_path_acc": test_full_path,
                "terminal_parity_acc": test_terminal_parity,
                "full_path_acc": test_full_path,
                "step_t": t,
                "step_action_acc": step_action_acc,
                "W_before_path": w_before,
                "W_after_path": w_after,
                **diags,
            },
        )
    return state


def save_results(path: str, results: Dict[str, TrainState]):
    serializable = {}
    for name, state in results.items():
        serializable[name] = {
            "samples_seen": state.samples_seen,
            "history": state.history,
        }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


# -----------------------------------------------------------------------------
# Theorem 4: Curriculum Test-time Scaling (Algorithms 4–6)
# -----------------------------------------------------------------------------


@dataclass
class TestTimeScalingResult:
    """
    Bookkeeping for Theorem 4 test-time scaling algorithms.

    - committed_actions: the committed monotone index chain (length k*+1, last token is EOS).
    - oracle_queries: number of Bernoulli oracle queries Y_{j,r}.
    - step_samples: number of one-step samples from TF_base used by (rejection) forcing.
    - full_rollouts: number of full rollouts executed (Algorithm 5 uses these; Algorithm 6 does not).
    """

    committed_actions: List[int]
    oracle_queries: int
    step_samples: int
    full_rollouts: int
    per_depth: List[Dict] = field(default_factory=list)


def theorem4_default_tmax(depth: int, delta: float, *, c: float = 4.0) -> int:
    """
    Default max trials T_max = Θ(d log(d/δ)) used by Algorithms 4–6.

    The paper hides constants; we expose a tunable constant c for practical runs.
    """
    d = max(int(depth), 2)
    delta = float(delta)
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0,1), got {delta}")
    return max(1, int(math.ceil(c * d * math.log(d / delta))))


def theorem4_default_m_alg5(depth: int, k_star: int, ell: int, delta: float, *, c: float = 1.0) -> int:
    """
    Default per-arm repetitions for Algorithm 5:
      m = Θ(d^{2(k*+1-ell)} log(d/δ))
    """
    d = max(int(depth), 2)
    k_star = int(k_star)
    ell = int(ell)
    delta = float(delta)
    if not (1 <= ell <= k_star + 1):
        raise ValueError(f"ell must be in [1, k_star+1], got ell={ell}, k_star={k_star}")
    return max(1, int(math.ceil(c * (d ** (2 * (k_star + 1 - ell))) * math.log(d / delta))))


def theorem4_default_m_alg6(
    depth: int,
    delta: float,
    *,
    rho_spur_sup: float = 0.5,
    c: float = 1.0,
) -> int:
    """
    Default per-arm repetitions for Algorithm 6:
      m_ell = Θ(d^2 (1 - rho_spur^{sup,ell})^{-2} log(d/δ))

    We expose rho_spur_sup (a spurious-success upper bound) as a parameter.
    """
    d = max(int(depth), 2)
    delta = float(delta)
    rho = float(rho_spur_sup)
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"rho_spur_sup must be in [0,1), got {rho}")
    gap = max(1e-6, 1.0 - rho)
    return max(1, int(math.ceil(c * (d**2) * (gap**-2) * math.log(d / delta))))


def _theorem4_candidate_sets(depth: int, k_star: int, *, prefix: Sequence[int], ell: int) -> List[int]:
    """
    Candidate set T_ell under the paper's monotone legality:
      - For ell <= k*: choose a position index in {0..d-1} strictly larger than the previous choice.
      - For ell == k*+1: EOS (index d) is the only valid candidate.

    Note: This mirrors the paper's parity construction where the CoT has exactly k* position tokens
    followed by EOS. We exclude EOS before the final depth.
    """
    d = int(depth)
    k_star = int(k_star)
    ell = int(ell)
    if not (1 <= ell <= k_star):
        raise ValueError(f"ell must be in [1, k_star], got ell={ell}, k_star={k_star}")
    if not prefix:
        start = 0
    else:
        start = int(prefix[-1]) + 1
    # Ensure there remains enough room to place the remaining (k* - ell) indices before EOS.
    # The maximum feasible choice at depth ell is:
    #   j_max = d - 1 - (k* - ell) = d - k* + ell - 1.
    j_max = d - k_star + ell - 1
    if start > j_max:
        return []
    # Exclude EOS early: candidates are positions only.
    return list(range(start, j_max + 1))


def _theorem4_logits_next_action(model: ParityTransformer, prev_index: int, *, allow_eos: bool) -> torch.Tensor:
    """
    Returns logits over {0..d-1, EOS=d} for the next action given the previous index.

    This is a thin wrapper around the model's Eq.(76–78) bilinear logits with legality masking.
    """
    device = model.attn_W.device
    d = int(model.length)

    idx_grid = torch.arange(d + 1, device=device).unsqueeze(0)
    prev = torch.tensor([int(prev_index)], device=device, dtype=torch.long)
    legal_mask = idx_grid > prev.unsqueeze(1)
    if not allow_eos:
        legal_mask = legal_mask.clone()
        legal_mask[:, d] = False

    parent_index = d if prev_index < 0 else int(prev_index)
    query = model.positional[parent_index].unsqueeze(0)
    logits = model._attention_logits(query, legal_mask)
    return logits.squeeze(0)


def _theorem4_sample_actions(
    logits: torch.Tensor,
    *,
    num_samples: int,
    generator: torch.Generator | None,
) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=num_samples, replacement=True, generator=generator)


def _theorem4_force_match(
    model: ParityTransformer,
    *,
    prev_index: int,
    candidate: int,
    t_max: int,
    allow_eos: bool,
    generator: torch.Generator | None,
) -> tuple[bool, int]:
    """
    Forced X-token Rejection Sampling (Algorithm 4), but only for the one-step "hit" event.

    Returns (success, step_samples_used). If success=True, the caller may continue the rollout.
    """
    logits = _theorem4_logits_next_action(model, prev_index, allow_eos=allow_eos)
    draws = _theorem4_sample_actions(logits, num_samples=int(t_max), generator=generator)
    hits = torch.nonzero(draws == int(candidate), as_tuple=False).squeeze(1)
    if hits.numel() == 0:
        return False, int(t_max)
    # First success position (Algorithm 4 stops immediately at the first match).
    used = int(hits.min().item()) + 1
    return True, used


def _theorem4_oracle_depth_stage(prefix: Sequence[int], secret_indices: Sequence[int], *, ell: int, eos_index: int) -> bool:
    """
    Legacy deterministic family oracle for intermediate depths.

    This oracle directly checks whether the (index) prefix equals the ground-truth secret prefix.
    It is *stronger* than the noisy acceptance-gap setting in Theorem 4 and is kept only for
    backwards compatibility / debugging.
    """
    k_star = len(secret_indices)
    if ell <= k_star:
        return list(prefix[:ell]) == list(secret_indices[:ell])
    return list(prefix[: k_star + 1]) == (list(secret_indices) + [int(eos_index)])


def _theorem4_oracle_terminal_parity(extra: Dict, targets: torch.Tensor) -> torch.Tensor:
    """
    Terminal oracle R_x^{f} that checks whether the final pre-EOS token matches the target label.

    In this parity toy model the label is encoded by the final parity bit (μ^0 vs μ^1), so we
    compare `final_parity_bit` against the provided targets in {0,1}.
    """
    preds = extra["final_parity_bit"]
    return preds == targets


@torch.no_grad()
def _theorem4_eval_candidate_acceptance(
    model: ParityTransformer,
    *,
    d: int,
    secret_indices: Sequence[int],
    ell: int,
    forced_prefix: Sequence[int],
    m: int,
    oracle: str,
    generator: torch.Generator | None,
    batch_size: int = 2048,
) -> float:
    """
    Estimates empirical acceptance p_hat for one candidate by Monte Carlo.

    We follow Theorem 4's "token-only observability" setting where each Bernoulli query uses a
    fresh input x ~ Unif({0,1}^d) and a fresh rollout from the fixed TF_base. The only thing we
    "force" is the index prefix (equivalent to FXRS conditioning).

    oracle:
      - "full_parity": query the terminal parity oracle for the full secret set S* (Algorithm 5).
      - "prefix_parity": query the terminal parity oracle for the prefix task ell (Algorithm 6).
    """
    device = model.attn_W.device
    if oracle not in {"full_parity", "prefix_parity"}:
        raise ValueError(f"unknown oracle={oracle}")

    total = 0
    correct = 0
    while total < m:
        take = min(batch_size, m - total)
        bits = torch.randint(0, 2, (take, d), device=device, dtype=torch.float32, generator=generator)
        if oracle == "full_parity":
            targets = _parity(bits, secret_indices)
        else:
            prefix = list(secret_indices[: min(ell, len(secret_indices))])
            targets = _parity(bits, prefix)

        _, extra = model(bits, max_steps=d + 1, greedy_eval=False, forced_prefix=list(forced_prefix))
        ok = _theorem4_oracle_terminal_parity(extra, targets)
        correct += int(ok.float().sum().item())
        total += take
    return correct / float(m)


@torch.no_grad()
def theorem4_fxrs_rollout(
    model: ParityTransformer,
    *,
    bits: torch.Tensor,
    prefix: Sequence[int],
    candidate: int,
    t_max: int,
    allow_eos: bool = True,
    generator: torch.Generator | None,
) -> tuple[Dict, int]:
    """
    Algorithm 4 (FXRS) for the parity model.

    - Rejection-samples the next action until it matches `candidate` (up to T_max tries).
    - On success, rolls out the remaining suffix with TF_base until EOS, returning the full rollout.

    Returns (extra, step_samples_used) and raises RuntimeError if the forcing step fails.
    """
    d = int(model.length)
    bits = bits.to(device=model.attn_W.device, dtype=torch.float32).view(1, d)

    prev = int(prefix[-1]) if prefix else -1
    ok, used = _theorem4_force_match(
        model,
        prev_index=prev,
        candidate=int(candidate),
        t_max=int(t_max),
        allow_eos=bool(allow_eos),
        generator=generator,
    )
    if not ok:
        raise RuntimeError("FXRS failed to force candidate within T_max trials; increase T_max or retry.")

    forced_prefix = list(prefix) + [int(candidate)]
    _, extra = model(bits, max_steps=d + 1, greedy_eval=False, forced_prefix=forced_prefix)
    return extra, used


@torch.no_grad()
def theorem4_algorithm5_bai_fxrs(
    model: ParityTransformer,
    *,
    secret_indices: Sequence[int],
    delta: float,
    t_max: int | None = None,
    m_fn: Callable[[int], int] | None = None,
    m_c: float = 1.0,
    generator: torch.Generator | None = None,
    verbose: bool = False,
    batch_size: int = 2048,
) -> TestTimeScalingResult:
    """
    Algorithm 5: BAI across depths with FXRS and R_x^{f S*}.

    Paper-faithful parity setting: the oracle queried on the terminal token is the **terminal
    parity** oracle R_x^{f_{S*}} (i.e., correct label μ^0/μ^1). This creates the classic parity
    spurious-acceptance issue (baseline ~1/2), so distinguishing the tiny acceptance gaps can be
    exponentially sample-inefficient without curriculum.

    Note: We sample a fresh x ~ Unif({0,1}^d) for every Bernoulli record Y_{j,r}, matching the
    Theorem 4 "identify S*" setting.
    """
    d = int(model.length)
    k_star = len(secret_indices)
    eos_index = d

    if t_max is None:
        t_max = theorem4_default_tmax(d, delta)

    result = TestTimeScalingResult(committed_actions=[], oracle_queries=0, step_samples=0, full_rollouts=0)
    committed: List[int] = []

    for ell in range(1, k_star + 2):
        if ell <= k_star:
            candidates = _theorem4_candidate_sets(d, k_star, prefix=committed, ell=ell)
        else:
            candidates = [eos_index]

        if not candidates:
            raise RuntimeError(f"No legal candidates at depth ell={ell} with prefix={committed}")

        m = m_fn(ell) if m_fn is not None else theorem4_default_m_alg5(d, k_star, ell, delta, c=m_c)
        p_hat: Dict[int, float] = {}

        for j in candidates:
            forced = list(committed) + [int(j)]
            p = _theorem4_eval_candidate_acceptance(
                model,
                d=d,
                secret_indices=secret_indices,
                ell=ell,
                forced_prefix=forced,
                m=int(m),
                oracle="full_parity",
                generator=generator,
                batch_size=batch_size,
            )
            p_hat[int(j)] = float(p)
            result.oracle_queries += int(m)
            result.full_rollouts += int(m)

        # Best arm at this depth.
        j_hat = max(p_hat, key=p_hat.get)

        # Commit depth-ell: (the paper uses rejection-resampling; we commit deterministically here).
        committed.append(int(j_hat))
        result.per_depth.append(
            {
                "ell": ell,
                "candidates": candidates,
                "m": int(m),
                "t_max": int(t_max),
                "p_hat": dict(sorted(p_hat.items(), key=lambda kv: (-kv[1], kv[0]))),
                "chosen": int(j_hat),
            }
        )

        if verbose:
            top = sorted(p_hat.items(), key=lambda kv: kv[1], reverse=True)[:5]
            print(f"[Alg5] ell={ell} chosen={j_hat} top={top}")

    result.committed_actions = committed
    return result


@torch.no_grad()
def theorem4_algorithm6_ltar(
    model: ParityTransformer,
    *,
    secret_indices: Sequence[int],
    delta: float,
    t_max: int | None = None,
    m_per_depth: Sequence[int] | None = None,
    m_c: float = 1.0,
    rho_spur_sup: float = 0.5,
    generator: torch.Generator | None = None,
    verbose: bool = False,
    batch_size: int = 2048,
) -> TestTimeScalingResult:
    """
    Algorithm 6: Layer-wise Truncated Accept-Reject (LTAR) with R_x^{F S*}.

    Parity instantiation of LTAR using a **curriculum family oracle**:

      - At depth ell, the oracle checks the *prefix parity* task: parity of secret indices
        {i_1, ..., i_ell}. This is queried on the terminal token of a full rollout from TF_base.
      - This increases the acceptance gap from Θ(d^{-(k+1-ell)}) (Algorithm 5) to Θ(d^{-1})
        because only "EOS happens to occur at depth ell+1" is needed for a decisive signal.

    We again sample a fresh x ~ Unif({0,1}^d) per Bernoulli record.
    """
    d = int(model.length)
    k_star = len(secret_indices)
    eos_index = d

    if t_max is None:
        t_max = theorem4_default_tmax(d, delta)

    if m_per_depth is None:
        m_per_depth = [theorem4_default_m_alg6(d, delta, rho_spur_sup=rho_spur_sup, c=m_c) for _ in range(k_star + 1)]
    if len(m_per_depth) != k_star + 1:
        raise ValueError(f"m_per_depth must have length k_star+1={k_star+1}, got {len(m_per_depth)}")

    result = TestTimeScalingResult(committed_actions=[], oracle_queries=0, step_samples=0, full_rollouts=0)
    committed: List[int] = []

    for ell in range(1, k_star + 2):
        if ell <= k_star:
            candidates = _theorem4_candidate_sets(d, k_star, prefix=committed, ell=ell)
        else:
            candidates = [eos_index]

        if not candidates:
            raise RuntimeError(f"No legal candidates at depth ell={ell} with prefix={committed}")

        m = int(m_per_depth[ell - 1])
        p_hat: Dict[int, float] = {}

        for j in candidates:
            forced = list(committed) + [int(j)]
            p = _theorem4_eval_candidate_acceptance(
                model,
                d=d,
                secret_indices=secret_indices,
                ell=ell,
                forced_prefix=forced,
                m=int(m),
                oracle="prefix_parity",
                generator=generator,
                batch_size=batch_size,
            )
            p_hat[int(j)] = float(p)
            result.oracle_queries += int(m)
            result.full_rollouts += int(m)

        j_hat = max(p_hat, key=p_hat.get)
        committed.append(int(j_hat))
        result.per_depth.append(
            {
                "ell": ell,
                "candidates": candidates,
                "m": int(m),
                "t_max": int(t_max),
                "p_hat": dict(sorted(p_hat.items(), key=lambda kv: (-kv[1], kv[0]))),
                "chosen": int(j_hat),
            }
        )
        if verbose:
            top = sorted(p_hat.items(), key=lambda kv: kv[1], reverse=True)[:5]
            print(f"[Alg6] ell={ell} chosen={j_hat} top={top}")

    result.committed_actions = committed
    return result
