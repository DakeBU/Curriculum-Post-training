import torch
from torch import nn
from torch.distributions import Categorical


class ParityTransformer(nn.Module):
    """
    A minimal transformer-like policy specialized for the parity task.

    Behavior mirrors the paper's Equation (6): at every layer we first sample a
    positional index from {1, ..., d, EOS}, using positional embeddings only.
    If EOS is sampled we stop. Otherwise we pass the selected token through an
    FFN that acts as the XOR update from Equation (8), mixing the selected bit
    feature with the running parity feature to produce the next state.
    """

    def __init__(self, length: int, embed_dim: int | None = None, beta: float = 1.0):
        super().__init__()
        self.length = length
        self.embed_dim = (length + 1) if embed_dim is None else embed_dim
        self.beta = float(beta)

        # Fixed positional encodings for x_{1:d} and EOS (index d).
        # One-hot positional vectors make q^T W p_j act like a per-parent logit table, mirroring
        # Eq. (76)-(78) where W(p_{i_{m-1}}) defines logits over candidate children.
        positional = torch.zeros(length + 1, self.embed_dim)
        eye_dim = min(length + 1, self.embed_dim)
        positional[:, :eye_dim] = torch.eye(length + 1)[:, :eye_dim]
        self.register_buffer("positional", positional)

        # Fixed feature embeddings μ^0, μ^1, μ^EOS following Eq. (8) parity FFN mapping.
        self.register_buffer("feature_table", torch.randn(3, self.embed_dim) * 0.1)
        # Bilinear attention weight; initialized near zero so logits are ~0 over legal set,
        # giving uniform sampling as in Eq. (76)-(78) at the start of training.
        self.attn_W = nn.Parameter(torch.zeros(self.embed_dim, self.embed_dim))

    @staticmethod
    def xor_bit(parity_bit: torch.Tensor, selected_bits: torch.Tensor) -> torch.Tensor:
        """
        Deterministic XOR update in {0,1}, corresponding to FFN_l(μ^a, μ^b) = μ^{a⊕b}
        from Eq. (8) in the paper and the shown table: FFN_l(μ^0, μ^0/1)=μ^0,
        FFN_l(μ^1, μ^0/1)=μ^1, FFN_l(μ^{0/1}, μ^EOS)=μ^{0/1}.
        parity_bit, selected_bits: shape [B], values in {0, 1}

        Implemented as: new = parity_bit XOR selected_bits. The expression
        parity_bit * (1 - selected_bits) + (1 - parity_bit) * selected_bits
        selects parity_bit when selected_bits=0 and flips it when selected_bits=1.
        """
        return parity_bit * (1 - selected_bits) + (1 - parity_bit) * selected_bits

    def _feature_embed(self, parity_bit: torch.Tensor) -> torch.Tensor:
        """Returns μ^0 or μ^1 embedding for the current parity bit."""
        indices = parity_bit.long().clamp(0, 1)
        return self.feature_table[indices]

    def _bit_embed(self, bits: torch.Tensor) -> torch.Tensor:
        """Embeds token bits (0/1) or EOS sentinel (2)."""
        idx = bits.long().clamp(0, 2)
        return self.feature_table[idx]

    def _attention_logits(
        self,
        query: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes bilinear logits q^T W p_j (Eq. 76-78).

        Illegal indices are masked to -inf so sampling never emits them. This matches the paper's
        hard legality masking and avoids "illegal action" failures under large learning rates.
        query: [B, D], legal_mask: [B, length+1] with True for legal.
        """
        raw = torch.einsum("bd,de,ne->bn", query, self.attn_W, self.positional) * self.beta
        return raw.masked_fill(~legal_mask, torch.finfo(raw.dtype).min)

    def forward(
        self,
        bits: torch.Tensor,
        max_steps: int | None = None,
        greedy_eval: bool = False,
        available_positions: torch.Tensor | None = None,
        track_attn: bool = False,
        forced_prefix: list[int] | None = None,
        eos_allowed_from_step: int | None = None,
        force_eos_at_last_step: bool = False,
    ):
        """
        bits: [B, length] tensor with values {0,1}
        max_steps: optional cap on the number of sampled positions.
        greedy_eval: when True, actions are argmax without sampling.
        available_positions: optional global mask (length+1,) marking which positions are legal overall.
        track_attn: when True, returns per-step attention logits for visualization.
        forced_prefix: if provided, the first len(forced_prefix) actions are clamped to this prefix
            (Algorithm 3 hint-conditioning).
        eos_allowed_from_step: if set, EOS (index d) is illegal for steps t < eos_allowed_from_step.
            This matches the paper's fixed decoding length setting where EOS is only legal at the final step.
        """
        device = bits.device
        batch_size, seq_len = bits.shape
        assert seq_len == self.length, f"Expected sequence length {self.length}, got {seq_len}"
        step_cap = max_steps or (self.length + 1)
        if eos_allowed_from_step is None:
            eos_allowed_from_step = 0

        parity_bit = torch.zeros(batch_size, device=device)  # running parity in {0,1}
        prev_index = torch.full((batch_size,), -1, device=device, dtype=torch.long)
        alive = torch.ones(batch_size, device=device, dtype=torch.bool)
        if available_positions is not None:
            allowed = available_positions.to(device=device, dtype=torch.bool).unsqueeze(0).expand(batch_size, -1)
        else:
            allowed = torch.ones(batch_size, self.length + 1, device=device, dtype=torch.bool)

        actions, logprobs, entropies, attn_logits = [], [], [], []
        forced_prefix = forced_prefix or []

        for t in range(step_cap):
            if not alive.any():
                break
            alive_idx = torch.nonzero(alive, as_tuple=False).squeeze(1)

            # Legal positions follow i_t < i_{t+1} ≤ d+1 (monotone), matching Eq. (7) legality.
            idx_grid = torch.arange(self.length + 1, device=device).unsqueeze(0).expand(alive_idx.numel(), -1)
            prev_alive = prev_index[alive_idx]
            monotone_mask = idx_grid > prev_alive.unsqueeze(-1)
            legal_mask = monotone_mask & allowed[alive_idx]
            if t < eos_allowed_from_step:
                legal_mask = legal_mask.clone()
                legal_mask[:, self.length] = False
            if not legal_mask.any(dim=1).all():
                raise RuntimeError("No legal actions available; check k*/EOS constraints and forced prefix validity.")

            parent_index = torch.where(prev_alive < 0, torch.full_like(prev_alive, self.length), prev_alive)
            query = self.positional[parent_index]
            logits_alive = self._attention_logits(query, legal_mask)
            dist = Categorical(logits=logits_alive)

            sampled_actions = torch.full((batch_size,), -1, device=device, dtype=torch.long)
            if t < len(forced_prefix):
                sampled_actions_alive = torch.full((alive_idx.numel(),), forced_prefix[t], device=device, dtype=torch.long)
            elif greedy_eval:
                sampled_actions_alive = logits_alive.argmax(dim=1)
            else:
                sampled_actions_alive = dist.sample()
            if force_eos_at_last_step and t == step_cap - 1:
                sampled_actions_alive = torch.full((alive_idx.numel(),), self.length, device=device, dtype=torch.long)
            sampled_actions[alive_idx] = sampled_actions_alive

            if greedy_eval:
                logprob = None
                entropy = None
            else:
                logprob = torch.zeros(batch_size, device=device, dtype=logits_alive.dtype)
                entropy = torch.zeros(batch_size, device=device, dtype=logits_alive.dtype)
                logprob[alive_idx] = dist.log_prob(sampled_actions_alive)
                entropy[alive_idx] = dist.entropy()

            is_eos_alive = sampled_actions_alive == self.length
            update_mask = ~is_eos_alive
            if update_mask.any():
                selected_bits = bits[alive_idx].gather(
                    1, sampled_actions_alive.clamp(max=self.length - 1).unsqueeze(-1)
                ).squeeze(-1)
                updated_bits = self.xor_bit(parity_bit[alive_idx][update_mask], selected_bits[update_mask])
                parity_bit = parity_bit.clone()
                parity_bit[alive_idx[update_mask]] = updated_bits
            # EOS leaves the running parity feature unchanged, consistent with FFN_l(μ^{0/1}, μ^EOS)=μ^{0/1}.

            prev_index = prev_index.clone()
            prev_index[alive_idx] = sampled_actions_alive
            alive = alive.clone()
            alive[alive_idx] = ~is_eos_alive
            actions.append(sampled_actions)
            if not greedy_eval:
                logprobs.append(logprob)
                entropies.append(entropy)
            if track_attn:
                # Store logits with -inf for inactive samples for easier plotting.
                full_logits = torch.full((batch_size, self.length + 1), torch.finfo(logits_alive.dtype).min, device=device)
                full_logits[alive_idx] = logits_alive.detach()
                attn_logits.append(full_logits)

        extra = {
            "actions": actions,
            "logprobs": logprobs,
            "entropies": entropies,
            "final_parity_bit": parity_bit,
            "attn_logits": attn_logits,
        }
        # The paper's oracle checks the feature identity (μ^0 vs μ^1) rather than a learned readout.
        # We return a dummy logit for compatibility; downstream code should prefer final_parity_bit.
        logits = parity_bit.clone()
        return logits, extra

    @torch.no_grad()
    def greedy_accuracy(self, bits: torch.Tensor, targets: torch.Tensor, max_steps: int | None = None) -> float:
        _, extra = self.forward(bits, max_steps=max_steps, greedy_eval=True)
        preds = extra["final_parity_bit"]
        correct = (preds == targets).float().mean().item()
        return correct
