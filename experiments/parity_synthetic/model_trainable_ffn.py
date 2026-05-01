import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical


class TrainableFFNParityTransformer(nn.Module):
    """
    Parity policy with trainable attention block and trainable FFN W1/W2.

    This follows the paper's general Eq. (6) more closely than the fixed-FFN
    baseline: the action distribution depends on the full generated state
    E[z_l] = [mu^z_l, p_{i_l}], so policy gradients can flow into the FFN.
    """

    def __init__(self, length: int, beta: float = 1.0):
        super().__init__()
        self.length = int(length)
        self.beta = float(beta)
        self.pos_dim = self.length + 1
        self.feature_dim = 3
        self.state_dim = self.feature_dim + self.pos_dim

        positional = torch.eye(self.pos_dim, dtype=torch.float32)
        self.register_buffer("positional", positional)

        feature_table = torch.eye(self.feature_dim, dtype=torch.float32)
        self.register_buffer("feature_table", feature_table)

        # Trainable positional block in the attention-score bilinear form.
        self.attn_W = nn.Parameter(torch.zeros(self.pos_dim, self.pos_dim))

        init_W1 = torch.tensor(
            [
                [0.5, 0.5, 0.5],
                [0.0, 1.0, 0.0],
                [-0.5, 0.5, -0.5],
            ],
            dtype=torch.float32,
        )
        init_W2 = torch.tensor(
            [
                [1.0, -1.0, 2.0],
                [0.0, 1.0, -2.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        self.ffn_W1 = nn.Parameter(init_W1.clone())
        self.ffn_W2 = nn.Parameter(init_W2.clone())

    def _token_feature(self, token_idx: torch.Tensor) -> torch.Tensor:
        return self.feature_table[token_idx.long().clamp(0, 2)]

    def _compose_state(self, feature: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        return torch.cat([feature, self.positional[pos_idx]], dim=-1)

    def _build_input_states(self, bits: torch.Tensor) -> torch.Tensor:
        bit_features = self._token_feature(bits.long())
        pos = self.positional[: self.length].unsqueeze(0).expand(bits.shape[0], -1, -1)
        return torch.cat([bit_features, pos], dim=-1)

    def _ffn_update(self, parity_feature: torch.Tensor, token_idx: torch.Tensor) -> torch.Tensor:
        token_feature = self._token_feature(token_idx)
        ffn_in = parity_feature + token_feature
        hidden = F.relu(ffn_in @ self.ffn_W1.T)
        next_feature = hidden @ self.ffn_W2.T
        return next_feature

    def _feature_to_bit(self, parity_feature: torch.Tensor) -> torch.Tensor:
        return parity_feature[:, :2].argmax(dim=1).float()

    def _next_position_logits(
        self,
        query_state: torch.Tensor,
        memory_states: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        query_feature = query_state[:, : self.feature_dim]
        query_pos = query_state[:, self.feature_dim :]
        memory_feature = memory_states[:, :, : self.feature_dim]
        memory_pos = memory_states[:, :, self.feature_dim :]

        # Eq. (6): attention score depends on full states E[z_j], E[z_{l-1}].
        score_feature = torch.einsum("bmd,bd->bm", memory_feature, query_feature)
        score_pos = torch.einsum("bmd,de,be->bm", memory_pos, self.attn_W, query_pos)
        attn_scores = score_feature + score_pos
        attn_weights = torch.softmax(attn_scores, dim=1)

        # V projects to the positional block, yielding \hat p_l.
        p_hat = torch.einsum("bm,bmd->bd", attn_weights, memory_pos)
        logits = torch.einsum("bd,nd->bn", p_hat, self.positional) / max(self.beta, 1e-8)
        logits = logits.masked_fill(~legal_mask, torch.finfo(logits.dtype).min)
        return logits, attn_scores, attn_weights, p_hat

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
        device = bits.device
        batch_size, seq_len = bits.shape
        assert seq_len == self.length, f"Expected sequence length {self.length}, got {seq_len}"
        step_cap = max_steps or (self.length + 1)
        if eos_allowed_from_step is None:
            eos_allowed_from_step = 0

        if available_positions is not None:
            allowed = available_positions.to(device=device, dtype=torch.bool).unsqueeze(0).expand(batch_size, -1)
        else:
            allowed = torch.ones(batch_size, self.length + 1, device=device, dtype=torch.bool)

        input_states = self._build_input_states(bits).to(device=device)
        eos_pos_idx = torch.full((batch_size,), self.length, device=device, dtype=torch.long)
        eos_memory_state = self._compose_state(
            self.feature_table[2].to(device=device).unsqueeze(0).expand(batch_size, -1),
            eos_pos_idx,
        )

        parity_feature = self.feature_table[0].to(device=device).unsqueeze(0).expand(batch_size, -1).clone()
        current_state = self._compose_state(parity_feature, eos_pos_idx)

        prev_index = torch.full((batch_size,), -1, device=device, dtype=torch.long)
        alive = torch.ones(batch_size, device=device, dtype=torch.bool)
        generated_history = []
        actions, logprobs, entropies, attn_logits = [], [], [], []
        forced_prefix = forced_prefix or []

        for t in range(step_cap):
            if not alive.any():
                break
            alive_idx = torch.nonzero(alive, as_tuple=False).squeeze(1)

            idx_grid = torch.arange(self.length + 1, device=device).unsqueeze(0).expand(alive_idx.numel(), -1)
            prev_alive = prev_index[alive_idx]
            monotone_mask = idx_grid > prev_alive.unsqueeze(-1)
            legal_mask = monotone_mask & allowed[alive_idx]
            if t < eos_allowed_from_step:
                legal_mask = legal_mask.clone()
                legal_mask[:, self.length] = False
            if not legal_mask.any(dim=1).all():
                raise RuntimeError("No legal actions available; check k*/EOS constraints and forced prefix validity.")

            memory_parts = [input_states[alive_idx], eos_memory_state[alive_idx].unsqueeze(1)]
            if t > 1:
                memory_parts.extend(hist[alive_idx].unsqueeze(1) for hist in generated_history[: t - 1])
            memory_states = torch.cat(memory_parts, dim=1)
            query_state = current_state[alive_idx]
            logits_alive, _scores_alive, _weights_alive, _p_hat_alive = self._next_position_logits(
                query_state,
                memory_states,
                legal_mask,
            )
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

            token_idx_alive = torch.where(
                sampled_actions_alive == self.length,
                torch.full_like(sampled_actions_alive, 2),
                bits[alive_idx].gather(1, sampled_actions_alive.clamp(max=self.length - 1).unsqueeze(-1)).squeeze(-1).long(),
            )
            updated_feature = self._ffn_update(parity_feature[alive_idx], token_idx_alive)
            parity_feature = parity_feature.clone()
            parity_feature[alive_idx] = updated_feature
            current_state = current_state.clone()
            current_state[alive_idx] = self._compose_state(updated_feature, sampled_actions_alive)
            generated_history.append(current_state.clone())

            is_eos_alive = sampled_actions_alive == self.length
            prev_index = prev_index.clone()
            prev_index[alive_idx] = sampled_actions_alive
            alive = alive.clone()
            alive[alive_idx] = ~is_eos_alive

            actions.append(sampled_actions)
            if not greedy_eval:
                logprobs.append(logprob)
                entropies.append(entropy)
            if track_attn:
                full_logits = torch.full((batch_size, self.length + 1), torch.finfo(logits_alive.dtype).min, device=device)
                full_logits[alive_idx] = logits_alive.detach()
                attn_logits.append(full_logits)

        final_parity_bit = self._feature_to_bit(parity_feature)
        extra = {
            "actions": actions,
            "logprobs": logprobs,
            "entropies": entropies,
            "final_parity_bit": final_parity_bit,
            "final_parity_feature": parity_feature,
            "attn_logits": attn_logits,
        }
        logits = parity_feature[:, :2]
        return logits, extra
