"""Causal multi-head self-attention."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from minigpt.config import GPTConfig
from minigpt.rotary import apply_rope


class CausalSelfAttention(nn.Module):
    """Attend to current and previous positions using multiple heads."""

    def __init__(self, config: GPTConfig, use_sdpa: bool = False) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.use_sdpa = use_sdpa
        self.use_rope = config.use_rope
        self.rope_base = config.rope_base
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        causal_mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer(
            "causal_mask", causal_mask.view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return attended states; x/output: [B, T, C], attention: [B, H, T, T]."""
        output, _ = self.forward_with_cache(x)
        return output

    def forward_with_cache(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Attend and return present key/value tensors for incremental decoding."""
        batch_size, seq_len, channels = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        # q, k, v: [B, H, T, D]
        q = q.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_len = past_k.size(-2)
        if self.use_rope:
            q, k = apply_rope(q, k, past_len, self.rope_base)
        if past_key_value is not None:
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)
        present = (k, v)

        if self.use_sdpa:
            if past_len:
                q_positions = torch.arange(seq_len, device=x.device) + past_len
                k_positions = torch.arange(past_len + seq_len, device=x.device)
                mask = k_positions[None, :] <= q_positions[:, None]
                attended = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=mask[None, None, :, :],
                    dropout_p=self.attn_dropout.p if self.training else 0.0,
                )
            else:
                attended = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    dropout_p=self.attn_dropout.p if self.training else 0.0,
                    is_causal=True,
                )
        else:
            # scores/weights: [B, H, T, T]
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if past_len:
                q_positions = torch.arange(seq_len, device=x.device) + past_len
                k_positions = torch.arange(past_len + seq_len, device=x.device)
                mask = k_positions[None, :] <= q_positions[:, None]
                mask = mask[None, None, :, :]
            else:
                mask = self.causal_mask[:, :, :seq_len, :seq_len]
            scores = scores.masked_fill(~mask, float("-inf"))
            weights = self.attn_dropout(F.softmax(scores, dim=-1))
            attended = weights @ v  # [B, H, T, D]

        # Merge heads back to [B, T, C].
        attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        return self.resid_dropout(self.proj(attended)), present
