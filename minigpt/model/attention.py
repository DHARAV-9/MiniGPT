"""Causal multi-head self-attention."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from minigpt.config import GPTConfig


class CausalSelfAttention(nn.Module):
    """Attend to current and previous positions using multiple heads."""

    def __init__(self, config: GPTConfig, use_sdpa: bool = False) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.use_sdpa = use_sdpa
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
        batch_size, seq_len, channels = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        # q, k, v: [B, H, T, D]
        q = q.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_sdpa:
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
            scores = scores.masked_fill(~self.causal_mask[:, :, :seq_len, :seq_len], float("-inf"))
            weights = self.attn_dropout(F.softmax(scores, dim=-1))
            attended = weights @ v  # [B, H, T, D]

        # Merge heads back to [B, T, C].
        attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        return self.resid_dropout(self.proj(attended))
