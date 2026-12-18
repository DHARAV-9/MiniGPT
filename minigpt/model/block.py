"""Pre-normalized transformer block."""

from __future__ import annotations

import torch
from torch import nn

from minigpt.config import GPTConfig
from minigpt.model.attention import CausalSelfAttention
from minigpt.model.mlp import FeedForward


class TransformerBlock(nn.Module):
    """Causal attention and feed-forward layers with residual connections."""

    def __init__(self, config: GPTConfig, use_sdpa: bool = False) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config, use_sdpa=use_sdpa)
        self.ln2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return block output x: [B, T, C]."""
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))
