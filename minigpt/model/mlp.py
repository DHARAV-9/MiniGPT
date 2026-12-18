"""Transformer feed-forward network."""

from __future__ import annotations

import torch
from torch import nn

from minigpt.config import GPTConfig


class FeedForward(nn.Module):
    """Apply a four-times-expanded GELU MLP to each token independently."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc_in = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.activation = nn.GELU()
        self.fc_out = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform x: [B, T, C] through the position-wise MLP."""
        return self.dropout(self.fc_out(self.activation(self.fc_in(x))))
