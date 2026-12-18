"""Pre-normalized transformer block."""

from __future__ import annotations

import torch
from torch import nn

from minigpt.config import GPTConfig
from minigpt.model.attention import CausalSelfAttention
from minigpt.model.mlp import FeedForward
from minigpt.model.norm import RMSNorm


class TransformerBlock(nn.Module):
    """Causal attention and feed-forward layers with residual connections."""

    def __init__(self, config: GPTConfig, use_sdpa: bool = False) -> None:
        super().__init__()
        if config.use_rmsnorm:
            self.ln1 = RMSNorm(config.n_embd, config.norm_eps)
            self.ln2 = RMSNorm(config.n_embd, config.norm_eps)
        else:
            self.ln1 = nn.LayerNorm(config.n_embd, eps=config.norm_eps, bias=config.bias)
            self.ln2 = nn.LayerNorm(config.n_embd, eps=config.norm_eps, bias=config.bias)
        self.attn = CausalSelfAttention(config, use_sdpa=use_sdpa)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return block output x: [B, T, C]."""
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

    def forward_with_cache(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run block and return present attention keys/values."""
        attention, present = self.attn.forward_with_cache(self.ln1(x), past_key_value)
        x = x + attention
        return x + self.mlp(self.ln2(x)), present
