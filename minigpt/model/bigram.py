"""A minimal bigram language model for baseline comparisons."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from minigpt.config import GPTConfig, TrainConfig
from minigpt.generation import generate as autoregressive_generate


class BigramLanguageModel(nn.Module):
    """Predict each next token from the current token alone."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return logits: [B, T, V] and optional cross-entropy loss."""
        logits = self.token_embedding_table(idx)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def count_parameters(self) -> tuple[int, int]:
        """Return total and non-embedding parameter counts (both equal for this baseline)."""
        total = sum(parameter.numel() for parameter in self.parameters())
        return total, total

    def configure_optimizer(self, train_config: TrainConfig | None = None) -> torch.optim.Optimizer:
        """Build an AdamW optimizer for the embedding table."""
        train_config = train_config or TrainConfig()
        return torch.optim.AdamW(
            self.parameters(),
            lr=train_config.learning_rate,
            betas=(train_config.beta1, train_config.beta2),
            weight_decay=train_config.weight_decay,
        )

    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """Generate from the latest context; input/output IDs have shape [B, T]."""
        return autoregressive_generate(
            self, idx, max_new_tokens, temperature, top_k, top_p, use_cache
        )
