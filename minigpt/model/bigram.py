"""A minimal bigram language model for baseline comparisons."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from minigpt.config import GPTConfig, TrainConfig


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

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """Generate from the latest token; input/output IDs have shape [B, T]."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -1:])
            next_logits = logits[:, -1, :]
            if temperature == 0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if 0 < top_k < next_logits.size(-1):
                    cutoff = torch.topk(next_logits, top_k, dim=-1).values[:, -1, None]
                    next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
                    cumulative = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    remove = cumulative > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits.masked_fill_(remove, float("-inf"))
                    next_logits = torch.full_like(next_logits, float("-inf")).scatter(
                        1, sorted_indices, sorted_logits
                    )
                next_token = torch.multinomial(F.softmax(next_logits, dim=-1), 1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
