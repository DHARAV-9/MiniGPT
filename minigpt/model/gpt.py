"""GPT-style decoder-only transformer."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from minigpt.config import GPTConfig, TrainConfig
from minigpt.model.block import TransformerBlock
from minigpt.model.norm import RMSNorm


class GPT(nn.Module):
    """Decoder-only transformer for next-token prediction."""

    def __init__(self, config: GPTConfig, use_sdpa: bool | None = None) -> None:
        super().__init__()
        self.config = config
        use_sdpa = config.use_sdpa if use_sdpa is None else use_sdpa
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = (
            None if config.use_rope else nn.Embedding(config.block_size, config.n_embd)
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config, use_sdpa=use_sdpa) for _ in range(config.n_layer)]
        )
        self.final_norm = (
            RMSNorm(config.n_embd, config.norm_eps)
            if config.use_rmsnorm
            else nn.LayerNorm(config.n_embd, eps=config.norm_eps, bias=config.bias)
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)
        for name, parameter in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.fc_out.weight"):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initialize linear/embedding weights with a small normal distribution."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return logits: [B, T, V] and optional next-token cross-entropy loss."""
        if idx.ndim != 2:
            raise ValueError(f"idx must have shape [B, T], got {tuple(idx.shape)}")
        batch_size, seq_len = idx.shape
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block_size {self.config.block_size}."
            )
        x = self.token_embedding(idx)
        if self.position_embedding is not None:
            positions = torch.arange(seq_len, device=idx.device)
            x = x + self.position_embedding(positions)
        x = self.embedding_dropout(x)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))  # [B, T, V]
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def forward_with_cache(
        self,
        idx: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run tokens incrementally and return logits plus per-layer KV cache."""
        if idx.ndim != 2:
            raise ValueError(f"idx must have shape [B, T], got {tuple(idx.shape)}")
        batch_size, seq_len = idx.shape
        past_len = 0 if not past_key_values else past_key_values[0][0].size(-2)
        if past_len + seq_len > self.config.block_size:
            raise ValueError(
                f"Cached sequence length {past_len + seq_len} exceeds block_size "
                f"{self.config.block_size}."
            )
        x = self.token_embedding(idx)
        if self.position_embedding is not None:
            positions = torch.arange(past_len, past_len + seq_len, device=idx.device)
            x = x + self.position_embedding(positions)
        x = self.embedding_dropout(x)
        presents = []
        for index, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[index]
            x, present = block.forward_with_cache(x, past)
            presents.append(present)
        logits = self.lm_head(self.final_norm(x))
        return logits, presents

    def count_parameters(self) -> tuple[int, int]:
        """Return total and non-embedding parameter counts."""
        total = sum(parameter.numel() for parameter in self.parameters())
        embedding = self.token_embedding.weight.numel()
        if self.position_embedding is not None:
            embedding += self.position_embedding.weight.numel()
        return total, total - embedding

    def configure_optimizer(self, train_config: TrainConfig | None = None) -> torch.optim.Optimizer:
        """Build AdamW with weight decay on matrix and higher-rank parameters only."""
        train_config = train_config or TrainConfig()
        decay: list[torch.Tensor] = []
        no_decay: list[torch.Tensor] = []
        for parameter in self.parameters():
            if not parameter.requires_grad:
                continue
            (decay if parameter.ndim >= 2 else no_decay).append(parameter)
        groups = [
            {"params": decay, "weight_decay": train_config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            groups,
            lr=train_config.learning_rate,
            betas=(train_config.beta1, train_config.beta2),
        )

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressively sample tokens; input/output IDs have shape [B, T]."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        was_training = self.training
        self.eval()
        try:
            past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None
            for _ in range(max_new_tokens):
                context = idx[:, -self.config.block_size :]
                if use_cache:
                    cached_len = 0 if past_key_values is None else past_key_values[0][0].size(-2)
                    if past_key_values is None or cached_len >= self.config.block_size:
                        logits, past_key_values = self.forward_with_cache(context)
                    else:
                        logits, past_key_values = self.forward_with_cache(
                            idx[:, -1:], past_key_values
                        )
                else:
                    logits, _ = self(context)
                next_logits = logits[:, -1, :]
                if temperature == 0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    next_logits = next_logits / temperature
                    if 0 < top_k < next_logits.size(-1):
                        cutoff = torch.topk(next_logits, top_k, dim=-1).values[:, -1, None]
                        next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(
                            next_logits, descending=True, dim=-1
                        )
                        cumulative_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                        remove = cumulative_probs > top_p
                        remove[:, 1:] = remove[:, :-1].clone()
                        remove[:, 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                        filtered = torch.full_like(next_logits, float("-inf"))
                        next_logits = filtered.scatter(1, sorted_indices, sorted_logits)
                    next_token = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
                idx = torch.cat((idx, next_token), dim=1)
        finally:
            self.train(was_training)
        return idx
