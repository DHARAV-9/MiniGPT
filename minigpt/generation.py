"""Shared autoregressive sampling and cache-aware generation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _sample_next(
    logits: torch.Tensor, temperature: float, top_k: int, top_p: float
) -> torch.Tensor:
    """Sample next IDs from logits: [B, V]."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if 0 < top_k < logits.size(-1):
        cutoff = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_ids = torch.sort(logits, descending=True, dim=-1)
        remove = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1) > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits.masked_fill_(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_ids, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


@torch.no_grad()
def generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    use_cache: bool = True,
) -> torch.Tensor:
    """Generate token IDs from a model; input/output tensors are [B, T]."""
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")

    block_size = model.config.block_size  # type: ignore[attr-defined]
    cache_forward = getattr(model, "forward_with_cache", None)
    use_cache = use_cache and callable(cache_forward)
    was_training = model.training
    model.eval()
    cache = None
    try:
        for _ in range(max_new_tokens):
            context = idx[:, -block_size:]
            if use_cache:
                cached_len = 0 if cache is None else cache[0][0].size(-2)
                if cache is None or cached_len >= block_size:
                    logits, cache = cache_forward(context)
                else:
                    logits, cache = cache_forward(idx[:, -1:], cache)
            else:
                logits, _ = model(context)
            idx = torch.cat((idx, _sample_next(logits[:, -1, :], temperature, top_k, top_p)), dim=1)
    finally:
        model.train(was_training)
    return idx
