"""Causality and shapes for optional RoPE and RMSNorm settings."""

from __future__ import annotations

import pytest
import torch

from minigpt.config import GPTConfig
from minigpt.model.gpt import GPT


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_rope_rmsnorm_shape_causality_and_cache(use_sdpa: bool) -> None:
    torch.manual_seed(12)
    config = GPTConfig(
        vocab_size=19,
        block_size=12,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        use_rope=True,
        use_rmsnorm=True,
        use_sdpa=use_sdpa,
    )
    model = GPT(config).eval()
    tokens = torch.randint(19, (2, 8))
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 19
    with torch.no_grad():
        logits, _ = model(tokens)
        changed_logits, _ = model(changed)
        cached = model.generate(tokens[:, :3], 5, temperature=0, use_cache=True)
        ordinary = model.generate(tokens[:, :3], 5, temperature=0, use_cache=False)
    assert logits.shape == (2, 8, 19)
    torch.testing.assert_close(logits[:, :-1], changed_logits[:, :-1], atol=1e-6, rtol=0)
    assert torch.equal(cached, ordinary)
