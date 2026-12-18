"""Causality checks for GPT logits."""

from __future__ import annotations

import torch

from minigpt.config import GPTConfig
from minigpt.model.gpt import GPT


def test_future_token_does_not_change_earlier_logits() -> None:
    torch.manual_seed(4)
    model = GPT(
        GPTConfig(vocab_size=23, block_size=12, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    ).eval()
    tokens = torch.randint(0, 23, (2, 8))
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 23
    with torch.no_grad():
        original_logits, _ = model(tokens)
        changed_logits, _ = model(changed)
    torch.testing.assert_close(original_logits[:, :-1], changed_logits[:, :-1], atol=1e-6, rtol=0)
