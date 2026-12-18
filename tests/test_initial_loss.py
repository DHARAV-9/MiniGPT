"""Initialization loss sanity check."""

from __future__ import annotations

import math

import torch

from minigpt.config import GPTConfig
from minigpt.model.gpt import GPT


def test_initial_loss_is_near_log_vocab_size() -> None:
    torch.manual_seed(0)
    vocab_size = 31
    model = GPT(
        GPTConfig(vocab_size=vocab_size, block_size=16, n_layer=2, n_head=4, n_embd=32)
    ).eval()
    idx = torch.randint(vocab_size, (4, 12))
    targets = torch.randint(vocab_size, (4, 12))
    _, loss = model(idx, targets)
    assert loss is not None
    assert abs(loss.item() - math.log(vocab_size)) < 0.15
