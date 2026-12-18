"""Ensure a tiny GPT can memorize one small batch."""

from __future__ import annotations

import torch

from minigpt.config import GPTConfig, TrainConfig
from minigpt.model.gpt import GPT


def test_tiny_gpt_overfits_one_batch() -> None:
    torch.manual_seed(2)
    config = GPTConfig(vocab_size=8, block_size=8, n_layer=1, n_head=2, n_embd=16, dropout=0.0)
    model = GPT(config)
    optimizer = model.configure_optimizer(TrainConfig(learning_rate=0.03, weight_decay=0.0))
    x = torch.tensor([[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]])
    y = torch.tensor([[1, 2, 3, 4, 5, 6], [3, 4, 5, 6, 7, 0]])
    for _ in range(250):
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05
