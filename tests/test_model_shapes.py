"""Shape and optimizer checks for the transformer model."""

from __future__ import annotations

import pytest
import torch

from minigpt.config import GPTConfig, TrainConfig
from minigpt.model.gpt import GPT


@pytest.mark.parametrize(("batch", "seq"), [(1, 1), (3, 7), (2, 16)])
def test_gpt_output_shapes(batch: int, seq: int) -> None:
    model = GPT(GPTConfig(vocab_size=19, block_size=16, n_layer=2, n_head=4, n_embd=32))
    idx = torch.randint(0, 19, (batch, seq))
    logits, loss = model(idx, idx)
    assert logits.shape == (batch, seq, 19)
    assert loss is not None and loss.ndim == 0


def test_gpt_rejects_sequence_longer_than_block_size() -> None:
    model = GPT(GPTConfig(vocab_size=19, block_size=8, n_layer=1, n_head=2, n_embd=16))
    with pytest.raises(ValueError, match="exceeds block_size"):
        model(torch.zeros((1, 9), dtype=torch.long))


def test_weight_tying_and_optimizer_decay_groups() -> None:
    model = GPT(GPTConfig(vocab_size=19, block_size=8, n_layer=1, n_head=2, n_embd=16))
    assert model.lm_head.weight is model.token_embedding.weight
    optimizer = model.configure_optimizer(TrainConfig(weight_decay=0.2))
    assert [group["weight_decay"] for group in optimizer.param_groups] == [0.2, 0.0]
    total, non_embedding = model.count_parameters()
    assert 0 < non_embedding < total
