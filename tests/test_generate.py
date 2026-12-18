"""Sampling and context-window behavior."""

from __future__ import annotations

import torch

from minigpt.config import GPTConfig
from minigpt.model.gpt import GPT


def test_greedy_generation_is_deterministic() -> None:
    model = GPT(GPTConfig(vocab_size=17, block_size=8, n_layer=1, n_head=2, n_embd=16, dropout=0.5))
    prompt = torch.tensor([[1, 2, 3]])
    first = model.generate(prompt, 5, temperature=0)
    second = model.generate(prompt, 5, temperature=0)
    assert torch.equal(first, second)
    assert model.training  # generation restores the caller's mode


def test_seeded_sampling_is_reproducible() -> None:
    model = GPT(GPTConfig(vocab_size=17, block_size=8, n_layer=1, n_head=2, n_embd=16)).eval()
    prompt = torch.tensor([[1, 2]])
    torch.manual_seed(91)
    first = model.generate(prompt, 6, temperature=0.8, top_k=5, top_p=0.9)
    torch.manual_seed(91)
    second = model.generate(prompt, 6, temperature=0.8, top_k=5, top_p=0.9)
    assert torch.equal(first, second)


def test_generation_crops_context_to_block_size() -> None:
    model = GPT(GPTConfig(vocab_size=17, block_size=4, n_layer=1, n_head=2, n_embd=16)).eval()
    seen_lengths: list[int] = []

    def record_input(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        seen_lengths.append(args[0].shape[1])

    handle = model.register_forward_pre_hook(record_input)
    try:
        result = model.generate(torch.tensor([[1, 2, 3, 4, 5, 6]]), 3, temperature=0)
    finally:
        handle.remove()
    assert result.shape == (1, 9)
    assert seen_lengths == [4, 4, 4]
