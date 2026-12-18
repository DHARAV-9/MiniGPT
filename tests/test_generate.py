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


def test_generation_crops_context_to_block_size(monkeypatch) -> None:
    model = GPT(GPTConfig(vocab_size=17, block_size=4, n_layer=1, n_head=2, n_embd=16)).eval()
    seen_lengths: list[int] = []

    original = model.forward_with_cache

    def record_input(
        idx: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        seen_lengths.append(idx.shape[1])
        return original(idx, past_key_values)

    monkeypatch.setattr(model, "forward_with_cache", record_input)
    result = model.generate(torch.tensor([[1, 2, 3, 4, 5, 6]]), 3, temperature=0)
    assert result.shape == (1, 9)
    assert seen_lengths == [4, 4, 4]


def test_cached_and_uncached_greedy_generation_match() -> None:
    torch.manual_seed(5)
    model = GPT(
        GPTConfig(vocab_size=17, block_size=6, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    ).eval()
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    uncached = model.generate(prompt, 12, temperature=0, use_cache=False)
    cached = model.generate(prompt, 12, temperature=0, use_cache=True)
    assert torch.equal(cached, uncached)
