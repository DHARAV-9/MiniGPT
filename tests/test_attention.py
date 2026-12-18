"""Manual attention equivalence with PyTorch SDPA."""

from __future__ import annotations

import torch

from minigpt.config import GPTConfig
from minigpt.model.attention import CausalSelfAttention


def test_manual_attention_matches_sdpa() -> None:
    torch.manual_seed(17)
    config = GPTConfig(vocab_size=13, block_size=10, n_layer=1, n_head=4, n_embd=32, dropout=0.0)
    manual = CausalSelfAttention(config, use_sdpa=False).eval()
    sdpa = CausalSelfAttention(config, use_sdpa=True).eval()
    sdpa.load_state_dict(manual.state_dict())
    x = torch.randn(2, 7, 32)
    torch.testing.assert_close(manual(x), sdpa(x), atol=1e-6, rtol=1e-5)
