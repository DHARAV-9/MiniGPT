"""Hugging Face export compatibility test."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from minigpt.config import GPTConfig
from minigpt.model.gpt import GPT
from scripts.export_hf import export_checkpoint


def test_exported_gpt2_logits_match_minigpt(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    from transformers import GPT2LMHeadModel

    config = GPTConfig(
        vocab_size=17,
        block_size=8,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        use_sdpa=True,
    )
    model = GPT(config).eval()
    checkpoint = tmp_path / "tiny.pt"
    torch.save(
        {"config": {"model": config.__dict__}, "model_state_dict": model.state_dict()},
        checkpoint,
    )
    output = tmp_path / "exported"
    template = Path(__file__).resolve().parents[1] / "docs/HF_MODEL_CARD_TEMPLATE.md"
    export_checkpoint(checkpoint, output, template)
    exported = GPT2LMHeadModel.from_pretrained(output).eval()
    idx = torch.randint(config.vocab_size, (2, 6))
    with torch.no_grad():
        expected, _ = model(idx)
        actual = exported(idx).logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    assert "Vocabulary size: 17" in (output / "README.md").read_text(encoding="utf-8")
