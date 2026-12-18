"""End-to-end checks for generation CLI checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import torch

from minigpt.config import GPTConfig
from minigpt.generate import main
from minigpt.model.gpt import GPT
from minigpt.tokenizer import CharTokenizer


def test_generation_cli_loads_checkpoint_and_skips_oov_prompt(
    tmp_path: Path, capsys, caplog
) -> None:
    config = GPTConfig(vocab_size=4, block_size=8, n_layer=1, n_head=2, n_embd=16, dropout=0.0)
    model = GPT(config)
    tokenizer = CharTokenizer.fit("abcd")
    tokenizer.save(tmp_path / "tokenizer.json")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"model": config.__dict__},
            "tokenizer_path": str(tmp_path / "tokenizer.json"),
        },
        tmp_path / "checkpoint.pt",
    )

    main(
        [
            "--checkpoint",
            str(tmp_path / "checkpoint.pt"),
            "--prompt",
            "a?",
            "--max_new_tokens",
            "2",
            "--temperature",
            "0",
        ]
    )
    captured = capsys.readouterr()
    assert "a" in captured.out
    assert "out-of-vocabulary" in caplog.text


def test_generation_cli_reads_prompt_file(tmp_path: Path, capsys) -> None:
    config = GPTConfig(vocab_size=4, block_size=8, n_layer=1, n_head=2, n_embd=16, dropout=0.0)
    tokenizer = CharTokenizer.fit("abcd")
    tokenizer.save(tmp_path / "tokenizer.json")
    torch.save(
        {
            "model_state_dict": GPT(config).state_dict(),
            "config": {"model": config.__dict__},
            "tokenizer_path": "tokenizer.json",
        },
        tmp_path / "checkpoint.pt",
    )
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("bc", encoding="utf-8")
    main(
        [
            "--checkpoint",
            str(tmp_path / "checkpoint.pt"),
            "--prompt-file",
            str(prompt_file),
            "--max_new_tokens",
            "0",
        ]
    )
    assert capsys.readouterr().out.strip() == "bc"
