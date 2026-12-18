"""Tiny end-to-end training, checkpoint resume, and evaluation test."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from minigpt.config import Config, DataConfig, GPTConfig, SampleConfig, TrainConfig
from minigpt.evaluate import evaluate
from minigpt.tokenizer import CharTokenizer
from minigpt.train import train


def test_train_checkpoint_resume_and_evaluate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    text = "abcd" * 300
    tokenizer = CharTokenizer.fit(text)
    ids = tokenizer.encode(text)
    torch.tensor(ids, dtype=torch.int16).numpy().astype("uint16").tofile(data_dir / "train.bin")
    torch.tensor(ids, dtype=torch.int16).numpy().astype("uint16").tofile(data_dir / "val.bin")
    tokenizer.save(data_dir / "tokenizer.json")
    (data_dir / "meta.json").write_text(
        json.dumps(
            {
                "train_tokens": len(ids),
                "val_tokens": len(ids),
                "train_chars": len(text),
                "val_chars": len(text),
            }
        ),
        encoding="utf-8",
    )
    config = Config(
        model=GPTConfig(
            vocab_size=4,
            block_size=8,
            n_layer=1,
            n_head=2,
            n_embd=16,
            dropout=0.0,
        ),
        train=TrainConfig(
            batch_size=2,
            max_steps=2,
            warmup_steps=1,
            eval_interval=1,
            eval_iters=1,
            dtype="float32",
            learning_rate=0.001,
            min_lr=0.0001,
        ),
        data=DataConfig(path=str(data_dir)),
        sample=SampleConfig(max_new_tokens=4, temperature=0.0, top_k=0),
    )

    last = train(config, device="cpu")
    payload = torch.load(last, map_location="cpu", weights_only=False)
    assert payload["step"] == 2
    resumed_config = replace(config, train=replace(config.train, max_steps=3))
    train(resumed_config, resume=last, device="cpu")
    resumed = torch.load(last, map_location="cpu", weights_only=False)
    assert resumed["step"] == 3
    result = evaluate(last, eval_iters=2, device="cpu")
    assert result["loss"] > 0
    assert result["perplexity"] > 1
