"""Tiny end-to-end training, checkpoint resume, and evaluation test."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from minigpt.config import Config, DataConfig, GPTConfig, SampleConfig, TrainConfig
from minigpt.evaluate import evaluate
from minigpt.tokenizer import CharTokenizer
from minigpt.train import _autocast_dtype, train


def test_autocast_prefers_bfloat16_and_falls_back_to_float16(monkeypatch) -> None:
    assert _autocast_dtype("bfloat16", torch.device("cpu")) == torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert _autocast_dtype("bfloat16", torch.device("cuda")) == torch.float16


def test_train_checkpoint_resume_and_evaluate(tmp_path: Path, monkeypatch) -> None:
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

    split_dir = tmp_path / "split"
    split_dir.mkdir()
    monkeypatch.chdir(split_dir)
    full_config = replace(config, train=replace(config.train, max_steps=3))
    last = train(full_config, device="cpu", stop_after=2)
    payload = torch.load(last, map_location="cpu", weights_only=False)
    assert payload["step"] == 2
    resumed_config = full_config
    train(resumed_config, resume=last, device="cpu")
    resumed = torch.load(last, map_location="cpu", weights_only=False)
    assert resumed["step"] == 3
    result = evaluate(last, eval_iters=2, device="cpu")
    assert result["loss"] > 0
    assert result["perplexity"] > 1

    straight_dir = tmp_path / "straight"
    straight_dir.mkdir()
    monkeypatch.chdir(straight_dir)
    straight_path = train(resumed_config, device="cpu")
    straight = torch.load(straight_path, map_location="cpu", weights_only=False)
    for key, tensor in straight["model_state_dict"].items():
        torch.testing.assert_close(tensor, resumed["model_state_dict"][key], atol=1e-6, rtol=0)
