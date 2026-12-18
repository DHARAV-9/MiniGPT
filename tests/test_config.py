"""Unit tests for minigpt.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from minigpt.config import (
    Config,
    DataConfig,
    GPTConfig,
    SampleConfig,
    TrainConfig,
    load_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_default_config_is_valid() -> None:
    cfg = Config()
    assert cfg.model.n_embd % cfg.model.n_head == 0
    assert cfg.model.block_size == 256
    assert cfg.train.batch_size == 64
    assert cfg.data.tokenizer == "char"
    assert cfg.sample.temperature == 0.8
    assert cfg.model.use_sdpa is True


@pytest.mark.parametrize(
    ("name", "n_layer", "n_head", "n_embd", "block_size"),
    [
        ("tiny.yaml", 4, 4, 128, 128),
        ("small.yaml", 6, 6, 384, 256),
        ("medium.yaml", 12, 12, 768, 512),
        ("tiny_bpe.yaml", 4, 4, 128, 128),
    ],
)
def test_load_preset_yaml_configs(
    name: str,
    n_layer: int,
    n_head: int,
    n_embd: int,
    block_size: int,
) -> None:
    cfg = load_config(REPO_ROOT / "configs" / name)
    assert cfg.model.n_layer == n_layer
    assert cfg.model.n_head == n_head
    assert cfg.model.n_embd == n_embd
    assert cfg.model.block_size == block_size
    assert cfg.model.n_embd % cfg.model.n_head == 0
    if name == "tiny_bpe.yaml":
        assert cfg.data.tokenizer == "bpe"
        assert cfg.data.bpe_vocab_size == 4096


def test_gpt_config_divisibility_validation() -> None:
    with pytest.raises(ValueError, match="divisible"):
        GPTConfig(n_embd=100, n_head=6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vocab_size": 0},
        {"block_size": 0},
        {"block_size": -4},
        {"n_layer": 0},
        {"n_head": 0},
        {"n_embd": 0},
        {"dropout": 1.0},
        {"dropout": -0.1},
    ],
)
def test_gpt_config_invalid_bounds(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        GPTConfig(**kwargs)  # type: ignore[arg-type]


def test_train_data_sample_validation() -> None:
    with pytest.raises(ValueError, match="dtype"):
        TrainConfig(dtype="int8")
    with pytest.raises(ValueError, match="min_lr"):
        TrainConfig(learning_rate=1e-4, min_lr=1e-3)
    with pytest.raises(ValueError, match="tokenizer"):
        DataConfig(tokenizer="sentencepiece")
    with pytest.raises(ValueError, match="top_p"):
        SampleConfig(top_p=1.5)
    with pytest.raises(ValueError, match="temperature"):
        SampleConfig(temperature=-0.2)
    with pytest.raises(ValueError, match="bpe_vocab_size"):
        DataConfig(bpe_vocab_size=2048)


def test_yaml_unknown_key_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("model:\n  unknown_param: 42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(bad_yaml)


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")
