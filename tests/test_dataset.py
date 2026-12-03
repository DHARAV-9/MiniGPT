"""Unit tests for minigpt.dataset and data preparation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from minigpt.dataset import BatchSampler, get_batch
from scripts.prepare_data import prepare_data


def _write_synthetic_bins(
    data_dir: Path,
    train_len: int = 200,
    val_len: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    train_arr = np.arange(train_len, dtype=np.uint16)
    val_arr = np.arange(1000, 1000 + val_len, dtype=np.uint16)
    train_arr.tofile(data_dir / "train.bin")
    val_arr.tofile(data_dir / "val.bin")
    return train_arr, val_arr


def test_y_is_x_shifted_by_one_and_bounds(tmp_path: Path) -> None:
    train_arr, val_arr = _write_synthetic_bins(tmp_path, train_len=120, val_len=40)
    block_size = 16
    batch_size = 8

    sampler = BatchSampler(data_dir=tmp_path, block_size=block_size, seed=42)
    assert sampler.split_length("train") == 120
    assert sampler.split_length("val") == 40

    for split, expected_min, expected_max in [("train", 0, 119), ("val", 1000, 1039)]:
        for _ in range(25):
            x, y = sampler.get_batch(split=split, batch_size=batch_size, device="cpu")
            assert x.shape == (batch_size, block_size)
            assert y.shape == (batch_size, block_size)
            assert x.dtype == torch.int64
            assert y.dtype == torch.int64

            # Strictly sequential integers in our synthetic arrays verify shift-by-1 & bounds.
            assert torch.equal(y, x + 1)
            assert int(x.min()) >= expected_min
            assert int(y.max()) <= expected_max

    # Verify dataset matches underlying numpy arrays
    assert len(train_arr) == 120 and len(val_arr) == 40


def test_seeded_reproducibility(tmp_path: Path) -> None:
    _write_synthetic_bins(tmp_path, train_len=500, val_len=100)
    block_size = 32
    batch_size = 6

    s1 = BatchSampler(data_dir=tmp_path, block_size=block_size, seed=1337)
    s2 = BatchSampler(data_dir=tmp_path, block_size=block_size, seed=1337)
    s3 = BatchSampler(data_dir=tmp_path, block_size=block_size, seed=99)

    x1, y1 = s1.get_batch("train", batch_size=batch_size)
    x2, y2 = s2.get_batch("train", batch_size=batch_size)
    x3, y3 = s3.get_batch("train", batch_size=batch_size)

    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)
    assert not torch.equal(x1, x3)

    # Standalone get_batch function with torch.Generator
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    gx1, gy1 = get_batch("val", batch_size, block_size, data_dir=tmp_path, generator=g1)
    gx2, gy2 = get_batch("val", batch_size, block_size, data_dir=tmp_path, generator=g2)
    assert torch.equal(gx1, gx2)
    assert torch.equal(gy1, gy2)


def test_dataset_too_short_raises(tmp_path: Path) -> None:
    _write_synthetic_bins(tmp_path, train_len=16, val_len=16)
    sampler = BatchSampler(data_dir=tmp_path, block_size=16, seed=1)
    with pytest.raises(ValueError, match="strictly greater"):
        sampler.get_batch("train", batch_size=2)


def test_prepare_data_splits_first_and_handles_oov_val(tmp_path: Path) -> None:
    raw_file = tmp_path / "corpus.txt"
    # First 90 chars are only 'a' and 'b'; last 10 chars include 'Z' not in train!
    raw_file.write_text("ab" * 45 + "abZZabZZab", encoding="utf-8")
    out_dir = tmp_path / "processed"

    meta = prepare_data(
        input_path=raw_file,
        out_dir=out_dir,
        tokenizer_type="char",
        val_frac=0.1,
    )

    assert meta["vocab_size"] == 2
    assert meta["train_tokens"] == 90
    assert meta["val_tokens"] == 6  # 'Z' (4 occurrences) skipped gracefully
    assert meta["unknown_val_chars"] == {"Z": 4}

    assert (out_dir / "train.bin").is_file()
    assert (out_dir / "val.bin").is_file()
    assert (out_dir / "tokenizer.json").is_file()
    saved_meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert saved_meta["vocab_size"] == 2
