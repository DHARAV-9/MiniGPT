"""Unit tests for minigpt.tokenizer."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from minigpt.tokenizer import BPETokenizer, CharTokenizer, load_tokenizer


def test_char_tokenizer_round_trip() -> None:
    corpus = "Hello, MiniGPT!\n12345"
    tok = CharTokenizer.fit(corpus)
    assert tok.vocab_size == len(set(corpus))

    sample = "Hello!\n54321"
    ids = tok.encode(sample)
    assert len(ids) == len(sample)
    assert tok.decode(ids) == sample


def test_char_tokenizer_save_load_equality(tmp_path: Path) -> None:
    corpus = "To be, or not to be: that is the question."
    tok = CharTokenizer.fit(corpus)
    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)

    loaded = CharTokenizer.load(save_path)
    dispatched = load_tokenizer(save_path)

    assert loaded.vocab_size == tok.vocab_size
    assert loaded.chars == tok.chars
    assert dispatched.vocab_size == tok.vocab_size

    text = "To be: the question."
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == text
    assert dispatched.encode(text) == tok.encode(text)


def test_char_tokenizer_unknown_chars_skipped_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tok = CharTokenizer.fit("abc ")
    with caplog.at_level(logging.WARNING, logger="minigpt.tokenizer"):
        ids = tok.encode("abXYZ c!")

    assert tok.decode(ids) == "ab c"
    assert tok.find_unknown_chars("abXYZ c!") == {"X": 1, "Y": 1, "Z": 1, "!": 1}
    assert "unknown character" in caplog.text.lower()


def test_char_tokenizer_unknown_chars_with_unk_token() -> None:
    tok = CharTokenizer.fit("abc", unk_token="<unk>")
    assert tok.vocab_size == 4
    ids = tok.encode("axby")
    assert tok.decode(ids) == "a<unk>b<unk>"


def test_char_tokenizer_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        CharTokenizer.fit("")

    tok = CharTokenizer.fit("abc")
    with pytest.raises(ValueError, match="out of range"):
        tok.decode([0, 999])


def test_bpe_tokenizer_round_trip_save_load(tmp_path: Path) -> None:
    pytest.importorskip("tokenizers")
    corpus = "Romeo and Juliet speak, and then they leave.\n" * 100
    tok = BPETokenizer.fit(corpus, vocab_size=4096)
    sample = "Romeo, then Juliet! café.\n"
    assert tok.decode(tok.encode(sample)) == sample
    path = tmp_path / "bpe.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    dispatched = load_tokenizer(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(sample) == tok.encode(sample)
    assert dispatched.decode(dispatched.encode(sample)) == sample


def test_bpe_vocab_size_validation() -> None:
    with pytest.raises(ValueError, match="4096 and 8192"):
        BPETokenizer.fit("text", vocab_size=2048)
