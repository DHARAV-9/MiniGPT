"""Tokenizer interfaces and implementations (character-level + BPE stub)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from minigpt.utils import get_logger

logger = get_logger("minigpt.tokenizer")


class Tokenizer(ABC):
    """Abstract base class for text tokenizers."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Return total number of tokens in the vocabulary."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Convert a string into a list of integer token IDs."""

    @abstractmethod
    def decode(self, ids: Sequence[int]) -> str:
        """Convert a sequence of integer token IDs back into a string."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist tokenizer vocabulary/state to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> Tokenizer:
        """Load a persisted tokenizer from disk."""


class CharTokenizer(Tokenizer):
    """Character-level tokenizer with JSON serialization and OOV handling."""

    def __init__(self, chars: Sequence[str], unk_token: str | None = None) -> None:
        if not chars:
            raise ValueError("Vocabulary 'chars' cannot be empty.")
        if len(set(chars)) != len(chars):
            raise ValueError("Vocabulary 'chars' must not contain duplicates.")
        self._chars: list[str] = list(chars)
        self._stoi: dict[str, int] = {ch: idx for idx, ch in enumerate(self._chars)}
        self._itos: dict[int, str] = {idx: ch for idx, ch in enumerate(self._chars)}
        self._unk_token: str | None = unk_token
        self._unk_id: int | None = None
        if unk_token is not None:
            if unk_token not in self._stoi:
                raise ValueError(f"unk_token '{unk_token}' must be present in 'chars'.")
            self._unk_id = self._stoi[unk_token]

    @classmethod
    def fit(cls, text: str, unk_token: str | None = None) -> CharTokenizer:
        """Build a CharTokenizer vocabulary from the unique characters in ``text``."""
        if not text:
            raise ValueError("Cannot fit CharTokenizer on empty text.")
        chars = sorted(set(text))
        if unk_token is not None and unk_token not in chars:
            chars.append(unk_token)
        return cls(chars=chars, unk_token=unk_token)

    @property
    def vocab_size(self) -> int:
        """Return the number of unique tokens in the character vocabulary."""
        return len(self._chars)

    @property
    def chars(self) -> list[str]:
        """Return an ordered copy of vocabulary tokens."""
        return list(self._chars)

    @property
    def unk_token(self) -> str | None:
        """Return the configured unknown token, if any."""
        return self._unk_token

    def find_unknown_chars(self, text: str) -> dict[str, int]:
        """Return a mapping of out-of-vocabulary characters in ``text`` to counts."""
        counts = Counter(ch for ch in text if ch not in self._stoi)
        return dict(counts)

    def encode(self, text: str) -> list[int]:
        """Encode ``text`` into integer token IDs.

        Out-of-vocabulary characters are mapped to ``unk_token`` if configured,
        or skipped with a warning otherwise.
        """
        ids: list[int] = []
        unknown_counts: Counter[str] = Counter()

        for ch in text:
            token_id = self._stoi.get(ch)
            if token_id is not None:
                ids.append(token_id)
            else:
                unknown_counts[ch] += 1
                if self._unk_id is not None:
                    ids.append(self._unk_id)

        if unknown_counts:
            action = f"mapped to '{self._unk_token}'" if self._unk_id is not None else "skipped"
            sample_chars = {k: unknown_counts[k] for k in sorted(unknown_counts)[:10]}
            logger.warning(
                "Encountered %d unknown character occurrence(s) (%d unique: %s); %s.",
                sum(unknown_counts.values()),
                len(unknown_counts),
                sample_chars,
                action,
            )

        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode a sequence of token IDs back into a string."""
        out_chars: list[str] = []
        for idx in ids:
            token_id = int(idx)
            ch = self._itos.get(token_id)
            if ch is None:
                raise ValueError(
                    f"Token ID {token_id} out of range for vocab_size={self.vocab_size}."
                )
            out_chars.append(ch)
        return "".join(out_chars)

    def save(self, path: str | Path) -> None:
        """Save tokenizer state to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "char",
            "vocab_size": self.vocab_size,
            "unk_token": self._unk_token,
            "chars": self._chars,
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        """Load a CharTokenizer from a JSON file."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {in_path}")
        with in_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        tok_type = payload.get("type")
        if tok_type != "char":
            raise ValueError(f"Expected tokenizer type 'char', got '{tok_type}'.")
        chars = payload.get("chars")
        if not isinstance(chars, list) or not all(isinstance(c, str) for c in chars):
            raise ValueError("Invalid tokenizer JSON: 'chars' must be a list of strings.")
        unk_token = payload.get("unk_token")
        return cls(chars=chars, unk_token=unk_token)


class BPETokenizer(Tokenizer):
    """Subword BPE tokenizer stub (planned for a later enhancement stage)."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError(
            "BPETokenizer is a stub for a future stage. Use CharTokenizer ('char') for now."
        )

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError("BPETokenizer is not yet implemented.")

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError("BPETokenizer is not yet implemented.")

    def decode(self, ids: Sequence[int]) -> str:
        raise NotImplementedError("BPETokenizer is not yet implemented.")

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("BPETokenizer is not yet implemented.")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        raise NotImplementedError("BPETokenizer is not yet implemented.")


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a tokenizer from JSON, dispatching by its recorded ``type`` field."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {in_path}")
    with in_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    tok_type = payload.get("type")
    if tok_type == "char":
        return CharTokenizer.load(in_path)
    if tok_type == "bpe":
        return BPETokenizer.load(in_path)
    raise ValueError(f"Unsupported tokenizer type '{tok_type}' in {in_path}.")
