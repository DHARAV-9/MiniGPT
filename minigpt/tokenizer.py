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
    """Byte-level BPE tokenizer backed by Hugging Face tokenizers."""

    def __init__(self, backend: object) -> None:
        self._backend = backend

    @classmethod
    def fit(cls, text: str, vocab_size: int = 4096) -> BPETokenizer:
        """Train byte-level BPE on the supplied training text only."""
        if not text:
            raise ValueError("Cannot fit BPETokenizer on empty text.")
        if not 4096 <= vocab_size <= 8192:
            raise ValueError(f"vocab_size must be between 4096 and 8192, got {vocab_size}")
        try:
            from tokenizers import Tokenizer as BackendTokenizer
            from tokenizers import decoders, models, pre_tokenizers, trainers
        except ImportError as exc:
            raise ImportError(
                "BPE support requires the optional 'tokenizers' package. "
                "Install it with `pip install -e '.[bpe]'`."
            ) from exc

        backend = BackendTokenizer(models.BPE(unk_token="<unk>"))
        byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.pre_tokenizer = byte_level
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<unk>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        backend.train_from_iterator([text], trainer=trainer)
        return cls(backend)

    @classmethod
    def _from_backend_json(cls, backend_json: str) -> BPETokenizer:
        """Restore a tokenizers backend from serialized JSON."""
        try:
            from tokenizers import Tokenizer as BackendTokenizer
        except ImportError as exc:
            raise ImportError(
                "Loading BPE tokenizers requires `tokenizers`; install `.[bpe]`."
            ) from exc
        return cls(BackendTokenizer.from_str(backend_json))

    @classmethod
    def from_backend(cls, backend: object) -> BPETokenizer:
        """Wrap an existing fast-tokenizer backend without changing its IDs."""
        return cls(backend)

    @property
    def vocab_size(self) -> int:
        return self._backend.get_vocab_size()  # type: ignore[attr-defined,no-any-return]

    def get_vocab(self) -> dict[str, int]:
        """Return the token-to-ID mapping for tokenizer compatibility checks."""
        return self._backend.get_vocab()  # type: ignore[attr-defined,no-any-return]

    def encode(self, text: str) -> list[int]:
        return self._backend.encode(text).ids  # type: ignore[attr-defined,no-any-return]

    def decode(self, ids: Sequence[int]) -> str:
        return self._backend.decode([int(idx) for idx in ids])  # type: ignore[attr-defined,no-any-return]

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "bpe",
            "vocab_size": self.vocab_size,
            "backend": json.loads(self._backend.to_str()),  # type: ignore[attr-defined]
        }
        with out_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {in_path}")
        with in_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        if payload.get("type") != "bpe" or not isinstance(payload.get("backend"), dict):
            raise ValueError("Invalid BPE tokenizer JSON: expected a 'backend' mapping.")
        return cls._from_backend_json(json.dumps(payload["backend"], ensure_ascii=False))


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
