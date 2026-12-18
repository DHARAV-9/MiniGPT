"""Prepare raw UTF-8 text into train/val uint16 memmap binaries and tokenizer artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from minigpt.tokenizer import BPETokenizer, CharTokenizer  # noqa: E402
from minigpt.utils import get_logger  # noqa: E402

logger = get_logger("minigpt.prepare_data")


def prepare_data(
    input_path: str | Path,
    out_dir: str | Path = "data/processed",
    tokenizer_type: str = "char",
    val_frac: float = 0.1,
    bpe_vocab_size: int = 4096,
) -> dict[str, object]:
    """Split raw text into train/val, fit tokenizer on train only, and save binary outputs."""
    src_path = Path(input_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Input text file not found: {src_path}")
    if not (0.0 < val_frac < 1.0):
        raise ValueError(f"val_frac must be strictly between 0 and 1, got {val_frac}")

    text = src_path.read_text(encoding="utf-8")
    if not text:
        raise ValueError(f"Input text file is empty: {src_path}")

    # Split BEFORE fitting the tokenizer to prevent any data/vocabulary leakage.
    split_idx = int(len(text) * (1.0 - val_frac))
    train_text = text[:split_idx]
    val_text = text[split_idx:]
    if not train_text or not val_text:
        raise ValueError(
            f"Split produced an empty partition (len(text)={len(text)}, val_frac={val_frac})."
        )

    logger.info(
        "Split %s (%d chars) -> train=%d chars, val=%d chars (val_frac=%.3f)",
        src_path,
        len(text),
        len(train_text),
        len(val_text),
        val_frac,
    )

    if tokenizer_type == "char":
        tokenizer = CharTokenizer.fit(train_text)
    elif tokenizer_type == "bpe":
        tokenizer = BPETokenizer.fit(train_text, vocab_size=bpe_vocab_size)
    else:
        raise ValueError(f"Unsupported tokenizer '{tokenizer_type}'. Choose 'char' or 'bpe'.")

    if tokenizer.vocab_size > np.iinfo(np.uint16).max:
        raise ValueError(
            f"vocab_size ({tokenizer.vocab_size}) exceeds uint16 max ({np.iinfo(np.uint16).max})."
        )

    unknown_val_chars = (
        tokenizer.find_unknown_chars(val_text) if isinstance(tokenizer, CharTokenizer) else {}
    )
    if unknown_val_chars:
        logger.warning(
            "Validation split contains %d character type(s) absent from training split (%s); "
            "they will be handled gracefully during encoding.",
            len(unknown_val_chars),
            unknown_val_chars,
        )

    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_arr = np.asarray(train_ids, dtype=np.uint16)
    val_arr = np.asarray(val_ids, dtype=np.uint16)
    train_arr.tofile(out_path / "train.bin")
    val_arr.tofile(out_path / "val.bin")
    tokenizer.save(out_path / "tokenizer.json")

    meta: dict[str, object] = {
        "input_file": str(src_path),
        "tokenizer": tokenizer_type,
        "bpe_vocab_size": bpe_vocab_size if tokenizer_type == "bpe" else None,
        "vocab_size": tokenizer.vocab_size,
        "val_frac": val_frac,
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "total_tokens": len(train_ids) + len(val_ids),
        "unknown_val_chars": unknown_val_chars,
        "dtype": "uint16",
    }
    with (out_path / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(
        "Saved processed data to %s | vocab_size=%d | train_tokens=%d | val_tokens=%d",
        out_path,
        tokenizer.vocab_size,
        len(train_ids),
        len(val_ids),
    )
    print(f"Vocab size: {tokenizer.vocab_size}")
    print(f"Train tokens: {len(train_ids):,}")
    print(f"Val tokens: {len(val_ids):,}")
    print(f"Total tokens: {len(train_ids) + len(val_ids):,}")
    print(f"Output dir: {out_path}")

    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for data preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare text corpus into memmap-compatible uint16 train/val files."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/input.txt",
        help="Path to input UTF-8 text file (default: data/raw/input.txt).",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        choices=["char", "bpe"],
        default="char",
        help="Tokenizer type to fit on the training split (default: char).",
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=4096,
        help="BPE target vocabulary size from 4096 to 8192 (default: 4096).",
    )
    parser.add_argument(
        "--val_frac",
        type=float,
        default=0.1,
        help="Fraction of characters reserved for validation (default: 0.1).",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="data/processed",
        help="Output directory for train.bin, val.bin, tokenizer.json, meta.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    prepare_data(
        input_path=args.input,
        out_dir=args.out_dir,
        tokenizer_type=args.tokenizer,
        val_frac=args.val_frac,
        bpe_vocab_size=args.vocab_size,
    )


if __name__ == "__main__":
    main()
