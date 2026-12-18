"""Evaluate a MiniGPT checkpoint on a prepared split."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from minigpt.config import Config
from minigpt.dataset import BatchSampler
from minigpt.model.gpt import GPT
from minigpt.utils import get_device


def evaluate(
    checkpoint_path: str | Path,
    split: str = "val",
    eval_iters: int = 100,
    device: str | None = None,
) -> dict[str, float]:
    """Return mean loss, perplexity, and bits per character for a checkpoint."""
    if eval_iters <= 0:
        raise ValueError(f"eval_iters must be > 0, got {eval_iters}")
    checkpoint_path = Path(checkpoint_path)
    compute = get_device(device)
    payload = torch.load(checkpoint_path, map_location=compute, weights_only=False)
    config = Config.from_dict(payload["config"])
    model = GPT(config.model)
    model.load_state_dict(payload["model_state_dict"])
    model.to(compute).eval()
    sampler = BatchSampler(config.data.path, config.model.block_size, seed=config.train.seed)
    losses = []
    with torch.no_grad():
        for _ in range(eval_iters):
            x, y = sampler.get_batch(split, config.train.batch_size, device=compute)
            _, loss = model(x, y)
            assert loss is not None
            losses.append(loss.item())
    mean_loss = sum(losses) / len(losses)
    meta_path = Path(config.data.path) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    token_count = int(meta.get(f"{split}_tokens", 0))
    char_count = int(meta.get(f"{split}_chars", 0))
    bits_per_character = (
        mean_loss * token_count / (char_count * math.log(2)) if char_count else float("nan")
    )
    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "bits_per_character": bits_per_character,
    }


def main(argv: list[str] | None = None) -> None:
    """Command-line evaluation entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--eval_iters", type=int, default=100)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    args = parser.parse_args(argv)
    metrics = evaluate(args.checkpoint, args.split, args.eval_iters, args.device)
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
