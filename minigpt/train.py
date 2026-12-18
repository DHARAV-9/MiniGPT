"""Train MiniGPT with config-driven optimization and resumable checkpoints."""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from minigpt.config import Config, load_config
from minigpt.dataset import BatchSampler
from minigpt.model.gpt import GPT
from minigpt.tokenizer import load_tokenizer
from minigpt.utils import get_device, get_logger, set_seed

logger = get_logger("minigpt.train")


def _learning_rate(step: int, config: Config) -> float:
    """Return linear-warmup then cosine-decay learning rate at step."""
    train = config.train
    if train.warmup_steps and step <= train.warmup_steps:
        return train.learning_rate * step / train.warmup_steps
    progress = min(
        1.0,
        max(0.0, (step - train.warmup_steps) / max(train.max_steps - train.warmup_steps, 1)),
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return train.min_lr + (train.learning_rate - train.min_lr) * cosine


def _autocast_dtype(dtype_name: str, device: torch.device) -> torch.dtype | None:
    """Choose a supported autocast dtype for this device/configuration."""
    if dtype_name == "float32":
        return None
    if dtype_name == "float16":
        return torch.float16 if device.type in {"cuda", "mps"} else None
    if dtype_name == "bfloat16":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if device.type == "cpu":
            return torch.bfloat16
    return None


def _evaluate(
    model: GPT,
    sampler: BatchSampler,
    config: Config,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> tuple[float, float]:
    """Estimate train and validation loss across configured batches."""
    model.eval()
    losses: dict[str, list[float]] = {"train": [], "val": []}
    with torch.no_grad():
        for split in losses:
            for _ in range(config.train.eval_iters):
                x, y = sampler.get_batch(
                    split,
                    config.train.batch_size,
                    device=device,
                    block_size=config.model.block_size,
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype or torch.float32,
                    enabled=autocast_dtype is not None,
                ):
                    _, loss = model(x, y)
                assert loss is not None
                losses[split].append(loss.item())
    model.train()
    return (
        sum(losses["train"]) / len(losses["train"]),
        sum(losses["val"]) / len(losses["val"]),
    )


def _rng_state() -> dict[str, Any]:
    """Capture all available RNG states for checkpoint resume."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    """Restore Python, NumPy, and PyTorch RNG states from a checkpoint."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def train(
    config: Config,
    resume: str | Path | None = None,
    device: str | None = None,
    metrics_path: str | Path = "logs/metrics.csv",
    stop_after: int | None = None,
) -> Path:
    """Train a model and return the path to the final checkpoint."""
    set_seed(config.train.seed)
    compute = get_device(device)
    data_dir = Path(config.data.path)
    tokenizer_path = data_dir / "tokenizer.json"
    tokenizer = load_tokenizer(tokenizer_path)
    config = replace(config, model=replace(config.model, vocab_size=tokenizer.vocab_size))
    model = GPT(config.model).to(compute)
    optimizer = model.configure_optimizer(config.train)
    start_step = 0
    resume_checkpoint: dict[str, Any] | None = None

    if resume is not None:
        resume_path = Path(resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_checkpoint = torch.load(resume_path, map_location=compute, weights_only=False)
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        start_step = int(resume_checkpoint["step"])
        if "rng_state" in resume_checkpoint:
            _restore_rng_state(resume_checkpoint["rng_state"])
        logger.info("Resuming from step %d in %s", start_step, resume_path)

    sampler = BatchSampler(data_dir, config.model.block_size, seed=config.train.seed)
    if resume_checkpoint and "batch_generator_state" in resume_checkpoint:
        assert sampler.generator is not None
        sampler.generator.set_state(resume_checkpoint["batch_generator_state"])
    autocast_dtype = _autocast_dtype(config.train.dtype, compute)
    scaler_enabled = compute.type == "cuda" and autocast_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    if resume_checkpoint and "scaler_state_dict" in resume_checkpoint:
        scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    append_metrics = resume is not None and metrics_path.exists()
    metrics_file = metrics_path.open("a" if append_metrics else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(metrics_file, fieldnames=["step", "train_loss", "val_loss"])
    if not append_metrics:
        writer.writeheader()

    checkpoints = Path("checkpoints")
    checkpoints.mkdir(parents=True, exist_ok=True)
    best_path = checkpoints / "best.pt"
    best_val = float("inf")
    if resume is not None and best_path.exists():
        best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
        best_val = float(best_payload.get("best_val_loss", float("inf")))
    end_step = (
        config.train.max_steps if stop_after is None else min(stop_after, config.train.max_steps)
    )
    if end_step < start_step:
        raise ValueError(f"stop_after ({end_step}) is before resumed step ({start_step}).")

    def save(step: int, val_loss: float) -> None:
        nonlocal best_val
        is_best = val_loss <= best_val
        best_val = min(best_val, val_loss)
        payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "step": step,
            "config": config.to_dict(),
            "tokenizer_path": str(tokenizer_path.resolve()),
            "best_val_loss": best_val,
            "rng_state": _rng_state(),
            "batch_generator_state": sampler.generator.get_state(),
        }
        torch.save(payload, checkpoints / "last.pt")
        if is_best:
            torch.save(payload, best_path)

    try:
        for step in range(start_step + 1, end_step + 1):
            learning_rate = _learning_rate(step, config)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            for _ in range(config.train.grad_accum_steps):
                x, y = sampler.get_batch(
                    "train",
                    config.train.batch_size,
                    device=compute,
                    block_size=config.model.block_size,
                )
                with torch.autocast(
                    device_type=compute.type,
                    dtype=autocast_dtype or torch.float32,
                    enabled=autocast_dtype is not None,
                ):
                    _, loss = model(x, y)
                    assert loss is not None
                    loss = loss / config.train.grad_accum_steps
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if (
                step % config.train.eval_interval == 0
                or step == config.train.max_steps
                or step == end_step
            ):
                train_loss, val_loss = _evaluate(model, sampler, config, compute, autocast_dtype)
                writer.writerow({"step": step, "train_loss": train_loss, "val_loss": val_loss})
                metrics_file.flush()
                logger.info(
                    "step %d/%d | lr %.6g | train %.4f | val %.4f | device %s",
                    step,
                    config.train.max_steps,
                    learning_rate,
                    train_loss,
                    val_loss,
                    compute,
                )
                sample = model.generate(
                    torch.zeros((1, 1), dtype=torch.long, device=compute),
                    max_new_tokens=min(80, config.sample.max_new_tokens),
                    temperature=config.sample.temperature,
                    top_k=config.sample.top_k,
                    top_p=config.sample.top_p,
                )
                logger.info("Sample: %s", tokenizer.decode(sample[0].tolist()))
                save(step, val_loss)
    finally:
        metrics_file.close()
    return checkpoints / "last.pt"


def main(argv: list[str] | None = None) -> None:
    """Parse training arguments and launch training."""
    parser = argparse.ArgumentParser(description="Train MiniGPT from a YAML config.")
    parser.add_argument("--config", type=Path, default=Path("configs/small.yaml"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--metrics", type=Path, default=Path("logs/metrics.csv"))
    parser.add_argument("--stop_after", type=int)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    args = parser.parse_args(argv)
    train(
        load_config(args.config),
        resume=args.resume,
        device=args.device,
        metrics_path=args.metrics,
        stop_after=args.stop_after,
    )


if __name__ == "__main__":
    main()
