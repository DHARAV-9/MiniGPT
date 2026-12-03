"""Shared utility helpers for seeding, device selection, and logging."""

from __future__ import annotations

import logging
import random

import numpy as np
import torch


def get_logger(name: str = "minigpt", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger without attaching duplicate stream handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(preferred: str | None = None) -> torch.device:
    """Select the best available compute device (cuda, mps, or cpu).

    If ``preferred`` is provided and unavailable, logs a warning and falls back
    to the best available device.
    """
    logger = get_logger("minigpt.utils")

    if preferred is not None:
        pref = preferred.lower().strip()
        if pref == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            logger.warning("CUDA requested but unavailable; falling back to available device.")
        elif pref == "mps":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            logger.warning("MPS requested but unavailable; falling back to available device.")
        elif pref == "cpu":
            return torch.device("cpu")
        else:
            raise ValueError(
                f"Unknown preferred device '{preferred}'. Expected 'cuda', 'mps', or 'cpu'."
            )

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
