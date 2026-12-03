"""Memory-mapped dataset reader and reproducible batch sampler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

VALID_SPLITS = {"train", "val"}


def _resolve_device(device: str | torch.device) -> torch.device:
    return device if isinstance(device, torch.device) else torch.device(device)


def _sample_from_memmap(
    data: np.memmap,
    batch_size: int,
    block_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a batch of (x, y) sequences of shape [B, T] from a uint16 memmap."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    if len(data) <= block_size:
        raise ValueError(
            f"Dataset length ({len(data)}) must be strictly greater than block_size ({block_size})."
        )

    max_start = len(data) - block_size
    ix = torch.randint(low=0, high=max_start, size=(batch_size,), generator=generator)

    # x, y: [B, T] where y is x shifted right by 1 position in the corpus
    x = torch.stack(
        [torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix.tolist()]
    )
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix.tolist()]
    )

    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)

    return x, y


class BatchSampler:
    """Memory-mapped batch sampler for train and validation token binaries."""

    def __init__(
        self,
        data_dir: str | Path,
        block_size: int,
        seed: int | None = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        self.data_dir = Path(data_dir)
        self.block_size = block_size
        self.generator: torch.Generator | None = None
        if seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(seed)

        self._paths: dict[str, Path] = {}
        for split in VALID_SPLITS:
            split_path = self.data_dir / f"{split}.bin"
            if not split_path.is_file():
                raise FileNotFoundError(f"Missing binary data file for '{split}': {split_path}")
            self._paths[split] = split_path

    def split_length(self, split: str) -> int:
        """Return total number of tokens in the given split."""
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}, got '{split}'")
        data = np.memmap(self._paths[split], dtype=np.uint16, mode="r")
        return len(data)

    def get_batch(
        self,
        split: str,
        batch_size: int,
        device: str | torch.device = "cpu",
        block_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x, y)`` tensors of shape ``[B, T]`` where ``y`` is ``x`` shifted by 1."""
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}, got '{split}'")
        seq_len = self.block_size if block_size is None else block_size
        data = np.memmap(self._paths[split], dtype=np.uint16, mode="r")
        return _sample_from_memmap(
            data=data,
            batch_size=batch_size,
            block_size=seq_len,
            device=_resolve_device(device),
            generator=self.generator,
        )


def get_batch(
    split: str,
    batch_size: int,
    block_size: int,
    device: str | torch.device = "cpu",
    data_dir: str | Path = "data/processed",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch ``(x, y)`` of shape ``[B, T]`` from a memmapped split."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}, got '{split}'")
    split_path = Path(data_dir) / f"{split}.bin"
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing binary data file for '{split}': {split_path}")
    data = np.memmap(split_path, dtype=np.uint16, mode="r")
    return _sample_from_memmap(
        data=data,
        batch_size=batch_size,
        block_size=block_size,
        device=_resolve_device(device),
        generator=generator,
    )
