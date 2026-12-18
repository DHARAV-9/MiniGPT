"""RoPE rotation utility for attention query and key tensors."""

from __future__ import annotations

import torch


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, offset: int, base: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate query and key tensors shaped [B, H, T, D]."""
    width = q.size(-1)
    positions = torch.arange(offset, offset + q.size(-2), device=q.device, dtype=torch.float32)
    frequencies = base ** (-torch.arange(0, width, 2, device=q.device) / width)
    angles = positions[:, None] * frequencies[None, :]
    cos = angles.cos().to(q.dtype)[None, None]
    sin = angles.sin().to(q.dtype)[None, None]

    def rotate(tensor: torch.Tensor) -> torch.Tensor:
        even, odd = tensor[..., 0::2], tensor[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    return rotate(q), rotate(k)
