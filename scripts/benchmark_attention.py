"""Benchmark manual causal attention against PyTorch SDPA."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from minigpt.config import load_config  # noqa: E402
from minigpt.model.attention import CausalSelfAttention  # noqa: E402
from minigpt.utils import get_device  # noqa: E402


def benchmark(batch_size: int = 4, seq_len: int = 128, iterations: int = 30) -> dict[str, float]:
    """Measure throughput for matched weights and inputs on the selected device."""
    config = load_config("configs/small.yaml").model
    device = get_device()
    manual = CausalSelfAttention(config, use_sdpa=False).to(device).eval()
    sdpa = CausalSelfAttention(config, use_sdpa=True).to(device).eval()
    sdpa.load_state_dict(manual.state_dict())
    x = torch.randn(batch_size, seq_len, config.n_embd, device=device)
    results = {}
    for name, module in (("manual", manual), ("sdpa", sdpa)):
        with torch.no_grad():
            for _ in range(5):
                module(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(iterations):
                module(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        results[name] = batch_size * seq_len * iterations / elapsed
        print(f"{name}: {results[name]:.2f} tokens/sec on {device} ({elapsed:.3f}s)")
    print(f"sdpa_speedup: {results['sdpa'] / results['manual']:.3f}x")
    return results


def main() -> None:
    """Parse optional benchmark sizing controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    benchmark(args.batch_size, args.seq_len, args.iterations)


if __name__ == "__main__":
    main()
