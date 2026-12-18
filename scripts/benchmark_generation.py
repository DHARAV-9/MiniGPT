"""Compare cached and uncached greedy generation throughput."""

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
from minigpt.model.gpt import GPT  # noqa: E402
from minigpt.utils import get_device  # noqa: E402


def benchmark(prompt_tokens: int = 32, new_tokens: int = 128) -> dict[str, float]:
    """Measure matched cached and uncached greedy generation on the selected device."""
    config = load_config("configs/tiny.yaml").model
    model = GPT(config).to(get_device()).eval()
    prompt = torch.randint(
        config.vocab_size, (1, prompt_tokens), device=next(model.parameters()).device
    )
    timings = {}
    outputs = {}
    for use_cache, name in ((False, "uncached"), (True, "cached")):
        start = time.perf_counter()
        outputs[name] = model.generate(prompt, new_tokens, temperature=0.0, use_cache=use_cache)
        if prompt.device.type == "cuda":
            torch.cuda.synchronize()
        timings[name] = time.perf_counter() - start
        print(
            f"{name}: {new_tokens / timings[name]:.2f} generated tokens/sec ({timings[name]:.3f}s)"
        )
    if not torch.equal(outputs["cached"], outputs["uncached"]):
        raise RuntimeError("Cached and uncached greedy outputs differ.")
    print(f"cache_speedup: {timings['uncached'] / timings['cached']:.3f}x")
    return {name: new_tokens / elapsed for name, elapsed in timings.items()}


def main() -> None:
    """Parse generation benchmark sizing controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt_tokens", type=int, default=32)
    parser.add_argument("--new_tokens", type=int, default=128)
    args = parser.parse_args()
    benchmark(args.prompt_tokens, args.new_tokens)


if __name__ == "__main__":
    main()
