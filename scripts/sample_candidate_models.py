"""Run a small deterministic HumanEval/MBPP sample on eligible candidate models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

CANDIDATES = (
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "ibm-granite/granite-3.3-8b-instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
)


def main() -> None:
    """Compare the first greedy solution from each eligible candidate."""
    from scripts.eval_model import ModelRunner, evaluate_code_benchmarks, load_code_benchmarks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path("results/candidate-coding-sample.json"))
    args = parser.parse_args()
    if args.limit < 1:
        raise ValueError("--limit must be at least 1.")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Candidate model sampling needs CUDA for 4-bit inference. Use a CUDA T4 "
            "or larger NVIDIA GPU; this host has no CUDA device."
        )
    benchmarks = load_code_benchmarks(args.limit, seed=1337)
    sandbox_limits = {
        "timeout_seconds": 5,
        "cpu_seconds": 3,
        "memory_mb": 512,
        "file_mb": 1,
    }
    results = {}
    for model_id in CANDIDATES:
        print(f"Sampling {model_id}...")
        runner = ModelRunner(model_id, None, quantize_4bit=True)
        results[model_id] = evaluate_code_benchmarks(
            runner, benchmarks, args.max_new_tokens, sandbox_limits
        )
        del runner
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
