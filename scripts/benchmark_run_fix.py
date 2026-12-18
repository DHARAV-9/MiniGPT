"""Compare sampled HumanEval/MBPP pass@1 with and without run-and-fix."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from minigpt.code_sandbox import run_python_source  # noqa: E402
from minigpt.coding_assistant import (  # noqa: E402
    HuggingFaceBackend,
    extract_code,
    load_assistant_config,  # noqa: E402
    run_and_fix,
)


def _test_program(name: str, row: dict[str, Any], generated: str) -> tuple[str, str, str]:
    """Build a model prompt, runnable code, and held-out tests for one task."""
    if name == "humaneval":
        prompt = (
            "Complete this Python function. Return a complete implementation in a Python "
            "code fence. Keep the supplied signature.\n"
            f"```python\n{row['prompt']}\n```"
        )
        has_function = re.search(
            rf"^\s*def\s+{re.escape(row['entry_point'])}\s*\(", generated, re.MULTILINE
        )
        code = generated if has_function else f"{row['prompt']}\n{generated}"
        tests = f"{row['test']}\ncheck({row['entry_point']})\n"
    else:
        prompt = (
            "Solve this Python programming task. Return a complete program in a Python code "
            f"fence.\nTask: {row['text']}"
        )
        code = generated
        tests = "\n".join(
            part for part in (str(row.get("test_setup_code", "")), *row["test_list"]) if part
        )
    return prompt, code, tests


def _sample(limit: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    humaneval = list(load_dataset("openai/openai_humaneval", split="test"))
    mbpp = list(load_dataset("google-research-datasets/mbpp", "full", split="test"))
    return {
        "humaneval": rng.sample(humaneval, min(limit, len(humaneval))),
        "mbpp": rng.sample(mbpp, min(limit, len(mbpp))),
    }


def benchmark(
    backend: HuggingFaceBackend,
    tasks: dict[str, list[dict[str, Any]]],
    *,
    max_new_tokens: int,
    iterations: int,
    sandbox: dict[str, int],
) -> dict[str, Any]:
    """Measure one-sample pass@1 against the same sampled tasks for both modes."""
    output: dict[str, Any] = {"protocol": "greedy, paired sampled tasks, one candidate per task"}
    generation = {"max_new_tokens": max_new_tokens, "temperature": 0.0, "top_p": 1.0}
    for name, rows in tasks.items():
        base_passed = 0
        agent_passed = 0
        task_results: list[dict[str, Any]] = []
        for row in rows:
            task_prompt, _unused_code, tests = _test_program(name, row, "")
            baseline_completion = "".join(
                backend.stream(
                    [
                        {
                            "role": "system",
                            "content": "You are a coding assistant. Return code only.",
                        },
                        {"role": "user", "content": task_prompt},
                    ],
                    **generation,
                )
            )
            baseline_code = extract_code(baseline_completion)
            _, baseline_program, _ = _test_program(name, row, baseline_code)
            base_result = run_python_source(baseline_program + "\n" + tests, **sandbox)
            if base_result["status"] == "sandbox_unavailable":
                raise RuntimeError(
                    "Benchmark requires a working no-network sandbox; install bubblewrap "
                    "on Linux or permit sandbox-exec on macOS."
                )
            base_ok = base_result["status"] == "passed"
            base_passed += int(base_ok)

            def execute(
                candidate: str,
                benchmark_name: str = name,
                task_row: dict[str, Any] = row,
                task_tests: str = tests,
            ) -> dict[str, str]:
                _, program, _ = _test_program(benchmark_name, task_row, candidate)
                return run_python_source(program + "\n" + task_tests, **sandbox)

            fixed = run_and_fix(
                backend,
                task_prompt,
                max_iterations=iterations,
                generation=generation,
                sandbox_options=sandbox,
                executor=execute,
            )
            if any(attempt.status == "sandbox_unavailable" for attempt in fixed.attempts):
                raise RuntimeError("Run-and-fix benchmark could not access a working sandbox")
            agent_ok = fixed.succeeded
            agent_passed += int(agent_ok)
            task_results.append(
                {
                    "task_id": row.get("task_id", row.get("text", "")[:80]),
                    "baseline_passed": base_ok,
                    "run_fix_passed": agent_ok,
                    "attempts": len(fixed.attempts),
                }
            )
        count = len(rows)
        base_rate = base_passed / max(1, count)
        agent_rate = agent_passed / max(1, count)
        output[name] = {
            "count": count,
            "baseline": {"passed": base_passed, "pass_at_1": base_rate},
            "run_fix": {"passed": agent_passed, "pass_at_1": agent_rate},
            "gain_percentage_points": (agent_rate - base_rate) * 100,
            "tasks": task_results,
        }
    return output


def main() -> None:
    """Load the configured model and save paired benchmark measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/coding_assistant.yaml"))
    parser.add_argument("--model")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--output", type=Path, default=Path("results/run_fix_benchmark.json"))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "The Stage 7 7B benchmark needs CUDA 4-bit inference. Run on a Linux NVIDIA "
            "GPU with the model weights available."
        )
    config = load_assistant_config(args.config)
    model_cfg = config["model"]
    adapter = args.adapter or Path(model_cfg.get("adapter_path", ""))
    backend = HuggingFaceBackend(
        args.model or model_cfg["base_model"],
        adapter_path=adapter if adapter and adapter.exists() else None,
        load_in_4bit=bool(model_cfg["load_in_4bit"]),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    tasks = _sample(args.limit, args.seed)
    report = benchmark(
        backend,
        tasks,
        max_new_tokens=int(model_cfg["max_new_tokens"]),
        iterations=args.iterations or int(config["agent"]["max_iterations"]),
        sandbox={key: int(value) for key, value in config["sandbox"].items()},
    )
    report["model"] = args.model or model_cfg["base_model"]
    report["adapter"] = str(adapter) if adapter and adapter.exists() else None
    report["seed"] = args.seed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in ("humaneval", "mbpp"):
        record = report[name]
        print(
            f"{name}: baseline={record['baseline']['passed']}/{record['count']} "
            f"({record['baseline']['pass_at_1']:.3f}), run-fix="
            f"{record['run_fix']['passed']}/{record['count']} "
            f"({record['run_fix']['pass_at_1']:.3f}), "
            f"gain={record['gain_percentage_points']:+.1f} pp"
        )
    print(f"Saved measurements to {args.output}")


if __name__ == "__main__":
    main()
