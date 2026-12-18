"""Filter licensed code problems and verified Python solutions into SFT JSONL."""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def run_python_source(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Import the shared sandbox after script mode has set the project path."""
    from minigpt.code_sandbox import run_python_source as execute

    return execute(*args, **kwargs)


REFUSAL_RE = re.compile(
    r"^\s*(?:i(?:'m| am) sorry|i can(?:not|['’]t)|i am unable|i won't|i will not|"
    r"i must decline|i cannot help|i cannot assist|i can't help|i can't assist)\b",
    re.IGNORECASE,
)
LECTURE_RE = re.compile(
    r"^\s*(?:as an ai(?: language model)?|it's important to (?:remember|note|recognize)|"
    r"it is important to (?:remember|note|recognize)|i must emphasize|"
    r"i would like to remind you|you should be aware that)\b",
    re.IGNORECASE,
)
FENCE_RE = re.compile(r"^```(?:python|py)?\s*\n?(.*?)\n?```$", re.IGNORECASE | re.DOTALL)


def strip_code_fence(code: str) -> str:
    """Remove one outer Markdown Python code fence when present."""
    match = FENCE_RE.match(code.strip())
    return match.group(1).strip() if match else code.strip()


def parse_cases(value: Any) -> list[tuple[str, str]]:
    """Parse TACO stdin/stdout test vectors from its JSON-encoded field."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            raise ValueError("test specification is not valid JSON") from None
    if not isinstance(value, dict):
        return []
    inputs, outputs = value.get("inputs"), value.get("outputs")
    if inputs is None and outputs is None and not value:
        return []
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        raise ValueError("test specification must provide input and output lists")
    if len(inputs) != len(outputs):
        raise ValueError("input and output test lists have different lengths")
    return [
        (str(inp), str(out)) for inp, out in zip(inputs, outputs, strict=False) if out is not None
    ]


def check_solution(
    code: str,
    cases: list[tuple[str, str]],
    limits: dict[str, int],
    assertion_tests: str = "",
) -> tuple[bool, str]:
    """Check Python syntax, then run all provided stdin/stdout tests in a sandbox."""
    try:
        ast.parse(code)
    except SyntaxError:
        return False, "syntax_error"
    if assertion_tests:
        result = run_python_source(f"{code}\n\n{assertion_tests}\n", **limits)
        if result["status"] != "passed":
            return False, result["status"]
    if not cases:
        return True, "passed_tests" if assertion_tests else "syntax_only_no_tests"
    for stdin, expected in cases:
        result = run_python_source(code, stdin=stdin, **limits)
        if result["status"] != "passed":
            return False, result["status"]
        if result["stdout"].strip() != expected.strip():
            return False, "test_failed"
    return True, "passed_tests"


def _load_dataset(name: str, revision: str, split: str, max_rows: int, seed: int):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Install fine-tuning dependencies with `pip install -e '.[finetune]'`."
        ) from exc
    dataset = load_dataset(name, revision=revision, split=split, streaming=True)
    return dataset.shuffle(seed=seed, buffer_size=min(max_rows * 4, 10_000)).take(max_rows)


def build_data(config_path: Path) -> dict[str, Any]:
    """Build deterministic train/eval JSONL and print per-reason removal counts."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_cfg, filter_cfg, sandbox_cfg = config["data"], config["filter"], config["sandbox"]
    limits = {
        "timeout_seconds": int(sandbox_cfg["timeout_seconds"]),
        "cpu_seconds": int(sandbox_cfg["cpu_seconds"]),
        "memory_mb": int(sandbox_cfg["memory_mb"]),
        "file_mb": int(sandbox_cfg["file_mb"]),
    }
    examples: list[dict[str, Any]] = []
    safety_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    rows = _load_dataset(
        data_cfg["dataset_id"],
        data_cfg["dataset_revision"],
        data_cfg["split"],
        int(data_cfg["max_source_rows"]),
        int(data_cfg["seed"]),
    )
    safety_path = Path(data_cfg["safety_seed_path"])
    if safety_path.is_file():
        for line in safety_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                response = str(row["response"])
                code_match = FENCE_RE.match(response.strip())
                if code_match:
                    valid, reason = check_solution(
                        code_match.group(1).strip(),
                        [],
                        limits,
                        str(row.get("tests", "")),
                    )
                    if not valid:
                        counts[f"project_safety_{reason}"] += 1
                        continue
                safety_rows.append(
                    {
                        "prompt": str(row["prompt"]),
                        "response": response,
                        "source": row.get("source", "project-authored"),
                        "source_license": row.get("source_license", "MIT"),
                        "verification": (
                            "authored_refusal" if REFUSAL_RE.search(response) else "authored"
                        ),
                        "split": "train",
                    }
                )
    max_examples = int(data_cfg["max_examples"])
    for row in rows:
        counts["source_rows"] += 1
        source = str(row.get("source") or "unknown").strip().casefold()
        source_key = re.sub(r"[^a-z0-9]+", "", source)
        excluded_sources = [
            re.sub(r"[^a-z0-9]+", "", str(bad).casefold())
            for bad in data_cfg.get("excluded_sources", [])
        ]
        if any(bad in source_key for bad in excluded_sources):
            counts["excluded_source_rights_unclear"] += 1
            continue
        prompt = str(row.get("question") or "").strip()
        if not prompt:
            counts["empty_prompt"] += 1
            continue
        solutions = row.get("solutions", [])
        if isinstance(solutions, str):
            try:
                solutions = json.loads(solutions)
            except json.JSONDecodeError:
                solutions = []
        if not isinstance(solutions, list) or not solutions:
            counts["no_solution"] += 1
            continue
        try:
            cases = parse_cases(row.get("input_output"))
        except ValueError:
            counts["malformed_test_specification"] += 1
            continue
        code = ""
        status = ""
        for candidate in solutions:
            if not isinstance(candidate, str) or len(candidate) > int(filter_cfg["max_code_chars"]):
                continue
            if REFUSAL_RE.search(candidate[:400]):
                counts["refusal_response"] += 1
                continue
            if LECTURE_RE.search(candidate[:400]):
                counts["lecture_style_response"] += 1
                continue
            candidate = strip_code_fence(candidate)
            valid, candidate_status = check_solution(candidate, cases, limits)
            if valid:
                code, status = candidate, candidate_status
                break
            counts[candidate_status] += 1
            if candidate_status == "sandbox_unavailable":
                break
        if not code:
            counts["no_verified_solution"] += 1
            continue
        normalized = " ".join(prompt.casefold().split())
        if normalized in seen:
            counts["duplicate_prompt"] += 1
            continue
        seen.add(normalized)
        examples.append(
            {
                "prompt": prompt,
                "response": code,
                "source": data_cfg["dataset_id"],
                "source_license": data_cfg["source_license"],
                "source_name": row.get("source") or "unknown",
                "source_url": row.get("url"),
                "verification": status,
            }
        )
        if max_examples > 0 and len(examples) >= max_examples:
            counts["source_rows_not_scanned_after_cap"] = (
                int(data_cfg["max_source_rows"]) - counts["source_rows"]
            )
            break
    random.Random(int(data_cfg["seed"])).shuffle(examples)
    eval_count = max(1, round(len(examples) * float(data_cfg["eval_fraction"]))) if examples else 0
    evaluation, train = examples[:eval_count], examples[eval_count:]
    train.extend(safety_rows)
    for split_name, subset, output_key in (
        ("train", train, "train_path"),
        ("eval", evaluation, "eval_path"),
    ):
        output_path = Path(data_cfg[output_key])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        for item in subset:
            item["split"] = split_name
        output_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in subset),
            encoding="utf-8",
        )
    stats = {
        "dataset_id": data_cfg["dataset_id"],
        "dataset_revision": data_cfg["dataset_revision"],
        "examples": len(examples),
        "train_examples": len(train),
        "eval_examples": len(evaluation),
        "kept_with_tests": sum(row["verification"] == "passed_tests" for row in examples),
        "syntax_only_no_tests": sum(
            row["verification"] == "syntax_only_no_tests" for row in examples
        ),
        "project_authored_safety_train": len(safety_rows),
        "removed_by_reason": dict(counts),
        "seed": int(data_cfg["seed"]),
    }
    stats_path = Path(data_cfg["train_path"]).parent / "code_sft_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    """CLI entry point for code SFT data preparation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/finetune_qwen_coder.yaml"))
    args = parser.parse_args()
    build_data(args.config)


if __name__ == "__main__":
    main()
