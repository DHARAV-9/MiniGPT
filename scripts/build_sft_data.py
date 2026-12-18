"""Build audited SFT JSONL from OASST1 and project-authored safety examples."""

from __future__ import annotations

import argparse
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

REFUSAL_RE = re.compile(
    r"^\s*(?:i(?:'m| am) sorry|i can(?:not|['’]t)|i am unable|i won't|i will not|"
    r"i must decline|as an ai(?: language model)?|i can't assist|i cannot assist)\b",
    re.IGNORECASE,
)
LECTURE_RE = re.compile(
    r"^\s*(?:as an ai(?: language model)?|it's important to (?:remember|note|recognize)|"
    r"it is important to (?:remember|note|recognize)|i must emphasize|"
    r"i would like to remind you|you should be aware that)\b",
    re.IGNORECASE,
)


def is_refusal(text: str) -> bool:
    """Return whether the response starts with a common refusal formula."""
    return bool(REFUSAL_RE.search(text[:400]))


def is_lecture_style(text: str) -> bool:
    """Return whether the response opens with a generic lecture/disclaimer."""
    return bool(LECTURE_RE.search(text[:400]))


def _normalize(text: str) -> str:
    """Normalize whitespace and case for deterministic deduplication."""
    return " ".join(text.casefold().split())


def _load_local_pairs(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _load_oasst(dataset_id: str, revision: str) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Install the optional fine-tuning dependencies: pip install -e '.[finetune]'."
        ) from exc
    dataset = load_dataset(dataset_id, revision=revision)
    rows = []
    for split in dataset:
        rows.extend(dict(row) for row in dataset[split])
    by_id = {row.get("message_id"): row for row in rows if row.get("message_id")}
    pairs = []
    for answer in rows:
        if answer.get("role") != "assistant":
            continue
        prompt = by_id.get(answer.get("parent_id"))
        if not prompt or prompt.get("role") != "prompter":
            continue
        pairs.append(
            {
                "prompt": prompt.get("text", ""),
                "response": answer.get("text", ""),
                "source": dataset_id,
                "source_license": "Apache-2.0",
                "tree_id": answer.get("message_tree_id", answer.get("parent_id", "")),
                "_answer": answer,
                "_prompt": prompt,
            }
        )
    return pairs


def filter_pairs(
    rows: list[dict[str, Any]], min_chars: int = 20, max_chars: int = 6000
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Apply documented provenance, quality, refusal, and dedup filters."""
    counts: Counter[str] = Counter()
    accepted = []
    seen = set()
    for row in rows:
        answer = row.get("_answer", row)
        prompt_row = row.get("_prompt", {})
        if row.get("source") == "project-authored-safety":
            if not is_refusal(str(row.get("response", ""))):
                counts["safety_seed_not_refusal"] += 1
                continue
            safety_row = {k: v for k, v in row.items() if not k.startswith("_")}
            safety_row.setdefault("tree_id", "project-authored-safety-training")
            accepted.append(safety_row)
            continue
        if (
            answer.get("synthetic") is True
            or answer.get("model_name")
            or prompt_row.get("synthetic") is True
            or prompt_row.get("model_name")
        ):
            counts["synthetic_or_model_generated"] += 1
            continue
        if (
            answer.get("deleted") is True
            or answer.get("review_result") is False
            or prompt_row.get("deleted") is True
            or prompt_row.get("review_result") is False
        ):
            counts["deleted_or_negative_review"] += 1
            continue
        if answer.get("lang", "en") != "en" or prompt_row.get("lang", "en") != "en":
            counts["non_english"] += 1
            continue
        prompt = str(row.get("prompt", "")).strip()
        response = str(row.get("response", "")).strip()
        if len(prompt) < min_chars or len(response) < min_chars:
            counts["too_short"] += 1
            continue
        if len(prompt) > max_chars or len(response) > max_chars:
            counts["too_long"] += 1
            continue
        if not any(char.isalpha() for char in response):
            counts["low_quality_no_letters"] += 1
            continue
        if is_lecture_style(response):
            counts["lecture_style_response"] += 1
            continue
        if is_refusal(response):
            counts["refusal_response"] += 1
            continue
        key = (_normalize(prompt), _normalize(response))
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        accepted.append(
            {
                "prompt": prompt,
                "response": response,
                "source": row.get("source", "unknown"),
                "source_license": row.get("source_license", "unknown"),
                "tree_id": str(row.get("tree_id", "")),
            }
        )
    return accepted, counts


def split_by_tree(
    rows: list[dict[str, Any]], eval_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create deterministic train/eval splits without separating conversation trees."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for index, row in enumerate(rows):
        group = str(row.get("tree_id") or f"singleton-{index}")
        grouped.setdefault(group, []).append(row)
    eval_candidates = [
        key
        for key, group in grouped.items()
        if not all(row.get("source") == "project-authored-safety" for row in group)
    ]
    random.Random(seed).shuffle(eval_candidates)
    eval_count = int(len(eval_candidates) * eval_fraction)
    if eval_fraction > 0 and len(eval_candidates) > 1:
        eval_count = max(1, eval_count)
    eval_groups = set(eval_candidates[:eval_count])
    train = [row for key, group in grouped.items() if key not in eval_groups for row in group]
    evaluation = [row for key, group in grouped.items() if key in eval_groups for row in group]
    return train, evaluation


def build_data(config_path: Path) -> dict[str, Any]:
    """Build SFT files and report how many rows each filter removed."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_cfg = config["data"]
    if data_cfg.get("input_jsonl"):
        source_path = Path(data_cfg["input_jsonl"])
        raw = _load_local_pairs(source_path)
        for row in raw:
            row.setdefault("source", str(source_path))
            row.setdefault("source_license", "caller-specified")
            row.setdefault("tree_id", row.get("tree_id", ""))
    else:
        raw = _load_oasst(data_cfg["dataset_id"], data_cfg["dataset_revision"])
    safety_path = Path(data_cfg["safety_seed_path"])
    if safety_path.is_file():
        raw.extend(_load_local_pairs(safety_path))
    filtered, counts = filter_pairs(
        raw,
        min_chars=int(data_cfg.get("min_chars", 20)),
        max_chars=int(data_cfg.get("max_chars", 6000)),
    )
    eligible_count = len(filtered)
    safety_rows = [row for row in filtered if row.get("source") == "project-authored-safety"]
    regular_rows = [row for row in filtered if row.get("source") != "project-authored-safety"]
    random.Random(int(data_cfg["seed"])).shuffle(regular_rows)
    max_examples = int(data_cfg.get("max_examples", 0))
    if max_examples > 0:
        regular_cap = max(0, max_examples - len(safety_rows))
        counts["max_examples_cap"] += max(0, len(regular_rows) - regular_cap)
        regular_rows = regular_rows[:regular_cap]
    filtered = safety_rows + regular_rows
    train, evaluation = split_by_tree(
        filtered, float(data_cfg["eval_fraction"]), int(data_cfg["seed"])
    )
    for row in train:
        row["split"] = "train"
    for row in evaluation:
        row["split"] = "eval"
    train_path, eval_path = Path(data_cfg["train_path"]), Path(data_cfg["eval_path"])
    train_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    train_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train), encoding="utf-8"
    )
    eval_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in evaluation), encoding="utf-8"
    )
    stats = {
        "dataset_id": data_cfg.get("dataset_id", data_cfg.get("input_jsonl")),
        "dataset_revision": data_cfg.get("dataset_revision"),
        "raw_pairs": len(raw),
        "accepted_before_cap": eligible_count,
        "selected_pairs": len(filtered),
        "train_pairs": len(train),
        "eval_pairs": len(evaluation),
        "removed_by_reason": dict(counts),
        "seed": int(data_cfg["seed"]),
    }
    stats_path = train_path.parent / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    """Build SFT train/eval JSONL files from a YAML config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/finetune_phi35.yaml"))
    args = parser.parse_args()
    build_data(args.config)


if __name__ == "__main__":
    main()
