"""Score baseline, distilled student, and teacher on held-out teacher prompts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from minigpt.config import GPTConfig  # noqa: E402
from minigpt.distill import DistillationSettings, read_records  # noqa: E402
from minigpt.model.gpt import GPT  # noqa: E402
from minigpt.tokenizer import load_tokenizer  # noqa: E402
from minigpt.utils import get_device  # noqa: E402


def score_minigpt(checkpoint: str | Path, rows, tokenizer, device) -> float:
    """Return mean held-out response token loss for a MiniGPT checkpoint."""
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    config = GPTConfig(**payload["config"])
    model = GPT(config).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    values = []
    with torch.no_grad():
        for row in rows:
            prompt_ids = tokenizer.encode(row["prompt"])
            response_ids = tokenizer.encode(row["response"])
            ids = (prompt_ids + response_ids)[-(config.block_size + 1) :]
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            start = max(0, len(prompt_ids) - (len(prompt_ids) + len(response_ids) - len(ids)) - 1)
            logits = model(x)[0]
            values.append(
                float(
                    F.cross_entropy(
                        logits[:, start:, :].reshape(-1, config.vocab_size),
                        y[:, start:].reshape(-1),
                    )
                )
            )
    return sum(values) / len(values)


def score_teacher(teacher_id: str, rows, device) -> float:
    """Return held-out teacher response loss in the teacher's own token space."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(teacher_id)
    model = AutoModelForCausalLM.from_pretrained(teacher_id).to(device).eval()
    values = []
    with torch.no_grad():
        for row in rows:
            prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            response_ids = tokenizer.encode(row["response"], add_special_tokens=False)
            ids = (prompt_ids + response_ids)[-int(model.config.max_position_embeddings) :]
            prompt_kept = min(len(prompt_ids), len(ids))
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            logits = model(input_ids=x).logits
            start = max(0, prompt_kept - 1)
            values.append(
                float(
                    F.cross_entropy(
                        logits[:, start:, :].reshape(-1, logits.size(-1)), y[:, start:].reshape(-1)
                    )
                )
            )
    return sum(values) / len(values)


def main() -> None:
    """Write a CSV comparison with token-space caveats recorded."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--distilled", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/distillation.csv"))
    args = parser.parse_args()
    settings = DistillationSettings.load(args.config)
    rows = read_records(settings.data_path)
    _, val = __import__("minigpt.distill", fromlist=["_records_split"])._records_split(
        rows, settings.validation_fraction, settings.seed
    )
    if not val:
        raise ValueError(
            "Evaluation requires a non-empty held-out split; use at least two records."
        )
    device = get_device()
    tokenizer = load_tokenizer(settings.tokenizer_path) if settings.tokenizer_path else None
    if tokenizer is None:
        raise ValueError("MiniGPT evaluation requires tokenizer_path.")
    metrics = [
        {
            "model": "baseline_student",
            "response_loss": score_minigpt(args.baseline, val, tokenizer, device),
        },
        {
            "model": "distilled_student",
            "response_loss": score_minigpt(args.distilled, val, tokenizer, device),
        },
        {"model": "teacher", "response_loss": score_teacher(settings.teacher_id, val, device)},
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["model", "response_loss", "perplexity", "exact_match"]
        )
        writer.writeheader()
        for row in metrics:
            loss = row["response_loss"]
            writer.writerow(
                {**row, "perplexity": math.exp(min(loss, 50)), "exact_match": "not_applicable"}
            )
    print(
        json.dumps(
            {"heldout_records": len(val), "metrics": metrics, "output": str(args.output)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
