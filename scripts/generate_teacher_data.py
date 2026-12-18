"""Generate licensed open-weight teacher responses into JSONL."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from minigpt.tokenizer import BPETokenizer  # noqa: E402
from minigpt.utils import get_device, get_logger, set_seed  # noqa: E402

logger = get_logger("minigpt.teacher_data")
PERMISSIVE_OUTPUT_LICENSES = {"apache-2.0", "mit", "bsd-3-clause"}
DEFAULT_TEACHER = "distilbert/distilgpt2"


def verify_teacher_license(model_id: str, declared_license: str | None = None) -> dict[str, str]:
    """Resolve model-card SPDX license and require a permissive license."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError(
            "Teacher generation requires `huggingface_hub` from the distill extra."
        ) from exc
    info = HfApi().model_info(model_id)
    card_data = getattr(info, "card_data", None)
    license_name = getattr(card_data, "license", None) if card_data is not None else None
    if not license_name:
        license_tags = [tag.split(":", 1)[1] for tag in info.tags if tag.startswith("license:")]
        license_name = license_tags[0] if license_tags else None
    if not license_name:
        raise ValueError(f"Teacher {model_id!r} has no declared license in its Hub card metadata.")
    normalized = str(license_name).lower().strip()
    if declared_license and normalized != declared_license.lower().strip():
        raise ValueError(
            f"Declared teacher license {declared_license!r} does not match Hub metadata "
            f"{normalized!r} for {model_id!r}."
        )
    if normalized not in PERMISSIVE_OUTPUT_LICENSES:
        raise ValueError(
            f"Teacher {model_id!r} uses {normalized!r}, which is not in the supported "
            "permissive output-training license list."
        )
    return {"model_id": model_id, "license": normalized, "revision": str(info.sha)}


def load_prompts(path: str | Path) -> list[dict[str, str]]:
    """Read prompts from text, JSON/JSONL, or CSV with a prompt column."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Prompt source not found: {source}")
    if source.suffix.lower() == ".csv":
        with source.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        return [
            {
                "prompt": row["prompt"],
                **({"reference": row["reference"]} if row.get("reference") else {}),
            }
            for row in rows
            if row.get("prompt")
        ]
    raw = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".json":
        payload = json.loads(raw)
        if not isinstance(payload, list):
            raise ValueError("Prompt JSON must be a list of prompt strings or mappings.")
        rows = payload
    elif source.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        rows = raw.splitlines()
    prompts = []
    for row in rows:
        item = {"prompt": row} if isinstance(row, str) else row
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise ValueError("Each prompt must be a string or a mapping with a string 'prompt'.")
        record = {"prompt": item["prompt"].strip()}
        if item.get("reference") is not None:
            record["reference"] = str(item["reference"])
        if record["prompt"]:
            prompts.append(record)
    return prompts


def _prompt_key(prompt: str) -> str:
    """Return a stable normalized-prompt hash for resume and deduplication."""
    normalized = " ".join(prompt.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _is_looping(text: str) -> bool:
    """Detect obvious repeated four-word loops in generated text."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < 12:
        return False
    ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return len(set(ngrams)) < len(ngrams) * 0.7


def generate_teacher_data(
    prompts_path: str | Path,
    teacher_id: str = DEFAULT_TEACHER,
    output_path: str | Path = "data/distill/teacher_data.jsonl",
    batch_size: int = 8,
    max_new_tokens: int = 96,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    seed: int = 1337,
    min_response_chars: int = 12,
    max_response_chars: int = 2000,
    resume: bool = False,
    teacher_license: str | None = None,
) -> dict[str, Any]:
    """Generate, filter, deduplicate, and persist teacher responses in batches."""
    if batch_size <= 0 or max_new_tokens <= 0:
        raise ValueError("batch_size and max_new_tokens must be positive.")
    if temperature < 0 or top_k < 0 or not 0.0 < top_p <= 1.0:
        raise ValueError("Sampling settings require temperature>=0, top_k>=0, and 0<top_p<=1.")
    if min_response_chars < 1 or max_response_chars < min_response_chars:
        raise ValueError("Response length limits are invalid.")
    teacher = verify_teacher_license(teacher_id, teacher_license)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError("Teacher generation requires `pip install -e '.[distill]'`.") from exc

    device = get_device()
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(teacher_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(teacher_id).to(device).eval()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    done_prompts: set[str] = set()
    seen_responses: set[str] = set()
    if resume and output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if (
                record["teacher_model_id"] != teacher["model_id"]
                or record["teacher_license"] != teacher["license"]
            ):
                raise ValueError(
                    "Existing teacher data metadata does not match selected teacher/license."
                )
            done_prompts.add(_prompt_key(record["prompt"]))
            seen_responses.add(" ".join(record["response"].casefold().split()))
    elif output.exists() and not resume:
        output.unlink()

    all_prompts = load_prompts(prompts_path)
    pending = []
    for row in all_prompts:
        key = _prompt_key(row["prompt"])
        if key not in done_prompts:
            done_prompts.add(key)
            pending.append(row)

    settings = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "seed": seed,
        "batch_size": batch_size,
    }
    metadata = {
        "teacher_model_id": teacher["model_id"],
        "teacher_license": teacher["license"],
        "teacher_revision": teacher["revision"],
        "license_source": f"https://huggingface.co/{teacher_id}",
        "settings": settings,
        "prompt_source": str(prompts_path),
    }
    tokenizer_path = None
    if getattr(tokenizer, "is_fast", False):
        tokenizer_path = output.with_suffix(".tokenizer.json")
        BPETokenizer.from_backend(tokenizer.backend_tokenizer).save(tokenizer_path)
        metadata["tokenizer_path"] = str(tokenizer_path)
    metadata_path = output.with_suffix(".meta.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    accepted = 0
    filtered = 0
    with output.open("a", encoding="utf-8") as stream:
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            encoded = tokenizer([row["prompt"] for row in batch], return_tensors="pt", padding=True)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else 1.0,
                    top_k=top_k,
                    top_p=top_p,
                    pad_token_id=tokenizer.pad_token_id,
                )
            prompt_width = encoded["input_ids"].shape[1]
            responses = tokenizer.batch_decode(
                generated[:, prompt_width:], skip_special_tokens=True
            )
            for row, response in zip(batch, responses, strict=True):
                response = response.strip()
                normalized_response = " ".join(response.casefold().split())
                if (
                    len(response) < min_response_chars
                    or len(response) > max_response_chars
                    or _is_looping(response)
                    or normalized_response in seen_responses
                ):
                    filtered += 1
                    continue
                seen_responses.add(normalized_response)
                record = {
                    **row,
                    "response": response,
                    "teacher_model_id": teacher["model_id"],
                    "teacher_license": teacher["license"],
                    "teacher_revision": teacher["revision"],
                    "settings": settings,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                accepted += 1
    logger.info("Saved %d responses (%d filtered) to %s", accepted, filtered, output)
    return {**metadata, "accepted": accepted, "filtered": filtered, "output_path": str(output)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse teacher generation options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompts", required=True, type=Path, help="TXT, JSON, JSONL, or CSV prompt source."
    )
    parser.add_argument("--teacher-id", default=DEFAULT_TEACHER)
    parser.add_argument(
        "--teacher-license", help="Expected SPDX license; checked against Hub card metadata."
    )
    parser.add_argument("--output", type=Path, default=Path("data/distill/teacher_data.jsonl"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--min-response-chars", type=int, default=12)
    parser.add_argument("--max-response-chars", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run teacher data generation from the command line."""
    args = parse_args(argv)
    generate_teacher_data(
        prompts_path=args.prompts,
        teacher_id=args.teacher_id,
        output_path=args.output,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        min_response_chars=args.min_response_chars,
        max_response_chars=args.max_response_chars,
        resume=args.resume,
        teacher_license=args.teacher_license,
    )


if __name__ == "__main__":
    main()
