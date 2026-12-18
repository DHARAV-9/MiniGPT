"""Sequence and top-k logit distillation for MiniGPT and PEFT students."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.nn import functional as F

from minigpt.config import load_config
from minigpt.model.gpt import GPT
from minigpt.tokenizer import Tokenizer, load_tokenizer
from minigpt.utils import get_device, get_logger, set_seed

logger = get_logger("minigpt.distill")


@dataclass
class DistillationSettings:
    """Validated distillation run settings."""

    mode: str
    alpha: float
    temperature: float
    teacher_id: str
    teacher_license: str
    student_type: str
    student_config: str
    tokenizer_path: str | None = None
    teacher_top_k: int = 64
    max_steps: int = 100
    learning_rate: float = 0.0003
    batch_size: int = 4
    grad_clip: float = 1.0
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    validation_fraction: float = 0.1
    seed: int = 1337
    data_path: str = "data/distill/teacher_data.jsonl"
    output_dir: str = "checkpoints/distill"

    @classmethod
    def load(cls, path: str | Path) -> DistillationSettings:
        """Load distillation settings from YAML."""
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        raw = payload.get("distill", payload)
        allowed = set(cls.__dataclass_fields__)
        extra = set(raw) - allowed
        if extra:
            raise ValueError(f"Unknown distill config key(s): {sorted(extra)}")
        settings = cls(**raw)
        settings.validate()
        return settings

    def validate(self) -> None:
        """Reject unsupported or invalid distillation settings."""
        if self.mode not in {"sequence", "logit"}:
            raise ValueError("distill.mode must be 'sequence' or 'logit'.")
        if not 0 <= self.alpha <= 1:
            raise ValueError("distill.alpha must be in [0, 1].")
        if self.temperature <= 0:
            raise ValueError("distill.temperature must be > 0.")
        if not self.teacher_id or not self.teacher_license:
            raise ValueError("teacher_id and teacher_license are required for audit metadata.")
        if self.student_type not in {"minigpt", "hf_lora"}:
            raise ValueError("student_type must be 'minigpt' or 'hf_lora'.")
        if self.teacher_top_k <= 0 or self.max_steps <= 0 or self.batch_size <= 0:
            raise ValueError("teacher_top_k, max_steps, and batch_size must be positive.")
        if not 0 <= self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0, 1).")
        if self.grad_clip < 0 or self.lora_rank <= 0 or self.lora_alpha <= 0:
            raise ValueError("grad_clip must be nonnegative; LoRA rank and alpha must be positive.")
        if not 0 <= self.lora_dropout < 1:
            raise ValueError("lora_dropout must be in [0, 1).")


def assert_tokenizers_match(student: Any, teacher: Any) -> None:
    """Require exact token-to-ID equality before comparing vocabulary logits."""
    student_vocab = student.get_vocab() if hasattr(student, "get_vocab") else None
    teacher_vocab = teacher.get_vocab() if hasattr(teacher, "get_vocab") else None
    if student_vocab is None or teacher_vocab is None or student_vocab != teacher_vocab:
        raise ValueError(
            "Logit distillation requires student and teacher to share an identical tokenizer "
            "(same token strings and IDs). Configure student.tokenizer_path from the teacher."
        )


def masked_sequence_tensors(
    tokenizer: Tokenizer, prompt: str, response: str, block_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode prompt/response; mask prompt targets and return input, target, mask [1,T]."""
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(response)
    ids = prompt_ids + response_ids
    if len(ids) < 2:
        raise ValueError("Prompt and response must encode to at least two tokens.")
    # Keep the response and as much prompt context as fits in the model window.
    ids = ids[-(block_size + 1) :]
    inputs = ids[:-1]
    targets = ids[1:]
    response_start = max(0, len(prompt_ids) - (len(prompt_ids) + len(response_ids) - len(ids))) - 1
    response_start = max(0, min(response_start, len(targets)))
    mask = [False] * response_start + [True] * (len(targets) - response_start)
    return (
        torch.tensor([inputs], dtype=torch.long),
        torch.tensor([targets], dtype=torch.long),
        torch.tensor([mask], dtype=torch.bool),
    )


def sequence_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, response_mask: torch.Tensor
) -> torch.Tensor:
    """Cross entropy over response tokens only; tensors are [B,T,V], [B,T], [B,T]."""
    if not response_mask.any():
        raise ValueError("Response mask contains no trainable tokens.")
    selected_logits = logits[response_mask]
    selected_targets = targets[response_mask]
    return F.cross_entropy(selected_logits, selected_targets)


def topk_distillation_kl(
    student_logits: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Approximate KL on teacher's cached top-k support, with logits [B,T,K]."""
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    student_topk = student_logits.gather(-1, teacher_topk_ids)
    teacher_log_probs = F.log_softmax(teacher_topk_logits / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_topk / temperature, dim=-1)
    probs = teacher_log_probs.exp()
    return (probs * (teacher_log_probs - student_log_probs)).sum(-1).mean()


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read and minimally validate teacher JSONL records."""
    records = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records = [row for row in records if row.get("prompt") and row.get("response")]
    if not records:
        raise ValueError(f"No usable prompt/response records in {path}.")
    return records


def _load_student(settings: DistillationSettings, tokenizer: Any, device: torch.device):
    if settings.student_type == "minigpt":
        student_config = load_config(settings.student_config)
        student_config.model.vocab_size = tokenizer.vocab_size
        model = GPT(student_config.model).to(device)
        optimizer = model.configure_optimizer(student_config.train)
        return model, optimizer, student_config.model.block_size
    try:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise ImportError("HF LoRA student requires `pip install -e '.[distill]'`.") from exc
    model = AutoModelForCausalLM.from_pretrained(settings.student_config).to(device)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=settings.lora_rank,
            lora_alpha=settings.lora_alpha,
            lora_dropout=settings.lora_dropout,
        ),
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=settings.learning_rate,
    )
    return model, optimizer, int(model.config.max_position_embeddings)


def _records_split(records: list[dict[str, Any]], fraction: float, seed: int):
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(records), generator=generator).tolist()
    n_val = 0 if fraction == 0 or len(records) < 2 else max(1, int(len(records) * fraction))
    n_val = min(n_val, len(records) - 1)
    val_ids = set(order[:n_val])
    train = [record for index, record in enumerate(records) if index not in val_ids]
    val = [record for index, record in enumerate(records) if index in val_ids]
    return train or records, val


def _encode_record(tokenizer: Any, row: dict[str, Any], block_size: int, device: torch.device):
    x, y, mask = masked_sequence_tensors(tokenizer, row["prompt"], row["response"], block_size)
    return x.to(device), y.to(device), mask.to(device)


def _cached_teacher_topk(
    teacher: Any,
    teacher_tokenizer: Any,
    record: dict[str, Any],
    block_size: int,
    top_k: int,
    cache_dir: Path,
    device: torch.device,
):
    key = hashlib.sha256((record["prompt"] + "\0" + record["response"]).encode()).hexdigest()
    cache_path = cache_dir / f"{key}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location=device, weights_only=True)
        return cached["ids"], cached["logits"]
    x, _, mask = _encode_record(teacher_tokenizer, record, block_size, device)
    with torch.no_grad():
        teacher_logits = (
            teacher(input_ids=x).logits if not isinstance(teacher, GPT) else teacher(x)[0]
        )
    selected = teacher_logits[0][mask[0]]
    k = min(top_k, selected.size(-1))
    values, ids = selected.topk(k, dim=-1)
    payload = {"ids": ids.cpu(), "logits": values.cpu()}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return ids.to(device), values.to(device)


def run_distillation(config_path: str | Path) -> dict[str, Any]:
    """Run a measured distillation experiment described by YAML."""
    settings = DistillationSettings.load(config_path)
    set_seed(settings.seed)
    device = get_device()
    records = read_records(settings.data_path)
    teacher_id = records[0].get("teacher_model_id")
    teacher_license = records[0].get("teacher_license")
    if teacher_id != settings.teacher_id or teacher_license != settings.teacher_license:
        raise ValueError("Teacher id/license in data does not match distill config.")
    val_fraction = settings.validation_fraction
    train_records, val_records = _records_split(records, val_fraction, settings.seed)

    if settings.student_type == "hf_lora":
        from transformers import AutoTokenizer

        student_tokenizer = AutoTokenizer.from_pretrained(settings.student_config)
    else:
        if not settings.tokenizer_path:
            raise ValueError("MiniGPT distillation requires distill.tokenizer_path.")
        student_tokenizer = load_tokenizer(settings.tokenizer_path)
    model, optimizer, block_size = _load_student(settings, student_tokenizer, device)
    baseline_val_loss = evaluate_records(model, student_tokenizer, val_records, block_size, device)
    output_dir = Path(settings.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_checkpoint = output_dir / "baseline.pt"
    if settings.student_type == "minigpt":
        torch.save(
            {"model": model.state_dict(), "config": model.config.__dict__}, baseline_checkpoint
        )

    teacher = None
    teacher_tokenizer = None
    cache_dir = Path(settings.output_dir) / "teacher_logits"
    if settings.mode == "logit":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        teacher_tokenizer = AutoTokenizer.from_pretrained(settings.teacher_id)
        assert_tokenizers_match(student_tokenizer, teacher_tokenizer)
        teacher = AutoModelForCausalLM.from_pretrained(settings.teacher_id).to(device).eval()
        block_size = min(block_size, int(teacher.config.max_position_embeddings))

    model.train()
    started = time.perf_counter()
    losses: list[float] = []
    for step in range(settings.max_steps):
        batch_ids = torch.randint(len(train_records), (settings.batch_size,)).tolist()
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for record_id in batch_ids:
            row = train_records[record_id]
            x, y, mask = _encode_record(student_tokenizer, row, block_size, device)
            if settings.student_type == "minigpt":
                logits = model(x)[0]
            else:
                logits = model(input_ids=x).logits
            ce = sequence_cross_entropy(logits, y, mask)
            if settings.mode == "sequence":
                loss = ce
            else:
                assert teacher is not None and teacher_tokenizer is not None
                ids, teacher_logits = _cached_teacher_topk(
                    teacher,
                    teacher_tokenizer,
                    row,
                    block_size,
                    settings.teacher_top_k,
                    cache_dir,
                    device,
                )
                student_response_logits = logits[mask]
                kl = topk_distillation_kl(
                    student_response_logits.unsqueeze(0),
                    teacher_logits.unsqueeze(0),
                    ids.unsqueeze(0),
                    settings.temperature,
                )
                loss = settings.alpha * kl * settings.temperature**2 + (1 - settings.alpha) * ce
            (loss / settings.batch_size).backward()
            batch_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
        optimizer.step()
        losses.append(batch_loss / settings.batch_size)
        if step % max(1, settings.max_steps // 10) == 0:
            logger.info("step %d/%d loss %.4f", step + 1, settings.max_steps, losses[-1])

    elapsed = time.perf_counter() - started
    val_loss = evaluate_records(model, student_tokenizer, val_records, block_size, device)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "student.pt"
    if settings.student_type == "minigpt":
        torch.save({"model": model.state_dict(), "config": model.config.__dict__}, checkpoint)
    else:
        model.save_pretrained(output_dir / "adapter")
    metadata = {
        "mode": settings.mode,
        "student_type": settings.student_type,
        "teacher_model_id": settings.teacher_id,
        "teacher_license": settings.teacher_license,
        "teacher_revision": records[0].get("teacher_revision"),
        "alpha": settings.alpha,
        "temperature": settings.temperature,
        "teacher_top_k": settings.teacher_top_k if settings.mode == "logit" else None,
        "train_examples": len(train_records),
        "validation_examples": len(val_records),
        "steps": settings.max_steps,
        "elapsed_seconds": elapsed,
        "final_train_loss": losses[-1],
        "baseline_validation_loss": baseline_val_loss,
        "validation_loss": val_loss,
        "validation_perplexity": math.exp(min(val_loss, 50)),
        "device": str(device),
        "checkpoint": str(checkpoint),
        "baseline_checkpoint": (
            str(baseline_checkpoint) if settings.student_type == "minigpt" else None
        ),
    }
    (output_dir / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


@torch.no_grad()
def evaluate_records(
    model: Any, tokenizer: Any, records: list[dict[str, Any]], block_size: int, device: torch.device
) -> float:
    """Measure response-only token cross entropy over held-out records."""
    if not records:
        return float("nan")
    was_training = model.training
    model.eval()
    losses = []
    for row in records:
        x, y, mask = _encode_record(tokenizer, row, block_size, device)
        logits = model(x)[0] if isinstance(model, GPT) else model(input_ids=x).logits
        losses.append(float(sequence_cross_entropy(logits, y, mask)))
    model.train(was_training)
    return sum(losses) / len(losses)


def main() -> None:
    """Run distillation from a YAML file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run_distillation(args.config), indent=2))


if __name__ == "__main__":
    main()
