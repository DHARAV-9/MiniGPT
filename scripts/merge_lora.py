"""Merge a trained PEFT adapter and export full safetensors weights."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def merge_adapter(
    base_model: str, adapter_path: Path, output_dir: Path, revision: str = "main"
) -> None:
    """Merge LoRA into the base model and save a safetensors model directory."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install the fine-tuning extra: pip install -e '.[finetune]'.") from exc
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        revision=revision,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    merged = model.merge_and_unload(safe_merge=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=revision, trust_remote_code=True)
    tokenizer.save_pretrained(output_dir)
    license_src = ROOT_DIR / "model_assets" / "PHI-3.5-MINI-LICENSE.txt"
    shutil.copyfile(license_src, output_dir / "LICENSE")
    sources_src = ROOT_DIR / "DATA_SOURCES.md"
    shutil.copyfile(sources_src, output_dir / "DATA_SOURCES.md")
    card_src = ROOT_DIR / "MODEL_CARD.md"
    shutil.copyfile(card_src, output_dir / "MODEL_CARD.md")
    shutil.copyfile(card_src, output_dir / "README.md")
    print(f"Merged safetensors model written to {output_dir}")


def main() -> None:
    """Merge an adapter with its base model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="microsoft/Phi-3.5-mini-instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/phi35-reduced-overrefusal")
    )
    args = parser.parse_args()
    merge_adapter(args.base_model, args.adapter, args.output_dir, args.revision)


if __name__ == "__main__":
    main()
