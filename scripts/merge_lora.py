"""Merge a trained PEFT adapter and export full safetensors weights."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def merge_adapter(
    base_model: str,
    adapter_path: Path,
    output_dir: Path,
    evaluation_path: Path,
    revision: str = "main",
) -> None:
    """Require passing evaluation, then merge LoRA into safetensors weights."""
    if not evaluation_path.is_file():
        raise FileNotFoundError(f"Evaluation report not found: {evaluation_path}")
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if not evaluation.get("acceptance", {}).get("passed", False):
        raise ValueError("Refusing to merge before all release evaluation gates pass.")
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
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    merged = model.merge_and_unload(safe_merge=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model, revision=revision, trust_remote_code=False
    )
    tokenizer.save_pretrained(output_dir)
    license_src = ROOT_DIR / "model_assets" / "QWEN_APACHE-2.0-LICENSE.txt"
    shutil.copyfile(license_src, output_dir / "LICENSE")
    asset_dir = output_dir / "model_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(license_src, asset_dir / license_src.name)
    sources_src = ROOT_DIR / "DATA_SOURCES.md"
    shutil.copyfile(sources_src, output_dir / "DATA_SOURCES.md")
    shutil.copyfile(evaluation_path, output_dir / "evaluation.json")
    config_src = ROOT_DIR / "configs" / "finetune_qwen_coder.yaml"
    shutil.copyfile(config_src, output_dir / "finetune_qwen_coder.yaml")
    card_src = ROOT_DIR / "MODEL_CARD.md"
    shutil.copyfile(card_src, output_dir / "MODEL_CARD.md")
    shutil.copyfile(card_src, output_dir / "README.md")
    print(f"Merged safetensors model written to {output_dir}")


def main() -> None:
    """Merge an adapter with its base model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/qwen-coder-reduced-overrefusal")
    )
    args = parser.parse_args()
    merge_adapter(
        args.base_model, args.adapter, args.output_dir, args.evaluation, args.revision
    )


if __name__ == "__main__":
    main()
