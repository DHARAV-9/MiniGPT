"""QLoRA supervised fine-tuning entry point for the selected code model."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import yaml

from minigpt.system_prompt import load_system_prompt


def load_training_data(
    path: str | Path,
    system_prompt_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Read JSONL prompt/response rows and convert them to TRL chat pairs."""
    rows = []
    default_system = (
        load_system_prompt(system_prompt_path) if system_prompt_path else load_system_prompt()
    )
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        system = str(row.get("system", default_system))
        messages = [{"role": "system", "content": system}]
        messages.extend(row.get("history", []))
        messages.append({"role": "user", "content": row["prompt"]})
        rows.append(
            {
                "prompt": messages,
                "completion": [{"role": "assistant", "content": row["response"]}],
            }
        )
    if not rows:
        raise ValueError(f"No SFT rows found in {path}.")
    return rows


def train(config_path: str | Path, resume_from_checkpoint: str | None = None) -> dict[str, Any]:
    """Run TRL SFT with LoRA/QLoRA and save the adapter plus audit config."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA training requires a CUDA GPU. Use a Colab/Kaggle T4 (16 GB VRAM) "
            "or a larger NVIDIA GPU; "
            "this host has no CUDA device."
        )
    try:
        from datasets import Dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise ImportError(
            "Install fine-tuning dependencies with `pip install -e '.[finetune]'`."
        ) from exc

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    model_cfg, data_cfg, train_cfg = config["model"], config["data"], config["training"]
    if model_cfg["load_in_4bit"]:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16 if train_cfg["fp16"] else torch.bfloat16,
        )
    else:
        quant_config = None
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model"],
        revision=model_cfg["base_revision"],
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
        attn_implementation=model_cfg["attn_implementation"],
        quantization_config=quant_config,
        torch_dtype=torch.float16 if train_cfg["fp16"] else torch.bfloat16,
        device_map={"": 0},
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["base_model"],
        revision=model_cfg["base_revision"],
        trust_remote_code=bool(model_cfg["trust_remote_code"]),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model.config.use_cache = False
    if train_cfg["gradient_checkpointing"]:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    lora_config = LoraConfig(
        r=int(model_cfg["lora_rank"]),
        lora_alpha=int(model_cfg["lora_alpha"]),
        lora_dropout=float(model_cfg["lora_dropout"]),
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    train_rows = load_training_data(data_cfg["train_path"], data_cfg.get("system_prompt_path"))
    eval_rows = load_training_data(data_cfg["eval_path"], data_cfg.get("system_prompt_path"))
    args = SFTConfig(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=float(train_cfg["num_train_epochs"]),
        learning_rate=float(train_cfg["learning_rate"]),
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(train_cfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        gradient_checkpointing=bool(train_cfg["gradient_checkpointing"]),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        warmup_steps=int(train_cfg["warmup_steps"]),
        optim=train_cfg["optimizer"],
        weight_decay=float(train_cfg["weight_decay"]),
        logging_steps=int(train_cfg["logging_steps"]),
        save_total_limit=int(train_cfg["save_total_limit"]),
        save_strategy="epoch",
        eval_strategy="epoch",
        fp16=bool(train_cfg["fp16"]),
        bf16=bool(train_cfg["bf16"]),
        max_length=int(model_cfg["max_length"]),
        completion_only_loss=True,
        packing=False,
        report_to="none",
        seed=int(data_cfg["seed"]),
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(eval_rows),
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    output_dir = Path(train_cfg["output_dir"])
    trainer.save_model(str(output_dir / "adapter"))
    tokenizer.save_pretrained(output_dir / "adapter")
    shutil.copyfile(config_path, output_dir / "finetune_config.yaml")
    run = {
        "base_model": model_cfg["base_model"],
        "base_revision": model_cfg["base_revision"],
        "base_license": model_cfg["license"],
        "training_dataset": data_cfg["dataset_id"],
        "training_dataset_revision": data_cfg["dataset_revision"],
        "train_examples": len(train_rows),
        "eval_examples": len(eval_rows),
        "train_metrics": result.metrics,
        "eval_metrics": trainer.evaluate(),
    }
    (output_dir / "run_metrics.json").write_text(
        json.dumps(run, indent=2, default=str), encoding="utf-8"
    )
    return run


def main() -> None:
    """Train an adapter from a YAML file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/finetune_qwen_coder.yaml"))
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args()
    print(json.dumps(train(args.config, args.resume_from_checkpoint), indent=2, default=str))


if __name__ == "__main__":
    main()
