"""Command-line text generation from a MiniGPT checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from minigpt.config import GPTConfig
from minigpt.model.gpt import GPT
from minigpt.tokenizer import CharTokenizer, Tokenizer, load_tokenizer
from minigpt.utils import get_device, get_logger, set_seed

logger = get_logger("minigpt.generate")


def _load_checkpoint(path: Path, device: torch.device) -> tuple[GPT, dict[str, Any]]:
    """Load model weights and metadata from a training checkpoint."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a mapping with model state and config.")
    state = payload.get("model_state_dict", payload.get("model"))
    if state is None and all(isinstance(value, torch.Tensor) for value in payload.values()):
        state = payload
    if not isinstance(state, dict):
        raise ValueError("Checkpoint is missing model_state_dict.")
    raw_config = payload.get("config")
    if hasattr(raw_config, "model"):
        raw_config = raw_config.model
    elif isinstance(raw_config, dict) and "model" in raw_config:
        raw_config = raw_config["model"]
    if hasattr(raw_config, "__dataclass_fields__"):
        config = GPTConfig(
            **{key: getattr(raw_config, key) for key in GPTConfig.__dataclass_fields__}
        )
    elif isinstance(raw_config, dict):
        config = GPTConfig(**raw_config)
    else:
        raise ValueError("Checkpoint is missing a GPT model config.")
    model = GPT(config)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, payload


def _resolve_tokenizer(
    checkpoint: Path, payload: dict[str, Any], tokenizer_path: str | None
) -> Tokenizer:
    """Find and load the tokenizer associated with the checkpoint."""
    candidates: list[Path] = []
    if tokenizer_path:
        candidates.append(Path(tokenizer_path))
    saved_path = payload.get("tokenizer_path")
    if isinstance(saved_path, str):
        saved = Path(saved_path)
        candidates.extend((saved, checkpoint.parent / saved))
    candidates.extend((checkpoint.parent / "tokenizer.json", Path("data/processed/tokenizer.json")))
    for candidate in candidates:
        if candidate.is_file():
            return load_tokenizer(candidate)
    raise FileNotFoundError(
        "Tokenizer not found. Pass --tokenizer or save tokenizer_path in the checkpoint."
    )


def _prompt_text(prompt: str, prompt_file: str | None) -> str:
    """Return literal prompt text or UTF-8 contents from a prompt file."""
    if prompt_file:
        return Path(prompt_file).read_text(encoding="utf-8")
    return prompt


def _generate_once(
    model: GPT,
    tokenizer: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
) -> str:
    """Generate text for one prompt, skipping out-of-vocabulary characters."""
    if isinstance(tokenizer, CharTokenizer):
        unknown = tokenizer.find_unknown_chars(prompt)
        if unknown:
            logger.warning("Prompt has out-of-vocabulary characters; skipping them: %s", unknown)
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    generated = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    return tokenizer.decode(generated[0].tolist())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse generation command-line arguments."""
    parser = argparse.ArgumentParser(description="Generate text from a MiniGPT checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path.")
    parser.add_argument("--prompt", default="", help="Literal starting prompt.")
    parser.add_argument("--prompt-file", help="Read the starting prompt from a UTF-8 file.")
    parser.add_argument(
        "--tokenizer", help="Tokenizer JSON path (optional if checkpoint records it)."
    )
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--interactive", action="store_true", help="Read prompts until 'quit'.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load a checkpoint and generate from one or more prompts."""
    args = parse_args(argv)
    if args.max_new_tokens < 0 or args.temperature < 0 or args.top_k < 0:
        raise ValueError("max_new_tokens, temperature, and top_k must be non-negative.")
    if not 0.0 < args.top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1].")
    set_seed(args.seed)
    device = get_device()
    model, payload = _load_checkpoint(Path(args.checkpoint), device)
    tokenizer = _resolve_tokenizer(Path(args.checkpoint), payload, args.tokenizer)

    def emit(prompt: str) -> None:
        print(
            _generate_once(
                model,
                tokenizer,
                prompt,
                device,
                args.max_new_tokens,
                args.temperature,
                args.top_k,
                args.top_p,
            )
        )

    if args.interactive:
        logger.info("Interactive generation on %s; enter 'quit' to exit.", device)
        while True:
            try:
                prompt = input("Prompt> ")
            except EOFError:
                break
            if prompt.strip().lower() in {"quit", "exit"}:
                break
            emit(prompt)
    else:
        emit(_prompt_text(args.prompt, args.prompt_file))


if __name__ == "__main__":
    main()
