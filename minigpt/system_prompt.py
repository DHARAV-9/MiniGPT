"""Load the shared behavior prompt and resolve the configured base model identifier."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_system_prompt(
    prompt_path: str | Path = ROOT_DIR / "configs/system_prompt.txt",
    base_model_path: str | Path = ROOT_DIR / "configs/base_model.txt",
) -> str:
    """Read the system prompt and substitute the honest configured base-model ID."""
    template = Path(prompt_path).read_text(encoding="utf-8").strip()
    base_model = Path(base_model_path).read_text(encoding="utf-8").strip()
    if not base_model:
        raise ValueError(f"Base model identifier is empty in {base_model_path}")
    return template.replace("{BASE_MODEL}", base_model)
