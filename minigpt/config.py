"""Configuration dataclasses and YAML loader with validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")

VALID_DTYPES = {"float32", "float16", "bfloat16"}
VALID_TOKENIZERS = {"char", "bpe"}


@dataclass
class GPTConfig:
    """Model architecture hyperparameters."""

    vocab_size: int = 65
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    bias: bool = False
    tie_weights: bool = True
    use_sdpa: bool = True
    use_rope: bool = False
    use_rmsnorm: bool = False
    rope_base: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be > 0, got {self.vocab_size}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {self.block_size}")
        if self.n_layer <= 0:
            raise ValueError(f"n_layer must be > 0, got {self.n_layer}")
        if self.n_head <= 0:
            raise ValueError(f"n_head must be > 0, got {self.n_head}")
        if self.n_embd <= 0:
            raise ValueError(f"n_embd must be > 0, got {self.n_embd}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if self.use_rope and (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError("RoPE requires an even head dimension (n_embd / n_head).")
        if self.rope_base <= 0:
            raise ValueError(f"rope_base must be > 0, got {self.rope_base}")
        if self.norm_eps <= 0:
            raise ValueError(f"norm_eps must be > 0, got {self.norm_eps}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")


@dataclass
class TrainConfig:
    """Training loop and optimizer hyperparameters."""

    batch_size: int = 64
    grad_accum_steps: int = 1
    max_steps: int = 5000
    learning_rate: float = 3.0e-4
    min_lr: float = 3.0e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    compile: bool = False
    eval_interval: int = 250
    eval_iters: int = 100
    seed: int = 1337

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")
        if self.grad_accum_steps <= 0:
            raise ValueError(f"grad_accum_steps must be > 0, got {self.grad_accum_steps}")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {self.max_steps}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.min_lr < 0 or self.min_lr > self.learning_rate:
            raise ValueError(
                f"min_lr ({self.min_lr}) must be in [0, learning_rate ({self.learning_rate})]"
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if not (0.0 < self.beta1 < 1.0):
            raise ValueError(f"beta1 must be in (0.0, 1.0), got {self.beta1}")
        if not (0.0 < self.beta2 < 1.0):
            raise ValueError(f"beta2 must be in (0.0, 1.0), got {self.beta2}")
        if self.grad_clip < 0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")
        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(VALID_DTYPES)}, got '{self.dtype}'")
        if self.eval_interval <= 0:
            raise ValueError(f"eval_interval must be > 0, got {self.eval_interval}")
        if self.eval_iters <= 0:
            raise ValueError(f"eval_iters must be > 0, got {self.eval_iters}")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")


@dataclass
class DataConfig:
    """Dataset and tokenizer configuration."""

    path: str = "data/processed"
    tokenizer: str = "char"
    bpe_vocab_size: int = 4096

    def __post_init__(self) -> None:
        if not self.path or not self.path.strip():
            raise ValueError("data.path must be a non-empty path string")
        if self.tokenizer not in VALID_TOKENIZERS:
            raise ValueError(
                f"tokenizer must be one of {sorted(VALID_TOKENIZERS)}, got '{self.tokenizer}'"
            )
        if not 4096 <= self.bpe_vocab_size <= 8192:
            raise ValueError(
                f"bpe_vocab_size must be between 4096 and 8192, got {self.bpe_vocab_size}"
            )


@dataclass
class SampleConfig:
    """Text generation / sampling configuration."""

    max_new_tokens: int = 300
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 1.0

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {self.max_new_tokens}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")


def _build_section(cls: type[T], raw: dict[str, Any] | None, section_name: str) -> T:
    """Construct and validate a config dataclass section from a dictionary."""
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(f"Config section '{section_name}' must be a mapping, got {type(raw)}")
    valid_keys = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown_keys = set(raw.keys()) - valid_keys
    if unknown_keys:
        raise ValueError(f"Unknown config key(s) in '{section_name}': {sorted(unknown_keys)}")
    return cls(**raw)


@dataclass
class Config:
    """Top-level MiniGPT configuration container."""

    model: GPTConfig = field(default_factory=GPTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sample: SampleConfig = field(default_factory=SampleConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        """Build a validated Config from a nested dictionary."""
        if not isinstance(raw, dict):
            raise ValueError(f"Top-level config must be a mapping, got {type(raw)}")
        valid_sections = {"model", "train", "data", "sample"}
        unknown_sections = set(raw.keys()) - valid_sections
        if unknown_sections:
            raise ValueError(f"Unknown top-level config section(s): {sorted(unknown_sections)}")
        return cls(
            model=_build_section(GPTConfig, raw.get("model"), "model"),
            train=_build_section(TrainConfig, raw.get("train"), "train"),
            data=_build_section(DataConfig, raw.get("data"), "data"),
            sample=_build_section(SampleConfig, raw.get("sample"), "sample"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load and validate configuration from a YAML file."""
        config_path = Path(path)
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if raw is None:
            raw = {}
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the configuration to a plain nested dictionary."""
        return asdict(self)


def load_config(path: str | Path) -> Config:
    """Load and validate a MiniGPT Config from a YAML file path."""
    return Config.from_yaml(path)
