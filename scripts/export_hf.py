"""Export a compatible MiniGPT checkpoint to Hugging Face GPT-2 format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from minigpt.config import Config  # noqa: E402


def export_checkpoint(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    model_card_template: str | Path = "docs/HF_MODEL_CARD_TEMPLATE.md",
) -> Path:
    """Map MiniGPT learned-position weights into a Transformers GPT-2 model."""
    try:
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError as exc:
        raise ImportError("Install the export extra with `pip install -e '.[export]'`.") from exc

    checkpoint_path = Path(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = Config.from_dict(payload["config"])
    model_config = config.model
    if model_config.use_rope or model_config.use_rmsnorm:
        raise ValueError("HF GPT-2 export supports learned positions and LayerNorm only.")
    hf_config = GPT2Config(
        vocab_size=model_config.vocab_size,
        n_positions=model_config.block_size,
        n_ctx=model_config.block_size,
        n_embd=model_config.n_embd,
        n_layer=model_config.n_layer,
        n_head=model_config.n_head,
        embd_pdrop=model_config.dropout,
        resid_pdrop=model_config.dropout,
        attn_pdrop=model_config.dropout,
        layer_norm_epsilon=model_config.norm_eps,
        activation_function="gelu",
        tie_word_embeddings=model_config.tie_weights,
        bos_token_id=None,
        eos_token_id=None,
        use_cache=False,
    )
    hf_model = GPT2LMHeadModel(hf_config)
    source: dict[str, torch.Tensor] = payload["model_state_dict"]
    mapped: dict[str, torch.Tensor] = {}
    mapped["transformer.wte.weight"] = source["token_embedding.weight"]
    mapped["transformer.wpe.weight"] = source["position_embedding.weight"]
    mapped["transformer.ln_f.weight"] = source["final_norm.weight"]
    if "final_norm.bias" in source:
        mapped["transformer.ln_f.bias"] = source["final_norm.bias"]
    else:
        mapped["transformer.ln_f.bias"] = torch.zeros_like(source["final_norm.weight"])
    if not model_config.tie_weights:
        mapped["lm_head.weight"] = source["lm_head.weight"]

    def map_linear(source_name: str, target_name: str) -> None:
        """Map torch.nn.Linear weights to Hugging Face Conv1D layout."""
        mapped[f"{target_name}.weight"] = source[f"{source_name}.weight"].T.contiguous()
        bias_name = f"{source_name}.bias"
        target_bias = f"{target_name}.bias"
        if bias_name in source:
            mapped[target_bias] = source[bias_name]
        else:
            reference = hf_model.state_dict()[target_bias]
            mapped[target_bias] = torch.zeros_like(reference)

    for index in range(model_config.n_layer):
        src = f"blocks.{index}"
        dst = f"transformer.h.{index}"
        for source_norm, target_norm in (("ln1", "ln_1"), ("ln2", "ln_2")):
            mapped[f"{dst}.{target_norm}.weight"] = source[f"{src}.{source_norm}.weight"]
            bias_key = f"{src}.{source_norm}.bias"
            mapped[f"{dst}.{target_norm}.bias"] = (
                source[bias_key]
                if bias_key in source
                else torch.zeros_like(hf_model.state_dict()[f"{dst}.{target_norm}.bias"])
            )
        map_linear(f"{src}.attn.qkv", f"{dst}.attn.c_attn")
        map_linear(f"{src}.attn.proj", f"{dst}.attn.c_proj")
        map_linear(f"{src}.mlp.fc_in", f"{dst}.mlp.c_fc")
        map_linear(f"{src}.mlp.fc_out", f"{dst}.mlp.c_proj")

    target_state = hf_model.state_dict()
    target_state.update(mapped)
    hf_model.load_state_dict(target_state)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(output_dir, safe_serialization=True)
    template = Path(model_card_template).read_text(encoding="utf-8")
    rendered = template.replace("{{VOCAB_SIZE}}", str(model_config.vocab_size))
    rendered = rendered.replace("{{LAYERS}}", str(model_config.n_layer))
    rendered = rendered.replace("{{HEADS}}", str(model_config.n_head))
    rendered = rendered.replace("{{EMBEDDING_DIM}}", str(model_config.n_embd))
    (output_dir / "README.md").write_text(rendered, encoding="utf-8")
    return output_dir


def main(argv: list[str] | None = None) -> None:
    """Parse export command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument(
        "--model_card_template", type=Path, default=Path("docs/HF_MODEL_CARD_TEMPLATE.md")
    )
    args = parser.parse_args(argv)
    print(export_checkpoint(args.checkpoint, args.output_dir, args.model_card_template))


if __name__ == "__main__":
    main()
