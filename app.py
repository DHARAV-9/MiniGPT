"""Gradio interface for local MiniGPT checkpoints."""

from __future__ import annotations

from pathlib import Path

from minigpt.generate import _generate_once, _load_checkpoint, _resolve_tokenizer
from minigpt.utils import get_device, set_seed


def create_demo():
    """Build the prompt, sampling controls, checkpoint selector, and output UI."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("Install the demo extra with `pip install -e '.[demo]'`.") from exc

    checkpoints = sorted(Path("checkpoints").glob("*.pt"))
    choices = [str(path) for path in checkpoints]
    default = choices[0] if choices else None
    device = get_device()

    def generate(
        prompt: str,
        temperature: float,
        top_k: int,
        top_p: float,
        max_new_tokens: int,
        checkpoint_path: str | None,
    ) -> str:
        """Generate text with selected controls and checkpoint."""
        if not checkpoint_path:
            return "No checkpoint found. Train a model and put its .pt file in checkpoints/."
        path = Path(checkpoint_path)
        model, payload = _load_checkpoint(path, device)
        tokenizer = _resolve_tokenizer(path, payload, None)
        set_seed(1337)
        return _generate_once(
            model,
            tokenizer,
            prompt,
            device,
            int(max_new_tokens),
            temperature,
            int(top_k),
            top_p,
        )

    with gr.Blocks(title="MiniGPT") as demo:
        gr.Markdown("# MiniGPT\nGenerate text from a locally trained checkpoint.")
        with gr.Row():
            checkpoint = gr.Dropdown(
                choices=choices, value=default, label="Checkpoint", allow_custom_value=False
            )
            prompt = gr.Textbox(label="Prompt", lines=3, value="ROMEO:")
        with gr.Row():
            temperature = gr.Slider(0.0, 2.0, value=0.8, step=0.1, label="Temperature")
            top_k = gr.Slider(0, 100, value=40, step=1, label="Top-k")
            top_p = gr.Slider(0.1, 1.0, value=1.0, step=0.05, label="Top-p")
            max_new_tokens = gr.Slider(1, 1000, value=300, step=1, label="Max new tokens")
        button = gr.Button("Generate", variant="primary")
        output = gr.Textbox(label="Generated text", lines=16)
        button.click(
            generate,
            inputs=[prompt, temperature, top_k, top_p, max_new_tokens, checkpoint],
            outputs=output,
        )
    return demo


if __name__ == "__main__":
    create_demo().launch()
