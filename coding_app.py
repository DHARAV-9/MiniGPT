"""Gradio chat interface with a bounded, sandboxed run-and-fix mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from minigpt.coding_assistant import (
    HuggingFaceBackend,
    RunAttempt,
    load_assistant_config,
    run_and_fix_events,
    stream_chat,
)


def create_demo(config_path: str | Path = "configs/coding_assistant.yaml") -> Any:
    """Build the chat UI; loads model weights only after the first message."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("Install the demo extra with `pip install -e '.[demo]'`.") from exc

    config = load_assistant_config(config_path)
    model_cfg = config["model"]
    backend_cache: dict[tuple[str, str | None, bool], HuggingFaceBackend] = {}

    def backend_for(model_id: str, adapter: str, load_4bit: bool) -> HuggingFaceBackend:
        adapter_path = adapter.strip() or None
        if adapter_path and not Path(adapter_path).exists():
            adapter_path = None
        key = (model_id.strip(), adapter_path, load_4bit)
        if key not in backend_cache:
            backend_cache[key] = HuggingFaceBackend(
                key[0],
                adapter_path=key[1],
                load_in_4bit=key[2],
                trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
            )
        return backend_cache[key]

    def respond(
        message: str,
        history: list[dict[str, str]],
        mode: str,
        model_id: str,
        adapter: str,
        load_4bit: bool,
        max_iterations: int,
    ) -> Iterator[tuple[list[dict[str, str]], str]]:
        """Stream the response and reveal each sandbox attempt in the event log."""
        conversation = list(history or [])
        conversation.extend(
            [{"role": "user", "content": message}, {"role": "assistant", "content": ""}]
        )
        log_lines: list[str] = []
        yield conversation, "Loading model if needed…"
        backend = backend_for(model_id, adapter, load_4bit)
        generation = {
            "max_new_tokens": int(model_cfg["max_new_tokens"]),
            "temperature": float(model_cfg["temperature"]),
            "top_p": float(model_cfg["top_p"]),
        }
        if mode == "Run and fix":
            for event, payload in run_and_fix_events(
                backend,
                message,
                max_iterations=int(max_iterations),
                generation=generation,
                sandbox_options={key: int(value) for key, value in config["sandbox"].items()},
            ):
                if event == "draft":
                    conversation[-1]["content"] += payload
                    yield conversation, "\n\n".join(log_lines) or "Generating first attempt…"
                elif event == "attempt":
                    attempt: RunAttempt = payload
                    log_lines.append(
                        f"### Attempt {attempt.number}: `{attempt.status}`\n"
                        f"```python\n{attempt.code}\n```\n"
                        f"**stdout**\n```text\n{attempt.stdout or '(empty)'}\n```\n"
                        f"**stderr**\n```text\n{attempt.stderr or '(empty)'}\n```"
                    )
                    yield conversation, "\n\n".join(log_lines)
                elif event == "done":
                    conversation[-1]["content"] = payload.response
                    yield conversation, "\n\n".join(log_lines)
        else:
            prior = history or []
            response = ""
            for chunk in stream_chat(backend, prior, message, **generation):
                response += chunk
                conversation[-1]["content"] = response
                yield conversation, ""

    with gr.Blocks(title="MiniGPT Coding Assistant") as demo:
        gr.Markdown(
            "# MiniGPT Coding Assistant\n"
            "Chat with the Stage 7 open-weight model. **Run and fix** executes generated "
            "Python in a restricted, no-network sandbox; inspect every attempt."
        )
        with gr.Row():
            model_id = gr.Textbox(
                label="Base model",
                value=str(model_cfg["base_model"]),
                scale=3,
            )
            adapter = gr.Textbox(
                label="LoRA adapter (optional)",
                value=str(model_cfg.get("adapter_path", "")),
                scale=3,
            )
            load_4bit = gr.Checkbox(
                label="4-bit CUDA", value=bool(model_cfg.get("load_in_4bit", True))
            )
        chat = gr.Chatbot(label="Conversation", type="messages", height=480)
        message = gr.Textbox(label="Message", lines=3, placeholder="Ask for code or an explanation…")
        with gr.Row():
            mode = gr.Radio(["Chat", "Run and fix"], value="Chat", label="Mode")
            max_iterations = gr.Slider(
                1,
                5,
                value=int(config["agent"]["max_iterations"]),
                step=1,
                label="Maximum run-and-fix attempts",
            )
            submit = gr.Button("Send", variant="primary")
        attempt_log = gr.Markdown(label="Run log")
        submit.click(
            respond,
            inputs=[message, chat, mode, model_id, adapter, load_4bit, max_iterations],
            outputs=[chat, attempt_log],
        )
        message.submit(
            respond,
            inputs=[message, chat, mode, model_id, adapter, load_4bit, max_iterations],
            outputs=[chat, attempt_log],
        )
    return demo


if __name__ == "__main__":
    create_demo().queue().launch()
