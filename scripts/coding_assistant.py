"""Chat with the Stage 7 model or request a bounded run-and-fix coding task."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from minigpt.coding_assistant import (  # noqa: E402
    RunAttempt,
    load_assistant_config,
    load_backend,
    run_and_fix,
    stream_chat,
)


def main() -> None:
    """Run a one-shot prompt or interactive chat in the terminal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/coding_assistant.yaml"))
    parser.add_argument("--model")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--prompt", help="Prompt; omit for interactive chat")
    parser.add_argument("--agent", action="store_true", help="Run code and fix failures")
    parser.add_argument("--max-iterations", type=int)
    args = parser.parse_args()

    config = load_assistant_config(args.config)
    model = config["model"]
    configured_adapter = args.adapter or model.get("adapter_path")
    adapter_path = Path(configured_adapter) if configured_adapter else None
    if adapter_path and not adapter_path.exists():
        print(f"Adapter not found at {adapter_path}; loading the open-weight base model.")
        adapter_path = None
    model_id = args.model or model["base_model"]
    backend = load_backend(
        model_id,
        adapter_path=adapter_path,
        load_in_4bit=bool(model.get("load_in_4bit", True)),
        mlx_model_id=(model.get("mlx_model") if model_id == model["base_model"] else model_id),
        trust_remote_code=bool(model.get("trust_remote_code", False)),
    )
    generation = {
        "max_new_tokens": int(model["max_new_tokens"]),
        "max_input_tokens": int(model["max_input_tokens"]),
        "temperature": float(model["temperature"]),
        "top_p": float(model["top_p"]),
    }
    sandbox = {key: int(value) for key, value in config["sandbox"].items()}
    max_iterations = args.max_iterations or int(config["agent"]["max_iterations"])

    def run_task(task: str) -> None:
        def log_attempt(attempt: RunAttempt) -> None:
            print(f"\n\n--- Attempt {attempt.number}: {attempt.status} ---")
            print(f"Code:\n{attempt.code}\nstdout:\n{attempt.stdout}\nstderr:\n{attempt.stderr}")

        result = run_and_fix(
            backend,
            task,
            max_iterations=max_iterations,
            generation=generation,
            sandbox_options=sandbox,
            on_attempt=log_attempt,
        )
        print(f"\n{result.response}")

    if args.prompt:
        if args.agent:
            run_task(args.prompt)
        else:
            for chunk in stream_chat(backend, [], args.prompt, **generation):
                print(chunk, end="", flush=True)
            print()
        return

    history: list[dict[str, str]] = []
    print("Interactive chat. Use /run <task> for sandboxed run-and-fix; /exit to quit.")
    while True:
        try:
            prompt = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if prompt.casefold() in {"/exit", "/quit"}:
            return
        if not prompt:
            continue
        if prompt.startswith("/run "):
            run_task(prompt[5:])
            continue
        response = ""
        print("assistant> ", end="", flush=True)
        for chunk in stream_chat(backend, history, prompt, **generation):
            response += chunk
            print(chunk, end="", flush=True)
        print()
        history.extend(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        )


if __name__ == "__main__":
    main()
