"""Unit tests for streaming chat orchestration and bounded code repair."""

from __future__ import annotations

import pytest

from minigpt.coding_assistant import (
    extract_code,
    load_assistant_config,
    load_backend,
    run_and_fix,
    stream_chat,
    validate_prompt_length,
)


class FakeBackend:
    """Yield predefined model responses and retain received message histories."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.messages: list[list[dict[str, str]]] = []

    def stream(self, messages: list[dict[str, str]], **kwargs: object):
        self.messages.append(messages)
        yield from next(self.responses)


def test_stream_chat_includes_system_prompt_and_history() -> None:
    backend = FakeBackend(["hello there"])
    chunks = list(
        stream_chat(
            backend,
            [{"role": "user", "content": "prior"}],
            "new",
            max_new_tokens=16,
        )
    )
    assert "".join(chunks) == "hello there"
    assert backend.messages[0][-1] == {"role": "user", "content": "new"}
    assert backend.messages[0][0]["role"] == "system"
    assert "created by Dharav" in backend.messages[0][0]["content"]
    assert "Never claim that OpenAI created you" in backend.messages[0][0]["content"]


def test_extract_code_supports_python_fence_and_plain_code() -> None:
    assert extract_code("Try this:\n```python\nprint(3)\n```") == "print(3)"
    assert extract_code("print(4)") == "print(4)"


def test_long_gradio_history_is_normalized_and_not_truncated() -> None:
    from coding_app import _normalize_history

    long_prompt = "example text " * 20_000
    history = _normalize_history(
        [{"role": "user", "content": [{"type": "text", "text": long_prompt}]}]
    )
    assert history == [{"role": "user", "content": long_prompt}]
    validate_prompt_length(32768, 32768)
    with pytest.raises(ValueError, match="raise model.max_input_tokens"):
        validate_prompt_length(32769, 32768)


def test_run_and_fix_retries_with_execution_feedback() -> None:
    backend = FakeBackend(["```python\nprint(0)\n```", "```python\nprint(1)\n```"])
    outcomes = iter(
        [
            {"status": "failed", "stdout": "", "stderr": "AssertionError"},
            {"status": "passed", "stdout": "1\n", "stderr": ""},
        ]
    )
    attempts = []
    result = run_and_fix(
        backend,
        "Print one",
        max_iterations=3,
        executor=lambda source, **kwargs: next(outcomes),
        on_attempt=attempts.append,
    )
    assert result.succeeded
    assert len(result.attempts) == 2
    assert len(attempts) == 2
    assert "AssertionError" in backend.messages[1][-1]["content"]


def test_run_and_fix_respects_iteration_cap() -> None:
    backend = FakeBackend(["```python\npass\n```", "```python\npass\n```"])
    result = run_and_fix(
        backend,
        "Keep failing",
        max_iterations=2,
        executor=lambda source, **kwargs: {
            "status": "failed",
            "stdout": "",
            "stderr": "still failing",
        },
    )
    assert not result.succeeded
    assert len(result.attempts) == 2
    assert "after 2 attempts" in result.response


def test_sandbox_unavailable_fails_closed() -> None:
    backend = FakeBackend(["```python\nprint('x')\n```"])
    result = run_and_fix(
        backend,
        "Print x",
        executor=lambda source, **kwargs: {
            "status": "sandbox_unavailable",
            "stdout": "",
            "stderr": "",
        },
    )
    assert not result.succeeded
    assert "sandbox is unavailable" in result.response
    assert len(result.attempts) == 1


def test_assistant_config_loads_and_validates(tmp_path) -> None:
    config = load_assistant_config("configs/coding_assistant.yaml")
    assert config["model"]["base_model"]
    bad = tmp_path / "invalid.yaml"
    bad.write_text("model: {}\nagent:\n  max_iterations: 0\nsandbox: {}\n")
    with pytest.raises(ValueError, match="at least 1"):
        load_assistant_config(bad)


def test_backend_selects_mlx_for_apple_silicon(monkeypatch) -> None:
    import torch

    import minigpt.coding_assistant as assistant

    class FakeMlxBackend:
        def __init__(self, model_id, adapter_path=None):
            self.model_id = model_id
            self.adapter_path = adapter_path

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(assistant.sys, "platform", "darwin")
    monkeypatch.setattr(assistant, "MlxBackend", FakeMlxBackend)
    backend = load_backend(
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        mlx_model_id="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
    )
    assert isinstance(backend, FakeMlxBackend)
    assert backend.model_id == "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"


def test_coding_demo_builds_without_loading_weights() -> None:
    pytest.importorskip("gradio")
    from coding_app import create_demo

    demo = create_demo()
    assert demo is not None
