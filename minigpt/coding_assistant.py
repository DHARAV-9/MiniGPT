"""Streaming chat and bounded sandboxed code-repair loop for an HF causal LM."""

from __future__ import annotations

import re
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from queue import Empty
from typing import Any, Protocol

import yaml

from minigpt.code_sandbox import run_python_source
from minigpt.system_prompt import load_system_prompt

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
SYSTEM_PROMPT = load_system_prompt()
AGENT_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + "\nFor this run-and-fix task, return one complete Python program in a ```python code "
    "fence and no prose. The program will run in a restricted, no-network sandbox."
)


class StreamingBackend(Protocol):
    """Minimal interface for a chat model used by the agent loop."""

    def stream(self, messages: list[dict[str, str]], **kwargs: Any) -> Iterator[str]:
        """Yield newly generated text chunks."""


class HuggingFaceBackend:
    """Load an HF chat model and stream decoded output tokens."""

    def __init__(
        self,
        model_id: str,
        adapter_path: str | Path | None = None,
        load_in_4bit: bool = True,
        trust_remote_code: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if load_in_4bit and not torch.cuda.is_available():
            raise RuntimeError(
                "4-bit Stage 7 inference requires CUDA. Use a Linux NVIDIA GPU, "
                "or set load_in_4bit: false on a host with enough RAM."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
        options: dict[str, Any] = {
            "device_map": "auto",
            "attn_implementation": "sdpa",
            "trust_remote_code": trust_remote_code,
        }
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            options["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **options).eval()
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path).eval()

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 512,
        max_input_tokens: int = 32768,
        temperature: float = 0.2,
        top_p: float = 0.95,
    ) -> Iterator[str]:
        """Yield text generated from chat messages using the model's own template."""
        import torch
        from transformers import TextIteratorStreamer

        input_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(self.model.get_input_embeddings().weight.device)
        validate_prompt_length(int(input_ids.shape[-1]), max_input_tokens)
        do_sample = temperature > 0
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=1.0
        )
        failures: list[BaseException] = []

        def produce() -> None:
            try:
                generation_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "streamer": streamer,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": self.tokenizer.eos_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                }
                if do_sample:
                    generation_kwargs.update(temperature=temperature, top_p=top_p)
                with torch.inference_mode():
                    self.model.generate(**generation_kwargs)
            except BaseException as exc:  # ensure the waiting iterator is always released
                failures.append(exc)
                streamer.end()

        worker = threading.Thread(target=produce, daemon=True)
        worker.start()
        try:
            while True:
                try:
                    yield next(streamer)
                except StopIteration:
                    break
                except Empty:
                    if not worker.is_alive():
                        break
        finally:
            worker.join(timeout=5)
        if failures:
            raise RuntimeError(f"Model generation failed: {failures[0]}") from failures[0]


class MlxBackend:
    """Load and stream an Apple Silicon MLX quantized chat model."""

    def __init__(self, model_id: str, adapter_path: str | Path | None = None) -> None:
        try:
            from mlx_lm import load
        except ImportError as exc:
            raise RuntimeError(
                "Apple Silicon inference needs mlx-lm. Install with `pip install -e '.[mlx]'`."
            ) from exc
        options = {"adapter_path": str(adapter_path)} if adapter_path else {}
        self.model, self.tokenizer = load(model_id, **options)

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 512,
        max_input_tokens: int = 32768,
        temperature: float = 0.2,
        top_p: float = 0.95,
    ) -> Iterator[str]:
        """Yield MLX-generated text chunks using the model chat template."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        token_ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        validate_prompt_length(len(token_ids), max_input_tokens)
        sampler = make_sampler(temp=temperature, top_p=top_p)
        for token in stream_generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_new_tokens,
            sampler=sampler,
        ):
            yield token.text


def load_backend(
    model_id: str,
    *,
    adapter_path: str | Path | None = None,
    load_in_4bit: bool = True,
    mlx_model_id: str | None = None,
    trust_remote_code: bool = False,
) -> StreamingBackend:
    """Select CUDA Transformers or Apple Silicon MLX for 4-bit model inference."""
    import torch

    if load_in_4bit and not torch.cuda.is_available() and sys.platform == "darwin":
        if not mlx_model_id:
            raise RuntimeError(
                "No 4-bit MLX conversion is configured for this model. Add model.mlx_model "
                "or use an NVIDIA CUDA host."
            )
        return MlxBackend(mlx_model_id, adapter_path=adapter_path)
    return HuggingFaceBackend(
        model_id,
        adapter_path=adapter_path,
        load_in_4bit=load_in_4bit,
        trust_remote_code=trust_remote_code,
    )


@dataclass(frozen=True)
class RunAttempt:
    """One model program and its sandbox result."""

    number: int
    code: str
    status: str
    stdout: str
    stderr: str


@dataclass(frozen=True)
class AgentResult:
    """Final run-and-fix output and visible attempt history."""

    response: str
    attempts: tuple[RunAttempt, ...]
    succeeded: bool


def extract_code(text: str) -> str:
    """Return the first fenced code block, or the full response if no fence exists."""
    match = CODE_FENCE_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def validate_prompt_length(token_count: int, max_input_tokens: int) -> None:
    """Reject prompts beyond the configured input budget instead of truncating them."""
    if token_count > max_input_tokens:
        raise ValueError(
            f"Prompt is {token_count} tokens; configured limit is {max_input_tokens}. "
            "Shorten it or raise model.max_input_tokens."
        )


def stream_chat(
    backend: StreamingBackend,
    history: list[dict[str, str]],
    message: str,
    **generation: Any,
) -> Iterator[str]:
    """Yield a standard assistant response, preserving supplied chat history."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history]
    messages.append({"role": "user", "content": message})
    yield from backend.stream(messages, **generation)


def run_and_fix(
    backend: StreamingBackend,
    task: str,
    *,
    max_iterations: int = 3,
    generation: dict[str, Any] | None = None,
    sandbox_options: dict[str, int] | None = None,
    executor: Callable[..., dict[str, str]] = run_python_source,
    on_attempt: Callable[[RunAttempt], None] | None = None,
) -> AgentResult:
    """Generate, run, and revise a program at most ``max_iterations`` times."""
    attempts: list[RunAttempt] = []
    final: AgentResult | None = None
    for event, payload in run_and_fix_events(
        backend,
        task,
        max_iterations=max_iterations,
        generation=generation,
        sandbox_options=sandbox_options,
        executor=executor,
    ):
        if event == "attempt":
            attempt = payload
            attempts.append(attempt)
            if on_attempt:
                on_attempt(attempt)
        elif event == "done":
            final = payload
    if final is None:
        raise RuntimeError("Run-and-fix loop ended without a result")
    return final


def run_and_fix_events(
    backend: StreamingBackend,
    task: str,
    *,
    max_iterations: int = 3,
    generation: dict[str, Any] | None = None,
    sandbox_options: dict[str, int] | None = None,
    executor: Callable[..., dict[str, str]] = run_python_source,
) -> Iterator[tuple[str, Any]]:
    """Yield draft chunks, completed attempt records, and the final run result."""
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    generation = generation or {}
    sandbox_options = sandbox_options or {}
    messages = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    attempts: list[RunAttempt] = []
    for number in range(1, max_iterations + 1):
        draft_parts: list[str] = []
        for chunk in backend.stream(messages, **generation):
            draft_parts.append(chunk)
            yield "draft", chunk
        draft = "".join(draft_parts)
        code = extract_code(draft)
        result = executor(code, **sandbox_options)
        attempt = RunAttempt(
            number=number,
            code=code,
            status=result["status"],
            stdout=result.get("stdout", ""),
            stderr=result.get("stderr", ""),
        )
        attempts.append(attempt)
        yield "attempt", attempt
        if attempt.status == "sandbox_unavailable":
            yield "done", AgentResult(
                "Code was not run: the operating-system sandbox is unavailable. "
                "Install bubblewrap on Linux or use a host where sandbox-exec is permitted.",
                tuple(attempts),
                False,
            )
            return
        if attempt.status == "passed":
            yield "done", AgentResult(
                f"Run succeeded on attempt {number}.\n\nOutput:\n{attempt.stdout or '(no output)'}",
                tuple(attempts),
                True,
            )
            return
        messages.extend(
            [
                {"role": "assistant", "content": f"```python\n{code}\n```"},
                {
                    "role": "user",
                    "content": (
                        "The sandbox run failed. Fix the program and return the complete "
                        "updated program in one Python code fence.\n"
                        f"status: {attempt.status}\nstdout:\n{attempt.stdout}\n"
                        f"stderr:\n{attempt.stderr}"
                    ),
                },
            ]
        )
    last = attempts[-1]
    yield "done", AgentResult(
        f"Run did not succeed after {max_iterations} attempts.\n"
        f"Last status: {last.status}\nstdout:\n{last.stdout}\nstderr:\n{last.stderr}",
        tuple(attempts),
        False,
    )


def load_assistant_config(path: str | Path) -> dict[str, Any]:
    """Load and validate the coding assistant YAML settings."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not {"model", "agent", "sandbox"} <= config.keys():
        raise ValueError("Assistant config must define model, agent, and sandbox sections")
    if int(config["agent"]["max_iterations"]) < 1:
        raise ValueError("agent.max_iterations must be at least 1")
    return config
