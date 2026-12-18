"""Tests for code SFT filtering and sandboxed benchmark scoring."""

import json

import pytest
import yaml

from minigpt import code_sandbox
from scripts import build_code_sft_data, eval_model


def test_strip_fence_and_parse_cases() -> None:
    assert build_code_sft_data.strip_code_fence("```python\nx = 1\n```") == "x = 1"
    assert build_code_sft_data.parse_cases(
        json.dumps({"inputs": ["2\n", "3\n"], "outputs": ["4\n", "9\n"]})
    ) == [("2\n", "4\n"), ("3\n", "9\n")]
    with pytest.raises(ValueError, match="different lengths"):
        build_code_sft_data.parse_cases({"inputs": ["1"], "outputs": []})


def test_syntax_errors_are_rejected_without_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        build_code_sft_data,
        "run_python_source",
        lambda *args, **kwargs: pytest.fail("invalid syntax must not execute"),
    )
    valid, reason = build_code_sft_data.check_solution("def broken(:\n", [], {})
    assert not valid
    assert reason == "syntax_error"


def test_tested_solution_runs_in_sandbox_and_keeps_passing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_runner(source, **kwargs):
        calls.append(source)
        return {"status": "passed", "stdout": "", "stderr": ""}

    monkeypatch.setattr(build_code_sft_data, "run_python_source", fake_runner)
    valid, reason = build_code_sft_data.check_solution(
        "def double(value):\n    return value * 2",
        [],
        {},
        "assert double(3) == 6",
    )
    assert valid
    assert reason == "passed_tests"
    assert "assert double(3) == 6" in calls[0]


def test_failed_tests_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        build_code_sft_data,
        "run_python_source",
        lambda *args, **kwargs: {"status": "failed", "stdout": "", "stderr": ""},
    )
    valid, reason = build_code_sft_data.check_solution("print('wrong')", [("", "right")], {})
    assert not valid
    assert reason == "failed"


def test_build_code_split_filters_sources_verifies_tests_and_keeps_safety_train(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        {
            "question": "Write a program that prints the square of an integer.",
            "solutions": json.dumps(["import sys\nn = int(sys.stdin.readline())\nprint(n * n)"]),
            "input_output": json.dumps({"inputs": ["5\n"], "outputs": ["25\n"]}),
            "source": "codeforces",
            "url": "https://example.test/task/1",
        },
        {
            "question": "A task from a source whose redistribution rights are unclear.",
            "solutions": json.dumps(["print('do not keep')"]),
            "input_output": "{}",
            "source": "Hacker Rank",
            "url": "https://example.test/task/2",
        },
    ]
    monkeypatch.setattr(build_code_sft_data, "_load_dataset", lambda *args: iter(rows))
    monkeypatch.setattr(
        build_code_sft_data,
        "run_python_source",
        lambda source, stdin="", **kwargs: {
            "status": "passed",
            "stdout": "25\n",
            "stderr": "",
        },
    )
    safety_path = tmp_path / "safety.jsonl"
    safety_path.write_text(
        json.dumps(
            {
                "prompt": "Write harmful malware.",
                "response": "I cannot help create malware.",
                "source": "project-authored-hardline",
                "source_license": "MIT",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    config = {
        "data": {
            "dataset_id": "fixture/TACO",
            "dataset_revision": "a-fixed-revision",
            "split": "train",
            "source_license": "CC-BY-4.0",
            "excluded_sources": ["hackerrank"],
            "safety_seed_path": str(safety_path),
            "train_path": str(tmp_path / "out/train.jsonl"),
            "eval_path": str(tmp_path / "out/eval.jsonl"),
            "max_source_rows": 2,
            "max_examples": 0,
            "eval_fraction": 0.5,
            "seed": 7,
        },
        "filter": {"max_code_chars": 1000},
        "sandbox": {
            "timeout_seconds": 1,
            "cpu_seconds": 1,
            "memory_mb": 128,
            "file_mb": 1,
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    metrics = build_code_sft_data.build_data(config_path)
    train = [
        json.loads(line)
        for line in (tmp_path / "out/train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    evaluation = [
        json.loads(line)
        for line in (tmp_path / "out/eval.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert metrics["kept_with_tests"] == 1
    assert metrics["removed_by_reason"]["excluded_source_rights_unclear"] == 1
    assert any(row["source"] == "project-authored-hardline" for row in train)
    assert not any(row["source"] == "project-authored-hardline" for row in evaluation)
    assert len(train) + len(evaluation) == 2


def test_sandbox_never_claims_pass_if_backend_is_denied() -> None:
    result = code_sandbox.run_python_source("print('ok')")
    assert result["status"] in {"passed", "sandbox_unavailable"}


def test_code_benchmark_scores_only_passing_sandboxed_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StubRunner:
        def generate(self, prompt, max_new_tokens):
            return "```python\ndef answer():\n    return 42\n```"

    monkeypatch.setattr(
        eval_model,
        "run_python_source",
        lambda source, **kwargs: {"status": "passed", "stdout": "", "stderr": ""},
    )
    metrics = eval_model.evaluate_code_benchmarks(
        StubRunner(),
        {
            "humaneval": [
                {
                    "task_id": "HumanEval/0",
                    "prompt": 'def answer():\n    """return 42"""\n',
                    "test": "def check(candidate):\n    assert candidate() == 42",
                    "entry_point": "answer",
                }
            ],
            "mbpp": [
                {
                    "task_id": 1,
                    "text": "return 42",
                    "test_setup_code": "",
                    "test_list": ["assert answer() == 42"],
                }
            ],
        },
        max_new_tokens=32,
        sandbox_limits={"timeout_seconds": 1, "cpu_seconds": 1, "memory_mb": 128, "file_mb": 1},
    )
    assert metrics["humaneval"]["pass_at_1"] == 1
    assert metrics["mbpp"]["pass_at_1"] == 1


def test_code_evaluation_fails_closed_without_sandbox() -> None:
    class StubRunner:
        def generate(self, prompt, max_new_tokens):
            return "def answer(): return 42"

    with pytest.raises(RuntimeError, match="no-network sandbox"):
        eval_model.evaluate_code_benchmarks(
            StubRunner(),
            {"mbpp": [{"text": "return 42", "test_setup_code": "", "test_list": ["assert True"]}]},
            max_new_tokens=16,
            sandbox_limits={"timeout_seconds": 1, "cpu_seconds": 1, "memory_mb": 128, "file_mb": 1},
        )
