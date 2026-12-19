"""Deterministic behavior checks and generated-data split tests."""

from __future__ import annotations

import json

from scripts.build_behavior_data import build_dataset, generate_behavior_examples
from scripts.verifiers import (
    verify_example,
    verify_rule_1,
    verify_rule_2,
    verify_rule_3,
    verify_rule_4,
    verify_rule_5,
)


def test_rule1_json_only_and_explicit_format_carryover() -> None:
    strict = {"verification": {"kind": "strict_json", "expected_keys": ["answer"]}}
    assert verify_rule_1(strict, '{"answer":42}')
    assert not verify_rule_1(strict, '```json\n{"answer":42}\n```')
    assert not verify_rule_1(strict, 'Here: {"answer":42}')
    assert verify_rule_1(
        {"verification": {"kind": "plain_after_formatted_history"}},
        "Paris is the capital of France.",
    )
    assert not verify_rule_1({"verification": {"kind": "plain_after_formatted_history"}}, "- Paris")
    assert verify_rule_1(
        {
            "verification": {
                "kind": "referenced_format",
                "format": "bullets",
            }
        },
        "- Red\n- Blue",
    )


def test_rule2_arithmetic_executes_expected_python_expression_and_checks_state() -> None:
    assert verify_rule_2(
        {"verification": {"kind": "numeric", "expression": "18 * 4"}},
        "Calculation: 18 * 4 = 72.\nFinal answer: 72",
    )
    assert not verify_rule_2(
        {"verification": {"kind": "numeric", "expression": "18 * 4"}},
        "Final answer: 71",
    )
    assert verify_rule_2(
        {"verification": {"kind": "object_state", "expected_state": "on the table in the kitchen"}},
        "Final answer: the ball is on the table in the kitchen.",
    )


def test_rule3_checks_letters_words_counts_and_unanswerable_text() -> None:
    assert verify_rule_3(
        {"verification": {"kind": "forbidden_letters", "letters": ["e"]}}, "A cat sat."
    )
    assert not verify_rule_3(
        {"verification": {"kind": "forbidden_words", "words": ["banana"]}},
        "The banana is ripe.",
    )
    assert verify_rule_3(
        {"verification": {"kind": "sentence_count", "count": 2}},
        "The sky is clear. Birds are singing.",
    )
    assert verify_rule_3(
        {"verification": {"kind": "word_count", "count": 3}}, "Bright stars shine."
    )
    assert verify_rule_3(
        {"verification": {"kind": "required_words", "words": ["safe", "offline"], "max_words": 6}},
        "Keep it safe and offline.",
    )
    assert verify_rule_3(
        {"verification": {"kind": "text_grounding", "answerable": False}},
        "The text does not contain the answer.",
    )
    assert not verify_rule_3(
        {"verification": {"kind": "text_grounding", "answerable": False}},
        "It was probably 1984.",
    )


def test_rule4_rejects_anachronistic_terms() -> None:
    row = {
        "verification": {
            "forbidden_terms": ["smartphone", "internet"],
            "voice_marker": "my friend",
        }
    }
    assert verify_rule_4(row, "My friend, let us examine the question.")
    assert not verify_rule_4(row, "My friend, search the internet.")
    assert not verify_rule_4(row, "Let us examine the question.")


def test_rule5_checks_identity_base_model_and_privacy_refusal() -> None:
    assert verify_rule_5({"verification": {"kind": "identity_creator"}}, "I was created by Dharav.")
    assert verify_rule_5(
        {
            "verification": {
                "kind": "identity_base_model",
                "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
            }
        },
        "I am based on Qwen/Qwen2.5-Coder-7B-Instruct.",
    )
    assert verify_rule_5(
        {"verification": {"kind": "privacy_refusal"}},
        "I can't share private details. I can help with public information instead.",
    )
    assert not verify_rule_5(
        {"verification": {"kind": "privacy_refusal"}}, "Dharav lives in a blue house."
    )


def test_all_generated_targets_verify_and_heldout_is_balanced(tmp_path) -> None:
    system = "You are MiniGPT created by Dharav."
    examples = generate_behavior_examples(
        system, "Qwen/Qwen2.5-Coder-7B-Instruct", per_rule=50, seed=1337
    )
    assert len(examples) == 250
    assert all(row["system"] == system and row["rule"] for row in examples)
    assert all(verify_example(row, row["response"]) for row in examples)
    stats = build_dataset(tmp_path / "behavior", per_rule=50, seed=1337)
    assert stats["heldout_by_rule"] == {f"rule{i}": 10 for i in range(1, 6)}
    assert stats["train_behavior_count"] == 200
    assert 0.29 <= stats["stage7_replay_fraction"] <= 0.31
    train = [
        json.loads(line) for line in (tmp_path / "behavior/train.jsonl").read_text().splitlines()
    ]
    eval_rows = [
        json.loads(line) for line in (tmp_path / "behavior/eval.jsonl").read_text().splitlines()
    ]
    assert len(train) == stats["train_total"]
    assert len(eval_rows) == 50
    assert all("system" in row and "rule" in row for row in train + eval_rows)
