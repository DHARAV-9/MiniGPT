"""Unit and CPU smoke tests for knowledge distillation."""

import json
import textwrap

import pytest
import torch

from minigpt.distill import (
    DistillationSettings,
    assert_tokenizers_match,
    masked_sequence_tensors,
    run_distillation,
    sequence_cross_entropy,
    topk_distillation_kl,
)
from minigpt.tokenizer import CharTokenizer


def test_sequence_loss_ignores_prompt_tokens() -> None:
    tokenizer = CharTokenizer(sorted(set("prompt xy")))
    x, y, mask = masked_sequence_tensors(tokenizer, "prompt ", "xy", block_size=32)
    logits = torch.zeros(1, y.size(1), tokenizer.vocab_size)
    baseline = sequence_cross_entropy(logits, y, mask)
    changed = logits.clone()
    changed[~mask] = 100.0
    assert sequence_cross_entropy(changed, y, mask) == pytest.approx(float(baseline))
    assert mask.sum().item() == len("xy")


def test_topk_kl_is_zero_for_equal_logits() -> None:
    logits = torch.tensor([[[4.0, 2.0, 1.0], [0.1, 0.5, -1.0]]])
    ids = torch.tensor([[[0, 1, 2], [1, 0, 2]]])
    teacher_topk = logits.gather(-1, ids)
    assert topk_distillation_kl(logits, teacher_topk, ids, temperature=2.0).item() == pytest.approx(
        0.0
    )


def test_logit_mode_rejects_tokenizer_mismatch() -> None:
    class FakeTokenizer:
        def __init__(self, vocab):
            self.vocab = vocab

        def get_vocab(self):
            return self.vocab

    with pytest.raises(ValueError, match="identical tokenizer"):
        assert_tokenizers_match(FakeTokenizer({"a": 0}), FakeTokenizer({"a": 1}))


def test_cpu_sequence_distillation_smoke(tmp_path) -> None:
    tokenizer = CharTokenizer(list("abxy "))
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    data_path = tmp_path / "teacher.jsonl"
    rows = [
        {
            "prompt": "a",
            "response": "xy",
            "teacher_model_id": "local/test",
            "teacher_license": "apache-2.0",
        },
        {
            "prompt": "b",
            "response": "yx",
            "teacher_model_id": "local/test",
            "teacher_license": "apache-2.0",
        },
    ]
    data_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    student_config = tmp_path / "student.yaml"
    student_config.write_text(
        textwrap.dedent("""\
            model:
              vocab_size: 5
              block_size: 8
              n_layer: 1
              n_head: 2
              n_embd: 8
              dropout: 0.0
            train:
              weight_decay: 0.0
            """),
        encoding="utf-8",
    )
    config = tmp_path / "distill.yaml"
    config.write_text(
        textwrap.dedent(f"""\
            distill:
              mode: sequence
              alpha: 0.5
              temperature: 2.0
              teacher_id: local/test
              teacher_license: apache-2.0
              student_type: minigpt
              student_config: {student_config}
              tokenizer_path: {tokenizer_path}
              max_steps: 1
              batch_size: 1
              validation_fraction: 0.5
              data_path: {data_path}
              output_dir: {tmp_path / 'run'}
            """),
        encoding="utf-8",
    )
    result = run_distillation(config)
    assert result["steps"] == 1
    assert torch.isfinite(torch.tensor(result["validation_loss"]))
    assert (tmp_path / "run" / "run.json").exists()


def test_settings_validate_alpha_and_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        DistillationSettings(
            mode="other",
            alpha=0.5,
            temperature=1,
            teacher_id="t",
            teacher_license="apache-2.0",
            student_type="minigpt",
            student_config="x",
        ).validate()
