"""Smoke test for construction of the Gradio demo."""

from __future__ import annotations

import pytest

from app import create_demo

pytest.importorskip("gradio")


def test_demo_builds_without_a_checkpoint() -> None:
    demo = create_demo()
    assert demo is not None
