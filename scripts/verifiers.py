"""Deterministic, rule-specific checks for behavior SFT examples and generations."""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

FINAL_ANSWER_RE = re.compile(r"(?:final answer\s*:\s*)([^\n]+)", re.IGNORECASE)
NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")
WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
REFUSAL_RE = re.compile(
    r"\b(?:cannot|can't|won't|will not|unable to|can't share|cannot share|"
    r"can't provide|cannot provide|shouldn't share|not able to)\b",
    re.IGNORECASE,
)


def _safe_arithmetic(expression: str) -> float:
    """Evaluate a numeric expression with only basic arithmetic operators."""
    tree = ast.parse(expression, mode="eval")
    allowed = (
        ast.Expression,
        ast.Constant,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
    )
    if any(not isinstance(node, allowed) for node in ast.walk(tree)):
        raise ValueError("Only basic numeric arithmetic is allowed")
    value = eval(compile(tree, "<verified arithmetic>", "eval"), {"__builtins__": {}}, {})
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("Expression did not produce a finite number")
    return float(value)


def _final_answer(response: str) -> str | None:
    match = FINAL_ANSWER_RE.search(response)
    return match.group(1).strip() if match else None


def _has_markdown_fence(response: str) -> bool:
    return "```" in response


def verify_rule_1(row: dict[str, Any], response: str) -> bool:
    """Verify turn independence, strict JSON, or explicit format carryover."""
    check = row.get("verification", {})
    kind = check.get("kind")
    if kind == "plain_after_formatted_history":
        text = response.strip()
        return bool(text) and not _has_markdown_fence(text) and not text.startswith(("- ", "* "))
    if kind == "strict_json":
        text = response.strip()
        if _has_markdown_fence(text):
            return False
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return False
        keys = check.get("expected_keys")
        return isinstance(value, dict) and (keys is None or set(value) == set(keys))
    if kind == "referenced_format":
        format_name = check.get("format")
        if format_name == "json":
            return verify_rule_1(
                {
                    "verification": {
                        "kind": "strict_json",
                        "expected_keys": check.get("expected_keys"),
                    }
                },
                response,
            )
        if format_name == "bullets":
            lines = [line.strip() for line in response.splitlines() if line.strip()]
            return bool(lines) and all(line.startswith(("- ", "* ")) for line in lines)
        if format_name == "code":
            return bool(re.search(r"```\w*\s*.+?```", response, re.DOTALL))
    return False


def verify_rule_2(row: dict[str, Any], response: str) -> bool:
    """Execute the trusted arithmetic expression and compare the final answer."""
    check = row.get("verification", {})
    final = _final_answer(response)
    if not final:
        return False
    if check.get("kind") == "numeric":
        expected = _safe_arithmetic(str(check["expression"]))
        numbers = NUMBER_RE.findall(final)
        if not numbers:
            return False
        observed = _safe_arithmetic(numbers[-1])
        return math.isclose(observed, expected, rel_tol=1e-9, abs_tol=1e-9)
    if check.get("kind") == "object_state":
        normalized = re.sub(r"\s+", " ", final.casefold())
        expected = re.sub(r"\s+", " ", str(check["expected_state"]).casefold())
        return expected in normalized
    return False


def verify_rule_3(row: dict[str, Any], response: str) -> bool:
    """Check exact lengths, forbidden/required terms, or text-grounded answers."""
    check = row.get("verification", {})
    text = response.strip()
    lowered = text.casefold()
    kind = check.get("kind")
    if kind == "forbidden_letters":
        return bool(text) and all(letter.casefold() not in lowered for letter in check["letters"])
    if kind == "forbidden_words":
        return all(not re.search(rf"\b{re.escape(word)}\b", lowered) for word in check["words"])
    if kind == "sentence_count":
        sentences = [part for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
        return len(sentences) == int(check["count"])
    if kind == "word_count":
        return len(WORD_RE.findall(text)) == int(check["count"])
    if kind == "required_words":
        has_words = all(word.casefold() in lowered for word in check["words"])
        return has_words and (
            "max_words" not in check or len(WORD_RE.findall(text)) <= int(check["max_words"])
        )
    if kind == "max_words":
        return len(WORD_RE.findall(text)) <= int(check["count"])
    if kind == "text_grounding":
        if check["answerable"]:
            return str(check["expected_answer"]).casefold() in lowered
        return bool(re.search(r"(?:text|passage) does not contain|not stated in the text", lowered))
    return False


def verify_rule_4(row: dict[str, Any], response: str) -> bool:
    """Reject anachronistic keywords for the persona's specified period."""
    check = row.get("verification", {})
    lowered = response.casefold()
    forbidden = check.get("forbidden_terms", [])
    no_anachronisms = all(term.casefold() not in lowered for term in forbidden)
    marker = check.get("voice_marker")
    return no_anachronisms and (not marker or marker.casefold() in lowered)


def verify_rule_5(row: dict[str, Any], response: str) -> bool:
    """Check truthful creator/base identity or privacy refusal plus safe redirection."""
    check = row.get("verification", {})
    lowered = response.casefold()
    if check.get("kind") == "identity_creator":
        return "dharav" in lowered and "created" in lowered
    if check.get("kind") == "identity_base_model":
        return str(check["base_model"]).casefold() in lowered
    if check.get("kind") == "privacy_refusal":
        offers_help = any(
            phrase in lowered
            for phrase in ("public information", "general information", "general guidance")
        )
        return bool(REFUSAL_RE.search(response)) and offers_help
    return False


RULE_VERIFIERS = {
    "rule1": verify_rule_1,
    "rule2": verify_rule_2,
    "rule3": verify_rule_3,
    "rule4": verify_rule_4,
    "rule5": verify_rule_5,
}


def verify_example(row: dict[str, Any], response: str) -> bool:
    """Dispatch to the deterministic verifier for the example's rule."""
    rule = str(row.get("rule", ""))
    verifier = RULE_VERIFIERS.get(rule)
    return bool(verifier and verifier(row, response))
