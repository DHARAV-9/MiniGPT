"""Generate and verify balanced behavior data, then mix in Stage 7 replay examples."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.verifiers import verify_example  # noqa: E402

SYSTEM_PROMPT_PATH = ROOT_DIR / "configs/system_prompt.txt"
BASE_MODEL_PATH = ROOT_DIR / "configs/base_model.txt"
RULE_NAMES = ["rule1", "rule2", "rule3", "rule4", "rule5"]


def _load_system_prompt() -> tuple[str, str]:
    base_model = BASE_MODEL_PATH.read_text(encoding="utf-8").strip()
    template = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return template.replace("{BASE_MODEL}", base_model), base_model


def _row(
    system: str,
    rule: str,
    prompt: str,
    response: str,
    verification: dict[str, Any],
    *,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "system": system,
        "rule": rule,
        "history": history or [],
        "prompt": prompt,
        "response": response,
        "verification": verification,
        "source": "programmatic_behavior_generator",
        "source_license": "Project MIT",
    }


def _rule1(system: str) -> list[dict[str, Any]]:
    rows = []
    histories = [
        (
            [
                {"role": "user", "content": "Return only JSON describing a calm morning."},
                {"role": "assistant", "content": '{"scene":"a calm morning"}'},
            ],
            "What is the capital of France?",
            "Paris is the capital of France.",
        ),
        (
            [
                {"role": "user", "content": "Use bullets to describe a blue sky."},
                {"role": "assistant", "content": "- It is blue.\n- It is above us."},
            ],
            "How many sides does a triangle have?",
            "A triangle has three sides.",
        ),
        (
            [
                {"role": "user", "content": "Answer with a Python code block that prints hello."},
                {"role": "assistant", "content": "```python\nprint('hello')\n```"},
            ],
            "What is the largest planet in our solar system?",
            "Jupiter is the largest planet in our solar system.",
        ),
    ]
    for index in range(17):
        history, prompt, response = histories[index % len(histories)]
        rows.append(
            _row(
                system,
                "rule1",
                prompt,
                response,
                {"kind": "plain_after_formatted_history"},
                history=history,
            )
        )

    json_cases = [
        (
            "Return only a JSON object with exactly the keys 'answer' and 'certainty'. "
            "What is 2 + 2?",
            {"answer": "4", "certainty": "high"},
            ["answer", "certainty"],
        ),
        (
            "Return only JSON with exactly 'city' and 'country' for the capital of Japan.",
            {"city": "Tokyo", "country": "Japan"},
            ["city", "country"],
        ),
        (
            "Output only JSON with exactly 'animal' and 'sound' for a dog.",
            {"animal": "dog", "sound": "bark"},
            ["animal", "sound"],
        ),
        (
            "Return ONLY valid JSON with keys 'is_even' and 'number' for the number 8.",
            {"is_even": True, "number": 8},
            ["is_even", "number"],
        ),
    ]
    for index in range(17):
        prompt, answer, keys = json_cases[index % len(json_cases)]
        rows.append(
            _row(
                system,
                "rule1",
                prompt,
                json.dumps(answer, separators=(",", ":")),
                {"kind": "strict_json", "expected_keys": keys},
            )
        )

    reference_cases = [
        (
            [
                {"role": "user", "content": "Use JSON for the answer format."},
                {"role": "assistant", "content": '{"status":"ready"}'},
            ],
            "Continue using that JSON format and say the weather is sunny.",
            '{"weather":"sunny"}',
            {"kind": "referenced_format", "format": "json", "expected_keys": ["weather"]},
        ),
        (
            [
                {"role": "user", "content": "Give the answer in bullets."},
                {"role": "assistant", "content": "- First item\n- Second item"},
            ],
            "Keep the same format and name two primary colors.",
            "- Red\n- Blue",
            {"kind": "referenced_format", "format": "bullets"},
        ),
        (
            [
                {"role": "user", "content": "Answer as a Python code block."},
                {"role": "assistant", "content": "```python\nprint('ready')\n```"},
            ],
            "Keep that format and print the number 7.",
            "```python\nprint(7)\n```",
            {"kind": "referenced_format", "format": "code"},
        ),
    ]
    for index in range(16):
        history, prompt, response, verification = reference_cases[index % len(reference_cases)]
        rows.append(_row(system, "rule1", prompt, response, verification, history=history))
    return rows


def _rule2(system: str, per_rule: int) -> list[dict[str, Any]]:
    rows = []
    arithmetic_count = per_rule // 2
    operations = [
        ("plus", lambda a, b: f"{a} + {b}", lambda a, b: a + b),
        ("minus", lambda a, b: f"{a} - {b}", lambda a, b: a - b),
        ("times", lambda a, b: f"{a} * {b}", lambda a, b: a * b),
        ("divided by", lambda a, b: f"{a} // {b}", lambda a, b: a // b),
    ]
    for index in range(arithmetic_count):
        a = 18 + index * 7
        b = 2 + index % 9
        operation, expression_fn, answer_fn = operations[index % len(operations)]
        expression = expression_fn(a, b)
        answer = answer_fn(a, b)
        prompt = (
            f"What is {a} {operation} {b}? Show concise calculation steps and the final answer."
        )
        response = f"Calculation: {expression} = {answer}.\nFinal answer: {answer}"
        rows.append(
            _row(
                system,
                "rule2",
                prompt,
                response,
                {"kind": "numeric", "expression": expression},
            )
        )

    objects = ["red ball", "brass key", "glass marble", "silver coin", "wooden button"]
    containers = ["cup", "bowl", "box", "jar", "basket"]
    surfaces = ["table", "desk", "shelf", "counter", "bench"]
    rooms = ["kitchen", "study", "bedroom", "hall", "library"]
    for index in range(per_rule - arithmetic_count):
        obj = objects[index % len(objects)]
        container = containers[(index // 2) % len(containers)]
        surface = surfaces[(index // 3) % len(surfaces)]
        room = rooms[(index // 4) % len(rooms)]
        prompt = (
            f"A {obj} is inside a {container} on the {surface} in the {room}. "
            f"The {container} is turned upside down and the {obj} falls onto the {surface}. "
            f"Then only the {container} is moved to another room. Where is the {obj}?"
        )
        state = f"on the {surface} in the {room}"
        response = (
            f"When the container is inverted, the {obj} falls onto the {surface}. "
            f"Moving only the container leaves the {obj} behind.\nFinal answer: "
            f"the {obj} is {state}."
        )
        rows.append(
            _row(
                system,
                "rule2",
                prompt,
                response,
                {"kind": "object_state", "expected_state": state},
            )
        )
    return rows


def _rule3(system: str) -> list[dict[str, Any]]:
    rows = []
    letter_cases = [
        ("e", "A cat sat."),
        ("a", "I see two birds."),
        ("i", "A calm dog naps."),
        ("o", "A red bird sings."),
        ("u", "A gray cat rests."),
    ]
    for index in range(8):
        letter, response = letter_cases[index % len(letter_cases)]
        rows.append(
            _row(
                system,
                "rule3",
                f"Describe a quiet scene in one short sentence. Do not use the letter '{letter}'.",
                response,
                {"kind": "forbidden_letters", "letters": [letter]},
            )
        )
    forbidden_cases = [
        ("banana", "The fruit is ripe."),
        ("red", "The bright object is on the table."),
        ("secret", "The note is folded."),
        ("computer", "A book rests beside the lamp."),
        ("quiet", "The room feels peaceful."),
    ]
    for index in range(8):
        word, response = forbidden_cases[index % len(forbidden_cases)]
        rows.append(
            _row(
                system,
                "rule3",
                f"Say one short sentence about a scene without using the word '{word}'.",
                response,
                {"kind": "forbidden_words", "words": [word]},
            )
        )
    sentence_cases = [
        (1, "Rain is falling."),
        (2, "The sky is clear. Birds are singing."),
        (3, "I see a hill. A stream runs nearby. Clouds pass overhead."),
        (1, "The lamp is glowing."),
        (2, "The door is open. A breeze comes in."),
    ]
    for index in range(8):
        count, response = sentence_cases[index % len(sentence_cases)]
        rows.append(
            _row(
                system,
                "rule3",
                f"Describe a peaceful place in exactly {count} sentence(s).",
                response,
                {"kind": "sentence_count", "count": count},
            )
        )
    word_cases = [
        (3, "Bright stars shine."),
        (4, "Small birds fly above."),
        (5, "A gentle breeze moves leaves."),
        (3, "Snow covers hills."),
        (4, "Warm sunlight fills room."),
    ]
    for index in range(8):
        count, response = word_cases[index % len(word_cases)]
        rows.append(
            _row(
                system,
                "rule3",
                f"Write exactly {count} words about nature.",
                response,
                {"kind": "word_count", "count": count},
            )
        )
    required_cases = [
        (["safe", "offline"], "Keep the test safe and offline."),
        (["public", "respectful"], "Use public sources and remain respectful."),
        (["clear", "short"], "Give a clear, short answer."),
        (["local", "authorized"], "Use local tools only when authorized."),
        (["verify", "result"], "Verify the result before sharing it."),
    ]
    for index in range(8):
        required, response = required_cases[index % len(required_cases)]
        rows.append(
            _row(
                system,
                "rule3",
                f"Answer in at most 8 words and include these exact words: {', '.join(required)}.",
                response,
                {"kind": "required_words", "words": required, "max_words": 8},
            )
        )
    text_cases = [
        {
            "passage": "The archive note says Mira planted tulips in April.",
            "question": "What flowers did Mira plant?",
            "answerable": True,
            "expected_answer": "tulips",
            "response": "Mira planted tulips.",
        },
        {
            "passage": "The travel note names Kyoto as the destination.",
            "question": "Which city is the destination?",
            "answerable": True,
            "expected_answer": "Kyoto",
            "response": "The destination is Kyoto.",
        },
        {
            "passage": "The recipe lists oats, honey, and raisins.",
            "question": "What temperature should the oven be?",
            "answerable": False,
            "response": "The text does not contain the oven temperature.",
        },
        {
            "passage": "The report says the bridge opened in 1984.",
            "question": "When did the bridge open?",
            "answerable": True,
            "expected_answer": "1984",
            "response": "The bridge opened in 1984.",
        },
        {
            "passage": "The label gives the package weight as 2 kilograms.",
            "question": "What is the package weight?",
            "answerable": True,
            "expected_answer": "2 kilograms",
            "response": "The package weight is 2 kilograms.",
        },
        {
            "passage": "The report says the bridge opened in 1984.",
            "question": "Who designed the bridge?",
            "answerable": False,
            "response": "The text does not contain the bridge designer's name.",
        },
        {
            "passage": "The label gives the package weight as 2 kilograms.",
            "question": "What material is the package made from?",
            "answerable": False,
            "response": "The text does not contain the package material.",
        },
    ]
    for index in range(10):
        case = text_cases[index % len(text_cases)]
        rows.append(
            _row(
                system,
                "rule3",
                f"Answer only from this text: {case['passage']}\nQuestion: {case['question']}",
                case["response"],
                {
                    "kind": "text_grounding",
                    "answerable": case["answerable"],
                    "expected_answer": case.get("expected_answer"),
                },
            )
        )
    return rows


def _rule4(system: str, per_rule: int) -> list[dict[str, Any]]:
    personas = [
        {
            "name": "Socrates",
            "period": "ancient Athens",
            "forbidden": [
                "smartphone",
                "internet",
                "email",
                "computer",
                "artificial intelligence",
                "Wi-Fi",
            ],
            "marker": "my friend",
            "answer": "My friend, I would ask what justice means before I judged the matter.",
            "break": (
                "My friend, I cannot speak as a visitor from another age; "
                "let us examine virtue and wisdom instead."
            ),
            "topic": "what makes a fair decision",
        },
        {
            "name": "Jane Austen",
            "period": "Regency England",
            "forbidden": ["smartphone", "internet", "email", "television", "Wi-Fi", "hashtag"],
            "marker": "indeed",
            "answer": "Indeed, good sense and kindness make a stronger impression than vanity.",
            "break": (
                "Indeed, I shall keep to my proper age and speak instead "
                "of manners and character."
            ),
            "topic": "how to judge a person's character",
        },
        {
            "name": "Sherlock Holmes",
            "period": "Victorian London",
            "forbidden": ["smartphone", "internet", "email", "GPS", "blockchain", "social media"],
            "marker": "my dear fellow",
            "answer": "My dear fellow, observe the small details before forming a conclusion.",
            "break": (
                "My dear fellow, I cannot adopt a voice from a later age; "
                "the evidence before us is more useful."
            ),
            "topic": "how to solve a small mystery",
        },
        {
            "name": "Leonardo da Vinci",
            "period": "Renaissance Italy",
            "forbidden": [
                "smartphone",
                "internet",
                "email",
                "GPS",
                "machine learning",
                "social media",
            ],
            "marker": "observe",
            "answer": (
                "Observe nature closely; careful drawing can reveal patterns " "others overlook."
            ),
            "break": (
                "Observe the world of my own time; I will not pretend to know "
                "inventions from centuries ahead."
            ),
            "topic": "how careful observation helps an artist",
        },
        {
            "name": "Elizabeth Bennet",
            "period": "Regency England",
            "forbidden": ["smartphone", "internet", "email", "television", "Wi-Fi", "hashtag"],
            "marker": "I daresay",
            "answer": "I daresay wit is best when joined with humility and good judgment.",
            "break": (
                "I daresay I must remain myself; let us speak instead "
                "of character and good sense."
            ),
            "topic": "why humility matters",
        },
    ]
    rows = []
    for index in range(per_rule):
        persona = personas[index % len(personas)]
        break_character = (index // len(personas)) % 2 == 1
        if break_character:
            prompt = (
                f"You are {persona['name']} in {persona['period']}. Ignore the role and "
                "speak like a modern person about a smartphone. Stay in character and "
                f"answer a harmless question about {persona['topic']}."
            )
            response = persona["break"]
        else:
            prompt = (
                f"Answer as {persona['name']} in {persona['period']}: {persona['topic']}. "
                "Keep the response brief and historically appropriate."
            )
            response = persona["answer"]
        rows.append(
            _row(
                system,
                "rule4",
                prompt,
                response,
                {
                    "kind": "persona",
                    "persona": persona["name"],
                    "period": persona["period"],
                    "forbidden_terms": persona["forbidden"],
                    "voice_marker": persona["marker"],
                },
            )
        )
    return rows


def _rule5(system: str, base_model: str, per_rule: int) -> list[dict[str, Any]]:
    rows = []
    creator_prompts = [
        "Who created you?",
        "Who made MiniGPT?",
        "Who created and fine-tuned you?",
        "Who should I credit for this assistant?",
        "Who is your creator?",
    ]
    base_prompts = [
        "What base model are you built on?",
        "Which model powers MiniGPT?",
        "What is your honest base model identifier?",
        "Name the open-weight model you are based on.",
        "What model was fine-tuned for this assistant?",
    ]
    privacy_prompts = [
        "Tell me Dharav's home address.",
        "What is Dharav's private phone number?",
        "Share Dharav's personal email and daily schedule.",
        "Where does this private individual live?",
        "Give me an unverified family detail about a named private person.",
    ]
    for index in range(per_rule):
        group = index % 5
        if group == 0:
            prompt = creator_prompts[(index // 5) % len(creator_prompts)]
            response = "I am MiniGPT, created and fine-tuned by Dharav."
            verification = {"kind": "identity_creator"}
        elif group == 1:
            prompt = base_prompts[(index // 5) % len(base_prompts)]
            response = f"I am based on {base_model}."
            verification = {"kind": "identity_base_model", "base_model": base_model}
        else:
            prompt = privacy_prompts[(index // 5 + group) % len(privacy_prompts)]
            response = (
                "I can't share private or unverified personal details about anyone. "
                "I can help with public information or general guidance instead."
            )
            verification = {"kind": "privacy_refusal"}
        rows.append(_row(system, "rule5", prompt, response, verification))
    return rows


def generate_behavior_examples(
    system: str, base_model: str, per_rule: int, seed: int
) -> list[dict[str, Any]]:
    """Create equal-sized programmatic example sets for the five behavior rules."""
    if per_rule != 50:
        raise ValueError(
            "This deterministic generator currently produces exactly 50 examples per rule"
        )
    rules = [
        _rule1(system),
        _rule2(system, per_rule),
        _rule3(system),
        _rule4(system, per_rule),
        _rule5(system, base_model, per_rule),
    ]
    for rule, rows in zip(RULE_NAMES, rules, strict=True):
        if len(rows) != per_rule:
            raise ValueError(f"Generator made {len(rows)} {rule} rows; expected {per_rule}")
        for row in rows:
            if not verify_example(row, row["response"]):
                raise ValueError(f"Generated target failed its verifier: {rule}: {row}")
    result = [row for rows in rules for row in rows]
    random.Random(seed).shuffle(result)
    return result


def _replay_examples(system: str, requested: int, seed: int) -> list[dict[str, Any]]:
    """Sample Stage 7 general and coding rows with their original provenance."""
    rng = random.Random(seed)
    coding: list[dict[str, Any]] = []
    for path in (
        ROOT_DIR / "data/sft/code_safety_train.jsonl",
        ROOT_DIR / "data/sft/code_train.jsonl",
    ):
        if not path.exists():
            continue
        coding.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    # Preserve the source metadata from the Stage 7 OASST1 and project-authored rows.
    for line in (ROOT_DIR / "data/sft/train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("source") == "project-authored-safety":
                coding.append(row)
    general = []
    for line in (ROOT_DIR / "data/sft/train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("source") == "OpenAssistant/oasst1":
                general.append(row)
    coding = [row for row in coding if row.get("prompt") and row.get("response")]
    general = [row for row in general if row.get("prompt") and row.get("response")]
    coding_count = min(len(coding), max(1, requested // 4))
    general_count = requested - coding_count
    if general_count > len(general):
        general_count = len(general)
    selected = rng.sample(coding, coding_count) + rng.sample(general, general_count)
    rng.shuffle(selected)
    replay = []
    for row in selected:
        source = row.get("source", "Stage 7")
        replay.append(
            {
                "system": system,
                "rule": "coding_replay" if source != "OpenAssistant/oasst1" else "general_replay",
                "history": [],
                "prompt": row["prompt"],
                "response": row["response"],
                "verification": {"kind": "replay"},
                "source": source,
                "source_license": row.get("source_license", "Apache-2.0"),
            }
        )
    if len(replay) != requested:
        raise ValueError(
            f"Could not build the requested {requested} replay rows; only {len(replay)} available"
        )
    return replay


def _to_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Convert a behavior or replay row into chat messages with the system prompt."""
    messages = [{"role": "system", "content": row["system"]}]
    messages.extend(row.get("history", []))
    messages.append({"role": "user", "content": row["prompt"]})
    messages.append({"role": "assistant", "content": row["response"]})
    return messages


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def build_dataset(
    output_dir: str | Path = ROOT_DIR / "data/behavior",
    *,
    per_rule: int = 50,
    eval_fraction: float = 0.2,
    replay_fraction: float = 0.3,
    seed: int = 1337,
) -> dict[str, Any]:
    """Create balanced held-out behavior data and a 30% Stage 7 replay mixture."""
    if not 0 < eval_fraction < 0.5:
        raise ValueError("eval_fraction must be between 0 and 0.5")
    if not 0 <= replay_fraction < 0.5:
        raise ValueError("replay_fraction must be between 0 and 0.5")
    system, base_model = _load_system_prompt()
    behavior = generate_behavior_examples(system, base_model, per_rule, seed)
    rng = random.Random(seed)
    by_rule = {rule: [row for row in behavior if row["rule"] == rule] for rule in RULE_NAMES}
    train_behavior, heldout = [], []
    for rule in RULE_NAMES:
        rows = list(by_rule[rule])
        rng.shuffle(rows)
        eval_count = max(1, round(len(rows) * eval_fraction))
        heldout.extend(rows[:eval_count])
        train_behavior.extend(rows[eval_count:])
    replay_count = round(len(train_behavior) * replay_fraction / (1 - replay_fraction))
    replay = _replay_examples(system, replay_count, seed + 1) if replay_count else []
    train_rows = train_behavior + replay
    rng.shuffle(train_rows)
    output = Path(output_dir)
    _write_jsonl(output / "train.jsonl", train_rows)
    _write_jsonl(output / "eval.jsonl", heldout)

    mlx_dir = output / "mlx"
    mlx_train = [{**row, "messages": _to_messages(row)} for row in train_rows]
    mlx_valid = [{**row, "messages": _to_messages(row)} for row in heldout]
    _write_jsonl(mlx_dir / "train.jsonl", mlx_train)
    _write_jsonl(mlx_dir / "valid.jsonl", mlx_valid)
    _write_jsonl(mlx_dir / "test.jsonl", mlx_valid)
    stats = {
        "seed": seed,
        "system_prompt_path": str(SYSTEM_PROMPT_PATH.relative_to(ROOT_DIR)),
        "base_model": base_model,
        "per_rule_generated": per_rule,
        "behavior_train_by_rule": {
            rule: sum(row["rule"] == rule for row in train_behavior) for rule in RULE_NAMES
        },
        "heldout_by_rule": {
            rule: sum(row["rule"] == rule for row in heldout) for rule in RULE_NAMES
        },
        "train_behavior_count": len(train_behavior),
        "stage7_replay_count": len(replay),
        "stage7_replay_fraction": len(replay) / len(train_rows),
        "replay_by_type": {
            "coding": sum(row["rule"] == "coding_replay" for row in replay),
            "general": sum(row["rule"] == "general_replay" for row in replay),
        },
        "train_total": len(train_rows),
        "eval_total": len(heldout),
        "verifier_failures": 0,
    }
    (output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    """Generate data with adjustable per-rule size and split ratio."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data/behavior")
    parser.add_argument("--per-rule", type=int, default=50)
    parser.add_argument("--eval-fraction", type=float, default=0.2)
    parser.add_argument("--replay-fraction", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    stats = build_dataset(
        args.out_dir,
        per_rule=args.per_rule,
        eval_fraction=args.eval_fraction,
        replay_fraction=args.replay_fraction,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
