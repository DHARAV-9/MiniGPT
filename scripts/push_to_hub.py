"""Upload an evaluated merged Qwen code model to Hugging Face (dry-run by default)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    """Preview files; require explicit upload and confirmation flags to publish."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument(
        "--dry-run", action="store_true", help="List files without contacting the Hub (default)."
    )
    parser.add_argument(
        "--upload", action="store_true", help="Perform the upload; requires --confirm-upload."
    )
    parser.add_argument(
        "--confirm-upload",
        action="store_true",
        help="Explicit confirmation required for publication.",
    )
    args = parser.parse_args()
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")
    files = sorted(
        path.relative_to(args.model_dir).as_posix()
        for path in args.model_dir.rglob("*")
        if path.is_file()
    )
    if not args.upload:
        print(
            f"Dry run: would upload {len(files)} file(s) from {args.model_dir} to {args.repo_id}."
        )
        for file in files:
            print(file)
        print(
            "No files were uploaded. Pass --upload --confirm-upload only after "
            "reviewing this preview."
        )
        return
    if not args.confirm_upload:
        raise ValueError(
            "Refusing to publish: add --confirm-upload only after the user explicitly "
            "approves upload."
        )
    if args.evaluation is None or not args.evaluation.is_file():
        raise ValueError("Publishing requires a passing --evaluation JSON report.")
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    if not evaluation.get("acceptance", {}).get("passed", False):
        raise ValueError("The evaluation report did not pass all release gates.")
    card_path = args.model_dir / "README.md"
    if not card_path.is_file():
        raise ValueError(
            "Publishing requires a completed README.md model card in the model directory."
        )
    card_text = card_path.read_text(encoding="utf-8").casefold()
    if "not measured" in card_text or "pending" in card_text:
        raise ValueError(
            "Publishing is blocked while the model card contains pending/unmeasured results."
        )
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError("Hub upload requires `huggingface_hub`; install `.[finetune]`.") from exc
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    result = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=args.model_dir,
        commit_message="Publish reduced-over-refusal Qwen Coder fine-tune",
    )
    print(result)


if __name__ == "__main__":
    main()
