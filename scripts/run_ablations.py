"""Run short equal-budget, one-factor-at-a-time GPT ablations."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from minigpt.config import GPTConfig, TrainConfig, load_config  # noqa: E402
from minigpt.dataset import BatchSampler  # noqa: E402
from minigpt.model.gpt import GPT  # noqa: E402
from minigpt.utils import get_device, set_seed  # noqa: E402
from scripts._plotting import Canvas  # noqa: E402

FACTORS: dict[str, object] = {
    "n_layer": 2,
    "n_head": 2,
    "n_embd": 64,
    "block_size": 64,
    "dropout": 0.0,
}
BLUE = (42, 93, 170)
ORANGE = (215, 105, 35)


def _evaluate(
    model: GPT, sampler: BatchSampler, batch_size: int, iters: int, device: torch.device
) -> float:
    """Estimate validation cross-entropy across fixed-count random batches."""
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(iters):
            x, y = sampler.get_batch("val", batch_size, device=device)
            _, loss = model(x, y)
            assert loss is not None
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def _run_one(
    model_config: GPTConfig,
    data_dir: Path,
    steps: int,
    eval_iters: int,
    batch_size: int,
    train_config: TrainConfig,
    seed: int,
    device: torch.device,
) -> float:
    """Train one configuration for a fixed number of CPU/GPU steps and evaluate it."""
    set_seed(seed)
    model = GPT(model_config).to(device)
    optimizer = model.configure_optimizer(train_config)
    sampler = BatchSampler(data_dir, model_config.block_size, seed=seed)
    for _ in range(steps):
        x, y = sampler.get_batch("train", batch_size, device=device)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
        optimizer.step()
    return _evaluate(model, sampler, batch_size, eval_iters, device)


def _draw_plot(rows: list[dict[str, str]], output: Path) -> None:
    """Draw paired baseline/variant validation losses for the five factors."""
    width, height = 1100, 650
    canvas = Canvas(width, height)
    left, right, top, bottom = 90, 1050, 90, 520
    maximum = max(float(row["val_loss"]) for row in rows) * 1.08
    for tick in range(6):
        y = top + tick * (bottom - top) // 5
        canvas.line(left, y, right, y, (224, 228, 233))
    canvas.line(left, top, left, bottom, (40, 44, 50), 2)
    canvas.line(left, bottom, right, bottom, (40, 44, 50), 2)
    canvas.text(100, 28, "ABLATION VALIDATION LOSS", (35, 40, 48), 3)
    by_factor: dict[str, list[float]] = {}
    for row in rows:
        by_factor.setdefault(row["factor"], []).append(float(row["val_loss"]))
    factors = list(by_factor)
    group_width = (right - left) / len(factors)
    bar_width = 20
    for index, factor in enumerate(factors):
        values = by_factor[factor]
        center = left + round((index + 0.5) * group_width)
        for variant_index, value in enumerate(values):
            bar_x = center + (variant_index * 2 - 1) * (bar_width + 2) // 2
            bar_y = bottom - round(value / maximum * (bottom - top))
            color = BLUE if variant_index == 0 else ORANGE
            for x in range(bar_x, bar_x + bar_width):
                canvas.line(x, bar_y, x, bottom, color)
        canvas.text(center - 30, bottom + 18, factor, (35, 40, 48), 2)
    canvas.text(335, 585, "BASELINE BLUE  VARIANT ORANGE", (35, 40, 48), 2)
    canvas.save(output)


def run_ablations(
    config_path: Path = Path("configs/tiny.yaml"),
    data_dir: Path | None = None,
    output_csv: Path = Path("results/ablations.csv"),
    output_plot: Path = Path("docs/ablations.png"),
    steps: int = 100,
    eval_iters: int = 10,
    batch_size: int = 16,
    seed: int = 1337,
) -> list[dict[str, str]]:
    """Run the baseline plus one alternate setting for each factor."""
    if steps <= 0 or eval_iters <= 0 or batch_size <= 0:
        raise ValueError("steps, eval_iters, and batch_size must all be positive.")
    base = load_config(config_path)
    model_base = base.model
    data_path = data_dir or Path(base.data.path)
    train_config = replace(base.train, max_steps=steps, batch_size=batch_size)
    device = get_device()
    rows: list[dict[str, str]] = []
    for factor, variant in FACTORS.items():
        baseline = getattr(model_base, factor)
        for label, value in (("baseline", baseline), ("variant", variant)):
            values = asdict(model_base)
            values[factor] = value
            model_config = GPTConfig(**values)
            val_loss = _run_one(
                model_config,
                data_path,
                steps,
                eval_iters,
                batch_size,
                train_config,
                seed,
                device,
            )
            row = {
                "factor": factor,
                "setting": label,
                "value": str(value),
                "steps": str(steps),
                "seed": str(seed),
                "val_loss": f"{val_loss:.6f}",
            }
            rows.append(row)
            print(
                f"{factor} {label}={value}: val_loss={val_loss:.4f} "
                f"after {steps} steps on {device}"
            )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _draw_plot(rows, output_plot)
    return rows


def main() -> None:
    """Run ablations from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--data_dir", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval_iters", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    run_ablations(
        args.config,
        args.data_dir,
        steps=args.steps,
        eval_iters=args.eval_iters,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
