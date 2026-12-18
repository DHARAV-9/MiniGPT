"""Plot train/validation CSV metrics as a dependency-free PNG."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts._plotting import Canvas  # noqa: E402

BLUE = (42, 93, 170)
ORANGE = (215, 105, 35)
GRID = (225, 229, 235)
INK = (35, 40, 48)


def _read_metrics(path: Path) -> list[dict[str, float]]:
    """Read step, train_loss, and val_loss rows from a metrics CSV."""
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"step", "train_loss", "val_loss"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Metrics CSV must contain columns {sorted(required)}.")
        rows = [
            {key: float(row[key]) for key in required}
            for row in reader
            if row.get("train_loss") and row.get("val_loss")
        ]
    if not rows:
        raise ValueError(f"No complete metric rows in {path}.")
    return rows


def plot_metrics(input_path: Path, output_path: Path) -> Path:
    """Draw train and validation loss against step and mark best validation step."""
    rows = _read_metrics(input_path)
    width, height = 1000, 620
    canvas = Canvas(width, height)
    left, right, top, bottom = 100, 950, 90, 520
    steps = [row["step"] for row in rows]
    losses = [row[key] for row in rows for key in ("train_loss", "val_loss")]
    low = min(losses)
    high = max(losses)
    padding = max((high - low) * 0.08, 0.05)
    low, high = max(0.0, low - padding), high + padding
    xspan, yspan = max(max(steps) - min(steps), 1.0), max(high - low, 1e-6)

    def point(step: float, loss: float) -> tuple[int, int]:
        px = left + round((step - min(steps)) / xspan * (right - left))
        py = bottom - round((loss - low) / yspan * (bottom - top))
        return px, py

    for tick in range(6):
        y = top + tick * (bottom - top) // 5
        canvas.line(left, y, right, y, GRID)
        canvas.text(18, y - 7, f"{high - tick * (high - low) / 5:.1f}", INK, 2)
    canvas.line(left, top, left, bottom, INK, 2)
    canvas.line(left, bottom, right, bottom, INK, 2)
    canvas.text(100, 28, "TRAIN AND VALIDATION LOSS", INK, 3)
    canvas.text(400, 560, "TRAIN BLUE  VAL ORANGE", INK, 2)
    for tick in range(6):
        step = min(steps) + tick * (max(steps) - min(steps)) / 5
        x = left + tick * (right - left) // 5
        canvas.text(x - 12, bottom + 10, f"{step:g}", INK, 2)

    def draw_series(key: str, color: tuple[int, int, int]) -> None:
        coords = [point(row["step"], row[key]) for row in rows]
        for start, end in zip(coords, coords[1:], strict=False):
            canvas.line(*start, *end, color, 3)

    draw_series("train_loss", BLUE)
    draw_series("val_loss", ORANGE)
    best = min(rows, key=lambda row: row["val_loss"])
    best_x, best_y = point(best["step"], best["val_loss"])
    canvas.line(best_x, top, best_x, bottom, (150, 150, 150), 1)
    canvas.line(best_x - 7, best_y, best_x + 7, best_y, (190, 35, 35), 5)
    canvas.text(600, 585, f"BEST STEP {best['step']:g}", (160, 30, 30), 2)
    canvas.save(output_path)
    return output_path


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("logs/metrics.csv"))
    parser.add_argument("--output", type=Path, default=Path("docs/loss_curve.png"))
    args = parser.parse_args()
    print(f"Saved loss curve to {plot_metrics(args.input, args.output)}")


if __name__ == "__main__":
    main()
