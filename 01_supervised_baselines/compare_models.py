"""Aggregate and visualize test metrics across all models in 01_supervised_baselines/outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASELINE_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUTS_DIR = BASELINE_ROOT / "outputs"


def collect_metrics(outputs_dir: Path) -> list[dict[str, object]]:
    """Scan outputs/*/*_test_metrics.json and return sorted benchmark rows."""
    rows: list[dict[str, object]] = []
    for json_path in sorted(outputs_dir.rglob("*_test_metrics.json")):
        with open(json_path) as f:
            data = json.load(f)
        model_tag = json_path.stem.replace("_test_metrics", "")
        per_dice = data.get("per_class_dice", {})
        row: dict[str, object] = {
            "model": model_tag,
            "run_dir": json_path.parent.name,
            "mDice": float(data["mDice"]),
            "mIoU": float(data["mIoU"]),
        }
        for cls_name, score in per_dice.items():
            row[f"Dice_{cls_name}"] = float(score)
        rows.append(row)

    rows.sort(key=lambda r: float(r["mDice"]), reverse=True)
    return rows


def save_comparison_outputs(outputs_dir: Path) -> tuple[Path, Path]:
    """Write benchmark_summary.csv and grouped bar chart benchmark_comparison.png."""
    rows = collect_metrics(outputs_dir)
    if not rows:
        raise FileNotFoundError(f"No *_test_metrics.json files found under {outputs_dir}")

    csv_path = outputs_dir / "benchmark_summary.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Print clean Markdown table
    headers = ["model", "mDice", "mIoU"] + [k for k in fieldnames if k.startswith("Dice_")]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for r in rows:
        vals = [str(r["model"])] + [f"{float(r[h]):.4f}" for h in headers[1:]]
        print("| " + " | ".join(vals) + " |")

    # Grouped bar chart for mDice, mIoU, and foreground classes
    plot_metrics = ["mDice", "mIoU"] + [k for k in fieldnames if k.startswith("Dice_")]
    models = [str(r["model"]) for r in rows]
    x = np.arange(len(plot_metrics))
    width = 0.8 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, r in enumerate(rows):
        scores = [float(r[m]) for m in plot_metrics]
        offset = (i - (len(models) - 1) / 2.0) * width
        ax.bar(x + offset, scores, width=width, label=str(r["model"]))

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("Dice_", "") for m in plot_metrics], rotation=20, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("5-Class BCSS Supervised Segmentation Benchmark Comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()

    png_path = outputs_dir / "benchmark_comparison.png"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return csv_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare all evaluated BCSS baseline models.")
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    args = parser.parse_args()
    csv_path, png_path = save_comparison_outputs(args.outputs_dir)
    print(f"\nSaved summary -> {csv_path}\nSaved chart -> {png_path}")


if __name__ == "__main__":
    main()
