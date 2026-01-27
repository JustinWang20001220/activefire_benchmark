#!/usr/bin/env python3
"""Plot benchmark timing distributions and stage breakdown pie chart.

Usage:
    python src/utils/plot_benchmark_metrics.py --input logs/pipeline_benchmark_results_7585931.csv --output-dir plots

The script saves four PNGs:
- <basename>_preprocess_distribution.png
- <basename>_inferencing_distribution.png
- <basename>_stitch_distribution.png
- <basename>_stage_average_pie.png
"""

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import pandas as pd

import matplotlib

# Use a headless backend for environments without display servers.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Target metric columns and human-readable labels.
METRICS: Tuple[Tuple[str, str], ...] = (
    ("preprocess_total_time_sec", "Preprocess Time (s)"),
    ("inferencing_time_sec", "Inferencing Time (s)"),
    ("stitch_time_sec", "Stitch Time (s)"),
)


def compute_stats(series: pd.Series) -> Dict[str, float]:
    """Return summary statistics for a numeric series."""
    clean = series.dropna()
    return {
        "mean": clean.mean(),
        "median": clean.median(),
        "min": clean.min(),
        "max": clean.max(),
        "count": clean.count(),
    }


def format_stats_text(label: str, stats: Dict[str, float]) -> str:
    return (
        f"{label}\n"
        f"mean: {stats['mean']:.2f}s\n"
        f"median: {stats['median']:.2f}s\n"
        f"min: {stats['min']:.2f}s\n"
        f"max: {stats['max']:.2f}s\n"
        f"n: {stats['count']}"
    )


def plot_distribution(series: pd.Series, label: str, output_path: Path) -> Dict[str, float]:
    """Plot histogram distribution and annotate with summary stats."""
    stats = compute_stats(series)
    if stats["count"] == 0:
        return stats

    plt.figure(figsize=(8, 5))
    plt.hist(series.dropna(), bins="auto", color="#4C72B0", edgecolor="black", alpha=0.8)
    plt.title(f"{label} Distribution")
    plt.xlabel("Seconds")
    plt.ylabel("Count")

    ax = plt.gca()
    ax.axvline(stats["mean"], color="red", linestyle="--", linewidth=1.5, label="mean")
    ax.axvline(stats["median"], color="green", linestyle=":", linewidth=1.5, label="median")
    ax.legend()

    text = format_stats_text(label, stats)
    ax.text(
        0.98,
        0.98,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8, "boxstyle": "round"},
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return stats


def plot_stage_pie(stage_means: Dict[str, float], total_mean: float, output_path: Path) -> None:
    """Plot pie chart of average stage contributions."""
    labels: Iterable[str] = []
    values: Iterable[float] = []

    labels = []
    values = []
    for col, label in METRICS:
        if col in stage_means:
            labels.append(label)
            values.append(stage_means[col])

    stage_sum = sum(values)
    remainder = max(total_mean - stage_sum, 0.0)
    if remainder > 1e-6:
        labels.append("Other")
        values.append(remainder)

    if total_mean <= 0 or sum(values) <= 0:
        return

    def autopct(pct: float) -> str:
        seconds = pct * total_mean / 100.0
        return f"{pct:.1f}% ({seconds:.1f}s)"

    plt.figure(figsize=(6, 6))
    plt.pie(values, labels=labels, autopct=autopct, startangle=90)
    plt.title(f"Average Stage Contribution (mean times)\nTotal Pipeline Time: {total_mean:.2f}s")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot benchmark timing distributions and stage pie chart.")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV file from pipeline benchmark")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory to write plot images")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_csv: Path = args.input
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    basename = input_csv.stem

    stage_means: Dict[str, float] = {}
    stats_summary: Dict[str, Dict[str, float]] = {}

    for col, label in METRICS:
        if col not in df.columns:
            print(f"[skip] column missing: {col}")
            continue
        series = df[col].dropna()
        stats = plot_distribution(series, label, output_dir / f"{basename}_{col}_distribution.png")
        stats_summary[col] = stats
        if stats["count"] > 0:
            stage_means[col] = stats["mean"]
            print(format_stats_text(label, stats))

    if "total_pipeline_time_sec" in df.columns:
        total_mean = df["total_pipeline_time_sec"].dropna().mean()
    else:
        total_mean = sum(stage_means.values())

    if stage_means and total_mean:
        pie_path = output_dir / f"{basename}_stage_average_pie.png"
        plot_stage_pie(stage_means, total_mean, pie_path)
        print(f"Saved pie chart to {pie_path}")
    else:
        print("Pie chart skipped: missing stage means or total time.")


if __name__ == "__main__":
    main()
