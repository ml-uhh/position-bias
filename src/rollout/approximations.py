"""Compute corpus-rollout approximation errors from saved profile bundles."""

import csv
from pathlib import Path
from typing import Annotated, get_args

import numpy as np
import structlog
import typer

from src.metrics.metrics import AggregationLevel, normalized_wasserstein_1
from src.util.profiles import normalize_profile

logger = structlog.get_logger()


def compute(result_dir: Path) -> list[dict[str, str | float]]:
    """Compute cross-layer, within-layer, and combined W1 errors for one rollout directory."""
    with (result_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        metric_rows = list(csv.DictReader(stream))

    aggregation_levels: tuple[str, ...] = get_args(AggregationLevel)
    aggregations = list(dict.fromkeys(row["aggregation"] for row in metric_rows))
    required = set(aggregation_levels)
    if not required.issubset(aggregations):
        missing = ", ".join(sorted(required.difference(aggregations)))
        raise ValueError(f"{result_dir}: missing aggregation levels: {missing}")

    variants = {
        aggregation: [row["variant"] for row in metric_rows if row["aggregation"] == aggregation]
        for aggregation in aggregation_levels
    }
    common = set(variants[aggregation_levels[0]])
    for aggregation in aggregation_levels[1:]:
        common &= set(variants[aggregation])

    with np.load(result_dir / "rollout_results.npz") as bundle:
        profiles: dict[tuple[str, str], np.ndarray] = {
            (aggregation, variant): normalize_profile(bundle[f"profile_{aggregation}_{variant}"])
            for aggregation in aggregation_levels
            for variant in variants[aggregation]
            if variant in common
        }

    pairs = (
        ("input_average", "joint", "cross_layer"),
        ("joint", "mean_field", "within_layer"),
        ("input_average", "mean_field", "combined"),
    )
    rows: list[dict[str, str | float]] = []
    for variant in variants["mean_field"]:
        if variant not in common:
            continue
        row: dict[str, str | float] = {"variant": variant}
        for left, right, label in pairs:
            row[label] = normalized_wasserstein_1(
                profiles[left, variant],
                profiles[right, variant],
            )
        rows.append(row)

    output = result_dir / "approximation_metrics.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(
    result_dirs: Annotated[
        list[Path],
        typer.Argument(help="Rollout result directories containing rollout_results.npz."),
    ],
) -> None:
    """Compute approximation-ladder metrics for each supplied result directory."""
    for result_dir in result_dirs:
        rows = compute(result_dir)
        for row in rows:
            logger.info("Approximation ladder row", result_dir=str(result_dir), **row)


if __name__ == "__main__":
    typer.run(main)
