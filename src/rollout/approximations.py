"""Corpus-rollout approximation-error computations from rollout profiles."""

from collections.abc import Mapping, Sequence
import csv
from pathlib import Path
from typing import get_args

from jaxtyping import Float
import numpy as np
from numpy.typing import NDArray

from src.metrics.metrics import AggregationLevel, RolloutVariant, normalized_wasserstein_1
from src.util.profiles import normalize_profile

APPROXIMATION_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("input_average", "joint", "cross_layer"),
    ("joint", "mean_field", "within_layer"),
    ("input_average", "mean_field", "combined"),
)


def compute_approximation_rows(
    profiles: Mapping[str, Mapping[str, Float[NDArray, " sequence_length"]]],
) -> list[dict[str, str | float]]:
    """
    Compute cross-layer, within-layer, and combined normalized W1 errors per variant.

    Args:
        profiles: Mapping from aggregation level to variant profile vectors.

    Returns:
        List of row dictionaries containing ``variant``, ``cross_layer``, ``within_layer``, and ``combined``.

    """
    aggregation_levels: tuple[str, ...] = get_args(AggregationLevel)
    missing = [level for level in aggregation_levels if level not in profiles]
    if missing:
        raise ValueError(f"Missing aggregation levels: {', '.join(missing)}")
    common_variants = [
        variant
        for variant in get_args(RolloutVariant)
        if all(variant in profiles[level] for level in aggregation_levels)
    ]
    rows: list[dict[str, str | float]] = []
    for variant in common_variants:
        row: dict[str, str | float] = {"variant": variant}
        for left, right, label in APPROXIMATION_PAIRS:
            row[label] = normalized_wasserstein_1(profiles[left][variant], profiles[right][variant])
        rows.append(row)
    return rows


def save_approximation_csv(
    rows: Sequence[Mapping[str, str | float]],
    *,
    output_path: Path,
) -> None:
    """
    Write approximation-error rows to a CSV file.

    Args:
        rows: Sequence of row dictionaries returned by ``compute_approximation_rows``.
        output_path: Destination CSV path.

    """
    if not rows:
        raise ValueError("Cannot write an empty approximation-metrics CSV")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_approximation_metrics(result_dir: Path) -> list[dict[str, str | float]]:
    """
    Load saved rollout outputs from ``result_dir`` and write ``approximation_metrics.csv``.

    Args:
        result_dir: Rollout directory containing ``metrics.csv`` and ``rollout_results.npz``.

    Returns:
        Written approximation-error rows.

    """
    with (result_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        metric_rows = list(csv.DictReader(stream))
    aggregation_levels: tuple[str, ...] = get_args(AggregationLevel)
    present_aggregations = list(dict.fromkeys(row["aggregation"] for row in metric_rows))
    missing = sorted(set(aggregation_levels).difference(present_aggregations))
    if missing:
        raise ValueError(f"{result_dir}: missing aggregation levels: {', '.join(missing)}")

    variants_by_agg = {
        aggregation: [row["variant"] for row in metric_rows if row["aggregation"] == aggregation]
        for aggregation in aggregation_levels
    }
    common = set(variants_by_agg[aggregation_levels[0]])
    for aggregation in aggregation_levels[1:]:
        common &= set(variants_by_agg[aggregation])

    with np.load(result_dir / "rollout_results.npz", allow_pickle=False) as bundle:
        profiles: dict[str, dict[str, Float[NDArray, " sequence_length"]]] = {
            aggregation: {
                variant: normalize_profile(bundle[f"profile_{aggregation}_{variant}"])
                for variant in variants_by_agg[aggregation]
                if variant in common
            }
            for aggregation in aggregation_levels
        }

    rows = compute_approximation_rows(profiles)
    save_approximation_csv(rows, output_path=result_dir / "approximation_metrics.csv")
    return rows
