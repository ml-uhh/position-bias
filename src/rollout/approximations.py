"""Corpus-rollout approximation-error computations from rollout profiles."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import get_args

from jaxtyping import Float
import numpy as np

from src.metrics.metrics import (
    AggregationLevel,
    RolloutVariant,
    normalized_wasserstein_1,
)
from src.util.checkpoint import atomic_write_csv

APPROXIMATION_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("input_average", "joint", "cross_layer"),
    ("joint", "mean_field", "within_layer"),
    ("input_average", "mean_field", "combined"),
)


def compute_approximation_rows(
    profiles: Mapping[str, Mapping[str, Float[np.ndarray, " sequence_length"]]],
) -> list[dict[str, str | float]]:
    """
    Compute cross-layer, within-layer, and combined normalized W1 errors per variant.

    Args:
        profiles: Mapping from aggregation level to variant profile vectors.

    Returns:
        List of row dictionaries containing `variant`, `cross_layer`, `within_layer`, and `combined`.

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
            row[label] = normalized_wasserstein_1(
                profiles[left][variant], profiles[right][variant]
            )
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
        rows: Sequence of row dictionaries returned by `compute_approximation_rows`.
        output_path: Destination CSV path.

    """
    if not rows:
        raise ValueError("Cannot write an empty approximation-metrics CSV.")
    atomic_write_csv(output_path, rows)
