"""Stochastic-monotonicity violation diagnostics for layer transport kernels."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import einops
from jaxtyping import Float
import numpy as np

from src.util.checkpoint import atomic_write_csv


def measure_kernel(
    kernel: Float[np.ndarray, "sequence_length sequence_length"],
    *,
    threshold: float,
) -> dict[str, float | int]:
    """
    Count stochastic-monotonicity violations and shortfalls for one layer kernel.

    Args:
        kernel: Square row-stochastic transport kernel.
        threshold: Positive tolerance above which a CDF gap counts as a threshold violation.

    Returns:
        Dictionary of raw triple counts, violation counts, gap sums, and maximum gap.

    """
    cumulative: Float[np.ndarray, "sequence_length sequence_length"] = np.cumsum(
        np.asarray(kernel, dtype=np.float64),
        axis=-1,
    )
    triple_count = 0
    literal_count = 0
    literal_sum = 0.0
    threshold_count = 0
    threshold_sum = 0.0
    max_gap = 0.0
    for row_index in range(cumulative.shape[0] - 1):
        reference: Float[np.ndarray, "1 sequence_length"] = einops.rearrange(
            cumulative[row_index],
            "pos -> 1 pos",
        )
        gaps: Float[np.ndarray, " flat_gaps"] = einops.rearrange(
            cumulative[row_index + 1 :] - reference,
            "rows pos -> (rows pos)",
        )
        positive: Float[np.ndarray, " positive_gaps"] = gaps[gaps > 0.0]
        above_threshold: Float[np.ndarray, " threshold_gaps"] = gaps[gaps > threshold]
        triple_count += int(gaps.size)
        literal_count += int(positive.size)
        literal_sum += float(positive.sum())
        threshold_count += int(above_threshold.size)
        threshold_sum += float(above_threshold.sum())
        if positive.size:
            max_gap = max(max_gap, float(positive.max()))
    return {
        "triple_count": triple_count,
        "literal_count": literal_count,
        "literal_sum": literal_sum,
        "threshold_count": threshold_count,
        "threshold_sum": threshold_sum,
        "max_gap": max_gap,
    }


def finalize_row(
    values: Mapping[str, float | int],
    *,
    layer: str | int,
) -> dict[str, float | int | str]:
    """
    Convert raw violation counts and gap sums into rates and mean shortfalls.

    Args:
        values: Raw counters returned by `measure_kernel` or summed across layers.
        layer: Layer index label or `"all"` for the aggregate row.

    Returns:
        Dictionary ready for CSV serialization.

    """
    triples = int(values["triple_count"])
    literal_count = int(values["literal_count"])
    threshold_count = int(values["threshold_count"])
    literal_sum = float(values["literal_sum"])
    threshold_sum = float(values["threshold_sum"])
    return {
        "layer": layer,
        "triple_count": triples,
        "literal_violation_rate": literal_count / triples,
        "literal_conditional_mean": literal_sum / max(literal_count, 1),
        "literal_unconditional_mean": literal_sum / triples,
        "threshold_violation_rate": threshold_count / triples,
        "threshold_conditional_mean": threshold_sum / max(threshold_count, 1),
        "threshold_unconditional_mean": threshold_sum / triples,
        "max_gap": float(values["max_gap"]),
    }


def analyze_kernels(
    kernels: Float[np.ndarray, "num_layers sequence_length sequence_length"],
    *,
    threshold: float,
) -> list[dict[str, float | int | str]]:
    """
    Compute per-layer and aggregate stochastic-monotonicity diagnostics.

    Args:
        kernels: Layerwise square transport kernels.
        threshold: Positive tolerance for thresholded violation statistics.

    Returns:
        List containing one row per layer followed by an `"all"` aggregate row.

    """
    kernel_array: Float[np.ndarray, "num_layers sequence_length sequence_length"] = (
        np.asarray(
            kernels,
            dtype=np.float64,
        )
    )
    if kernel_array.ndim != 3 or kernel_array.shape[-1] != kernel_array.shape[-2]:
        raise ValueError("Expected kernels with shape [layers, positions, positions]")
    raw_rows = [measure_kernel(kernel, threshold=threshold) for kernel in kernel_array]
    totals: dict[str, float | int] = {
        name: sum(float(row[name]) for row in raw_rows)
        for name in (
            "triple_count",
            "literal_count",
            "literal_sum",
            "threshold_count",
            "threshold_sum",
        )
    }
    totals["max_gap"] = max(float(row["max_gap"]) for row in raw_rows)
    rows = [
        finalize_row(row, layer=layer_index) for layer_index, row in enumerate(raw_rows)
    ]
    rows.append(finalize_row(totals, layer="all"))
    return rows


def write_monotonicity_csv(
    rows: Sequence[Mapping[str, float | int | str]],
    *,
    output_path: Path,
) -> None:
    """
    Write monotonicity diagnostic rows to a CSV file.

    Args:
        rows: Sequence of row dictionaries returned by `analyze_kernels`.
        output_path: Destination CSV path.

    """
    if not rows:
        raise ValueError("Cannot write an empty monotonicity CSV.")
    atomic_write_csv(output_path, rows)
