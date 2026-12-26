"""Report stochastic-monotonicity violations for layer transport kernels."""

import csv
from pathlib import Path
from typing import Annotated

import numpy as np
import structlog
import typer

from src.rollout.main import ModelConfig, compute_attention_kernels
from src.util.pydantic import load_config

logger = structlog.get_logger()


def measure_kernel(kernel: np.ndarray, threshold: float) -> dict[str, float | int]:
    """Count stochastic-monotonicity violations and gaps for one layer kernel."""
    cumulative = np.cumsum(kernel.astype(np.float64), axis=-1)
    triple_count = 0
    literal_count = 0
    literal_sum = 0.0
    threshold_count = 0
    threshold_sum = 0.0
    maximum = 0.0
    for row_index in range(cumulative.shape[0] - 1):
        gaps = (cumulative[row_index + 1 :] - cumulative[row_index][None, :]).ravel()
        positive = gaps[gaps > 0.0]
        above_threshold = gaps[gaps > threshold]
        triple_count += gaps.size
        literal_count += positive.size
        literal_sum += positive.sum()
        threshold_count += above_threshold.size
        threshold_sum += above_threshold.sum()
        if positive.size:
            maximum = max(maximum, float(positive.max()))
    return {
        "triple_count": triple_count,
        "literal_count": literal_count,
        "literal_sum": literal_sum,
        "threshold_count": threshold_count,
        "threshold_sum": threshold_sum,
        "max_gap": maximum,
    }


def finalize(
    values: dict[str, float | int],
    *,
    layer: str | int,
) -> dict[str, float | int | str]:
    """Convert raw violation counts and sums into rates and mean shortfalls."""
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


def main(
    profiles: Annotated[
        Path | None,
        typer.Option("--profiles", help="NPZ archive containing transport kernels."),
    ] = None,
    rollout_config: Annotated[
        Path | None,
        typer.Option("--rollout-config", help="ALiBi ModelConfig YAML defining layer kernels."),
    ] = None,
    kernel_key: Annotated[
        str,
        typer.Option("--kernel-key", help="NPZ key for the unmixed transport kernels A^(t)."),
    ] = "mean_transport_kernel",
    threshold: Annotated[
        float,
        typer.Option("--threshold", help="Tolerance threshold for monotonicity violations."),
    ] = 1e-6,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional CSV path to save per-layer and aggregate rows."),
    ] = None,
) -> None:
    """Analyze layer kernels stored in an NPZ file or defined by an ALiBi config."""
    if (profiles is None) == (rollout_config is None):
        raise ValueError("Provide exactly one of --profiles or --rollout-config")

    if profiles is not None:
        with np.load(profiles) as archive:
            if kernel_key not in archive:
                available = ", ".join(archive.files)
                raise KeyError(f"{kernel_key!r} not found; available keys: {available}")
            kernels = archive[kernel_key]
    else:
        assert rollout_config is not None
        config = load_config(rollout_config, ModelConfig)
        kernels = np.stack(compute_attention_kernels(config))

    if kernels.ndim != 3 or kernels.shape[-1] != kernels.shape[-2]:
        raise ValueError("Expected kernels with shape [layers, positions, positions]")

    raw_rows = [measure_kernel(kernel, threshold) for kernel in kernels]
    totals = {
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
    rows = [finalize(row, layer=layer_index) for layer_index, row in enumerate(raw_rows)]
    rows.append(finalize(totals, layer="all"))

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    logger.info("Computed monotonicity summary", threshold=threshold, **rows[-1])


if __name__ == "__main__":
    typer.run(main)
