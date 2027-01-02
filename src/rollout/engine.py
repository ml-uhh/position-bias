"""Stateless pure-NumPy float64 residual-aware attention rollout engine."""

from collections.abc import Sequence

import einops
from jaxtyping import Bool, Float
import numpy as np

NEGATIVE_ENTRY_TOL = -1e-6
CAUSAL_LEAK_TOL = 1e-4
ROW_STOCHASTIC_TOL = 1e-4
NORM_FLOOR = 1e-300


def add_residual(
    attention_scores: Float[np.ndarray, "sequence_length sequence_length"],
    *,
    attention_weight: float,
) -> Float[np.ndarray, "sequence_length sequence_length"]:
    """
    Form the residual-mixed transition operator `(1 - lambda) I + lambda A`.

    Args:
        attention_scores: Row-stochastic attention kernel matrix.
        attention_weight: Scalar mixing coefficient in `[0, 1]`.

    Returns:
        Float64 residual-mixed transition operator matrix.

    """
    if not 0.0 <= attention_weight <= 1.0:
        raise ValueError(f"attention_weight must lie in [0, 1], got {attention_weight}")
    kernel: Float[np.ndarray, "sequence_length sequence_length"] = np.asarray(
        attention_scores,
        dtype=np.float64,
    )
    sequence_length = kernel.shape[0]
    return (1.0 - attention_weight) * np.eye(
        sequence_length, dtype=np.float64
    ) + attention_weight * kernel


def rollout_matrix(
    layer_operators: Sequence[Float[np.ndarray, "sequence_length sequence_length"]],
) -> Float[np.ndarray, "sequence_length sequence_length"]:
    """
    Compute the full rollout product `R_{T-1} @ ... @ R_0`.

    Args:
        layer_operators: Sequence of residual-mixed transition matrices ordered from input layer to output layer.

    Returns:
        Float64 rollout matrix of shape `(sequence_length, sequence_length)`.

    """
    if len(layer_operators) == 0:
        raise ValueError("layer_operators must be non-empty")
    sequence_length = layer_operators[0].shape[0]
    product: Float[np.ndarray, "sequence_length sequence_length"] = np.eye(
        sequence_length,
        dtype=np.float64,
    )
    for operator in layer_operators:
        product = np.asarray(operator, dtype=np.float64) @ product
    return product


def rollout_per_layer_last_rows(
    layer_operators: Sequence[Float[np.ndarray, "sequence_length sequence_length"]],
) -> Float[np.ndarray, "num_layers sequence_length"]:
    """
    Accumulate the final row of every partial rollout prefix `R_t @ ... @ R_0`.

    Args:
        layer_operators: Sequence of transition matrices ordered from input layer to output layer.

    Returns:
        Float64 matrix of shape `(num_layers, sequence_length)` holding each layer's partial last row.

    """
    if len(layer_operators) == 0:
        raise ValueError("layer_operators must be non-empty")
    sequence_length = layer_operators[0].shape[0]
    partial: Float[np.ndarray, "sequence_length sequence_length"] = np.eye(
        sequence_length,
        dtype=np.float64,
    )
    rows: list[Float[np.ndarray, " sequence_length"]] = []
    for operator in layer_operators:
        partial = np.asarray(operator, dtype=np.float64) @ partial
        rows.append(partial[-1].copy())
    return np.stack(rows, axis=0)


def rollout_last_row(
    attention: Float[np.ndarray, "num_layers sequence_length sequence_length"],
    *,
    lambdas: Float[np.ndarray, " num_layers"],
) -> Float[np.ndarray, " sequence_length"]:
    """
    Propagate final-token unit mass backward through layer kernels in float64.

    Args:
        attention: Layerwise transition kernels ordered from input layer to output layer.
        lambdas: Per-layer residual mixing coefficients in `[0, 1]`.

    Returns:
        Normalized float64 final-row influence profile over input token positions.

    """
    kernels: Float[np.ndarray, "num_layers sequence_length sequence_length"] = (
        np.asarray(
            attention,
            dtype=np.float64,
        )
    )
    schedule: Float[np.ndarray, " num_layers"] = np.asarray(lambdas, dtype=np.float64)
    num_layers, sequence_length, _ = kernels.shape
    if schedule.shape != (num_layers,):
        raise ValueError(
            f"Expected lambdas shape ({num_layers},), got {schedule.shape}"
        )
    profile: Float[np.ndarray, " sequence_length"] = np.zeros(
        sequence_length, dtype=np.float64
    )
    profile[-1] = 1.0
    for layer_idx in range(num_layers - 1, -1, -1):
        attended: Float[np.ndarray, " sequence_length"] = profile @ kernels[layer_idx]
        strength = float(schedule[layer_idx])
        profile = (1.0 - strength) * profile + strength * attended
    return profile / max(float(profile.sum()), NORM_FLOOR)


def rollout_last_rows(
    attention: Float[np.ndarray, "num_layers sequence_length sequence_length"]
    | Float[np.ndarray, "batch_size num_layers sequence_length sequence_length"],
    *,
    lambdas: Float[np.ndarray, "batch_size num_layers"],
) -> Float[np.ndarray, "batch_size sequence_length"]:
    """
    Propagate batched final-token unit masses backward through shared or per-sample kernels.

    Args:
        attention: Either shared 3D kernels `(num_layers, n, n)` or per-sample 4D kernels `(batch, num_layers, n, n)`.
        lambdas: Per-sample layer mixing schedules of shape `(batch, num_layers)`.

    Returns:
        Normalized float64 profiles of shape `(batch, sequence_length)`.

    """
    kernels: Float[np.ndarray, ...] = np.asarray(attention, dtype=np.float64)
    schedules: Float[np.ndarray, "batch_size num_layers"] = np.asarray(
        lambdas, dtype=np.float64
    )
    batch_size, num_layers = schedules.shape
    sequence_length = kernels.shape[-1]
    profiles: Float[np.ndarray, "batch_size sequence_length"] = np.zeros(
        (batch_size, sequence_length),
        dtype=np.float64,
    )
    profiles[:, -1] = 1.0
    if kernels.ndim == 3:
        if kernels.shape[0] != num_layers:
            raise ValueError(
                f"Kernel has {kernels.shape[0]} layers, schedules have {num_layers}"
            )
        for layer_idx in range(num_layers - 1, -1, -1):
            attended: Float[np.ndarray, "batch_size sequence_length"] = (
                profiles @ kernels[layer_idx]
            )
            strength: Float[np.ndarray, "batch_size 1"] = einops.rearrange(
                schedules[:, layer_idx],
                "batch -> batch 1",
            )
            profiles = (1.0 - strength) * profiles + strength * attended
    elif kernels.ndim == 4:
        if kernels.shape[:2] != (batch_size, num_layers):
            raise ValueError(
                f"Kernel shape {kernels.shape} does not match schedules shape {schedules.shape}",
            )
        for layer_idx in range(num_layers - 1, -1, -1):
            attended_4d: Float[np.ndarray, "batch_size sequence_length"] = (
                einops.einsum(
                    profiles,
                    kernels[:, layer_idx],
                    "batch query, batch query key -> batch key",
                )
            )
            strength_4d: Float[np.ndarray, "batch_size 1"] = einops.rearrange(
                schedules[:, layer_idx],
                "batch -> batch 1",
            )
            profiles = (1.0 - strength_4d) * profiles + strength_4d * attended_4d
    else:
        raise ValueError(
            f"Expected 3D or 4D attention array, got shape {kernels.shape}"
        )
    totals: Float[np.ndarray, "batch_size 1"] = np.maximum(
        einops.reduce(profiles, "batch pos -> batch 1", "sum"),
        NORM_FLOOR,
    )
    return profiles / totals


def mean_and_ci95(
    values: Float[np.ndarray, "sample_count num_layers"],
) -> tuple[Float[np.ndarray, " num_layers"], Float[np.ndarray, " num_layers"]]:
    """
    Compute sample mean and normal-approximation 95% confidence half-width per layer.

    Args:
        values: Matrix of per-sample scalar layer statistics.

    Returns:
        Pair `(mean, ci95)` of float64 arrays indexed by layer.

    """
    array: Float[np.ndarray, "sample_count num_layers"] = np.asarray(
        values, dtype=np.float64
    )
    sample_count = array.shape[0]
    mean: Float[np.ndarray, " num_layers"] = einops.reduce(
        array, "samples layers -> layers", "mean"
    )
    second_moment: Float[np.ndarray, " num_layers"] = einops.reduce(
        np.square(array),
        "samples layers -> layers",
        "mean",
    )
    variance: Float[np.ndarray, " num_layers"] = np.maximum(
        second_moment - np.square(mean), 0.0
    )
    ci95: Float[np.ndarray, " num_layers"] = 1.96 * np.sqrt(variance / sample_count)
    return np.asarray(mean, dtype=np.float64), np.asarray(ci95, dtype=np.float64)


def validate_causal_stochastic_matrix(
    matrix: Float[np.ndarray, "sequence_length sequence_length"],
    *,
    name: str,
) -> None:
    """
    Validate non-negativity, lower-triangular support, and unit row sums.

    Args:
        matrix: Square transition matrix to check.
        name: Label included in validation error messages.

    """
    future: Bool[np.ndarray, "sequence_length sequence_length"] = np.triu(
        np.ones(matrix.shape, dtype=bool),
        k=1,
    )
    causal_leak = float(np.abs(matrix[future]).max()) if future.any() else 0.0
    row_sums: Float[np.ndarray, " sequence_length"] = einops.reduce(
        matrix,
        "query key -> query",
        "sum",
    )
    row_error = float(np.abs(row_sums - 1.0).max())
    if (
        float(matrix.min()) < NEGATIVE_ENTRY_TOL
        or causal_leak > CAUSAL_LEAK_TOL
        or row_error > ROW_STOCHASTIC_TOL
    ):
        raise ValueError(
            f"{name} is not a causal stochastic matrix: min={float(matrix.min()):.3e}, leak={causal_leak:.3e}, row_error={row_error:.3e}",
        )
