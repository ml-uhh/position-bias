"""Norm-Shapley mixing coefficient formulas for attention-branch beta interventions."""

from jaxtyping import Float
import numpy as np


def shapley_lambdas_from_statistics(
    statistics: Float[np.ndarray, "... 3"],
    beta: float,
) -> Float[np.ndarray, "..."]:
    """
    Compute norm-Shapley coefficients at `beta` from `[||r||^2, ||a||^2, <r, a>]`.

    Args:
        statistics: Array whose trailing axis stores residual norm squared, attention norm squared, and branch inner product.
        beta: Positive scale factor applied to the attention branch.

    Returns:
        Array of norm-Shapley mixing coefficients clipped to `[0, 1]`.

    """
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}.")
    stats: Float[np.ndarray, "... 3"] = np.asarray(statistics, dtype=np.float64)
    if stats.shape[-1] != 3:
        raise ValueError(f"statistics must have final dimension 3, got {stats.shape}.")

    r_sq: Float[np.ndarray, ...] = stats[..., 0]
    a_sq: Float[np.ndarray, ...] = stats[..., 1]
    dot: Float[np.ndarray, ...] = stats[..., 2]
    r_norm: Float[np.ndarray, ...] = np.sqrt(np.maximum(r_sq, 0.0))
    a_norm: Float[np.ndarray, ...] = np.sqrt(np.maximum(a_sq, 0.0))
    sum_sq: Float[np.ndarray, ...] = r_sq + 2.0 * beta * dot + beta * beta * a_sq
    sum_norm: Float[np.ndarray, ...] = np.sqrt(np.maximum(sum_sq, 0.0))
    numerator: Float[np.ndarray, ...] = sum_norm + beta * a_norm - r_norm
    safe_denom: Float[np.ndarray, ...] = np.where(sum_norm > 0.0, 2.0 * sum_norm, 1.0)
    coefficient: Float[np.ndarray, ...] = np.where(
        sum_norm > 0.0, numerator / safe_denom, 0.5
    )
    return np.clip(coefficient, 0.0, 1.0)


def mean_shapley_schedule(
    statistics: Float[np.ndarray, "prompts layers 3"],
    beta: float,
) -> list[float]:
    """
    Average per-prompt norm-Shapley coefficients within each layer.

    Args:
        statistics: Array of shape `(prompts, layers, 3)` holding branch norms and inner products.
        beta: Positive scale factor applied to the attention branch.

    Returns:
        List containing the mean norm-Shapley coefficient for each layer.

    """
    stats: Float[np.ndarray, "prompts layers 3"] = np.asarray(
        statistics, dtype=np.float64
    )
    if stats.ndim != 3:
        raise ValueError(
            f"Expected [prompts, layers, 3] statistics, got {stats.shape}."
        )
    layer_means: Float[np.ndarray, " layers"] = shapley_lambdas_from_statistics(
        stats, beta
    ).mean(axis=0)
    return [float(value) for value in layer_means]
