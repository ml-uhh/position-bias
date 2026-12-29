"""Norm-Shapley mixing coefficient formulas for attention-branch beta interventions."""

from jaxtyping import Float
import numpy as np
from numpy.typing import NDArray


def shapley_lambdas_from_statistics(
    statistics: Float[NDArray, "... 3"],
    beta: float,
) -> Float[NDArray, "..."]:
    """Compute norm-Shapley coefficients at `beta` from `[||r||^2, ||a||^2, <r, a>]`."""
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}.")
    stats = np.asarray(statistics, dtype=np.float64)
    if stats.shape[-1] != 3:
        raise ValueError(f"statistics must have final dimension 3, got {stats.shape}.")

    r_sq = stats[..., 0]
    a_sq = stats[..., 1]
    dot = stats[..., 2]
    r_norm = np.sqrt(np.maximum(r_sq, 0.0))
    a_norm = np.sqrt(np.maximum(a_sq, 0.0))
    sum_sq = r_sq + 2.0 * beta * dot + beta * beta * a_sq
    sum_norm = np.sqrt(np.maximum(sum_sq, 0.0))
    numerator = sum_norm + beta * a_norm - r_norm
    safe_denom = np.where(sum_norm > 0.0, 2.0 * sum_norm, 1.0)
    coefficient = np.where(sum_norm > 0.0, numerator / safe_denom, 0.5)
    return np.clip(coefficient, 0.0, 1.0)


def mean_shapley_schedule(
    statistics: Float[NDArray, "prompts layers 3"],
    beta: float,
) -> list[float]:
    """Average per-prompt norm-Shapley coefficients within each layer."""
    stats = np.asarray(statistics, dtype=np.float64)
    if stats.ndim != 3:
        raise ValueError(f"Expected [prompts, layers, 3] statistics, got {stats.shape}.")
    return [float(value) for value in shapley_lambdas_from_statistics(stats, beta).mean(axis=0)]
