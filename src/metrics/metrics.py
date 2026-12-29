"""Metrics of a transformer model."""

from typing import Literal

import numpy as np
from scipy.stats import wasserstein_distance
import torch

LambdaVariant = Literal["relative_norm", "norm_shapley"]
RolloutVariant = Literal["attention_only", "fixed_half", "relative_norm", "norm_shapley"]
AggregationLevel = Literal["joint", "input_average", "mean_field"]
NORM_EPS = 1e-30


def normalized_wasserstein_1(left: np.ndarray, right: np.ndarray) -> float:
    """Return discrete one-dimensional Wasserstein distance divided by ``n-1``."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError(
            f"profiles must be same-length vectors, got {left.shape} and {right.shape}"
        )
    if left.size < 2 or left.sum() <= 0 or right.sum() <= 0:
        raise ValueError("profiles must contain at least two positions and positive total mass")
    positions = np.arange(left.size, dtype=float)
    return float(
        wasserstein_distance(
            positions,
            positions,
            u_weights=left / left.sum(),
            v_weights=right / right.sum(),
        )
        / (left.size - 1),
    )


def profile_distance_metrics(measured: np.ndarray, profile: np.ndarray) -> dict[str, float]:
    """Return unnormalized/normalized Wasserstein-1 and endpoint masses."""
    measured_arr = np.asarray(measured, dtype=np.float64)
    profile_arr = np.asarray(profile, dtype=np.float64)
    positions = np.arange(measured_arr.size, dtype=np.float64)
    distance = float(
        wasserstein_distance(
            positions,
            positions,
            u_weights=measured_arr,
            v_weights=profile_arr,
        ),
    )
    return {
        "wasserstein_tokens": distance,
        "wasserstein_normalized": float(distance / (measured_arr.size - 1)),
        "token0_mass": float(profile_arr[0]),
        "last_token_mass": float(profile_arr[-1]),
    }


def compute_lambda_variants(
    residual: torch.Tensor,
    attention_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sequence-level Frobenius relative-norm and norm-Shapley mixing weights."""
    residual_f = residual.float()
    attention_f = attention_output.to(residual_f.device).float()
    combined = residual_f + attention_f

    residual_frobenius = torch.linalg.vector_norm(residual_f, dim=(-2, -1))
    attention_frobenius = torch.linalg.vector_norm(attention_f, dim=(-2, -1))
    combined_frobenius = torch.linalg.vector_norm(combined, dim=(-2, -1))

    relative_norm = attention_frobenius / (residual_frobenius + attention_frobenius).clamp_min(
        NORM_EPS
    )
    norm_shapley = (combined_frobenius + attention_frobenius - residual_frobenius) / (
        2.0 * combined_frobenius
    ).clamp_min(NORM_EPS)
    norm_shapley = torch.where(
        combined_frobenius > NORM_EPS,
        norm_shapley,
        torch.full_like(norm_shapley, 0.5),
    ).clamp(0.0, 1.0)

    return relative_norm, norm_shapley
