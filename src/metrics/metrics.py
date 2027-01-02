"""Metrics of a transformer model."""

from typing import Literal

from jaxtyping import Float
import numpy as np
from scipy.stats import wasserstein_distance
import torch

LambdaVariant = Literal["relative_norm", "norm_shapley"]
RolloutVariant = Literal[
    "attention_only", "fixed_half", "relative_norm", "norm_shapley"
]
AggregationLevel = Literal["joint", "input_average", "mean_field"]
NORM_EPS = 1e-30


def normalized_wasserstein_1(
    left: Float[np.ndarray, " sequence_length"],
    right: Float[np.ndarray, " sequence_length"],
) -> float:
    """
    Return discrete one-dimensional Wasserstein distance divided by `n-1`.

    Args:
        left: First non-negative profile vector with positive total mass.
        right: Second non-negative profile vector matching the length of `left`.

    Returns:
        Normalized Wasserstein-1 distance in `[0, 1]`.

    """
    left_arr: Float[np.ndarray, " sequence_length"] = np.asarray(left, dtype=float)
    right_arr: Float[np.ndarray, " sequence_length"] = np.asarray(right, dtype=float)
    if left_arr.ndim != 1 or right_arr.ndim != 1 or left_arr.shape != right_arr.shape:
        raise ValueError(
            f"profiles must be same-length vectors, got {left_arr.shape} and {right_arr.shape}"
        )
    if left_arr.size < 2 or left_arr.sum() <= 0 or right_arr.sum() <= 0:
        raise ValueError(
            "profiles must contain at least two positions and positive total mass"
        )
    positions: Float[np.ndarray, " sequence_length"] = np.arange(
        left_arr.size, dtype=float
    )
    return float(
        wasserstein_distance(
            positions,
            positions,
            u_weights=left_arr / left_arr.sum(),
            v_weights=right_arr / right_arr.sum(),
        )
        / (left_arr.size - 1),
    )


def profile_distance_metrics(
    measured: Float[np.ndarray, " sequence_length"],
    profile: Float[np.ndarray, " sequence_length"],
) -> dict[str, float]:
    """
    Return unnormalized and normalized Wasserstein-1 distances and endpoint masses.

    Args:
        measured: Normalized empirical reference profile vector.
        profile: Normalized candidate profile vector matching the length of `measured`.

    Returns:
        Dictionary containing token-scale distance, normalized distance, token-0 mass, and last-token mass.

    """
    measured_arr: Float[np.ndarray, " sequence_length"] = np.asarray(
        measured, dtype=np.float64
    )
    profile_arr: Float[np.ndarray, " sequence_length"] = np.asarray(
        profile, dtype=np.float64
    )
    positions: Float[np.ndarray, " sequence_length"] = np.arange(
        measured_arr.size, dtype=np.float64
    )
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
    residual: Float[torch.Tensor, "batch sequence_length hidden"],
    attention_output: Float[torch.Tensor, "batch sequence_length hidden"],
) -> tuple[Float[torch.Tensor, " batch"], Float[torch.Tensor, " batch"]]:
    """
    Return sequence-level Frobenius relative-norm and norm-Shapley mixing weights.

    Args:
        residual: Residual stream input tensor entering the attention block.
        attention_output: Pre-residual attention branch output tensor.

    Returns:
        Pair of per-sequence tensors `(relative_norm, norm_shapley)`.

    """
    residual_f: Float[torch.Tensor, "batch sequence_length hidden"] = residual.float()
    attention_f: Float[torch.Tensor, "batch sequence_length hidden"] = (
        attention_output.to(residual_f.device).float()
    )
    combined: Float[torch.Tensor, "batch sequence_length hidden"] = (
        residual_f + attention_f
    )

    residual_frobenius: Float[torch.Tensor, " batch"] = torch.linalg.vector_norm(
        residual_f, dim=(-2, -1)
    )
    attention_frobenius: Float[torch.Tensor, " batch"] = torch.linalg.vector_norm(
        attention_f, dim=(-2, -1)
    )
    combined_frobenius: Float[torch.Tensor, " batch"] = torch.linalg.vector_norm(
        combined, dim=(-2, -1)
    )

    relative_norm: Float[torch.Tensor, " batch"] = attention_frobenius / (
        residual_frobenius + attention_frobenius
    ).clamp_min(NORM_EPS)
    norm_shapley: Float[torch.Tensor, " batch"] = (
        combined_frobenius + attention_frobenius - residual_frobenius
    ) / (2.0 * combined_frobenius).clamp_min(NORM_EPS)
    norm_shapley = torch.where(
        combined_frobenius > NORM_EPS,
        norm_shapley,
        torch.full_like(norm_shapley, 0.5),
    ).clamp(0.0, 1.0)

    return relative_norm, norm_shapley
