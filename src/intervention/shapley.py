"""Norm-Shapley mixing coefficient formulas for attention-branch beta interventions."""

from jaxtyping import Float
import torch
from torch import Tensor


def shapley_lambdas_from_statistics(
    statistics: Float[Tensor, "... 3"],
    beta: float,
) -> Float[Tensor, "..."]:
    """Compute norm-Shapley coefficients at `beta` from `[||r||^2, ||a||^2, <r, a>]`."""
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}.")
    if statistics.shape[-1] != 3:
        raise ValueError(f"statistics must have final dimension 3, got {statistics.shape}.")

    r_sq, a_sq, dot = statistics.unbind(dim=-1)
    r_norm = torch.sqrt(torch.clamp(r_sq, min=0.0))
    a_norm = torch.sqrt(torch.clamp(a_sq, min=0.0))
    sum_sq = r_sq + 2.0 * beta * dot + beta * beta * a_sq
    sum_norm = torch.sqrt(torch.clamp(sum_sq, min=0.0))
    numerator = sum_norm + beta * a_norm - r_norm
    coefficient = torch.where(
        sum_norm > 0,
        numerator / (2.0 * sum_norm),
        torch.full_like(sum_norm, 0.5),
    )
    return torch.clamp(coefficient, min=0.0, max=1.0)


def mean_shapley_schedule(
    statistics: Float[Tensor, "prompts layers 3"],
    beta: float,
) -> list[float]:
    """Average per-prompt norm-Shapley coefficients within each layer."""
    if statistics.ndim != 3:
        raise ValueError(f"Expected [prompts, layers, 3] statistics, got {statistics.shape}.")
    return shapley_lambdas_from_statistics(statistics, beta).mean(dim=0).tolist()
