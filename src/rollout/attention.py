"""Attention score and head-aggregation utilities for rollout analysis."""

import einops
from jaxtyping import Bool, Float
import numpy as np
import pydantic

from src.rollout.positional_encoding import compute_alibi_scores

NEGATIVE_PROB_TOL = -1e-8
MASK_LEAK_TOL = 1e-6


class AttentionConfig(pydantic.BaseModel):
    """Configuration for multi-head ALiBi attention computation."""

    num_heads: pydantic.PositiveInt = pydantic.Field(
        description="Number of attention heads per layer.",
    )
    alibi_slopes: list[list[float]] = pydantic.Field(
        description="ALiBi slopes indexed by layer and head, with outer length 1 or num_layers.",
    )
    head_weights: list[list[pydantic.NonNegativeFloat]] | None = pydantic.Field(
        default=None,
        description="Optional per-layer head weights matching alibi_slopes lengths; uniform when omitted.",
    )
    softmax_temperature: pydantic.PositiveFloat = pydantic.Field(
        default=1.0,
        description="Positive temperature dividing pre-softmax attention scores.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="after")
    def validate_heads(self) -> "AttentionConfig":
        """
        Validate ALiBi slopes and optional head-weight shapes.

        Returns:
            Validated `AttentionConfig` instance.

        """
        if len(self.alibi_slopes) == 0:
            raise ValueError("alibi_slopes must be non-empty")
        first_width = len(self.alibi_slopes[0])
        for layer_slopes in self.alibi_slopes:
            if len(layer_slopes) not in (1, self.num_heads):
                raise ValueError(
                    f"Each alibi_slopes list must have length 1 or match num_heads, got {len(layer_slopes)}",
                )
            if len(layer_slopes) != first_width:
                raise ValueError("All alibi_slopes lists must have the same length")
        if self.head_weights is not None:
            if len(self.head_weights) != len(self.alibi_slopes):
                raise ValueError(
                    "head_weights must have the same outer length as alibi_slopes"
                )
            for weights, slopes in zip(
                self.head_weights, self.alibi_slopes, strict=True
            ):
                if len(weights) != len(slopes):
                    raise ValueError(
                        "Each head_weights list must match the corresponding alibi_slopes length"
                    )
                if not any(weight > 0 for weight in weights):
                    raise ValueError("At least one head weight must be positive")
        return self


def normalize_head_weights(
    head_weights: list[list[float]] | None,
    *,
    num_heads: int,
    layer_index: int,
) -> Float[np.ndarray, " num_heads"]:
    """
    Return normalized head aggregation weights for one layer.

    Args:
        head_weights: Optional nested list of non-negative per-layer head weights.
        num_heads: Total number of attention heads.
        layer_index: Layer index selecting the head-weight row when configured.

    Returns:
        Normalized float64 weight vector of length `num_heads`.

    """
    if head_weights is None:
        return np.full(num_heads, 1.0 / num_heads, dtype=np.float64)
    selected_layer = min(layer_index, len(head_weights) - 1)
    weights: Float[np.ndarray, " num_heads"] = np.asarray(
        head_weights[selected_layer], dtype=np.float64
    )
    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError("Head weights must sum to a positive value")
    return weights / total


def compute_row_softmax(
    scores: Float[np.ndarray, "sequence_length sequence_length"],
    *,
    mask: Bool[np.ndarray, "sequence_length sequence_length"],
) -> Float[np.ndarray, "sequence_length sequence_length"]:
    """
    Compute a numerically stable masked row-wise softmax.

    Rows where the mask is all-False are returned as zero vectors.

    Args:
        scores: Square matrix of pre-softmax attention scores.
        mask: Boolean mask marking permitted entries with True.

    Returns:
        Row-stochastic probability matrix on permitted entries.

    """
    masked_scores: Float[np.ndarray, "sequence_length sequence_length"] = np.where(
        mask, scores, -np.inf
    )
    row_max: Float[np.ndarray, "sequence_length 1"] = einops.reduce(
        masked_scores,
        "query key -> query 1",
        "max",
    )
    shifted: Float[np.ndarray, "sequence_length sequence_length"] = (
        masked_scores - row_max
    )
    exps: Float[np.ndarray, "sequence_length sequence_length"] = np.zeros_like(
        shifted, dtype=np.float64
    )
    finite: Bool[np.ndarray, "sequence_length sequence_length"] = np.isfinite(shifted)
    exps[finite] = np.exp(shifted[finite])
    denom: Float[np.ndarray, "sequence_length 1"] = einops.reduce(
        exps, "query key -> query 1", "sum"
    )
    softmax_scores: Float[np.ndarray, "sequence_length sequence_length"] = (
        np.zeros_like(
            exps,
            dtype=np.float64,
        )
    )
    valid_rows: Bool[np.ndarray, " sequence_length"] = denom[:, 0] > 0.0
    softmax_scores[valid_rows] = exps[valid_rows] / denom[valid_rows]
    return softmax_scores


def make_head_attention(
    config: AttentionConfig,
    *,
    mask: Bool[np.ndarray, "sequence_length sequence_length"],
    content_scores: Float[np.ndarray, "sequence_length sequence_length"],
    alibi_slope: float,
) -> Float[np.ndarray, "sequence_length sequence_length"]:
    """
    Compute single-head attention probabilities from content scores and ALiBi bias.

    Args:
        config: Attention configuration supplying the softmax temperature.
        mask: Boolean visibility mask.
        content_scores: Pre-softmax content score matrix for the head.
        alibi_slope: Distance slope for the head.

    Returns:
        Attention probability matrix for the head.

    """
    scores: Float[np.ndarray, "sequence_length sequence_length"] = (
        content_scores
        + compute_alibi_scores(
            alpha=alibi_slope,
            mask=mask,
        )
    )
    return compute_row_softmax(scores / config.softmax_temperature, mask=mask)


def make_multihead_attention(
    config: AttentionConfig,
    *,
    mask: Bool[np.ndarray, "sequence_length sequence_length"],
    content_scores: Float[np.ndarray, "num_heads sequence_length sequence_length"],
    layer_index: int,
) -> Float[np.ndarray, "sequence_length sequence_length"]:
    """
    Compute head-weighted multi-head ALiBi attention for one layer.

    Args:
        config: Multi-head ALiBi attention configuration.
        mask: Boolean visibility mask.
        content_scores: Per-head pre-softmax content score tensor for the layer.
        layer_index: Layer index selecting ALiBi slopes and head weights.

    Returns:
        Head-aggregated float64 attention probability matrix.

    """
    selected_layer = min(layer_index, len(config.alibi_slopes) - 1)
    head_weights: Float[np.ndarray, " num_heads"] = normalize_head_weights(
        config.head_weights,
        num_heads=config.num_heads,
        layer_index=selected_layer,
    )
    layer_slopes = config.alibi_slopes[selected_layer]
    per_head: Float[np.ndarray, "num_heads sequence_length sequence_length"] = np.stack(
        [
            make_head_attention(
                config,
                mask=mask,
                content_scores=content_scores[head_idx],
                alibi_slope=layer_slopes[min(head_idx, len(layer_slopes) - 1)],
            )
            for head_idx in range(config.num_heads)
        ],
        axis=0,
    )
    return np.asarray(
        einops.einsum(head_weights, per_head, "heads, heads query key -> query key"),
        dtype=np.float64,
    )


def aggregate_measured_attention(
    *,
    head_attention: Float[np.ndarray, "num_heads sequence_length sequence_length"],
    mask: Bool[np.ndarray, "sequence_length sequence_length"],
    head_weights: Float[np.ndarray, " num_heads"],
) -> Float[np.ndarray, "sequence_length sequence_length"]:
    """
    Validate and aggregate measured per-head probability kernels.

    Args:
        head_attention: Per-head row-stochastic attention probability matrices.
        mask: Boolean visibility mask expected to support all positive mass.
        head_weights: Normalized non-negative weights over heads.

    Returns:
        Head-aggregated float64 attention probability matrix.

    """
    if not np.all(np.isfinite(head_attention)):
        raise ValueError("Measured attention contains non-finite values")
    if np.any(head_attention < NEGATIVE_PROB_TOL):
        raise ValueError("Measured attention contains negative probabilities")
    if np.any(np.abs(head_attention[:, ~mask]) > MASK_LEAK_TOL):
        raise ValueError("Measured attention has mass outside the configured mask")
    row_sums: Float[np.ndarray, "num_heads sequence_length"] = einops.reduce(
        head_attention,
        "heads query key -> heads query",
        "sum",
    )
    if not np.allclose(row_sums, 1.0, atol=1e-5, rtol=1e-5):
        max_error = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(
            f"Measured attention rows are not normalized; max error={max_error:.3e}"
        )
    return np.asarray(
        einops.einsum(
            head_weights, head_attention, "heads, heads query key -> query key"
        ),
        dtype=np.float64,
    )
