"""Positional encoding utilities for rollout analysis."""

import einops
from jaxtyping import Bool, Float
import numpy as np
from numpy.typing import NDArray

MASKED_ALIBI_SCORE = -1e30


def compute_alibi_scores(
    *,
    alpha: float,
    mask: Bool[NDArray, "sequence_length sequence_length"],
) -> Float[NDArray, "sequence_length sequence_length"]:
    """
    Compute positional ALiBi bias scores for one attention head.

    Args:
        alpha: Non-negative ALiBi distance slope for the head.
        mask: Boolean visibility mask with True on permitted query-key entries.

    Returns:
        Matrix containing zero on the diagonal, ``-alpha * (i - j)`` on off-diagonal permitted entries, and ``-1e30`` on masked entries.

    """
    sequence_length = mask.shape[0]
    query_indices = einops.rearrange(np.arange(sequence_length), "n -> n 1")
    key_indices = einops.rearrange(np.arange(sequence_length), "n -> 1 n")
    distances = (query_indices - key_indices).astype(np.float64)
    scores = -alpha * distances
    np.fill_diagonal(scores, 0.0)
    return np.asarray(np.where(mask, scores, MASKED_ALIBI_SCORE), dtype=np.float64)
