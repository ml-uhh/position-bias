"""Attention mask configurations and builders for rollout analysis."""

from typing import Annotated, Literal

import einops
from jaxtyping import Bool, Int
import numpy as np
import pydantic


class BaseMaskConfig(pydantic.BaseModel):
    """Base configuration for rollout attention masks."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class CausalMaskConfig(BaseMaskConfig):
    """Lower-triangular causal attention mask configuration."""

    mask_type: Literal["causal"] = pydantic.Field(
        default="causal",
        description="Discriminator selecting the lower-triangular causal mask.",
    )


class FullMaskConfig(BaseMaskConfig):
    """Unmasked full-sequence attention mask configuration."""

    mask_type: Literal["full"] = pydantic.Field(
        default="full",
        description="Discriminator selecting the unmasked full-sequence mask.",
    )


class SlidingWindowMaskConfig(BaseMaskConfig):
    """Causal sliding-window attention mask configuration."""

    mask_type: Literal["sliding_window"] = pydantic.Field(
        default="sliding_window",
        description="Discriminator selecting the causal sliding-window mask.",
    )
    window_size: pydantic.PositiveInt = pydantic.Field(
        description="Number of recent token positions visible to each query.",
    )


MaskConfig = Annotated[
    CausalMaskConfig | FullMaskConfig | SlidingWindowMaskConfig,
    pydantic.Field(discriminator="mask_type"),
]


def make_mask(
    config: MaskConfig,
    *,
    sequence_length: int,
) -> Bool[np.ndarray, "sequence_length sequence_length"]:
    """
    Build a boolean attention mask for the configured pattern.

    Args:
        config: Mask configuration selecting causal, full, or sliding-window visibility.
        sequence_length: Number of token positions along each axis.

    Returns:
        Boolean matrix where True marks permitted key positions for each query row.

    """
    match config:
        case FullMaskConfig():
            return np.ones((sequence_length, sequence_length), dtype=bool)
        case CausalMaskConfig():
            query_indices: Int[np.ndarray, "sequence_length 1"] = einops.rearrange(
                np.arange(sequence_length),
                "n -> n 1",
            )
            key_indices: Int[np.ndarray, "1 sequence_length"] = einops.rearrange(
                np.arange(sequence_length),
                "n -> 1 n",
            )
            return np.asarray(key_indices <= query_indices, dtype=bool)
        case SlidingWindowMaskConfig():
            window_query_indices: Int[np.ndarray, "sequence_length 1"] = (
                einops.rearrange(np.arange(sequence_length), "n -> n 1")
            )
            window_key_indices: Int[np.ndarray, "1 sequence_length"] = einops.rearrange(
                np.arange(sequence_length), "n -> 1 n"
            )
            return np.asarray(
                (window_key_indices <= window_query_indices)
                & (
                    window_key_indices
                    >= window_query_indices - (config.window_size - 1)
                ),
                dtype=bool,
            )
