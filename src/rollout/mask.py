"""Attention mask configurations and builders for rollout analysis."""

from typing import Annotated, Literal

import einops
from jaxtyping import Bool
import numpy as np
from numpy.typing import NDArray
import pydantic

MaskType = Literal["causal", "full", "sliding_window"]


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
) -> Bool[NDArray, "sequence_length sequence_length"]:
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
            query_indices = einops.rearrange(np.arange(sequence_length), "n -> n 1")
            key_indices = einops.rearrange(np.arange(sequence_length), "n -> 1 n")
            return np.asarray(key_indices <= query_indices, dtype=bool)
        case SlidingWindowMaskConfig():
            query_indices = einops.rearrange(np.arange(sequence_length), "n -> n 1")
            key_indices = einops.rearrange(np.arange(sequence_length), "n -> 1 n")
            return np.asarray(
                (key_indices <= query_indices)
                & (key_indices >= query_indices - (config.window_size - 1)),
                dtype=bool,
            )
