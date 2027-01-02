"""Kernel source configurations and loaders for unified attention rollouts."""

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

import einops
from jaxtyping import Bool, Float, Shaped
import numpy as np
import pydantic

from src.rollout.attention import (
    AttentionConfig,
    aggregate_measured_attention,
    make_head_attention,
    make_multihead_attention,
    normalize_head_weights,
)
from src.rollout.content_prior import (
    ContentPriorConfig,
    ScalarContentPriorConfig,
    make_content_priors,
    make_scalar_head_prior,
)
from src.rollout.engine import validate_causal_stochastic_matrix
from src.rollout.mask import CausalMaskConfig, MaskConfig, make_mask


class BaseKernelConfig(pydantic.BaseModel):
    """Base configuration for layerwise rollout attention kernels."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class AlibiKernelConfig(BaseKernelConfig):
    """Analytic multi-head ALiBi softmax kernel configuration."""

    kernel_type: Literal["alibi"] = pydantic.Field(
        default="alibi",
        description="Discriminator selecting multi-head ALiBi softmax kernels.",
    )
    mask_config: MaskConfig = pydantic.Field(
        default_factory=CausalMaskConfig,
        description="Attention visibility mask configuration.",
    )
    attention_config: AttentionConfig = pydantic.Field(
        description="Multi-head ALiBi slopes, head weights, and softmax temperature.",
    )
    content_config: ContentPriorConfig = pydantic.Field(
        description="Pre-softmax content prior added to ALiBi positional biases.",
    )


class MeasuredHeadKernelConfig(BaseKernelConfig):
    """Saved per-head post-softmax attention probability kernel configuration."""

    kernel_type: Literal["measured_heads"] = pydantic.Field(
        default="measured_heads",
        description="Discriminator selecting saved per-head post-softmax attention probabilities.",
    )
    mask_config: MaskConfig = pydantic.Field(
        default_factory=CausalMaskConfig,
        description="Visibility mask used to validate saved per-head probabilities.",
    )
    num_heads: pydantic.PositiveInt = pydantic.Field(
        description="Expected number of attention heads per layer.",
    )
    attention_probs_path: pydantic.DirectoryPath = pydantic.Field(
        description="Directory containing <sequence_length>/attention_probs_mean.npy.",
    )
    head_weights: list[list[pydantic.NonNegativeFloat]] | None = pydantic.Field(
        default=None,
        description="Optional per-layer head weights; uniform across heads when omitted.",
    )

    @pydantic.model_validator(mode="after")
    def validate_head_weights(self) -> "MeasuredHeadKernelConfig":
        """
        Validate optional head-weight shapes and positivity.

        Returns:
            Validated `MeasuredHeadKernelConfig` instance.

        """
        if self.head_weights is None:
            return self
        if len(self.head_weights) == 0:
            raise ValueError("head_weights must be non-empty when provided")
        for weights in self.head_weights:
            if len(weights) != self.num_heads:
                raise ValueError(
                    f"Each head_weights list must have length num_heads ({self.num_heads}), got {len(weights)}",
                )
            if not any(weight > 0 for weight in weights):
                raise ValueError("At least one head weight must be positive")
        return self


class EmpiricalTransportKernelConfig(BaseKernelConfig):
    """Corpus-averaged unmixed layer transport kernel configuration."""

    kernel_type: Literal["empirical_transport"] = pydantic.Field(
        default="empirical_transport",
        description="Discriminator selecting corpus-averaged empirical transport kernels.",
    )
    kernel_key: str = pydantic.Field(
        default="mean_transport_kernel",
        description="Array key inside an NPZ archive storing [num_layers, seq_len, seq_len] kernels.",
    )
    kernel_path: Path | None = pydantic.Field(
        default=None,
        description="Optional explicit .npy or .npz kernel file path.",
    )


KernelConfig = Annotated[
    AlibiKernelConfig | MeasuredHeadKernelConfig | EmpiricalTransportKernelConfig,
    pydantic.Field(discriminator="kernel_type"),
]


def _normalize_kernel_array(
    loaded: Shaped[np.ndarray, "..."],
    *,
    sequence_length: int,
    source_name: str,
) -> Float[np.ndarray, "num_layers sequence_length sequence_length"]:
    raw_array: Float[np.ndarray, ...] = np.asarray(loaded, dtype=np.float64)
    if raw_array.ndim not in (3, 4):
        raise ValueError(
            f"Unexpected kernel shape {raw_array.shape} from {source_name}; expected trailing ({sequence_length}, {sequence_length})",
        )
    reduced: Float[np.ndarray, "num_layers sequence_length sequence_length"] = (
        np.asarray(
            einops.reduce(
                raw_array, "layers heads query key -> layers query key", "mean"
            ),
            dtype=np.float64,
        )
        if raw_array.ndim == 4
        else raw_array
    )
    if reduced.ndim != 3 or reduced.shape[-2:] != (sequence_length, sequence_length):
        raise ValueError(
            f"Unexpected kernel shape {reduced.shape} from {source_name}; expected trailing ({sequence_length}, {sequence_length})",
        )
    for layer_idx, kernel in enumerate(reduced):
        validate_causal_stochastic_matrix(
            np.asarray(kernel, dtype=np.float64),
            name=f"{source_name}[{layer_idx}]",
        )
    return reduced


def load_kernel_file(
    path: Path,
    *,
    kernel_key: str,
    sequence_length: int,
) -> Float[np.ndarray, "num_layers sequence_length sequence_length"]:
    """
    Load and validate a 3D or head-averaged 4D kernel array from `.npy` or `.npz`.

    Args:
        path: Path to a NumPy `.npy` or `.npz` kernel archive.
        kernel_key: Array key read when loading from an `.npz` archive.
        sequence_length: Expected token sequence length on the final two axes.

    Returns:
        Validated float64 kernel array of shape `(num_layers, sequence_length, sequence_length)`.

    """
    if path.suffix == ".npy":
        loaded: Shaped[np.ndarray, ...] = np.load(path, allow_pickle=False)
        return _normalize_kernel_array(
            loaded,
            sequence_length=sequence_length,
            source_name=str(path),
        )
    with np.load(path, allow_pickle=False) as archive:
        if kernel_key not in archive:
            available = ", ".join(archive.files)
            raise KeyError(
                f"{kernel_key!r} not found in {path}; available keys: {available}"
            )
        loaded = archive[kernel_key]
    return _normalize_kernel_array(
        loaded,
        sequence_length=sequence_length,
        source_name=f"{path}:{kernel_key}",
    )


def _make_scalar_alibi_layer_kernel(
    attention_config: AttentionConfig,
    *,
    content_config: ScalarContentPriorConfig,
    mask: Bool[np.ndarray, "sequence_length sequence_length"],
    layer_index: int,
) -> Float[np.ndarray, "sequence_length sequence_length"]:
    sequence_length = mask.shape[0]
    selected_layer = min(layer_index, len(attention_config.alibi_slopes) - 1)
    head_weights: Float[np.ndarray, " num_heads"] = normalize_head_weights(
        attention_config.head_weights,
        num_heads=attention_config.num_heads,
        layer_index=selected_layer,
    )
    layer_slopes = attention_config.alibi_slopes[selected_layer]
    aggregated: Float[np.ndarray, "sequence_length sequence_length"] = np.zeros(
        (sequence_length, sequence_length),
        dtype=np.float64,
    )
    for head_idx in range(attention_config.num_heads):
        content_scores = make_scalar_head_prior(
            content_config,
            sequence_length=sequence_length,
            layer_index=layer_index,
            head_index=head_idx,
        )
        head_kernel = make_head_attention(
            attention_config,
            mask=mask,
            content_scores=content_scores,
            alibi_slope=layer_slopes[min(head_idx, len(layer_slopes) - 1)],
        )
        aggregated += float(head_weights[head_idx]) * head_kernel
    return aggregated


def _make_alibi_kernels(
    config: AlibiKernelConfig,
    *,
    sequence_length: int,
    num_layers: int,
) -> Float[np.ndarray, "num_layers sequence_length sequence_length"]:
    mask: Bool[np.ndarray, "sequence_length sequence_length"] = make_mask(
        config.mask_config,
        sequence_length=sequence_length,
    )
    if isinstance(config.content_config, ScalarContentPriorConfig):
        is_layer_homogeneous = (
            len(config.attention_config.alibi_slopes) == 1
            and (
                config.attention_config.head_weights is None
                or len(config.attention_config.head_weights) == 1
            )
            and len(config.content_config.diagonal_scores) == 1
        )
        if is_layer_homogeneous:
            layer0 = _make_scalar_alibi_layer_kernel(
                config.attention_config,
                content_config=config.content_config,
                mask=mask,
                layer_index=0,
            )
            return np.asarray(
                einops.repeat(
                    layer0,
                    "query key -> layers query key",
                    layers=num_layers,
                ),
                dtype=np.float64,
            )
        return np.stack(
            [
                _make_scalar_alibi_layer_kernel(
                    config.attention_config,
                    content_config=config.content_config,
                    mask=mask,
                    layer_index=layer_idx,
                )
                for layer_idx in range(num_layers)
            ],
            axis=0,
        )
    priors: Float[
        np.ndarray, "num_layers num_heads sequence_length sequence_length"
    ] = make_content_priors(
        config.content_config,
        sequence_length=sequence_length,
        num_layers=num_layers,
        num_heads=config.attention_config.num_heads,
    )
    return np.stack(
        [
            make_multihead_attention(
                config.attention_config,
                mask=mask,
                content_scores=priors[layer_idx],
                layer_index=layer_idx,
            )
            for layer_idx in range(num_layers)
        ],
        axis=0,
    )


def make_attention_kernels(
    config: KernelConfig,
    *,
    sequence_length: int,
    num_layers: int,
    archive: Mapping[str, Shaped[np.ndarray, "..."]] | None,
) -> Float[np.ndarray, "num_layers sequence_length sequence_length"]:
    """
    Build or load layerwise unmixed attention kernels for any configured kernel type.

    Args:
        config: Discriminated kernel source configuration.
        sequence_length: Number of token positions along each axis.
        num_layers: Expected number of transformer layers.
        archive: Optional loaded `forward_stats.npz` mapping supplying empirical transport kernels.

    Returns:
        Float64 kernel array of shape `(num_layers, sequence_length, sequence_length)`.

    """
    match config:
        case AlibiKernelConfig():
            return _make_alibi_kernels(
                config,
                sequence_length=sequence_length,
                num_layers=num_layers,
            )
        case MeasuredHeadKernelConfig():
            mask = make_mask(config.mask_config, sequence_length=sequence_length)
            probs_path = (
                config.attention_probs_path
                / str(sequence_length)
                / "attention_probs_mean.npy"
            )
            loaded: Float[
                np.ndarray, "num_layers num_heads sequence_length sequence_length"
            ] = np.asarray(np.load(probs_path, allow_pickle=False), dtype=np.float64)
            expected_shape = (
                num_layers,
                config.num_heads,
                sequence_length,
                sequence_length,
            )
            if loaded.shape != expected_shape:
                raise ValueError(
                    f"Measured attention shape {loaded.shape} does not match expected shape {expected_shape}",
                )
            return np.stack(
                [
                    aggregate_measured_attention(
                        head_attention=loaded[layer_idx],
                        mask=mask,
                        head_weights=normalize_head_weights(
                            config.head_weights,
                            num_heads=config.num_heads,
                            layer_index=layer_idx,
                        ),
                    )
                    for layer_idx in range(num_layers)
                ],
                axis=0,
            )
        case EmpiricalTransportKernelConfig():
            if config.kernel_path is not None:
                kernels: Float[
                    np.ndarray, "num_layers sequence_length sequence_length"
                ] = load_kernel_file(
                    config.kernel_path,
                    kernel_key=config.kernel_key,
                    sequence_length=sequence_length,
                )
            elif archive is not None:
                if config.kernel_key not in archive:
                    available = ", ".join(sorted(archive))
                    raise KeyError(
                        f"{config.kernel_key!r} not found in forward stats archive; available keys: {available}",
                    )
                kernels = _normalize_kernel_array(
                    archive[config.kernel_key],
                    sequence_length=sequence_length,
                    source_name=config.kernel_key,
                )
            else:
                raise ValueError(
                    "EmpiricalTransportKernelConfig requires either kernel_path or a forward stats archive",
                )
            if kernels.shape[0] != num_layers:
                raise ValueError(
                    f"Expected {num_layers} kernel layers, got {kernels.shape[0]}"
                )
            return kernels
