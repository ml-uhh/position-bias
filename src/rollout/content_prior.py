"""Content prior configurations and stateless loaders for rollout analysis."""

from pathlib import Path
from typing import Annotated, Literal

from jaxtyping import Float
import numpy as np
import pydantic


class BaseContentPriorConfig(pydantic.BaseModel):
    """Base configuration for pre-softmax content score priors."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class ScalarContentPriorConfig(BaseContentPriorConfig):
    """Parametric base-plus-diagonal content score configuration."""

    content_type: Literal["scalar"] = pydantic.Field(
        default="scalar",
        description="Discriminator selecting parametric base-plus-diagonal content scores.",
    )
    diagonal_scores: list[list[float]] = pydantic.Field(
        description="Additional diagonal content scores (j = i) indexed by layer and head.",
    )
    base_scores: list[list[float]] = pydantic.Field(
        description="Baseline content scores indexed by layer and head.",
    )

    @pydantic.model_validator(mode="after")
    def validate_dimensions(self) -> "ScalarContentPriorConfig":
        """
        Validate non-empty outer and inner lists with matching row lengths.

        Returns:
            Validated `ScalarContentPriorConfig` instance.

        """
        if len(self.diagonal_scores) == 0 or len(self.base_scores) == 0:
            raise ValueError("diagonal_scores and base_scores must be non-empty")
        if len(self.diagonal_scores) != len(self.base_scores):
            raise ValueError(
                "diagonal_scores and base_scores must have equal outer length"
            )
        for diag_row, base_row in zip(
            self.diagonal_scores, self.base_scores, strict=True
        ):
            if len(diag_row) == 0 or len(base_row) == 0:
                raise ValueError(
                    "Rows in diagonal_scores and base_scores must be non-empty"
                )
            if len(diag_row) != len(base_row):
                raise ValueError(
                    "Each row in diagonal_scores must match the length of the corresponding row in base_scores",
                )
        return self


class HeatmapContentPriorConfig(BaseContentPriorConfig):
    """Saved pre-softmax QK heatmap content score configuration."""

    content_type: Literal["heatmap"] = pydantic.Field(
        default="heatmap",
        description="Discriminator selecting saved pre-softmax QK heatmaps.",
    )
    attention_heatmap_path: pydantic.DirectoryPath = pydantic.Field(
        description="Directory containing <sequence_length>/qk_mean.npy.",
    )


ContentPriorConfig = Annotated[
    ScalarContentPriorConfig | HeatmapContentPriorConfig,
    pydantic.Field(discriminator="content_type"),
]


def load_attention_heatmap(
    path: Path,
    *,
    sequence_length: int,
) -> Float[np.ndarray, "num_layers num_heads sequence_length sequence_length"]:
    """
    Load saved mean pre-softmax QK heatmaps for one sequence length.

    Args:
        path: Root heatmap directory containing `<sequence_length>/qk_mean.npy`.
        sequence_length: Sequence length subdirectory to load.

    Returns:
        Float64 array of shape `(num_layers, num_heads, sequence_length, sequence_length)`.

    """
    heatmap_path = path / str(sequence_length) / "qk_mean.npy"
    loaded: Float[
        np.ndarray, "num_layers num_heads sequence_length sequence_length"
    ] = np.asarray(
        np.load(heatmap_path, allow_pickle=False),
        dtype=np.float64,
    )
    if loaded.ndim != 4 or loaded.shape[-2:] != (sequence_length, sequence_length):
        raise ValueError(
            f"Heatmap shape {loaded.shape} does not match expected trailing shape ({sequence_length}, {sequence_length})",
        )
    return loaded


def _build_scalar_content_priors(
    config: ScalarContentPriorConfig,
    *,
    sequence_length: int,
    num_layers: int,
    num_heads: int,
) -> Float[np.ndarray, "num_layers num_heads sequence_length sequence_length"]:
    provided_layers = len(config.diagonal_scores)
    provided_heads = len(config.diagonal_scores[0])
    priors: Float[
        np.ndarray, "num_layers num_heads sequence_length sequence_length"
    ] = np.zeros(
        (num_layers, num_heads, sequence_length, sequence_length),
        dtype=np.float64,
    )
    identity: Float[np.ndarray, "sequence_length sequence_length"] = np.eye(
        sequence_length,
        dtype=np.float64,
    )
    for layer_idx in range(num_layers):
        selected_layer = min(layer_idx, provided_layers - 1)
        layer_diag = config.diagonal_scores[selected_layer]
        layer_base = config.base_scores[selected_layer]
        for head_idx in range(num_heads):
            selected_head = min(head_idx, provided_heads - 1)
            priors[layer_idx, head_idx] = (
                np.full(
                    (sequence_length, sequence_length),
                    layer_base[selected_head],
                    dtype=np.float64,
                )
                + layer_diag[selected_head] * identity
            )
    return priors


def make_content_priors(
    config: ContentPriorConfig,
    *,
    sequence_length: int,
    num_layers: int,
    num_heads: int,
) -> Float[np.ndarray, "num_layers num_heads sequence_length sequence_length"]:
    """
    Construct pre-softmax content prior matrices across all layers once per rollout.

    Args:
        config: Discriminated content prior configuration.
        sequence_length: Number of token positions along each axis.
        num_layers: Number of transformer layers.
        num_heads: Number of attention heads per layer.

    Returns:
        Float64 array of shape `(num_layers, num_heads, sequence_length, sequence_length)`.

    """
    match config:
        case ScalarContentPriorConfig():
            return _build_scalar_content_priors(
                config,
                sequence_length=sequence_length,
                num_layers=num_layers,
                num_heads=num_heads,
            )
        case HeatmapContentPriorConfig():
            heatmap: Float[
                np.ndarray, "num_layers num_heads sequence_length sequence_length"
            ] = load_attention_heatmap(
                config.attention_heatmap_path,
                sequence_length=sequence_length,
            )
            expected_shape = (num_layers, num_heads, sequence_length, sequence_length)
            if heatmap.shape != expected_shape:
                raise ValueError(
                    f"Heatmap shape {heatmap.shape} does not match expected shape {expected_shape}",
                )
            return heatmap
