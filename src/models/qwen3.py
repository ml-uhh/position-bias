"""Qwen3 attention wrapper utilities."""

from typing import TYPE_CHECKING, override

import einops
from jaxtyping import Float, Int, Shaped
import torch
from torch import nn
from transformers import Cache
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.processing_utils import Unpack

from src.models.source_contributions import (
    capture_source_contribution_state,
    clear_source_contribution_state,
    initialize_source_contribution_state,
    value_source_removal_scores,
)

if TYPE_CHECKING:
    from collections.abc import Callable


class Qwen3AttentionWrapper(Qwen3Attention):
    """Wrapper around Qwen3Attention for transient source-projection capture."""

    o_proj: nn.Linear
    capture_source_projection_state: bool
    last_source_attention_probs: Float[torch.Tensor, "batch heads query key"] | None
    last_source_value_states: Float[torch.Tensor, "batch heads key head_dim"] | None

    def __init__(
        self,
        *,
        config: Qwen3Config,
        layer_idx: int,
    ) -> None:
        """
        Initialize the Qwen3AttentionWrapper.

        Args:
            config: Qwen3 model configuration.
            layer_idx: Layer index in the model.

        """
        super().__init__(config, layer_idx)
        initialize_source_contribution_state(self)

    def clear_source_projection_state(self) -> None:
        """Release current-batch tensors retained for a forward hook."""
        clear_source_contribution_state(self)

    def value_source_removal_scores(
        self,
        decompositions: list[
            tuple[
                Float[torch.Tensor, "batch query hidden"] | None,
                Float[torch.Tensor, "batch query hidden"],
            ]
        ],
        *,
        query_chunk_size: int,
    ) -> list[Float[torch.Tensor, "batch query key"]]:
        """
        Return forward-only ALTI scores for exact source vectors.

        Args:
            decompositions: Per-output tuples pairing an optional diagonal addition tensor with the local target tensor.
            query_chunk_size: Number of query positions processed per chunk.

        Returns:
            List of source removal score tensors matching the order of `decompositions`.

        """
        return value_source_removal_scores(
            self,
            decompositions,
            query_chunk_size=query_chunk_size,
        )

    @override
    def forward(
        self,
        hidden_states: Float[torch.Tensor, "batch sequence_length hidden"],
        position_embeddings: tuple[
            Float[torch.Tensor, "batch sequence_length head_dim"],
            Float[torch.Tensor, "batch sequence_length head_dim"],
        ],
        attention_mask: Shaped[torch.Tensor, "..."] | None,
        past_key_values: Cache | None = None,
        cache_position: Int[torch.LongTensor, " sequence_length"] | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[
        Float[torch.Tensor, "batch sequence_length hidden"],
        Float[torch.Tensor, "batch heads sequence_length key_sequence_length"] | None,
    ]:
        """
        Run attention and optionally retain source-projection tensors for hooks.

        Args:
            hidden_states: Input hidden states.
            position_embeddings: Rotary position embeddings `(cos, sin)`.
            attention_mask: Attention mask.
            past_key_values: Cached key-values for generation.
            cache_position: Cache position for static cache.
            **kwargs: Additional keyword arguments for attention backends.

        Returns:
            Attention output and attention weights.

        """
        query_states: Float[torch.Tensor, "batch heads sequence_length head_dim"] = (
            einops.rearrange(
                self.q_norm(
                    einops.rearrange(
                        self.q_proj(hidden_states),
                        "batch sequence_length (heads head_dim) -> batch sequence_length heads head_dim",
                        head_dim=self.head_dim,
                    ),
                ),
                "batch sequence_length heads head_dim -> batch heads sequence_length head_dim",
            )
        )
        key_states: Float[torch.Tensor, "batch kv_heads sequence_length head_dim"] = (
            einops.rearrange(
                self.k_norm(
                    einops.rearrange(
                        self.k_proj(hidden_states),
                        "batch sequence_length (kv_heads head_dim) -> batch sequence_length kv_heads head_dim",
                        head_dim=self.head_dim,
                    ),
                ),
                "batch sequence_length kv_heads head_dim -> batch kv_heads sequence_length head_dim",
            )
        )
        value_states: Float[torch.Tensor, "batch kv_heads sequence_length head_dim"] = (
            einops.rearrange(
                self.v_proj(hidden_states),
                "batch sequence_length (kv_heads head_dim) -> batch kv_heads sequence_length head_dim",
                head_dim=self.head_dim,
            )
        )

        cos: Float[torch.Tensor, "batch sequence_length head_dim"]
        sin: Float[torch.Tensor, "batch sequence_length head_dim"]
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states,
            key_states,
            cos,
            sin,
        )

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states,
                value_states,
                self.layer_idx,
                cache_kwargs,
            )

        attention_interface: Callable[
            ...,
            tuple[
                Float[torch.Tensor, "batch sequence_length heads head_dim"],
                Float[torch.Tensor, "batch heads sequence_length key_sequence_length"]
                | None,
            ],
        ] = eager_attention_forward
        if self.config._attn_implementation != "eager":  # noqa: SLF001
            attention_interface = ALL_ATTENTION_FUNCTIONS[
                self.config._attn_implementation  # noqa: SLF001
            ]

        attn_output: Float[torch.Tensor, "batch sequence_length heads head_dim"]
        attn_weights: (
            Float[torch.Tensor, "batch heads sequence_length key_sequence_length"]
            | None
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        if self.capture_source_projection_state:
            if attn_weights is None:
                raise RuntimeError(
                    "Capturing source-projection state requires attention weights from eager attention.",
                )
            capture_source_contribution_state(
                self,
                attention_probs=attn_weights,
                expanded_value_states=einops.repeat(
                    value_states,
                    "batch kv_heads key_sequence_length head_dim -> batch (kv_heads group) key_sequence_length head_dim",
                    group=self.num_key_value_groups,
                ),
            )

        attn_output_flat: Float[torch.Tensor, "batch sequence_length hidden"] = (
            einops.rearrange(
                attn_output,
                "batch sequence_length heads head_dim -> batch sequence_length (heads head_dim)",
            ).contiguous()
        )
        projected: Float[torch.Tensor, "batch sequence_length hidden"] = self.o_proj(
            attn_output_flat
        )
        return projected, attn_weights
