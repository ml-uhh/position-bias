"""Qwen3 attention wrapper utilities."""

from typing import TYPE_CHECKING, override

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
    repeat_kv,
)
from transformers.processing_utils import Unpack
from transformers.utils.deprecation import deprecate_kwarg

from src.models.source_contributions import (
    capture_source_contribution_state,
    clear_source_contribution_state,
    initialize_source_contribution_state,
    value_source_removal_scores,
)

if TYPE_CHECKING:
    from collections.abc import Callable


class Qwen3AttentionWrapper(Qwen3Attention):  # type: ignore[misc]
    """Wrapper around Qwen3Attention for transient source-projection capture."""

    o_proj: nn.Linear
    capture_source_projection_state: bool
    last_source_attention_probs: torch.Tensor | None
    last_source_value_states: torch.Tensor | None

    def __init__(
        self,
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
        decompositions: list[tuple[torch.Tensor | None, torch.Tensor]],
        query_chunk_size: int = 16,
    ) -> list[torch.Tensor]:
        """Return forward-only ALTI scores for exact source vectors."""
        return value_source_removal_scores(
            self,
            decompositions,
            query_chunk_size=query_chunk_size,
        )

    @override
    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")  # type: ignore[misc]
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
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
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(
            self.q_proj(hidden_states).view(hidden_shape),
        ).transpose(1, 2)
        key_states = self.k_norm(
            self.k_proj(hidden_states).view(hidden_shape),
        ).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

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

        attention_interface: Callable = eager_attention_forward  # type: ignore[type-arg]
        if self.config._attn_implementation != "eager":  # noqa: SLF001
            attention_interface = ALL_ATTENTION_FUNCTIONS[
                self.config._attn_implementation  # noqa: SLF001
            ]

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
                attn_weights,
                repeat_kv(value_states, self.num_key_value_groups),
            )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights
