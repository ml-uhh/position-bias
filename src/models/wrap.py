"""Functions to wrap attention layers in RoPE models."""

import types

from torch import nn
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM
from transformers.models.smollm3.modeling_smollm3 import (
    SmolLM3DecoderLayer,
    SmolLM3ForCausalLM,
)

from src.models.qwen2 import Qwen2AttentionWrapper
from src.models.qwen3 import Qwen3AttentionWrapper
from src.models.smollm3 import SmolLM3AttentionWrapper
from src.models.source_contributions import initialize_source_contribution_state
from src.util.logging import LoggerWrapper

RopeWrapperClass = (
    type[Qwen2AttentionWrapper]
    | type[Qwen3AttentionWrapper]
    | type[SmolLM3AttentionWrapper]
)


def _promote_attention_module(
    current: nn.Module,
    *,
    wrapper_type: RopeWrapperClass,
) -> None:
    if isinstance(current, wrapper_type):
        return
    current.__class__ = wrapper_type
    assert isinstance(
        current,
        Qwen2AttentionWrapper | Qwen3AttentionWrapper | SmolLM3AttentionWrapper,
    )
    initialize_source_contribution_state(current)
    if "_old_forward" in current.__dict__:
        current.__dict__["_old_forward"] = types.MethodType(
            wrapper_type.forward,
            current,
        )


def _wrap_qwen2_layers(model: Qwen2ForCausalLM) -> None:
    for layer in model.model.layers:
        assert isinstance(layer, Qwen2DecoderLayer)
        _promote_attention_module(
            layer.self_attn,
            wrapper_type=Qwen2AttentionWrapper,
        )


def _wrap_qwen3_layers(model: Qwen3ForCausalLM) -> None:
    for layer in model.model.layers:
        assert isinstance(layer, Qwen3DecoderLayer)
        _promote_attention_module(
            layer.self_attn,
            wrapper_type=Qwen3AttentionWrapper,
        )


def _wrap_smollm3_layers(model: SmolLM3ForCausalLM) -> None:
    for layer in model.model.layers:
        assert isinstance(layer, SmolLM3DecoderLayer)
        _promote_attention_module(
            layer.self_attn,
            wrapper_type=SmolLM3AttentionWrapper,
        )


def wrap_attention_layers(model: nn.Module) -> None:
    """
    Replace supported RoPE attention layers with wrapper implementations.

    Traverses the model and installs backbone-specific attention wrapper modules.

    Args:
        model: The model to modify in-place.

    """
    match model:
        case Qwen2ForCausalLM():
            _wrap_qwen2_layers(model)
        case Qwen3ForCausalLM():
            _wrap_qwen3_layers(model)
        case SmolLM3ForCausalLM():
            _wrap_smollm3_layers(model)
        case _:
            LoggerWrapper.warning(
                f"Model type {type(model)} is unsupported for attention wrapping.",
            )
