"""Functions to wrap attention layers in RoPE models."""

from jaxtyping import Float
import torch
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
from src.util.logging import LoggerWrapper


def _replace_attention_module[WrapperT: nn.Module](
    *,
    current: nn.Module,
    replacement: WrapperT,
    reference_weight: Float[torch.Tensor, "out_features in_features"],
) -> WrapperT:
    state = current.state_dict()
    wrapped = replacement.to(
        device=reference_weight.device,
        dtype=reference_weight.dtype,
    )
    wrapped.load_state_dict(state)
    return wrapped


def _wrap_qwen2_layers(model: Qwen2ForCausalLM) -> None:
    for layer_idx, layer in enumerate(model.model.layers):
        assert isinstance(layer, Qwen2DecoderLayer)
        layer.self_attn = _replace_attention_module(
            current=layer.self_attn,
            replacement=Qwen2AttentionWrapper(config=model.config, layer_idx=layer_idx),
            reference_weight=layer.self_attn.q_proj.weight,
        )


def _wrap_qwen3_layers(model: Qwen3ForCausalLM) -> None:
    for layer_idx, layer in enumerate(model.model.layers):
        assert isinstance(layer, Qwen3DecoderLayer)
        layer.self_attn = _replace_attention_module(
            current=layer.self_attn,
            replacement=Qwen3AttentionWrapper(config=model.config, layer_idx=layer_idx),
            reference_weight=layer.self_attn.q_proj.weight,
        )


def _wrap_smollm3_layers(model: SmolLM3ForCausalLM) -> None:
    for layer_idx, layer in enumerate(model.model.layers):
        assert isinstance(layer, SmolLM3DecoderLayer)
        layer.self_attn = _replace_attention_module(
            current=layer.self_attn,
            replacement=SmolLM3AttentionWrapper(
                config=model.config, layer_idx=layer_idx
            ),
            reference_weight=layer.self_attn.q_proj.weight,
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
