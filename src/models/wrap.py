"""Functions to wrap attention layers in models."""

from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from transformers.models.bloom.modeling_bloom import BloomBlock, BloomForCausalLM
from transformers.models.falcon.modeling_falcon import (
    FalconDecoderLayer,
    FalconForCausalLM,
)
from transformers.models.mpt.modeling_mpt import MptBlock, MptForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM
from transformers.models.smollm3.modeling_smollm3 import (
    SmolLM3DecoderLayer,
    SmolLM3ForCausalLM,
)

from src.models.bloom import BloomAttentionWrapper
from src.models.falcon import FalconAttentionWrapper
from src.models.mpt import MptAttentionWrapper
from src.models.qwen2 import Qwen2AttentionWrapper
from src.models.qwen3 import Qwen3AttentionWrapper
from src.models.smollm3 import SmolLM3AttentionWrapper
from src.util.logging import LoggerWrapper


def _replace_attention_module[WrapperT: nn.Module](
    current: nn.Module,
    replacement: WrapperT,
    reference_weight: torch.Tensor,
) -> WrapperT:
    state = current.state_dict()
    wrapped = replacement.to(
        device=reference_weight.device,
        dtype=reference_weight.dtype,
    )
    wrapped.load_state_dict(state)
    return wrapped


def _wrap_bloom_layers(model: BloomForCausalLM, sequence_length: int) -> None:
    for layer_idx, layer in enumerate(model.transformer.h):
        assert isinstance(layer, BloomBlock)
        layer.self_attention = _replace_attention_module(
            layer.self_attention,
            BloomAttentionWrapper(
                config=model.config,
                layer_idx=layer_idx,
                sequence_length=sequence_length,
            ),
            layer.self_attention.query_key_value.weight,
        )


def _wrap_falcon_layers(model: FalconForCausalLM, sequence_length: int) -> None:
    for layer_idx, layer in enumerate(model.transformer.h):
        assert isinstance(layer, FalconDecoderLayer)
        layer.self_attention = _replace_attention_module(
            layer.self_attention,
            FalconAttentionWrapper(
                config=model.config,
                layer_idx=layer_idx,
                sequence_length=sequence_length,
            ),
            layer.self_attention.query_key_value.weight,
        )


def _wrap_mpt_layers(model: MptForCausalLM, sequence_length: int) -> None:
    for layer_idx, layer in enumerate(model.transformer.blocks):
        assert isinstance(layer, MptBlock)
        layer.attn = _replace_attention_module(
            layer.attn,
            MptAttentionWrapper(
                config=model.config,
                layer_idx=layer_idx,
                sequence_length=sequence_length,
            ),
            layer.attn.Wqkv.weight,
        )


def _wrap_qwen2_layers(model: Qwen2ForCausalLM) -> None:
    for layer_idx, layer in enumerate(model.model.layers):
        assert isinstance(layer, Qwen2DecoderLayer)
        layer.self_attn = _replace_attention_module(
            layer.self_attn,
            Qwen2AttentionWrapper(config=model.config, layer_idx=layer_idx),
            layer.self_attn.q_proj.weight,
        )


def _wrap_qwen3_layers(model: Qwen3ForCausalLM) -> None:
    for layer_idx, layer in enumerate(model.model.layers):
        assert isinstance(layer, Qwen3DecoderLayer)
        layer.self_attn = _replace_attention_module(
            layer.self_attn,
            Qwen3AttentionWrapper(config=model.config, layer_idx=layer_idx),
            layer.self_attn.q_proj.weight,
        )


def _wrap_smollm3_layers(model: SmolLM3ForCausalLM) -> None:
    for layer_idx, layer in enumerate(model.model.layers):
        assert isinstance(layer, SmolLM3DecoderLayer)
        layer.self_attn = _replace_attention_module(
            layer.self_attn,
            SmolLM3AttentionWrapper(config=model.config, layer_idx=layer_idx),
            layer.self_attn.q_proj.weight,
        )


def wrap_attention_layers(model: nn.Module, sequence_length: int) -> None:
    """
    Replace supported model attention layers with wrapper implementations.

    Traverses the model and replaces backbone-specific attention layers with corresponding wrapper classes.

    Args:
        model: The model to modify in-place.
        sequence_length: Sequence length used to allocate ALiBi wrapper buffers.

    """
    match model:
        case BloomForCausalLM():
            _wrap_bloom_layers(model, sequence_length)
        case FalconForCausalLM():
            _wrap_falcon_layers(model, sequence_length)
        case MptForCausalLM():
            _wrap_mpt_layers(model, sequence_length)
        case Qwen2ForCausalLM():
            _wrap_qwen2_layers(model)
        case Qwen3ForCausalLM():
            _wrap_qwen3_layers(model)
        case SmolLM3ForCausalLM():
            _wrap_smollm3_layers(model)
        case _:
            LoggerWrapper.warning(
                f"Model type {type(model)} not supported for wrapping attention layers.",
            )


def wrapped_attention_layers(model: nn.Module) -> list[nn.Module] | None:
    """Return wrapped attention submodules for supported architectures."""
    match model:
        case BloomForCausalLM():
            return [cast("nn.Module", layer.self_attention) for layer in model.transformer.h]
        case FalconForCausalLM():
            return [cast("nn.Module", layer.self_attention) for layer in model.transformer.h]
        case MptForCausalLM():
            return [cast("nn.Module", layer.attn) for layer in model.transformer.blocks]
        case Qwen2ForCausalLM() | Qwen3ForCausalLM() | SmolLM3ForCausalLM():
            return [cast("nn.Module", layer.self_attn) for layer in model.model.layers]
        case _:
            return None


def save_wrapper_stats(
    model: nn.Module,
    save_path: Path,
    sequence_length: int,
) -> None:
    """Save per-layer wrapper statistics (QK and optional attention probabilities)."""
    attention_layers = wrapped_attention_layers(model)
    if attention_layers is None:
        LoggerWrapper.warning(
            f"Model type {type(model)} not supported for saving wrapper statistics.",
        )
        return

    if not attention_layers:
        LoggerWrapper.warning(
            f"Model type {type(model)} has zero attention layers for saving wrapper statistics.",
        )
        return
    if not hasattr(attention_layers[0], "qk_sum"):
        raise TypeError(
            f"Attention layers on {type(model).__name__} do not collect QK wrapper buffers.",
        )

    config = cast("Any", model.config)
    shape = (
        len(attention_layers),
        int(config.num_attention_heads),
        sequence_length,
        sequence_length,
    )
    global_qk_mean = torch.zeros(shape)
    global_qk_var = torch.zeros(shape)
    global_prob_mean = torch.zeros(shape)
    global_prob_var = torch.zeros(shape)
    has_probs = False

    for layer_idx, attn in enumerate(attention_layers):
        LoggerWrapper.info(f"Saving stats for layer {layer_idx}")
        wrapper = cast("Any", attn)
        qk_mean = wrapper.qk_sum / wrapper.qk_count
        qk_var = wrapper.qk_sum_sq / wrapper.qk_count - qk_mean**2
        global_qk_mean[layer_idx] = qk_mean
        global_qk_var[layer_idx] = qk_var

        prob_count = int(getattr(attn, "attention_probs_count", 0))
        if prob_count > 0:
            has_probs = True
            prob_mean = wrapper.attention_probs / prob_count
            prob_var = wrapper.attention_probs_sq / prob_count - prob_mean**2
            global_prob_mean[layer_idx] = prob_mean
            global_prob_var[layer_idx] = prob_var

    torch.save(global_qk_mean, save_path / "qk_mean.pt")
    torch.save(global_qk_var, save_path / "qk_var.pt")
    if has_probs:
        torch.save(global_prob_mean, save_path / "attention_probs_mean.pt")
        torch.save(global_prob_var, save_path / "attention_probs_var.pt")


def save_attribution_stats(
    attribution: torch.Tensor,
    save_path: Path,
    per_head_attribution: torch.Tensor | None = None,
) -> None:
    """
    Save attribution statistics to disk.

    Writes the attribution tensor to disk if it is non-empty, otherwise logs
    a warning and skips saving.

    Args:
        attribution: Attribution tensor of shape (num_layers, seq_len) giving,
            for each decoder layer, the L2 norm over hidden of
            d(||layer_output[:, -1, :]||_2) / d(inputs_embeds) averaged over
            batches per input-token position.
        save_path: Directory to save the tensor to.
        per_head_attribution: Optional per-head attribution tensor of shape
            (num_layers, seq_len, num_heads) giving, for each decoder layer
            and attention head, the L2 norm over head_dim of
            d(||final_hidden[:, -1, :]||_2) / d(o_proj_input_head) averaged
            over batches per input-token position.

    """
    if attribution.numel() == 0:
        LoggerWrapper.warning("Attribution tensor is empty. Skipping save.")
        return
    torch.save(attribution, save_path / "input_grad_l2_mean.pt")
    if per_head_attribution is not None:
        if per_head_attribution.numel() == 0:
            LoggerWrapper.warning("Per-head attribution tensor is empty. Skipping save.")
            return
        torch.save(per_head_attribution, save_path / "input_grad_l2_per_head.pt")
