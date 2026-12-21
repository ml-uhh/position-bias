"""Shared transformer architecture dispatch and causal LM loading helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog
import torch
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from transformers.models.bloom.modeling_bloom import BloomForCausalLM
from transformers.models.falcon.modeling_falcon import FalconForCausalLM
from transformers.models.mpt.modeling_mpt import MptForCausalLM

from src.models.wrap import wrap_attention_layers
from src.util.causal_mask import disable_causal_mask

if TYPE_CHECKING:
    from src.util.configs import EvalConfig

logger = structlog.get_logger()


def architecture_layers(model: nn.Module) -> tuple[list[nn.Module], list[nn.Module]]:
    """
    Return ``(decoder_blocks, attention_branch_modules)`` for supported architectures.

    Each returned attention module outputs the pre-residual attention branch tensor
    immediately before the residual addition (e.g., ``self_attention.dense`` for
    Bloom, where the parent ``BloomAttention`` adds the residual internally).
    """
    match model:
        case MptForCausalLM():
            blocks = list(model.transformer.blocks)  # pyright: ignore[reportAttributeAccessIssue]
            return blocks, [block.attn for block in blocks]  # pyright: ignore[reportReturnType]
        case FalconForCausalLM():
            if model.config.new_decoder_architecture or model.config.parallel_attn:
                raise NotImplementedError(
                    "This module only supports Falcon's non-parallel, non-new-decoder-architecture "
                    "variant (e.g. falcon-rw-7b), where the residual add happens outside "
                    "self_attention; got new_decoder_architecture="
                    f"{model.config.new_decoder_architecture}, parallel_attn={model.config.parallel_attn}.",
                )
            blocks = list(model.transformer.h)  # pyright: ignore[reportAttributeAccessIssue]
            return blocks, [layer.self_attention for layer in blocks]  # pyright: ignore[reportReturnType]
        case BloomForCausalLM():
            if model.config.pretraining_tp > 1 and model.config.slow_but_exact:
                raise NotImplementedError(
                    "Only Bloom's default dense-projection path is supported; "
                    "pretraining_tp>1 with slow_but_exact bypasses self_attention.dense with a "
                    "manual tensor-parallel sum.",
                )
            blocks = list(model.transformer.h)  # pyright: ignore[reportAttributeAccessIssue]
            return blocks, [block.self_attention.dense for block in blocks]  # pyright: ignore[reportReturnType, reportAttributeAccessIssue]
        case _ if hasattr(model, "model") and hasattr(model.model, "layers"):
            blocks = list(model.model.layers)  # pyright: ignore[reportAttributeAccessIssue, reportArgumentType]
            if not blocks or not all(hasattr(block, "self_attn") for block in blocks):
                raise TypeError(
                    f"{type(model)} exposes model.layers but not one self_attn module per layer",
                )
            return blocks, [block.self_attn for block in blocks]  # pyright: ignore[reportGeneralTypeIssues]
        case _ if hasattr(model, "transformer") and hasattr(model.transformer, "blocks"):
            blocks = list(model.transformer.blocks)  # pyright: ignore[reportAttributeAccessIssue, reportArgumentType]
            return blocks, [block.attn for block in blocks]  # pyright: ignore[reportGeneralTypeIssues]
        case _:
            raise TypeError(f"This module does not support {type(model)}")


def decoder_blocks(model: nn.Module) -> list[nn.Module]:
    """Return each layer's decoder-block module in forward order."""
    return architecture_layers(model)[0]


def attention_branch_modules(model: nn.Module) -> list[nn.Module]:
    """Return each layer's pre-residual attention-branch submodule in forward order."""
    return architecture_layers(model)[1]


def load_causal_lm(
    eval_config: EvalConfig,
    *,
    eager_attention: bool = False,
    wrap_attention: bool = False,
    validate_architecture: bool = False,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load an eval-mode causal LM and tokenizer from an ``EvalConfig``."""
    model_config = eval_config.hf_model_config
    logger.info("Loading model and tokenizer", model_id=model_config.model_id)
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_id,
        padding_side="left",
        cache_dir=model_config.cache_dir,
        device_map=model_config.device_map or "auto",
        max_memory=model_config.max_memory,
    )
    tokenizer.pad_token = tokenizer.eos_token

    use_eager = eager_attention or eval_config.disable_causal_mask
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_id,
        cache_dir=model_config.cache_dir,
        device_map=model_config.device_map or "auto",
        max_memory=model_config.max_memory,
        dtype=torch.bfloat16,
        attn_implementation="eager" if use_eager else None,
    ).eval()
    model.requires_grad_(requires_grad=False)
    model.config.use_cache = False

    if eval_config.disable_causal_mask:
        disable_causal_mask(model)
        logger.info("Causal masking disabled (fully bidirectional attention).")

    if wrap_attention or eval_config.enable_qk_stats:
        wrap_attention_layers(model, eval_config.sequence_length)

    if validate_architecture:
        architecture_layers(model)

    model.eval()
    return model, tokenizer
