"""Shared transformer architecture dispatch and causal LM loading helpers."""

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import torch
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from transformers.models.bloom.modeling_bloom import (
    BloomAttention,
    BloomBlock,
    BloomForCausalLM,
)
from transformers.models.falcon.modeling_falcon import (
    FalconAttention,
    FalconDecoderLayer,
    FalconForCausalLM,
)
from transformers.models.mpt.modeling_mpt import MptAttention, MptBlock, MptForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM
from transformers.models.smollm3.modeling_smollm3 import (
    SmolLM3DecoderLayer,
    SmolLM3ForCausalLM,
)

from src.models.qwen2 import Qwen2AttentionWrapper
from src.models.qwen3 import Qwen3AttentionWrapper
from src.models.smollm3 import SmolLM3AttentionWrapper
from src.models.wrap import wrap_attention_layers
from src.util.logging import LoggerWrapper

if TYPE_CHECKING:
    from src.util.configs import EvalConfig

AlibiAttentionModule = BloomAttention | FalconAttention | MptAttention
RopeAttentionWrapper = (
    Qwen2AttentionWrapper | Qwen3AttentionWrapper | SmolLM3AttentionWrapper
)


def _collect_layers[BlockT: nn.Module](
    raw_blocks: Iterable[nn.Module],
    *,
    block_type: type[BlockT],
    extract_attention: Callable[[BlockT], nn.Module],
) -> tuple[list[nn.Module], list[nn.Module]]:
    blocks: list[nn.Module] = []
    attention_modules: list[nn.Module] = []
    for block in raw_blocks:
        assert isinstance(block, block_type)
        blocks.append(block)
        attention_modules.append(extract_attention(block))
    return blocks, attention_modules


def architecture_layers(model: nn.Module) -> tuple[list[nn.Module], list[nn.Module]]:
    """
    Return `(decoder_blocks, attention_branch_modules)` for supported architectures.

    Each returned attention module outputs the pre-residual attention branch tensor immediately before the residual addition (for Bloom, `self_attention.dense` runs before `BloomAttention` adds the residual internally).

    Args:
        model: Causal language model instance to inspect.

    Returns:
        Pair of ordered lists containing decoder blocks and pre-residual attention branch modules.

    """
    match model:
        case MptForCausalLM():
            return _collect_layers(
                model.transformer.blocks,
                block_type=MptBlock,
                extract_attention=lambda block: block.attn,
            )
        case FalconForCausalLM():
            if model.config.new_decoder_architecture or model.config.parallel_attn:
                raise NotImplementedError(
                    f"Only Falcon's non-parallel, standard-decoder architecture variant (such as falcon-rw-7b) is supported; got new_decoder_architecture={model.config.new_decoder_architecture}, parallel_attn={model.config.parallel_attn}."
                )
            return _collect_layers(
                model.transformer.h,
                block_type=FalconDecoderLayer,
                extract_attention=lambda layer: layer.self_attention,
            )
        case BloomForCausalLM():
            if model.config.pretraining_tp > 1 and model.config.slow_but_exact:
                raise NotImplementedError(
                    "Only Bloom's default dense-projection path is supported; pretraining_tp > 1 with slow_but_exact bypasses self_attention.dense."
                )
            return _collect_layers(
                model.transformer.h,
                block_type=BloomBlock,
                extract_attention=lambda block: block.self_attention.dense,
            )
        case Qwen2ForCausalLM():
            return _collect_layers(
                model.model.layers,
                block_type=Qwen2DecoderLayer,
                extract_attention=lambda layer: layer.self_attn,
            )
        case Qwen3ForCausalLM():
            return _collect_layers(
                model.model.layers,
                block_type=Qwen3DecoderLayer,
                extract_attention=lambda layer: layer.self_attn,
            )
        case SmolLM3ForCausalLM():
            return _collect_layers(
                model.model.layers,
                block_type=SmolLM3DecoderLayer,
                extract_attention=lambda layer: layer.self_attn,
            )
        case _:
            raise TypeError(f"Unsupported model architecture: {type(model).__name__}.")


def source_attention_wrappers(
    model: nn.Module,
) -> tuple[list[nn.Module], list[RopeAttentionWrapper]]:
    """
    Return `(decoder_blocks, attention_wrappers)` for wrapped RoPE models.

    Args:
        model: RoPE causal language model whose attention layers are wrapped.

    Returns:
        Pair of ordered lists containing decoder blocks and attention wrapper modules.

    """
    blocks: list[nn.Module] = []
    wrappers: list[RopeAttentionWrapper] = []
    match model:
        case Qwen2ForCausalLM():
            for layer in model.model.layers:
                assert isinstance(layer, Qwen2DecoderLayer)
                if not isinstance(layer.self_attn, Qwen2AttentionWrapper):
                    raise TypeError(
                        f"Expected Qwen2AttentionWrapper on Qwen2DecoderLayer, got {type(layer.self_attn).__name__}."
                    )
                blocks.append(layer)
                wrappers.append(layer.self_attn)
            return blocks, wrappers
        case Qwen3ForCausalLM():
            for layer in model.model.layers:
                assert isinstance(layer, Qwen3DecoderLayer)
                if not isinstance(layer.self_attn, Qwen3AttentionWrapper):
                    raise TypeError(
                        f"Expected Qwen3AttentionWrapper on Qwen3DecoderLayer, got {type(layer.self_attn).__name__}."
                    )
                blocks.append(layer)
                wrappers.append(layer.self_attn)
            return blocks, wrappers
        case SmolLM3ForCausalLM():
            for layer in model.model.layers:
                assert isinstance(layer, SmolLM3DecoderLayer)
                if not isinstance(layer.self_attn, SmolLM3AttentionWrapper):
                    raise TypeError(
                        f"Expected SmolLM3AttentionWrapper on SmolLM3DecoderLayer, got {type(layer.self_attn).__name__}."
                    )
                blocks.append(layer)
                wrappers.append(layer.self_attn)
            return blocks, wrappers
        case _:
            raise TypeError(
                f"{type(model).__name__} does not support wrapped source-projection capture."
            )


def alibi_attention_modules(
    model: nn.Module,
) -> tuple[list[nn.Module], list[nn.Module], list[AlibiAttentionModule]]:
    """
    Return `(decoder_blocks, branch_modules, attention_modules)` for ALiBi architectures.

    Args:
        model: ALiBi causal language model instance to inspect.

    Returns:
        Tuple of ordered lists containing decoder blocks, pre-residual branch modules, and attention modules.

    """
    blocks: list[nn.Module] = []
    branch_modules: list[nn.Module] = []
    attention_modules: list[AlibiAttentionModule] = []
    match model:
        case MptForCausalLM():
            for block in model.transformer.blocks:
                assert isinstance(block, MptBlock)
                assert isinstance(block.attn, MptAttention)
                blocks.append(block)
                branch_modules.append(block.attn)
                attention_modules.append(block.attn)
            return blocks, branch_modules, attention_modules
        case FalconForCausalLM():
            if (
                not model.config.alibi
                or model.config.new_decoder_architecture
                or model.config.parallel_attn
            ):
                raise NotImplementedError(
                    f"Only Falcon's ALiBi, non-parallel, standard-decoder architecture variant (such as falcon-rw-7b) is supported; got alibi={model.config.alibi}, new_decoder_architecture={model.config.new_decoder_architecture}, parallel_attn={model.config.parallel_attn}."
                )
            for layer in model.transformer.h:
                assert isinstance(layer, FalconDecoderLayer)
                assert isinstance(layer.self_attention, FalconAttention)
                blocks.append(layer)
                branch_modules.append(layer.self_attention)
                attention_modules.append(layer.self_attention)
            return blocks, branch_modules, attention_modules
        case BloomForCausalLM():
            if model.config.pretraining_tp > 1 and model.config.slow_but_exact:
                raise NotImplementedError(
                    "Only Bloom's default dense-projection path is supported; pretraining_tp > 1 with slow_but_exact bypasses self_attention.dense."
                )
            for block in model.transformer.h:
                assert isinstance(block, BloomBlock)
                assert isinstance(block.self_attention, BloomAttention)
                blocks.append(block)
                branch_modules.append(block.self_attention.dense)
                attention_modules.append(block.self_attention)
            return blocks, branch_modules, attention_modules
        case _:
            raise TypeError(
                f"{type(model).__name__} does not support ALiBi attention-probability capture."
            )


def decoder_blocks(model: nn.Module) -> list[nn.Module]:
    """
    Return each layer's decoder-block module in forward order.

    Args:
        model: Causal language model instance to inspect.

    Returns:
        Ordered list of decoder block modules.

    """
    return architecture_layers(model)[0]


def attention_branch_modules(model: nn.Module) -> list[nn.Module]:
    """
    Return each layer's pre-residual attention-branch submodule in forward order.

    Args:
        model: Causal language model instance to inspect.

    Returns:
        Ordered list of pre-residual attention branch modules.

    """
    return architecture_layers(model)[1]


def load_causal_lm(
    eval_config: "EvalConfig",
    *,
    eager_attention: bool,
    wrap_attention: bool,
    validate_architecture: bool,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
    Load an eval-mode causal LM and tokenizer from an `EvalConfig`.

    Args:
        eval_config: Evaluation configuration specifying model identifier, revision, and device placement.
        eager_attention: Whether to load the model with the eager attention implementation.
        wrap_attention: Whether to replace supported RoPE attention modules with capture wrappers.
        validate_architecture: Whether to verify that the loaded architecture matches a supported dispatch branch.

    Returns:
        Pair containing the loaded evaluation-mode model and left-padded tokenizer.

    """
    model_config = eval_config.hf_model_config
    LoggerWrapper.info(
        "Loading model and tokenizer",
        model_id=model_config.model_id,
        revision=model_config.revision,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_id,
        revision=model_config.revision,
        padding_side="left",
        cache_dir=model_config.cache_dir,
    )
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_id,
        revision=model_config.revision,
        cache_dir=model_config.cache_dir,
        device_map=model_config.device_map or "auto",
        max_memory=model_config.max_memory,
        dtype=torch.bfloat16,
        attn_implementation="eager" if eager_attention else None,
    ).eval()
    model.requires_grad_(requires_grad=False)
    model.config.use_cache = False

    if wrap_attention:
        wrap_attention_layers(model)
        model.requires_grad_(requires_grad=False)

    if validate_architecture:
        architecture_layers(model)

    model.eval()
    return model, tokenizer
