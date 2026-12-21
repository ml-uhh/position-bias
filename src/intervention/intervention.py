r"""
local beta intervention on the attention branch, generalized across architectures.

Provides ``BetaScale``, a differentiable context manager that scales every supported model's
attention-branch output tensor by a fixed ``beta`` immediately before the residual addition, leaving
the residual stream, MLP, attention probabilities, and full block output otherwise untouched. Used to
test a pre-specified causal prediction of the rollout theory without fitting or recalibrating the
rollout against influence curves.

Requires a module whose own forward output *is* the attention-branch value immediately before the
residual add -- scaling its output there is exactly ``beta * Attn_t(X_t)``, whether that module is
the whole attention submodule (its residual add happens externally, in the block/layer's own
forward) or a child submodule inside it (if the parent adds the residual internally, but a child
computes the pre-residual value before that happens). ``_make_hook`` handles both a tuple-returning
module (scales element 0, leaves the rest -- e.g. attention weights -- untouched) and a
bare-tensor-returning module identically. Supported:

- MPT (``transformer.blocks[i].attn``): residual add is external, in ``MptBlock.forward``.
- Falcon, non-parallel/non-new-decoder-architecture only, e.g. falcon-rw-7b
  (``transformer.h[i].self_attention``): residual add is external, in
  ``FalconDecoderLayer.forward`` via ``dropout_add(attention_output, residual, ...)`` called *after*
  ``self_attention`` returns.
- Bloom, default (non-tensor-parallel) path only (``transformer.h[i].self_attention.dense``):
  ``BloomAttention.forward`` adds the residual *internally*
  (``dropout_add(self.dense(context_layer), residual, ...)``), so hooking ``self_attention`` itself
  would scale the already-residual-added value -- wrong. But ``self.dense``'s own output is exactly
  the attention branch's final projection, computed *before* that internal residual add, so hooking
  ``self_attention.dense`` instead achieves the same ``x + beta*Attn(x)`` semantics as MPT/Falcon.
  Same mechanism already used and validated for Bloom's Q1/Q2 capture in
  the branch-capture implementation. ``pretraining_tp>1`` with ``slow_but_exact``
  bypasses ``self.dense`` with a manual tensor-parallel sum and is rejected.
- Decoder architectures with ``model.layers[i].self_attn`` whose residual addition is performed
  by the decoder layer after ``self_attn`` returns. This covers the Qwen2, Qwen3, and SmolLM3
  implementations used in the RoPE experiments; the hooked tuple's first element is the
  post-output-projection attention branch.

Falcon's parallel-attention and new-decoder-architecture variants are **not** supported: unlike
Bloom, their attention output is summed with the MLP output *before* the single external residual
add, so there is no submodule whose own output isolates just the attention branch's contribution.
"""

from collections.abc import Callable
from types import TracebackType
from typing import Self

import structlog
import torch
from torch import nn
from transformers import PreTrainedModel, PreTrainedTokenizer

from src.models.architecture import (
    architecture_layers as _shared_architecture_layers,
    load_causal_lm,
)
from src.util.configs import EvalConfig

logger = structlog.get_logger()


def load_causal_model(eval_config: EvalConfig) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a causal LM for the Q3 beta intervention, validating architecture support."""
    return load_causal_lm(eval_config, validate_architecture=True)


def _architecture_layers(model: PreTrainedModel) -> tuple[list[nn.Module], list[nn.Module]]:
    """Return (decoder blocks, attention submodules) for every supported architecture."""
    return _shared_architecture_layers(model)


def _attention_modules(model: PreTrainedModel) -> list[nn.Module]:
    """Return each layer's attention submodule, in the residual-external module path BetaScale requires."""
    return _architecture_layers(model)[1]


def _decoder_blocks(model: PreTrainedModel) -> list[nn.Module]:
    """Return each layer's whole decoder-block module, in the same order as ``_attention_modules``."""
    return _architecture_layers(model)[0]


class BetaScale:
    """Scale every supported model's attention branch output by ``beta``, before the residual add."""

    def __init__(self, model: PreTrainedModel, beta: float) -> None:
        """
        Prepare (but do not yet register) a beta-scaling intervention for ``model``.

        Args:
            model: Causal LM whose attention submodules (see module docstring for the supported
                architectures) will be hooked.
            beta: Scale factor applied to each attention module's output tensor.

        """
        self.model = model
        self.beta = beta
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(
        self,
    ) -> Callable[
        [nn.Module, object, torch.Tensor | tuple[torch.Tensor, ...]],
        torch.Tensor | tuple[torch.Tensor, ...],
    ]:
        beta = self.beta

        def hook(
            _module: nn.Module,
            _input_data: object,
            output: torch.Tensor | tuple[torch.Tensor, ...],
        ) -> torch.Tensor | tuple[torch.Tensor, ...]:
            if isinstance(output, tuple):
                return (beta * output[0], *output[1:])
            return beta * output

        return hook

    def __enter__(self) -> Self:
        """Register the beta-scaling forward hook on every attention module."""
        for attn in _attention_modules(self.model):
            self._handles.append(attn.register_forward_hook(self._make_hook()))  # pyright: ignore[reportAttributeAccessIssue]
        logger.info(f"BetaScale entered: beta={self.beta}, {len(self._handles)} hooks registered")
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """Remove every hook registered by ``__enter__``."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
