"""Sanity checks for attention-branch scaling across supported architectures."""

from collections.abc import Callable
from typing import override

import pytest
import torch
from torch import nn
from transformers import (
    BloomConfig,
    BloomForCausalLM,
    FalconConfig,
    FalconForCausalLM,
    MptConfig,
    MptForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.models.bloom.modeling_bloom import BloomBlock
from transformers.models.smollm3.configuration_smollm3 import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM

from src.intervention.intervention import BetaScale
from src.models.architecture import attention_branch_modules
from src.util.hooks import AttentionScaleHook

# Offline randomly initialized configs mirror each backbone's real attention and residual wiring.
_TINY_FALCON_RW_CONFIG = FalconConfig(
    vocab_size=32,
    hidden_size=16,
    num_hidden_layers=3,
    num_attention_heads=2,
    alibi=True,
    new_decoder_architecture=False,
    parallel_attn=False,
    multi_query=False,
)

_TINY_BLOOM_CONFIG = BloomConfig(
    vocab_size=32,
    hidden_size=16,
    n_layer=3,
    n_head=2,
    pretraining_tp=1,
    slow_but_exact=False,
)

_TINY_MPT_CONFIG = MptConfig(
    vocab_size=32,
    d_model=16,
    n_heads=2,
    n_layers=3,
    expansion_ratio=2,
    max_seq_len=16,
)

_TINY_QWEN2_CONFIG = Qwen2Config(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=3,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=8,
)

_TINY_QWEN3_CONFIG = Qwen3Config(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=3,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=8,
)

_TINY_SMOLLM3_CONFIG = SmolLM3Config(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=3,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=8,
    no_rope_layers=[0, 1, 0],
    pad_token_id=0,
)


class _ToyAttn(nn.Module):
    """Toy attention submodule returning a linear context branch and constant weights."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = weight

    @override
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(context_output, attn_weights)` matching tuple-returning attention modules."""
        context = x @ self.weight
        weights = torch.ones(x.shape[0], x.shape[1])
        return context, weights


class _ToyBlock(nn.Module):
    """Toy transformer block adding the residual and attention branch outputs."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.attn = _ToyAttn(weight)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return `x + attn(x)[0]`."""
        attn_output, _attn_weights = self.attn(x)
        return x + attn_output


class _ToyModel(nn.Module):
    """Toy stack of `_ToyBlock` modules for closed-form hook verification."""

    def __init__(self, num_blocks: int = 2, hidden: int = 3) -> None:
        super().__init__()
        weight = torch.eye(hidden) * 0.5
        self.blocks: list[_ToyBlock] = [_ToyBlock(weight) for _ in range(num_blocks)]

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


def test_beta_one_reproduces_unmodified_output() -> None:
    """Verify that `AttentionScaleHook` with `beta=1.0` leaves the forward output bit-exact."""
    model = _ToyModel()
    x = torch.randn(2, 4, 3)

    baseline = model(x)
    with AttentionScaleHook(
        attention_modules=[block.attn for block in model.blocks], beta=1.0
    ):
        scaled = model(x)

    assert torch.equal(baseline, scaled)


def test_only_attention_branch_scaled() -> None:
    """Scaling multiplies the attention-output tensor and preserves weights and residual."""
    model = _ToyModel(num_blocks=1)
    x = torch.randn(2, 4, 3)
    beta = 2.0

    unscaled_attn_output, unscaled_weights = model.blocks[0].attn(x)

    captured: dict[str, torch.Tensor] = {}

    def capture_hook(
        _module: nn.Module,
        _input: object,
        output: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        captured["attn_output"], captured["attn_weights"] = output

    with AttentionScaleHook(
        attention_modules=[block.attn for block in model.blocks], beta=beta
    ):
        # Register after the scaling hook so this observer sees the value entering the residual add.
        handle = model.blocks[0].attn.register_forward_hook(capture_hook)
        try:
            block_output = model(x)
        finally:
            handle.remove()

    assert torch.allclose(captured["attn_output"], beta * unscaled_attn_output)
    assert torch.equal(captured["attn_weights"], unscaled_weights)
    assert torch.allclose(block_output, x + beta * unscaled_attn_output)


def test_gradients_flow_through_scaled_branch() -> None:
    """Gradients flow directly through the scaled attention branch."""
    model = _ToyModel(num_blocks=1)
    x = torch.randn(2, 4, 3, requires_grad=True)
    beta = 1.2

    with AttentionScaleHook(
        attention_modules=[block.attn for block in model.blocks], beta=beta
    ):
        output = model(x)
    output.sum().backward()

    assert x.grad is not None
    weight = model.blocks[0].attn.weight
    expected_grad = torch.ones_like(x) + beta * torch.ones(2, 4, 3) @ weight.T
    assert torch.allclose(x.grad, expected_grad, atol=1e-6)


def test_beta_one_reproduces_unmodified_gradients() -> None:
    """Verify that `AttentionScaleHook` with `beta=1.0` leaves backward-pass gradients bit-exact."""
    model = _ToyModel(num_blocks=1)
    x_baseline = torch.randn(2, 4, 3, requires_grad=True)
    x_scaled = x_baseline.detach().clone()
    x_scaled.requires_grad = True

    model(x_baseline).sum().backward()
    with AttentionScaleHook(
        attention_modules=[block.attn for block in model.blocks], beta=1.0
    ):
        model(x_scaled).sum().backward()

    assert x_baseline.grad is not None
    assert x_scaled.grad is not None
    assert torch.equal(x_baseline.grad, x_scaled.grad)


def test_hooks_removed_after_exit() -> None:
    """After exiting the context, forward passes match the unmodified baseline with zero hooks left."""
    model = _ToyModel()
    x = torch.randn(2, 4, 3)
    baseline = model(x)

    with AttentionScaleHook(
        attention_modules=[block.attn for block in model.blocks], beta=2.0
    ):
        scaled = model(x)
    assert not torch.equal(baseline, scaled)

    after_exit = model(x)
    assert torch.equal(baseline, after_exit)
    for block in model.blocks:
        assert len(block.attn._forward_hooks) == 0


def _tiny_falcon_model() -> FalconForCausalLM:
    model = FalconForCausalLM(_TINY_FALCON_RW_CONFIG).eval()
    model.requires_grad_(requires_grad=False)
    return model


def test_falcon_rw_style_attention_modules_dispatch() -> None:
    """Verify that `attention_branch_modules` resolves each Falcon layer's `self_attention` submodule in order."""
    model = _tiny_falcon_model()

    modules = attention_branch_modules(model)

    assert len(modules) == _TINY_FALCON_RW_CONFIG.num_hidden_layers
    assert modules == [layer.self_attention for layer in model.transformer.h]


def test_falcon_rw_style_beta_one_reproduces_unmodified_output() -> None:
    """On Falcon-RW-style models, `beta=1.0` reproduces unmodified logits bit-exactly."""
    model = _tiny_falcon_model()
    input_ids = torch.randint(0, _TINY_FALCON_RW_CONFIG.vocab_size, (1, 6))
    attention_mask = torch.ones(1, 6, dtype=torch.long)

    with torch.no_grad():
        baseline = model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits
        with BetaScale(model=model, beta=1.0):
            scaled = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits

    assert torch.equal(baseline, scaled)


def test_falcon_parallel_attn_variant_rejected() -> None:
    """Falcon's parallel-attention variant raises `NotImplementedError`."""
    config = FalconConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        alibi=True,
        new_decoder_architecture=False,
        parallel_attn=True,
        multi_query=False,
    )
    model = FalconForCausalLM(config).eval()

    with pytest.raises(NotImplementedError):
        attention_branch_modules(model)


def test_unsupported_model_type_rejected() -> None:
    """An unsupported `nn.Module` raises `TypeError`."""
    with pytest.raises(TypeError):
        attention_branch_modules(nn.Linear(2, 2))


def _tiny_bloom_model() -> BloomForCausalLM:
    model = BloomForCausalLM(_TINY_BLOOM_CONFIG).eval()
    model.requires_grad_(requires_grad=False)
    return model


def test_bloom_attention_modules_dispatch_targets_dense() -> None:
    """Verify that `attention_branch_modules` resolves `self_attention.dense` per layer for Bloom."""
    model = _tiny_bloom_model()

    modules = attention_branch_modules(model)

    assert len(modules) == _TINY_BLOOM_CONFIG.n_layer
    expected: list[nn.Module] = []
    for layer in model.transformer.h:
        assert isinstance(layer, BloomBlock)
        expected.append(layer.self_attention.dense)
    assert modules == expected


def test_bloom_beta_one_reproduces_unmodified_output() -> None:
    """On Bloom, `beta=1.0` reproduces unmodified logits bit-exactly."""
    model = _tiny_bloom_model()
    input_ids = torch.randint(0, _TINY_BLOOM_CONFIG.vocab_size, (1, 6))
    attention_mask = torch.ones(1, 6, dtype=torch.long)

    with torch.no_grad():
        baseline = model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits
        with BetaScale(model=model, beta=1.0):
            scaled = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits

    assert torch.equal(baseline, scaled)


def test_bloom_beta_scales_dense_output_before_residual_add() -> None:
    """
    A non-unit beta on a single-layer Bloom scales `self_attention.dense` by `beta`.

    With one layer, layer 0 receives identical raw embeddings in both runs, confirming the bare-tensor hook path scales `dense`'s output before Bloom's internal residual addition.
    """
    config = BloomConfig(
        vocab_size=32,
        hidden_size=16,
        n_layer=1,
        n_head=2,
        pretraining_tp=1,
        slow_but_exact=False,
    )
    model = BloomForCausalLM(config).eval()
    model.requires_grad_(requires_grad=False)
    input_ids = torch.randint(0, config.vocab_size, (1, 6))
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    beta = 2.0
    block0 = model.transformer.h[0]
    assert isinstance(block0, BloomBlock)
    dense = block0.self_attention.dense

    def capture_hook(
        storage: list[torch.Tensor],
    ) -> Callable[[nn.Module, object, torch.Tensor], None]:
        def hook(_module: nn.Module, _input_data: object, output: torch.Tensor) -> None:
            storage.append(output)

        return hook

    unscaled: list[torch.Tensor] = []
    handle = dense.register_forward_hook(capture_hook(unscaled))
    with torch.no_grad():
        baseline = model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits
    handle.remove()

    scaled_captured: list[torch.Tensor] = []
    with BetaScale(model=model, beta=beta):
        handle = dense.register_forward_hook(capture_hook(scaled_captured))
        try:
            with torch.no_grad():
                scaled = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits
        finally:
            handle.remove()

    assert not torch.equal(baseline, scaled)
    assert len(unscaled) == len(scaled_captured) == 1
    assert torch.allclose(scaled_captured[0], beta * unscaled[0], atol=1e-5)


def test_bloom_slow_but_exact_tensor_parallel_path_rejected() -> None:
    """The `pretraining_tp > 1` with `slow_but_exact` path raises `NotImplementedError`."""
    config = BloomConfig(
        vocab_size=32,
        hidden_size=16,
        n_layer=2,
        n_head=2,
        pretraining_tp=2,
        slow_but_exact=True,
    )
    model = BloomForCausalLM(config).eval()

    with pytest.raises(NotImplementedError):
        attention_branch_modules(model)


def test_mpt_attention_modules_and_beta_one() -> None:
    """MPT is hooked at `attn` and reproduces unmodified logits bit-exactly at `beta=1.0`."""
    model = MptForCausalLM(_TINY_MPT_CONFIG).eval()
    model.requires_grad_(requires_grad=False)
    modules = attention_branch_modules(model)
    assert modules == [block.attn for block in model.transformer.blocks]

    input_ids = torch.randint(0, _TINY_MPT_CONFIG.vocab_size, (1, 6))
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    with torch.no_grad():
        baseline = model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits
        with BetaScale(model=model, beta=1.0):
            scaled = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits
    assert torch.equal(baseline, scaled)


def test_qwen2_attention_modules_and_beta_one() -> None:
    """Qwen2 is hooked at `self_attn` and reproduces unmodified logits bit-exactly at `beta=1.0`."""
    model = Qwen2ForCausalLM(_TINY_QWEN2_CONFIG).eval()
    model.requires_grad_(requires_grad=False)
    modules = attention_branch_modules(model)
    assert modules == [layer.self_attn for layer in model.model.layers]

    input_ids = torch.randint(0, _TINY_QWEN2_CONFIG.vocab_size, (1, 6))
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    with torch.no_grad():
        baseline = model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits
        with BetaScale(model=model, beta=1.0):
            scaled = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits
    assert torch.equal(baseline, scaled)


def test_qwen3_attention_modules_and_beta_one() -> None:
    """Qwen3 is hooked at `self_attn` and reproduces unmodified logits bit-exactly at `beta=1.0`."""
    model = Qwen3ForCausalLM(_TINY_QWEN3_CONFIG).eval()
    model.requires_grad_(requires_grad=False)
    modules = attention_branch_modules(model)
    assert modules == [layer.self_attn for layer in model.model.layers]

    input_ids = torch.randint(0, _TINY_QWEN3_CONFIG.vocab_size, (1, 6))
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    with torch.no_grad():
        baseline = model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits
        with BetaScale(model=model, beta=1.0):
            scaled = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits
    assert torch.equal(baseline, scaled)


def test_smollm3_attention_modules_and_beta_one() -> None:
    """SmolLM3 is hooked at `self_attn` and reproduces unmodified logits bit-exactly at `beta=1.0`."""
    model = SmolLM3ForCausalLM(_TINY_SMOLLM3_CONFIG).eval()
    model.requires_grad_(requires_grad=False)
    modules = attention_branch_modules(model)
    assert modules == [layer.self_attn for layer in model.model.layers]

    input_ids = torch.randint(0, _TINY_SMOLLM3_CONFIG.vocab_size, (1, 6))
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    with torch.no_grad():
        baseline = model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits
        with BetaScale(model=model, beta=1.0):
            scaled = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits
    assert torch.equal(baseline, scaled)
