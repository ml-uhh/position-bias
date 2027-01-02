"""Unit tests for RoPE attention wrappers and source-projection state capture."""

from pathlib import Path
from typing import Any, cast

from accelerate import dispatch_model
import pytest
import torch
from transformers import DynamicCache, PreTrainedModel
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from transformers.models.smollm3.configuration_smollm3 import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM

from src.empirical.attribution import output_probability_attribution
from src.models.architecture import source_attention_wrappers
from src.models.wrap import wrap_attention_layers
from src.util.hooks import TransportActivationCapture

ROPE_ARCH_NAMES = ("qwen2", "qwen3", "smollm3")

EXPECTED_ROPE_WRAPPER_OUTPUTS: dict[str, dict[str, list[Any]]] = {
    "qwen2": {
        "logits": [
            [
                0.00986235961318016,
                -0.21987088024616241,
                0.03145361691713333,
                0.031141994521021843,
            ],
            [
                0.20689530670642853,
                0.13716119527816772,
                0.27625662088394165,
                -0.042171403765678406,
            ],
        ],
        "tk_last": [
            [
                [
                    0.3819885849952698,
                    0.0,
                    0.19455377757549286,
                    0.02932877279818058,
                    0.21535755693912506,
                    0.17877128720283508,
                ],
                [
                    0.007564537227153778,
                    0.006954126060009003,
                    0.16931921243667603,
                    0.6784922480583191,
                    0.1376698613166809,
                    0.0,
                ],
            ],
            [
                [
                    0.17692981660366058,
                    0.2154763638973236,
                    0.029225517064332962,
                    0.1932791918516159,
                    0.0,
                    0.38508909940719604,
                ],
                [
                    0.0,
                    0.25492170453071594,
                    0.3097684979438782,
                    0.09187491238117218,
                    0.0,
                    0.3434348702430725,
                ],
            ],
        ],
        "bip": [
            [
                [0.07421162724494934, 0.016002988442778587, -0.00011664512567222118],
                [0.09014181792736053, 0.011392821557819843, 0.0016584862023591995],
            ],
            [
                [0.07421162724494934, 0.017565621063113213, -0.0025385222397744656],
                [0.08722218871116638, 0.011210918426513672, 0.001028114347718656],
            ],
        ],
    },
    "qwen3": {
        "logits": [
            [
                -0.17275093495845795,
                0.1479473114013672,
                -0.00967312976717949,
                -0.048860229551792145,
            ],
            [
                -0.14893922209739685,
                -0.07147643715143204,
                -0.10639312118291855,
                -0.17048506438732147,
            ],
        ],
        "tk_last": [
            [
                [
                    0.0,
                    0.0,
                    0.29428887367248535,
                    0.004482745658606291,
                    0.08684065192937851,
                    0.6143877506256104,
                ],
                [
                    0.0961565226316452,
                    0.2752856910228729,
                    0.14847517013549805,
                    0.42857855558395386,
                    0.020401310175657272,
                    0.031102744862437248,
                ],
            ],
            [
                [
                    0.0,
                    0.2289903163909912,
                    0.0,
                    0.03450343385338783,
                    0.0,
                    0.7365062236785889,
                ],
                [
                    0.030371319502592087,
                    0.0,
                    0.4123673141002655,
                    0.17018626630306244,
                    0.008974906988441944,
                    0.37810018658638,
                ],
            ],
        ],
        "bip": [
            [
                [0.07498855143785477, 0.020992685109376907, -0.0002849747834261507],
                [0.09586355090141296, 0.012247500009834766, -0.002479188609868288],
            ],
            [
                [0.07498855143785477, 0.021154552698135376, -0.00278510432690382],
                [0.08960402011871338, 0.01052084844559431, -0.0017822765512391925],
            ],
        ],
    },
    "smollm3": {
        "logits": [
            [0.0, -0.02900354564189911, -0.21295152604579926, 0.03204289823770523],
            [0.0, 0.4655601680278778, -0.08038567751646042, -0.021665696054697037],
        ],
        "tk_last": [
            [
                [0.0, 0.0, 0.4744408428668976, 0.52555912733078, 0.0, 0.0],
                [
                    0.12134775519371033,
                    0.08617188036441803,
                    0.2157520353794098,
                    0.37801307439804077,
                    0.016943953931331635,
                    0.18177130818367004,
                ],
            ],
            [
                [0.0, 0.0, 0.5445125699043274, 0.455487459897995, 0.0, 0.0],
                [
                    0.12863940000534058,
                    0.012560736387968063,
                    0.39628735184669495,
                    0.4194798171520233,
                    0.0,
                    0.043032702058553696,
                ],
            ],
        ],
        "bip": [
            [
                [0.07498855143785477, 0.01639268547296524, -0.0002824158873409033],
                [0.09107939153909683, 0.008676160126924515, -0.002603943459689617],
            ],
            [
                [0.07498855143785477, 0.018469395115971565, -0.002122114645317197],
                [0.08832639455795288, 0.009010214358568192, -0.0029402112122625113],
            ],
        ],
    },
}


def _build_tiny_rope_model(
    arch_name: str,
    *,
    dtype: torch.dtype = torch.float32,
    attn_implementation: str = "eager",
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 8,
    seed: int = 29,
) -> torch.nn.Module:
    torch.manual_seed(seed)
    hidden_size = num_attention_heads * head_dim
    if arch_name == "qwen2":
        model: torch.nn.Module = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                hidden_size=hidden_size,
                intermediate_size=hidden_size * 2,
                num_hidden_layers=2,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                attn_implementation=attn_implementation,
            ),
        )
    elif arch_name == "qwen3":
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=hidden_size,
                intermediate_size=hidden_size * 2,
                num_hidden_layers=2,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                attn_implementation=attn_implementation,
            ),
        )
    elif arch_name == "smollm3":
        model = SmolLM3ForCausalLM(
            SmolLM3Config(
                vocab_size=32,
                hidden_size=hidden_size,
                intermediate_size=hidden_size * 2,
                num_hidden_layers=2,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                no_rope_layers=[0, 1],
                pad_token_id=0,
                attn_implementation=attn_implementation,
            ),
        )
    else:
        raise ValueError(f"Unsupported architecture name: {arch_name}.")
    return model.to(dtype=dtype).eval()


@pytest.mark.parametrize("arch_name", ROPE_ARCH_NAMES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_wrappers_match_unwrapped_logits_and_expected_transport_outputs(
    arch_name: str,
    dtype: torch.dtype,
) -> None:
    """Verify wrapped RoPE models match unwrapped logits and reference transport outputs."""
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]])
    attention_mask = torch.ones(2, 6, dtype=torch.long)

    model = _build_tiny_rope_model(arch_name, dtype=dtype)
    with torch.inference_mode():
        unwrapped_logits = cast("Any", model)(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits

    wrap_attention_layers(model)
    with (
        TransportActivationCapture.from_model(model, query_chunk_size=2) as capture,
        torch.inference_mode(),
    ):
        wrapped_logits = cast("Any", model)(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
        transport_kernels = capture.transport_kernels()
        branch_inner_products = capture.branch_inner_products()

    torch.testing.assert_close(wrapped_logits, unwrapped_logits, atol=1e-6, rtol=1e-6)

    if dtype is torch.float32:
        expected = EXPECTED_ROPE_WRAPPER_OUTPUTS[arch_name]
        torch.testing.assert_close(
            wrapped_logits[:, -1, :4],
            torch.tensor(expected["logits"], dtype=torch.float32),
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            transport_kernels[:, :, -1, :],
            torch.tensor(expected["tk_last"], dtype=torch.float32),
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            branch_inner_products,
            torch.tensor(expected["bip"], dtype=torch.float64),
            atol=1e-7,
            rtol=1e-7,
        )


@pytest.mark.parametrize("arch_name", ROPE_ARCH_NAMES)
def test_rope_wrappers_capture_and_clear_source_projection_state(
    arch_name: str,
) -> None:
    """Verify source-projection tensors are captured only when enabled and cleared cleanly."""
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]])
    attention_mask = torch.ones(2, 6, dtype=torch.long)

    model = _build_tiny_rope_model(arch_name, dtype=torch.bfloat16)
    wrap_attention_layers(model)
    _blocks, wrappers = source_attention_wrappers(model)

    with torch.inference_mode():
        cast("Any", model)(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
    for wrapper in wrappers:
        assert wrapper.capture_source_projection_state is False
        assert wrapper.last_source_attention_probs is None
        assert wrapper.last_source_value_states is None

    for wrapper in wrappers:
        wrapper.capture_source_projection_state = True
    with torch.inference_mode():
        cast("Any", model)(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        target = torch.randn(2, 6, 32, dtype=torch.float32)
        for wrapper in wrappers:
            probs = wrapper.last_source_attention_probs
            values = wrapper.last_source_value_states
            assert probs is not None
            assert values is not None
            assert probs.shape == (2, 4, 6, 6)
            assert values.shape == (2, 4, 6, 8)
            assert probs.dtype is torch.bfloat16
            assert values.dtype is torch.bfloat16
            torch.testing.assert_close(
                probs.float().sum(dim=-1),
                torch.ones(2, 4, 6, dtype=torch.float32),
                atol=1e-2,
                rtol=1e-2,
            )
            (scores_chunk1,) = wrapper.value_source_removal_scores(
                [(None, target)],
                query_chunk_size=1,
            )
            (scores_full,) = wrapper.value_source_removal_scores(
                [(None, target)],
                query_chunk_size=6,
            )
            torch.testing.assert_close(scores_chunk1, scores_full, atol=1e-6, rtol=1e-6)
            wrapper.clear_source_projection_state()
            assert wrapper.last_source_attention_probs is None
            assert wrapper.last_source_value_states is None


@pytest.mark.parametrize("arch_name", ROPE_ARCH_NAMES)
def test_rope_wrappers_allocate_zero_quadratic_buffers_at_large_sequence_length(
    arch_name: str,
) -> None:
    """Verify RoPE wrappers keep only attention module weights and transient capture references."""
    removed_attrs = (
        "qk_sum",
        "qk_sum_sq",
        "qk_count",
        "attention_probs",
        "attention_probs_sq",
        "attention_probs_count",
        "last_attention_probs",
    )
    model = _build_tiny_rope_model(
        arch_name,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=4,
    )
    unwrapped_state_keys = [
        set(layer.self_attn.state_dict().keys())
        for layer in cast("Any", model).model.layers
    ]

    wrap_attention_layers(model)
    _blocks, wrappers = source_attention_wrappers(model)

    for wrapper, expected_keys in zip(wrappers, unwrapped_state_keys, strict=True):
        assert set(wrapper.state_dict().keys()) == expected_keys
        for attr in removed_attrs:
            assert not hasattr(wrapper, attr)
        for value in wrapper.__dict__.values():
            if isinstance(value, torch.Tensor):
                assert max(value.shape, default=0) < 2048
        for buffer in wrapper.buffers():
            assert max(buffer.shape, default=0) < 2048

    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    with torch.inference_mode():
        cast("Any", model)(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
    for wrapper in wrappers:
        for attr in removed_attrs:
            assert not hasattr(wrapper, attr)
        assert wrapper.last_source_attention_probs is None
        assert wrapper.last_source_value_states is None


@pytest.mark.parametrize("arch_name", ROPE_ARCH_NAMES)
def test_rope_wrappers_sdpa_guard_and_kv_cache_forwarding(arch_name: str) -> None:
    """Verify SDPA capture raises a clear error and incremental KV-cache decoding matches unwrapped models."""
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    attention_mask = torch.ones(1, 5, dtype=torch.long)

    sdpa_model = _build_tiny_rope_model(arch_name, attn_implementation="sdpa")
    wrap_attention_layers(sdpa_model)
    _blocks, sdpa_wrappers = source_attention_wrappers(sdpa_model)
    with torch.inference_mode():
        sdpa_logits = cast("Any", sdpa_model)(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
    assert sdpa_logits.shape == (1, 5, 32)

    for wrapper in sdpa_wrappers:
        wrapper.capture_source_projection_state = True
    with (
        pytest.raises(
            RuntimeError, match="requires attention weights from eager attention"
        ),
        torch.inference_mode(),
    ):
        cast("Any", sdpa_model)(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
    for wrapper in sdpa_wrappers:
        wrapper.capture_source_projection_state = False
        wrapper.clear_source_projection_state()

    eager_model = _build_tiny_rope_model(arch_name, attn_implementation="eager")
    prefill_ids = input_ids[:, :4]
    decode_ids = input_ids[:, 4:]
    prefill_mask = attention_mask[:, :4]

    with torch.inference_mode():
        ref_cache = DynamicCache()
        cast("Any", eager_model)(
            input_ids=prefill_ids,
            attention_mask=prefill_mask,
            past_key_values=ref_cache,
            use_cache=True,
        )
        ref_decode_logits = cast("Any", eager_model)(
            input_ids=decode_ids,
            attention_mask=attention_mask,
            past_key_values=ref_cache,
            use_cache=True,
        ).logits

    wrap_attention_layers(eager_model)
    with torch.inference_mode():
        got_cache = DynamicCache()
        cast("Any", eager_model)(
            input_ids=prefill_ids,
            attention_mask=prefill_mask,
            past_key_values=got_cache,
            use_cache=True,
        )
        got_decode_logits = cast("Any", eager_model)(
            input_ids=decode_ids,
            attention_mask=attention_mask,
            past_key_values=got_cache,
            use_cache=True,
        ).logits

    torch.testing.assert_close(
        got_decode_logits, ref_decode_logits, atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize("arch_name", ROPE_ARCH_NAMES)
def test_rope_wrappers_preserve_frozen_params_and_are_idempotent(
    arch_name: str,
) -> None:
    """Verify in-place wrapping keeps parameters frozen and repeats idempotently."""
    model = _build_tiny_rope_model(arch_name, dtype=torch.bfloat16)
    model.requires_grad_(requires_grad=False)
    wrap_attention_layers(model)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    _blocks, first_wrappers = source_attention_wrappers(model)
    wrap_attention_layers(model)
    _blocks, second_wrappers = source_attention_wrappers(model)
    assert all(
        first is second
        for first, second in zip(first_wrappers, second_wrappers, strict=True)
    )
    assert all(not parameter.requires_grad for parameter in model.parameters())


@pytest.mark.parametrize("arch_name", ROPE_ARCH_NAMES)
def test_rope_wrappers_preserve_accelerate_disk_offload(
    arch_name: str,
    tmp_path: Path,
) -> None:
    """Verify wrapped RoPE models match un-offloaded outputs across disk-offloaded layers."""
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, 6, dtype=torch.long)

    reference = cast("PreTrainedModel", _build_tiny_rope_model(arch_name))
    reference.requires_grad_(requires_grad=False)
    wrap_attention_layers(reference)

    offloaded = _build_tiny_rope_model(arch_name)
    offloaded.requires_grad_(requires_grad=False)
    device_map: dict[str, str | int | torch.device] = {
        "model.embed_tokens": "cpu",
        "model.layers.0": "cpu",
        "model.layers.1": "disk",
        "model.norm": "cpu",
        "lm_head": "cpu",
    }
    dispatched = cast(
        "PreTrainedModel",
        dispatch_model(
            offloaded,
            device_map=device_map,
            offload_dir=tmp_path / arch_name,
        ),
    )
    wrap_attention_layers(dispatched)
    assert all(not parameter.requires_grad for parameter in dispatched.parameters())

    with (
        TransportActivationCapture.from_model(
            reference, query_chunk_size=2
        ) as ref_capture,
        torch.inference_mode(),
    ):
        ref_logits = reference(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
        ref_kernels = ref_capture.transport_kernels()

    with (
        TransportActivationCapture.from_model(
            dispatched, query_chunk_size=2
        ) as off_capture,
        torch.inference_mode(),
    ):
        off_logits = dispatched(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
        off_kernels = off_capture.transport_kernels()

    torch.testing.assert_close(off_logits, ref_logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(off_kernels, ref_kernels, atol=1e-6, rtol=1e-6)

    ref_attr, ref_prob = output_probability_attribution(
        reference,
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    off_attr, off_prob = output_probability_attribution(
        dispatched,
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    torch.testing.assert_close(off_prob, ref_prob, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(off_attr, ref_attr, atol=1e-6, rtol=1e-6)
    assert (
        cast("Any", dispatched).model.layers[1].self_attn.o_proj.weight.device.type
        == "meta"
    )
