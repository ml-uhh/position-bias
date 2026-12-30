"""Tests for model architecture dispatch and forward hook behavior."""

from pathlib import Path
import signal
from typing import TYPE_CHECKING, cast

import numpy as np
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
    PreTrainedModel,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.models.bloom.modeling_bloom import BloomBlock
from transformers.models.falcon.modeling_falcon import FalconDecoderLayer
from transformers.models.mpt.modeling_mpt import MptBlock
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from transformers.models.smollm3.configuration_smollm3 import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import (
    SmolLM3DecoderLayer,
    SmolLM3ForCausalLM,
)

from src.empirical import intervention as empirical_intervention, main as empirical_main
from src.intervention.intervention import BetaScale
from src.intervention.shapley import shapley_lambdas_from_statistics
from src.models.architecture import (
    architecture_layers,
    attention_branch_modules,
    decoder_blocks,
    source_attention_wrappers,
)
from src.models.qwen2 import Qwen2AttentionWrapper
from src.models.wrap import wrap_attention_layers
from src.util.configs import EvalConfig, ForwardMeasurementConfig, HFModelConfig
from src.util.hooks import (
    AttentionScaleHook,
    BranchActivationCapture,
    TransportActivationCapture,
    extract_attention_tensor,
    row_normalize_with_identity,
)
from src.util.pydantic import save_config

if TYPE_CHECKING:
    from src.models.qwen3 import Qwen3AttentionWrapper
    from src.models.smollm3 import SmolLM3AttentionWrapper

ALL_ARCH_NAMES = ("bloom", "falcon", "mpt", "qwen2", "qwen3", "smollm3")
ROPE_ARCH_NAMES = ("qwen2", "qwen3", "smollm3")

EXPECTED_BRANCH_STATS = {
    "bloom": [
        [92.3315658569336, 0.0015186859527602792, -0.03432115167379379],
        [91.99366760253906, 0.0024552682880312204, -0.06658167392015457],
    ],
    "mpt": [
        [0.04212939739227295, 0.002735989633947611, 0.0013522207736968994],
        [0.05318368598818779, 0.0015809907345101237, 0.0019355672411620617],
    ],
    "qwen2": [
        [0.027317319065332413, 0.0015036301920190454, -0.001689839526079595],
        [0.025502603501081467, 0.0012713952455669641, 0.00040772289503365755],
    ],
}

EXPECTED_ALIBI_LAMBDAS = {
    "bloom": {
        "relative_norm": [
            [0.004039253573864698, 0.005139638669788837],
            [0.0029940016102045774, 0.002836525207385421],
        ],
        "norm_shapley": [
            [0.0018466978799551725, 0.002229332458227873],
            [0.0015871536452323198, 0.0011409190483391285],
        ],
    },
    "mpt": {
        "relative_norm": [
            [0.2030845433473587, 0.147059828042984],
            [0.14234739542007446, 0.11206046491861343],
        ],
        "norm_shapley": [
            [0.14937140047550201, 0.10591469705104828],
            [0.09992384165525436, 0.07095823436975479],
        ],
    },
    "qwen2": {
        "relative_norm": [
            [0.19002936780452728, 0.18252502381801605],
            [0.17697875201702118, 0.15418918430805206],
        ],
        "norm_shapley": [
            [0.10344725847244263, 0.12661591172218323],
            [0.09421411156654358, 0.10522354394197464],
        ],
    },
}

EXPECTED_ROPE_TRANSPORT = {
    "qwen2": {
        "tk_last": [
            [
                0.12682192027568817,
                0.44036272168159485,
                0.19804996252059937,
                0.0,
                0.23476538062095642,
                0.0,
            ],
            [
                0.07092124223709106,
                0.21815058588981628,
                0.2517378330230713,
                0.03458361700177193,
                0.2880484461784363,
                0.13655832409858704,
            ],
        ],
        "relative_norm": [
            [0.19002936780452728, 0.18252502381801605],
            [0.17697875201702118, 0.15418918430805206],
        ],
        "norm_shapley": [
            [0.10344725847244263, 0.12661591172218323],
            [0.09421411156654358, 0.10522354394197464],
        ],
        "mk_last": [
            [
                0.013119379989802837,
                0.04291519522666931,
                0.019789086654782295,
                0.0,
                0.023007022216916084,
                0.9011693000793457,
            ],
            [
                0.008979757316410542,
                0.022954577580094337,
                0.02970135025680065,
                0.004210974555462599,
                0.03412262722849846,
                0.9000307321548462,
            ],
        ],
        "input_profile": [
            0.024082185367638294,
            0.06326610353943574,
            0.04563175704622438,
            0.004062202620278113,
            0.0518410894799569,
            0.8111166619464666,
        ],
    },
    "qwen3": {
        "tk_last": [
            [
                0.36768874526023865,
                0.059859320521354675,
                0.0412360355257988,
                0.2569442093372345,
                0.0,
                0.2742716670036316,
            ],
            [
                0.09910372644662857,
                0.179005429148674,
                0.2925875782966614,
                0.1713743507862091,
                0.1019827276468277,
                0.15594622492790222,
            ],
        ],
        "relative_norm": [
            [0.15110918879508972, 0.21188481152057648],
            [0.15337927639484406, 0.21514254808425903],
        ],
        "norm_shapley": [
            [0.09840011596679688, 0.15654154121875763],
            [0.10002531856298447, 0.1686316430568695],
        ],
        "mk_last": [
            [
                0.03641133010387421,
                0.005987447686493397,
                0.004124647472053766,
                0.025700926780700684,
                0.0,
                0.9277756214141846,
            ],
            [
                0.016712024807929993,
                0.02921995334327221,
                0.047694943845272064,
                0.0282943956553936,
                0.016253218054771423,
                0.8618254661560059,
            ],
        ],
        "input_profile": [
            0.053148129736446864,
            0.034793778109302786,
            0.04813557902159139,
            0.048022590734668275,
            0.015472503882206265,
            0.8004274185157844,
        ],
    },
    "smollm3": {
        "tk_last": [
            [
                0.17650604248046875,
                0.2506822347640991,
                0.20324072241783142,
                0.17904700338840485,
                0.18707923591136932,
                0.0034447996877133846,
            ],
            [
                0.12048876285552979,
                0.1941458284854889,
                0.17927637696266174,
                0.14859627187252045,
                0.23771551251411438,
                0.11977725476026535,
            ],
        ],
        "relative_norm": [
            [0.1259397268295288, 0.20002207159996033],
            [0.15636689960956573, 0.21058784425258636],
        ],
        "norm_shapley": [
            [0.07834818214178085, 0.1426788866519928],
            [0.102345310151577, 0.16320617496967316],
        ],
        "mk_last": [
            [
                0.01806456595659256,
                0.02266823500394821,
                0.017614509910345078,
                0.016989560797810555,
                0.014657317660748959,
                0.9100058078765869,
            ],
            [
                0.01966450922191143,
                0.029472792521119118,
                0.027695339173078537,
                0.022826818749308586,
                0.03619338572025299,
                0.8641471266746521,
            ],
        ],
        "input_profile": [
            0.03833174630583713,
            0.04989365111748305,
            0.042322822364887984,
            0.03622926255781192,
            0.04652502873052977,
            0.7866974889234502,
        ],
    },
}


def _build_tiny_model(arch_name: str) -> PreTrainedModel:
    torch.manual_seed(17)
    model: PreTrainedModel
    match arch_name:
        case "bloom":
            model = BloomForCausalLM(
                BloomConfig(
                    vocab_size=32,
                    hidden_size=16,
                    n_layer=2,
                    n_head=2,
                    pretraining_tp=1,
                    slow_but_exact=False,
                ),
            )
        case "falcon":
            model = FalconForCausalLM(
                FalconConfig(
                    vocab_size=32,
                    hidden_size=16,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    alibi=True,
                    new_decoder_architecture=False,
                    parallel_attn=False,
                    multi_query=False,
                    attn_implementation="eager",
                ),
            )
        case "mpt":
            model = MptForCausalLM(
                MptConfig(
                    vocab_size=32,
                    d_model=16,
                    n_heads=2,
                    n_layers=2,
                    expansion_ratio=2,
                    max_seq_len=16,
                ),
            )
        case "qwen2":
            model = Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=8,
                    attn_implementation="eager",
                ),
            )
        case "qwen3":
            model = Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=8,
                    attn_implementation="eager",
                ),
            )
        case "smollm3":
            model = SmolLM3ForCausalLM(
                SmolLM3Config(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=8,
                    no_rope_layers=[0, 1],
                    pad_token_id=0,
                    attn_implementation="eager",
                ),
            )
        case _:
            raise ValueError(f"Unknown test architecture: {arch_name}")
    model = model.eval()
    model.requires_grad_(requires_grad=False)
    model.config.use_cache = False
    return model


def _sample_batches() -> list[dict[str, torch.Tensor]]:
    return [
        {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
            "attention_mask": torch.ones(1, 6, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[2, 3, 4, 5, 6, 7]]),
            "attention_mask": torch.ones(1, 6, dtype=torch.long),
        },
    ]


def _assert_no_hooks_registered(model: nn.Module) -> None:
    for submodule in model.modules():
        assert len(submodule._forward_hooks) == 0
        assert len(submodule._forward_pre_hooks) == 0


def _assert_expected_attention_modules(
    model: PreTrainedModel,
    attention_modules: list[nn.Module],
) -> None:
    match model:
        case BloomForCausalLM():
            assert all(isinstance(layer, BloomBlock) for layer in model.transformer.h)
            expected = [
                layer.self_attention.dense
                for layer in model.transformer.h
                if isinstance(layer, BloomBlock)
            ]
        case FalconForCausalLM():
            expected = [
                layer.self_attention
                for layer in model.transformer.h
                if isinstance(layer, FalconDecoderLayer)
            ]
        case MptForCausalLM():
            expected = [
                layer.attn
                for layer in model.transformer.blocks
                if isinstance(layer, MptBlock)
            ]
        case Qwen2ForCausalLM():
            expected = [
                layer.self_attn
                for layer in model.model.layers
                if isinstance(layer, Qwen2DecoderLayer)
            ]
        case Qwen3ForCausalLM():
            expected = [
                layer.self_attn
                for layer in model.model.layers
                if isinstance(layer, Qwen3DecoderLayer)
            ]
        case SmolLM3ForCausalLM():
            expected = [
                layer.self_attn
                for layer in model.model.layers
                if isinstance(layer, SmolLM3DecoderLayer)
            ]
        case _:
            raise AssertionError(f"Unexpected model type: {type(model)}")
    assert attention_modules == expected


@pytest.mark.parametrize("arch_name", ALL_ARCH_NAMES)
def test_architecture_dispatch_all_supported_models(arch_name: str) -> None:
    """Verify layer and attention-branch resolution across all six model families."""
    model = _build_tiny_model(arch_name)
    layers, attention_modules = architecture_layers(model)
    assert decoder_blocks(model) == layers
    assert attention_branch_modules(model) == attention_modules
    assert len(layers) == 2
    _assert_expected_attention_modules(model, attention_modules)


def test_architecture_dispatch_rejects_unsupported_variants() -> None:
    """Verify unsupported Falcon, Bloom, and generic modules raise explicit errors."""
    falcon_parallel = FalconForCausalLM(
        FalconConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            alibi=True,
            new_decoder_architecture=False,
            parallel_attn=True,
            multi_query=False,
        ),
    ).eval()
    with pytest.raises(NotImplementedError):
        architecture_layers(falcon_parallel)

    falcon_new_decoder = FalconForCausalLM(
        FalconConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            alibi=True,
            new_decoder_architecture=True,
            parallel_attn=False,
            multi_query=False,
        ),
    ).eval()
    with pytest.raises(NotImplementedError):
        architecture_layers(falcon_new_decoder)

    bloom_tp = BloomForCausalLM(
        BloomConfig(
            vocab_size=32,
            hidden_size=16,
            n_layer=2,
            n_head=2,
            pretraining_tp=2,
            slow_but_exact=True,
        ),
    ).eval()
    with pytest.raises(NotImplementedError):
        architecture_layers(bloom_tp)

    with pytest.raises(TypeError):
        architecture_layers(nn.Linear(4, 4))


@pytest.mark.slow
@pytest.mark.parametrize("arch_name", ALL_ARCH_NAMES)
def test_branch_statistics_and_alibi_forward_match_all_architectures(
    arch_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify branch inner products and ALiBi forward lambdas agree across all six backbones."""
    model = _build_tiny_model(arch_name)
    batches = _sample_batches()
    stats = empirical_intervention.capture_branch_statistics(
        model,
        input_ids=batches[0]["input_ids"],
        attention_mask=batches[0]["attention_mask"],
    )
    assert stats.shape == (2, 3)
    assert stats.dtype == torch.float64
    assert torch.isfinite(stats).all()
    assert torch.all(stats[:, :2] >= 0.0)
    _assert_no_hooks_registered(model)

    if arch_name in EXPECTED_BRANCH_STATS:
        expected_stats = torch.tensor(
            EXPECTED_BRANCH_STATS[arch_name], dtype=torch.float64
        )
        torch.testing.assert_close(stats, expected_stats, atol=1e-12, rtol=0.0)

    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / f"{arch_name}_alibi_run",
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
        forward_config=ForwardMeasurementConfig(mode="branch_only"),
    )
    eval_path = tmp_path / f"{arch_name}_eval.yaml"
    save_config(eval_path, eval_cfg)
    out_dir = eval_cfg.save_path / "forward"

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        monkeypatch.setattr(
            empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
        )
        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: [{k: v[0] for k, v in b.items()} for b in batches],
        )
        empirical_main.main(
            config_path=eval_path,
            checkpoint_every=0,
        )
    finally:
        assert signal.getsignal(signal.SIGINT) is orig_sigint
        assert signal.getsignal(signal.SIGTERM) is orig_sigterm

    _assert_no_hooks_registered(model)
    with np.load(out_dir / "forward_stats.npz", allow_pickle=False) as archive:
        lambdas_rel = archive["lambdas_relative_norm"]
        lambdas_shap = archive["lambdas_norm_shapley"]

    predicted_shap = shapley_lambdas_from_statistics(stats.numpy()[None, ...], 1.0)[0]
    assert np.allclose(lambdas_shap[0], predicted_shap, atol=1e-6)

    if arch_name in EXPECTED_ALIBI_LAMBDAS:
        expected = EXPECTED_ALIBI_LAMBDAS[arch_name]
        assert np.allclose(lambdas_rel, expected["relative_norm"], atol=1e-12)
        assert np.allclose(lambdas_shap, expected["norm_shapley"], atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("arch_name", ROPE_ARCH_NAMES)
def test_rope_forward_transport_capture_values_and_cleanup(
    arch_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RoPE forward transport capture produces exact arrays and clears wrapper state."""
    model = _build_tiny_model(arch_name)
    wrap_attention_layers(model)
    batches = _sample_batches()
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / f"{arch_name}_rope_run",
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
        forward_config=ForwardMeasurementConfig(
            mode="rope_transport", query_chunk_size=2
        ),
    )
    eval_path = tmp_path / f"{arch_name}_eval.yaml"
    save_config(eval_path, eval_cfg)
    out_dir = eval_cfg.save_path / "forward"

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        monkeypatch.setattr(
            empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
        )
        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: [{k: v[0] for k, v in b.items()} for b in batches],
        )
        empirical_main.main(
            config_path=eval_path,
            checkpoint_every=0,
        )
    finally:
        assert signal.getsignal(signal.SIGINT) is orig_sigint
        assert signal.getsignal(signal.SIGTERM) is orig_sigterm

    _assert_no_hooks_registered(model)
    for module in attention_branch_modules(model):
        wrapper = cast(
            "Qwen2AttentionWrapper | Qwen3AttentionWrapper | SmolLM3AttentionWrapper",
            module,
        )
        assert wrapper.last_source_attention_probs is None
        assert wrapper.last_source_value_states is None

    expected = EXPECTED_ROPE_TRANSPORT[arch_name]
    with np.load(out_dir / "forward_stats.npz") as archive:
        assert np.allclose(
            archive["mean_transport_kernel"][:, -1, :], expected["tk_last"], atol=1e-6
        )
        assert np.allclose(
            archive["lambdas_relative_norm"], expected["relative_norm"], atol=1e-12
        )
        assert np.allclose(
            archive["lambdas_norm_shapley"], expected["norm_shapley"], atol=1e-12
        )
        assert np.allclose(
            archive["mixed_kernel_norm_shapley"][:, -1, :],
            expected["mk_last"],
            atol=1e-6,
        )
        assert np.allclose(
            archive["input_profile_norm_shapley"],
            expected["input_profile"],
            atol=1e-12,
        )


@pytest.mark.parametrize("arch_name", ALL_ARCH_NAMES)
def test_beta_scale_forward_gradients_and_exception_cleanup(arch_name: str) -> None:
    """Verify BetaScale preserves identity outputs/gradients, scales beta != 1, and cleans up."""
    model = _build_tiny_model(arch_name)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, 6, dtype=torch.long)
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)

    base_embeds = embed(input_ids).detach().requires_grad_(requires_grad=True)
    base_logits = model(
        inputs_embeds=base_embeds,
        attention_mask=attention_mask,
        use_cache=False,
    ).logits
    base_grad = torch.autograd.grad(base_logits.sum(), base_embeds)[0]

    identity_embeds = embed(input_ids).detach().requires_grad_(requires_grad=True)
    with BetaScale(model=model, beta=1.0):
        identity_logits = model(
            inputs_embeds=identity_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
    identity_grad = torch.autograd.grad(identity_logits.sum(), identity_embeds)[0]
    _assert_no_hooks_registered(model)
    assert torch.equal(base_logits, identity_logits)
    assert torch.equal(base_grad, identity_grad)

    scaled_embeds = embed(input_ids).detach().requires_grad_(requires_grad=True)
    with BetaScale(model=model, beta=1.5):
        scaled_logits = model(
            inputs_embeds=scaled_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
    scaled_grad = torch.autograd.grad(scaled_logits.sum(), scaled_embeds)[0]
    _assert_no_hooks_registered(model)
    assert not torch.equal(base_logits, scaled_logits)
    assert not torch.equal(base_grad, scaled_grad)

    with pytest.raises(RuntimeError, match="boom"), BetaScale(model=model, beta=1.5):
        raise RuntimeError("boom")
    _assert_no_hooks_registered(model)


def test_hook_helpers_and_source_wrapper_guards() -> None:
    """Verify tensor extraction, row normalization, and wrapped-RoPE validation guards."""
    bare = torch.randn(2, 3, 4)
    aux = torch.ones(2, 3, 3)
    assert torch.equal(extract_attention_tensor(bare), bare)
    assert torch.equal(extract_attention_tensor((bare, aux)), bare)

    scores = torch.tensor([[[1.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 2.0]]])
    normalized = row_normalize_with_identity(scores)
    torch.testing.assert_close(
        normalized,
        torch.tensor([[[0.25, 0.75, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 0.5]]]),
    )

    bloom = _build_tiny_model("bloom")
    with pytest.raises(TypeError, match="wrapped source-projection"):
        source_attention_wrappers(bloom)

    unwrapped_qwen2 = _build_tiny_model("qwen2")
    with pytest.raises(TypeError, match="Qwen2AttentionWrapper"):
        source_attention_wrappers(unwrapped_qwen2)

    wrapped_qwen2 = _build_tiny_model("qwen2")
    wrap_attention_layers(wrapped_qwen2)
    blocks, wrappers = source_attention_wrappers(wrapped_qwen2)
    assert len(blocks) == len(wrappers) == 2
    assert all(isinstance(wrapper, Qwen2AttentionWrapper) for wrapper in wrappers)

    with pytest.raises(ValueError, match="positive"):
        TransportActivationCapture.from_model(wrapped_qwen2, query_chunk_size=0)


def test_capture_and_scale_context_managers() -> None:
    """Verify double-open guards, captured shapes, and idempotent cleanup."""
    bloom = _build_tiny_model("bloom")
    wrapped_qwen2 = _build_tiny_model("qwen2")
    wrap_attention_layers(wrapped_qwen2)
    _blocks, wrappers = source_attention_wrappers(wrapped_qwen2)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, 6, dtype=torch.long)

    branch_capture = BranchActivationCapture.from_model(bloom)
    with branch_capture:
        with pytest.raises(RuntimeError, match="already registered"):
            branch_capture.open()
        with torch.no_grad():
            bloom(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        assert len(branch_capture.layer_pairs()) == 2
        assert branch_capture.branch_inner_products().shape == (1, 2, 3)
    branch_capture.close()
    _assert_no_hooks_registered(bloom)

    transport_capture = TransportActivationCapture.from_model(
        wrapped_qwen2, query_chunk_size=2
    )
    with transport_capture:
        with pytest.raises(RuntimeError, match="already registered"):
            transport_capture.open()
        with torch.inference_mode():
            wrapped_qwen2(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            )
        assert transport_capture.transport_kernels().shape == (1, 2, 6, 6)
        assert len(transport_capture.layer_pairs()) == 2
    transport_capture.close()
    _assert_no_hooks_registered(wrapped_qwen2)
    for wrapper in wrappers:
        assert wrapper.capture_source_projection_state is False
        assert wrapper.last_source_attention_probs is None
        assert wrapper.last_source_value_states is None

    scale_hook = AttentionScaleHook.from_model(bloom, beta=1.0)
    with scale_hook, pytest.raises(RuntimeError, match="already registered"):
        scale_hook.open()
    scale_hook.close()
    _assert_no_hooks_registered(bloom)
