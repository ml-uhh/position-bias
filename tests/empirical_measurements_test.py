"""Numerical tests for unified empirical forward, attribution, blank-out, and intervention measurements."""

from collections.abc import Callable, Iterator
import csv
import json
from pathlib import Path
import signal
from typing import TYPE_CHECKING, Any, TypedDict, cast, override

import numpy as np
import pytest
import torch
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
from transformers.models.smollm3.configuration_smollm3 import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM

from src.empirical import (
    attribution as empirical_attribution,
    blankout as empirical_blankout,
    forward as empirical_forward,
    intervention as empirical_intervention,
    main as empirical_main,
)
from src.intervention import beta_report
from src.metrics.metrics import compute_lambda_variants, normalized_wasserstein_1
from src.models.wrap import wrap_attention_layers
from src.rollout.attention import AttentionConfig
from src.rollout.content_prior import ScalarContentPriorConfig
from src.rollout.kernel import AlibiKernelConfig
from src.rollout.lambda_schedule import CustomLambdaScheduleConfig
from src.rollout.main import RolloutConfig
from src.util.configs import (
    AttributionMeasurementConfig,
    BlankoutMeasurementConfig,
    EvalConfig,
    ForwardMeasurementConfig,
    HFModelConfig,
    InterventionConfig,
    InterventionMeasurementConfig,
)
from src.util.execution import CachedPromptStream, GracefulStopContext
from src.util.hooks import BranchActivationCapture
from src.util.provenance import read_provenance_metadata
from src.util.pydantic import save_config

if TYPE_CHECKING:
    from types import FrameType


class _BetaExpected(TypedDict):
    score: list[float]
    logits_top4: list[float]


class _InterventionExpected(TypedDict):
    target_id: int
    betas: dict[str, _BetaExpected]


ALL_ARCH_NAMES = ("bloom", "falcon", "mpt", "qwen2", "qwen3", "smollm3")
ROPE_ARCH_NAMES = ("qwen2", "qwen3", "smollm3")

EXPECTED_BRANCH_STATS: dict[str, list[list[float]]] = {
    "bloom": [
        [92.7851333618164, 0.0030726250261068344, -0.00837426446378231],
        [92.85447692871094, 0.002100913552567363, -0.03782683610916138],
    ],
    "falcon": [
        [0.029340295121073723, 0.001931584789417684, 0.0008221587049774826],
        [0.04100102186203003, 0.0016234840732067823, 4.358551814220846e-05],
    ],
    "mpt": [
        [0.029340295121073723, 0.0014646172057837248, 1.3940720236860216e-05],
        [0.03880099207162857, 0.001984572736546397, -0.0006177088944241405],
    ],
    "qwen2": [
        [0.0477868989109993, 0.001363338902592659, -0.0005225256900303066],
        [0.048251986503601074, 0.0019337458070367575, 0.0019708997569978237],
    ],
    "qwen3": [
        [0.042421117424964905, 0.001793716219253838, -0.0007657918613404036],
        [0.04280410706996918, 0.0020699731539934874, 0.000987165723927319],
    ],
    "smollm3": [
        [0.042421117424964905, 0.001611335203051567, -0.0011759671615436673],
        [0.04177168384194374, 0.002058343030512333, 0.0006037604180164635],
    ],
}

EXPECTED_LAMBDAS: dict[str, dict[str, list[float]]] = {
    "bloom": {
        "rel": [0.005721679888665676, 0.00473414734005928],
        "ns": [0.0028406379278749228, 0.002181148389354348],
    },
    "falcon": {
        "rel": [0.20418986678123474, 0.16596323251724243],
        "ns": [0.14906150102615356, 0.10759631544351578],
    },
    "mpt": {
        "rel": [0.18262189626693726, 0.18444447219371796],
        "ns": [0.12122637778520584, 0.11676105111837387],
    },
    "qwen2": {
        "rel": [0.14449991285800934, 0.16679850220680237],
        "ns": [0.08583050221204758, 0.12242312729358673],
    },
    "qwen3": {
        "rel": [0.170557901263237, 0.18026557564735413],
        "ns": [0.1040363684296608, 0.12716946005821228],
    },
    "smollm3": {
        "rel": [0.163106769323349, 0.18165737390518188],
        "ns": [0.09388710558414459, 0.12536077201366425],
    },
}

EXPECTED_ROPE_TRANSPORT_LAST_ROW: dict[str, list[list[float]]] = {
    "qwen2": [
        [0.3419916033744812, 0.0, 0.0, 0.2743064761161804, 0.0, 0.3837019205093384],
        [
            0.24046769738197327,
            0.25609540939331055,
            0.0,
            0.1684633493423462,
            0.0,
            0.3349735736846924,
        ],
    ],
    "qwen3": [
        [
            0.2309878021478653,
            0.09435531497001648,
            0.17158038914203644,
            0.5030764937400818,
            0.0,
            0.0,
        ],
        [
            0.4895409941673279,
            0.2862151861190796,
            0.015040780417621136,
            0.20790943503379822,
            0.0012936062412336469,
            0.0,
        ],
    ],
    "smollm3": [
        [
            0.3616698384284973,
            0.28522929549217224,
            0.29600754380226135,
            0.0,
            0.057093337178230286,
            0.0,
        ],
        [
            0.3489024341106415,
            0.194937065243721,
            0.1536746472120285,
            0.05823061615228653,
            0.24425524473190308,
            0.0,
        ],
    ],
}

EXPECTED_ATTRIBUTION = {
    "bloom": {
        "full_attr": [
            3.2649018976371735e-05,
            3.778809332288802e-05,
            6.300369568634778e-05,
            6.506108184112236e-05,
            3.804229709203355e-05,
            0.029746918007731438,
        ],
        "full_prob": 0.04088689014315605,
        "pad_attr": [
            0.0,
            0.0,
            4.8794059694046155e-05,
            5.992622027406469e-05,
            7.859491597628221e-05,
            0.04079088196158409,
        ],
        "pad_prob": 0.03865940123796463,
    },
    "qwen2": {
        "full_attr": [
            0.0069189961068332195,
            0.011005743406713009,
            0.010360288433730602,
            0.007188921328634024,
            0.009665915742516518,
            0.11667023599147797,
        ],
        "full_prob": 0.03843157738447189,
        "pad_attr": [
            0.0,
            0.0,
            0.0071091861464083195,
            0.010713420808315277,
            0.0091817956417799,
            0.09325216710567474,
        ],
        "pad_prob": 0.0380883514881134,
    },
}

EXPECTED_BLANKOUT = {
    "bloom": {
        "scores": [
            1.5795230865478516e-06,
            3.5762786865234375e-07,
            8.642673492431641e-07,
            8.046627044677734e-07,
            1.6689300537109375e-06,
            0.26392069458961487,
        ],
        "target_id": 6,
        "z0": 0.2939673960208893,
        "grad": [
            3.2649018976371735e-05,
            3.778809332288802e-05,
            6.300369568634778e-05,
            6.506108184112236e-05,
            3.804229709203355e-05,
            0.029746918007731438,
        ],
    },
    "qwen2": {
        "scores": [
            0.002969026565551758,
            0.0004062056541442871,
            0.004496186971664429,
            0.00356370210647583,
            0.003938794136047363,
            0.19923444092273712,
        ],
        "target_id": 8,
        "z0": 0.20399239659309387,
        "grad": [
            0.0069189961068332195,
            0.011005743406713009,
            0.010360288433730602,
            0.007188921328634024,
            0.009665915742516518,
            0.11667023599147797,
        ],
    },
}

EXPECTED_INTERVENTION: dict[str, _InterventionExpected] = {
    "bloom": {
        "target_id": 6,
        "betas": {
            "0.8": {
                "score": [
                    2.6121408154722303e-05,
                    3.0207760573830456e-05,
                    5.033006164012477e-05,
                    5.19866771355737e-05,
                    3.0385335776372813e-05,
                    0.029735976830124855,
                ],
                "logits_top4": [
                    0.16120505332946777,
                    0.057780921459198,
                    -0.0027213655412197113,
                    -0.05720299482345581,
                ],
            },
            "1.0": {
                "score": [
                    3.2649018976371735e-05,
                    3.778809332288802e-05,
                    6.300369568634778e-05,
                    6.506108184112236e-05,
                    3.804229709203355e-05,
                    0.029746918007731438,
                ],
                "logits_top4": [
                    0.16113802790641785,
                    0.057854507118463516,
                    -0.0026801805943250656,
                    -0.05720344930887222,
                ],
            },
            "1.2": {
                "score": [
                    3.917478898074478e-05,
                    4.5379136281553656e-05,
                    7.571298920083791e-05,
                    7.816592551534995e-05,
                    4.572310717776418e-05,
                    0.029757896438241005,
                ],
                "logits_top4": [
                    0.1610713005065918,
                    0.05792770907282829,
                    -0.002638973295688629,
                    -0.05720400810241699,
                ],
            },
        },
    },
    "qwen2": {
        "target_id": 8,
        "betas": {
            "0.8": {
                "score": [
                    0.005450070835649967,
                    0.008777950890362263,
                    0.008220127783715725,
                    0.0057465010322630405,
                    0.007722965907305479,
                    0.11566003412008286,
                ],
                "logits_top4": [
                    -0.0022787898778915405,
                    0.07475123554468155,
                    -0.07593736052513123,
                    -0.05381044000387192,
                ],
            },
            "1.0": {
                "score": [
                    0.0069189961068332195,
                    0.011005743406713009,
                    0.010360288433730602,
                    0.007188921328634024,
                    0.009665915742516518,
                    0.11667023599147797,
                ],
                "logits_top4": [
                    -0.0022580884397029877,
                    0.07437026500701904,
                    -0.07830677926540375,
                    -0.055187832564115524,
                ],
            },
            "1.2": {
                "score": [
                    0.00844977330416441,
                    0.013258843682706356,
                    0.012530784122645855,
                    0.0086313271895051,
                    0.011609560810029507,
                    0.11763111501932144,
                ],
                "logits_top4": [
                    -0.002361088991165161,
                    0.07395853102207184,
                    -0.08045119792222977,
                    -0.05646032094955444,
                ],
            },
        },
    },
}


def _build_tiny_model(arch_name: str) -> PreTrainedModel:
    torch.manual_seed(29)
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


def _unbatched(items: list[dict[str, torch.Tensor]]) -> list[dict[str, torch.Tensor]]:
    return [{key: value[0] for key, value in item.items()} for item in items]


def _make_prompt_stream(
    eval_cfg: EvalConfig,
    batches: list[dict[str, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    skip_batches: int,
) -> CachedPromptStream:
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _cfg, **_kw: [],
    )
    stream = CachedPromptStream(
        eval_config=eval_cfg,
        tokenizer=cast("Any", None),
        cache_path=eval_cfg.save_path / "tokenized_inputs.pt",
        skip_batches=skip_batches,
    )
    stream._cached_batches = [
        {key: value.clone() for key, value in batch.items()} for batch in batches
    ]
    return stream


@pytest.mark.parametrize("arch_name", ALL_ARCH_NAMES)
def test_forward_branch_stats_and_lambdas(
    arch_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sufficient branch inner products and mixing schedules across all six backbones."""
    model = _build_tiny_model(arch_name)
    batches = _sample_batches()
    stats = empirical_intervention.capture_branch_statistics(
        model,
        input_ids=batches[0]["input_ids"],
        attention_mask=batches[0]["attention_mask"],
    )
    torch.testing.assert_close(
        stats,
        torch.tensor(EXPECTED_BRANCH_STATS[arch_name], dtype=torch.float64),
        atol=1e-12,
        rtol=0.0,
    )

    with BranchActivationCapture.from_model(model) as capture, torch.inference_mode():
        model(
            input_ids=batches[0]["input_ids"],
            attention_mask=batches[0]["attention_mask"],
            use_cache=False,
        )
        rel_values: list[float] = []
        ns_values: list[float] = []
        for residual, attention_output in capture.layer_pairs():
            rel_val, ns_val = compute_lambda_variants(residual, attention_output)
            rel_values.append(float(rel_val.item()))
            ns_values.append(float(ns_val.item()))
    assert np.allclose(
        rel_values, EXPECTED_LAMBDAS[arch_name]["rel"], atol=1e-12, rtol=0.0
    )
    assert np.allclose(
        ns_values, EXPECTED_LAMBDAS[arch_name]["ns"], atol=1e-12, rtol=0.0
    )

    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / arch_name,
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
        forward_config=ForwardMeasurementConfig(mode="branch_only"),
    )
    stream = _make_prompt_stream(eval_cfg, batches, monkeypatch, skip_batches=0)
    assert eval_cfg.forward_config is not None
    with GracefulStopContext() as stop_context, stream:
        assert empirical_forward.run_forward_measurement(
            model=model,
            eval_config=eval_cfg,
            forward_config=eval_cfg.forward_config,
            prompt_stream=stream,
            output_dir=eval_cfg.save_path / "forward",
            seed=42,
            checkpoint_every=0,
            no_resume=True,
            stop_context=stop_context,
        )

    with np.load(eval_cfg.save_path / "forward" / "forward_stats.npz") as archive:
        assert np.allclose(
            archive["lambdas_relative_norm"][0],
            EXPECTED_LAMBDAS[arch_name]["rel"],
            atol=1e-12,
        )
        assert np.allclose(
            archive["lambdas_norm_shapley"][0],
            EXPECTED_LAMBDAS[arch_name]["ns"],
            atol=1e-12,
        )
        assert np.allclose(
            archive["branch_inner_products"][0],
            EXPECTED_BRANCH_STATS[arch_name],
            atol=1e-12,
        )


@pytest.mark.parametrize("arch_name", ROPE_ARCH_NAMES)
def test_rope_forward_transport_and_kernel_only(
    arch_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RoPE transport kernels and kernel-only outputs across all three RoPE families."""
    model = _build_tiny_model(arch_name)
    wrap_attention_layers(model)
    batches = _sample_batches()
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / arch_name,
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
    )
    full_cfg = ForwardMeasurementConfig(mode="rope_transport", query_chunk_size=2)
    kernel_cfg = ForwardMeasurementConfig(mode="rope_kernel_only", query_chunk_size=2)
    stream = _make_prompt_stream(eval_cfg, batches, monkeypatch, skip_batches=0)
    with GracefulStopContext() as stop_context, stream:
        assert empirical_forward.run_forward_measurement(
            model=model,
            eval_config=eval_cfg,
            forward_config=full_cfg,
            prompt_stream=stream,
            output_dir=tmp_path / f"{arch_name}_full",
            seed=42,
            checkpoint_every=0,
            no_resume=True,
            stop_context=stop_context,
        )
        assert empirical_forward.run_forward_measurement(
            model=model,
            eval_config=eval_cfg,
            forward_config=kernel_cfg,
            prompt_stream=stream,
            output_dir=tmp_path / f"{arch_name}_kernel",
            seed=42,
            checkpoint_every=0,
            no_resume=True,
            stop_context=stop_context,
        )
        assert empirical_forward.run_forward_measurement(
            model=model,
            eval_config=eval_cfg,
            forward_config=ForwardMeasurementConfig(
                mode="rope_kernel_only", num_batches=1, query_chunk_size=2
            ),
            prompt_stream=stream,
            output_dir=tmp_path / f"{arch_name}_one",
            seed=42,
            checkpoint_every=0,
            no_resume=True,
            stop_context=stop_context,
        )

    with (
        np.load(tmp_path / f"{arch_name}_full" / "forward_stats.npz") as full_npz,
        np.load(tmp_path / f"{arch_name}_kernel" / "forward_stats.npz") as kernel_npz,
        np.load(tmp_path / f"{arch_name}_one" / "forward_stats.npz") as one_npz,
    ):
        assert np.allclose(
            full_npz["lambdas_relative_norm"][0],
            EXPECTED_LAMBDAS[arch_name]["rel"],
            atol=1e-12,
        )
        assert np.allclose(
            full_npz["lambdas_norm_shapley"][0],
            EXPECTED_LAMBDAS[arch_name]["ns"],
            atol=1e-12,
        )
        assert np.allclose(
            full_npz["branch_inner_products"][0],
            EXPECTED_BRANCH_STATS[arch_name],
            atol=1e-12,
        )
        assert np.allclose(
            full_npz["mean_transport_kernel"],
            kernel_npz["mean_transport_kernel"],
            atol=1e-6,
        )
        assert np.allclose(
            full_npz["mean_transport_kernel"].sum(axis=-1), 1.0, atol=1e-6
        )
        assert bool(kernel_npz["kernel_only"]) is True
        assert bool(full_npz["kernel_only"]) is False
        assert np.allclose(
            full_npz["input_profile_norm_shapley"].sum(), 1.0, atol=1e-12
        )
        assert np.allclose(
            one_npz["mean_transport_kernel"][:, -1, :],
            EXPECTED_ROPE_TRANSPORT_LAST_ROW[arch_name],
            atol=1e-6,
        )


@pytest.mark.parametrize("arch_name", ["bloom", "qwen2"])
def test_output_attribution_values_and_corpus_mean(
    arch_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full, left-padded, and corpus-mean probability attribution outputs."""
    model = _build_tiny_model(arch_name)
    batches = _sample_batches()
    padded_ids = torch.tensor([[0, 0, 1, 2, 3, 4]])
    padded_mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)

    full_attr, full_prob = empirical_attribution.output_probability_attribution(
        model,
        input_ids=batches[0]["input_ids"],
        attention_mask=batches[0]["attention_mask"],
    )
    pad_attr, pad_prob = empirical_attribution.output_probability_attribution(
        model,
        input_ids=padded_ids,
        attention_mask=padded_mask,
    )
    expected = EXPECTED_ATTRIBUTION[arch_name]
    assert np.allclose(full_attr[0].numpy(), expected["full_attr"], atol=1e-7, rtol=0.0)
    assert float(full_prob.item()) == pytest.approx(expected["full_prob"], abs=1e-7)
    assert np.allclose(pad_attr[0].numpy(), expected["pad_attr"], atol=1e-7, rtol=0.0)
    assert float(pad_prob.item()) == pytest.approx(expected["pad_prob"], abs=1e-7)

    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / arch_name,
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
    )
    second_attr, _ = empirical_attribution.output_probability_attribution(
        model,
        input_ids=batches[1]["input_ids"],
        attention_mask=batches[1]["attention_mask"],
    )
    expected_mean = 0.5 * (
        full_attr[0].double().numpy() + second_attr[0].double().numpy()
    )
    stream = _make_prompt_stream(eval_cfg, batches, monkeypatch, skip_batches=0)
    with GracefulStopContext() as stop_context, stream:
        assert empirical_attribution.run_attribution_measurement(
            model=model,
            eval_config=eval_cfg,
            attribution_config=AttributionMeasurementConfig(),
            prompt_stream=stream,
            output_dir=eval_cfg.save_path / "attribution",
            seed=42,
            checkpoint_every=1,
            no_resume=True,
            stop_context=stop_context,
        )
    saved_mean = np.load(
        eval_cfg.save_path / "attribution" / "output_prob_input_grad_l2_mean.npy"
    )
    assert np.allclose(saved_mean, expected_mean, atol=1e-7, rtol=0.0)


@pytest.mark.parametrize("arch_name", ["bloom", "qwen2"])
def test_blankout_and_matched_gradient_values(
    arch_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify blank-out scores, fixed-target gradients, and saved W1 metrics."""
    model = _build_tiny_model(arch_name)
    batches = _sample_batches()
    expected = EXPECTED_BLANKOUT[arch_name]

    scores_b1, target_b1, z0_b1 = empirical_blankout.blankout_profile(
        model,
        input_ids=batches[0]["input_ids"],
        attention_mask=batches[0]["attention_mask"],
        position_batch_size=1,
    )
    scores_b3, target_b3, z0_b3 = empirical_blankout.blankout_profile(
        model,
        input_ids=batches[0]["input_ids"],
        attention_mask=batches[0]["attention_mask"],
        position_batch_size=3,
    )
    grad = empirical_blankout.probability_gradient(
        model,
        input_ids=batches[0]["input_ids"],
        attention_mask=batches[0]["attention_mask"],
        target=target_b3,
    )
    assert target_b1 == target_b3 == expected["target_id"]
    assert z0_b1 == pytest.approx(expected["z0"], abs=1e-6)
    assert z0_b3 == pytest.approx(expected["z0"], abs=1e-6)
    assert np.allclose(scores_b1.numpy(), scores_b3.numpy(), atol=1e-6)
    assert np.allclose(scores_b3.numpy(), expected["scores"], atol=1e-6)
    assert np.allclose(grad.numpy(), expected["grad"], atol=1e-7)

    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / arch_name,
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
    )
    stream = _make_prompt_stream(eval_cfg, batches, monkeypatch, skip_batches=0)
    out_dir = eval_cfg.save_path / "blankout"
    with GracefulStopContext() as stop_context, stream:
        assert empirical_blankout.run_blankout_measurement(
            model=model,
            eval_config=eval_cfg,
            blankout_config=BlankoutMeasurementConfig(
                num_samples=2, position_batch_size=3
            ),
            prompt_stream=stream,
            output_dir=out_dir,
            seed=42,
            checkpoint_every=1,
            no_resume=True,
            stop_context=stop_context,
        )
    with np.load(out_dir / "blankout_profiles.npz") as archive:
        assert np.allclose(archive["blankout_raw"][0], expected["scores"], atol=1e-6)
        assert np.allclose(
            archive["probability_gradient_raw"][0], expected["grad"], atol=1e-7
        )
        assert int(archive["target_ids"][0]) == expected["target_id"]
        b_norm = archive["blankout"]
        g_norm = archive["matched_probability_gradient"]
    with (out_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream_csv:
        rows = {row["profile"]: row for row in csv.DictReader(stream_csv)}
    assert float(
        rows["matched_probability_gradient"]["w1_to_blankout"]
    ) == pytest.approx(
        normalized_wasserstein_1(b_norm, g_norm),
        abs=1e-12,
    )
    metadata = read_provenance_metadata(out_dir / "run_meta.json")
    assert metadata.completed is True
    assert metadata.stage == "blankout"


@pytest.mark.parametrize("arch_name", ["bloom", "qwen2"])
def test_intervention_manifest_branch_stats_and_beta_gradients(
    arch_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify manifest targets, branch statistics, beta gradients, and report generation."""
    model = _build_tiny_model(arch_name)
    batches = _sample_batches()
    expected = EXPECTED_INTERVENTION[arch_name]

    for beta_str, beta_expected in expected["betas"].items():
        score, logits = empirical_intervention.process_beta_prompt(
            model,
            beta=float(beta_str),
            input_ids=batches[0]["input_ids"],
            attention_mask=batches[0]["attention_mask"],
            target_id=expected["target_id"],
        )
        assert np.allclose(score.numpy(), beta_expected["score"], atol=1e-7)
        assert np.allclose(logits[:4].numpy(), beta_expected["logits_top4"], atol=1e-6)

    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / arch_name,
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
    )
    rollout_cfg = RolloutConfig(
        sequence_length=6,
        num_layers=2,
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[0.0]], base_scores=[[0.0]]
            ),
        ),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    rollout_path = tmp_path / "rollout.yaml"
    save_config(rollout_path, rollout_cfg)

    intv_dir = eval_cfg.save_path / "intervention"
    stream = _make_prompt_stream(eval_cfg, batches, monkeypatch, skip_batches=0)
    with GracefulStopContext() as stop_context, stream:
        assert empirical_intervention.run_intervention_measurement(
            model=model,
            eval_config=eval_cfg,
            intervention_config=InterventionMeasurementConfig(
                num_prompts=2, betas=(0.8, 1.0, 1.2)
            ),
            prompt_stream=stream,
            output_dir=intv_dir,
            seed=42,
            checkpoint_every=1,
            no_resume=True,
            forward_enabled_in_run=True,
            stop_context=stop_context,
        )

    with np.load(intv_dir / "prompt_manifest.npz", allow_pickle=False) as manifest_npz:
        assert int(manifest_npz["target_ids"][0]) == expected["target_id"]
    with np.load(
        intv_dir / "baseline_branch_stats.npz", allow_pickle=False
    ) as branch_npz:
        assert np.allclose(
            branch_npz["statistics"][0],
            EXPECTED_BRANCH_STATS[arch_name],
            atol=1e-12,
            rtol=0.0,
        )
    for beta_str, beta_expected in expected["betas"].items():
        with np.load(
            intv_dir / f"beta_{beta_str}" / "beta_outputs.npz", allow_pickle=False
        ) as beta_npz:
            assert np.allclose(
                beta_npz["raw_gradient_profiles"][0], beta_expected["score"], atol=1e-7
            )
            assert np.allclose(
                beta_npz["final_logits"][0, :4], beta_expected["logits_top4"], atol=1e-6
            )

    icfg_path = tmp_path / "intervention.yaml"
    save_config(
        icfg_path,
        InterventionConfig(
            bootstrap_samples=20,
            seed=42,
        ),
    )
    beta_report.main(
        root=intv_dir,
        intervention_config=icfg_path,
        baseline_rollout_config=rollout_path,
    )
    report = json.loads(
        (intv_dir / "beta_results_metrics.json").read_text(encoding="utf-8")
    )
    assert set(report["w1"]) == {"0.8", "1.0", "1.2"}
    assert set(report["stability"]) == {"0.8", "1.2"}
    assert cast("Callable[[float], float]", lambda v: v)(report["w1"]["1.0"]) >= 0.0


def test_single_load_multitask_skip_and_rope_prerequisite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify one model load covers all tasks, completed runs skip loading, and RoPE checks forward stats."""
    bloom = _build_tiny_model("bloom")
    batches = _sample_batches()
    load_calls = 0
    dataset_calls = 0

    def fake_load_model(
        _cfg: EvalConfig, **_kw: object
    ) -> tuple[PreTrainedModel, object]:
        nonlocal load_calls
        load_calls += 1
        return bloom, object()

    def fake_dataset(_cfg: EvalConfig, **_kw: object) -> list[dict[str, torch.Tensor]]:
        nonlocal dataset_calls
        dataset_calls += 1
        return _unbatched(batches)

    monkeypatch.setattr(empirical_main, "load_causal_lm", fake_load_model)
    monkeypatch.setattr("src.util.execution.load_wrapped_dataset", fake_dataset)

    cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / "single_load",
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        forward_config=ForwardMeasurementConfig(mode="branch_only"),
        attribution_config=AttributionMeasurementConfig(),
        blankout_config=BlankoutMeasurementConfig(num_samples=2, position_batch_size=3),
        intervention_config=InterventionMeasurementConfig(
            num_prompts=2, betas=(0.8, 1.0, 1.2)
        ),
    )
    assert empirical_main.run_empirical(
        cfg, seed=42, checkpoint_every=1, no_resume=False
    )
    assert load_calls == 1
    assert dataset_calls == 1
    assert (cfg.save_path / "forward" / "forward_stats.npz").exists()
    assert (
        cfg.save_path / "attribution" / "output_prob_input_grad_l2_mean.npy"
    ).exists()
    assert (cfg.save_path / "blankout" / "blankout_profiles.npz").exists()
    assert (cfg.save_path / "intervention" / "beta_1.2" / "beta_outputs.npz").exists()

    assert empirical_main.run_empirical(
        cfg, seed=42, checkpoint_every=1, no_resume=False
    )
    assert load_calls == 1

    qwen2 = _build_tiny_model("qwen2")
    monkeypatch.setattr(
        empirical_main, "load_causal_lm", lambda _cfg, **_kw: (qwen2, object())
    )
    rope_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / "rope_missing_forward",
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
        intervention_config=InterventionMeasurementConfig(
            num_prompts=2, betas=(0.8, 1.0, 1.2)
        ),
    )
    with pytest.raises(FileNotFoundError, match=r"forward_stats\.npz"):
        empirical_main.run_empirical(
            rope_cfg, seed=42, checkpoint_every=1, no_resume=False
        )


def test_graceful_stop_restores_handlers_and_resumes_all_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GracefulStopContext restores handlers and SIGINT checkpoints resume with parity."""
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    with GracefulStopContext() as ctx:
        assert not ctx.stop_requested
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        assert not isinstance(handler, int)
        cast("Callable[[int, FrameType | None], object]", handler)(signal.SIGINT, None)
        assert ctx.stop_requested
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm

    model = _build_tiny_model("bloom")
    batches = _sample_batches()

    def _interrupt_after_first(items: list[dict[str, torch.Tensor]]) -> object:
        class _InterruptDataset(
            torch.utils.data.IterableDataset[dict[str, torch.Tensor]]
        ):
            @override
            def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
                for idx, item in enumerate(items, start=1):
                    if idx == 1:
                        active = signal.getsignal(signal.SIGINT)
                        assert callable(active)
                        assert not isinstance(active, int)
                        cast("Callable[[int, FrameType | None], object]", active)(
                            signal.SIGINT, None
                        )
                    yield item

        return _InterruptDataset()

    monkeypatch.setattr(
        empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
    )
    cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / "resume_intv",
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        intervention_config=InterventionMeasurementConfig(
            num_prompts=2, betas=(0.8, 1.0, 1.2)
        ),
    )
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _c, **_kw: _interrupt_after_first(_unbatched(batches)),
    )
    assert not empirical_main.run_empirical(
        cfg, seed=42, checkpoint_every=1, no_resume=False
    )
    assert (cfg.save_path / "intervention" / "baseline_checkpoint.pt").exists()
    assert signal.getsignal(signal.SIGINT) is orig_sigint

    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _c, **_kw: _unbatched(batches),
    )
    assert empirical_main.run_empirical(
        cfg, seed=42, checkpoint_every=1, no_resume=False
    )
    assert not (cfg.save_path / "intervention" / "baseline_checkpoint.pt").exists()
    with np.load(
        cfg.save_path / "intervention" / "baseline_branch_stats.npz", allow_pickle=False
    ) as branch_npz:
        assert np.allclose(
            branch_npz["statistics"][0],
            EXPECTED_BRANCH_STATS["bloom"],
            atol=1e-12,
            rtol=0.0,
        )


def _send_sigint_once() -> Callable[[], None]:
    fired = False

    def _trigger() -> None:
        nonlocal fired
        if fired:
            return
        fired = True
        active = signal.getsignal(signal.SIGINT)
        assert callable(active)
        assert not isinstance(active, int)
        cast("Callable[[int, FrameType | None], object]", active)(signal.SIGINT, None)

    return _trigger


def _wrap_branch_interrupt(
    real_fn: Callable[[BranchActivationCapture], torch.Tensor],
) -> Callable[[BranchActivationCapture], torch.Tensor]:
    trigger = _send_sigint_once()

    def _wrapped(self: BranchActivationCapture) -> torch.Tensor:
        result = real_fn(self)
        trigger()
        return result

    return _wrapped


def _wrap_attribution_interrupt(
    real_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    trigger = _send_sigint_once()

    def _wrapped(
        target_model: PreTrainedModel,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = real_fn(
            target_model,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        trigger()
        return result

    return _wrapped


def _wrap_beta_interrupt(
    real_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    trigger = _send_sigint_once()

    def _wrapped(
        target_model: PreTrainedModel,
        *,
        beta: float,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = real_fn(
            target_model,
            beta=beta,
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_id=target_id,
        )
        trigger()
        return result

    return _wrapped


def _assert_interrupted_stage_resumes(
    cfg: EvalConfig,
    intv_cfg: InterventionMeasurementConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_branch = BranchActivationCapture.branch_inner_products
    real_attr = empirical_attribution.output_probability_attribution
    real_beta = empirical_intervention.process_beta_prompt

    monkeypatch.setattr(
        BranchActivationCapture,
        "branch_inner_products",
        _wrap_branch_interrupt(real_branch),
    )
    assert not empirical_main.run_empirical(
        cfg.model_copy(
            update={"attribution_config": None, "intervention_config": None}
        ),
        seed=42,
        checkpoint_every=1,
        no_resume=True,
    )
    assert not empirical_forward.forward_is_complete(
        output_dir=cfg.save_path / "forward"
    )
    assert (cfg.save_path / "forward" / "forward_checkpoint.pt").exists()

    monkeypatch.setattr(
        empirical_attribution,
        "output_probability_attribution",
        _wrap_attribution_interrupt(real_attr),
    )
    assert not empirical_main.run_empirical(
        cfg.model_copy(update={"forward_config": None, "intervention_config": None}),
        seed=42,
        checkpoint_every=1,
        no_resume=True,
    )
    assert not empirical_attribution.attribution_is_complete(
        output_dir=cfg.save_path / "attribution"
    )
    assert (cfg.save_path / "attribution" / "output_attribution_checkpoint.pt").exists()

    monkeypatch.setattr(
        BranchActivationCapture,
        "branch_inner_products",
        _wrap_branch_interrupt(real_branch),
    )
    assert not empirical_main.run_empirical(
        cfg.model_copy(update={"forward_config": None, "attribution_config": None}),
        seed=42,
        checkpoint_every=1,
        no_resume=True,
    )
    assert not empirical_intervention.intervention_is_complete(
        output_dir=cfg.save_path / "intervention",
        intervention_config=intv_cfg,
    )
    assert (cfg.save_path / "intervention" / "baseline_checkpoint.pt").exists()

    monkeypatch.setattr(BranchActivationCapture, "branch_inner_products", real_branch)
    monkeypatch.setattr(
        empirical_attribution, "output_probability_attribution", real_attr
    )
    assert empirical_main.run_empirical(
        cfg, seed=42, checkpoint_every=1, no_resume=False
    )

    monkeypatch.setattr(
        empirical_intervention,
        "process_beta_prompt",
        _wrap_beta_interrupt(real_beta),
    )
    assert not empirical_main.run_empirical(
        cfg.model_copy(update={"forward_config": None, "attribution_config": None}),
        seed=42,
        checkpoint_every=1,
        no_resume=True,
    )
    assert not empirical_intervention.intervention_is_complete(
        output_dir=cfg.save_path / "intervention",
        intervention_config=intv_cfg,
    )
    assert (
        cfg.save_path / "intervention" / "beta_0.8" / "beta_gradient_checkpoint.pt"
    ).exists()

    monkeypatch.setattr(empirical_intervention, "process_beta_prompt", real_beta)
    assert empirical_main.run_empirical(
        cfg, seed=42, checkpoint_every=1, no_resume=False
    )


def test_interrupted_no_resume_resumes_to_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify interrupted no-resume reruns clear stale completion state and resume cleanly."""
    model = _build_tiny_model("bloom")
    unbatched = _unbatched(_sample_batches())
    monkeypatch.setattr(
        empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
    )
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _c, **_kw: list(unbatched),
    )

    intv_cfg = InterventionMeasurementConfig(num_prompts=2, betas=(0.8, 1.0, 1.2))
    cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / "no_resume_rerun",
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        forward_config=ForwardMeasurementConfig(mode="branch_only"),
        attribution_config=AttributionMeasurementConfig(),
        intervention_config=intv_cfg,
    )
    assert empirical_main.run_empirical(
        cfg, seed=42, checkpoint_every=1, no_resume=False
    )
    with np.load(cfg.save_path / "forward" / "forward_stats.npz") as fwd_full:
        expected_fwd = fwd_full["branch_inner_products"].copy()
    expected_attr = np.load(
        cfg.save_path / "attribution" / "output_prob_input_grad_l2_mean.npy"
    ).copy()
    with np.load(
        cfg.save_path / "intervention" / "beta_0.8" / "beta_outputs.npz",
        allow_pickle=False,
    ) as beta_full:
        expected_beta = beta_full["raw_gradient_profiles"].copy()

    _assert_interrupted_stage_resumes(cfg, intv_cfg, monkeypatch)

    assert empirical_forward.forward_is_complete(output_dir=cfg.save_path / "forward")
    assert empirical_attribution.attribution_is_complete(
        output_dir=cfg.save_path / "attribution"
    )
    assert empirical_intervention.intervention_is_complete(
        output_dir=cfg.save_path / "intervention",
        intervention_config=intv_cfg,
    )
    with np.load(cfg.save_path / "forward" / "forward_stats.npz") as fwd_resumed:
        assert np.allclose(
            fwd_resumed["branch_inner_products"], expected_fwd, atol=1e-12
        )
    resumed_attr = np.load(
        cfg.save_path / "attribution" / "output_prob_input_grad_l2_mean.npy"
    )
    assert np.allclose(resumed_attr, expected_attr, atol=1e-12)
    with np.load(
        cfg.save_path / "intervention" / "beta_0.8" / "beta_outputs.npz",
        allow_pickle=False,
    ) as beta_resumed:
        assert np.allclose(
            beta_resumed["raw_gradient_profiles"], expected_beta, atol=1e-12
        )


def test_forward_skip_batches_isolation_and_batch_size_signature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify forward skip_batches leaves other stages on batch 0 and batch_size validates checkpoints."""
    model = _build_tiny_model("bloom")
    batches = _sample_batches()
    unbatched = _unbatched(batches)
    monkeypatch.setattr(
        empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
    )
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _c, **_kw: list(unbatched),
    )

    ref_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / "reference",
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        forward_config=ForwardMeasurementConfig(mode="branch_only", num_batches=2),
    )
    assert empirical_main.run_empirical(
        ref_cfg, seed=42, checkpoint_every=1, no_resume=False
    )
    with np.load(ref_cfg.save_path / "forward" / "forward_stats.npz") as ref_npz:
        second_batch_stats = ref_npz["branch_inner_products"][1].copy()

    combined_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / "combined",
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        forward_config=ForwardMeasurementConfig(
            mode="branch_only", num_batches=1, skip_batches=1
        ),
        attribution_config=AttributionMeasurementConfig(num_batches=1),
    )
    assert empirical_main.run_empirical(
        combined_cfg, seed=42, checkpoint_every=1, no_resume=False
    )
    with np.load(combined_cfg.save_path / "forward" / "forward_stats.npz") as fwd_npz:
        assert int(fwd_npz["sample_count"]) == 1
        assert np.allclose(
            fwd_npz["branch_inner_products"][0], second_batch_stats, atol=1e-12
        )
    attr_mean = np.load(
        combined_cfg.save_path / "attribution" / "output_prob_input_grad_l2_mean.npy"
    )
    assert np.allclose(
        attr_mean, EXPECTED_ATTRIBUTION["bloom"]["full_attr"], atol=1e-7, rtol=0.0
    )

    blankout_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=combined_cfg.save_path,
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        blankout_config=BlankoutMeasurementConfig(num_samples=1, position_batch_size=3),
    )
    assert empirical_main.run_empirical(
        blankout_cfg, seed=42, checkpoint_every=1, no_resume=False
    )
    with np.load(
        combined_cfg.save_path / "blankout" / "blankout_profiles.npz"
    ) as blank_npz:
        assert (
            int(blank_npz["target_ids"][0]) == EXPECTED_BLANKOUT["bloom"]["target_id"]
        )

    # Verify changing batch_size rejects interrupted forward and attribution checkpoints.
    real_branch = BranchActivationCapture.branch_inner_products
    real_attr = empirical_attribution.output_probability_attribution
    fwd_dir = tmp_path / "batch_size_fwd"
    attr_dir = tmp_path / "batch_size_attr"
    bs1_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=6,
        save_path=tmp_path / "batch_size_check",
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
    )
    bs2_cfg = bs1_cfg.model_copy(update={"batch_size": 2})

    monkeypatch.setattr(
        BranchActivationCapture,
        "branch_inner_products",
        _wrap_branch_interrupt(real_branch),
    )
    with (
        GracefulStopContext() as stop_context,
        _make_prompt_stream(bs1_cfg, batches, monkeypatch, skip_batches=0) as stream,
    ):
        assert not empirical_forward.run_forward_measurement(
            model=model,
            eval_config=bs1_cfg,
            forward_config=ForwardMeasurementConfig(mode="branch_only", num_batches=2),
            prompt_stream=stream,
            output_dir=fwd_dir,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
            stop_context=stop_context,
        )
    monkeypatch.setattr(BranchActivationCapture, "branch_inner_products", real_branch)
    with (
        pytest.raises(ValueError, match="Checkpoint does not match this run"),
        GracefulStopContext() as stop_context,
        _make_prompt_stream(bs2_cfg, batches, monkeypatch, skip_batches=0) as stream,
    ):
        empirical_forward.run_forward_measurement(
            model=model,
            eval_config=bs2_cfg,
            forward_config=ForwardMeasurementConfig(mode="branch_only", num_batches=2),
            prompt_stream=stream,
            output_dir=fwd_dir,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
            stop_context=stop_context,
        )

    monkeypatch.setattr(
        empirical_attribution,
        "output_probability_attribution",
        _wrap_attribution_interrupt(real_attr),
    )
    with (
        GracefulStopContext() as stop_context,
        _make_prompt_stream(bs1_cfg, batches, monkeypatch, skip_batches=0) as stream,
    ):
        assert not empirical_attribution.run_attribution_measurement(
            model=model,
            eval_config=bs1_cfg,
            attribution_config=AttributionMeasurementConfig(num_batches=2),
            prompt_stream=stream,
            output_dir=attr_dir,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
            stop_context=stop_context,
        )
    monkeypatch.setattr(
        empirical_attribution, "output_probability_attribution", real_attr
    )
    with (
        pytest.raises(ValueError, match="Checkpoint does not match this run"),
        GracefulStopContext() as stop_context,
        _make_prompt_stream(bs2_cfg, batches, monkeypatch, skip_batches=0) as stream,
    ):
        empirical_attribution.run_attribution_measurement(
            model=model,
            eval_config=bs2_cfg,
            attribution_config=AttributionMeasurementConfig(num_batches=2),
            prompt_stream=stream,
            output_dir=attr_dir,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
            stop_context=stop_context,
        )
