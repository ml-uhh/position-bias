"""Domain tests for ALiBi branch geometry, attention-kernel capture, and monotonicity."""

from collections.abc import Iterator
import csv
from pathlib import Path
import signal
from typing import TYPE_CHECKING, cast, override

import einops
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
)
from transformers.models.falcon.modeling_falcon import (
    FalconAttention,
    build_alibi_tensor,
)

from src.empirical import main as empirical_main
from src.empirical.forward import run_forward_measurement
from src.models.architecture import alibi_attention_modules
from src.rollout.attention import AttentionConfig
from src.rollout.content_prior import ScalarContentPriorConfig
from src.rollout.kernel import AlibiKernelConfig
from src.rollout.main import RolloutConfig, evaluate_command, monotonicity_command
from src.rollout.monotonicity import analyze_kernels
from src.util.configs import EvalConfig, ForwardMeasurementConfig, HFModelConfig
from src.util.execution import CachedPromptStream, GracefulStopContext
from src.util.hooks import (
    AlibiAttentionCapture,
    BranchActivationCapture,
    row_normalize_with_identity,
)
from src.util.pydantic import save_config
from src.visualization.render import (
    PaperModelMetadata,
    PaperRenderConfig,
    render_monotonicity_table,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType

ALIBI_ARCH_NAMES = ("bloom", "falcon", "mpt")

EXPECTED_BRANCH_INNER_PRODUCTS: dict[str, list[list[list[float]]]] = {
    "bloom": [
        [
            [92.7122573852539, 0.0012478099670261145, 0.031389422714710236],
            [92.81201934814453, 0.00305335596203804, -0.021260730922222137],
        ],
        [
            [93.41742706298828, 0.0010378090664744377, 0.0019688457250595093],
            [93.38674926757812, 0.0011520659318193793, -0.0003841724246740341],
        ],
    ],
    "falcon": [
        [
            [0.043521516025066376, 0.0023339802864938974, 0.0005394453764893115],
            [0.053125008940696716, 0.0009841059800237417, -0.0001674041268415749],
        ],
        [
            [0.04449572041630745, 0.0021470352075994015, -0.000869738170877099],
            [0.046347662806510925, 0.0015438590198755264, -0.0011731006670743227],
        ],
    ],
    "mpt": [
        [
            [0.053987227380275726, 0.0008422719547525048, -0.0005793192540295422],
            [0.05808563157916069, 0.0015236926265060902, 0.00018328422447666526],
        ],
        [
            [0.03184695914387703, 0.0008248524973168969, -0.000456739857327193],
            [0.04085054248571396, 0.0016076009487733245, 0.00010112673044204712],
        ],
    ],
}

EXPECTED_LAMBDAS_RELATIVE_NORM: dict[str, list[list[float]]] = {
    "bloom": [
        [0.0036552350502461195, 0.005702992435544729],
        [0.0033220001496374607, 0.0035000424832105637],
    ],
    "falcon": [
        [0.1880333125591278, 0.11979903280735016],
        [0.18010258674621582, 0.1543421596288681],
    ],
    "mpt": [
        [0.11103624105453491, 0.13938698172569275],
        [0.1386263370513916, 0.16553771495819092],
    ],
}

EXPECTED_LAMBDAS_NORM_SHAPLEY: dict[str, list[list[float]]] = {
    "bloom": [
        [0.0020062513649463654, 0.002762153511866927],
        [0.0016798650613054633, 0.0017572069773450494],
    ],
    "falcon": [
        [0.13002155721187592, 0.0706677958369255],
        [0.11160706728696823, 0.08767113089561462],
    ],
    "mpt": [
        [0.061164941638708115, 0.08763719350099564],
        [0.07988318055868149, 0.1077825278043747],
    ],
}

EXPECTED_MEAN_ATTENTION_LAST_ROW: dict[str, list[list[float]]] = {
    "bloom": [
        [
            0.1369653046131134,
            0.14617791771888733,
            0.15606102347373962,
            0.17009326815605164,
            0.18571192026138306,
            0.20499058067798615,
        ],
        [
            0.13744883239269257,
            0.14593635499477386,
            0.15668316185474396,
            0.1695060282945633,
            0.18599256873130798,
            0.20443305373191833,
        ],
    ],
    "falcon": [
        [
            0.1506412774324417,
            0.1561158448457718,
            0.1624511480331421,
            0.1689077466726303,
            0.17649661004543304,
            0.18538737297058105,
        ],
        [
            0.1506054699420929,
            0.15595269203186035,
            0.16268491744995117,
            0.16913020610809326,
            0.17647509276866913,
            0.1851516216993332,
        ],
    ],
    "mpt": [
        [
            0.13721296191215515,
            0.1462506353855133,
            0.15644843876361847,
            0.1695164293050766,
            0.18539321422576904,
            0.20517832040786743,
        ],
        [
            0.1376449465751648,
            0.14594271779060364,
            0.15643680095672607,
            0.1694936901330948,
            0.18511278927326202,
            0.20536905527114868,
        ],
    ],
}

EXPECTED_MONOTONICITY_ALL: dict[str, dict[str, float | int | str]] = {
    "bloom": {
        "layer": "all",
        "triple_count": 180,
        "literal_violation_rate": 0.1388888888888889,
        "literal_conditional_mean": 2.2649765014648438e-08,
        "literal_unconditional_mean": 3.1458006964789496e-09,
        "threshold_violation_rate": 0.0,
        "threshold_conditional_mean": 0.0,
        "threshold_unconditional_mean": 0.0,
        "max_gap": 4.470348358154297e-08,
    },
    "falcon": {
        "layer": "all",
        "triple_count": 180,
        "literal_violation_rate": 0.06666666666666667,
        "literal_conditional_mean": 2.483526865641276e-08,
        "literal_unconditional_mean": 1.655684577094184e-09,
        "threshold_violation_rate": 0.0,
        "threshold_conditional_mean": 0.0,
        "threshold_unconditional_mean": 0.0,
        "max_gap": 2.9802322387695312e-08,
    },
    "mpt": {
        "layer": "all",
        "triple_count": 180,
        "literal_violation_rate": 0.16666666666666666,
        "literal_conditional_mean": 2.7318795522054035e-08,
        "literal_unconditional_mean": 4.5531325870090064e-09,
        "threshold_violation_rate": 0.0,
        "threshold_conditional_mean": 0.0,
        "threshold_unconditional_mean": 0.0,
        "max_gap": 4.470348358154297e-08,
    },
}

EXPECTED_ANALYTIC_ALIBI_ROLLOUT_PROFILES: dict[str, list[float]] = {
    "profile_attention_only": [
        0.26102007196345384,
        0.2051268515614705,
        0.17784588824873074,
        0.15414313355108636,
        0.12412587173366571,
        0.07773818294159286,
    ],
    "profile_fixed_half": [
        0.11231972820737869,
        0.10712562687096133,
        0.11203310695160873,
        0.12221716997869131,
        0.13746198267942208,
        0.4088423853119379,
    ],
    "profile_relative_norm": [
        0.0007626877556571057,
        0.0009032766658215437,
        0.0010918433611210652,
        0.0013510885612452812,
        0.0017172329735277313,
        0.9941738706826273,
    ],
    "profile_norm_shapley": [
        0.00038649142353152353,
        0.00045814994583564487,
        0.000554072500589515,
        0.0006858936103361095,
        0.0008720570675025908,
        0.9970433354522046,
    ],
    "input_profile_relative_norm": [
        0.0007627011091585578,
        0.0009032733167105973,
        0.0010918263959549613,
        0.001351055419866619,
        0.0017171776231019117,
        0.9941739661352074,
    ],
    "input_profile_norm_shapley": [
        0.00038649738996674853,
        0.0004581484494301071,
        0.0005540649204379719,
        0.0006858788025428306,
        0.0008720323365560662,
        0.9970433781010664,
    ],
}

EXPECTED_ANALYTIC_ALIBI_APPROXIMATION_W1: list[dict[str, float | str]] = [
    {
        "variant": "attention_only",
        "cross_layer": 0.0,
        "within_layer": 0.0,
        "combined": 0.0,
    },
    {"variant": "fixed_half", "cross_layer": 0.0, "within_layer": 0.0, "combined": 0.0},
    {
        "variant": "relative_norm",
        "cross_layer": 3.3174680379405123e-08,
        "within_layer": 0.0,
        "combined": 3.3174680379405123e-08,
    },
    {
        "variant": "norm_shapley",
        "cross_layer": 1.4822672712660154e-08,
        "within_layer": 0.0,
        "combined": 1.4822672712660154e-08,
    },
]


class _ListPromptStream:
    def __init__(self, batches: list[dict[str, torch.Tensor]]) -> None:
        self._batches = batches

    def iter_batches(
        self,
        *,
        start_batch: int,
        total_batches: int,
    ) -> Iterator[tuple[int, dict[str, torch.Tensor]]]:
        for batch_index in range(start_batch, total_batches):
            yield batch_index, self._batches[batch_index]

    def flush_cache(self) -> None:
        return None


def _build_alibi_model(arch_name: str) -> PreTrainedModel:
    torch.manual_seed(29)
    model: PreTrainedModel
    match arch_name:
        case "bloom":
            model = BloomForCausalLM(
                BloomConfig(
                    vocab_size=32,
                    hidden_size=16,
                    n_layer=2,
                    n_head=4,
                ),
            )
        case "falcon":
            model = FalconForCausalLM(
                FalconConfig(
                    vocab_size=32,
                    hidden_size=16,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    alibi=True,
                    parallel_attn=False,
                ),
            )
        case "mpt":
            model = MptForCausalLM(
                MptConfig(
                    vocab_size=32,
                    d_model=16,
                    n_layers=2,
                    n_heads=4,
                ),
            )
        case _:
            raise ValueError(f"Unsupported ALiBi test architecture: {arch_name}")
    return model.to(dtype=torch.bfloat16).eval()


def _sample_batches() -> list[dict[str, torch.Tensor]]:
    return [
        {
            "input_ids": torch.tensor([[3, 7, 11, 15, 19, 23]], dtype=torch.long),
            "attention_mask": torch.ones((1, 6), dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[2, 5, 9, 13, 17, 21]], dtype=torch.long),
            "attention_mask": torch.ones((1, 6), dtype=torch.long),
        },
    ]


@pytest.mark.parametrize("arch_name", ALIBI_ARCH_NAMES)
def test_alibi_branch_only_forward_statistics(arch_name: str, tmp_path: Path) -> None:
    """Verify branch inner products and mixing schedules match reference values across ALiBi backbones."""
    model = _build_alibi_model(arch_name)
    batches = _sample_batches()
    run_dir = tmp_path / arch_name
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=len(batches),
        sequence_length=6,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
        forward_config=ForwardMeasurementConfig(mode="branch_only"),
    )
    assert eval_cfg.forward_config is not None
    prompt_stream = cast("CachedPromptStream", _ListPromptStream(batches))
    with GracefulStopContext() as stop_context:
        completed = run_forward_measurement(
            model=model,
            eval_config=eval_cfg,
            forward_config=eval_cfg.forward_config,
            prompt_stream=prompt_stream,
            output_dir=run_dir / "forward",
            seed=42,
            checkpoint_every=0,
            no_resume=True,
            stop_context=stop_context,
        )
    assert completed
    with np.load(
        run_dir / "forward" / "forward_stats.npz", allow_pickle=False
    ) as archive:
        assert "mean_transport_kernel" not in archive.files
        assert np.allclose(
            archive["branch_inner_products"],
            EXPECTED_BRANCH_INNER_PRODUCTS[arch_name],
            atol=1e-7,
            rtol=0.0,
        )
        assert np.allclose(
            archive["lambdas_relative_norm"],
            EXPECTED_LAMBDAS_RELATIVE_NORM[arch_name],
            atol=1e-7,
            rtol=0.0,
        )
        assert np.allclose(
            archive["lambdas_norm_shapley"],
            EXPECTED_LAMBDAS_NORM_SHAPLEY[arch_name],
            atol=1e-7,
            rtol=0.0,
        )


def _falcon_reference_attention_mean(
    model: FalconForCausalLM,
    batches: list[dict[str, torch.Tensor]],
) -> np.ndarray:
    kernel_sum = torch.zeros(len(model.transformer.h), 6, 6, dtype=torch.float64)
    causal_upper = torch.triu(torch.ones((6, 6), dtype=torch.bool), diagonal=1)
    for batch in batches:
        qkv_by_layer: dict[int, torch.Tensor] = {}
        layer_kernels: list[torch.Tensor] = []
        handles = []
        for idx, layer in enumerate(model.transformer.h):
            attn = layer.self_attention
            assert isinstance(attn, FalconAttention)
            handles.append(
                attn.query_key_value.register_forward_hook(
                    lambda _m, _i, out, layer_idx=idx, store=qkv_by_layer: (
                        store.__setitem__(layer_idx, out.detach())
                    ),
                )
            )

            def verify_hook(
                mod: torch.nn.Module,
                _args: tuple[object, ...],
                output: tuple[object, ...],
                layer_idx: int = idx,
                store: dict[int, torch.Tensor] = qkv_by_layer,
                mask_tensor: torch.Tensor = batch["attention_mask"],
                results: list[torch.Tensor] = layer_kernels,
            ) -> None:
                assert isinstance(mod, FalconAttention)
                qkv = store.pop(layer_idx)
                q, k, v = mod._split_heads(qkv)
                b, seq_len, _, _ = q.shape
                num_kv = (
                    mod.num_heads if mod.new_decoder_architecture else mod.num_kv_heads
                )
                q = q.transpose(1, 2).reshape(b, mod.num_heads, seq_len, mod.head_dim)
                k = k.transpose(1, 2).reshape(b, num_kv, seq_len, mod.head_dim)
                v = v.transpose(1, 2).reshape(b, num_kv, seq_len, mod.head_dim)
                alibi = build_alibi_tensor(
                    mask_tensor,
                    mod.num_heads,
                    dtype=torch.float32,
                ).reshape(b, mod.num_heads, 1, seq_len)
                logits = (
                    q.float() @ k.float().transpose(-1, -2) + alibi
                ) * mod.inv_norm_factor
                logits = logits.masked_fill(causal_upper, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                recon = (
                    (probs.to(v.dtype) @ v)
                    .transpose(1, 2)
                    .reshape(b, seq_len, mod.num_heads * mod.head_dim)
                )
                recon_out = mod.dense(recon)
                assert isinstance(output[0], torch.Tensor)
                assert torch.allclose(recon_out, output[0], atol=1e-4, rtol=1e-4)
                head_mean = einops.reduce(
                    probs.to(dtype=torch.float64),
                    "batch heads query key -> batch query key",
                    "mean",
                ).cpu()
                results.append(row_normalize_with_identity(head_mean))

            handles.append(attn.register_forward_hook(verify_hook))
        try:
            with torch.inference_mode():
                model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                )
        finally:
            for handle in handles:
                handle.remove()
        stacked = torch.stack(layer_kernels, dim=1)
        kernel_sum += einops.reduce(
            stacked, "batch layers query key -> layers query key", "sum"
        )
    return (kernel_sum / len(batches)).float().numpy()


@pytest.mark.parametrize("arch_name", ALIBI_ARCH_NAMES)
def test_alibi_output_attentions_reference_kernels_and_monotonicity(
    arch_name: str,
) -> None:
    """Verify reference head-averaged float64-normalized ALiBi kernels and monotonicity rows."""
    model = _build_alibi_model(arch_name)
    batches = _sample_batches()
    if isinstance(model, FalconForCausalLM):
        mean_kernel = _falcon_reference_attention_mean(model, batches)
    else:
        kernel_sum = torch.zeros(2, 6, 6, dtype=torch.float64)
        with (
            torch.inference_mode(),
            BranchActivationCapture.from_model(model),
        ):
            for batch in batches:
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    output_attentions=True,
                    use_cache=False,
                )
                assert outputs.attentions is not None
                assert len(outputs.attentions) == 2
                layer_kernels = [
                    row_normalize_with_identity(
                        einops.reduce(
                            attn.detach().to(dtype=torch.float64),
                            "batch heads query key -> batch query key",
                            "mean",
                        ).cpu(),
                    )
                    for attn in outputs.attentions
                ]
                stacked = torch.stack(layer_kernels, dim=1)
                kernel_sum += einops.reduce(
                    stacked, "batch layers query key -> layers query key", "sum"
                )
        mean_kernel = (kernel_sum / len(batches)).float().numpy()

    assert mean_kernel.shape == (2, 6, 6)
    assert np.allclose(mean_kernel.sum(axis=-1), 1.0, atol=1e-6)
    assert np.allclose(
        mean_kernel[:, -1, :],
        EXPECTED_MEAN_ATTENTION_LAST_ROW[arch_name],
        atol=1e-7,
        rtol=0.0,
    )

    rows = analyze_kernels(np.asarray(mean_kernel, dtype=np.float64), threshold=1e-6)
    assert len(rows) == 3
    aggregate = rows[-1]
    expected = EXPECTED_MONOTONICITY_ALL[arch_name]
    assert aggregate["layer"] == expected["layer"]
    assert aggregate["triple_count"] == expected["triple_count"]
    for key in (
        "literal_violation_rate",
        "literal_conditional_mean",
        "literal_unconditional_mean",
        "threshold_violation_rate",
        "threshold_conditional_mean",
        "threshold_unconditional_mean",
        "max_gap",
    ):
        assert np.isclose(
            float(aggregate[key]), float(expected[key]), atol=1e-12, rtol=0.0
        )


def test_analytic_alibi_rollout_evaluation_outputs(tmp_path: Path) -> None:
    """Verify analytic ALiBi rollout evaluation and approximation ladder outputs."""
    model = _build_alibi_model("bloom")
    batches = _sample_batches()
    run_dir = tmp_path / "bloom"
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=len(batches),
        sequence_length=6,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        forward_config=ForwardMeasurementConfig(mode="branch_only"),
    )
    assert eval_cfg.forward_config is not None
    prompt_stream = cast("CachedPromptStream", _ListPromptStream(batches))
    with GracefulStopContext() as stop_context:
        completed = run_forward_measurement(
            model=model,
            eval_config=eval_cfg,
            forward_config=eval_cfg.forward_config,
            prompt_stream=prompt_stream,
            output_dir=run_dir / "forward",
            seed=42,
            checkpoint_every=0,
            no_resume=True,
            stop_context=stop_context,
        )
    assert completed

    attr_dir = run_dir / "attribution"
    attr_dir.mkdir(parents=True, exist_ok=True)
    np.save(
        attr_dir / "output_prob_input_grad_l2_mean.npy",
        np.array([0.3, 0.1, 0.1, 0.05, 0.15, 0.3], dtype=np.float64),
    )
    rollout_cfg = RolloutConfig(
        sequence_length=6,
        num_layers=2,
        model_id="tiny/bloom",
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(
                num_heads=4,
                alibi_slopes=[[0.5, 0.25, 0.125, 0.0625]],
            ),
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[0.0]], base_scores=[[0.0]]
            ),
        ),
    )
    rollout_path = tmp_path / "bloom_rollout.yaml"
    save_config(rollout_path, rollout_cfg)
    evaluate_command(rollout_config=rollout_path, run_dir=run_dir)

    with np.load(
        run_dir / "rollout" / "rollout_results.npz", allow_pickle=False
    ) as archive:
        for key, expected_values in EXPECTED_ANALYTIC_ALIBI_ROLLOUT_PROFILES.items():
            assert np.allclose(archive[key], expected_values, atol=1e-12, rtol=0.0)

    with (run_dir / "rollout" / "approximation_metrics.csv").open(
        encoding="utf-8",
        newline="",
    ) as stream:
        approx_rows = list(csv.DictReader(stream))
    assert len(approx_rows) == len(EXPECTED_ANALYTIC_ALIBI_APPROXIMATION_W1)
    for row, expected_row in zip(
        approx_rows,
        EXPECTED_ANALYTIC_ALIBI_APPROXIMATION_W1,
        strict=True,
    ):
        assert row["variant"] == expected_row["variant"]
        for metric_key in ("cross_layer", "within_layer", "combined"):
            assert np.isclose(
                float(row[metric_key]),
                float(expected_row[metric_key]),
                atol=1e-12,
                rtol=0.0,
            )


def _reference_attention_mean(
    model: PreTrainedModel,
    batches: list[dict[str, torch.Tensor]],
) -> np.ndarray:
    if isinstance(model, FalconForCausalLM):
        return _falcon_reference_attention_mean(model, batches)
    kernel_sum = torch.zeros(2, 6, 6, dtype=torch.float64)
    with torch.inference_mode():
        for batch in batches:
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                output_attentions=True,
                use_cache=False,
            )
            assert outputs.attentions is not None
            layer_kernels = [
                row_normalize_with_identity(
                    einops.reduce(
                        attn.detach().to(dtype=torch.float64),
                        "batch heads query key -> batch query key",
                        "mean",
                    ).cpu(),
                )
                for attn in outputs.attentions
            ]
            stacked = torch.stack(layer_kernels, dim=1)
            kernel_sum += einops.reduce(
                stacked, "batch layers query key -> layers query key", "sum"
            )
    return (kernel_sum / len(batches)).float().numpy()


@pytest.mark.parametrize("arch_name", ALIBI_ARCH_NAMES)
def test_alibi_attention_capture_streams_exact_mean_kernels_and_releases_4d_tensors(
    arch_name: str,
    tmp_path: Path,
) -> None:
    """Verify streaming ALiBi capture matches output_attentions=True and releases 4D attention tensors."""
    model = _build_alibi_model(arch_name)
    batches = _sample_batches()
    reference_kernel = _reference_attention_mean(model, batches)

    with torch.inference_mode(), AlibiAttentionCapture.from_model(model) as capture:
        outputs = model(
            input_ids=batches[0]["input_ids"],
            attention_mask=batches[0]["attention_mask"],
            output_attentions=False,
            use_cache=False,
        )
        assert outputs.attentions is None
        batch_kernels = capture.attention_kernels()
        assert batch_kernels.dtype == torch.float64
        assert batch_kernels.device.type == "cpu"
        assert batch_kernels.shape == (1, 2, 6, 6)
        assert torch.allclose(
            batch_kernels.sum(dim=-1),
            torch.ones(1, 2, 6, dtype=torch.float64),
            atol=1e-12,
        )

    run_dir = tmp_path / arch_name
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=len(batches),
        sequence_length=6,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
        forward_config=ForwardMeasurementConfig(mode="alibi_attention"),
    )
    assert eval_cfg.forward_config is not None
    prompt_stream = cast("CachedPromptStream", _ListPromptStream(batches))
    with GracefulStopContext() as stop_context:
        completed = run_forward_measurement(
            model=model,
            eval_config=eval_cfg,
            forward_config=eval_cfg.forward_config,
            prompt_stream=prompt_stream,
            output_dir=run_dir / "forward",
            seed=42,
            checkpoint_every=0,
            no_resume=True,
            stop_context=stop_context,
        )
    assert completed

    with np.load(
        run_dir / "forward" / "forward_stats.npz", allow_pickle=False
    ) as archive:
        assert "mean_transport_kernel" in archive.files
        assert "mixed_kernel_relative_norm" not in archive.files
        assert "mixed_kernel_norm_shapley" not in archive.files
        assert "input_profile_norm_shapley" not in archive.files
        assert archive["mean_transport_kernel"].dtype == np.float32
        assert np.allclose(
            archive["mean_transport_kernel"], reference_kernel, atol=1e-6, rtol=0.0
        )
        assert np.allclose(
            archive["mean_transport_kernel"][:, -1, :],
            EXPECTED_MEAN_ATTENTION_LAST_ROW[arch_name],
            atol=1e-6,
            rtol=0.0,
        )
        assert np.allclose(
            archive["branch_inner_products"],
            EXPECTED_BRANCH_INNER_PRODUCTS[arch_name],
            atol=1e-7,
            rtol=0.0,
        )
        assert np.allclose(
            archive["lambdas_relative_norm"],
            EXPECTED_LAMBDAS_RELATIVE_NORM[arch_name],
            atol=1e-7,
            rtol=0.0,
        )
        assert np.allclose(
            archive["lambdas_norm_shapley"],
            EXPECTED_LAMBDAS_NORM_SHAPLEY[arch_name],
            atol=1e-7,
            rtol=0.0,
        )

    # Confirm hooks are removed after closing the capture context.
    with torch.inference_mode():
        post_outputs = model(
            input_ids=batches[0]["input_ids"],
            attention_mask=batches[0]["attention_mask"],
            output_attentions=True,
            use_cache=False,
        )
    assert post_outputs.attentions is not None
    assert len(post_outputs.attentions) == 2


def test_alibi_attention_modules_reject_unsupported_models() -> None:
    """Verify ALiBi attention dispatch rejects RoPE models and unsupported ALiBi variants."""
    torch.manual_seed(29)
    rope_model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        ),
    ).eval()
    with pytest.raises(TypeError, match="Qwen2ForCausalLM"):
        alibi_attention_modules(rope_model)

    rope_falcon = FalconForCausalLM(
        FalconConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=4,
            alibi=False,
            parallel_attn=False,
        ),
    ).eval()
    with pytest.raises(NotImplementedError, match="alibi"):
        alibi_attention_modules(rope_falcon)

    parallel_falcon = FalconForCausalLM(
        FalconConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=4,
            alibi=True,
            parallel_attn=True,
        ),
    ).eval()
    with pytest.raises(NotImplementedError, match="parallel_attn"):
        alibi_attention_modules(parallel_falcon)

    tp_bloom = BloomForCausalLM(
        BloomConfig(
            vocab_size=32,
            hidden_size=16,
            n_layer=1,
            n_head=4,
            pretraining_tp=2,
            slow_but_exact=True,
        ),
    ).eval()
    with pytest.raises(NotImplementedError, match="slow_but_exact"):
        alibi_attention_modules(tp_bloom)


def test_alibi_attention_capture_cleans_up_hooks_on_exception() -> None:
    """Verify hooks are removed when an exception is raised inside AlibiAttentionCapture."""
    for arch_name in ("mpt", "falcon"):
        model = _build_alibi_model(arch_name)
        batches = _sample_batches()
        decoder_layers, branch_modules, attention_modules = alibi_attention_modules(
            model
        )

        def _enter_and_fail(target_model: PreTrainedModel = model) -> None:
            with AlibiAttentionCapture.from_model(target_model):
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            _enter_and_fail()

        for layer in decoder_layers:
            assert not layer._forward_pre_hooks
        for module in branch_modules:
            assert not module._forward_hooks
        for module in attention_modules:
            assert not module._forward_pre_hooks
            assert not module._forward_hooks
            if isinstance(module, FalconAttention):
                assert not module.query_key_value._forward_hooks

        with torch.inference_mode():
            outputs = model(
                input_ids=batches[0]["input_ids"],
                attention_mask=batches[0]["attention_mask"],
                output_attentions=True,
                use_cache=False,
            )
        assert outputs.attentions is not None


def test_alibi_attention_capture_falcon_multihead_matches_sdpa() -> None:
    """Verify multi-head Falcon (falcon-rw-7b layout) matches unmodified 1x-ALiBi SDPA."""
    torch.manual_seed(29)
    model = (
        FalconForCausalLM(
            FalconConfig(
                vocab_size=32,
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=4,
                alibi=True,
                new_decoder_architecture=False,
                parallel_attn=False,
                multi_query=False,
            ),
        )
        .to(dtype=torch.bfloat16)
        .eval()
    )
    batches = _sample_batches()
    reference_kernel = _falcon_reference_attention_mean(model, batches)
    with torch.inference_mode(), AlibiAttentionCapture.from_model(model) as capture:
        outputs = model(
            input_ids=batches[0]["input_ids"],
            attention_mask=batches[0]["attention_mask"],
            use_cache=False,
        )
        assert outputs.attentions is None
        first_kernel = capture.attention_kernels()
        capture.clear()
        model(
            input_ids=batches[1]["input_ids"],
            attention_mask=batches[1]["attention_mask"],
            use_cache=False,
        )
        second_kernel = capture.attention_kernels()
    mean_kernel = ((first_kernel[0] + second_kernel[0]) / 2.0).float().numpy()
    assert np.allclose(mean_kernel, reference_kernel, atol=1e-6, rtol=0.0)


def test_alibi_attention_checkpoint_resume_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SIGINT interruption and resume under alibi_attention matches an uninterrupted run."""
    model = _build_alibi_model("bloom")
    batches = _sample_batches()
    dataset_items = [
        {
            "input_ids": batch["input_ids"].squeeze(0),
            "attention_mask": batch["attention_mask"].squeeze(0),
        }
        for batch in batches
    ]
    full_cfg = EvalConfig(
        batch_size=1,
        num_batches=len(dataset_items),
        sequence_length=6,
        save_path=tmp_path / "full",
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        forward_config=ForwardMeasurementConfig(mode="alibi_attention"),
    )
    resume_cfg = full_cfg.model_copy(update={"save_path": tmp_path / "resume"})

    class _InterruptAfterFirst(
        torch.utils.data.IterableDataset[dict[str, torch.Tensor]]
    ):
        def __init__(self, items: list[dict[str, torch.Tensor]]) -> None:
            super().__init__()
            self._items = items

        @override
        def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
            for index, item in enumerate(self._items, start=1):
                if index == 1:
                    handler = signal.getsignal(signal.SIGINT)
                    assert callable(handler)
                    assert not isinstance(handler, int)
                    cast("Callable[[int, FrameType | None], object]", handler)(
                        signal.SIGINT, None
                    )
                yield item

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        monkeypatch.setattr(
            empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
        )
        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: list(dataset_items),
        )
        assert empirical_main.run_empirical(
            full_cfg, seed=42, checkpoint_every=1, no_resume=True
        )

        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: _InterruptAfterFirst(dataset_items),
        )
        assert not empirical_main.run_empirical(
            resume_cfg,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
        )
        assert (resume_cfg.save_path / "forward" / "forward_checkpoint.pt").exists()

        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: list(dataset_items),
        )
        assert empirical_main.run_empirical(
            resume_cfg,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
        )
        assert not (resume_cfg.save_path / "forward" / "forward_checkpoint.pt").exists()
    finally:
        assert signal.getsignal(signal.SIGINT) is orig_sigint
        assert signal.getsignal(signal.SIGTERM) is orig_sigterm

    with (
        np.load(
            full_cfg.save_path / "forward" / "forward_stats.npz", allow_pickle=False
        ) as full_npz,
        np.load(
            resume_cfg.save_path / "forward" / "forward_stats.npz",
            allow_pickle=False,
        ) as resume_npz,
    ):
        assert set(full_npz.files) == set(resume_npz.files)
        for key in full_npz.files:
            if full_npz[key].dtype.kind in ("U", "S"):
                assert str(full_npz[key]) == str(resume_npz[key])
            else:
                assert np.array_equal(full_npz[key], resume_npz[key])


def test_alibi_attention_rollout_invariance_and_monotonicity_render(
    tmp_path: Path,
) -> None:
    """Verify analytic ALiBi rollout parity and corpus-averaged ALiBi monotonicity rendering."""
    model = _build_alibi_model("bloom")
    batches = _sample_batches()
    results_dir = tmp_path / "results"
    run_dir = results_dir / "fineweb-edu" / "256" / "tiny-bloom"
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=len(batches),
        sequence_length=6,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        forward_config=ForwardMeasurementConfig(mode="alibi_attention"),
    )
    assert eval_cfg.forward_config is not None
    prompt_stream = cast("CachedPromptStream", _ListPromptStream(batches))
    with GracefulStopContext() as stop_context:
        completed = run_forward_measurement(
            model=model,
            eval_config=eval_cfg,
            forward_config=eval_cfg.forward_config,
            prompt_stream=prompt_stream,
            output_dir=run_dir / "forward",
            seed=42,
            checkpoint_every=0,
            no_resume=True,
            stop_context=stop_context,
        )
    assert completed

    attr_dir = run_dir / "attribution"
    attr_dir.mkdir(parents=True, exist_ok=True)
    np.save(
        attr_dir / "output_prob_input_grad_l2_mean.npy",
        np.array([0.3, 0.1, 0.1, 0.05, 0.15, 0.3], dtype=np.float64),
    )
    rollout_cfg = RolloutConfig(
        sequence_length=6,
        num_layers=2,
        model_id="tiny/bloom",
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(
                num_heads=4,
                alibi_slopes=[[0.5, 0.25, 0.125, 0.0625]],
            ),
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[0.0]], base_scores=[[0.0]]
            ),
        ),
    )
    rollout_path = tmp_path / "bloom_rollout.yaml"
    save_config(rollout_path, rollout_cfg)

    evaluate_command(rollout_config=rollout_path, run_dir=run_dir)
    with np.load(
        run_dir / "rollout" / "rollout_results.npz", allow_pickle=False
    ) as archive:
        for key, expected_values in EXPECTED_ANALYTIC_ALIBI_ROLLOUT_PROFILES.items():
            assert np.allclose(archive[key], expected_values, atol=1e-12, rtol=0.0)
    with (run_dir / "rollout" / "approximation_metrics.csv").open(
        encoding="utf-8",
        newline="",
    ) as stream:
        approx_rows = list(csv.DictReader(stream))
    for row, expected_row in zip(
        approx_rows,
        EXPECTED_ANALYTIC_ALIBI_APPROXIMATION_W1,
        strict=True,
    ):
        assert row["variant"] == expected_row["variant"]
        for metric_key in ("cross_layer", "within_layer", "combined"):
            assert np.isclose(
                float(row[metric_key]),
                float(expected_row[metric_key]),
                atol=1e-12,
                rtol=0.0,
            )

    monotonicity_csv = run_dir / "monotonicity" / "monotonicity.csv"
    monotonicity_command(
        profiles=run_dir / "forward" / "forward_stats.npz",
        output=monotonicity_csv,
    )
    assert monotonicity_csv.exists()
    with monotonicity_csv.open(encoding="utf-8", newline="") as stream:
        mono_rows = list(csv.DictReader(stream))
    assert len(mono_rows) == 3
    aggregate = mono_rows[-1]
    expected = EXPECTED_MONOTONICITY_ALL["bloom"]
    assert aggregate["layer"] == "all"
    assert int(aggregate["triple_count"]) == int(expected["triple_count"])
    assert np.isclose(
        float(aggregate["literal_violation_rate"]),
        float(expected["literal_violation_rate"]),
        atol=1e-12,
        rtol=0.0,
    )
    assert np.isclose(
        float(aggregate["threshold_violation_rate"]),
        float(expected["threshold_violation_rate"]),
        atol=1e-12,
        rtol=0.0,
    )

    output_dir = tmp_path / "paper_outputs"
    render_cfg = PaperRenderConfig(
        models={
            "tiny-bloom": PaperModelMetadata(family="alibi", parameters="7B", depth=2)
        },
        main_datasets=["fineweb-edu"],
        context_datasets=[],
        intervention_models=[],
        intervention_betas=(),
    )
    render_monotonicity_table(
        render_cfg, results_dir=results_dir, output_dir=output_dir
    )
    with (output_dir / "tables" / "monotonicity.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        table_rows = list(csv.DictReader(stream))
    assert len(table_rows) == 1
    assert table_rows[0]["model"] == "tiny-bloom"
    assert table_rows[0]["dataset"] == "fineweb-edu"
    assert np.isclose(
        float(table_rows[0]["violation_rate"]),
        float(expected["threshold_violation_rate"]),
        atol=1e-12,
        rtol=0.0,
    )
