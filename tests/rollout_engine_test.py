"""Exact numerical tests for the residual-aware attention rollout engine and paper benchmarks."""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.intervention import beta_report
from src.metrics.metrics import normalized_wasserstein_1
from src.rollout import main as rollout_cli, monotonicity
from src.rollout.attention import (
    AttentionConfig,
    aggregate_measured_attention,
    make_multihead_attention,
    normalize_head_weights,
)
from src.rollout.content_prior import (
    HeatmapContentPriorConfig,
    ScalarContentPriorConfig,
    make_content_priors,
)
from src.rollout.engine import add_residual, rollout_per_layer_last_rows
from src.rollout.kernel import AlibiKernelConfig
from src.rollout.lambda_schedule import (
    ConstantLambdaScheduleConfig,
    CustomLambdaScheduleConfig,
)
from src.rollout.main import (
    RolloutConfig,
    compute_attention_kernels,
    compute_model_results,
)
from src.rollout.mask import CausalMaskConfig, make_mask
from src.rollout.util import max_offdiag_mass, row_entropy
from src.util.pydantic import load_config, save_config

DATA_JS_PATH = Path("docs/data.js")

EXPECTED_ALIBI_256: dict[str, dict[str, float]] = {
    "bloom-176b": {
        "p0": 0.9949201871287463,
        "plast": 8.402271595051195e-18,
        "q1": 0.9999546469376058,
        "mid": 4.5342152541490196e-05,
        "entropy": 0.04364226759558187,
        "lambda_delta": 30.082728287179332,
    },
    "bloom-7b1": {
        "p0": 0.5505249064381202,
        "plast": 4.013949447485346e-08,
        "q1": 0.9266687606030901,
        "mid": 0.07113162627252864,
        "entropy": 2.5373837557466956,
        "lambda_delta": 12.995116875879994,
    },
    "falcon-rw-7b": {
        "p0": 0.7023943774154496,
        "plast": 1.5484069455120934e-09,
        "q1": 0.9677894434843883,
        "mid": 0.03173228323379254,
        "entropy": 1.730081850434875,
        "lambda_delta": 15.508342558473867,
    },
    "mpt-30b": {
        "p0": 0.9084047677917085,
        "plast": 1.7913487607762305e-12,
        "q1": 0.9960393258484382,
        "mid": 0.0039473742168976275,
        "entropy": 0.5920603083718922,
        "lambda_delta": 20.67779007796516,
    },
    "mpt-7b": {
        "p0": 0.61037836230641,
        "plast": 1.289664340988725e-08,
        "q1": 0.9457099007292684,
        "mid": 0.05302389251765799,
        "entropy": 2.2174873689719403,
        "lambda_delta": 13.861458000938654,
    },
}

EXPECTED_ALIBI_2048_LAYER0: dict[str, dict[str, float]] = {
    "bloom-176b": {
        "last_first": 3.581093671054746e-08,
        "last_last": 0.1401614155383343,
        "last_q1": 6.817306850859223e-05,
    },
    "bloom-7b1": {
        "last_first": 5.4225781443956806e-08,
        "last_last": 0.13330095948976425,
        "last_q1": 9.71178831281118e-05,
    },
    "falcon-rw-7b": {
        "last_first": 4.090405989566935e-08,
        "last_last": 0.13808565904968256,
        "last_q1": 7.627630955463977e-05,
    },
    "mpt-30b": {
        "last_first": 4.090405989566935e-08,
        "last_last": 0.13808565904968256,
        "last_q1": 7.627630955463977e-05,
    },
    "mpt-7b": {
        "last_first": 5.4225781443956806e-08,
        "last_last": 0.13330095948976425,
        "last_q1": 9.71178831281118e-05,
    },
}

EXPECTED_ALIBI_CORPUS: dict[str, list[float]] = {
    "lambda_relative_norm": [
        0.4733127718210772,
        0.24864948713668697,
        0.48323874966578445,
    ],
    "lambda_norm_shapley": [
        0.3176193788200603,
        0.3165129795351957,
        0.2665122990268779,
    ],
    "lambda_ci95_relative_norm": [
        0.12075283968139998,
        0.053683510714258864,
        0.11873923877267138,
    ],
    "lambda_ci95_norm_shapley": [
        0.13728989601901126,
        0.1219153212209663,
        0.08099481489029371,
    ],
    "profile_attention_only": [
        0.2162518398758562,
        0.16401146880235273,
        0.14765447605079263,
        0.1367728993396652,
        0.1234175431375968,
        0.10313538817138063,
        0.07336686814820174,
        0.035389516474154156,
    ],
    "profile_fixed_half": [
        0.07569438706797682,
        0.07372866810261422,
        0.0813644271424942,
        0.09334631117950243,
        0.10869923319106,
        0.12693712935628296,
        0.14726611811149343,
        0.292963725848576,
    ],
    "profile_relative_norm": [
        0.05485313116441497,
        0.056986656458930904,
        0.06583534704493658,
        0.07883919083018401,
        0.09605637270429274,
        0.11807147915414182,
        0.14560952256115592,
        0.38374830008194316,
    ],
    "profile_norm_shapley": [
        0.03748929089146558,
        0.04098035629746588,
        0.04911057468272283,
        0.06087803824433809,
        0.07693304915136144,
        0.09853947826074569,
        0.12753406666355818,
        0.5085351458083424,
    ],
    "input_profile_relative_norm": [
        0.05479403348749378,
        0.056982709570592836,
        0.06586319309632617,
        0.07889615366819747,
        0.09614081626353257,
        0.11817494129867251,
        0.1457049890793484,
        0.3834431635358364,
    ],
    "input_profile_norm_shapley": [
        0.03714444716058488,
        0.040817691122448756,
        0.049096112505262114,
        0.06106647142620993,
        0.07744063403392881,
        0.09956800165332377,
        0.12942079230970738,
        0.5054458497885344,
    ],
}

EXPECTED_ROPE_CORPUS: dict[str, list[float]] = {
    "profile_joint_attention_only": [
        0.6000607135233349,
        0.2218665848050498,
        0.10458513201415055,
        0.04659575841942646,
        0.014088371074739937,
        0.00810900367171568,
        0.00435701181697752,
        0.00033742467460521356,
    ],
    "profile_joint_fixed_half": [
        0.24907737176359707,
        0.16663986917133491,
        0.1337002473591002,
        0.11596324201485264,
        0.0647829941187735,
        0.07102926816306547,
        0.04488014537977141,
        0.15392686202950487,
    ],
    "profile_joint_relative_norm": [
        0.5146974043104391,
        0.271071616622351,
        0.0651727764346142,
        0.07935435198068254,
        0.037160207854197796,
        0.019929236196122538,
        0.008051365981087045,
        0.004563040620505817,
    ],
    "profile_joint_norm_shapley": [
        0.611808209874717,
        0.13268346419792706,
        0.1461954846315354,
        0.05392228145396585,
        0.03027028845892212,
        0.018400597580875522,
        0.0061802993055494505,
        0.0005393744965076231,
    ],
    "profile_mean_field_attention_only": [
        0.6000607135233349,
        0.2218665848050498,
        0.10458513201415055,
        0.04659575841942646,
        0.014088371074739937,
        0.00810900367171568,
        0.00435701181697752,
        0.00033742467460521356,
    ],
    "profile_mean_field_fixed_half": [
        0.24907737176359707,
        0.16663986917133491,
        0.1337002473591002,
        0.11596324201485264,
        0.0647829941187735,
        0.07102926816306547,
        0.04488014537977141,
        0.15392686202950487,
    ],
    "profile_mean_field_relative_norm": [
        0.1910938642824237,
        0.13598318149961242,
        0.11978843663361079,
        0.12581409657103296,
        0.060901261490217025,
        0.07805580042115222,
        0.04754119856826675,
        0.24082216053368422,
    ],
    "profile_mean_field_norm_shapley": [
        0.1300966502511388,
        0.11185341402709688,
        0.10074643718761336,
        0.1072023013742419,
        0.05822869394009659,
        0.07158335266208872,
        0.04552575370054345,
        0.3747633968571803,
    ],
}

EXPECTED_SCALAR_LAYER0_KERNEL = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.4130602469245159, 0.5869397530754841, 0.0, 0.0],
        [0.21163907722763348, 0.30298583744587626, 0.4853750853264902, 0.0],
        [
            0.12480655767901257,
            0.17800340714415838,
            0.25586766442505215,
            0.4413223707517768,
        ],
    ],
    dtype=np.float64,
)

EXPECTED_SCALAR_FINAL_ROW = np.array(
    [
        0.10567868480008921,
        0.1294911984905444,
        0.17252914078865034,
        0.592300975920716,
    ],
    dtype=np.float64,
)

EXPECTED_BETA_PROFILES: dict[float, list[float]] = {
    0.8: [
        0.05354224985076689,
        0.0563576479567412,
        0.06566282479778075,
        0.07921334857698539,
        0.09720979573174898,
        0.1203896795942052,
        0.1496811308571905,
        0.37794332263458114,
    ],
    1.0: [
        0.07396470531491274,
        0.0732872245666909,
        0.08176641056207275,
        0.09467750379335148,
        0.1112053911442473,
        0.13095683257071453,
        0.15316386126015435,
        0.28097807078785597,
    ],
    1.2: [
        0.09698168340865466,
        0.09087896648052558,
        0.09726702119699693,
        0.10814487008894402,
        0.12144174962696469,
        0.13549443072557651,
        0.14779997694012678,
        0.20199130153221087,
    ],
}


def _load_data_js() -> dict[str, Any]:
    raw = DATA_JS_PATH.read_text(encoding="utf-8")
    payload = raw.removeprefix("window.POSITION_BIAS_DATA = ").rstrip().rstrip(";")
    return json.loads(payload)


def _row_normalize(array: np.ndarray) -> np.ndarray:
    return array / array.sum(axis=-1, keepdims=True)


def _synthetic_fixtures() -> dict[str, Any]:
    rng = np.random.default_rng(12345)
    seq_len = 8
    num_layers = 3
    sample_count = 5
    lam_rel = rng.uniform(0.1, 0.7, size=(sample_count, num_layers))
    lam_ns = rng.uniform(0.1, 0.6, size=(sample_count, num_layers))
    measured = rng.uniform(0.1, 1.0, size=seq_len)
    measured = measured / measured.sum()

    causal = np.tril(np.ones((seq_len, seq_len), dtype=bool))
    raw_k = np.where(
        causal[None, :, :],
        rng.uniform(0.1, 1.0, size=(num_layers, seq_len, seq_len)),
        0.0,
    )
    mean_k = _row_normalize(raw_k).astype(np.float32)
    raw_mr = np.where(
        causal[None, :, :],
        rng.uniform(0.1, 1.0, size=(num_layers, seq_len, seq_len)),
        0.0,
    )
    raw_mn = np.where(
        causal[None, :, :],
        rng.uniform(0.1, 1.0, size=(num_layers, seq_len, seq_len)),
        0.0,
    )
    mixed_rel = _row_normalize(raw_mr).astype(np.float32)
    mixed_ns = _row_normalize(raw_mn).astype(np.float32)
    input_profiles = {
        "attention_only": _row_normalize(rng.uniform(0.1, 1.0, size=seq_len)),
        "fixed_half": _row_normalize(rng.uniform(0.1, 1.0, size=seq_len)),
        "relative_norm": _row_normalize(rng.uniform(0.1, 1.0, size=seq_len)),
        "norm_shapley": _row_normalize(rng.uniform(0.1, 1.0, size=seq_len)),
    }
    return {
        "seq_len": seq_len,
        "num_layers": num_layers,
        "sample_count": sample_count,
        "lam_rel": lam_rel,
        "lam_ns": lam_ns,
        "measured": measured,
        "mean_k": mean_k,
        "mixed_rel": mixed_rel,
        "mixed_ns": mixed_ns,
        "input_profiles": input_profiles,
    }


def test_archived_data_js_trajectory_and_w1_parity() -> None:
    """Verify exact float64 frame-by-frame trajectory and W1 parity against docs/data.js."""
    data = _load_data_js()
    measured = np.asarray(data["measured"], dtype=np.float64)
    adaptive_schedule = [float(value) for value in data["schedule"]]

    base_cfg = load_config(
        Path("config/rollout/alibi/256/falcon-rw-7b.yaml"), RolloutConfig
    )
    schedules = {
        "attention": [1.0] * base_cfg.num_layers,
        "fixed": [0.5] * base_cfg.num_layers,
        "adaptive": adaptive_schedule,
    }
    for key, schedule in schedules.items():
        cfg = base_cfg.model_copy(
            update={
                "lambda_schedule_config": CustomLambdaScheduleConfig(
                    lambdas_custom=schedule
                )
            },
        )
        results = compute_model_results(cfg)
        initial_row = np.zeros((1, cfg.sequence_length), dtype=np.float64)
        initial_row[0, -1] = 1.0
        frames = np.concatenate(
            [initial_row, rollout_per_layer_last_rows(results.layer_operators)], axis=0
        )
        expected_frames = np.asarray(data["frames"][key], dtype=np.float64)
        assert np.allclose(frames, expected_frames, atol=1e-14, rtol=0.0)
        computed_w1 = normalized_wasserstein_1(measured, frames[-1])
        assert computed_w1 == pytest.approx(float(data["w1"][key]), abs=1e-15)

    for entry in data["rope"]:
        rope_measured = np.asarray(entry["profiles"]["measured"], dtype=np.float64)
        for key in ("attention", "fixed", "adaptive"):
            profile = np.asarray(entry["profiles"][key], dtype=np.float64)
            computed_w1 = normalized_wasserstein_1(rope_measured, profile)
            assert computed_w1 == pytest.approx(float(entry["w1"][key]), abs=1e-15)


def test_committed_alibi_256_rollout_invariants() -> None:
    """Verify exact float64 invariants for all committed 256-token ALiBi rollout YAML configs."""
    for model_name, expected in EXPECTED_ALIBI_256.items():
        cfg = load_config(
            Path(f"config/rollout/alibi/256/{model_name}.yaml"), RolloutConfig
        )
        results = compute_model_results(cfg)
        last_row = results.scores_product[-1]
        deltas = np.array(
            [max_offdiag_mass(kernel) for kernel in results.attention_kernels],
            dtype=float,
        )
        assert last_row[0] == pytest.approx(expected["p0"], abs=1e-14)
        assert last_row[-1] == pytest.approx(expected["plast"], abs=1e-14)
        assert last_row[:64].sum() == pytest.approx(expected["q1"], abs=1e-14)
        assert last_row[64:192].sum() == pytest.approx(expected["mid"], abs=1e-14)
        assert float(
            row_entropy(results.scores_product, eps=1e-12)[-1]
        ) == pytest.approx(expected["entropy"], abs=1e-14)
        assert float(np.sum(results.lambdas * deltas)) == pytest.approx(
            expected["lambda_delta"], abs=1e-14
        )


@pytest.mark.slow
def test_committed_alibi_2048_layer0_rollout_invariants() -> None:
    """Verify exact float64 layer-0 invariants for all committed 2048-token ALiBi configs."""
    for model_name, expected in EXPECTED_ALIBI_2048_LAYER0.items():
        cfg = load_config(
            Path(f"config/rollout/alibi/2048/{model_name}.yaml"), RolloutConfig
        )
        assert isinstance(cfg.kernel_config, AlibiKernelConfig)
        mask = make_mask(
            cfg.kernel_config.mask_config, sequence_length=cfg.sequence_length
        )
        content = make_content_priors(
            cfg.kernel_config.content_config,
            sequence_length=cfg.sequence_length,
            num_layers=1,
            num_heads=cfg.kernel_config.attention_config.num_heads,
        )[0]
        layer0 = make_multihead_attention(
            cfg.kernel_config.attention_config,
            mask=mask,
            content_scores=content,
            layer_index=0,
        )
        assert layer0[-1, 0] == pytest.approx(expected["last_first"], abs=1e-14)
        assert layer0[-1, -1] == pytest.approx(expected["last_last"], abs=1e-14)
        assert layer0[-1, :512].sum() == pytest.approx(expected["last_q1"], abs=1e-14)


def test_synthetic_alibi_and_rope_corpus_rollout(tmp_path: Path) -> None:
    """Verify synthetic ALiBi and RoPE corpus rollout arrays, W1 metrics, and approximations."""
    fx = _synthetic_fixtures()
    seq_len = fx["seq_len"]
    num_layers = fx["num_layers"]
    sample_count = fx["sample_count"]

    alibi_run = tmp_path / "alibi_run"
    (alibi_run / "forward").mkdir(parents=True)
    (alibi_run / "attribution").mkdir(parents=True)
    np.savez(
        alibi_run / "forward" / "forward_stats.npz",
        model_id=np.asarray("synthetic/alibi"),
        sequence_length=np.asarray(seq_len),
        num_layers=np.asarray(num_layers),
        sample_count=np.asarray(sample_count),
        batches_processed=np.asarray(sample_count),
        lambdas_relative_norm=fx["lam_rel"],
        lambdas_norm_shapley=fx["lam_ns"],
    )
    np.save(
        alibi_run / "attribution" / "output_prob_input_grad_l2_mean.npy", fx["measured"]
    )
    alibi_cfg = RolloutConfig(
        sequence_length=seq_len,
        num_layers=num_layers,
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[0.0]], base_scores=[[0.0]]
            ),
        ),
        lambda_schedule_config=ConstantLambdaScheduleConfig(lambda_const=0.5),
    )
    alibi_yaml = tmp_path / "alibi.yaml"
    save_config(alibi_yaml, alibi_cfg)
    rollout_cli.evaluate_command(rollout_config=alibi_yaml, run_dir=alibi_run)

    with np.load(alibi_run / "rollout" / "rollout_results.npz") as archive:
        for key, expected in EXPECTED_ALIBI_CORPUS.items():
            assert np.allclose(archive[key], np.asarray(expected), atol=1e-14, rtol=0.0)
    with (alibi_run / "rollout" / "approximation_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        approx_rows = {row["variant"]: row for row in csv.DictReader(stream)}
    assert float(approx_rows["norm_shapley"]["within_layer"]) == pytest.approx(
        0.0, abs=1e-15
    )
    assert float(approx_rows["norm_shapley"]["cross_layer"]) == pytest.approx(
        float(approx_rows["norm_shapley"]["combined"]),
        abs=1e-15,
    )

    rope_run = tmp_path / "rope_run"
    (rope_run / "forward").mkdir(parents=True)
    (rope_run / "attribution").mkdir(parents=True)
    is_kernel_only = False
    np.savez(
        rope_run / "forward" / "forward_stats.npz",
        model_id=np.asarray("synthetic/rope"),
        sequence_length=np.asarray(seq_len),
        num_layers=np.asarray(num_layers),
        sample_count=np.asarray(sample_count),
        batches_processed=np.asarray(sample_count),
        kernel_only=np.asarray(is_kernel_only),
        mean_transport_kernel=fx["mean_k"],
        mixed_kernel_relative_norm=fx["mixed_rel"],
        mixed_kernel_norm_shapley=fx["mixed_ns"],
        lambdas_relative_norm=fx["lam_rel"],
        lambdas_norm_shapley=fx["lam_ns"],
        input_profile_attention_only=fx["input_profiles"]["attention_only"],
        input_profile_fixed_half=fx["input_profiles"]["fixed_half"],
        input_profile_relative_norm=fx["input_profiles"]["relative_norm"],
        input_profile_norm_shapley=fx["input_profiles"]["norm_shapley"],
    )
    np.save(
        rope_run / "attribution" / "output_prob_input_grad_l2_mean.npy", fx["measured"]
    )
    rollout_cli.evaluate_command(run_dir=rope_run)

    with np.load(rope_run / "rollout" / "rollout_results.npz") as archive:
        for variant in (
            "attention_only",
            "fixed_half",
            "relative_norm",
            "norm_shapley",
        ):
            joint_key = f"profile_joint_{variant}"
            assert np.allclose(
                archive[joint_key],
                np.asarray(EXPECTED_ROPE_CORPUS[joint_key]),
                atol=1e-14,
                rtol=0.0,
            )
            mf_key = f"profile_mean_field_{variant}"
            assert np.allclose(
                archive[mf_key],
                np.asarray(EXPECTED_ROPE_CORPUS[mf_key]),
                atol=1e-14,
                rtol=0.0,
            )
            in_key = f"profile_input_average_{variant}"
            assert np.allclose(
                archive[in_key], fx["input_profiles"][variant], atol=1e-14, rtol=0.0
            )


def test_content_priors_measured_heads_monotonicity_and_beta_predictions(
    tmp_path: Path,
) -> None:
    """Verify scalar/heatmap/measured-head kernels, monotonicity counts, and beta predictions."""
    attention_cfg = AttentionConfig(
        num_heads=2,
        alibi_slopes=[[0.5, 0.25], [0.4, 0.2]],
        head_weights=[[0.3, 0.7], [0.6, 0.4]],
        softmax_temperature=0.75,
    )
    scalar_cfg = RolloutConfig(
        sequence_length=4,
        num_layers=2,
        kernel_config=AlibiKernelConfig(
            attention_config=attention_cfg,
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[1.2, -0.4], [0.3, 0.8]],
                base_scores=[[0.1, 0.5], [-0.2, 0.0]],
            ),
        ),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.3, 0.7]),
    )
    results = compute_model_results(scalar_cfg)
    assert np.allclose(
        results.attention_kernels[0],
        EXPECTED_SCALAR_LAYER0_KERNEL,
        atol=1e-14,
        rtol=0.0,
    )
    assert np.allclose(
        results.scores_product[-1], EXPECTED_SCALAR_FINAL_ROW, atol=1e-14, rtol=0.0
    )

    heatmap_dir = tmp_path / "heatmaps"
    (heatmap_dir / "4").mkdir(parents=True)
    qk = np.linspace(-0.3, 0.4, num=2 * 2 * 4 * 4, dtype=np.float64).reshape(2, 2, 4, 4)
    np.save(heatmap_dir / "4" / "qk_mean.npy", qk)
    hm_cfg = HeatmapContentPriorConfig(attention_heatmap_path=heatmap_dir)
    hm_priors = make_content_priors(
        hm_cfg, sequence_length=4, num_layers=2, num_heads=2
    )
    assert np.allclose(hm_priors[1], qk[1], atol=1e-14, rtol=0.0)

    causal = make_mask(CausalMaskConfig(), sequence_length=4)
    raw = np.where(
        causal[None, None, :, :],
        np.arange(1, 2 * 2 * 4 * 4 + 1, dtype=np.float64).reshape(2, 2, 4, 4),
        0.0,
    )
    probs = _row_normalize(raw)
    aggregated = aggregate_measured_attention(
        head_attention=probs[0],
        mask=causal,
        head_weights=normalize_head_weights(
            attention_cfg.head_weights, num_heads=2, layer_index=0
        ),
    )
    expected_agg = 0.3 * probs[0, 0] + 0.7 * probs[0, 1]
    assert np.allclose(aggregated, expected_agg, atol=1e-14, rtol=0.0)

    kernels = np.array(
        [
            [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.2, 0.3, 0.5]],
            [[1.0, 0.0, 0.0], [0.2, 0.8, 0.0], [0.5, 0.3, 0.2]],
        ],
        dtype=np.float64,
    )
    raw_layer1 = monotonicity.measure_kernel(kernels[1], threshold=1e-6)
    final_layer1 = monotonicity.finalize_row(raw_layer1, layer=1)
    assert int(final_layer1["triple_count"]) == 9
    assert float(final_layer1["literal_violation_rate"]) == pytest.approx(
        1.0 / 9.0, abs=1e-14
    )
    assert float(final_layer1["threshold_conditional_mean"]) == pytest.approx(
        0.3, abs=1e-14
    )
    assert float(final_layer1["threshold_unconditional_mean"]) == pytest.approx(
        0.3 / 9.0, abs=1e-14
    )
    assert float(final_layer1["max_gap"]) == pytest.approx(0.3, abs=1e-14)

    alibi_cfg = RolloutConfig(
        sequence_length=8,
        num_layers=3,
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[0.0]], base_scores=[[0.0]]
            ),
        ),
        lambda_schedule_config=ConstantLambdaScheduleConfig(lambda_const=0.5),
    )
    alibi_kernels = compute_attention_kernels(alibi_cfg, archive=None)
    schedules = {0.8: [0.2, 0.4, 0.6], 1.0: [0.3, 0.5, 0.7], 1.2: [0.4, 0.6, 0.8]}
    for beta, schedule in schedules.items():
        predicted = beta_report.predict_beta_profile(alibi_kernels, schedule=schedule)
        assert np.allclose(
            predicted, np.asarray(EXPECTED_BETA_PROFILES[beta]), atol=1e-14, rtol=0.0
        )
        operator_product = np.eye(8, dtype=np.float64)
        for kernel, weight in zip(alibi_kernels, schedule, strict=True):
            operator_product = (
                add_residual(kernel, attention_weight=weight) @ operator_product
            )
        assert np.allclose(predicted, operator_product[-1], atol=1e-14, rtol=0.0)
