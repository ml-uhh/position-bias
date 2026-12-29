"""End-to-end numerical checks across empirical measurements, CPU evaluators, and table rendering."""

import ast
import csv
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
import torch
from transformers import (
    BloomConfig,
    BloomForCausalLM,
    PreTrainedModel,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from src.blankout import evaluate as blankout_evaluate
from src.empirical import main as empirical_main
from src.intervention import beta_report
from src.models.wrap import wrap_attention_layers
from src.rollout import main as rollout_main
from src.rollout.attention import AttentionConfig
from src.rollout.content_prior import ScalarContentPriorConfig
from src.rollout.kernel import AlibiKernelConfig, EmpiricalTransportKernelConfig
from src.rollout.lambda_schedule import CustomLambdaScheduleConfig
from src.util.configs import (
    AttributionMeasurementConfig,
    BlankoutMeasurementConfig,
    EvalConfig,
    ForwardMeasurementConfig,
    HFModelConfig,
    InterventionConfig,
    InterventionMeasurementConfig,
)
from src.util.provenance import read_provenance_metadata
from src.util.pydantic import save_config
from src.visualization import render as render_paper_outputs


class _BlankoutExpected(TypedDict):
    w1_to_blankout: float
    w1_to_matched_gradient: float


class _StabilityExpected(TypedDict):
    mean_kl: float
    top1_unchanged_fraction: float


class _ProfileTrendExpected(TypedDict):
    sign_agreement: float
    sign_agreement_ci: list[float]
    spearman: float
    spearman_ci: list[float]


class _InterventionExpected(TypedDict):
    lambda_schedules: dict[str, list[float]]
    w1: dict[str, float]
    delta_prefix_predicted: dict[str, float]
    delta_recency_predicted: dict[str, float]
    delta_prefix_measured: dict[str, float]
    delta_recency_measured: dict[str, float]
    ci_prefix: dict[str, list[float]]
    ci_recency: dict[str, list[float]]
    baseline_w1: dict[str, float]
    stability: dict[str, _StabilityExpected]
    profile_trend: dict[str, _ProfileTrendExpected]


class _ModelPipelineExpected(TypedDict):
    rollout: dict[str, float]
    approximation: dict[str, float]
    monotonicity: dict[str, float]
    blankout: dict[str, _BlankoutExpected]
    intervention: _InterventionExpected


EXPECTED_PIPELINE_OUTPUTS: dict[str, _ModelPipelineExpected] = {
    "tiny-bloom": {
        "rollout": {
            "attention_only": 0.5236641959698878,
            "fixed_half": 0.27904286589206134,
            "relative_norm": 0.0010279523704102632,
            "norm_shapley": 0.002668174486578442,
        },
        "approximation": {
            "cross_layer": 7.84469596747106e-10,
            "within_layer": 0.0,
            "combined": 7.84469596747106e-10,
        },
        "monotonicity": {
            "threshold_violation_rate": 0.0,
            "threshold_conditional_mean": 0.0,
            "threshold_unconditional_mean": 0.0,
        },
        "blankout": {
            "blankout": {
                "w1_to_blankout": 0.0,
                "w1_to_matched_gradient": 0.004126124957619696,
            },
            "matched_probability_gradient": {
                "w1_to_blankout": 0.004126124957619696,
                "w1_to_matched_gradient": 0.0,
            },
            "attention_only": {
                "w1_to_blankout": 0.5277903209275076,
                "w1_to_matched_gradient": 0.5236641959698878,
            },
            "fixed_half": {
                "w1_to_blankout": 0.2831689908496811,
                "w1_to_matched_gradient": 0.27904286589206134,
            },
            "norm_shapley": {
                "w1_to_blankout": 0.0014579504710412544,
                "w1_to_matched_gradient": 0.002668174486578442,
            },
        },
        "intervention": {
            "lambda_schedules": {
                "0.8": [0.0022261961022133374, 0.0016644544360491335],
                "1.0": [0.002784270563723317, 0.002081953926539167],
                "1.2": [0.003342951040457776, 0.002500006281250797],
            },
            "w1": {
                "0.8": 0.0021405660085938505,
                "1.0": 0.0026681761024197077,
                "1.2": 0.0031927348599732576,
            },
            "delta_prefix_predicted": {
                "0.8": -0.00013495372209577135,
                "1.0": 0.0,
                "1.2": 0.00013514789773667781,
            },
            "delta_recency_predicted": {
                "0.8": 0.0004037719237134363,
                "1.0": 0.0,
                "1.2": -0.0004041953912135021,
            },
            "delta_prefix_measured": {
                "0.8": -0.000482721319842316,
                "1.0": 0.0,
                "1.2": 0.0004807724737345468,
            },
            "delta_recency_measured": {
                "0.8": 0.0011557365371340778,
                "1.0": 0.0,
                "1.2": -0.0011522384998944313,
            },
            "ci_prefix": {
                "0.8": [-0.0004965979047531753, -0.0004668544512039818],
                "1.2": [0.00046532017120789375, 0.0004943326089239769],
            },
            "ci_recency": {
                "0.8": [0.001013086012336295, 0.0013189300994171926],
                "1.2": [-0.001316256970848917, -0.001008415417267483],
            },
            "baseline_w1": {
                "First-token": 0.9958604180631958,
                "Identity/last-token": 0.0041395819368041445,
                "Uniform": 0.49586041806319586,
                "Attention-only (lambda_t=1)": 0.5236641959698878,
            },
            "stability": {
                "0.8": {"mean_kl": -4.6160835154296365e-08, "top1_unchanged_fraction": 1.0},
                "1.2": {"mean_kl": 1.030477392305329e-07, "top1_unchanged_fraction": 1.0},
            },
            "profile_trend": {
                "0.8": {
                    "sign_agreement": 1.0,
                    "sign_agreement_ci": [1.0, 1.0],
                    "spearman": 0.6,
                    "spearman_ci": [0.3714285714285715, 0.8285714285714287],
                },
                "1.2": {
                    "sign_agreement": 1.0,
                    "sign_agreement_ci": [1.0, 1.0],
                    "spearman": 0.6,
                    "spearman_ci": [0.3714285714285715, 0.8285714285714287],
                },
            },
        },
    },
    "tiny-qwen2": {
        "rollout": {
            "attention_only": 0.5239322574171291,
            "fixed_half": 0.2143619742583604,
            "relative_norm": 0.041571041416667946,
            "norm_shapley": 0.07492396470645447,
        },
        "approximation": {
            "cross_layer": 0.00031218077072885515,
            "within_layer": 0.000854810936247001,
            "combined": 0.0006730126319241109,
        },
        "monotonicity": {
            "threshold_violation_rate": 0.03333333333333333,
            "threshold_conditional_mean": 0.032132877657810845,
            "threshold_unconditional_mean": 0.0010710959219270282,
        },
        "blankout": {
            "blankout": {
                "w1_to_blankout": 0.0,
                "w1_to_matched_gradient": 0.12107561319694046,
            },
            "matched_probability_gradient": {
                "w1_to_blankout": 0.12107561319694046,
                "w1_to_matched_gradient": 0.0,
            },
            "attention_only": {
                "w1_to_blankout": 0.6450078706140696,
                "w1_to_matched_gradient": 0.5239322574171291,
            },
            "fixed_half": {
                "w1_to_blankout": 0.33543758745530083,
                "w1_to_matched_gradient": 0.2143619742583604,
            },
            "norm_shapley": {
                "w1_to_blankout": 0.04615164849048599,
                "w1_to_matched_gradient": 0.07492396470645447,
            },
        },
        "intervention": {
            "lambda_schedules": {
                "0.8": [0.07589861808881539, 0.09343389485345799],
                "1.0": [0.09593175748401633, 0.11701461528318391],
                "1.2": [0.11621479903041586, 0.14046556407526528],
            },
            "w1": {
                "0.8": 0.06701665512958062,
                "1.0": 0.07492395835257615,
                "1.2": 0.08079168952302096,
            },
            "delta_prefix_predicted": {
                "0.8": -0.012917922233435866,
                "1.0": 0.0,
                "1.2": 0.01293958199299726,
            },
            "delta_recency_predicted": {
                "0.8": 0.020879610097105705,
                "1.0": 0.0,
                "1.2": -0.020773466218574566,
            },
            "delta_prefix_measured": {
                "0.8": -0.01810786991243088,
                "1.0": 0.0,
                "1.2": 0.016761117672684803,
            },
            "delta_recency_measured": {
                "0.8": 0.0332435314597711,
                "1.0": 0.0,
                "1.2": -0.03024210704259378,
            },
            "ci_prefix": {
                "0.8": [-0.019384796104051694, -0.016910169907183942],
                "1.2": [0.015354800415753656, 0.01830938842584287],
            },
            "ci_recency": {
                "0.8": [0.03314280970573347, 0.0332435314597711],
                "1.2": [-0.030528295006195916, -0.029855104264600474],
            },
            "baseline_w1": {
                "First-token": 0.8376541710826355,
                "Identity/last-token": 0.1623458289173644,
                "Uniform": 0.33765417108263557,
                "Attention-only (lambda_t=1)": 0.5239322574171291,
            },
            "stability": {
                "0.8": {"mean_kl": 3.030772859347053e-06, "top1_unchanged_fraction": 1.0},
                "1.2": {"mean_kl": 2.92422078018717e-06, "top1_unchanged_fraction": 1.0},
            },
            "profile_trend": {
                "0.8": {
                    "sign_agreement": 1.0,
                    "sign_agreement_ci": [1.0, 1.0],
                    "spearman": 0.3714285714285715,
                    "spearman_ci": [0.028571428571428574, 0.6],
                },
                "1.2": {
                    "sign_agreement": 1.0,
                    "sign_agreement_ci": [1.0, 1.0],
                    "spearman": 0.6,
                    "spearman_ci": [0.028571428571428574, 0.6],
                },
            },
        },
    },
}


def _build_tiny_model(arch: str) -> PreTrainedModel:
    torch.manual_seed(29)
    model: PreTrainedModel
    if arch == "bloom":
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
    else:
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
    model = model.eval()
    model.requires_grad_(requires_grad=False)
    model.config.use_cache = False
    return model


def _sample_unbatched() -> list[dict[str, torch.Tensor]]:
    return [
        {
            "input_ids": torch.tensor([1, 2, 3, 4, 5, 6]),
            "attention_mask": torch.ones(6, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([2, 3, 4, 5, 6, 7]),
            "attention_mask": torch.ones(6, dtype=torch.long),
        },
    ]


def _run_tiny_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    results = tmp_path / "results"
    output = tmp_path / "paper_outputs"
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _cfg, _tok: _sample_unbatched(),
    )
    icfg_path = tmp_path / "intervention.yaml"
    save_config(
        icfg_path,
        InterventionConfig(
            num_prompts=2,
            betas=(0.8, 1.0, 1.2),
            bootstrap_samples=25,
            tail_fraction=0.25,
            seed=42,
        ),
    )

    for arch, model_name, family, mode in (
        ("bloom", "tiny-bloom", "alibi", "alibi_attention"),
        ("qwen2", "tiny-qwen2", "rope", "rope_transport"),
    ):
        model = _build_tiny_model(arch)
        if arch == "qwen2":
            wrap_attention_layers(model, sequence_length=6)
        monkeypatch.setattr(
            empirical_main,
            "load_causal_lm",
            lambda _cfg, _m=model, **_kw: (_m, object()),
        )

        run_dir = results / "fineweb-edu" / "256" / model_name
        eval_cfg = EvalConfig(
            batch_size=1,
            num_batches=2,
            sequence_length=6,
            save_path=run_dir,
            hf_model_config=HFModelConfig(model_id=f"tiny/{arch}"),
            forward_config=ForwardMeasurementConfig(mode=mode, query_chunk_size=2),
            attribution_config=AttributionMeasurementConfig(),
            blankout_config=BlankoutMeasurementConfig(num_samples=2, position_batch_size=3),
            intervention_config=InterventionMeasurementConfig(num_prompts=2, betas=(0.8, 1.0, 1.2)),
        )
        assert empirical_main.run_empirical(eval_cfg, seed=42, checkpoint_every=1, no_resume=True)

        if family == "alibi":
            rollout_cfg = rollout_main.RolloutConfig(
                sequence_length=6,
                num_layers=2,
                kernel_config=AlibiKernelConfig(
                    attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
                    content_config=ScalarContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
                ),
                lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
            )
        else:
            rollout_cfg = rollout_main.RolloutConfig(
                sequence_length=6,
                num_layers=2,
                kernel_config=EmpiricalTransportKernelConfig(),
            )
        rollout_cfg_path = tmp_path / f"{model_name}_rollout.yaml"
        save_config(rollout_cfg_path, rollout_cfg)

        rollout_main.evaluate_command(rollout_config=rollout_cfg_path, run_dir=run_dir)
        rollout_main.monotonicity_command(
            profiles=run_dir / "forward" / "forward_stats.npz",
            output=run_dir / "monotonicity" / "monotonicity.csv",
        )
        blankout_evaluate.main(run_dir=run_dir)

        if family == "alibi":
            beta_report.main(
                root=run_dir / "intervention",
                intervention_config=icfg_path,
                baseline_rollout_config=rollout_cfg_path,
            )
        else:
            beta_report.main(
                root=run_dir / "intervention",
                intervention_config=icfg_path,
                kernel_npz=run_dir / "forward" / "forward_stats.npz",
            )

        context_attr_dir = results / "wikipedia" / "2048" / model_name / "attribution"
        context_attr_dir.mkdir(parents=True, exist_ok=True)
        np.save(
            context_attr_dir / "output_prob_input_grad_l2_mean.npy",
            np.array([0.3, 0.2, 0.5, 0.1, 0.2, 0.4]),
        )

    render_cfg = render_paper_outputs.PaperRenderConfig(
        models={
            "tiny-bloom": render_paper_outputs.PaperModelMetadata(
                family="alibi",
                parameters="7B",
                depth=2,
            ),
            "tiny-qwen2": render_paper_outputs.PaperModelMetadata(
                family="rope",
                parameters="7B",
                depth=2,
            ),
        },
        main_datasets=["fineweb-edu"],
        context_datasets=["wikipedia"],
        intervention_models=["tiny-bloom", "tiny-qwen2"],
    )
    render_cfg_path = tmp_path / "render.yaml"
    save_config(render_cfg_path, render_cfg)
    render_paper_outputs.main(results_dir=results, output_dir=output, config_path=render_cfg_path)
    return results, output


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _assert_intervention_matches(
    actual: dict[str, object],
    expected: _InterventionExpected,
) -> None:
    schedules = actual["lambda_schedules"]
    assert isinstance(schedules, dict)
    for beta_key, values in expected["lambda_schedules"].items():
        assert np.allclose(schedules[beta_key], values, atol=1e-12)

    for field in (
        "w1",
        "delta_prefix_predicted",
        "delta_recency_predicted",
        "delta_prefix_measured",
        "delta_recency_measured",
        "baseline_w1",
    ):
        actual_map = actual[field]
        expected_map = expected[field]
        assert isinstance(actual_map, dict)
        for key, value in expected_map.items():
            assert float(actual_map[key]) == pytest.approx(value, abs=1e-12)

    for field in ("ci_prefix", "ci_recency"):
        actual_map = actual[field]
        expected_map = expected[field]
        assert isinstance(actual_map, dict)
        for key, bounds in expected_map.items():
            assert np.allclose(actual_map[key], bounds, atol=1e-12)

    actual_stability = actual["stability"]
    assert isinstance(actual_stability, dict)
    for beta_key, stability_expected in expected["stability"].items():
        assert float(actual_stability[beta_key]["mean_kl"]) == pytest.approx(
            stability_expected["mean_kl"],
            abs=1e-6,
        )
        assert float(actual_stability[beta_key]["top1_unchanged_fraction"]) == pytest.approx(
            stability_expected["top1_unchanged_fraction"],
            abs=1e-12,
        )

    actual_trend = actual["profile_trend"]
    assert isinstance(actual_trend, dict)
    for beta_key, trend_expected in expected["profile_trend"].items():
        assert float(actual_trend[beta_key]["sign_agreement"]) == pytest.approx(
            trend_expected["sign_agreement"],
            abs=1e-12,
        )
        assert np.allclose(
            actual_trend[beta_key]["sign_agreement_ci"],
            trend_expected["sign_agreement_ci"],
            atol=1e-12,
        )
        assert float(actual_trend[beta_key]["spearman"]) == pytest.approx(
            trend_expected["spearman"],
            abs=1e-12,
        )
        assert np.allclose(
            actual_trend[beta_key]["spearman_ci"],
            trend_expected["spearman_ci"],
            atol=1e-12,
        )


def _assert_stage_provenance_and_arrays(results: Path) -> None:
    for model_name, model_id in (("tiny-bloom", "tiny/bloom"), ("tiny-qwen2", "tiny/qwen2")):
        run_dir = results / "fineweb-edu" / "256" / model_name
        stage_dirs = [
            (run_dir / "forward", "forward"),
            (run_dir / "attribution", "attribution"),
            (run_dir / "blankout", "blankout"),
            (run_dir / "intervention", "intervention"),
            (run_dir / "intervention" / "beta_0.8", "intervention_beta"),
            (run_dir / "intervention" / "beta_1.0", "intervention_beta"),
            (run_dir / "intervention" / "beta_1.2", "intervention_beta"),
        ]
        for stage_dir, stage_name in stage_dirs:
            metadata = read_provenance_metadata(stage_dir / "run_meta.json")
            assert metadata.stage == stage_name
            assert metadata.completed is True
            assert metadata.model_id == model_id
            assert metadata.sequence_length == 6
            assert metadata.seed == 42
            assert metadata.sample_count == 2
            assert metadata.runtime_seconds >= 0.0
            assert metadata.peak_gpu_memory_bytes >= 0
            assert isinstance(metadata.package_versions, dict)
            assert "torch" in metadata.package_versions
            assert not list(stage_dir.glob("*.pt"))

        for subdir in ("forward", "attribution", "blankout", "rollout", "monotonicity", "intervention"):
            for array_path in (run_dir / subdir).rglob("*"):
                if array_path.suffix == ".npy":
                    np.load(array_path, allow_pickle=False)
                elif array_path.suffix == ".npz":
                    with np.load(array_path, allow_pickle=False) as loaded:
                        assert loaded.files

        with np.load(run_dir / "blankout" / "blankout_profiles.npz", allow_pickle=False) as blank_npz:
            assert set(blank_npz.files) == {
                "blankout",
                "matched_probability_gradient",
                "blankout_raw",
                "probability_gradient_raw",
                "input_ids",
                "target_ids",
                "attention_only",
                "fixed_half",
                "norm_shapley",
            }
        blank_profiles = {row["profile"] for row in _read_csv(run_dir / "blankout" / "metrics.csv")}
        assert blank_profiles == {
            "blankout",
            "matched_probability_gradient",
            "attention_only",
            "fixed_half",
            "norm_shapley",
        }


def _assert_rendered_intervention_tables(tables_dir: Path) -> None:
    intervention_deltas = _read_csv(tables_dir / "intervention_deltas.csv")
    assert len(intervention_deltas) == 4
    for row in intervention_deltas:
        model_expected = EXPECTED_PIPELINE_OUTPUTS[row["model"]]["intervention"]
        beta_key = row["beta"]
        assert float(row["predicted_prefix"]) == pytest.approx(
            model_expected["delta_prefix_predicted"][beta_key] * 100.0,
            abs=1e-10,
        )
        assert float(row["measured_recency"]) == pytest.approx(
            model_expected["delta_recency_measured"][beta_key] * 100.0,
            abs=1e-10,
        )

    intervention_stability = {
        row["model"]: row for row in _read_csv(tables_dir / "intervention_stability.csv")
    }
    assert set(intervention_stability) == set(EXPECTED_PIPELINE_OUTPUTS)
    for model_name, expected in EXPECTED_PIPELINE_OUTPUTS.items():
        for beta_key in ("0.8", "1.2"):
            assert float(intervention_stability[model_name][f"beta_{beta_key}_kl"]) == pytest.approx(
                expected["intervention"]["stability"][beta_key]["mean_kl"],
                abs=1e-6,
            )
            assert float(
                intervention_stability[model_name][f"beta_{beta_key}_top1_pct"],
            ) == pytest.approx(
                expected["intervention"]["stability"][beta_key]["top1_unchanged_fraction"] * 100.0,
                abs=1e-6,
            )


def _assert_rendered_tables(tables_dir: Path) -> None:
    for stem in (
        "models",
        "main_wasserstein_256",
        "wasserstein_256",
        "blankout",
        "approximation_errors",
        "mixing_ablation",
        "monotonicity",
        "intervention_deltas",
        "intervention_stability",
    ):
        assert (tables_dir / f"{stem}.csv").exists()

    main_w256 = {row["model"]: row for row in _read_csv(tables_dir / "main_wasserstein_256.csv")}
    w256 = {row["model"]: row for row in _read_csv(tables_dir / "wasserstein_256.csv")}
    blankout_table = {row["model"]: row for row in _read_csv(tables_dir / "blankout.csv")}
    approx_table = {row["model"]: row for row in _read_csv(tables_dir / "approximation_errors.csv")}
    mixing_table = {row["model"]: row for row in _read_csv(tables_dir / "mixing_ablation.csv")}
    mono_table = {row["model"]: row for row in _read_csv(tables_dir / "monotonicity.csv")}
    for model_name, expected in EXPECTED_PIPELINE_OUTPUTS.items():
        assert float(main_w256[model_name]["norm_shapley"]) == pytest.approx(
            expected["rollout"]["norm_shapley"],
            abs=1e-12,
        )
        assert float(w256[model_name]["fineweb-edu_norm_shapley"]) == pytest.approx(
            expected["rollout"]["norm_shapley"],
            abs=1e-12,
        )
        assert float(blankout_table[model_name]["norm_shapley"]) == pytest.approx(
            expected["blankout"]["norm_shapley"]["w1_to_blankout"],
            abs=1e-12,
        )
        assert float(approx_table[model_name]["fineweb-edu_combined"]) == pytest.approx(
            expected["approximation"]["combined"] * 1e3,
            abs=1e-9,
        )
        assert float(mixing_table[model_name]["relative_norm"]) == pytest.approx(
            expected["rollout"]["relative_norm"],
            abs=1e-12,
        )
        assert float(mono_table[model_name]["violation_rate"]) == pytest.approx(
            expected["monotonicity"]["threshold_violation_rate"],
            abs=1e-12,
        )
    assert "Mean" in blankout_table
    assert "Mean" in mixing_table
    _assert_rendered_intervention_tables(tables_dir)


def test_end_to_end_pipeline_numerical_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact numerical outputs across empirical runs, CPU evaluators, and rendered tables."""
    results, output = _run_tiny_pipeline(tmp_path, monkeypatch)

    for model_name, expected in EXPECTED_PIPELINE_OUTPUTS.items():
        run_dir = results / "fineweb-edu" / "256" / model_name

        rollout_rows = {
            row["variant"]: float(row["wasserstein_normalized"])
            for row in _read_csv(run_dir / "rollout" / "metrics.csv")
            if row["aggregation"] == "mean_field"
        }
        for variant, value in expected["rollout"].items():
            assert rollout_rows[variant] == pytest.approx(value, abs=1e-12)

        approx_row = next(
            row
            for row in _read_csv(run_dir / "rollout" / "approximation_metrics.csv")
            if row["variant"] == "norm_shapley"
        )
        for key, value in expected["approximation"].items():
            assert float(approx_row[key]) == pytest.approx(value, abs=1e-12)

        mono_path = run_dir / "monotonicity" / "monotonicity.csv"
        mono_agg = _read_csv(mono_path)[-1]
        for key, value in expected["monotonicity"].items():
            assert float(mono_agg[key]) == pytest.approx(value, abs=1e-12)

        blankout_rows = {
            row["profile"]: row for row in _read_csv(run_dir / "blankout" / "metrics.csv")
        }
        for profile_name, profile_expected in expected["blankout"].items():
            assert float(blankout_rows[profile_name]["w1_to_blankout"]) == pytest.approx(
                profile_expected["w1_to_blankout"],
                abs=1e-12,
            )
            assert float(blankout_rows[profile_name]["w1_to_matched_gradient"]) == pytest.approx(
                profile_expected["w1_to_matched_gradient"],
                abs=1e-12,
            )

        intv_metrics = json.loads(
            (run_dir / "intervention" / "beta_results_metrics.json").read_text(encoding="utf-8"),
        )
        _assert_intervention_matches(intv_metrics, expected["intervention"])

    _assert_rendered_tables(output / "tables")
    _assert_stage_provenance_and_arrays(results)


def test_cpu_modules_have_no_torch_import() -> None:
    """Verify pure-CPU evaluation and provenance modules avoid importing torch."""
    repo_root = Path(__file__).resolve().parents[1]
    cpu_modules = (
        repo_root / "src" / "intervention" / "shapley.py",
        repo_root / "src" / "intervention" / "beta_report.py",
        repo_root / "src" / "blankout" / "evaluate.py",
        repo_root / "src" / "util" / "logging.py",
        repo_root / "src" / "util" / "profiles.py",
        repo_root / "src" / "util" / "provenance.py",
    )
    for module_path in cpu_modules:
        tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "torch" for alias in node.names), module_path
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] != "torch", module_path


def test_render_ignores_noncanonical_filenames(tmp_path: Path) -> None:
    """Verify table rendering reads only the current monotonicity and intervention paths."""
    config = render_paper_outputs.PaperRenderConfig(
        models={
            "tiny-bloom": render_paper_outputs.PaperModelMetadata(
                family="alibi",
                parameters="7B",
                depth=2,
            ),
            "tiny-qwen2": render_paper_outputs.PaperModelMetadata(
                family="rope",
                parameters="7B",
                depth=2,
            ),
        },
        main_datasets=["fineweb-edu"],
        context_datasets=["wikipedia"],
        intervention_models=["tiny-qwen2"],
    )
    results = tmp_path / "results"
    output = tmp_path / "paper_outputs"

    alibi_root = results / "fineweb-edu" / "256" / "tiny-bloom"
    alibi_root.mkdir(parents=True)
    (alibi_root / "monotonicity.csv").write_text(
        "layer,threshold_violation_rate,threshold_conditional_mean,threshold_unconditional_mean\nall,0.1,0.2,0.02\n",
        encoding="utf-8",
    )
    rope_intv = results / "fineweb-edu" / "256" / "tiny-qwen2" / "intervention"
    rope_intv.mkdir(parents=True)
    (rope_intv / "other_beta_metrics.json").write_text(
        json.dumps(
            {
                "delta_prefix_predicted": {"0.8": -0.02, "1.2": 0.02},
                "delta_prefix_measured": {"0.8": -0.01, "1.2": 0.01},
                "delta_recency_predicted": {"0.8": 0.02, "1.2": -0.02},
                "delta_recency_measured": {"0.8": 0.01, "1.2": -0.01},
                "ci_prefix": {"0.8": [-0.03, 0.0], "1.2": [0.0, 0.03]},
                "ci_recency": {"0.8": [0.0, 0.03], "1.2": [-0.03, 0.0]},
                "stability": {
                    "0.8": {"mean_kl": 0.05, "top1_unchanged_fraction": 0.9},
                    "1.2": {"mean_kl": 0.06, "top1_unchanged_fraction": 0.88},
                },
            },
        ),
        encoding="utf-8",
    )

    render_paper_outputs.render_monotonicity_table(config, results, output)
    render_paper_outputs.render_intervention_tables(config, results, output)
    assert not (output / "tables" / "monotonicity.csv").exists()
    assert not (output / "tables" / "intervention_deltas.csv").exists()
    assert not (output / "tables" / "intervention_stability.csv").exists()
