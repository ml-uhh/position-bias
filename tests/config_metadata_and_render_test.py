"""Tests for declarative config metadata, paper render configuration, and import hygiene."""

import ast
import csv
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pydantic
import pytest

from src.intervention import beta_report
from src.rollout.attention import AttentionConfig
from src.rollout.content_prior import ScalarContentPriorConfig
from src.rollout.kernel import AlibiKernelConfig
from src.rollout.lambda_schedule import CustomLambdaScheduleConfig
from src.rollout.main import RolloutConfig, compute_attention_kernels
from src.util.checkpoint import atomic_write_csv, atomic_write_json
from src.util.configs import HFModelConfig, InterventionConfig
from src.util.pydantic import load_config, save_config
from src.visualization import render as render_paper_outputs

EXPECTED_PAPER_MODELS: dict[str, tuple[str, str, int]] = {
    "falcon-rw-7b": ("alibi", "7B", 36),
    "mpt-7b": ("alibi", "7B", 32),
    "mpt-30b": ("alibi", "30B", 48),
    "bloom-7b1": ("alibi", "7.1B", 30),
    "bloom-176b": ("alibi", "176B", 70),
    "qwen2.5-7b": ("rope", "7B", 28),
    "qwen2.5-32b": ("rope", "32B", 64),
    "qwen2.5-72b": ("rope", "72B", 80),
    "qwen3-8b-base": ("rope", "8B", 36),
    "smollm3-3b-base": ("rope", "3B", 36),
}
EXPECTED_MAIN_DATASETS: list[str] = ["fineweb-edu", "dclm-baseline", "wikipedia"]
EXPECTED_CONTEXT_DATASETS: list[str] = ["wikipedia"]
EXPECTED_INTERVENTION_MODELS: list[str] = [
    "bloom-7b1",
    "mpt-7b",
    "falcon-rw-7b",
    "qwen2.5-7b",
    "qwen3-8b-base",
    "smollm3-3b-base",
]
EXPECTED_INTERVENTION_BETAS: tuple[float, ...] = (0.8, 1.2)

EXPECTED_STANDARD_REPORT: dict[str, Any] = {
    "betas": [0.8, 1.0, 1.2],
    "w1": {
        "0.8": 0.37624986487034623,
        "1.0": 0.30720124228507756,
        "1.2": 0.28104870274188826,
    },
    "delta_prefix_predicted": {
        "0.8": -0.011503486982593403,
        "1.0": 0.0,
        "1.2": 0.010691361069965398,
    },
    "delta_recency_predicted": {
        "0.8": 0.051186873551982814,
        "1.0": 0.0,
        "1.2": -0.04418051420081426,
    },
    "delta_prefix_measured": {
        "0.8": 0.03114641198817003,
        "1.0": 0.0,
        "1.2": -0.007946137195283476,
    },
    "delta_recency_measured": {
        "0.8": -0.05762014173671584,
        "1.0": 0.0,
        "1.2": -0.05376606618949206,
    },
    "ci_prefix": {
        "0.8": [-0.010791575087679132, 0.06707147000307652],
        "1.2": [-0.045242640525267185, 0.029939469250779557],
    },
    "ci_recency": {
        "0.8": [-0.164317902357657, 0.04051897958723022],
        "1.2": [-0.13001011896923623, -0.00473162166647589],
    },
    "baseline_w1": {
        "First-token": 0.5069885529201005,
        "Identity/last-token": 0.4930114470798995,
        "Uniform": 0.016373746835703154,
        "Attention-only (lambda_t=1)": 0.038007493269723684,
    },
    "stability": {
        "0.8": {"mean_kl": 0.9209534143513567, "top1_unchanged_fraction": 0.0},
        "1.2": {"mean_kl": 0.7627069012338737, "top1_unchanged_fraction": 0.0},
    },
    "profile_trend": {
        "0.8": {
            "sign_agreement": 0.625,
            "sign_agreement_ci": [0.25, 0.75],
            "spearman": 0.4523809523809524,
            "spearman_ci": [0.0, 0.6190476190476191],
        },
        "1.2": {
            "sign_agreement": 0.5,
            "sign_agreement_ci": [0.25, 0.75],
            "spearman": 0.07142857142857144,
            "spearman_ci": [-0.29047619047619055, 0.4619047619047619],
        },
    },
    "lambda_schedules": {
        "0.8": [0.23059204695983773, 0.3770297135998966],
        "1.0": [0.2848342585440324, 0.4507499589366028],
        "1.2": [0.33560101269464265, 0.5132245936410643],
    },
}

EXPECTED_SWEEP_TREND: dict[str, Any] = {
    "prefix_trend": -0.7,
    "prefix_trend_ci": [-0.7, 0.11999999999999957],
    "recency_trend": 0.39999999999999997,
    "recency_trend_ci": [-0.059999999999999956, 0.9999999999999999],
}


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _populate_synthetic_render_results(results_dir: Path) -> None:
    model_metrics = {
        "falcon-rw-7b": (0.61, 0.59, 0.22, 0.08, 0.01, 0.0, 0.01, 0.1, 0.2, 0.01, 0.02),
        "qwen2.5-7b": (0.63, 0.58, 0.19, 0.09, 0.02, 0.03, 0.04, 0.15, 0.25, 0.02, 0.03),
    }
    for model, values in model_metrics.items():
        attn, fixed, rel, shap, cross, within, comb, lam0, lam1, ci0, ci1 = values
        for dataset, length in (("fineweb-edu", 256), ("wikipedia", 2048)):
            rollout_dir = results_dir / dataset / str(length) / model / "rollout"
            atomic_write_csv(
                rollout_dir / "metrics.csv",
                [
                    {
                        "aggregation": "mean_field",
                        "variant": "attention_only",
                        "wasserstein_normalized": attn,
                    },
                    {
                        "aggregation": "mean_field",
                        "variant": "fixed_half",
                        "wasserstein_normalized": fixed,
                    },
                    {
                        "aggregation": "mean_field",
                        "variant": "relative_norm",
                        "wasserstein_normalized": rel,
                    },
                    {
                        "aggregation": "mean_field",
                        "variant": "norm_shapley",
                        "wasserstein_normalized": shap,
                    },
                ],
            )
            np.savez(
                rollout_dir / "rollout_results.npz",
                allow_pickle=False,
                measured=np.array([0.2, 0.3, 0.5]),
                profile_attention_only=np.array([0.7, 0.2, 0.1]),
                profile_fixed_half=np.array([0.4, 0.3, 0.3]),
                profile_relative_norm=np.array([0.3, 0.3, 0.4]),
                profile_norm_shapley=np.array([0.2, 0.3, 0.5]),
                lambda_norm_shapley=np.array([lam0, lam1]),
                lambda_ci95_norm_shapley=np.array([ci0, ci1]),
            )
            atomic_write_csv(
                rollout_dir / "approximation_metrics.csv",
                [
                    {
                        "variant": "norm_shapley",
                        "cross_layer": cross,
                        "within_layer": within,
                        "combined": comb,
                    },
                ],
            )

        attr_dir = results_dir / "wikipedia" / "2048" / model / "attribution"
        attr_dir.mkdir(parents=True, exist_ok=True)
        np.save(attr_dir / "output_prob_input_grad_l2_mean.npy", np.array([0.3, 0.2, 0.5]))

        atomic_write_csv(
            results_dir / "fineweb-edu" / "256" / model / "blankout" / "metrics.csv",
            [
                {"profile": "attention_only", "w1_to_blankout": 0.6},
                {"profile": "fixed_half", "w1_to_blankout": 0.5},
                {"profile": "norm_shapley", "w1_to_blankout": 0.1},
                {"profile": "matched_probability_gradient", "w1_to_blankout": 0.05},
            ],
        )

        mono_row = {
            "layer": "all",
            "threshold_violation_rate": 0.01,
            "threshold_conditional_mean": 0.02,
            "threshold_unconditional_mean": 0.0002,
        }
        mono_path = (
            results_dir / "fineweb-edu" / "256" / model / "monotonicity" / "monotonicity.csv"
        )
        atomic_write_csv(mono_path, [mono_row])

        atomic_write_json(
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
            results_dir
            / "fineweb-edu"
            / "256"
            / model
            / "intervention"
            / "beta_results_metrics.json",
        )


def _assert_expected_render_tables(output_dir: Path) -> None:
    model_rows = _read_csv_rows(output_dir / "tables" / "models.csv")
    expected_model_rows = [
        {
            "model": name,
            "encoding": "ALiBi" if family == "alibi" else "RoPE",
            "parameters": params,
            "depth": str(depth),
        }
        for name, (family, params, depth) in EXPECTED_PAPER_MODELS.items()
    ]
    assert model_rows == expected_model_rows

    main_w256 = {
        row["model"]: row for row in _read_csv_rows(output_dir / "tables" / "main_wasserstein_256.csv")
    }
    assert float(main_w256["falcon-rw-7b"]["attention_only"]) == pytest.approx(0.61)
    assert float(main_w256["falcon-rw-7b"]["fixed_half"]) == pytest.approx(0.59)
    assert float(main_w256["falcon-rw-7b"]["norm_shapley"]) == pytest.approx(0.08)
    assert float(main_w256["qwen2.5-7b"]["attention_only"]) == pytest.approx(0.63)
    assert float(main_w256["qwen2.5-7b"]["fixed_half"]) == pytest.approx(0.58)
    assert float(main_w256["qwen2.5-7b"]["norm_shapley"]) == pytest.approx(0.09)

    w256 = {row["model"]: row for row in _read_csv_rows(output_dir / "tables" / "wasserstein_256.csv")}
    assert float(w256["falcon-rw-7b"]["fineweb-edu_attention_only"]) == pytest.approx(0.61)
    assert float(w256["falcon-rw-7b"]["fineweb-edu_fixed_half"]) == pytest.approx(0.59)
    assert float(w256["falcon-rw-7b"]["fineweb-edu_norm_shapley"]) == pytest.approx(0.08)
    assert float(w256["qwen2.5-7b"]["fineweb-edu_attention_only"]) == pytest.approx(0.63)
    assert float(w256["qwen2.5-7b"]["fineweb-edu_fixed_half"]) == pytest.approx(0.58)
    assert float(w256["qwen2.5-7b"]["fineweb-edu_norm_shapley"]) == pytest.approx(0.09)

    w2048_list = _read_csv_rows(output_dir / "tables" / "wasserstein_2048.csv")
    assert list(w2048_list[0]) == ["model", "attention_only", "fixed_half", "norm_shapley"]
    w2048 = {row["model"]: row for row in w2048_list}
    assert set(w2048) == {"falcon-rw-7b", "qwen2.5-7b"}
    assert float(w2048["qwen2.5-7b"]["norm_shapley"]) == pytest.approx(0.09)

    blankout_rows = {row["model"]: row for row in _read_csv_rows(output_dir / "tables" / "blankout.csv")}
    assert float(blankout_rows["falcon-rw-7b"]["norm_shapley"]) == pytest.approx(0.1)
    assert float(blankout_rows["qwen2.5-7b"]["blankout_vs_gradient"]) == pytest.approx(0.05)
    assert float(blankout_rows["Mean"]["norm_shapley"]) == pytest.approx(0.1)

    approx_rows = {
        row["model"]: row for row in _read_csv_rows(output_dir / "tables" / "approximation_errors.csv")
    }
    assert float(approx_rows["falcon-rw-7b"]["fineweb-edu_cross_layer"]) == pytest.approx(10.0)
    assert float(approx_rows["qwen2.5-7b"]["fineweb-edu_combined"]) == pytest.approx(40.0)

    mixing_rows = {row["model"]: row for row in _read_csv_rows(output_dir / "tables" / "mixing_ablation.csv")}
    assert float(mixing_rows["falcon-rw-7b"]["relative_norm"]) == pytest.approx(0.22)
    assert float(mixing_rows["qwen2.5-7b"]["relative_norm"]) == pytest.approx(0.19)
    assert float(mixing_rows["Mean"]["relative_norm"]) == pytest.approx(0.205)

    mono_rows = {row["model"]: row for row in _read_csv_rows(output_dir / "tables" / "monotonicity.csv")}
    assert float(mono_rows["falcon-rw-7b"]["violation_rate"]) == pytest.approx(0.01)
    assert float(mono_rows["qwen2.5-7b"]["unconditional_shortfall"]) == pytest.approx(0.0002)

    intv_deltas = _read_csv_rows(output_dir / "tables" / "intervention_deltas.csv")
    assert [(row["model"], float(row["beta"])) for row in intv_deltas] == [
        ("falcon-rw-7b", 0.8),
        ("falcon-rw-7b", 1.2),
        ("qwen2.5-7b", 0.8),
        ("qwen2.5-7b", 1.2),
    ]
    assert float(intv_deltas[0]["predicted_prefix"]) == pytest.approx(-2.0)

    intv_stability = {
        row["model"]: row for row in _read_csv_rows(output_dir / "tables" / "intervention_stability.csv")
    }
    assert float(intv_stability["qwen2.5-7b"]["beta_1.2_top1_pct"]) == pytest.approx(88.0)

    license_rows = _read_csv_rows(output_dir / "tables" / "licenses.csv")
    assert len(license_rows) == 10
    assert license_rows[0]["resource"] == "Falcon"
    assert license_rows[-1]["resource"] == "Wikipedia"


def test_paper_render_outputs_match_expected(tmp_path: Path) -> None:
    """Verify default render execution produces the expected tables and PDF figures."""
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "paper_outputs"
    _populate_synthetic_render_results(results_dir)

    render_paper_outputs.main(results_dir=results_dir, output_dir=output_dir)
    plt.close("all")

    _assert_expected_render_tables(output_dir)

    for rel_path in (
        "figures/profiles/falcon-rw-7b_fineweb-edu_256.pdf",
        "figures/profiles/qwen2.5-7b_fineweb-edu_256.pdf",
        "figures/figure_1_main_profiles.pdf",
        "figures/figure_3_rope_profiles.pdf",
        "figures/figure_4_alibi_lambda.pdf",
        "figures/figure_5_rope_lambda.pdf",
        "figures/figure_6_wikipedia_2048_profiles.pdf",
    ):
        fig_path = output_dir / rel_path
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 0


def _assert_report_metrics_match(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert actual["betas"] == expected["betas"]
    for key in (
        "w1",
        "delta_prefix_predicted",
        "delta_recency_predicted",
        "delta_prefix_measured",
        "delta_recency_measured",
        "baseline_w1",
    ):
        assert set(actual[key]) == set(expected[key])
        for subkey, target in expected[key].items():
            assert actual[key][subkey] == pytest.approx(target, abs=1e-12)
    for key in ("ci_prefix", "ci_recency", "lambda_schedules"):
        assert set(actual[key]) == set(expected[key])
        for subkey, target in expected[key].items():
            assert np.allclose(actual[key][subkey], target, atol=1e-12)
    for beta_key, target in expected["stability"].items():
        assert actual["stability"][beta_key]["mean_kl"] == pytest.approx(target["mean_kl"], abs=1e-12)
        assert actual["stability"][beta_key]["top1_unchanged_fraction"] == pytest.approx(
            target["top1_unchanged_fraction"],
            abs=1e-12,
        )
    for beta_key, target in expected["profile_trend"].items():
        entry = actual["profile_trend"][beta_key]
        assert entry["sign_agreement"] == pytest.approx(target["sign_agreement"], abs=1e-12)
        assert entry["spearman"] == pytest.approx(target["spearman"], abs=1e-12)
        assert np.allclose(entry["sign_agreement_ci"], target["sign_agreement_ci"], atol=1e-12)
        assert np.allclose(entry["spearman_ci"], target["spearman_ci"], atol=1e-12)


def _assert_sweep_trend_matches(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert actual["prefix_trend"] == pytest.approx(expected["prefix_trend"], abs=1e-12)
    assert actual["recency_trend"] == pytest.approx(expected["recency_trend"], abs=1e-12)
    assert np.allclose(actual["prefix_trend_ci"], expected["prefix_trend_ci"], atol=1e-12)
    assert np.allclose(actual["recency_trend_ci"], expected["recency_trend_ci"], atol=1e-12)


def test_beta_report_standard_and_sweep_metrics(tmp_path: Path) -> None:
    """Verify standard YAML-driven beta report metrics and multi-beta sweep trend outputs."""
    seq_len = 8
    betas = (0.6, 0.8, 1.0, 1.2, 1.4)
    rng = np.random.default_rng(17)
    root = tmp_path / "intervention"
    root.mkdir()
    raw_by_beta: dict[float, np.ndarray] = {}
    grad_by_beta: dict[float, np.ndarray] = {}
    for beta in betas:
        beta_dir = root / f"beta_{beta}"
        beta_dir.mkdir()
        raw = rng.uniform(0.1, 1.0, size=(4, seq_len)).astype(np.float64)
        mean = raw.mean(axis=0)
        mean /= mean.sum()
        raw_by_beta[beta] = raw
        grad_by_beta[beta] = mean
        np.savez(
            beta_dir / "beta_outputs.npz",
            allow_pickle=False,
            raw_gradient_profiles=raw,
            gradient_profile=mean,
            final_logits=rng.standard_normal(size=(4, 16)).astype(np.float32),
        )

    stats = np.asarray([[[4.0, 1.0, 0.2], [2.0, 1.5, 0.1]]] * 4, dtype=np.float64)
    branch_stats = root / "baseline_branch_stats.npz"
    np.savez(
        branch_stats,
        allow_pickle=False,
        statistics=stats,
        definition=np.asarray("frobenius_norm_shapley"),
    )

    rollout_cfg = RolloutConfig(
        sequence_length=seq_len,
        num_layers=2,
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
            content_config=ScalarContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
        ),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    rollout_path = tmp_path / "rollout.yaml"
    save_config(rollout_path, rollout_cfg)

    std_cfg_path = tmp_path / "intervention.yaml"
    save_config(
        std_cfg_path,
        InterventionConfig(
            num_prompts=4,
            betas=(0.8, 1.0, 1.2),
            bootstrap_samples=25,
            tail_fraction=0.25,
            seed=11,
        ),
    )
    beta_report.main(
        root=root,
        intervention_config=std_cfg_path,
        baseline_rollout_config=rollout_path,
    )
    std_metrics = json.loads((root / "beta_results_metrics.json").read_text(encoding="utf-8"))
    _assert_report_metrics_match(std_metrics, EXPECTED_STANDARD_REPORT)
    assert std_metrics["beta_sweep_trend"] is None
    assert std_metrics["bootstrap_samples"] == 25
    assert std_metrics["tail_fraction"] == 0.25
    assert std_metrics["seed"] == 11

    kernels = compute_attention_kernels(rollout_cfg, archive=None)
    schedules = beta_report.load_shapley_schedules(branch_stats, betas)
    predicted = {
        beta: beta_report.predict_beta_profile(kernels, schedule=schedules[beta]) for beta in betas
    }
    dp_pred, dr_pred, dp_meas, dr_meas = beta_report.compute_deltas(
        predicted,
        grad_by_beta,
        betas,
        tail_fraction=0.25,
    )
    sweep_stats = beta_report.compute_beta_sweep_trend(
        raw_by_beta,
        dp_pred,
        dr_pred,
        dp_meas,
        delta_recency_measured=dr_meas,
        betas=betas,
        bootstrap_samples=25,
        seed=11,
        tail_fraction=0.25,
    )
    _assert_sweep_trend_matches(sweep_stats.as_dict(), EXPECTED_SWEEP_TREND)

    sweep_cfg_path = tmp_path / "sweep_intervention.yaml"
    save_config(
        sweep_cfg_path,
        InterventionConfig(
            num_prompts=4,
            betas=betas,
            bootstrap_samples=25,
            tail_fraction=0.25,
            seed=11,
            sweep=True,
        ),
    )
    beta_report.main(
        root=root,
        intervention_config=sweep_cfg_path,
        baseline_rollout_config=rollout_path,
    )
    sweep_metrics = json.loads((root / "beta_sweep_results_metrics.json").read_text(encoding="utf-8"))
    assert sweep_metrics["betas"] == list(betas)
    assert sweep_metrics["bootstrap_samples"] == 25
    assert sweep_metrics["tail_fraction"] == 0.25
    assert sweep_metrics["seed"] == 11
    _assert_sweep_trend_matches(sweep_metrics["beta_sweep_trend"], EXPECTED_SWEEP_TREND)


def test_all_pydantic_models_define_field_descriptions() -> None:
    """Every Pydantic model defined under src/ must document all fields with non-empty descriptions."""
    discovered: dict[str, type[pydantic.BaseModel]] = {}
    for path in sorted(Path("src").rglob("*.py")):
        module_name = ".".join(path.with_suffix("").parts)
        module = importlib.import_module(module_name)
        for _name, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, pydantic.BaseModel)
                and obj is not pydantic.BaseModel
                and obj.__module__.startswith("src.")
                and not inspect.isabstract(obj)
            ):
                key = f"{obj.__module__}.{obj.__qualname__}"
                discovered[key] = obj

    assert len(discovered) >= 20
    missing: list[str] = []
    for key, model_cls in sorted(discovered.items()):
        for field_name, field_info in model_cls.model_fields.items():
            if not isinstance(field_info.description, str) or not field_info.description.strip():
                missing.append(f"{key}.{field_name}")
    assert not missing, f"Fields missing non-empty descriptions: {missing}"


def test_hf_model_config_validates_cache_dir_directory_path(tmp_path: Path) -> None:
    """HFModelConfig.cache_dir accepts None or an existing directory and rejects missing paths and files."""
    assert HFModelConfig(model_id="tiny/model", cache_dir=None).cache_dir is None
    assert HFModelConfig(model_id="tiny/model", cache_dir=tmp_path).cache_dir == tmp_path

    with pytest.raises(pydantic.ValidationError):
        HFModelConfig(model_id="tiny/model", cache_dir=tmp_path / "missing_dir")

    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_text("placeholder", encoding="utf-8")
    with pytest.raises(pydantic.ValidationError):
        HFModelConfig(model_id="tiny/model", cache_dir=regular_file)


def test_paper_render_config_yaml_and_validation() -> None:
    """config/render.yaml matches the expected inventory and validates intervention model membership."""
    config = load_config(Path("config/render.yaml"), render_paper_outputs.PaperRenderConfig)
    actual_models = {
        name: (spec.family, spec.parameters, spec.depth)
        for name, spec in config.models.items()
    }
    assert actual_models == EXPECTED_PAPER_MODELS
    assert config.main_datasets == EXPECTED_MAIN_DATASETS
    assert config.context_datasets == EXPECTED_CONTEXT_DATASETS
    assert config.intervention_models == EXPECTED_INTERVENTION_MODELS
    assert config.intervention_betas == EXPECTED_INTERVENTION_BETAS
    assert len(config.licenses) == 10

    with pytest.raises(pydantic.ValidationError, match="non-empty"):
        render_paper_outputs.PaperRenderConfig(
            models={},
            main_datasets=["fineweb-edu"],
            context_datasets=["wikipedia"],
            intervention_models=[],
        )

    with pytest.raises(pydantic.ValidationError, match="unknown model names"):
        render_paper_outputs.PaperRenderConfig(
            models={
                "falcon-rw-7b": render_paper_outputs.PaperModelMetadata(
                    family="alibi",
                    parameters="7B",
                    depth=36,
                ),
            },
            main_datasets=["fineweb-edu"],
            context_datasets=["wikipedia"],
            intervention_models=["nonexistent-model"],
        )


def test_imports_have_no_environment_or_thread_side_effects() -> None:
    """Importing modules under src/ performs zero environment or thread-count mutations."""
    forbidden_attrs = {"environ", "putenv", "set_num_threads"}
    offenders: list[str] = []
    for path in sorted(Path("src").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        assert "MPLCONFIGDIR" not in source, f"Unexpected MPLCONFIGDIR reference in {path}"
        tree = ast.parse(source, filename=str(path))
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Compare)
                and ast.unparse(stmt.test) == "__name__ == '__main__'"
            ):
                continue
            offenders.extend(
                f"{path}:{stmt.lineno}: {node.attr}"
                for node in ast.walk(stmt)
                if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs
            )
    assert not offenders, f"Module-level side effects detected: {offenders}"

    clean_env = {key: value for key, value in os.environ.items() if key != "MPLCONFIGDIR"}
    clean_env["CUDA_VISIBLE_DEVICES"] = ""
    check_script = "import os, src.visualization.render, src.util.configs, src.empirical.main, src.rollout.main, src.intervention.beta_report; assert 'MPLCONFIGDIR' not in os.environ"
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", check_script],
        check=False,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
