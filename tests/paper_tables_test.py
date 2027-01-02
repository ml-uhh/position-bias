"""Tests for paper table extraction, formatting, scaling, and output schemas."""

from pathlib import Path

import pytest

from src.util.checkpoint import atomic_write_csv, atomic_write_json
from src.util.pydantic import load_config
from src.visualization import render as render_paper_outputs


def test_rollout_metrics_extracts_all_four_mean_field_variants(tmp_path: Path) -> None:
    """Metric extraction returns mean_field W1 values for all four rollout schedules."""
    rollout_dir = tmp_path / "rollout"
    atomic_write_csv(
        rollout_dir / "metrics.csv",
        [
            {
                "aggregation": "input_average",
                "variant": "attention_only",
                "wasserstein_normalized": 0.91,
            },
            {
                "aggregation": "joint",
                "variant": "norm_shapley",
                "wasserstein_normalized": 0.42,
            },
            {
                "aggregation": "mean_field",
                "variant": "attention_only",
                "wasserstein_normalized": 0.66,
            },
            {
                "aggregation": "mean_field",
                "variant": "fixed_half",
                "wasserstein_normalized": 0.63,
            },
            {
                "aggregation": "mean_field",
                "variant": "relative_norm",
                "wasserstein_normalized": 0.19,
            },
            {
                "aggregation": "mean_field",
                "variant": "norm_shapley",
                "wasserstein_normalized": 0.03,
            },
        ],
    )

    metrics = render_paper_outputs.rollout_metrics(rollout_dir)

    assert metrics == pytest.approx(
        {
            "attention_only": 0.66,
            "fixed_half": 0.63,
            "relative_norm": 0.19,
            "norm_shapley": 0.03,
        },
        abs=1e-12,
    )


def test_monotonicity_table_selects_aggregate_row_across_datasets(
    tmp_path: Path,
) -> None:
    """Monotonicity table rendering picks the aggregate row for each model and dataset."""
    config = render_paper_outputs.PaperRenderConfig(
        models={
            "falcon-rw-7b": render_paper_outputs.PaperModelMetadata(
                family="alibi",
                parameters="7B",
                depth=36,
            ),
            "qwen2.5-7b": render_paper_outputs.PaperModelMetadata(
                family="rope",
                parameters="7B",
                depth=28,
            ),
        },
        main_datasets=["fineweb-edu", "wikipedia"],
        context_datasets=[],
        intervention_models=[],
    )
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "paper_outputs"
    expected_entries = [
        ("falcon-rw-7b", "fineweb-edu", 1.0e-6, 2.0e-6, 1.0e-12),
        ("falcon-rw-7b", "wikipedia", 5.0e-7, 1.5e-6, 7.5e-13),
        ("qwen2.5-7b", "fineweb-edu", 0.0042, 8.3e-5, 3.5e-7),
        ("qwen2.5-7b", "wikipedia", 0.0038, 7.1e-5, 2.7e-7),
    ]
    for model, dataset, rate, cond, uncond in expected_entries:
        path = (
            results_dir / dataset / "256" / model / "monotonicity" / "monotonicity.csv"
        )
        atomic_write_csv(
            path,
            [
                {
                    "layer": "0",
                    "threshold_violation_rate": 0.5,
                    "threshold_conditional_mean": 0.5,
                    "threshold_unconditional_mean": 0.25,
                },
                {
                    "layer": "all",
                    "threshold_violation_rate": rate,
                    "threshold_conditional_mean": cond,
                    "threshold_unconditional_mean": uncond,
                },
            ],
        )

    render_paper_outputs.render_monotonicity_table(
        config,
        results_dir=results_dir,
        output_dir=output_dir,
    )

    rows = render_paper_outputs.read_csv(output_dir / "tables" / "monotonicity.csv")
    assert len(rows) == len(expected_entries)
    for row, (model, dataset, rate, cond, uncond) in zip(
        rows, expected_entries, strict=True
    ):
        assert row["model"] == model
        assert row["dataset"] == dataset
        assert float(row["violation_rate"]) == pytest.approx(rate, abs=1e-12)
        assert float(row["conditional_shortfall"]) == pytest.approx(cond, abs=1e-12)
        assert float(row["unconditional_shortfall"]) == pytest.approx(uncond, abs=1e-12)


def test_write_table_skips_empty_rows_and_writes_utf8_csv(tmp_path: Path) -> None:
    """Table writer skips empty row lists and round-trips non-empty rows as UTF-8 CSV."""
    output_dir = tmp_path / "paper_outputs"

    render_paper_outputs.write_table(output_dir, stem="empty", rows=[])
    assert not (output_dir / "tables" / "empty.csv").exists()

    render_paper_outputs.write_table(
        output_dir,
        stem="sample",
        rows=[{"model": "falcon-rw-7b", "score": 0.25}],
    )
    rows = render_paper_outputs.read_csv(output_dir / "tables" / "sample.csv")
    assert rows == [{"model": "falcon-rw-7b", "score": "0.25"}]


def _write_mean_field_metrics(
    rollout_dir: Path,
    *,
    attention_only: float,
    fixed_half: float,
    relative_norm: float,
    norm_shapley: float,
) -> None:
    atomic_write_csv(
        rollout_dir / "metrics.csv",
        [
            {
                "aggregation": "mean_field",
                "variant": "attention_only",
                "wasserstein_normalized": attention_only,
            },
            {
                "aggregation": "mean_field",
                "variant": "fixed_half",
                "wasserstein_normalized": fixed_half,
            },
            {
                "aggregation": "mean_field",
                "variant": "relative_norm",
                "wasserstein_normalized": relative_norm,
            },
            {
                "aggregation": "mean_field",
                "variant": "norm_shapley",
                "wasserstein_normalized": norm_shapley,
            },
        ],
    )


def test_table_1_models_uses_alibi_and_rope_casing(tmp_path: Path) -> None:
    """Model inventory table writes ALiBi and RoPE casing in configured order."""
    config = load_config(
        render_paper_outputs.DEFAULT_RENDER_CONFIG_PATH,
        render_paper_outputs.PaperRenderConfig,
    )
    output_dir = tmp_path / "paper_outputs"

    render_paper_outputs.render_model_table(config, output_dir=output_dir)

    rows = render_paper_outputs.read_csv(output_dir / "tables" / "models.csv")
    assert len(rows) == 10
    assert [row["model"] for row in rows] == list(config.models)
    assert [row["encoding"] for row in rows] == [
        "ALiBi",
        "ALiBi",
        "ALiBi",
        "ALiBi",
        "ALiBi",
        "RoPE",
        "RoPE",
        "RoPE",
        "RoPE",
        "RoPE",
    ]


def test_tables_2_and_3_separate_primary_and_multi_dataset_pivot(
    tmp_path: Path,
) -> None:
    """Primary and multi-dataset rollout tables emit dedicated schemas across datasets."""
    config = render_paper_outputs.PaperRenderConfig(
        models={
            "falcon-rw-7b": render_paper_outputs.PaperModelMetadata(
                family="alibi",
                parameters="7B",
                depth=36,
            ),
            "qwen2.5-7b": render_paper_outputs.PaperModelMetadata(
                family="rope",
                parameters="7B",
                depth=28,
            ),
        },
        main_datasets=["fineweb-edu", "dclm-baseline", "wikipedia"],
        context_datasets=[],
        intervention_models=[],
    )
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "paper_outputs"
    entries = {
        ("falcon-rw-7b", "fineweb-edu"): (0.66, 0.63, 0.19, 0.03),
        ("falcon-rw-7b", "dclm-baseline"): (0.66, 0.64, 0.20, 0.02),
        ("falcon-rw-7b", "wikipedia"): (0.68, 0.65, 0.21, 0.05),
        ("qwen2.5-7b", "fineweb-edu"): (0.63, 0.59, 0.29, 0.12),
        ("qwen2.5-7b", "dclm-baseline"): (0.59, 0.55, 0.30, 0.14),
    }
    for (model, dataset), (attn, fixed, rel, shap) in entries.items():
        _write_mean_field_metrics(
            results_dir / dataset / "256" / model / "rollout",
            attention_only=attn,
            fixed_half=fixed,
            relative_norm=rel,
            norm_shapley=shap,
        )

    render_paper_outputs.render_main_rollout_table(
        config,
        results_dir=results_dir,
        output_dir=output_dir,
    )
    render_paper_outputs.render_rollout_grid_table(
        config,
        results_dir=results_dir,
        output_dir=output_dir,
    )

    main_rows = render_paper_outputs.read_csv(
        output_dir / "tables" / "main_wasserstein_256.csv"
    )
    assert list(main_rows[0]) == [
        "model",
        "attention_only",
        "fixed_half",
        "norm_shapley",
    ]
    assert [row["model"] for row in main_rows] == ["falcon-rw-7b", "qwen2.5-7b"]
    assert float(main_rows[0]["norm_shapley"]) == pytest.approx(0.03, abs=1e-12)
    assert float(main_rows[1]["norm_shapley"]) == pytest.approx(0.12, abs=1e-12)

    grid_rows = render_paper_outputs.read_csv(
        output_dir / "tables" / "wasserstein_256.csv"
    )
    assert list(grid_rows[0]) == [
        "model",
        "fineweb-edu_attention_only",
        "fineweb-edu_fixed_half",
        "fineweb-edu_norm_shapley",
        "dclm-baseline_attention_only",
        "dclm-baseline_fixed_half",
        "dclm-baseline_norm_shapley",
        "wikipedia_attention_only",
        "wikipedia_fixed_half",
        "wikipedia_norm_shapley",
    ]
    assert float(grid_rows[0]["wikipedia_norm_shapley"]) == pytest.approx(
        0.05, abs=1e-12
    )
    assert grid_rows[1]["wikipedia_norm_shapley"] == ""
    assert float(grid_rows[1]["dclm-baseline_norm_shapley"]) == pytest.approx(
        0.14, abs=1e-12
    )


def test_table_4_approximation_errors_pivots_and_scales_to_1e_minus_3(
    tmp_path: Path,
) -> None:
    """Approximation error table pivots across datasets and scales distances by 1e3."""
    config = render_paper_outputs.PaperRenderConfig(
        models={
            "falcon-rw-7b": render_paper_outputs.PaperModelMetadata(
                family="alibi",
                parameters="7B",
                depth=36,
            ),
            "qwen2.5-72b": render_paper_outputs.PaperModelMetadata(
                family="rope",
                parameters="72B",
                depth=80,
            ),
        },
        main_datasets=["fineweb-edu", "dclm-baseline", "wikipedia"],
        context_datasets=[],
        intervention_models=[],
    )
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "paper_outputs"
    entries = {
        ("falcon-rw-7b", "fineweb-edu"): (0.00017, 0.0, 0.00017),
        ("falcon-rw-7b", "dclm-baseline"): (0.00031, 0.0, 0.00031),
        ("falcon-rw-7b", "wikipedia"): (0.00020, 0.0, 0.00020),
        ("qwen2.5-72b", "fineweb-edu"): (0.00001, 0.00001, 0.00001),
        ("qwen2.5-72b", "dclm-baseline"): (0.00525, 0.00105, 0.00613),
        ("qwen2.5-72b", "wikipedia"): (0.00565, 0.00103, 0.00642),
    }
    for (model, dataset), (cross, within, combined) in entries.items():
        atomic_write_csv(
            results_dir
            / dataset
            / "256"
            / model
            / "rollout"
            / "approximation_metrics.csv",
            [
                {
                    "variant": "norm_shapley",
                    "cross_layer": cross,
                    "within_layer": within,
                    "combined": combined,
                },
            ],
        )

    render_paper_outputs.render_approximation_table(
        config,
        results_dir=results_dir,
        output_dir=output_dir,
    )

    rows = render_paper_outputs.read_csv(
        output_dir / "tables" / "approximation_errors.csv"
    )
    by_model = {row["model"]: row for row in rows}
    assert float(by_model["falcon-rw-7b"]["fineweb-edu_cross_layer"]) == pytest.approx(
        0.17,
        abs=1e-12,
    )
    assert float(by_model["falcon-rw-7b"]["fineweb-edu_within_layer"]) == pytest.approx(
        0.0,
        abs=1e-12,
    )
    assert float(by_model["falcon-rw-7b"]["fineweb-edu_combined"]) == pytest.approx(
        0.17,
        abs=1e-12,
    )
    assert float(by_model["qwen2.5-72b"]["wikipedia_cross_layer"]) == pytest.approx(
        5.65,
        abs=1e-12,
    )
    assert float(by_model["qwen2.5-72b"]["wikipedia_within_layer"]) == pytest.approx(
        1.03,
        abs=1e-12,
    )
    assert float(by_model["qwen2.5-72b"]["wikipedia_combined"]) == pytest.approx(
        6.42,
        abs=1e-12,
    )


def test_table_5_context_rollout_adapts_dataset_column(tmp_path: Path) -> None:
    """Long-context rollout table omits dataset for one corpus and keeps it for multiple corpora."""
    models = {
        "qwen2.5-7b": render_paper_outputs.PaperModelMetadata(
            family="rope",
            parameters="7B",
            depth=28,
        ),
    }
    results_dir = tmp_path / "results"
    for dataset, shapley in (("wikipedia", 0.05), ("fineweb-edu", 0.08)):
        _write_mean_field_metrics(
            results_dir / dataset / "2048" / "qwen2.5-7b" / "rollout",
            attention_only=0.72,
            fixed_half=0.55,
            relative_norm=0.22,
            norm_shapley=shapley,
        )

    single_cfg = render_paper_outputs.PaperRenderConfig(
        models=models,
        main_datasets=[],
        context_datasets=["wikipedia"],
        intervention_models=[],
    )
    single_out = tmp_path / "single"
    render_paper_outputs.render_context_rollout_table(
        single_cfg,
        results_dir=results_dir,
        output_dir=single_out,
    )
    single_rows = render_paper_outputs.read_csv(
        single_out / "tables" / "wasserstein_2048.csv"
    )
    assert list(single_rows[0]) == [
        "model",
        "attention_only",
        "fixed_half",
        "norm_shapley",
    ]
    assert float(single_rows[0]["norm_shapley"]) == pytest.approx(0.05, abs=1e-12)

    multi_cfg = render_paper_outputs.PaperRenderConfig(
        models=models,
        main_datasets=[],
        context_datasets=["wikipedia", "fineweb-edu"],
        intervention_models=[],
    )
    multi_out = tmp_path / "multi"
    render_paper_outputs.render_context_rollout_table(
        multi_cfg,
        results_dir=results_dir,
        output_dir=multi_out,
    )
    multi_rows = render_paper_outputs.read_csv(
        multi_out / "tables" / "wasserstein_2048.csv"
    )
    assert list(multi_rows[0]) == [
        "model",
        "dataset",
        "attention_only",
        "fixed_half",
        "norm_shapley",
    ]
    assert [row["dataset"] for row in multi_rows] == ["wikipedia", "fineweb-edu"]


def test_tables_6_and_9_append_exact_mean_row_and_skip_empty(tmp_path: Path) -> None:
    """Blank-out and mixing ablation tables append Mean rows and omit empty outputs."""
    config = render_paper_outputs.PaperRenderConfig(
        models={
            "falcon-rw-7b": render_paper_outputs.PaperModelMetadata(
                family="alibi",
                parameters="7B",
                depth=36,
            ),
            "qwen2.5-7b": render_paper_outputs.PaperModelMetadata(
                family="rope",
                parameters="7B",
                depth=28,
            ),
        },
        main_datasets=["fineweb-edu"],
        context_datasets=[],
        intervention_models=[],
    )
    empty_out = tmp_path / "empty_outputs"
    render_paper_outputs.render_blankout_table(
        config,
        results_dir=tmp_path / "missing",
        output_dir=empty_out,
    )
    render_paper_outputs.render_mixing_table(
        config,
        results_dir=tmp_path / "missing",
        output_dir=empty_out,
    )
    assert not (empty_out / "tables" / "blankout.csv").exists()
    assert not (empty_out / "tables" / "mixing_ablation.csv").exists()

    results_dir = tmp_path / "results"
    for model, attn, fixed, shap, vs_grad in (
        ("falcon-rw-7b", 0.72, 0.69, 0.09, 0.10),
        ("qwen2.5-7b", 0.65, 0.62, 0.09, 0.06),
    ):
        atomic_write_csv(
            results_dir / "fineweb-edu" / "256" / model / "blankout" / "metrics.csv",
            [
                {"profile": "attention_only", "w1_to_blankout": attn},
                {"profile": "fixed_half", "w1_to_blankout": fixed},
                {"profile": "norm_shapley", "w1_to_blankout": shap},
                {"profile": "matched_probability_gradient", "w1_to_blankout": vs_grad},
            ],
        )
    _write_mean_field_metrics(
        results_dir / "fineweb-edu" / "256" / "falcon-rw-7b" / "rollout",
        attention_only=0.66,
        fixed_half=0.63,
        relative_norm=0.19,
        norm_shapley=0.03,
    )
    _write_mean_field_metrics(
        results_dir / "fineweb-edu" / "256" / "qwen2.5-7b" / "rollout",
        attention_only=0.63,
        fixed_half=0.59,
        relative_norm=0.29,
        norm_shapley=0.12,
    )

    output_dir = tmp_path / "paper_outputs"
    render_paper_outputs.render_blankout_table(
        config,
        results_dir=results_dir,
        output_dir=output_dir,
    )
    render_paper_outputs.render_mixing_table(
        config,
        results_dir=results_dir,
        output_dir=output_dir,
    )

    blankout_rows = render_paper_outputs.read_csv(
        output_dir / "tables" / "blankout.csv"
    )
    assert [row["model"] for row in blankout_rows] == [
        "falcon-rw-7b",
        "qwen2.5-7b",
        "Mean",
    ]
    assert float(blankout_rows[-1]["attention_only"]) == pytest.approx(0.685, abs=1e-12)
    assert float(blankout_rows[-1]["fixed_half"]) == pytest.approx(0.655, abs=1e-12)
    assert float(blankout_rows[-1]["norm_shapley"]) == pytest.approx(0.09, abs=1e-12)
    assert float(blankout_rows[-1]["blankout_vs_gradient"]) == pytest.approx(
        0.08, abs=1e-12
    )

    mixing_rows = render_paper_outputs.read_csv(
        output_dir / "tables" / "mixing_ablation.csv"
    )
    assert [row["model"] for row in mixing_rows] == [
        "falcon-rw-7b",
        "qwen2.5-7b",
        "Mean",
    ]
    assert float(mixing_rows[-1]["attention_only"]) == pytest.approx(0.645, abs=1e-12)
    assert float(mixing_rows[-1]["fixed_half"]) == pytest.approx(0.61, abs=1e-12)
    assert float(mixing_rows[-1]["relative_norm"]) == pytest.approx(0.24, abs=1e-12)
    assert float(mixing_rows[-1]["norm_shapley"]) == pytest.approx(0.075, abs=1e-12)


def test_tables_7_and_8_split_percentage_point_deltas_and_pivoted_stability(
    tmp_path: Path,
) -> None:
    """Intervention tables split percentage-point deltas and wide KL/Top-1 stability metrics."""
    config = render_paper_outputs.PaperRenderConfig(
        models={
            "bloom-7b1": render_paper_outputs.PaperModelMetadata(
                family="alibi",
                parameters="7.1B",
                depth=30,
            ),
        },
        main_datasets=["fineweb-edu"],
        context_datasets=[],
        intervention_models=["bloom-7b1"],
        intervention_betas=(0.8, 1.2),
    )
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "paper_outputs"
    atomic_write_json(
        {
            "delta_prefix_predicted": {"0.8": -0.0121, "1.2": 0.0141},
            "delta_prefix_measured": {"0.8": -0.0074, "1.2": 0.0078},
            "delta_recency_predicted": {"0.8": 0.0844, "1.2": -0.0747},
            "delta_recency_measured": {"0.8": 0.0231, "1.2": -0.0212},
            "ci_prefix": {"0.8": [-0.0089, -0.0058], "1.2": [0.0069, 0.0088]},
            "ci_recency": {"0.8": [0.0199, 0.0262], "1.2": [-0.0237, -0.0184]},
            "stability": {
                "0.8": {"mean_kl": 0.03, "top1_unchanged_fraction": 0.91},
                "1.2": {"mean_kl": 0.02, "top1_unchanged_fraction": 0.93},
            },
        },
        results_dir
        / "fineweb-edu"
        / "256"
        / "bloom-7b1"
        / "intervention"
        / "beta_results_metrics.json",
    )

    render_paper_outputs.render_intervention_tables(
        config,
        results_dir=results_dir,
        output_dir=output_dir,
    )

    assert not (output_dir / "tables" / "intervention.csv").exists()

    deltas = render_paper_outputs.read_csv(
        output_dir / "tables" / "intervention_deltas.csv"
    )
    assert len(deltas) == 2
    assert float(deltas[0]["predicted_prefix"]) == pytest.approx(-1.21, abs=1e-12)
    assert float(deltas[0]["measured_prefix"]) == pytest.approx(-0.74, abs=1e-12)
    assert float(deltas[0]["prefix_ci_low"]) == pytest.approx(-0.89, abs=1e-12)
    assert float(deltas[0]["prefix_ci_high"]) == pytest.approx(-0.58, abs=1e-12)
    assert float(deltas[0]["predicted_recency"]) == pytest.approx(8.44, abs=1e-12)
    assert float(deltas[0]["measured_recency"]) == pytest.approx(2.31, abs=1e-12)
    assert float(deltas[1]["predicted_prefix"]) == pytest.approx(1.41, abs=1e-12)
    assert float(deltas[1]["predicted_recency"]) == pytest.approx(-7.47, abs=1e-12)

    stability = render_paper_outputs.read_csv(
        output_dir / "tables" / "intervention_stability.csv"
    )
    assert list(stability[0]) == [
        "model",
        "beta_0.8_kl",
        "beta_0.8_top1_pct",
        "beta_1.2_kl",
        "beta_1.2_top1_pct",
    ]
    assert float(stability[0]["beta_0.8_kl"]) == pytest.approx(0.03, abs=1e-12)
    assert float(stability[0]["beta_0.8_top1_pct"]) == pytest.approx(91.0, abs=1e-12)
    assert float(stability[0]["beta_1.2_kl"]) == pytest.approx(0.02, abs=1e-12)
    assert float(stability[0]["beta_1.2_top1_pct"]) == pytest.approx(93.0, abs=1e-12)


def test_table_10_license_manifest_from_default_render_config(tmp_path: Path) -> None:
    """License manifest table writes all ten entries and skips empty license lists."""
    config = load_config(
        render_paper_outputs.DEFAULT_RENDER_CONFIG_PATH,
        render_paper_outputs.PaperRenderConfig,
    )
    output_dir = tmp_path / "paper_outputs"

    render_paper_outputs.render_license_table(config, output_dir=output_dir)

    rows = render_paper_outputs.read_csv(output_dir / "tables" / "licenses.csv")
    assert len(rows) == 10
    assert list(rows[0]) == ["resource", "kind", "license", "link", "citation"]
    assert sum(row["kind"] == "model" for row in rows) == 7
    assert sum(row["kind"] == "dataset" for row in rows) == 3
    assert all(row["link"].startswith("https://huggingface.co/") for row in rows)

    empty_cfg = render_paper_outputs.PaperRenderConfig(
        models=config.models,
        main_datasets=config.main_datasets,
        context_datasets=config.context_datasets,
        intervention_models=config.intervention_models,
        licenses=(),
    )
    empty_out = tmp_path / "empty_licenses"
    render_paper_outputs.render_license_table(empty_cfg, output_dir=empty_out)
    assert not (empty_out / "tables" / "licenses.csv").exists()
