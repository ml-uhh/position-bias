"""Tests for paper table and figure rendering helpers and configuration."""

import csv
import json
from pathlib import Path

from matplotlib.collections import PolyCollection
import matplotlib.pyplot as plt
import numpy as np
import pydantic
import pytest

from src.util.checkpoint import atomic_write_csv, atomic_write_json
from src.util.pydantic import load_config, save_config
from src.visualization import render as render_paper_outputs


def _write_rollout_artifacts(
    rollout_dir: Path,
    *,
    scale: float,
    attention_w1: float,
    fixed_w1: float,
    relative_w1: float,
    shapley_w1: float,
) -> None:
    rollout_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(
        rollout_dir / "metrics.csv",
        [
            {
                "aggregation": "input_average",
                "variant": "attention_only",
                "wasserstein_normalized": attention_w1 + 0.05,
            },
            {
                "aggregation": "joint",
                "variant": "norm_shapley",
                "wasserstein_normalized": shapley_w1 + 0.03,
            },
            {
                "aggregation": "mean_field",
                "variant": "attention_only",
                "wasserstein_normalized": attention_w1,
            },
            {
                "aggregation": "mean_field",
                "variant": "fixed_half",
                "wasserstein_normalized": fixed_w1,
            },
            {
                "aggregation": "mean_field",
                "variant": "relative_norm",
                "wasserstein_normalized": relative_w1,
            },
            {
                "aggregation": "mean_field",
                "variant": "norm_shapley",
                "wasserstein_normalized": shapley_w1,
            },
        ],
    )
    np.savez(
        rollout_dir / "rollout_results.npz",
        allow_pickle=False,
        measured=np.array([0.04, 0.01, 0.01, 0.04], dtype=np.float64) * scale,
        profile_attention_only=np.array([0.97, 0.01, 0.01, 0.01], dtype=np.float64)
        * scale,
        profile_fixed_half=np.array([0.60, 0.20, 0.10, 0.10], dtype=np.float64) * scale,
        profile_relative_norm=np.array([0.30, 0.20, 0.20, 0.30], dtype=np.float64)
        * scale,
        profile_norm_shapley=np.array([0.05, 0.01, 0.01, 0.03], dtype=np.float64)
        * scale,
        lambda_norm_shapley=np.array([0.12, 0.24, 0.08], dtype=np.float64),
        lambda_ci95_norm_shapley=np.array([0.01, 0.02, 0.005], dtype=np.float64),
    )
    atomic_write_csv(
        rollout_dir / "approximation_metrics.csv",
        [
            {
                "variant": "norm_shapley",
                "cross_layer": 0.002,
                "within_layer": 0.001,
                "combined": 0.003,
            },
        ],
    )


def test_rollout_profiles_normalizes_and_preserves_schedules(tmp_path: Path) -> None:
    """Profile extraction normalizes arrays under positive scaling and preserves lambda statistics."""
    unscaled_dir = tmp_path / "unscaled"
    scaled_dir = tmp_path / "scaled"
    _write_rollout_artifacts(
        unscaled_dir,
        scale=1.0,
        attention_w1=0.61,
        fixed_w1=0.59,
        relative_w1=0.22,
        shapley_w1=0.08,
    )
    _write_rollout_artifacts(
        scaled_dir,
        scale=7.5,
        attention_w1=0.61,
        fixed_w1=0.59,
        relative_w1=0.22,
        shapley_w1=0.08,
    )

    unscaled = render_paper_outputs.rollout_profiles(unscaled_dir)
    scaled = render_paper_outputs.rollout_profiles(scaled_dir)

    for key in ("measured", "attention_only", "fixed_half", "norm_shapley"):
        assert float(unscaled[key].sum()) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(unscaled[key], scaled[key], atol=1e-12)
    np.testing.assert_allclose(
        unscaled["lambda"],
        np.array([0.12, 0.24, 0.08], dtype=np.float64),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        unscaled["lambda_ci95"],
        np.array([0.01, 0.02, 0.005], dtype=np.float64),
        atol=1e-12,
    )


def test_rollout_metrics_selects_mean_field_aggregation(tmp_path: Path) -> None:
    """Metric extraction selects mean_field normalized W1 distances for all four variants."""
    rollout_dir = tmp_path / "rollout"
    _write_rollout_artifacts(
        rollout_dir,
        scale=1.0,
        attention_w1=0.62,
        fixed_w1=0.58,
        relative_w1=0.21,
        shapley_w1=0.09,
    )

    metrics = render_paper_outputs.rollout_metrics(rollout_dir)

    assert metrics == pytest.approx(
        {
            "attention_only": 0.62,
            "fixed_half": 0.58,
            "relative_norm": 0.21,
            "norm_shapley": 0.09,
        },
        abs=1e-12,
    )


def test_render_config_loads_and_validates_models() -> None:
    """Default render YAML loads cleanly and invalid model definitions raise ValidationError."""
    config = load_config(
        render_paper_outputs.DEFAULT_RENDER_CONFIG_PATH,
        render_paper_outputs.PaperRenderConfig,
    )
    assert len(config.models) == 10
    assert config.main_datasets == ["fineweb-edu", "dclm-baseline", "wikipedia"]
    assert config.context_datasets == ["wikipedia"]
    assert len(config.licenses) == 10

    with pytest.raises(pydantic.ValidationError, match="non-empty"):
        render_paper_outputs.PaperRenderConfig(
            models={},
            main_datasets=["fineweb-edu"],
            context_datasets=["wikipedia"],
            intervention_models=[],
        )

    with pytest.raises(pydantic.ValidationError, match="unknown model"):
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
            intervention_models=["missing-model"],
        )


def test_render_main_writes_tables_and_preserves_dotted_profile_filename(
    tmp_path: Path,
) -> None:
    """Default render CLI writes all eight CSV tables and preserves dotted model names."""
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "paper_outputs"
    model = "qwen2.5-7b"
    config = render_paper_outputs.PaperRenderConfig(
        models={
            model: render_paper_outputs.PaperModelMetadata(
                family="rope",
                parameters="7B",
                depth=28,
            ),
        },
        main_datasets=["fineweb-edu"],
        context_datasets=["wikipedia"],
        intervention_models=[model],
    )

    for dataset, length in (("fineweb-edu", 256), ("wikipedia", 2048)):
        _write_rollout_artifacts(
            results_dir / dataset / str(length) / model / "rollout",
            scale=1.0,
            attention_w1=0.63,
            fixed_w1=0.59,
            relative_w1=0.20,
            shapley_w1=0.11,
        )

    attr_dir = results_dir / "wikipedia" / "2048" / model / "attribution"
    attr_dir.mkdir(parents=True, exist_ok=True)
    np.save(
        attr_dir / "output_prob_input_grad_l2_mean.npy",
        np.array([0.3, 0.2, 0.1, 0.4], dtype=np.float64),
    )

    atomic_write_csv(
        results_dir / "fineweb-edu" / "256" / model / "blankout" / "metrics.csv",
        [
            {"profile": "attention_only", "w1_to_blankout": 0.61},
            {"profile": "fixed_half", "w1_to_blankout": 0.52},
            {"profile": "norm_shapley", "w1_to_blankout": 0.11},
            {"profile": "matched_probability_gradient", "w1_to_blankout": 0.06},
        ],
    )
    atomic_write_csv(
        results_dir
        / "fineweb-edu"
        / "256"
        / model
        / "monotonicity"
        / "monotonicity.csv",
        [
            {
                "layer": "all",
                "threshold_violation_rate": 0.004,
                "threshold_conditional_mean": 0.012,
                "threshold_unconditional_mean": 0.000048,
            },
        ],
    )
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

    config_path = tmp_path / "render.yaml"
    save_config(config_path, config)
    render_paper_outputs.main(
        results_dir=results_dir,
        output_dir=output_dir,
        config_path=config_path,
    )
    plt.close("all")

    for stem in (
        "models",
        "main_wasserstein_256",
        "wasserstein_256",
        "wasserstein_2048",
        "blankout",
        "approximation_errors",
        "mixing_ablation",
        "monotonicity",
        "intervention_deltas",
        "intervention_stability",
    ):
        assert (output_dir / "tables" / f"{stem}.csv").exists()

    with (output_dir / "tables" / "main_wasserstein_256.csv").open(
        encoding="utf-8",
        newline="",
    ) as stream:
        main_rows = list(csv.DictReader(stream))
    assert len(main_rows) == 1
    assert main_rows[0]["model"] == model
    assert float(main_rows[0]["norm_shapley"]) == pytest.approx(0.11, abs=1e-12)

    with (output_dir / "tables" / "wasserstein_256.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["model"] == model
    assert float(rows[0]["fineweb-edu_norm_shapley"]) == pytest.approx(0.11, abs=1e-12)

    intervention_path = (
        results_dir
        / "fineweb-edu"
        / "256"
        / model
        / "intervention"
        / "beta_results_metrics.json"
    )
    assert (
        json.loads(intervention_path.read_text(encoding="utf-8"))["stability"]["0.8"][
            "mean_kl"
        ]
        == 0.05
    )

    assert (
        output_dir / "figures" / "profiles" / "qwen2.5-7b_fineweb-edu_256.pdf"
    ).exists()
    assert not (output_dir / "figures" / "profiles" / "qwen2.pdf").exists()


def test_render_config_validates_figure_rosters_and_families() -> None:
    """Figure rosters validate model membership, positional-encoding family, and fallback order."""
    models = {
        "falcon-rw-7b": render_paper_outputs.PaperModelMetadata(
            family="alibi",
            parameters="7B",
            depth=36,
        ),
        "qwen3-8b-base": render_paper_outputs.PaperModelMetadata(
            family="rope",
            parameters="8B",
            depth=36,
        ),
    }

    with pytest.raises(
        pydantic.ValidationError, match="figure_1_models contains unknown model"
    ):
        render_paper_outputs.PaperRenderConfig(
            models=models,
            main_datasets=["fineweb-edu"],
            context_datasets=["wikipedia"],
            figure_1_models=("missing-model",),
            intervention_models=[],
        )

    with pytest.raises(
        pydantic.ValidationError, match="figure_2_models requires alibi"
    ):
        render_paper_outputs.PaperRenderConfig(
            models=models,
            main_datasets=["fineweb-edu"],
            context_datasets=["wikipedia"],
            figure_2_models=("qwen3-8b-base",),
            intervention_models=[],
        )

    with pytest.raises(pydantic.ValidationError, match="figure_3_models requires rope"):
        render_paper_outputs.PaperRenderConfig(
            models=models,
            main_datasets=["fineweb-edu"],
            context_datasets=["wikipedia"],
            figure_3_models=("falcon-rw-7b",),
            intervention_models=[],
        )

    with pytest.raises(
        pydantic.ValidationError, match="figure_6_alibi_models requires alibi"
    ):
        render_paper_outputs.PaperRenderConfig(
            models=models,
            main_datasets=["fineweb-edu"],
            context_datasets=["wikipedia"],
            figure_6_alibi_models=("qwen3-8b-base",),
            intervention_models=[],
        )

    with pytest.raises(
        pydantic.ValidationError, match="figure_6_rope_models requires rope"
    ):
        render_paper_outputs.PaperRenderConfig(
            models=models,
            main_datasets=["fineweb-edu"],
            context_datasets=["wikipedia"],
            figure_6_rope_models=("falcon-rw-7b",),
            intervention_models=[],
        )

    fallback = render_paper_outputs.PaperRenderConfig(
        models=models,
        main_datasets=["fineweb-edu"],
        context_datasets=["wikipedia"],
        intervention_models=[],
    )
    assert fallback.resolved_figure_1_models == ("falcon-rw-7b", "qwen3-8b-base")
    assert fallback.resolved_figure_2_models == ()
    assert fallback.resolved_figure_3_models == ()
    assert fallback.resolved_figure_6_alibi_models == ("falcon-rw-7b",)
    assert fallback.resolved_figure_6_rope_models == ("qwen3-8b-base",)


def test_build_profile_grid_uses_independent_y_axes_and_zero_based_positions() -> None:
    """Profile grids scale each column independently and plot zero-indexed positions."""
    profiles = {
        "attention_only": np.array([0.97, 0.01, 0.01, 0.01], dtype=np.float64),
        "fixed_half": np.array([0.60, 0.20, 0.10, 0.10], dtype=np.float64),
        "norm_shapley": np.array([0.04, 0.01, 0.01, 0.04], dtype=np.float64),
        "measured": np.array([0.04, 0.01, 0.01, 0.04], dtype=np.float64),
    }
    figure = render_paper_outputs.build_profile_grid_figure(
        rows=[("falcon-rw-7b", profiles), ("qwen3-8b-base", profiles)],
        include_column_captions=True,
    )
    try:
        assert len(figure.axes) == 8
        row_axes = figure.axes[:4]
        assert row_axes[0].get_ylim()[1] > 0.9
        assert row_axes[2].get_ylim()[1] < 0.1
        assert row_axes[3].get_ylim()[1] < 0.1
        for col_index, axis in enumerate(row_axes):
            xdata = np.asarray(axis.lines[0].get_xdata())
            np.testing.assert_array_equal(xdata, np.arange(4))
            expected_ylabel = (
                "$p^{(T)}(j)$" if col_index < 3 else "$\\hat{q}_{\\mathrm{grad}}(j)$"
            )
            assert axis.get_ylabel() == expected_ylabel
        text_labels = [item.get_text() for item in figure.texts]
        assert "falcon-rw-7b" in text_labels
        assert "qwen3-8b-base" in text_labels
        assert any(
            label.startswith("(a) Attention-only rollout") for label in text_labels
        )
        assert any(
            label.startswith("(d) Measured input token") for label in text_labels
        )
    finally:
        plt.close(figure)


def test_build_lambda_grid_shares_unit_y_axis_and_consistent_colors() -> None:
    """Lambda grids share [0, 1] y-axes, zero-indexed layers, CI bands, and per-model colors."""
    model_colors = {"falcon-rw-7b": "#4477AA", "mpt-7b": "#EE6677"}
    entries = [
        (
            "falcon-rw-7b",
            np.array([0.2, 0.4, 0.1], dtype=np.float64),
            np.array([0.02, 0.03, 0.01], dtype=np.float64),
        ),
        (
            "mpt-7b",
            np.array([0.5, 0.2, 0.3], dtype=np.float64),
            np.array([0.01, 0.02, 0.01], dtype=np.float64),
        ),
    ]
    panels = [
        ("FineWeb-Edu", entries),
        ("DCLM-Baseline", entries),
        ("Wikipedia", entries),
    ]
    figure = render_paper_outputs.build_lambda_grid_figure(
        panels=panels,
        model_colors=model_colors,
    )
    try:
        assert len(figure.axes) == 3
        panel_colors: list[list[str]] = []
        for axis in figure.axes:
            assert axis.get_ylim() == pytest.approx((0.0, 1.0), abs=1e-12)
            assert any(
                isinstance(collection, PolyCollection)
                for collection in axis.collections
            )
            colors_here: list[str] = []
            for line in axis.lines:
                np.testing.assert_array_equal(
                    np.asarray(line.get_xdata()), np.arange(3)
                )
                colors_here.append(str(line.get_color()))
            panel_colors.append(colors_here)
        assert panel_colors[0] == panel_colors[1] == panel_colors[2]
        assert panel_colors[0] == ["#4477AA", "#EE6677"]
        text_labels = [item.get_text() for item in figure.texts]
        assert text_labels == ["(a) FineWeb-Edu", "(b) DCLM-Baseline", "(c) Wikipedia"]
    finally:
        plt.close(figure)


def test_build_context_grid_preserves_model_order_and_independent_axes() -> None:
    """Context influence grids label (a)-(j) in row-major order with independent y-axes."""
    config = load_config(
        render_paper_outputs.DEFAULT_RENDER_CONFIG_PATH,
        render_paper_outputs.PaperRenderConfig,
    )
    low_peak = np.array([0.02, 0.01, 0.01, 0.02], dtype=np.float64)
    high_peak = np.array([0.32, 0.02, 0.02, 0.04], dtype=np.float64)
    alibi_row = [
        (model, high_peak if model == "mpt-30b" else low_peak)
        for model in config.resolved_figure_6_alibi_models
    ]
    rope_row = [(model, low_peak) for model in config.resolved_figure_6_rope_models]

    figure = render_paper_outputs.build_context_grid_figure(rows=[alibi_row, rope_row])
    try:
        assert len(figure.axes) == 10
        for axis in figure.axes:
            np.testing.assert_array_equal(
                np.asarray(axis.lines[0].get_xdata()), np.arange(4)
            )
            assert axis.get_ylabel() == "$\\hat{q}_{\\mathrm{grad}}(j)$"
        assert figure.axes[3].get_ylim()[1] > 0.25
        assert figure.axes[0].get_ylim()[1] < 0.05
        captions = [item.get_text() for item in figure.texts]
        expected_models = [
            *config.resolved_figure_6_alibi_models,
            *config.resolved_figure_6_rope_models,
        ]
        expected_captions = [
            f"({chr(ord('a') + index)}) {model}"
            for index, model in enumerate(expected_models)
        ]
        assert captions == expected_captions
    finally:
        plt.close(figure)


@pytest.mark.slow
def test_render_main_emits_all_six_paper_figures_and_handles_partial_subsets(
    tmp_path: Path,
) -> None:
    """Full 10-model results emit Figures 1-6 and partial subsets render available panels cleanly."""
    config = load_config(
        render_paper_outputs.DEFAULT_RENDER_CONFIG_PATH,
        render_paper_outputs.PaperRenderConfig,
    )
    full_results = tmp_path / "full_results"
    full_output = tmp_path / "full_outputs"
    for model in config.models:
        for dataset in config.main_datasets:
            _write_rollout_artifacts(
                full_results / dataset / "256" / model / "rollout",
                scale=1.0,
                attention_w1=0.61,
                fixed_w1=0.59,
                relative_w1=0.22,
                shapley_w1=0.08,
            )
        attr_dir = full_results / "wikipedia" / "2048" / model / "attribution"
        attr_dir.mkdir(parents=True, exist_ok=True)
        np.save(
            attr_dir / "output_prob_input_grad_l2_mean.npy",
            np.array([0.3, 0.1, 0.1, 0.5], dtype=np.float64),
        )

    render_paper_outputs.main(results_dir=full_results, output_dir=full_output)
    plt.close("all")

    for filename in (
        "figure_1_main_profiles.pdf",
        "figure_2_alibi_profiles.pdf",
        "figure_3_rope_profiles.pdf",
        "figure_4_alibi_lambda.pdf",
        "figure_5_rope_lambda.pdf",
        "figure_6_wikipedia_2048_profiles.pdf",
    ):
        fig_path = full_output / "figures" / filename
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 0
    for model in config.models:
        for dataset in config.main_datasets:
            profile_path = (
                full_output / "figures" / "profiles" / f"{model}_{dataset}_256.pdf"
            )
            assert profile_path.is_file()

    partial_results = tmp_path / "partial_results"
    partial_output = tmp_path / "partial_outputs"
    _write_rollout_artifacts(
        partial_results / "fineweb-edu" / "256" / "falcon-rw-7b" / "rollout",
        scale=1.0,
        attention_w1=0.61,
        fixed_w1=0.59,
        relative_w1=0.22,
        shapley_w1=0.08,
    )
    render_paper_outputs.main(results_dir=partial_results, output_dir=partial_output)
    plt.close("all")

    assert (partial_output / "figures" / "figure_1_main_profiles.pdf").is_file()
    assert (partial_output / "figures" / "figure_4_alibi_lambda.pdf").is_file()
    assert not (partial_output / "figures" / "figure_2_alibi_profiles.pdf").exists()
    assert not (partial_output / "figures" / "figure_3_rope_profiles.pdf").exists()
    assert not (partial_output / "figures" / "figure_5_rope_lambda.pdf").exists()
    assert not (
        partial_output / "figures" / "figure_6_wikipedia_2048_profiles.pdf"
    ).exists()
