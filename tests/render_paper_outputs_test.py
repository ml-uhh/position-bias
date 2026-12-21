"""Characterization tests for rendering paper tables and figures from canonical results."""

from collections.abc import Mapping, Sequence
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.util.pydantic import save_config
from src.visualization import render as render_paper_outputs


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_render_paper_outputs_tables_and_figures(tmp_path: Path) -> None:
    """Render all tables and figures from synthetic ALiBi + RoPE canonical results."""
    render_cfg = render_paper_outputs.PaperRenderConfig(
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
        context_datasets=["wikipedia"],
        intervention_models=["falcon-rw-7b", "qwen2.5-7b"],
    )
    results = tmp_path / "results"
    output = tmp_path / "paper_outputs"

    # ALiBi rollout + context
    for dataset, length in (("fineweb-edu", 256), ("wikipedia", 2048)):
        alibi_roll = results / dataset / str(length) / "falcon-rw-7b" / "rollout"
        alibi_roll.mkdir(parents=True)
        _write_csv(
            alibi_roll / "metrics.csv",
            [
                {"variant": "attention_only", "wasserstein_normalized": 0.61},
                {"variant": "fixed_half", "wasserstein_normalized": 0.59},
                {"variant": "original", "wasserstein_normalized": 0.22},
                {"variant": "three_norm_frobenius", "wasserstein_normalized": 0.08},
            ],
        )
        np.savez(
            alibi_roll / "alibi_three_norm_results.npz",
            measured=np.array([0.2, 0.3, 0.5]),
            profile_attention_only=np.array([0.7, 0.2, 0.1]),
            profile_fixed_half=np.array([0.4, 0.3, 0.3]),
            profile_three_norm_frobenius=np.array([0.2, 0.3, 0.5]),
            lambda_three_norm_frobenius=np.array([0.1, 0.2]),
            lambda_ci95_three_norm_frobenius=np.array([0.01, 0.02]),
        )
        _write_csv(
            alibi_roll / "approximation_metrics.csv",
            [
                {"comparison": "input_vs_joint", "wasserstein_normalized": 0.01},
                {"comparison": "joint_vs_mean_field", "wasserstein_normalized": 0.0},
                {"comparison": "input_vs_mean_field", "wasserstein_normalized": 0.01},
            ],
        )

    # RoPE rollout + diagnostic + context
    for dataset, length in (("fineweb-edu", 256), ("wikipedia", 2048)):
        rope_roll = results / dataset / str(length) / "qwen2.5-7b" / "rollout"
        rope_roll.mkdir(parents=True)
        _write_csv(
            rope_roll / "forward_source_metrics.csv",
            [
                {
                    "aggregation": "Separate means",
                    "variant": "Forward ALTI attention only",
                    "wasserstein_normalized": 0.63,
                },
                {
                    "aggregation": "Separate means",
                    "variant": "Forward ALTI attention kernel plus fixed-half lambda",
                    "wasserstein_normalized": 0.58,
                },
                {
                    "aggregation": "Separate means",
                    "variant": "Forward ALTI attention kernel plus three-norm Frobenius lambda",
                    "wasserstein_normalized": 0.09,
                },
            ],
        )
        np.savez(
            rope_roll / "forward_source_profiles.npz",
            variant_names=np.asarray(
                [
                    "Forward ALTI attention kernel plus three-norm Frobenius lambda",
                    "Forward ALTI attention kernel plus fixed-half lambda",
                    "Forward ALTI attention only",
                ],
            ),
            profile_2_0=np.array([0.2, 0.3, 0.5]),
            profile_2_1=np.array([0.4, 0.3, 0.3]),
            profile_2_2=np.array([0.7, 0.2, 0.1]),
            measured=np.array([0.2, 0.3, 0.5]),
            mean_three_norm_lambda=np.array([0.15, 0.25]),
            three_norm_lambda_ci95=np.array([0.02, 0.03]),
        )
        _write_csv(
            rope_roll / "approximation_ladder_metrics.csv",
            [
                {
                    "variant": "Forward ALTI attention kernel plus three-norm Frobenius lambda",
                    "cross_layer": 0.02,
                    "within_layer": 0.03,
                    "combined": 0.04,
                },
            ],
        )

    _write_csv(
        results
        / "fineweb-edu"
        / "256"
        / "qwen2.5-7b"
        / "rollout_diagnostic"
        / "forward_source_metrics.csv",
        [
            {
                "aggregation": "Separate means",
                "variant": "Forward ALTI attention kernel plus measured lambda",
                "wasserstein_normalized": 0.19,
            },
        ],
    )

    # Context attribution profiles
    for model in ("falcon-rw-7b", "qwen2.5-7b"):
        attr_path = results / "wikipedia" / "2048" / model / "attribution"
        attr_path.mkdir(parents=True)
        np.save(attr_path / "output_prob_input_grad_l2_mean.npy", np.array([0.3, 0.2, 0.5]))

    # Blankout metrics
    for model in ("falcon-rw-7b", "qwen2.5-7b"):
        _write_csv(
            results / "fineweb-edu" / "256" / model / "blankout" / "metrics.csv",
            [
                {"profile": "attention_only", "w1_to_blankout": 0.6},
                {"profile": "fixed_half", "w1_to_blankout": 0.5},
                {"profile": "adaptive", "w1_to_blankout": 0.1},
                {"profile": "matched_probability_gradient", "w1_to_blankout": 0.05},
            ],
        )

    # Monotonicity
    mono_row = {
        "layer": "all",
        "threshold_violation_rate": 0.01,
        "threshold_conditional_mean": 0.02,
        "threshold_unconditional_mean": 0.0002,
    }
    _write_csv(results / "fineweb-edu" / "256" / "falcon-rw-7b" / "monotonicity.csv", [mono_row])
    _write_csv(
        results
        / "fineweb-edu"
        / "256"
        / "qwen2.5-7b"
        / "monotonicity"
        / "samples-100"
        / "monotonicity.csv",
        [mono_row],
    )

    # Intervention (both unified and legacy JSON names supported)
    intervention_payload = {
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
    }
    _write_json(
        results / "intervention" / "falcon-rw-7b" / "beta_results_metrics.json",
        intervention_payload,
    )
    _write_json(
        results / "intervention" / "qwen2.5-7b" / "beta_results_metrics.json", intervention_payload
    )

    config_path = tmp_path / "render.yaml"
    save_config(config_path, render_cfg)
    render_paper_outputs.main(results_dir=results, output_dir=output, config_path=config_path)
    plt.close("all")

    for stem in (
        "models",
        "wasserstein_256",
        "wasserstein_2048",
        "blankout",
        "approximation_errors",
        "mixing_ablation",
        "monotonicity",
        "intervention",
    ):
        assert (output / "tables" / f"{stem}.csv").exists()
        assert (output / "tables" / f"{stem}.tex").exists()

    with (output / "tables" / "wasserstein_256.csv").open(encoding="utf-8", newline="") as stream:
        w256 = {row["model"]: row for row in csv.DictReader(stream)}
    assert float(w256["falcon-rw-7b"]["adaptive"]) == pytest.approx(0.08, abs=1e-4)
    assert float(w256["qwen2.5-7b"]["adaptive"]) == pytest.approx(0.09, abs=1e-4)

    with (output / "tables" / "mixing_ablation.csv").open(encoding="utf-8", newline="") as stream:
        mixing = {row["model"]: row for row in csv.DictReader(stream)}
    assert float(mixing["falcon-rw-7b"]["relative_norm"]) == pytest.approx(0.22, abs=1e-4)
    assert float(mixing["qwen2.5-7b"]["relative_norm"]) == pytest.approx(0.19, abs=1e-4)

    for fig_path in (
        output / "figures" / "profiles" / "falcon-rw-7b_fineweb-edu_256.png",
        output / "figures" / "profiles" / "falcon-rw-7b_fineweb-edu_256.pdf",
        output / "figures" / "profiles" / "qwen2.5-7b_fineweb-edu_256.png",
        output / "figures" / "profiles" / "qwen2.5-7b_fineweb-edu_256.pdf",
        output / "figures" / "lambda_alibi_fineweb-edu_256.png",
        output / "figures" / "lambda_rope_fineweb-edu_256.pdf",
        output / "figures" / "gradient_influence_alibi_wikipedia_2048.png",
        output / "figures" / "gradient_influence_rope_wikipedia_2048.pdf",
    ):
        assert fig_path.exists()
    assert not (output / "figures" / "profiles" / "qwen2.pdf").exists()


def test_render_paper_outputs_dotted_model_profile_filename(tmp_path: Path) -> None:
    """Preserve the full dotted model name in rendered profile figure filenames."""
    config = render_paper_outputs.PaperRenderConfig(
        models={
            "qwen2.5-7b": render_paper_outputs.PaperModelMetadata(
                family="rope",
                parameters="7B",
                depth=28,
            ),
        },
        main_datasets=["fineweb-edu"],
        context_datasets=["wikipedia"],
        intervention_models=[],
    )
    results = tmp_path / "results"
    output = tmp_path / "paper_outputs"
    rope_roll = results / "fineweb-edu" / "256" / "qwen2.5-7b" / "rollout"
    rope_roll.mkdir(parents=True)
    np.savez(
        rope_roll / "forward_source_profiles.npz",
        variant_names=np.asarray(
            [
                "Forward ALTI attention kernel plus three-norm Frobenius lambda",
                "Forward ALTI attention kernel plus fixed-half lambda",
                "Forward ALTI attention only",
            ],
        ),
        profile_2_0=np.array([0.2, 0.3, 0.5]),
        profile_2_1=np.array([0.4, 0.3, 0.3]),
        profile_2_2=np.array([0.7, 0.2, 0.1]),
        measured=np.array([0.2, 0.3, 0.5]),
        mean_three_norm_lambda=np.array([0.15, 0.25]),
        three_norm_lambda_ci95=np.array([0.02, 0.03]),
    )

    render_paper_outputs.render_profiles_and_lambdas(config, results, output)
    plt.close("all")

    assert (output / "figures" / "profiles" / "qwen2.5-7b_fineweb-edu_256.pdf").exists()
    assert (output / "figures" / "profiles" / "qwen2.5-7b_fineweb-edu_256.png").exists()
    assert not (output / "figures" / "profiles" / "qwen2.pdf").exists()
