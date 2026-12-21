"""Characterization tests for approximation ladder and kernel monotonicity analyses."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import analyze_kernel_monotonicity, compute_approximation_ladder
from src.rollout.attention import AttentionConfig
from src.rollout.content_prior import ContentPriorConfig
from src.rollout.lambda_schedule import ConstantLambdaScheduleConfig
from src.rollout.main import ModelConfig
from src.util.pydantic import save_config


def test_compute_approximation_ladder_exact_values(tmp_path: Path) -> None:
    """Verify cross-layer, within-layer, and combined W1 values on exact distributions."""
    aggregations = (
        "Product of corpus-mean kernels",
        "Mean of per-sample rollouts",
        "Separate means",
    )
    variants = ("variant_a", "variant_b")
    metrics_rows = [
        {"aggregation": aggregation, "variant": variant, "wasserstein_normalized": "0.0"}
        for aggregation in aggregations
        for variant in variants
    ]
    with (tmp_path / "forward_source_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["aggregation", "variant", "wasserstein_normalized"])
        writer.writeheader()
        writer.writerows(metrics_rows)

    np.savez(
        tmp_path / "forward_source_profiles.npz",
        # variant_a: joint=[0,1,0,0], input_avg=[1,0,0,0], mean_field=[0,0,0,1]
        profile_0_0=np.array([0.0, 1.0, 0.0, 0.0]),
        profile_1_0=np.array([1.0, 0.0, 0.0, 0.0]),
        profile_2_0=np.array([0.0, 0.0, 0.0, 1.0]),
        # variant_b: identical distributions -> all errors 0
        profile_0_1=np.array([0.25, 0.25, 0.25, 0.25]),
        profile_1_1=np.array([0.25, 0.25, 0.25, 0.25]),
        profile_2_1=np.array([0.25, 0.25, 0.25, 0.25]),
    )

    rows = compute_approximation_ladder.compute(tmp_path)
    assert len(rows) == 2
    with (tmp_path / "approximation_ladder_metrics.csv").open(encoding="utf-8", newline="") as stream:
        saved = {row["variant"]: row for row in csv.DictReader(stream)}

    assert float(saved["variant_a"]["cross_layer"]) == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert float(saved["variant_a"]["within_layer"]) == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert float(saved["variant_a"]["combined"]) == pytest.approx(1.0, abs=1e-12)
    assert float(saved["variant_b"]["cross_layer"]) == pytest.approx(0.0, abs=1e-12)
    assert float(saved["variant_b"]["within_layer"]) == pytest.approx(0.0, abs=1e-12)
    assert float(saved["variant_b"]["combined"]) == pytest.approx(0.0, abs=1e-12)


def test_compute_approximation_ladder_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the CLI entrypoint invokes compute() and writes approximation_ladder_metrics.csv."""
    aggregations = (
        "Product of corpus-mean kernels",
        "Mean of per-sample rollouts",
        "Separate means",
    )
    with (tmp_path / "forward_source_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["aggregation", "variant", "wasserstein_normalized"])
        writer.writeheader()
        for agg in aggregations:
            writer.writerow({"aggregation": agg, "variant": "v0", "wasserstein_normalized": "0.0"})
    np.savez(
        tmp_path / "forward_source_profiles.npz",
        profile_0_0=np.array([0.0, 1.0, 0.0, 0.0]),
        profile_1_0=np.array([1.0, 0.0, 0.0, 0.0]),
        profile_2_0=np.array([0.0, 0.0, 1.0, 0.0]),
    )
    monkeypatch.setattr(sys, "argv", ["compute_approximation_ladder", str(tmp_path)])
    compute_approximation_ladder.main()
    with (tmp_path / "approximation_ladder_metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert float(rows[0]["combined"]) == pytest.approx(2.0 / 3.0, abs=1e-12)


def test_analyze_kernel_monotonicity_monotone_and_violating(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact zero violations for pure ALiBi and exact counts for a crafted violation."""
    rollout_cfg = ModelConfig(
        sequence_length=8,
        num_layers=2,
        attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
        content_config=ContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
        lambda_schedule_config=ConstantLambdaScheduleConfig(lambda_const=0.5),
    )
    rollout_path = tmp_path / "alibi.yaml"
    alibi_csv = tmp_path / "alibi_mono.csv"
    save_config(rollout_path, rollout_cfg)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_kernel_monotonicity",
            "--rollout-config",
            str(rollout_path),
            "--output",
            str(alibi_csv),
        ],
    )
    analyze_kernel_monotonicity.main()
    with alibi_csv.open(encoding="utf-8", newline="") as stream:
        alibi_rows = list(csv.DictReader(stream))
    assert alibi_rows[-1]["layer"] == "all"
    assert float(alibi_rows[-1]["literal_violation_rate"]) == 0.0
    assert float(alibi_rows[-1]["threshold_violation_rate"]) == 0.0
    assert float(alibi_rows[-1]["max_gap"]) == 0.0

    # Layer 0: monotone. Layer 1: cumsum row 2 col 0 (0.5) > row 1 col 0 (0.2) -> single gap 0.3.
    kernels = np.array(
        [
            [
                [1.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.2, 0.3, 0.5],
            ],
            [
                [1.0, 0.0, 0.0],
                [0.2, 0.8, 0.0],
                [0.5, 0.3, 0.2],
            ],
        ],
        dtype=np.float64,
    )
    npz_path = tmp_path / "kernels.npz"
    out_csv = tmp_path / "mono.csv"
    np.savez(npz_path, mean_forward_alti_attention=kernels)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_kernel_monotonicity",
            "--profiles",
            str(npz_path),
            "--kernel-key",
            "mean_forward_alti_attention",
            "--threshold",
            "1e-6",
            "--output",
            str(out_csv),
        ],
    )
    analyze_kernel_monotonicity.main()
    with out_csv.open(encoding="utf-8", newline="") as stream:
        rows = {row["layer"]: row for row in csv.DictReader(stream)}

    # For n=3, row pairs are (0,1), (0,2), (1,2) across 3 columns -> 9 triples per layer.
    assert int(rows["0"]["triple_count"]) == 9
    assert float(rows["0"]["literal_violation_rate"]) == 0.0
    assert int(rows["1"]["triple_count"]) == 9
    assert float(rows["1"]["literal_violation_rate"]) == pytest.approx(1.0 / 9.0, abs=1e-12)
    assert float(rows["1"]["literal_conditional_mean"]) == pytest.approx(0.3, abs=1e-12)
    assert float(rows["1"]["literal_unconditional_mean"]) == pytest.approx(0.3 / 9.0, abs=1e-12)
    assert float(rows["1"]["threshold_violation_rate"]) == pytest.approx(1.0 / 9.0, abs=1e-12)
    assert float(rows["1"]["max_gap"]) == pytest.approx(0.3, abs=1e-12)

    assert int(rows["all"]["triple_count"]) == 18
    assert float(rows["all"]["literal_violation_rate"]) == pytest.approx(1.0 / 18.0, abs=1e-12)
    assert float(rows["all"]["literal_conditional_mean"]) == pytest.approx(0.3, abs=1e-12)
    assert float(rows["all"]["literal_unconditional_mean"]) == pytest.approx(0.3 / 18.0, abs=1e-12)
    assert float(rows["all"]["max_gap"]) == pytest.approx(0.3, abs=1e-12)
