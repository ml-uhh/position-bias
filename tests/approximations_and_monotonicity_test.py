"""Tests for approximation ladder and kernel monotonicity analyses."""

import csv
from pathlib import Path

import numpy as np
import pytest

from src.rollout import (
    approximations,
    main as rollout_cli,
)
from src.rollout.attention import AttentionConfig
from src.rollout.content_prior import ScalarContentPriorConfig
from src.rollout.kernel import AlibiKernelConfig
from src.rollout.lambda_schedule import ConstantLambdaScheduleConfig
from src.rollout.main import RolloutConfig
from src.util.pydantic import save_config


def test_compute_approximation_ladder_exact_values(tmp_path: Path) -> None:
    """Verify cross-layer, within-layer, and combined W1 values on exact distributions."""
    profiles = {
        "joint": {
            "relative_norm": np.array([0.0, 1.0, 0.0, 0.0]),
            "norm_shapley": np.array([0.25, 0.25, 0.25, 0.25]),
        },
        "input_average": {
            "relative_norm": np.array([1.0, 0.0, 0.0, 0.0]),
            "norm_shapley": np.array([0.25, 0.25, 0.25, 0.25]),
        },
        "mean_field": {
            "relative_norm": np.array([0.0, 0.0, 0.0, 1.0]),
            "norm_shapley": np.array([0.25, 0.25, 0.25, 0.25]),
        },
    }
    rows = approximations.compute_approximation_rows(profiles)
    assert len(rows) == 2
    output_path = tmp_path / "approximation_metrics.csv"
    approximations.save_approximation_csv(rows, output_path=output_path)
    with output_path.open(encoding="utf-8", newline="") as stream:
        saved = {row["variant"]: row for row in csv.DictReader(stream)}

    assert float(saved["relative_norm"]["cross_layer"]) == pytest.approx(
        1.0 / 3.0, abs=1e-12
    )
    assert float(saved["relative_norm"]["within_layer"]) == pytest.approx(
        2.0 / 3.0, abs=1e-12
    )
    assert float(saved["relative_norm"]["combined"]) == pytest.approx(1.0, abs=1e-12)
    assert float(saved["norm_shapley"]["cross_layer"]) == pytest.approx(0.0, abs=1e-12)
    assert float(saved["norm_shapley"]["within_layer"]) == pytest.approx(0.0, abs=1e-12)
    assert float(saved["norm_shapley"]["combined"]) == pytest.approx(0.0, abs=1e-12)


def test_save_approximation_csv_single_variant_and_guards(tmp_path: Path) -> None:
    """Verify single-variant CSV serialization and validation guards on missing data."""
    profiles = {
        "joint": {"norm_shapley": np.array([0.0, 1.0, 0.0, 0.0])},
        "input_average": {"norm_shapley": np.array([1.0, 0.0, 0.0, 0.0])},
        "mean_field": {"norm_shapley": np.array([0.0, 0.0, 1.0, 0.0])},
    }
    rows = approximations.compute_approximation_rows(profiles)
    output_path = tmp_path / "approximation_metrics.csv"
    approximations.save_approximation_csv(rows, output_path=output_path)
    with output_path.open(encoding="utf-8", newline="") as stream:
        loaded = list(csv.DictReader(stream))
    assert len(loaded) == 1
    assert float(loaded[0]["combined"]) == pytest.approx(2.0 / 3.0, abs=1e-12)

    with pytest.raises(ValueError, match="Missing aggregation levels"):
        approximations.compute_approximation_rows({"joint": profiles["joint"]})
    with pytest.raises(ValueError, match="empty approximation-metrics CSV"):
        approximations.save_approximation_csv([], output_path=output_path)


def test_monotonicity_command_monotone_and_violating(tmp_path: Path) -> None:
    """Verify exact zero violations for pure ALiBi and exact counts for a crafted violation."""
    rollout_cfg = RolloutConfig(
        sequence_length=8,
        num_layers=2,
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[0.0]], base_scores=[[0.0]]
            ),
        ),
        lambda_schedule_config=ConstantLambdaScheduleConfig(lambda_const=0.5),
    )
    rollout_path = tmp_path / "alibi.yaml"
    alibi_csv = tmp_path / "alibi_mono.csv"
    save_config(rollout_path, rollout_cfg)

    rollout_cli.monotonicity_command(rollout_config=rollout_path, output=alibi_csv)
    with alibi_csv.open(encoding="utf-8", newline="") as stream:
        alibi_rows = list(csv.DictReader(stream))
    assert alibi_rows[-1]["layer"] == "all"
    assert float(alibi_rows[-1]["literal_violation_rate"]) == 0.0
    assert float(alibi_rows[-1]["threshold_violation_rate"]) == 0.0
    assert float(alibi_rows[-1]["max_gap"]) == 0.0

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
    np.savez(npz_path, mean_transport_kernel=kernels)

    rollout_cli.monotonicity_command(
        profiles=npz_path,
        kernel_key="mean_transport_kernel",
        threshold=1e-6,
        output=out_csv,
    )
    with out_csv.open(encoding="utf-8", newline="") as stream:
        rows = {row["layer"]: row for row in csv.DictReader(stream)}

    assert int(rows["0"]["triple_count"]) == 9
    assert float(rows["0"]["literal_violation_rate"]) == 0.0
    assert int(rows["1"]["triple_count"]) == 9
    assert float(rows["1"]["literal_violation_rate"]) == pytest.approx(
        1.0 / 9.0, abs=1e-12
    )
    assert float(rows["1"]["literal_conditional_mean"]) == pytest.approx(0.3, abs=1e-12)
    assert float(rows["1"]["literal_unconditional_mean"]) == pytest.approx(
        0.3 / 9.0, abs=1e-12
    )
    assert float(rows["1"]["threshold_violation_rate"]) == pytest.approx(
        1.0 / 9.0, abs=1e-12
    )
    assert float(rows["1"]["max_gap"]) == pytest.approx(0.3, abs=1e-12)

    assert int(rows["all"]["triple_count"]) == 18
    assert float(rows["all"]["literal_violation_rate"]) == pytest.approx(
        1.0 / 18.0, abs=1e-12
    )
    assert float(rows["all"]["literal_conditional_mean"]) == pytest.approx(
        0.3, abs=1e-12
    )
    assert float(rows["all"]["literal_unconditional_mean"]) == pytest.approx(
        0.3 / 18.0, abs=1e-12
    )
    assert float(rows["all"]["max_gap"]) == pytest.approx(0.3, abs=1e-12)
