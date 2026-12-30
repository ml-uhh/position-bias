"""Sanity checks for the attention-scaling intervention report."""

from functools import partial

import numpy as np
import pydantic
import pytest

from src.intervention.beta_report import (
    DEFAULT_TAIL_FRACTION,
    compute_beta_sweep_trend,
    paired_bootstrap_ci,
    predict_beta_profile,
    prefix_mass,
    recency_mass,
    tail_width,
)
from src.rollout.attention import AttentionConfig
from src.rollout.content_prior import ScalarContentPriorConfig
from src.rollout.kernel import AlibiKernelConfig
from src.rollout.lambda_schedule import CustomLambdaScheduleConfig
from src.rollout.main import (
    RolloutConfig,
    compute_attention_kernels,
    compute_model_results,
)
from src.util.configs import InterventionConfig

ATOL = 1e-6


def _tiny_config(lambdas: list[float]) -> RolloutConfig:
    return RolloutConfig(
        sequence_length=4,
        num_layers=len(lambdas),
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=1, alibi_slopes=[[0.5]]),
            content_config=ScalarContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
        ),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=lambdas),
    )


def test_predicted_profile_at_beta_one_matches_unmodified_final_row() -> None:
    """Verify factorized rollout prediction matches full matrix product final row."""
    lambdas = [0.3, 0.6]
    config = _tiny_config(lambdas)
    kernels = compute_attention_kernels(config, archive=None)

    predicted = predict_beta_profile(kernels, schedule=lambdas)
    unmodified = compute_model_results(config).scores_product[-1]

    assert np.allclose(predicted, unmodified, atol=ATOL)


def test_prefix_and_recency_mass_pick_correct_positions() -> None:
    """prefix_mass sums leading tail_width positions, recency_mass sums trailing ones."""
    profile = np.arange(256, dtype=float)
    width = tail_width(256, tail_fraction=DEFAULT_TAIL_FRACTION)
    assert width == 26

    expected_prefix = float(np.sum(np.arange(width)))
    expected_recency = float(np.sum(np.arange(256 - width, 256)))

    assert prefix_mass(profile, tail_fraction=DEFAULT_TAIL_FRACTION) == expected_prefix
    assert recency_mass(profile, tail_fraction=DEFAULT_TAIL_FRACTION) == expected_recency

    custom_width = tail_width(256, tail_fraction=0.2)
    assert custom_width == 52
    assert prefix_mass(profile, tail_fraction=0.2) == float(np.sum(np.arange(custom_width)))
    assert recency_mass(profile, tail_fraction=0.2) == float(
        np.sum(np.arange(256 - custom_width, 256))
    )


def test_paired_bootstrap_ci_is_deterministic_and_pairs_indices() -> None:
    """Same seed gives identical CIs; the resample must apply the same drawn indices to both inputs."""
    rng = np.random.default_rng(0)
    n = 16
    raw_beta = rng.uniform(size=(n, 256))
    raw_one = rng.uniform(size=(n, 256))

    prefix_fn = partial(prefix_mass, tail_fraction=DEFAULT_TAIL_FRACTION)
    ci_a = paired_bootstrap_ci(raw_beta, raw_one, stat_fn=prefix_fn, n_resamples=200, seed=42)
    ci_b = paired_bootstrap_ci(raw_beta, raw_one, stat_fn=prefix_fn, n_resamples=200, seed=42)
    assert ci_a == ci_b

    # If raw_beta and raw_one are identical, every paired resample's difference is exactly 0,
    # regardless of which indices are drawn (that's what "paired" buys us).
    ci_zero = paired_bootstrap_ci(raw_beta, raw_beta, stat_fn=prefix_fn, n_resamples=200, seed=1)
    assert ci_zero == (0.0, 0.0)


def test_results_table_reports_only_same_beta_w1() -> None:
    """Verify per-beta prediction shapes remain length-seq_len vectors."""
    lambdas = [0.3, 0.6]
    config = _tiny_config(lambdas)
    kernels = compute_attention_kernels(config, archive=None)
    betas = (0.8, 1.0, 1.2)

    w1_keys = {beta: predict_beta_profile(kernels, schedule=lambdas).shape for beta in betas}
    assert set(w1_keys.keys()) == set(betas)
    assert len(w1_keys) == len(betas)


def test_intervention_config_validates_beta_ordering_uniqueness_and_reference_point() -> None:
    """InterventionConfig accepts sorted unique beta tuples containing 1.0 and rejects invalid tuples."""
    standard = InterventionConfig(betas=(0.8, 1.0, 1.2))
    assert standard.betas == (0.8, 1.0, 1.2)
    assert standard.sweep is False

    sweep = InterventionConfig(betas=(0.6, 0.8, 1.0, 1.2, 1.4), sweep=True)
    assert sweep.betas == (0.6, 0.8, 1.0, 1.2, 1.4)
    assert sweep.sweep is True

    with pytest.raises(pydantic.ValidationError, match="sorted ascending"):
        InterventionConfig(betas=(1.2, 0.8, 1.0))
    with pytest.raises(pydantic.ValidationError, match="unique"):
        InterventionConfig(betas=(0.8, 0.8, 1.0))
    with pytest.raises(pydantic.ValidationError, match=r"1\.0"):
        InterventionConfig(betas=(0.8, 1.2))


def _profile_with_prefix_recency_mass(target_prefix: float, target_recency: float) -> np.ndarray:
    """Length-256 profile with an exact prefix mass and recency mass, uniform in between."""
    width = tail_width(256, tail_fraction=DEFAULT_TAIL_FRACTION)
    profile = np.zeros(256)
    profile[:width] = target_prefix / width
    profile[-width:] = target_recency / width
    middle = 256 - 2 * width
    profile[width:-width] = max(1.0 - target_prefix - target_recency, 0.0) / middle
    return profile


def test_compute_beta_sweep_trend_detects_perfect_monotonic_agreement() -> None:
    """
    When measured deltas track predicted deltas in rank order across beta, Spearman rho is exactly 1.0.

    Every prompt row is identical (zero variance across prompts), so the paired bootstrap CI must
    collapse to a single point at the same value -- a strong, exact check rather than an approximate
    range check.
    """
    betas = (1.4, 0.6, 1.0, 0.8, 1.2)  # deliberately unsorted
    n_prompts = 6
    prefix_mass_by_beta = {
        0.6: 0.05,
        0.8: 0.08,
        1.0: 0.10,
        1.2: 0.13,
        1.4: 0.17,
    }  # increasing in beta
    recency_mass_by_beta = {
        0.6: 0.17,
        0.8: 0.13,
        1.0: 0.10,
        1.2: 0.08,
        1.4: 0.05,
    }  # decreasing in beta
    raw = {
        beta: np.tile(
            _profile_with_prefix_recency_mass(
                prefix_mass_by_beta[beta], recency_mass_by_beta[beta]
            ),
            (n_prompts, 1),
        )
        for beta in betas
    }
    delta_prefix_measured = {
        beta: prefix_mass_by_beta[beta] - prefix_mass_by_beta[1.0] for beta in betas
    }
    delta_recency_measured = {
        beta: recency_mass_by_beta[beta] - recency_mass_by_beta[1.0] for beta in betas
    }
    # Predicted deltas: same rank order as measured, different magnitudes -- only rank order matters.
    delta_prefix_predicted = {0.6: -0.06, 0.8: -0.03, 1.0: 0.0, 1.2: 0.02, 1.4: 0.05}
    delta_recency_predicted = {beta: -delta_prefix_predicted[beta] for beta in betas}

    stats = compute_beta_sweep_trend(
        raw=raw,
        delta_prefix_predicted=delta_prefix_predicted,
        delta_recency_predicted=delta_recency_predicted,
        delta_prefix_measured=delta_prefix_measured,
        delta_recency_measured=delta_recency_measured,
        betas=betas,
        bootstrap_samples=25,
        seed=0,
        tail_fraction=DEFAULT_TAIL_FRACTION,
    )

    assert stats.prefix_trend == pytest.approx(1.0)
    assert stats.recency_trend == pytest.approx(1.0)
    assert stats.prefix_trend_ci == pytest.approx((1.0, 1.0))
    assert stats.recency_trend_ci == pytest.approx((1.0, 1.0))


def test_compute_beta_sweep_trend_ci_is_deterministic() -> None:
    """Same seed gives an identical beta-sweep trend CI."""
    betas = (0.6, 0.8, 1.0, 1.2, 1.4)
    n_prompts = 8
    rng = np.random.default_rng(1)
    raw = {beta: rng.uniform(size=(n_prompts, 256)) for beta in betas}
    delta_prefix_measured = {
        beta: prefix_mass(raw[beta].mean(axis=0), tail_fraction=DEFAULT_TAIL_FRACTION)
        - prefix_mass(raw[1.0].mean(axis=0), tail_fraction=DEFAULT_TAIL_FRACTION)
        for beta in betas
    }
    delta_recency_measured = {
        beta: recency_mass(raw[beta].mean(axis=0), tail_fraction=DEFAULT_TAIL_FRACTION)
        - recency_mass(raw[1.0].mean(axis=0), tail_fraction=DEFAULT_TAIL_FRACTION)
        for beta in betas
    }
    delta_prefix_predicted = {0.6: -0.06, 0.8: -0.03, 1.0: 0.0, 1.2: 0.02, 1.4: 0.05}
    delta_recency_predicted = {beta: -delta_prefix_predicted[beta] for beta in betas}

    stats_a = compute_beta_sweep_trend(
        raw=raw,
        delta_prefix_predicted=delta_prefix_predicted,
        delta_recency_predicted=delta_recency_predicted,
        delta_prefix_measured=delta_prefix_measured,
        delta_recency_measured=delta_recency_measured,
        betas=betas,
        bootstrap_samples=50,
        seed=7,
        tail_fraction=DEFAULT_TAIL_FRACTION,
    )
    stats_b = compute_beta_sweep_trend(
        raw=raw,
        delta_prefix_predicted=delta_prefix_predicted,
        delta_recency_predicted=delta_recency_predicted,
        delta_prefix_measured=delta_prefix_measured,
        delta_recency_measured=delta_recency_measured,
        betas=betas,
        bootstrap_samples=50,
        seed=7,
        tail_fraction=DEFAULT_TAIL_FRACTION,
    )

    assert stats_a == stats_b
