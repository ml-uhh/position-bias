"""Tests for the norm-Shapley beta-intervention prediction."""

import numpy as np
import pytest
import torch
from transformers import BloomConfig, BloomForCausalLM

from src.empirical.intervention import capture_branch_statistics
from src.intervention.shapley import (
    mean_shapley_schedule,
    shapley_lambdas_from_statistics,
)

_TINY_BLOOM_CONFIG = BloomConfig(
    vocab_size=32,
    hidden_size=16,
    n_layer=3,
    n_head=2,
    pretraining_tp=1,
    slow_but_exact=False,
)


def test_capture_branch_statistics_on_bloom() -> None:
    """Verify Bloom branch statistics shape, finiteness, and non-negative norms."""
    model = BloomForCausalLM(_TINY_BLOOM_CONFIG).eval()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    attention_mask = torch.ones_like(input_ids)

    statistics = capture_branch_statistics(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert statistics.shape == (3, 3)
    assert torch.isfinite(statistics).all()
    assert torch.all(statistics[:, :2] >= 0)


def test_shapley_beta_formula_for_orthogonal_branches() -> None:
    """Check closed-form norm-Shapley values for orthogonal residual and attention branches."""
    statistics = np.asarray([[[1.0, 1.0, 0.0]]], dtype=np.float64)

    at_one = float(shapley_lambdas_from_statistics(statistics, 1.0).item())
    below = float(shapley_lambdas_from_statistics(statistics, 0.5).item())
    above = float(shapley_lambdas_from_statistics(statistics, 2.0).item())

    assert at_one == pytest.approx(0.5)
    assert below == pytest.approx(0.27639320225)
    assert above == pytest.approx(0.72360679775)


def test_shapley_beta_formula_matches_definition() -> None:
    """Check norm-Shapley formula matches the direct vector-norm definition."""
    residual = np.asarray([1.0, -2.0, 0.5], dtype=np.float64)
    attention = np.asarray([-0.25, 0.75, 1.5], dtype=np.float64)
    statistics = np.asarray(
        [
            [
                [
                    float(np.sum(residual * residual)),
                    float(np.sum(attention * attention)),
                    float(np.sum(residual * attention)),
                ]
            ]
        ],
        dtype=np.float64,
    )

    for beta in (0.6, 0.8, 1.0, 1.2, 1.4):
        summed = residual + beta * attention
        sum_norm = float(np.linalg.norm(summed))
        expected = (
            sum_norm
            + beta * float(np.linalg.norm(attention))
            - float(np.linalg.norm(residual))
        ) / (2.0 * sum_norm)
        actual = float(shapley_lambdas_from_statistics(statistics, beta).item())
        assert actual == pytest.approx(expected)


def test_shapley_schedule_is_monotone_and_averages_over_prompts() -> None:
    """Verify mean_shapley_schedule averages across prompts and is monotone in beta."""
    statistics = np.asarray(
        [
            [[4.0, 1.0, 0.5], [1.0, 9.0, -2.0]],
            [[2.0, 3.0, -1.0], [5.0, 2.0, 1.5]],
        ],
        dtype=np.float64,
    )
    low = np.asarray(mean_shapley_schedule(statistics, 0.8), dtype=np.float64)
    reference = np.asarray(mean_shapley_schedule(statistics, 1.0), dtype=np.float64)
    high = np.asarray(mean_shapley_schedule(statistics, 1.2), dtype=np.float64)

    assert np.all(low <= reference)
    assert np.all(reference <= high)
    assert np.all((low >= 0.0) & (high <= 1.0))


def test_shapley_beta_rejects_nonpositive_scale() -> None:
    """Verify non-positive beta scales raise ValueError."""
    statistics = np.ones((1, 1, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="positive"):
        shapley_lambdas_from_statistics(statistics, 0.0)
