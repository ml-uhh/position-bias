"""Property-based tests for rollout dynamics, stochastic dominance, norm-Shapley weights, and W1 axioms."""

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest
import torch

from src.intervention.shapley import (
    mean_shapley_schedule,
    shapley_lambdas_from_statistics,
)
from src.metrics.metrics import (
    NORM_EPS,
    compute_lambda_variants,
    normalized_wasserstein_1,
    profile_distance_metrics,
)
from src.rollout.attention import (
    AttentionConfig,
    compute_row_softmax,
    make_multihead_attention,
)
from src.rollout.engine import (
    add_residual,
    rollout_last_row,
    rollout_last_rows,
    rollout_matrix,
    rollout_per_layer_last_rows,
    validate_causal_stochastic_matrix,
)
from src.rollout.mask import CausalMaskConfig, SlidingWindowMaskConfig, make_mask
from src.rollout.monotonicity import measure_kernel

_MAX_EXAMPLES = 40
_TOL = 1e-12


def _assert_causal_row_stochastic(matrix: np.ndarray) -> None:
    assert np.all(np.isfinite(matrix))
    assert float(matrix.min()) >= -_TOL
    assert np.allclose(matrix.sum(axis=1), 1.0, atol=_TOL, rtol=0.0)
    upper = np.triu(np.ones(matrix.shape, dtype=bool), k=1)
    if upper.any():
        assert float(np.abs(matrix[upper]).max()) <= _TOL


def _monotone_causal_kernel_from_factors(factors: np.ndarray) -> np.ndarray:
    sequence_length = factors.shape[0]
    cdf = np.ones((sequence_length, sequence_length), dtype=np.float64)
    for row_idx in range(1, sequence_length):
        previous = 0.0
        for col_idx in range(row_idx):
            upper = cdf[row_idx - 1, col_idx]
            value = previous + factors[row_idx, col_idx] * (upper - previous)
            cdf[row_idx, col_idx] = value
            previous = value
    kernel = np.zeros((sequence_length, sequence_length), dtype=np.float64)
    kernel[:, 0] = cdf[:, 0]
    if sequence_length > 1:
        kernel[:, 1:] = np.diff(cdf, axis=1)
    return np.maximum(kernel, 0.0)


@st.composite
def _monotone_causal_kernel_sequences(
    draw: st.DrawFn,
) -> tuple[np.ndarray, np.ndarray]:
    sequence_length = draw(st.integers(min_value=2, max_value=8))
    num_layers = draw(st.integers(min_value=1, max_value=5))
    kernels: list[np.ndarray] = []
    for _ in range(num_layers):
        raw_factors = draw(
            st.lists(
                st.floats(
                    min_value=0.0,
                    max_value=1.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=sequence_length * sequence_length,
                max_size=sequence_length * sequence_length,
            )
        )
        factors = np.asarray(raw_factors, dtype=np.float64).reshape(
            sequence_length, sequence_length
        )
        kernels.append(_monotone_causal_kernel_from_factors(factors))
    lambdas = np.asarray(
        draw(
            st.lists(
                st.floats(
                    min_value=0.0,
                    max_value=1.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=num_layers,
                max_size=num_layers,
            )
        ),
        dtype=np.float64,
    )
    return np.stack(kernels, axis=0), lambdas


@st.composite
def _arbitrary_causal_kernel_sequences(
    draw: st.DrawFn,
) -> tuple[np.ndarray, np.ndarray]:
    sequence_length = draw(st.integers(min_value=2, max_value=8))
    num_layers = draw(st.integers(min_value=1, max_value=5))
    mask = make_mask(CausalMaskConfig(), sequence_length=sequence_length)
    kernels: list[np.ndarray] = []
    for _ in range(num_layers):
        raw_scores = draw(
            st.lists(
                st.floats(
                    min_value=-15.0,
                    max_value=15.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=sequence_length * sequence_length,
                max_size=sequence_length * sequence_length,
            )
        )
        scores = np.asarray(raw_scores, dtype=np.float64).reshape(
            sequence_length, sequence_length
        )
        kernels.append(compute_row_softmax(scores, mask=mask))
    lambdas = np.asarray(
        draw(
            st.lists(
                st.floats(
                    min_value=0.0,
                    max_value=1.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=num_layers,
                max_size=num_layers,
            )
        ),
        dtype=np.float64,
    )
    return np.stack(kernels, axis=0), lambdas


@st.composite
def _positive_profile_triple(
    draw: st.DrawFn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sequence_length = draw(st.integers(min_value=2, max_value=16))
    profiles: list[np.ndarray] = []
    for _ in range(3):
        values = draw(
            st.lists(
                st.floats(
                    min_value=0.0,
                    max_value=10.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=sequence_length,
                max_size=sequence_length,
            ).filter(lambda seq: sum(seq) > 1e-6)
        )
        profiles.append(np.asarray(values, dtype=np.float64))
    return profiles[0], profiles[1], profiles[2]


@st.composite
def _branch_tensors(
    draw: st.DrawFn,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = draw(st.integers(min_value=1, max_value=4))
    sequence_length = draw(st.integers(min_value=1, max_value=6))
    hidden = draw(st.integers(min_value=1, max_value=6))
    element_count = batch_size * sequence_length * hidden
    float_strategy = st.floats(
        min_value=-10.0,
        max_value=10.0,
        allow_nan=False,
        allow_infinity=False,
        width=32,
    )
    residual_vals = draw(
        st.lists(float_strategy, min_size=element_count, max_size=element_count)
    )
    attention_vals = draw(
        st.lists(float_strategy, min_size=element_count, max_size=element_count)
    )
    residual = torch.tensor(residual_vals, dtype=torch.float32).reshape(
        batch_size, sequence_length, hidden
    )
    attention = torch.tensor(attention_vals, dtype=torch.float32).reshape(
        batch_size, sequence_length, hidden
    )
    return residual, attention


@st.composite
def _cauchy_schwarz_statistics(
    draw: st.DrawFn,
) -> tuple[np.ndarray, float, float]:
    num_prompts = draw(st.integers(min_value=1, max_value=4))
    num_layers = draw(st.integers(min_value=1, max_value=4))
    dim = draw(st.integers(min_value=1, max_value=6))
    stats = np.zeros((num_prompts, num_layers, 3), dtype=np.float64)
    vec_strategy = st.lists(
        st.floats(
            min_value=-10.0,
            max_value=10.0,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=dim,
        max_size=dim,
    )
    for prompt_idx in range(num_prompts):
        for layer_idx in range(num_layers):
            residual = np.asarray(draw(vec_strategy), dtype=np.float64)
            attention = np.asarray(draw(vec_strategy), dtype=np.float64)
            stats[prompt_idx, layer_idx, 0] = float(np.dot(residual, residual))
            stats[prompt_idx, layer_idx, 1] = float(np.dot(attention, attention))
            stats[prompt_idx, layer_idx, 2] = float(np.dot(residual, attention))
    beta_low = draw(
        st.floats(
            min_value=0.05,
            max_value=5.0,
            allow_nan=False,
            allow_infinity=False,
        )
    )
    beta_delta = draw(
        st.floats(
            min_value=0.0,
            max_value=5.0,
            allow_nan=False,
            allow_infinity=False,
        )
    )
    return stats, beta_low, beta_low + beta_delta


class TestRowStochasticPreservation:
    """Property checks for causal row-stochastic preservation across rollout operators."""

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(data=st.data())
    def test_masked_softmax_and_multihead_alibi_are_causal_stochastic(
        self, data: st.DataObject
    ) -> None:
        sequence_length = data.draw(st.integers(min_value=2, max_value=10))
        num_heads = data.draw(st.integers(min_value=1, max_value=4))
        use_sliding = data.draw(st.booleans())
        if use_sliding:
            window_size = data.draw(st.integers(min_value=1, max_value=sequence_length))
            mask = make_mask(
                SlidingWindowMaskConfig(window_size=window_size),
                sequence_length=sequence_length,
            )
        else:
            mask = make_mask(CausalMaskConfig(), sequence_length=sequence_length)

        score_count = num_heads * sequence_length * sequence_length
        content_scores = np.asarray(
            data.draw(
                st.lists(
                    st.floats(
                        min_value=-15.0,
                        max_value=15.0,
                        allow_nan=False,
                        allow_infinity=False,
                    ),
                    min_size=score_count,
                    max_size=score_count,
                )
            ),
            dtype=np.float64,
        ).reshape(num_heads, sequence_length, sequence_length)
        slopes = data.draw(
            st.lists(
                st.floats(
                    min_value=0.0,
                    max_value=5.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=num_heads,
                max_size=num_heads,
            )
        )
        head_weights = data.draw(
            st.lists(
                st.floats(
                    min_value=1e-3,
                    max_value=10.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=num_heads,
                max_size=num_heads,
            )
        )
        temperature = data.draw(
            st.floats(
                min_value=0.05,
                max_value=10.0,
                allow_nan=False,
                allow_infinity=False,
            )
        )

        single = compute_row_softmax(content_scores[0] / temperature, mask=mask)
        _assert_causal_row_stochastic(single)
        validate_causal_stochastic_matrix(single, name="single_head")

        attention_cfg = AttentionConfig(
            num_heads=num_heads,
            alibi_slopes=[slopes],
            head_weights=[head_weights],
            softmax_temperature=temperature,
        )
        multihead = make_multihead_attention(
            attention_cfg,
            mask=mask,
            content_scores=content_scores,
            layer_index=0,
        )
        _assert_causal_row_stochastic(multihead)
        validate_causal_stochastic_matrix(multihead, name="multihead")
        assert float(np.abs(multihead[~mask]).max()) <= _TOL

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(kernels_and_lambdas=_arbitrary_causal_kernel_sequences())
    def test_residual_mixing_and_rollout_preserve_causality_and_agreement(
        self, kernels_and_lambdas: tuple[np.ndarray, np.ndarray]
    ) -> None:
        kernels, lambdas = kernels_and_lambdas
        num_layers, sequence_length, _ = kernels.shape
        operators = [
            add_residual(kernels[idx], attention_weight=float(lambdas[idx]))
            for idx in range(num_layers)
        ]
        for idx, operator in enumerate(operators):
            _assert_causal_row_stochastic(operator)
            validate_causal_stochastic_matrix(operator, name=f"operator[{idx}]")

        identity_operator = add_residual(kernels[0], attention_weight=0.0)
        assert np.allclose(identity_operator, np.eye(sequence_length), atol=_TOL)
        pure_attention = add_residual(kernels[0], attention_weight=1.0)
        assert np.allclose(pure_attention, kernels[0], atol=_TOL)

        product = rollout_matrix(operators)
        _assert_causal_row_stochastic(product)
        validate_causal_stochastic_matrix(product, name="rollout_matrix")

        diagonal_bound = np.ones(sequence_length, dtype=np.float64)
        for idx in range(num_layers):
            diagonal_bound *= (1.0 - lambdas[idx]) + lambdas[idx] * np.diag(
                kernels[idx]
            )
        assert np.all(np.diag(product) + _TOL >= diagonal_bound)

        per_layer_rows = rollout_per_layer_last_rows(operators)
        assert per_layer_rows.shape == (num_layers, sequence_length)
        assert np.allclose(per_layer_rows[-1], product[-1], atol=_TOL, rtol=0.0)

        backward_row = rollout_last_row(kernels, lambdas=lambdas)
        assert np.allclose(backward_row, product[-1], atol=_TOL, rtol=0.0)

        batched_schedules = np.stack([lambdas, np.ones_like(lambdas)], axis=0)
        batched_rows = rollout_last_rows(kernels, lambdas=batched_schedules)
        assert np.allclose(batched_rows[0], product[-1], atol=_TOL, rtol=0.0)
        expected_attention_only = rollout_last_row(
            kernels, lambdas=np.ones_like(lambdas)
        )
        assert np.allclose(
            batched_rows[1], expected_attention_only, atol=_TOL, rtol=0.0
        )


class TestFosdDriftInvariants:
    """Property checks for Assumption 4.1 and finite-depth Propositions 4.2 through 4.4."""

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(data=st.data())
    def test_content_free_multihead_alibi_has_zero_monotonicity_violations(
        self, data: st.DataObject
    ) -> None:
        sequence_length = data.draw(st.integers(min_value=2, max_value=10))
        num_heads = data.draw(st.integers(min_value=1, max_value=4))
        slopes = data.draw(
            st.lists(
                st.floats(
                    min_value=0.0,
                    max_value=5.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=num_heads,
                max_size=num_heads,
            )
        )
        head_weights = data.draw(
            st.lists(
                st.floats(
                    min_value=1e-3,
                    max_value=10.0,
                    allow_nan=False,
                    allow_infinity=False,
                ),
                min_size=num_heads,
                max_size=num_heads,
            )
        )
        mask = make_mask(CausalMaskConfig(), sequence_length=sequence_length)
        content = np.zeros(
            (num_heads, sequence_length, sequence_length), dtype=np.float64
        )
        kernel = make_multihead_attention(
            AttentionConfig(
                num_heads=num_heads,
                alibi_slopes=[slopes],
                head_weights=[head_weights],
            ),
            mask=mask,
            content_scores=content,
            layer_index=0,
        )
        diagnostics = measure_kernel(kernel, threshold=1e-12)
        assert int(diagnostics["threshold_count"]) == 0
        assert float(diagnostics["max_gap"]) <= 1e-12

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(kernels_and_lambdas=_monotone_causal_kernel_sequences())
    def test_proposition_4_2_causal_masking_primacy_drift(
        self, kernels_and_lambdas: tuple[np.ndarray, np.ndarray]
    ) -> None:
        kernels, lambdas = kernels_and_lambdas
        for kernel in kernels:
            diagnostics = measure_kernel(kernel, threshold=1e-12)
            assert int(diagnostics["threshold_count"]) == 0
            assert float(diagnostics["max_gap"]) <= 1e-12

        operators = [
            add_residual(kernels[idx], attention_weight=float(lambdas[idx]))
            for idx in range(kernels.shape[0])
        ]
        per_layer_rows = rollout_per_layer_last_rows(operators)
        prefix_cdfs = np.cumsum(per_layer_rows, axis=1)
        for layer_idx in range(per_layer_rows.shape[0] - 1):
            assert np.all(
                prefix_cdfs[layer_idx + 1, :-1] + _TOL >= prefix_cdfs[layer_idx, :-1]
            )

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(data=st.data(), kernels_and_lambdas=_monotone_causal_kernel_sequences())
    def test_proposition_4_3_residual_strength_recency_drift(
        self,
        data: st.DataObject,
        kernels_and_lambdas: tuple[np.ndarray, np.ndarray],
    ) -> None:
        kernels, lambdas_high = kernels_and_lambdas
        scale_factors = np.asarray(
            data.draw(
                st.lists(
                    st.floats(
                        min_value=0.0,
                        max_value=1.0,
                        allow_nan=False,
                        allow_infinity=False,
                    ),
                    min_size=lambdas_high.size,
                    max_size=lambdas_high.size,
                )
            ),
            dtype=np.float64,
        )
        lambdas_low = lambdas_high * scale_factors
        profile_low = rollout_last_row(kernels, lambdas=lambdas_low)
        profile_high = rollout_last_row(kernels, lambdas=lambdas_high)
        assert np.all(
            np.cumsum(profile_low)[:-1] <= np.cumsum(profile_high)[:-1] + _TOL
        )

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(data=st.data())
    def test_proposition_4_4_recency_favoring_bias_drift(
        self, data: st.DataObject
    ) -> None:
        sequence_length = data.draw(st.integers(min_value=2, max_value=8))
        num_layers = data.draw(st.integers(min_value=1, max_value=4))
        mask = make_mask(CausalMaskConfig(), sequence_length=sequence_length)
        baseline_logits = np.zeros((sequence_length, sequence_length), dtype=np.float64)
        baseline_kernel = compute_row_softmax(baseline_logits, mask=mask)
        baseline_kernels = np.repeat(baseline_kernel[None, :, :], num_layers, axis=0)

        biased_layers: list[np.ndarray] = []
        for _ in range(num_layers):
            increments = np.asarray(
                data.draw(
                    st.lists(
                        st.floats(
                            min_value=0.0,
                            max_value=2.0,
                            allow_nan=False,
                            allow_infinity=False,
                        ),
                        min_size=sequence_length * sequence_length,
                        max_size=sequence_length * sequence_length,
                    )
                ),
                dtype=np.float64,
            ).reshape(sequence_length, sequence_length)
            recency_bias = np.cumsum(increments, axis=1)
            biased_layers.append(
                compute_row_softmax(baseline_logits + recency_bias, mask=mask)
            )
        biased_kernels = np.stack(biased_layers, axis=0)
        lambdas = np.asarray(
            data.draw(
                st.lists(
                    st.floats(
                        min_value=0.0,
                        max_value=1.0,
                        allow_nan=False,
                        allow_infinity=False,
                    ),
                    min_size=num_layers,
                    max_size=num_layers,
                )
            ),
            dtype=np.float64,
        )
        baseline_profile = rollout_last_row(baseline_kernels, lambdas=lambdas)
        biased_profile = rollout_last_row(biased_kernels, lambdas=lambdas)
        assert np.all(
            np.cumsum(biased_profile)[:-1] <= np.cumsum(baseline_profile)[:-1] + _TOL
        )


class TestNormShapleyProperties:
    """Property checks for norm-Shapley bounds, symmetry, scale invariance, and beta monotonicity."""

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(data=st.data(), branches=_branch_tensors())
    def test_lambda_variants_bounds_symmetry_and_scale_invariance(
        self,
        data: st.DataObject,
        branches: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        residual, attention = branches
        relative, shapley = compute_lambda_variants(residual, attention)
        assert torch.all((relative >= 0.0) & (relative <= 1.0))
        assert torch.all((shapley >= 0.0) & (shapley <= 1.0))

        swapped_relative, swapped_shapley = compute_lambda_variants(attention, residual)
        residual_f = residual.float()
        attention_f = attention.float()
        r_norm = torch.linalg.vector_norm(residual_f, dim=(-2, -1))
        a_norm = torch.linalg.vector_norm(attention_f, dim=(-2, -1))
        c_norm = torch.linalg.vector_norm(residual_f + attention_f, dim=(-2, -1))

        active_rel = (r_norm + a_norm) > (1e-5)
        if active_rel.any():
            torch.testing.assert_close(
                relative[active_rel] + swapped_relative[active_rel],
                torch.ones_like(relative[active_rel]),
                atol=1e-5,
                rtol=1e-5,
            )
        active_ns = c_norm > 1e-5
        if active_ns.any():
            torch.testing.assert_close(
                shapley[active_ns] + swapped_shapley[active_ns],
                torch.ones_like(shapley[active_ns]),
                atol=1e-5,
                rtol=1e-5,
            )

        scale = data.draw(
            st.floats(
                min_value=0.05,
                max_value=20.0,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        scaled_relative, scaled_shapley = compute_lambda_variants(
            residual * scale, attention * scale
        )
        scale_active = (c_norm > NORM_EPS) & ((c_norm * scale) > 1e-5)
        if scale_active.any():
            torch.testing.assert_close(
                scaled_relative[scale_active],
                relative[scale_active],
                atol=1e-5,
                rtol=1e-5,
            )
            torch.testing.assert_close(
                scaled_shapley[scale_active],
                shapley[scale_active],
                atol=1e-5,
                rtol=1e-5,
            )

        r_np = residual_f.numpy().astype(np.float64)
        a_np = attention_f.numpy().astype(np.float64)
        stats = np.stack(
            [
                np.sum(r_np * r_np, axis=(1, 2)),
                np.sum(a_np * a_np, axis=(1, 2)),
                np.sum(r_np * a_np, axis=(1, 2)),
            ],
            axis=-1,
        )
        from_stats = shapley_lambdas_from_statistics(stats, 1.0)
        assert np.all((from_stats >= 0.0) & (from_stats <= 1.0))
        match_active = c_norm.numpy() > 1e-4
        if match_active.any():
            assert np.allclose(
                from_stats[match_active],
                shapley.numpy()[match_active],
                atol=1e-5,
                rtol=1e-5,
            )

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(payload=_cauchy_schwarz_statistics())
    def test_shapley_statistics_are_bounded_and_monotone_in_beta(
        self, payload: tuple[np.ndarray, float, float]
    ) -> None:
        stats, beta_low, beta_high = payload
        low = shapley_lambdas_from_statistics(stats, beta_low)
        high = shapley_lambdas_from_statistics(stats, beta_high)
        assert np.all((low >= 0.0) & (low <= 1.0))
        assert np.all((high >= 0.0) & (high <= 1.0))

        sum_sq_low = (
            stats[..., 0]
            + 2.0 * beta_low * stats[..., 2]
            + beta_low * beta_low * stats[..., 1]
        )
        sum_sq_high = (
            stats[..., 0]
            + 2.0 * beta_high * stats[..., 2]
            + beta_high * beta_high * stats[..., 1]
        )
        nondegenerate = (sum_sq_low > 1e-12) & (sum_sq_high > 1e-12)
        if nondegenerate.any():
            assert np.all(low[nondegenerate] <= high[nondegenerate] + 1e-10)

        mean_low = np.asarray(mean_shapley_schedule(stats, beta_low), dtype=np.float64)
        mean_high = np.asarray(
            mean_shapley_schedule(stats, beta_high), dtype=np.float64
        )
        assert np.allclose(mean_low, low.mean(axis=0), atol=_TOL, rtol=0.0)
        assert np.allclose(mean_high, high.mean(axis=0), atol=_TOL, rtol=0.0)
        if bool(np.all(nondegenerate)):
            assert np.all(mean_low <= mean_high + 1e-10)


class TestNormalizedWassersteinAxioms:
    """Property checks for normalized 1D Wasserstein metric axioms."""

    @settings(max_examples=_MAX_EXAMPLES, deadline=None)
    @given(data=st.data(), triple=_positive_profile_triple())
    def test_metric_axioms_scale_invariance_and_cdf_equivalence(
        self,
        data: st.DataObject,
        triple: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        left, middle, right = triple
        d_lm = normalized_wasserstein_1(left, middle)
        d_ml = normalized_wasserstein_1(middle, left)
        d_lr = normalized_wasserstein_1(left, right)
        d_mr = normalized_wasserstein_1(middle, right)

        assert 0.0 <= d_lm <= 1.0 + _TOL
        assert normalized_wasserstein_1(left, left) == pytest.approx(0.0, abs=_TOL)
        assert d_lm == pytest.approx(d_ml, abs=_TOL)
        assert d_lr <= d_lm + d_mr + _TOL

        left_scale = data.draw(
            st.floats(
                min_value=1e-3,
                max_value=100.0,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        middle_scale = data.draw(
            st.floats(
                min_value=1e-3,
                max_value=100.0,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        assert normalized_wasserstein_1(
            left * left_scale, middle * middle_scale
        ) == pytest.approx(d_lm, abs=_TOL)

        left_norm = left / left.sum()
        middle_norm = middle / middle.sum()
        cdf_l1 = float(
            np.abs(np.cumsum(left_norm - middle_norm)[:-1]).sum() / (left.size - 1)
        )
        assert d_lm == pytest.approx(cdf_l1, abs=_TOL)
        assert profile_distance_metrics(left_norm, middle_norm)[
            "wasserstein_normalized"
        ] == pytest.approx(d_lm, abs=_TOL)

        dirac_start = np.zeros_like(left)
        dirac_end = np.zeros_like(left)
        dirac_start[0] = 1.0
        dirac_end[-1] = 1.0
        assert normalized_wasserstein_1(dirac_start, dirac_end) == pytest.approx(
            1.0, abs=_TOL
        )
