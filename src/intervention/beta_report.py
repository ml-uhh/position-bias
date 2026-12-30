"""
Assemble the rollout prediction versus measured-gradient beta-intervention report.

Pure CPU and config-driven with zero model forward passes.
Predicted profiles use the ALiBi content-free kernel (or saved RoPE unmixed transport kernels) and norm-Shapley schedules computed from baseline forward branch statistics.
Measured profiles come from the per-prompt gradient arrays saved under `<root>/beta_<beta>/beta_outputs.npz`.
"""

from collections.abc import Callable, Sequence
from functools import partial
import math
from pathlib import Path
from typing import Annotated, NamedTuple

from jaxtyping import Bool, Float, Int, Shaped
import numpy as np
from scipy.special import log_softmax
from scipy.stats import spearmanr
import typer

from src.intervention.shapley import mean_shapley_schedule
from src.metrics.metrics import normalized_wasserstein_1
from src.rollout.engine import rollout_last_row, validate_causal_stochastic_matrix
from src.rollout.kernel import load_kernel_file
from src.rollout.main import RolloutConfig, compute_attention_kernels
from src.util.checkpoint import atomic_write_json, read_npz_arrays
from src.util.configs import DEFAULT_INTERVENTION_CONFIG_PATH, InterventionConfig
from src.util.logging import LoggerWrapper
from src.util.profiles import normalize_profile
from src.util.provenance import read_provenance_metadata
from src.util.pydantic import load_config

DEFAULT_TAIL_FRACTION = 0.1
MONOTONE_TOL = -1e-12


def identity_baseline(n: int) -> Float[np.ndarray, "sequence_length sequence_length"]:
    """
    Return the identity rollout baseline matrix.

    Args:
        n: Sequence length defining the square matrix size.

    Returns:
        Identity matrix of shape `(n, n)`.

    """
    return np.eye(n)


def first_token_baseline(
    n: int,
) -> Float[np.ndarray, "sequence_length sequence_length"]:
    """
    Return the first-token collapse rollout baseline matrix.

    Args:
        n: Sequence length defining the square matrix size.

    Returns:
        Matrix of shape `(n, n)` with unit mass in column 0.

    """
    matrix: Float[np.ndarray, "sequence_length sequence_length"] = np.zeros((n, n))
    matrix[:, 0] = 1.0
    return matrix


def uniform_causal_baseline(
    n: int,
) -> Float[np.ndarray, "sequence_length sequence_length"]:
    """
    Return the uniform causal rollout baseline matrix.

    Args:
        n: Sequence length defining the square matrix size.

    Returns:
        Lower-triangular row-stochastic matrix of shape `(n, n)` with uniform weights on causal prefixes.

    """
    matrix: Float[np.ndarray, "sequence_length sequence_length"] = np.zeros((n, n))
    for row in range(n):
        matrix[row, : row + 1] = 1.0 / (row + 1)
    return matrix


def load_shapley_schedules(
    branch_stats: Path,
    *,
    betas: tuple[float, ...],
) -> dict[float, list[float]]:
    """
    Compute corpus-mean norm-Shapley schedules from unmodified forward statistics.

    Args:
        branch_stats: Path to `baseline_branch_stats.npz`.
        betas: Sorted unique attention-branch scaling factors to evaluate.

    Returns:
        Dictionary mapping each beta factor to its per-layer mean norm-Shapley schedule.

    """
    arrays = read_npz_arrays(branch_stats)
    if "statistics" not in arrays:
        raise KeyError(
            f"'statistics' not found in {branch_stats}; available: {', '.join(sorted(arrays))}"
        )
    if "definition" in arrays and str(arrays["definition"]) != "frobenius_norm_shapley":
        raise ValueError(f"Unsupported branch-statistics definition in {branch_stats}.")
    meta_path = branch_stats.parent / "run_meta.json"
    if meta_path.exists():
        meta = read_provenance_metadata(meta_path)
        definition = meta.details.get("definition", "frobenius_norm_shapley")
        if definition != "frobenius_norm_shapley":
            raise ValueError(
                f"Unsupported branch-statistics definition in {meta_path}."
            )
    statistics: Float[np.ndarray, "prompts layers 3"] = np.asarray(
        arrays["statistics"], dtype=np.float64
    )
    schedules = {beta: mean_shapley_schedule(statistics, beta) for beta in betas}
    schedule_grid: Float[np.ndarray, "betas layers"] = np.asarray(
        [schedules[beta] for beta in sorted(betas)],
    )
    if not np.all(np.diff(schedule_grid, axis=0) >= MONOTONE_TOL):
        raise ValueError("Norm-Shapley schedules are not monotone in beta.")
    return schedules


def predict_beta_profile(
    attention_kernels: Float[np.ndarray, "num_layers sequence_length sequence_length"],
    *,
    schedule: Sequence[float],
) -> Float[np.ndarray, " sequence_length"]:
    """
    Compute the normalized final-row rollout prediction for one mixing schedule.

    Args:
        attention_kernels: Layerwise causal stochastic kernels of shape `(num_layers, sequence_length, sequence_length)`.
        schedule: Per-layer residual mixing coefficients in `[0, 1]`.

    Returns:
        Normalized final-row influence profile over input positions.

    """
    lambdas: Float[np.ndarray, " num_layers"] = np.asarray(schedule, dtype=np.float64)
    return rollout_last_row(attention_kernels, lambdas=lambdas)


def resolve_baseline_kernels(
    *,
    baseline_rollout_config: Path | None,
    kernel_npz: Path | None,
    kernel_key: str,
    default_forward_stats: Path | None,
) -> Float[np.ndarray, "num_layers sequence_length sequence_length"]:
    """
    Load validated unmixed layerwise kernels from a `RolloutConfig` or kernel archive.

    Args:
        baseline_rollout_config: Optional `RolloutConfig` YAML path defining ALiBi or RoPE kernel construction.
        kernel_npz: Optional NPZ archive providing saved transport or attention kernels.
        kernel_key: Array key selected inside `kernel_npz`.
        default_forward_stats: Optional fallback `forward_stats.npz` path read alongside `baseline_rollout_config`.

    Returns:
        Validated causal stochastic kernels of shape `(num_layers, sequence_length, sequence_length)`.

    """
    if baseline_rollout_config is not None:
        config = load_config(baseline_rollout_config, RolloutConfig)
        archive: dict[str, Shaped[np.ndarray, ...]] | None = None
        if kernel_npz is not None:
            with np.load(kernel_npz, allow_pickle=False) as loaded:
                archive = {key: np.asarray(loaded[key]) for key in loaded.files}
        elif default_forward_stats is not None and default_forward_stats.exists():
            with np.load(default_forward_stats, allow_pickle=False) as loaded:
                archive = {key: np.asarray(loaded[key]) for key in loaded.files}
        kernels: Float[np.ndarray, "num_layers sequence_length sequence_length"] = (
            compute_attention_kernels(
                config,
                archive=archive,
            )
        )
    elif kernel_npz is not None:
        with np.load(kernel_npz, allow_pickle=False) as loaded:
            if kernel_key not in loaded:
                available = ", ".join(loaded.files)
                raise KeyError(
                    f"{kernel_key!r} not found in {kernel_npz}; available: {available}"
                )
            sequence_length = int(loaded[kernel_key].shape[-1])
        kernels = load_kernel_file(
            kernel_npz,
            kernel_key=kernel_key,
            sequence_length=sequence_length,
        )
    else:
        raise ValueError("Provide --baseline-rollout-config or --kernel-npz")

    for layer_idx, kernel in enumerate(kernels):
        validate_causal_stochastic_matrix(kernel, name=f"baseline_kernel[{layer_idx}]")
    return kernels


def tail_width(length: int, *, tail_fraction: float) -> int:
    """
    Return the ceiling endpoint window width for a given sequence length and fraction.

    Args:
        length: Total sequence length in tokens.
        tail_fraction: Fraction of sequence positions included in each endpoint window.

    Returns:
        Integer window width equal to `ceil(tail_fraction * length)`.

    """
    return math.ceil(tail_fraction * length)


def prefix_mass(
    profile: Float[np.ndarray, " sequence_length"],
    *,
    tail_fraction: float,
) -> float:
    """
    Sum influence mass over the leading `tail_fraction` of positions.

    Args:
        profile: Normalized token influence profile vector.
        tail_fraction: Fraction of sequence positions included in the prefix window.

    Returns:
        Total mass inside the leading window.

    """
    return float(
        np.sum(profile[: tail_width(profile.shape[0], tail_fraction=tail_fraction)])
    )


def recency_mass(
    profile: Float[np.ndarray, " sequence_length"],
    *,
    tail_fraction: float,
) -> float:
    """
    Sum influence mass over the trailing `tail_fraction` of positions.

    Args:
        profile: Normalized token influence profile vector.
        tail_fraction: Fraction of sequence positions included in the recency window.

    Returns:
        Total mass inside the trailing window.

    """
    return float(
        np.sum(profile[-tail_width(profile.shape[0], tail_fraction=tail_fraction) :])
    )


def paired_bootstrap_ci(
    raw_beta: Float[np.ndarray, "prompts sequence_length"],
    raw_one: Float[np.ndarray, "prompts sequence_length"],
    *,
    stat_fn: Callable[[Float[np.ndarray, " sequence_length"]], float],
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    """
    Compute a percentile bootstrap CI for `stat_fn(g_beta) - stat_fn(g_one)` using paired prompt resampling.

    Args:
        raw_beta: Per-prompt raw gradient profiles captured at `beta`.
        raw_one: Per-prompt raw gradient profiles captured at `beta=1.0`.
        stat_fn: Scalar summary functional evaluated on normalized corpus-mean profiles.
        n_resamples: Number of paired bootstrap resamples.
        seed: Random seed controlling bootstrap index sampling.

    Returns:
        Tuple containing the 2.5th and 97.5th percentile confidence bounds.

    """
    rng = np.random.default_rng(seed)
    n = raw_beta.shape[0]
    diffs: Float[np.ndarray, " resamples"] = np.empty(n_resamples)
    for b in range(n_resamples):
        idx: Int[np.ndarray, " prompts"] = rng.integers(0, n, size=n)
        g_beta: Float[np.ndarray, " sequence_length"] = normalize_profile(
            raw_beta[idx].mean(axis=0)
        )
        g_one: Float[np.ndarray, " sequence_length"] = normalize_profile(
            raw_one[idx].mean(axis=0)
        )
        diffs[b] = stat_fn(g_beta) - stat_fn(g_one)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def kl_divergence(
    logits_beta: Float[np.ndarray, "prompts vocab"],
    logits_one: Float[np.ndarray, "prompts vocab"],
) -> float:
    """
    Compute mean per-prompt `KL(P_beta || P_1)` over the next-token distribution at the final position.

    Args:
        logits_beta: Final-position vocabulary logits captured at `beta`.
        logits_one: Final-position vocabulary logits captured at `beta=1.0`.

    Returns:
        Mean KL divergence in nats across prompts.

    """
    log_p_beta: Float[np.ndarray, "prompts vocab"] = np.asarray(
        log_softmax(np.asarray(logits_beta, dtype=np.float64), axis=-1),
        dtype=np.float64,
    )
    log_p_one: Float[np.ndarray, "prompts vocab"] = np.asarray(
        log_softmax(np.asarray(logits_one, dtype=np.float64), axis=-1),
        dtype=np.float64,
    )
    p_beta: Float[np.ndarray, "prompts vocab"] = np.exp(log_p_beta)
    kl: Float[np.ndarray, " prompts"] = np.sum(
        p_beta * (log_p_beta - log_p_one), axis=-1
    )
    return float(np.mean(kl))


def load_beta_outputs(
    root: Path,
    *,
    attention_kernels: Float[np.ndarray, "num_layers sequence_length sequence_length"],
    betas: tuple[float, ...],
    shapley_schedules: dict[float, list[float]],
) -> tuple[
    dict[float, Float[np.ndarray, "prompts sequence_length"]],
    dict[float, Float[np.ndarray, " sequence_length"]],
    dict[float, Float[np.ndarray, "prompts vocab"]],
    dict[float, Float[np.ndarray, " sequence_length"]],
]:
    """
    Load saved per-beta gradient arrays and predict each beta rollout profile.

    Args:
        root: Intervention output directory containing `beta_<beta>/beta_outputs.npz`.
        attention_kernels: Baseline unmixed layerwise kernels.
        betas: Attention-branch scaling factors to load.
        shapley_schedules: Per-beta layerwise norm-Shapley mixing schedules.

    Returns:
        Tuple of dictionaries `(raw, grad_profile, final_logits, predicted)` keyed by beta value.

    """
    raw: dict[float, Float[np.ndarray, "prompts sequence_length"]] = {}
    grad_profile: dict[float, Float[np.ndarray, " sequence_length"]] = {}
    final_logits: dict[float, Float[np.ndarray, "prompts vocab"]] = {}
    predicted: dict[float, Float[np.ndarray, " sequence_length"]] = {}
    for beta in betas:
        beta_arrays = read_npz_arrays(root / f"beta_{beta}" / "beta_outputs.npz")
        raw[beta] = np.asarray(beta_arrays["raw_gradient_profiles"], dtype=np.float64)
        grad_profile[beta] = np.asarray(
            beta_arrays["gradient_profile"], dtype=np.float64
        )
        final_logits[beta] = np.asarray(beta_arrays["final_logits"], dtype=np.float32)
        predicted[beta] = predict_beta_profile(
            attention_kernels,
            schedule=shapley_schedules[beta],
        )
    return raw, grad_profile, final_logits, predicted


def compute_deltas(
    *,
    predicted: dict[float, Float[np.ndarray, " sequence_length"]],
    grad_profile: dict[float, Float[np.ndarray, " sequence_length"]],
    betas: tuple[float, ...],
    tail_fraction: float,
) -> tuple[
    dict[float, float], dict[float, float], dict[float, float], dict[float, float]
]:
    """
    Compute predicted and measured prefix and recency mass shifts relative to `beta=1.0`.

    Args:
        predicted: Predicted normalized rollout profiles keyed by beta value.
        grad_profile: Measured normalized gradient profiles keyed by beta value.
        betas: Attention-branch scaling factors to compare against `beta=1.0`.
        tail_fraction: Fraction of sequence positions defining prefix and recency windows.

    Returns:
        Tuple of dictionaries `(delta_prefix_predicted, delta_recency_predicted, delta_prefix_measured, delta_recency_measured)`.

    """
    delta_prefix_predicted = {
        beta: prefix_mass(predicted[beta], tail_fraction=tail_fraction)
        - prefix_mass(predicted[1.0], tail_fraction=tail_fraction)
        for beta in betas
    }
    delta_recency_predicted = {
        beta: recency_mass(predicted[beta], tail_fraction=tail_fraction)
        - recency_mass(predicted[1.0], tail_fraction=tail_fraction)
        for beta in betas
    }
    delta_prefix_measured = {
        beta: prefix_mass(grad_profile[beta], tail_fraction=tail_fraction)
        - prefix_mass(grad_profile[1.0], tail_fraction=tail_fraction)
        for beta in betas
    }
    delta_recency_measured = {
        beta: recency_mass(grad_profile[beta], tail_fraction=tail_fraction)
        - recency_mass(grad_profile[1.0], tail_fraction=tail_fraction)
        for beta in betas
    }
    return (
        delta_prefix_predicted,
        delta_recency_predicted,
        delta_prefix_measured,
        delta_recency_measured,
    )


def compute_cis(
    raw: dict[float, Float[np.ndarray, "prompts sequence_length"]],
    *,
    betas: tuple[float, ...],
    bootstrap_samples: int,
    seed: int,
    tail_fraction: float,
) -> tuple[dict[float, tuple[float, float]], dict[float, tuple[float, float]]]:
    """
    Compute paired bootstrap confidence intervals for prefix and recency mass shifts.

    Args:
        raw: Per-prompt raw gradient profiles keyed by beta value.
        betas: Attention-branch scaling factors evaluated relative to `beta=1.0`.
        bootstrap_samples: Number of paired bootstrap resamples per beta condition.
        seed: Random seed controlling bootstrap resampling.
        tail_fraction: Fraction of sequence positions defining prefix and recency windows.

    Returns:
        Pair of dictionaries `(ci_prefix, ci_recency)` keyed by non-unit beta values.

    """
    prefix_fn = partial(prefix_mass, tail_fraction=tail_fraction)
    recency_fn = partial(recency_mass, tail_fraction=tail_fraction)
    ci_prefix: dict[float, tuple[float, float]] = {}
    ci_recency: dict[float, tuple[float, float]] = {}
    for beta in betas:
        if beta == 1.0:
            continue
        ci_prefix[beta] = paired_bootstrap_ci(
            raw[beta],
            raw[1.0],
            stat_fn=prefix_fn,
            n_resamples=bootstrap_samples,
            seed=seed,
        )
        ci_recency[beta] = paired_bootstrap_ci(
            raw[beta],
            raw[1.0],
            stat_fn=recency_fn,
            n_resamples=bootstrap_samples,
            seed=seed,
        )
    return ci_prefix, ci_recency


def delta_profile(
    profile: dict[float, Float[np.ndarray, " sequence_length"]],
    *,
    beta: float,
) -> Float[np.ndarray, " sequence_length"]:
    """
    Return the position-wise profile difference between `beta` and `beta=1.0`.

    Args:
        profile: Mapping from beta value to normalized influence profile.
        beta: Scaling factor compared against `beta=1.0`.

    Returns:
        Element-wise difference vector `profile[beta] - profile[1.0]`.

    """
    return profile[beta] - profile[1.0]


def sign_agreement(
    delta_predicted: Float[np.ndarray, " sequence_length"],
    delta_measured: Float[np.ndarray, " sequence_length"],
) -> float:
    """
    Return the fraction of positions where the measured delta shares the sign of the predicted delta.

    Positions with nonzero predicted delta contribute to both numerator and denominator.

    Args:
        delta_predicted: Predicted position-wise profile shift vector.
        delta_measured: Measured position-wise profile shift vector.

    Returns:
        Sign agreement fraction in `[0, 1]`, or `nan` when all predicted shifts are zero.

    """
    nonzero: Bool[np.ndarray, " sequence_length"] = delta_predicted != 0
    if not np.any(nonzero):
        return float("nan")
    agree: Bool[np.ndarray, " nonzero_positions"] = np.sign(
        delta_predicted[nonzero]
    ) == np.sign(
        delta_measured[nonzero],
    )
    return float(np.mean(agree))


def spearman_corr(
    delta_predicted: Float[np.ndarray, " items"],
    delta_measured: Float[np.ndarray, " items"],
) -> float:
    """
    Return Spearman rank correlation between predicted and measured deltas.

    Args:
        delta_predicted: Predicted delta vector.
        delta_measured: Measured delta vector matching the length of `delta_predicted`.

    Returns:
        Spearman rank correlation coefficient.

    """
    return float(spearmanr(delta_predicted, delta_measured)[0])


def paired_profile_bootstrap_ci(
    raw_beta: Float[np.ndarray, "prompts sequence_length"],
    raw_one: Float[np.ndarray, "prompts sequence_length"],
    *,
    delta_predicted: Float[np.ndarray, " sequence_length"],
    stat_fn: Callable[
        [Float[np.ndarray, " sequence_length"], Float[np.ndarray, " sequence_length"]],
        float,
    ],
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    """
    Compute a percentile bootstrap CI for `stat_fn(delta_predicted, delta_measured_resampled)`.

    The predicted delta profile is fixed by the baseline rollout, so resampling draws paired prompt indices for `beta` and `beta=1.0` on the measured profiles, matching `paired_bootstrap_ci`.

    Args:
        raw_beta: Per-prompt raw gradient profiles captured at `beta`.
        raw_one: Per-prompt raw gradient profiles captured at `beta=1.0`.
        delta_predicted: Fixed predicted position-wise delta vector.
        stat_fn: Two-argument scalar metric comparing predicted and measured delta vectors.
        n_resamples: Number of paired bootstrap resamples.
        seed: Random seed controlling bootstrap index sampling.

    Returns:
        Tuple containing the 2.5th and 97.5th percentile confidence bounds.

    """
    rng = np.random.default_rng(seed)
    n = raw_beta.shape[0]
    values: Float[np.ndarray, " resamples"] = np.empty(n_resamples)
    for b in range(n_resamples):
        idx: Int[np.ndarray, " prompts"] = rng.integers(0, n, size=n)
        g_beta: Float[np.ndarray, " sequence_length"] = normalize_profile(
            raw_beta[idx].mean(axis=0)
        )
        g_one: Float[np.ndarray, " sequence_length"] = normalize_profile(
            raw_one[idx].mean(axis=0)
        )
        values[b] = stat_fn(delta_predicted, g_beta - g_one)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


class ProfileTrendStats(NamedTuple):
    """Whole-profile trend statistics for one beta, point estimate plus paired-bootstrap CI."""

    sign_agreement: float
    sign_agreement_ci: tuple[float, float]
    spearman: float
    spearman_ci: tuple[float, float]

    def as_dict(self) -> dict[str, float | tuple[float, float]]:
        """
        Convert to a plain dictionary for JSON serialization.

        Returns:
            Dictionary mapping each `ProfileTrendStats` field name to its value.

        """
        return self._asdict()


def compute_profile_trend(
    *,
    raw: dict[float, Float[np.ndarray, "prompts sequence_length"]],
    predicted: dict[float, Float[np.ndarray, " sequence_length"]],
    grad_profile: dict[float, Float[np.ndarray, " sequence_length"]],
    betas: tuple[float, ...],
    bootstrap_samples: int,
    seed: int,
) -> dict[float, ProfileTrendStats]:
    """
    Compute whole-profile trend statistics across all positions for each non-unit beta.

    Args:
        raw: Per-prompt raw gradient profiles keyed by beta value.
        predicted: Predicted normalized rollout profiles keyed by beta value.
        grad_profile: Measured normalized gradient profiles keyed by beta value.
        betas: Attention-branch scaling factors to evaluate relative to `beta=1.0`.
        bootstrap_samples: Number of paired bootstrap resamples.
        seed: Random seed controlling bootstrap index sampling.

    Returns:
        Dictionary mapping each non-unit beta value to its `ProfileTrendStats`.

    """
    trend: dict[float, ProfileTrendStats] = {}
    for beta in betas:
        if beta == 1.0:
            continue
        delta_predicted: Float[np.ndarray, " sequence_length"] = delta_profile(
            predicted, beta=beta
        )
        delta_measured: Float[np.ndarray, " sequence_length"] = delta_profile(
            grad_profile, beta=beta
        )
        trend[beta] = ProfileTrendStats(
            sign_agreement=sign_agreement(delta_predicted, delta_measured),
            sign_agreement_ci=paired_profile_bootstrap_ci(
                raw[beta],
                raw[1.0],
                delta_predicted=delta_predicted,
                stat_fn=sign_agreement,
                n_resamples=bootstrap_samples,
                seed=seed,
            ),
            spearman=spearman_corr(delta_predicted, delta_measured),
            spearman_ci=paired_profile_bootstrap_ci(
                raw[beta],
                raw[1.0],
                delta_predicted=delta_predicted,
                stat_fn=spearman_corr,
                n_resamples=bootstrap_samples,
                seed=seed,
            ),
        )
    return trend


class BetaSweepTrendStats(NamedTuple):
    """Cross-beta trend statistics (predicted vs. measured delta as a function of beta itself)."""

    prefix_trend: float
    prefix_trend_ci: tuple[float, float]
    recency_trend: float
    recency_trend_ci: tuple[float, float]

    def as_dict(self) -> dict[str, float | tuple[float, float]]:
        """
        Convert to a plain dictionary for JSON serialization.

        Returns:
            Dictionary mapping each `BetaSweepTrendStats` field name to its value.

        """
        return self._asdict()


def paired_sweep_bootstrap_ci(
    raw: dict[float, Float[np.ndarray, "prompts sequence_length"]],
    *,
    betas_sorted: list[float],
    predicted_delta: dict[float, float],
    mass_fn: Callable[[Float[np.ndarray, " sequence_length"]], float],
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    """
    Compute a percentile bootstrap CI for `spearman(predicted_delta_by_beta, measured_delta_by_beta_resampled)`.

    All beta runs share one prompt manifest, so each resample draws one set of prompt indices and applies it consistently across every beta, matching `paired_bootstrap_ci` and `paired_profile_bootstrap_ci` across the full sweep.

    Args:
        raw: Per-prompt raw gradient profiles keyed by beta value.
        betas_sorted: Ascending list of beta scaling factors forming the sweep axis.
        predicted_delta: Predicted scalar mass shifts keyed by beta value.
        mass_fn: Scalar endpoint mass function applied to each resampled normalized profile.
        n_resamples: Number of paired bootstrap resamples.
        seed: Random seed controlling bootstrap index sampling.

    Returns:
        Tuple containing the 2.5th and 97.5th percentile confidence bounds.

    """
    rng = np.random.default_rng(seed)
    n = raw[1.0].shape[0]
    pred: Float[np.ndarray, " betas"] = np.array(
        [predicted_delta[beta] for beta in betas_sorted]
    )
    values: Float[np.ndarray, " resamples"] = np.empty(n_resamples)
    for i in range(n_resamples):
        idx: Int[np.ndarray, " prompts"] = rng.integers(0, n, size=n)
        g_one: Float[np.ndarray, " sequence_length"] = normalize_profile(
            raw[1.0][idx].mean(axis=0)
        )
        mass_one = mass_fn(g_one)
        measured: Float[np.ndarray, " betas"] = np.array(
            [
                mass_fn(normalize_profile(raw[beta][idx].mean(axis=0))) - mass_one
                for beta in betas_sorted
            ]
        )
        values[i] = spearman_corr(pred, measured)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def compute_beta_sweep_trend(
    *,
    raw: dict[float, Float[np.ndarray, "prompts sequence_length"]],
    delta_prefix_predicted: dict[float, float],
    delta_recency_predicted: dict[float, float],
    delta_prefix_measured: dict[float, float],
    delta_recency_measured: dict[float, float],
    betas: tuple[float, ...],
    bootstrap_samples: int,
    seed: int,
    tail_fraction: float,
) -> BetaSweepTrendStats:
    """
    Compute trend statistics across the beta axis.

    Correlates the sequence of measured deltas with the sequence of predicted deltas across all betas simultaneously to test monotonic tracking across the sweep.

    Args:
        raw: Per-prompt raw gradient profiles keyed by beta value.
        delta_prefix_predicted: Predicted prefix mass shifts keyed by beta value.
        delta_recency_predicted: Predicted recency mass shifts keyed by beta value.
        delta_prefix_measured: Measured prefix mass shifts keyed by beta value.
        delta_recency_measured: Measured recency mass shifts keyed by beta value.
        betas: Attention-branch scaling factors defining the sweep axis.
        bootstrap_samples: Number of paired bootstrap resamples.
        seed: Random seed controlling bootstrap index sampling.
        tail_fraction: Fraction of sequence positions defining prefix and recency windows.

    Returns:
        `BetaSweepTrendStats` holding Spearman correlations and paired bootstrap intervals.

    """
    prefix_fn = partial(prefix_mass, tail_fraction=tail_fraction)
    recency_fn = partial(recency_mass, tail_fraction=tail_fraction)
    betas_sorted = sorted(betas)
    pred_prefix: Float[np.ndarray, " betas"] = np.array(
        [delta_prefix_predicted[beta] for beta in betas_sorted]
    )
    meas_prefix: Float[np.ndarray, " betas"] = np.array(
        [delta_prefix_measured[beta] for beta in betas_sorted]
    )
    pred_recency: Float[np.ndarray, " betas"] = np.array(
        [delta_recency_predicted[beta] for beta in betas_sorted]
    )
    meas_recency: Float[np.ndarray, " betas"] = np.array(
        [delta_recency_measured[beta] for beta in betas_sorted]
    )
    return BetaSweepTrendStats(
        prefix_trend=spearman_corr(pred_prefix, meas_prefix),
        prefix_trend_ci=paired_sweep_bootstrap_ci(
            raw,
            betas_sorted=betas_sorted,
            predicted_delta=delta_prefix_predicted,
            mass_fn=prefix_fn,
            n_resamples=bootstrap_samples,
            seed=seed,
        ),
        recency_trend=spearman_corr(pred_recency, meas_recency),
        recency_trend_ci=paired_sweep_bootstrap_ci(
            raw,
            betas_sorted=betas_sorted,
            predicted_delta=delta_recency_predicted,
            mass_fn=recency_fn,
            n_resamples=bootstrap_samples,
            seed=seed,
        ),
    )


def compute_baseline_w1(
    attention_kernels: Float[np.ndarray, "num_layers sequence_length sequence_length"],
    *,
    grad_profile_beta_one: Float[np.ndarray, " sequence_length"],
) -> dict[str, float]:
    """
    Compute normalized W1 distances from baseline rollouts to the `beta=1.0` profile.

    Args:
        attention_kernels: Baseline unmixed layerwise kernels.
        grad_profile_beta_one: Measured normalized gradient profile at `beta=1.0`.

    Returns:
        Dictionary mapping each baseline name to its normalized Wasserstein-1 distance.

    """
    num_layers = int(attention_kernels.shape[0])
    seq_len = int(grad_profile_beta_one.shape[0])
    identity_profile: Float[np.ndarray, " sequence_length"] = identity_baseline(
        seq_len
    )[-1]
    first_token_profile: Float[np.ndarray, " sequence_length"] = first_token_baseline(
        seq_len
    )[-1]
    uniform_profile: Float[np.ndarray, " sequence_length"] = uniform_causal_baseline(
        seq_len
    )[-1]
    attention_only_profile: Float[np.ndarray, " sequence_length"] = (
        predict_beta_profile(
            attention_kernels,
            schedule=[1.0] * num_layers,
        )
    )
    return {
        "First-token": normalized_wasserstein_1(
            first_token_profile, grad_profile_beta_one
        ),
        "Identity/last-token": normalized_wasserstein_1(
            identity_profile, grad_profile_beta_one
        ),
        "Uniform": normalized_wasserstein_1(uniform_profile, grad_profile_beta_one),
        "Attention-only (lambda_t=1)": normalized_wasserstein_1(
            attention_only_profile,
            grad_profile_beta_one,
        ),
    }


def compute_stability(
    final_logits: dict[float, Float[np.ndarray, "prompts vocab"]],
    *,
    betas: tuple[float, ...],
) -> dict[float, dict[str, float]]:
    """
    Compute mean KL divergence and top-1 agreement against `beta=1.0` logits.

    Args:
        final_logits: Final-position vocabulary logits keyed by beta value.
        betas: Attention-branch scaling factors compared against `beta=1.0`.

    Returns:
        Dictionary mapping each non-unit beta value to KL divergence and top-1 agreement fraction.

    """
    stability: dict[float, dict[str, float]] = {}
    for beta in betas:
        if beta == 1.0:
            continue
        kl = kl_divergence(final_logits[beta], final_logits[1.0])
        top1_beta: Int[np.ndarray, " prompts"] = np.argmax(final_logits[beta], axis=-1)
        top1_one: Int[np.ndarray, " prompts"] = np.argmax(final_logits[1.0], axis=-1)
        top1_unchanged_fraction = float(np.mean(top1_beta == top1_one))
        stability[beta] = {
            "mean_kl": kl,
            "top1_unchanged_fraction": top1_unchanged_fraction,
        }
    return stability


def main(
    root: Annotated[
        Path,
        typer.Option(
            "--root",
            help="Intervention directory (<save_path>/intervention) with beta_<beta>/ subdirectories.",
        ),
    ],
    intervention_config: Annotated[
        Path,
        typer.Option("--intervention-config", help="Path to InterventionConfig YAML."),
    ] = DEFAULT_INTERVENTION_CONFIG_PATH,
    baseline_rollout_config: Annotated[
        Path | None,
        typer.Option(
            "--baseline-rollout-config",
            help="ALiBi RolloutConfig YAML defining baseline kernels.",
        ),
    ] = None,
    kernel_npz: Annotated[
        Path | None,
        typer.Option(
            "--kernel-npz", help="NPZ archive with RoPE unmixed transport kernels."
        ),
    ] = None,
    kernel_key: Annotated[
        str,
        typer.Option(
            "--kernel-key", help="Key inside --kernel-npz for the transport kernels."
        ),
    ] = "mean_transport_kernel",
    branch_stats: Annotated[
        Path | None,
        typer.Option(
            "--branch-stats",
            help="Baseline branch-statistics file (defaults to <root>/baseline_branch_stats.npz).",
        ),
    ] = None,
) -> None:
    """
    Assemble the no-refit beta-intervention report for ALiBi or RoPE models on CPU.

    Provide either `--baseline-rollout-config` (ALiBi content-free kernel YAML) or `--kernel-npz` (projection-aware RoPE transport kernels).

    Args:
        root: Intervention directory containing `beta_<beta>/` subdirectories.
        intervention_config: Path to the `InterventionConfig` YAML file.
        baseline_rollout_config: Optional ALiBi `RolloutConfig` YAML path defining baseline kernels.
        kernel_npz: Optional NPZ archive holding RoPE unmixed transport kernels.
        kernel_key: Array key selected inside `kernel_npz`.
        branch_stats: Optional path overriding `<root>/baseline_branch_stats.npz`.

    """
    if (baseline_rollout_config is None) == (kernel_npz is None):
        raise ValueError(
            "Provide exactly one of --baseline-rollout-config or --kernel-npz"
        )

    icfg = load_config(intervention_config, InterventionConfig)
    LoggerWrapper.initialize(icfg.logging_config, is_main_process=True)
    beta_values = icfg.betas
    is_sweep = icfg.sweep
    stem = "beta_sweep_results" if is_sweep else "beta_results"
    resolved_branch_stats = (
        branch_stats if branch_stats is not None else root / "baseline_branch_stats.npz"
    )

    shapley_schedules = load_shapley_schedules(resolved_branch_stats, betas=beta_values)
    calibration = "norm_shapley"
    attention_kernels = resolve_baseline_kernels(
        baseline_rollout_config=baseline_rollout_config,
        kernel_npz=kernel_npz,
        kernel_key=kernel_key,
        default_forward_stats=root.parent / "forward" / "forward_stats.npz",
    )
    raw, grad_profile, final_logits, predicted = load_beta_outputs(
        root,
        attention_kernels=attention_kernels,
        betas=beta_values,
        shapley_schedules=shapley_schedules,
    )

    w1 = {
        beta: normalized_wasserstein_1(predicted[beta], grad_profile[beta])
        for beta in beta_values
    }
    (
        delta_prefix_predicted,
        delta_recency_predicted,
        delta_prefix_measured,
        delta_recency_measured,
    ) = compute_deltas(
        predicted=predicted,
        grad_profile=grad_profile,
        betas=beta_values,
        tail_fraction=icfg.tail_fraction,
    )
    ci_prefix, ci_recency = compute_cis(
        raw,
        betas=beta_values,
        bootstrap_samples=icfg.bootstrap_samples,
        seed=icfg.seed,
        tail_fraction=icfg.tail_fraction,
    )
    baseline_w1 = compute_baseline_w1(
        attention_kernels,
        grad_profile_beta_one=grad_profile[1.0],
    )
    stability = compute_stability(final_logits, betas=beta_values)
    profile_trend = compute_profile_trend(
        raw=raw,
        predicted=predicted,
        grad_profile=grad_profile,
        betas=beta_values,
        bootstrap_samples=icfg.bootstrap_samples,
        seed=icfg.seed,
    )
    beta_sweep_trend = (
        compute_beta_sweep_trend(
            raw=raw,
            delta_prefix_predicted=delta_prefix_predicted,
            delta_recency_predicted=delta_recency_predicted,
            delta_prefix_measured=delta_prefix_measured,
            delta_recency_measured=delta_recency_measured,
            betas=beta_values,
            bootstrap_samples=icfg.bootstrap_samples,
            seed=icfg.seed,
            tail_fraction=icfg.tail_fraction,
        )
        if is_sweep
        else None
    )

    root.mkdir(parents=True, exist_ok=True)

    metrics_out: dict[str, object] = {
        "betas": beta_values,
        "w1": w1,
        "delta_prefix_predicted": delta_prefix_predicted,
        "delta_recency_predicted": delta_recency_predicted,
        "delta_prefix_measured": delta_prefix_measured,
        "delta_recency_measured": delta_recency_measured,
        "ci_prefix": ci_prefix,
        "ci_recency": ci_recency,
        "baseline_w1": baseline_w1,
        "stability": stability,
        "profile_trend": {
            beta: stats.as_dict() for beta, stats in profile_trend.items()
        },
        "beta_sweep_trend": beta_sweep_trend.as_dict()
        if beta_sweep_trend is not None
        else None,
        "bootstrap_samples": icfg.bootstrap_samples,
        "tail_fraction": icfg.tail_fraction,
        "seed": icfg.seed,
        "calibration": calibration,
        "lambda_schedules": shapley_schedules,
    }
    if kernel_npz is not None:
        metrics_out["kernel_source"] = str(kernel_npz)
    atomic_write_json(metrics_out, root / f"{stem}_metrics.json")
    LoggerWrapper.info(f"Wrote {stem}_metrics.json", root=str(root))


if __name__ == "__main__":
    typer.run(main)
