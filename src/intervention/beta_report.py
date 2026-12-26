r"""
assemble the no-refit rollout prediction vs. measured-gradient beta table.

Pure CPU / config-driven -- no model forward passes here. Predicted profiles use the paper's
content-free ALiBi kernel (or saved RoPE unmixed transport kernels) and norm-Shapley schedules
computed from baseline forward branch statistics. Measured profiles come from the raw per-prompt
gradient tensors already saved on disk by ``src.intervention.beta_gradient``. No parameter is
fitted to the measured profiles.

Run, e.g.::

    uv run -m src.intervention.beta_report \
        --root results/fineweb-edu/256/mpt-7b/intervention \
        --baseline-rollout-config config/rollout/alibi/256/mpt-7b.yaml

"""

from collections.abc import Callable
from functools import partial
import json
import math
from pathlib import Path
from typing import Annotated, NamedTuple

import numpy as np
from scipy.stats import spearmanr
import structlog
import torch
import typer

from src.intervention.shapley_baseline import mean_shapley_schedule
from src.metrics.metrics import normalized_wasserstein_1
from src.rollout.lambda_schedule import CustomLambdaScheduleConfig
from src.rollout.main import ModelConfig, compute_model_results, rollout_last_row
from src.util.configs import DEFAULT_INTERVENTION_CONFIG_PATH, InterventionConfig
from src.util.pydantic import load_config

logger = structlog.get_logger()

DEFAULT_TAIL_FRACTION = 0.1
NEGATIVE_ENTRY_TOL = -1e-6
CAUSAL_LEAK_TOL = 1e-4
ROW_STOCHASTIC_TOL = 1e-4
MONOTONE_TOL = -1e-12


def identity_baseline(n: int) -> np.ndarray:
    """Return the identity rollout baseline matrix."""
    return np.eye(n)


def first_token_baseline(n: int) -> np.ndarray:
    """Return the first-token collapse rollout baseline matrix."""
    matrix = np.zeros((n, n))
    matrix[:, 0] = 1.0
    return matrix


def uniform_causal_baseline(n: int) -> np.ndarray:
    """Return the uniform causal rollout baseline matrix."""
    matrix = np.zeros((n, n))
    for row in range(n):
        matrix[row, : row + 1] = 1.0 / (row + 1)
    return matrix


def validate_rollout(matrix: np.ndarray, name: str) -> None:
    """Check nonnegativity, causality, and row normalization."""
    future = np.triu(np.ones(matrix.shape, dtype=bool), k=1)
    causal_leak = float(np.abs(matrix[future]).max()) if future.any() else 0.0
    row_error = float(np.abs(matrix.sum(axis=1) - 1.0).max())
    if (
        matrix.min() < NEGATIVE_ENTRY_TOL
        or causal_leak > CAUSAL_LEAK_TOL
        or row_error > ROW_STOCHASTIC_TOL
    ):
        raise ValueError(
            f"{name} is not a causal stochastic rollout: min={matrix.min():.3e}, "
            f"leak={causal_leak:.3e}, row_error={row_error:.3e}",
        )


def final_row(scores_product: np.ndarray) -> np.ndarray:
    """Return the normalized final row of a rollout matrix."""
    row = scores_product[-1].copy()
    total = row.sum()
    if total > 0:
        row = row / total
    return row


def load_shapley_schedules(
    branch_stats: Path, betas: tuple[float, ...]
) -> dict[float, list[float]]:
    """Compute corpus-mean counterfactual schedules from unmodified forward statistics."""
    payload = torch.load(branch_stats, map_location="cpu", weights_only=False)
    if payload.get("definition") != "frobenius_norm_shapley":
        raise ValueError(f"unsupported branch-statistics definition in {branch_stats}")
    statistics = payload["statistics"].to(torch.float64)
    schedules = {beta: mean_shapley_schedule(statistics, beta) for beta in betas}
    if not np.all(
        np.diff(np.asarray([schedules[beta] for beta in sorted(betas)]), axis=0) >= MONOTONE_TOL
    ):
        raise ValueError("norm-Shapley schedules are not monotone in beta")
    return schedules


def build_final_row(base_config: ModelConfig, lambdas: list[float], *, label: str) -> np.ndarray:
    """Compute and validate the predicted final-row rollout for a lambda schedule."""
    config = base_config.model_copy(
        update={"lambda_schedule_config": CustomLambdaScheduleConfig(lambdas_custom=lambdas)},
    )
    results = compute_model_results(config)
    validate_rollout(results.scores_product, label)
    return final_row(results.scores_product)


def predicted_profile(
    base_config: ModelConfig,
    transformed_schedule: list[float],
    beta: float,
) -> np.ndarray:
    """Build a prediction from the supplied norm-Shapley schedule."""
    return build_final_row(
        base_config,
        transformed_schedule,
        label=f"predicted P(beta={beta})",
    )


def normalize(profile: np.ndarray) -> np.ndarray:
    """Divide a profile vector by its total mass."""
    return profile / profile.sum()


def tail_width(length: int, tail_fraction: float = DEFAULT_TAIL_FRACTION) -> int:
    """Return the ceiling endpoint window width for a given sequence length and fraction."""
    return math.ceil(tail_fraction * length)


def prefix_mass(profile: np.ndarray, tail_fraction: float = DEFAULT_TAIL_FRACTION) -> float:
    """Sum influence mass over the leading ``tail_fraction`` of positions."""
    return float(np.sum(profile[: tail_width(profile.shape[0], tail_fraction)]))


def recency_mass(profile: np.ndarray, tail_fraction: float = DEFAULT_TAIL_FRACTION) -> float:
    """Sum influence mass over the trailing ``tail_fraction`` of positions."""
    return float(np.sum(profile[-tail_width(profile.shape[0], tail_fraction) :]))


def paired_bootstrap_ci(
    raw_beta: np.ndarray,
    raw_one: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    *,
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    """Percentile bootstrap CI for stat_fn(g_beta) - stat_fn(g_one), pairing the same resampled prompts."""
    rng = np.random.default_rng(seed)
    n = raw_beta.shape[0]
    diffs = np.empty(n_resamples)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        g_beta = normalize(raw_beta[idx].mean(axis=0))
        g_one = normalize(raw_one[idx].mean(axis=0))
        diffs[b] = stat_fn(g_beta) - stat_fn(g_one)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def kl_divergence(logits_beta: torch.Tensor, logits_one: torch.Tensor) -> float:
    """Mean per-prompt KL(P_beta || P_1) over the next-token distribution at the final position."""
    log_p_beta = torch.log_softmax(logits_beta, dim=-1)
    log_p_one = torch.log_softmax(logits_one, dim=-1)
    p_beta = log_p_beta.exp()
    kl = (p_beta * (log_p_beta - log_p_one)).sum(dim=-1)
    return float(kl.mean())


def load_base_config(baseline_rollout_config: Path) -> ModelConfig:
    """Load an ALiBi ``ModelConfig`` YAML used as the baseline rollout specification."""
    return load_config(baseline_rollout_config, ModelConfig)


def load_beta_outputs(
    root: Path,
    base_config: ModelConfig,
    betas: tuple[float, ...],
    shapley_schedules: dict[float, list[float]],
) -> tuple[
    dict[float, np.ndarray],
    dict[float, np.ndarray],
    dict[float, torch.Tensor],
    dict[float, np.ndarray],
]:
    """Load raw/aggregated gradient tensors per beta, and compute each beta's predicted profile."""
    raw: dict[float, np.ndarray] = {}
    grad_profile: dict[float, np.ndarray] = {}
    final_logits: dict[float, torch.Tensor] = {}
    predicted: dict[float, np.ndarray] = {}
    for beta in betas:
        beta_dir = root / f"beta_{beta}"
        raw[beta] = torch.load(
            beta_dir / "raw_gradient_profiles.pt", map_location="cpu", weights_only=True
        ).numpy()
        grad_profile[beta] = torch.load(
            beta_dir / "gradient_profile.pt",
            map_location="cpu",
            weights_only=True,
        ).numpy()
        final_logits[beta] = torch.load(
            beta_dir / "final_logits.pt", map_location="cpu", weights_only=True
        )
        predicted[beta] = predicted_profile(
            base_config,
            shapley_schedules[beta],
            beta,
        )
    return raw, grad_profile, final_logits, predicted


def compute_deltas(
    predicted: dict[float, np.ndarray],
    grad_profile: dict[float, np.ndarray],
    betas: tuple[float, ...],
    *,
    tail_fraction: float = DEFAULT_TAIL_FRACTION,
) -> tuple[dict[float, float], dict[float, float], dict[float, float], dict[float, float]]:
    """Compute predicted and measured prefix/recency mass shifts relative to ``beta=1.0``."""
    delta_prefix_predicted = {
        beta: prefix_mass(predicted[beta], tail_fraction)
        - prefix_mass(predicted[1.0], tail_fraction)
        for beta in betas
    }
    delta_recency_predicted = {
        beta: recency_mass(predicted[beta], tail_fraction)
        - recency_mass(predicted[1.0], tail_fraction)
        for beta in betas
    }
    delta_prefix_measured = {
        beta: prefix_mass(grad_profile[beta], tail_fraction)
        - prefix_mass(grad_profile[1.0], tail_fraction)
        for beta in betas
    }
    delta_recency_measured = {
        beta: recency_mass(grad_profile[beta], tail_fraction)
        - recency_mass(grad_profile[1.0], tail_fraction)
        for beta in betas
    }
    return (
        delta_prefix_predicted,
        delta_recency_predicted,
        delta_prefix_measured,
        delta_recency_measured,
    )


def compute_cis(
    raw: dict[float, np.ndarray],
    betas: tuple[float, ...],
    *,
    bootstrap_samples: int,
    seed: int,
    tail_fraction: float = DEFAULT_TAIL_FRACTION,
) -> tuple[dict[float, tuple[float, float]], dict[float, tuple[float, float]]]:
    """Compute paired bootstrap confidence intervals for prefix and recency mass shifts."""
    prefix_fn = partial(prefix_mass, tail_fraction=tail_fraction)
    recency_fn = partial(recency_mass, tail_fraction=tail_fraction)
    ci_prefix: dict[float, tuple[float, float]] = {}
    ci_recency: dict[float, tuple[float, float]] = {}
    for beta in betas:
        if beta == 1.0:
            continue
        ci_prefix[beta] = paired_bootstrap_ci(
            raw[beta], raw[1.0], prefix_fn, n_resamples=bootstrap_samples, seed=seed
        )
        ci_recency[beta] = paired_bootstrap_ci(
            raw[beta],
            raw[1.0],
            recency_fn,
            n_resamples=bootstrap_samples,
            seed=seed,
        )
    return ci_prefix, ci_recency


def delta_profile(profile: dict[float, np.ndarray], beta: float) -> np.ndarray:
    """Return the position-wise profile difference between ``beta`` and ``beta=1.0``."""
    return profile[beta] - profile[1.0]


def sign_agreement(delta_predicted: np.ndarray, delta_measured: np.ndarray) -> float:
    """
    Fraction of positions where the measured delta has the same sign as the predicted delta.

    Positions where the predicted delta is exactly zero make no directional claim and are excluded
    from both the numerator and denominator.
    """
    nonzero = delta_predicted != 0
    if not np.any(nonzero):
        return float("nan")
    agree = np.sign(delta_predicted[nonzero]) == np.sign(delta_measured[nonzero])
    return float(np.mean(agree))


def spearman_corr(delta_predicted: np.ndarray, delta_measured: np.ndarray) -> float:
    """Return Spearman rank correlation between predicted and measured deltas."""
    return float(spearmanr(delta_predicted, delta_measured)[0])  # pyright: ignore[reportArgumentType]


def paired_profile_bootstrap_ci(
    raw_beta: np.ndarray,
    raw_one: np.ndarray,
    delta_predicted: np.ndarray,
    stat_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    """
    Percentile bootstrap CI for stat_fn(delta_predicted, delta_measured_resampled).

    The predicted delta profile is a fixed, config-derived quantity (no prompt dependence), so only
    the measured side is resampled, pairing the same drawn prompt indices for beta and beta=1.0 --
    matching the convention already used by ``paired_bootstrap_ci``.
    """
    rng = np.random.default_rng(seed)
    n = raw_beta.shape[0]
    values = np.empty(n_resamples)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        g_beta = normalize(raw_beta[idx].mean(axis=0))
        g_one = normalize(raw_one[idx].mean(axis=0))
        values[b] = stat_fn(delta_predicted, g_beta - g_one)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


class ProfileTrendStats(NamedTuple):
    """Whole-profile trend statistics for one beta, point estimate plus paired-bootstrap CI."""

    sign_agreement: float
    sign_agreement_ci: tuple[float, float]
    spearman: float
    spearman_ci: tuple[float, float]

    def as_dict(self) -> dict[str, float | tuple[float, float]]:
        """Convert to a plain dict for JSON serialization (namedtuples serialize as lists otherwise)."""
        return self._asdict()


def compute_profile_trend(
    raw: dict[float, np.ndarray],
    predicted: dict[float, np.ndarray],
    grad_profile: dict[float, np.ndarray],
    betas: tuple[float, ...],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[float, ProfileTrendStats]:
    """Whole-profile (all positions) trend statistics, supplementary to the prefix/recency table."""
    trend: dict[float, ProfileTrendStats] = {}
    for beta in betas:
        if beta == 1.0:
            continue
        delta_predicted = delta_profile(predicted, beta)
        delta_measured = delta_profile(grad_profile, beta)
        trend[beta] = ProfileTrendStats(
            sign_agreement=sign_agreement(delta_predicted, delta_measured),
            sign_agreement_ci=paired_profile_bootstrap_ci(
                raw[beta],
                raw[1.0],
                delta_predicted,
                sign_agreement,
                n_resamples=bootstrap_samples,
                seed=seed,
            ),
            spearman=spearman_corr(delta_predicted, delta_measured),
            spearman_ci=paired_profile_bootstrap_ci(
                raw[beta],
                raw[1.0],
                delta_predicted,
                spearman_corr,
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
        """Convert to a plain dict for JSON serialization (namedtuples serialize as lists otherwise)."""
        return self._asdict()


def paired_sweep_bootstrap_ci(
    raw: dict[float, np.ndarray],
    betas_sorted: list[float],
    predicted_delta: dict[float, float],
    mass_fn: Callable[[np.ndarray], float],
    *,
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    """
    Percentile bootstrap CI for spearman(predicted_delta_by_beta, measured_delta_by_beta_resampled).

    All betas share the same underlying prompt set (one manifest reused across every beta run), so
    each resample draws one set of prompt indices and applies it consistently to every beta -- the
    same paired-resampling convention as ``paired_bootstrap_ci``/``paired_profile_bootstrap_ci``,
    extended from a single beta-vs-beta=1.0 comparison to the full beta sweep at once.
    """
    rng = np.random.default_rng(seed)
    n = raw[1.0].shape[0]
    pred = np.array([predicted_delta[beta] for beta in betas_sorted])
    values = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        g_one = normalize(raw[1.0][idx].mean(axis=0))
        mass_one = mass_fn(g_one)
        measured = np.array(
            [mass_fn(normalize(raw[beta][idx].mean(axis=0))) - mass_one for beta in betas_sorted]
        )
        values[i] = spearman_corr(pred, measured)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def compute_beta_sweep_trend(
    raw: dict[float, np.ndarray],
    delta_prefix_predicted: dict[float, float],
    delta_recency_predicted: dict[float, float],
    delta_prefix_measured: dict[float, float],
    *,
    delta_recency_measured: dict[float, float],
    betas: tuple[float, ...],
    bootstrap_samples: int,
    seed: int,
    tail_fraction: float = DEFAULT_TAIL_FRACTION,
) -> BetaSweepTrendStats:
    """
    Compute trend statistics across the beta axis.

    Tests whether the measured delta tracks the predicted delta as beta varies. Unlike the primary
    table's per-beta pairwise tests (each beta compared to beta=1.0 in isolation)
    or the full-profile statistics (per-beta, across positions), this correlates the *sequence* of
    deltas across all betas at once, a monotonic-trend
    test can find power in the shared direction across betas even where no single pairwise comparison
    clears significance on its own.
    """
    prefix_fn = partial(prefix_mass, tail_fraction=tail_fraction)
    recency_fn = partial(recency_mass, tail_fraction=tail_fraction)
    betas_sorted = sorted(betas)
    pred_prefix = np.array([delta_prefix_predicted[beta] for beta in betas_sorted])
    meas_prefix = np.array([delta_prefix_measured[beta] for beta in betas_sorted])
    pred_recency = np.array([delta_recency_predicted[beta] for beta in betas_sorted])
    meas_recency = np.array([delta_recency_measured[beta] for beta in betas_sorted])
    return BetaSweepTrendStats(
        prefix_trend=spearman_corr(pred_prefix, meas_prefix),
        prefix_trend_ci=paired_sweep_bootstrap_ci(
            raw,
            betas_sorted,
            delta_prefix_predicted,
            prefix_fn,
            n_resamples=bootstrap_samples,
            seed=seed,
        ),
        recency_trend=spearman_corr(pred_recency, meas_recency),
        recency_trend_ci=paired_sweep_bootstrap_ci(
            raw,
            betas_sorted,
            delta_recency_predicted,
            recency_fn,
            n_resamples=bootstrap_samples,
            seed=seed,
        ),
    )


def load_kernel_array(kernel_npz: Path, kernel_key: str) -> np.ndarray:
    """Load and validate unmixed layerwise transport kernels from an NPZ archive."""
    with np.load(kernel_npz) as artifact:
        if kernel_key not in artifact:
            available = ", ".join(artifact.files)
            raise KeyError(f"{kernel_key!r} not found in {kernel_npz}; available: {available}")
        attention = np.asarray(artifact[kernel_key], dtype=np.float64)
    if attention.ndim != 3 or attention.shape[-1] != attention.shape[-2]:
        raise ValueError(f"Expected [layers, n, n] transport kernels, got {attention.shape}")
    for layer_idx, kernel in enumerate(attention):
        validate_rollout(kernel, f"{kernel_key}[{layer_idx}]")
    return attention


def load_beta_outputs_from_kernels(
    root: Path,
    attention: np.ndarray,
    betas: tuple[float, ...],
    shapley_schedules: dict[float, list[float]],
) -> tuple[
    dict[float, np.ndarray],
    dict[float, np.ndarray],
    dict[float, torch.Tensor],
    dict[float, np.ndarray],
]:
    """Load raw/aggregated gradient tensors per beta, and predict profiles from saved kernels."""
    raw: dict[float, np.ndarray] = {}
    grad_profile: dict[float, np.ndarray] = {}
    final_logits: dict[float, torch.Tensor] = {}
    predicted: dict[float, np.ndarray] = {}
    attention_tensor = torch.from_numpy(attention)
    for beta in betas:
        beta_dir = root / f"beta_{beta}"
        raw[beta] = torch.load(
            beta_dir / "raw_gradient_profiles.pt", map_location="cpu", weights_only=True
        ).numpy()
        grad_profile[beta] = torch.load(
            beta_dir / "gradient_profile.pt",
            map_location="cpu",
            weights_only=True,
        ).numpy()
        final_logits[beta] = torch.load(
            beta_dir / "final_logits.pt", map_location="cpu", weights_only=True
        )
        schedule_tensor = torch.tensor(shapley_schedules[beta], dtype=torch.float64)
        predicted[beta] = rollout_last_row(attention_tensor, schedule_tensor).numpy()
    return raw, grad_profile, final_logits, predicted


def compute_baseline_w1(
    base_config: ModelConfig | None,
    num_layers: int,
    grad_profile_beta_one: np.ndarray,
    *,
    attention_kernels: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute normalized W1 distances from baseline rollouts to the ``beta=1.0`` profile."""
    seq_len = int(grad_profile_beta_one.shape[0])
    identity_profile = identity_baseline(seq_len)[-1]
    first_token_profile = first_token_baseline(seq_len)[-1]
    uniform_profile = uniform_causal_baseline(seq_len)[-1]
    if base_config is not None:
        attention_only_profile = build_final_row(
            base_config,
            [1.0] * num_layers,
            label="attention-only (lambda=1) baseline",
        )
    elif attention_kernels is not None:
        attention_only_profile = rollout_last_row(
            torch.from_numpy(attention_kernels),
            torch.ones(num_layers, dtype=torch.float64),
        ).numpy()
    else:
        raise ValueError("Provide either base_config or attention_kernels")
    return {
        "First-token": normalized_wasserstein_1(first_token_profile, grad_profile_beta_one),
        "Identity/last-token": normalized_wasserstein_1(identity_profile, grad_profile_beta_one),
        "Uniform": normalized_wasserstein_1(uniform_profile, grad_profile_beta_one),
        "Attention-only (lambda_t=1)": normalized_wasserstein_1(
            attention_only_profile, grad_profile_beta_one
        ),
    }


def compute_stability(
    final_logits: dict[float, torch.Tensor], betas: tuple[float, ...]
) -> dict[float, dict[str, float]]:
    """Compute mean KL divergence and top-1 agreement against ``beta=1.0`` logits."""
    stability: dict[float, dict[str, float]] = {}
    for beta in betas:
        if beta == 1.0:
            continue
        kl = kl_divergence(final_logits[beta], final_logits[1.0])
        top1_beta = final_logits[beta].argmax(dim=-1)
        top1_one = final_logits[1.0].argmax(dim=-1)
        top1_unchanged_fraction = float((top1_beta == top1_one).float().mean())
        stability[beta] = {"mean_kl": kl, "top1_unchanged_fraction": top1_unchanged_fraction}
    return stability


def parse_betas(betas: str) -> tuple[float, ...]:
    """Parse, deduplicate, sort, and validate a comma-separated list of betas including 1.0."""
    parsed = tuple(sorted({float(b) for b in betas.split(",")}))
    if 1.0 not in parsed:
        raise ValueError(f"betas must include 1.0 (the fixed reference point), got {betas}")
    return parsed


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
            "--baseline-rollout-config", help="ALiBi ModelConfig YAML defining baseline kernels."
        ),
    ] = None,
    kernel_npz: Annotated[
        Path | None,
        typer.Option("--kernel-npz", help="NPZ archive with RoPE unmixed transport kernels."),
    ] = None,
    kernel_key: Annotated[
        str,
        typer.Option("--kernel-key", help="Key inside --kernel-npz for the transport kernels."),
    ] = "mean_transport_kernel",
    bootstrap_samples: Annotated[
        int | None,
        typer.Option("--bootstrap-samples", help="Override paired prompt-bootstrap resamples."),
    ] = None,
    tail_fraction: Annotated[
        float | None,
        typer.Option("--tail-fraction", help="Override prefix/recency endpoint fraction."),
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Override bootstrap seed.")] = None,
    betas: Annotated[
        str | None,
        typer.Option("--betas", help="Override comma-separated beta values (must include 1.0)."),
    ] = None,
    branch_stats: Annotated[
        Path | None,
        typer.Option(
            "--branch-stats",
            help="Baseline branch-statistics file (defaults to <root>/baseline_branch_stats.pt).",
        ),
    ] = None,
) -> None:
    """
    Assemble the no-refit beta-intervention report for ALiBi or RoPE models. CPU-only.

    Provide either ``--baseline-rollout-config`` (ALiBi content-free kernel YAML) or
    ``--kernel-npz`` (projection-aware RoPE transport kernels).
    """
    if (baseline_rollout_config is None) == (kernel_npz is None):
        raise ValueError("Provide exactly one of --baseline-rollout-config or --kernel-npz")

    icfg = load_config(intervention_config, InterventionConfig)
    beta_values = icfg.betas if betas is None else parse_betas(betas)
    is_sweep = beta_values != icfg.betas
    stem = "beta_sweep_results" if is_sweep else "beta_results"
    resolved_bootstrap_samples = (
        icfg.bootstrap_samples if bootstrap_samples is None else bootstrap_samples
    )
    resolved_tail_fraction = icfg.tail_fraction if tail_fraction is None else tail_fraction
    resolved_seed = icfg.seed if seed is None else seed
    resolved_branch_stats = (
        branch_stats if branch_stats is not None else root / "baseline_branch_stats.pt"
    )

    shapley_schedules = load_shapley_schedules(resolved_branch_stats, beta_values)
    calibration = "norm_shapley"
    base_config: ModelConfig | None = None
    attention_kernels: np.ndarray | None = None
    if baseline_rollout_config is not None:
        base_config = load_base_config(baseline_rollout_config)
        num_layers = base_config.num_layers
        raw, grad_profile, final_logits, predicted = load_beta_outputs(
            root,
            base_config,
            beta_values,
            shapley_schedules,
        )
    else:
        assert kernel_npz is not None
        attention_kernels = load_kernel_array(kernel_npz, kernel_key)
        num_layers = int(attention_kernels.shape[0])
        raw, grad_profile, final_logits, predicted = load_beta_outputs_from_kernels(
            root,
            attention_kernels,
            beta_values,
            shapley_schedules,
        )

    w1 = {
        beta: normalized_wasserstein_1(predicted[beta], grad_profile[beta]) for beta in beta_values
    }
    (
        delta_prefix_predicted,
        delta_recency_predicted,
        delta_prefix_measured,
        delta_recency_measured,
    ) = compute_deltas(
        predicted,
        grad_profile,
        beta_values,
        tail_fraction=resolved_tail_fraction,
    )
    ci_prefix, ci_recency = compute_cis(
        raw,
        beta_values,
        bootstrap_samples=resolved_bootstrap_samples,
        seed=resolved_seed,
        tail_fraction=resolved_tail_fraction,
    )
    baseline_w1 = compute_baseline_w1(
        base_config,
        num_layers,
        grad_profile[1.0],
        attention_kernels=attention_kernels,
    )
    stability = compute_stability(final_logits, beta_values)
    profile_trend = compute_profile_trend(
        raw,
        predicted,
        grad_profile,
        beta_values,
        bootstrap_samples=resolved_bootstrap_samples,
        seed=resolved_seed,
    )
    beta_sweep_trend = (
        compute_beta_sweep_trend(
            raw,
            delta_prefix_predicted,
            delta_recency_predicted,
            delta_prefix_measured,
            delta_recency_measured=delta_recency_measured,
            betas=beta_values,
            bootstrap_samples=resolved_bootstrap_samples,
            seed=resolved_seed,
            tail_fraction=resolved_tail_fraction,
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
        "profile_trend": {beta: stats.as_dict() for beta, stats in profile_trend.items()},
        "beta_sweep_trend": beta_sweep_trend.as_dict() if beta_sweep_trend is not None else None,
        "bootstrap_samples": resolved_bootstrap_samples,
        "tail_fraction": resolved_tail_fraction,
        "seed": resolved_seed,
        "calibration": calibration,
        "lambda_schedules": shapley_schedules,
    }
    if kernel_npz is not None:
        metrics_out["kernel_source"] = str(kernel_npz)
    (root / f"{stem}_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    logger.info(f"Wrote {stem}_metrics.json", root=str(root))


if __name__ == "__main__":
    typer.run(main)
