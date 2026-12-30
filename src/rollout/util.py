"""Utility and plotting functions for rollout analysis."""

from collections.abc import Mapping
from pathlib import Path
from typing import get_args

from jaxtyping import Float, Int
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import scienceplots

from src.metrics.metrics import (
    AggregationLevel,
    RolloutVariant,
    profile_distance_metrics,
)

_SCIENCEPLOTS_MODULE = scienceplots

AGGREGATION_TITLES: dict[str, str] = {
    "joint": "Product of corpus-mean kernels",
    "input_average": "Mean of per-sample rollouts",
    "mean_field": "Separate means",
}
VARIANT_COLORS: tuple[str, ...] = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")


def _apply_science_style() -> None:
    plt.style.use(["science", "bright", "grid", "no-latex"])
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "mathtext.fontset": "dejavusans",
        },
    )


def style_plot(ax: Axes, *, title: str | None) -> None:
    """
    Apply consistent paper typography and axis formatting to a Matplotlib axis.

    Args:
        ax: Target Matplotlib axis.
        title: Optional title displayed above the axis.

    """
    _apply_science_style()
    ax.set_xlabel("Token position", fontsize=14)
    ax.set_ylabel("$p^{{(T)}}(j)$", fontsize=14)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    ax.tick_params(axis="both", which="major", labelsize=11)
    if title is not None:
        ax.set_title(title)
    ax.margins(x=0.02)
    ax.grid(visible=True, which="major", alpha=0.2)


def plot_lambda_schedule(
    lambdas: Float[np.ndarray, " num_layers"],
    *,
    save_dir: Path | None,
) -> None:
    """
    Plot a layerwise mixing schedule and save or display the figure.

    Args:
        lambdas: One-dimensional array of mixing coefficients indexed by layer.
        save_dir: Optional directory receiving `lambda_schedule.pdf`; displays interactively when None.

    """
    _apply_science_style()
    fig, ax = plt.subplots(figsize=(4, 3), dpi=400)
    ax.plot(lambdas, marker="o", linewidth=1.5)
    style_plot(ax, title=None)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"$\lambda_t$")
    fig.tight_layout()
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_dir / "lambda_schedule.pdf", bbox_inches="tight", dpi=400)
        plt.close(fig)
    else:
        plt.show()


def plot_last_row_distribution(
    scores_product: Float[np.ndarray, "sequence_length sequence_length"],
    *,
    save_dir: Path | None,
) -> None:
    """
    Plot the final-token rollout influence distribution over input positions.

    Args:
        scores_product: Square rollout matrix `P^(T)`.
        save_dir: Optional directory receiving `last_row_distribution.pdf`; displays interactively when None.

    """
    sequence_length = scores_product.shape[0]
    row: Float[np.ndarray, " sequence_length"] = scores_product[-1].copy()
    positions: Int[np.ndarray, " sequence_length"] = np.arange(sequence_length)
    fig, ax = plt.subplots(figsize=(4, 3), dpi=400)
    ax.plot(positions, row, marker="o", linewidth=1.5)
    style_plot(ax, title=None)
    fig.tight_layout()
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            save_dir / "last_row_distribution.pdf", bbox_inches="tight", dpi=400
        )
        plt.close(fig)
    else:
        plt.show()


def plot_corpus_profile_comparison(
    profiles: Mapping[str, Mapping[str, Float[np.ndarray, " sequence_length"]]],
    *,
    measured: Float[np.ndarray, " sequence_length"],
    output_path: Path,
) -> None:
    """
    Save a three-panel comparison across aggregation levels for all rollout variants.

    Args:
        profiles: Nested mapping from aggregation level to variant influence profile.
        measured: Normalized measured token influence profile.
        output_path: Destination PDF file path.

    """
    aggregation_levels: tuple[str, ...] = get_args(AggregationLevel)
    rollout_variants: tuple[str, ...] = get_args(RolloutVariant)
    positions: Int[np.ndarray, " sequence_length"] = np.arange(measured.size)
    fig, axes = plt.subplots(
        1, len(aggregation_levels), figsize=(17.25, 4.1), dpi=200, sharey=True
    )
    for ax, aggregation in zip(axes, aggregation_levels, strict=True):
        ax.plot(positions, measured, color="black", linewidth=2.3, label="Measured")
        for color, variant in zip(VARIANT_COLORS, rollout_variants, strict=True):
            profile: Float[np.ndarray, " sequence_length"] = profiles[aggregation][
                variant
            ]
            w1 = profile_distance_metrics(measured, profile)["wasserstein_normalized"]
            ax.plot(
                positions,
                profile,
                color=color,
                linewidth=1.7,
                label=f"{variant} (W1={w1:.3f})",
            )
        ax.set_title(AGGREGATION_TITLES[aggregation])
        ax.set_xlabel("Token position")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Normalized influence")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_corpus_lambda_schedules(
    schedules: Mapping[str, Float[np.ndarray, " num_layers"]],
    *,
    confidence_intervals: Mapping[str, Float[np.ndarray, " num_layers"]],
    output_path: Path,
) -> None:
    """
    Save mean mixing schedules with 95% confidence bands across layers.

    Args:
        schedules: Mapping from lambda variant name to layerwise mean vector.
        confidence_intervals: Mapping from lambda variant name to 95% half-width vector.
        output_path: Destination PDF file path.

    """
    num_layers = schedules["norm_shapley"].size
    layers: Int[np.ndarray, " num_layers"] = np.arange(1, num_layers + 1)
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=200)
    series = (
        ("relative_norm", "#4477AA", "Relative norm"),
        ("norm_shapley", "#AA3377", "Norm-Shapley"),
    )
    for name, color, label in series:
        schedule: Float[np.ndarray, " num_layers"] = schedules[name]
        ci95: Float[np.ndarray, " num_layers"] = confidence_intervals[name]
        ax.plot(layers, schedule, color=color, linewidth=1.8, label=label)
        ax.fill_between(
            layers, schedule - ci95, schedule + ci95, color=color, alpha=0.16
        )
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"Effective attention mixing $\lambda_t$")
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def max_offdiag_mass(
    attention_scores: Float[np.ndarray, "sequence_length sequence_length"],
) -> float:
    """
    Compute the maximum off-diagonal mass `1 - min_i A[i, i]`.

    Args:
        attention_scores: Square row-stochastic attention matrix.

    Returns:
        Maximum off-diagonal mass over all rows.

    """
    return float(np.max(1.0 - np.diag(attention_scores)))


def row_entropy(
    scores_product: Float[np.ndarray, "sequence_length sequence_length"],
    *,
    eps: float,
) -> Float[np.ndarray, " sequence_length"]:
    """
    Compute the Shannon entropy of each row in `scores_product`.

    Args:
        scores_product: Two-dimensional matrix of row probability distributions.
        eps: Lower clipping bound preventing logarithms of zero.

    Returns:
        Per-row entropy in nats.

    """
    clipped: Float[np.ndarray, "sequence_length sequence_length"] = np.clip(
        scores_product, eps, 1.0
    )
    return np.asarray(-np.sum(clipped * np.log(clipped), axis=1), dtype=np.float64)
