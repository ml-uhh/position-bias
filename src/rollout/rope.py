"""Evaluate causal RoPE forward-source rollouts on CPU from saved forward statistics."""

import csv
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import pydantic
import structlog
import torch
import typer

from src.metrics.metrics import (
    LAMBDA_VARIANT_NAMES,
    ROLLOUT_VARIANT_NAMES,
    profile_distance_metrics,
)
from src.util.profiles import load_measured_profile, normalize_profile
from src.util.pydantic import load_config

logger = structlog.get_logger()

AGGREGATION_LEVELS: tuple[str, str, str] = ("joint", "input_average", "mean_field")


class RopeRolloutConfig(pydantic.BaseModel):
    """Configuration for pure-CPU forward source-vector rollout on a causal RoPE model."""

    sequence_length: pydantic.PositiveInt = pydantic.Field(
        description="Sequence length (number of tokens)",
    )
    num_layers: pydantic.PositiveInt = pydantic.Field(
        description="Expected number of transformer decoder layers",
    )
    model_id: str = pydantic.Field(
        description="Hugging Face model identifier",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


def _rollout(kernels: torch.Tensor) -> torch.Tensor:
    batch_size, _, sequence_length, _ = kernels.shape
    profile = torch.zeros(
        batch_size,
        sequence_length,
        device=kernels.device,
        dtype=torch.float64,
    )
    profile[:, -1] = 1.0
    for layer_idx in range(kernels.shape[1] - 1, -1, -1):
        profile = torch.bmm(
            profile.unsqueeze(1),
            kernels[:, layer_idx].double(),
        ).squeeze(1)
    return profile / profile.sum(dim=-1, keepdim=True).clamp_min(1e-300)


def _mix_raw_attention(
    attention: torch.Tensor,
    lambdas: torch.Tensor,
) -> torch.Tensor:
    sequence_length = attention.shape[-1]
    identity = torch.eye(
        sequence_length,
        device=attention.device,
        dtype=attention.dtype,
    )[None, None]
    return (1.0 - lambdas[:, :, None, None]) * identity + lambdas[:, :, None, None] * attention


def _mean_and_ci95(values: torch.Tensor, sample_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    mean = values.mean(dim=0)
    variance = (values.square().mean(dim=0) - mean.square()).clamp_min(0.0)
    ci95 = 1.96 * torch.sqrt(variance / sample_count)
    return mean, ci95


def main(  # noqa: C901, PLR0912, PLR0915
    rollout_config: Annotated[
        Path | None,
        typer.Argument(help="Optional RopeRolloutConfig YAML defining RoPE rollout settings."),
    ] = None,
    run_dir: Annotated[
        Path | None,
        typer.Argument(
            help="Canonical run directory (<save_path>) containing forward/ and attribution/.",
        ),
    ] = None,
    forward_stats: Annotated[
        Path | None,
        typer.Option("--forward-stats", help="Override path to forward_stats.npz."),
    ] = None,
    measured_profile: Annotated[
        Path | None,
        typer.Option(
            "--measured-profile", help="Override measured attribution profile (.npy/.pt)."
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Override output directory."),
    ] = None,
    layer: Annotated[
        int,
        typer.Option("--layer", help="Layer index when measured profile is 2D."),
    ] = -1,
) -> None:
    """Run pure-CPU forward-source rollout analysis for a causal RoPE model."""
    rcfg = load_config(rollout_config, RopeRolloutConfig) if rollout_config is not None else None
    resolved_forward_stats = (
        forward_stats
        if forward_stats is not None
        else (run_dir / "forward" / "forward_stats.npz" if run_dir is not None else None)
    )
    if resolved_forward_stats is None:
        raise ValueError("Provide run_dir or --forward-stats")
    resolved_measured_profile = (
        measured_profile
        if measured_profile is not None
        else (
            run_dir / "attribution" / "output_prob_input_grad_l2_mean.npy"
            if run_dir is not None
            else None
        )
    )
    if resolved_measured_profile is None:
        raise ValueError("Provide run_dir or --measured-profile")
    resolved_output_dir = (
        output_dir
        if output_dir is not None
        else (run_dir / "rollout" if run_dir is not None else None)
    )
    if resolved_output_dir is None:
        raise ValueError("Provide run_dir or --output-dir")
    forward_stats = resolved_forward_stats
    measured_profile = resolved_measured_profile
    output_dir = resolved_output_dir

    with np.load(forward_stats) as archive:
        if bool(archive["kernel_only"]):
            raise ValueError("Cannot run full rollout from --kernel-only forward stats")
        model_id = str(archive["model_id"])
        sequence_length = int(archive["sequence_length"])
        num_layers = int(archive["num_layers"])
        sample_count = int(archive["sample_count"])
        batches_processed = int(archive["batches_processed"])

        if sample_count == 0:
            raise RuntimeError("No samples were processed")
        if rcfg is not None:
            if rcfg.sequence_length != sequence_length:
                raise ValueError("Forward stats and rollout sequence lengths differ")
            if rcfg.model_id != model_id:
                raise ValueError("Forward stats and rollout model IDs differ")
            if rcfg.num_layers != num_layers:
                raise ValueError(
                    f"Rollout config expects {rcfg.num_layers} layers, "
                    f"forward stats have {num_layers}",
                )

        per_sample = {
            name: torch.from_numpy(np.asarray(archive[f"lambdas_{name}"], dtype=np.float64))
            for name in LAMBDA_VARIANT_NAMES
        }
        mean_transport_kernel = torch.from_numpy(
            np.asarray(archive["mean_transport_kernel"], dtype=np.float32),
        )
        identity = torch.eye(sequence_length, dtype=torch.float32)[None]
        joint_kernels = {
            "attention_only": mean_transport_kernel,
            "fixed_half": 0.5 * identity + 0.5 * mean_transport_kernel,
            "relative_norm": torch.from_numpy(
                np.asarray(archive["mixed_kernel_relative_norm"], dtype=np.float32),
            ),
            "norm_shapley": torch.from_numpy(
                np.asarray(archive["mixed_kernel_norm_shapley"], dtype=np.float32),
            ),
        }
        input_profiles = {
            name: normalize_profile(
                np.asarray(archive[f"input_profile_{name}"], dtype=np.float64),
            )
            for name in ROLLOUT_VARIANT_NAMES
        }

    mean_schedules: dict[str, torch.Tensor] = {}
    ci95_schedules: dict[str, torch.Tensor] = {}
    for name in LAMBDA_VARIANT_NAMES:
        mean_schedules[name], ci95_schedules[name] = _mean_and_ci95(per_sample[name], sample_count)

    reference = mean_schedules["norm_shapley"].unsqueeze(0)
    mean_field_kernels = {
        "attention_only": mean_transport_kernel,
        "fixed_half": _mix_raw_attention(
            mean_transport_kernel.unsqueeze(0),
            torch.full_like(reference, 0.5).float(),
        )[0],
        "relative_norm": _mix_raw_attention(
            mean_transport_kernel.unsqueeze(0),
            mean_schedules["relative_norm"].unsqueeze(0).float(),
        )[0],
        "norm_shapley": _mix_raw_attention(
            mean_transport_kernel.unsqueeze(0),
            mean_schedules["norm_shapley"].unsqueeze(0).float(),
        )[0],
    }

    profiles: dict[str, dict[str, np.ndarray]] = {
        "joint": {
            name: normalize_profile(_rollout(joint_kernels[name].unsqueeze(0))[0].numpy())
            for name in ROLLOUT_VARIANT_NAMES
        },
        "input_average": input_profiles,
        "mean_field": {
            name: normalize_profile(_rollout(mean_field_kernels[name].unsqueeze(0))[0].numpy())
            for name in ROLLOUT_VARIANT_NAMES
        },
    }

    measured = load_measured_profile(measured_profile, layer)
    results: list[dict[str, str | float]] = [
        {
            "aggregation": aggregation,
            "variant": name,
            **profile_distance_metrics(measured, profiles[aggregation][name]),
        }
        for aggregation in AGGREGATION_LEVELS
        for name in ROLLOUT_VARIANT_NAMES
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    np.savetxt(
        output_dir / "lambda_schedule.csv",
        np.column_stack(
            (
                np.arange(num_layers),
                mean_schedules["relative_norm"].numpy(),
                (mean_schedules["relative_norm"] - ci95_schedules["relative_norm"]).numpy(),
                (mean_schedules["relative_norm"] + ci95_schedules["relative_norm"]).numpy(),
                mean_schedules["norm_shapley"].numpy(),
                (mean_schedules["norm_shapley"] - ci95_schedules["norm_shapley"]).numpy(),
                (mean_schedules["norm_shapley"] + ci95_schedules["norm_shapley"]).numpy(),
            ),
        ),
        delimiter=",",
        header=(
            "layer,relative_norm_mean,relative_norm_ci95_lower,relative_norm_ci95_upper,"
            "norm_shapley_mean,norm_shapley_ci95_lower,norm_shapley_ci95_upper"
        ),
        comments="",
    )
    np.savez(
        output_dir / "rollout_results.npz",
        allow_pickle=True,
        variant_names=np.asarray(ROLLOUT_VARIANT_NAMES),
        aggregation_levels=np.asarray(AGGREGATION_LEVELS),
        sample_count=np.asarray(sample_count),
        batches_processed=np.asarray(batches_processed),
        measured=measured,
        **{f"lambda_{name}": mean_schedules[name].numpy() for name in LAMBDA_VARIANT_NAMES},
        **{f"lambda_ci95_{name}": ci95_schedules[name].numpy() for name in LAMBDA_VARIANT_NAMES},
        **{f"profile_{name}": profiles["mean_field"][name] for name in ROLLOUT_VARIANT_NAMES},
        **{
            f"profile_{aggregation}_{name}": profiles[aggregation][name]
            for aggregation in AGGREGATION_LEVELS
            for name in ROLLOUT_VARIANT_NAMES
        },
    )

    positions = np.arange(sequence_length)
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    titles = {
        "joint": "Product of corpus-mean kernels",
        "input_average": "Mean of per-sample rollouts",
        "mean_field": "Separate means",
    }
    fig, axes = plt.subplots(1, len(AGGREGATION_LEVELS), figsize=(17.25, 4.1), dpi=200, sharey=True)
    for ax, aggregation in zip(axes, AGGREGATION_LEVELS, strict=True):
        ax.plot(positions, measured, color="black", linewidth=2.3, label="Measured")
        for color, name in zip(colors, ROLLOUT_VARIANT_NAMES, strict=True):
            profile = profiles[aggregation][name]
            metric = profile_distance_metrics(measured, profile)["wasserstein_normalized"]
            ax.plot(
                positions,
                profile,
                color=color,
                linewidth=1.7,
                label=f"{name} (W1={metric:.3f})",
            )
        ax.set_title(titles[aggregation])
        ax.set_xlabel("Token position")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Normalized influence")
    fig.tight_layout()
    fig.savefig(output_dir / "profile_comparison.png", bbox_inches="tight")
    fig.savefig(output_dir / "profile_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=200)
    layer_positions = np.arange(num_layers)
    series = (
        ("relative_norm", "#4477AA", "Relative norm"),
        ("norm_shapley", "#AA3377", "Norm-Shapley"),
    )
    for name, color, label in series:
        mean_curve = mean_schedules[name]
        ci_curve = ci95_schedules[name]
        ax.plot(layer_positions, mean_curve.numpy(), color=color, linewidth=2, label=label)
        ax.fill_between(
            layer_positions,
            (mean_curve - ci_curve).numpy(),
            (mean_curve + ci_curve).numpy(),
            color=color,
            alpha=0.2,
        )
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"Effective attention mixing $\lambda_t$")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "lambda_schedule.png", bbox_inches="tight")
    fig.savefig(output_dir / "lambda_schedule.pdf", bbox_inches="tight")
    plt.close(fig)

    logger.info(
        "Completed RoPE forward-source rollout",
        samples=sample_count,
        relative_norm_mean=mean_schedules["relative_norm"].tolist(),
        norm_shapley_mean=mean_schedules["norm_shapley"].tolist(),
        output_dir=str(output_dir),
    )


if __name__ == "__main__":
    typer.run(main)
