"""Evaluate ALiBi rollouts on CPU from saved forward branch statistics."""

import csv
import json
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import structlog
import torch
import typer

from src.metrics.metrics import (
    LAMBDA_VARIANT_NAMES,
    ROLLOUT_VARIANT_NAMES,
    normalized_wasserstein_1,
    profile_distance_metrics,
)
from src.rollout.main import (
    ModelConfig,
    compute_attention_kernels,
    rollout_last_row,
    rollout_last_rows,
)
from src.util.profiles import load_measured_profile, normalize_profile
from src.util.pydantic import load_config

logger = structlog.get_logger()

_KERNEL_3D = 3
_KERNEL_4D = 4


def _load_attention(path: Path, sequence_length: int) -> torch.Tensor:
    loaded = torch.load(path, map_location="cpu").float()
    if loaded.ndim == _KERNEL_4D:
        loaded = loaded.mean(dim=1)
    if loaded.ndim != _KERNEL_3D or loaded.shape[-2:] != (sequence_length, sequence_length):
        raise ValueError(f"Unexpected attention-kernel shape: {tuple(loaded.shape)}")
    return loaded.double()


def _load_rollout_attention(path: Path, sequence_length: int) -> torch.Tensor:
    rollout_config = load_config(path, ModelConfig)
    if rollout_config.sequence_length != sequence_length:
        raise ValueError("Forward stats and rollout sequence lengths differ")
    return torch.from_numpy(np.stack(compute_attention_kernels(rollout_config))).double()


def _write_lambda_schedule_csv(
    path: Path,
    schedules: dict[str, np.ndarray],
    confidence_intervals: dict[str, np.ndarray],
) -> None:
    num_layers = schedules["norm_shapley"].size
    np.savetxt(
        path,
        np.column_stack(
            (
                np.arange(num_layers),
                schedules["relative_norm"],
                schedules["relative_norm"] - confidence_intervals["relative_norm"],
                schedules["relative_norm"] + confidence_intervals["relative_norm"],
                schedules["norm_shapley"],
                schedules["norm_shapley"] - confidence_intervals["norm_shapley"],
                schedules["norm_shapley"] + confidence_intervals["norm_shapley"],
            ),
        ),
        delimiter=",",
        header=(
            "layer,relative_norm_mean,relative_norm_ci95_lower,relative_norm_ci95_upper,"
            "norm_shapley_mean,norm_shapley_ci95_lower,norm_shapley_ci95_upper"
        ),
        comments="",
    )


def _save_results(
    output_dir: Path,
    measured: np.ndarray,
    schedules: dict[str, np.ndarray],
    profiles: dict[str, np.ndarray],
    input_profiles: dict[str, np.ndarray],
    confidence_intervals: dict[str, np.ndarray],
    metrics: dict[str, dict[str, float]],
    sample_count: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "rollout_results.npz",
        allow_pickle=True,
        sample_count=np.asarray(sample_count),
        measured=measured,
        **{f"lambda_{name}": value for name, value in schedules.items()},
        **{f"lambda_ci95_{name}": value for name, value in confidence_intervals.items()},
        **{f"profile_{name}": value for name, value in profiles.items()},
        **{f"input_profile_{name}": input_profiles[name] for name in LAMBDA_VARIANT_NAMES},
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "num_samples": sample_count,
                "metrics": metrics,
                "lambda_schedules": {name: values.tolist() for name, values in schedules.items()},
            },
            stream,
            indent=2,
        )
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["variant", *next(iter(metrics.values())).keys()],
        )
        writer.writeheader()
        for name, values in metrics.items():
            writer.writerow({"variant": name, **values})
    _write_lambda_schedule_csv(output_dir / "lambda_schedule.csv", schedules, confidence_intervals)

    positions = np.arange(measured.size)
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=200)
    ax.semilogy(positions, measured, color="black", linewidth=2.2, label="Measured")
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    for (name, profile), color in zip(profiles.items(), colors, strict=True):
        w1 = metrics[name]["wasserstein_normalized"]
        ax.semilogy(
            positions,
            np.maximum(profile, 1e-12),
            color=color,
            linewidth=1.65,
            label=f"{name} (W1={w1:.3f})",
        )
    ax.set(xlabel="Token position", ylabel="Normalized influence", xlim=(0, measured.size - 1))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "profile_comparison.png", bbox_inches="tight")
    fig.savefig(output_dir / "profile_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    layers = np.arange(1, schedules["norm_shapley"].size + 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    series = (
        ("relative_norm", "#4477AA", "Relative norm"),
        ("norm_shapley", "#AA3377", "Norm-Shapley"),
    )
    for name, color, label in series:
        schedule = schedules[name]
        ci95 = confidence_intervals[name]
        ax.plot(layers, schedule, color=color, linewidth=1.7, label=label)
        ax.fill_between(layers, schedule - ci95, schedule + ci95, color=color, alpha=0.14)
    ax.set(xlabel="Layer", ylabel=r"Effective attention mixing $\lambda_t$")
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "lambda_schedule.png", bbox_inches="tight")
    fig.savefig(output_dir / "lambda_schedule.pdf", bbox_inches="tight")
    plt.close(fig)


def main(  # noqa: C901, PLR0912, PLR0915
    rollout_config: Annotated[
        Path | None,
        typer.Argument(help="ALiBi ModelConfig YAML defining kernels."),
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
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Override directory to write rollout results."),
    ] = None,
    attention_kernel: Annotated[
        Path | None,
        typer.Option(
            "--attention-kernel",
            help="Saved attention-kernel tensor (.pt) instead of rollout_config.",
        ),
    ] = None,
    measured_profile: Annotated[
        Path | None,
        typer.Option(
            "--measured-profile",
            help="Override measured influence profile (.npy/.pt).",
        ),
    ] = None,
    approximation_only: Annotated[
        bool,
        typer.Option(
            "--approximation-only",
            help="Skip measured-profile comparison and write approximation-only metrics.",
        ),
    ] = False,
    layer: Annotated[
        int,
        typer.Option("--layer", help="Layer index when measured profile is 2D."),
    ] = -1,
) -> None:
    """Evaluate ALiBi rollouts on CPU from saved forward branch statistics."""
    if (attention_kernel is None) == (rollout_config is None):
        raise ValueError("Provide exactly one of rollout_config or --attention-kernel")

    resolved_forward_stats = (
        forward_stats
        if forward_stats is not None
        else (run_dir / "forward" / "forward_stats.npz" if run_dir is not None else None)
    )
    if resolved_forward_stats is None:
        raise ValueError("Provide run_dir or --forward-stats")
    resolved_output_dir = (
        output_dir
        if output_dir is not None
        else (run_dir / "rollout" if run_dir is not None else None)
    )
    if resolved_output_dir is None:
        raise ValueError("Provide run_dir or --output-dir")
    resolved_measured_profile = (
        None
        if approximation_only
        else (
            measured_profile
            if measured_profile is not None
            else (
                run_dir / "attribution" / "output_prob_input_grad_l2_mean.npy"
                if run_dir is not None
                else None
            )
        )
    )
    forward_stats = resolved_forward_stats
    output_dir = resolved_output_dir
    measured_profile = resolved_measured_profile

    with np.load(forward_stats) as archive:
        sample_count = int(archive["sample_count"])
        if sample_count == 0:
            raise RuntimeError("No samples were evaluated")
        sequence_length = int(archive["sequence_length"])
        num_layers = int(archive["num_layers"])
        per_sample = {
            name: torch.from_numpy(np.asarray(archive[f"lambdas_{name}"], dtype=np.float64))
            for name in LAMBDA_VARIANT_NAMES
        }

    if attention_kernel is not None:
        attention = _load_attention(attention_kernel, sequence_length)
    else:
        assert rollout_config is not None
        attention = _load_rollout_attention(rollout_config, sequence_length)
    if attention.shape[0] != num_layers:
        raise ValueError(
            f"Attention has {attention.shape[0]} layers, forward stats have {num_layers}",
        )

    schedules: dict[str, np.ndarray] = {}
    confidence_intervals: dict[str, np.ndarray] = {}
    for name in LAMBDA_VARIANT_NAMES:
        values = per_sample[name]
        if values.shape != (sample_count, num_layers):
            raise ValueError(
                f"Expected lambdas_{name} shape {(sample_count, num_layers)}, "
                f"got {tuple(values.shape)}",
            )
        mean = values.mean(dim=0)
        variance = (values.square().mean(dim=0) - mean.square()).clamp_min(0.0)
        schedules[name] = mean.numpy()
        confidence_intervals[name] = (1.96 * torch.sqrt(variance / sample_count)).numpy()

    reference_schedule = torch.from_numpy(schedules["norm_shapley"])
    profiles = {
        "attention_only": normalize_profile(
            rollout_last_row(attention, torch.ones_like(reference_schedule)).numpy(),
        ),
        "fixed_half": normalize_profile(
            rollout_last_row(attention, torch.full_like(reference_schedule, 0.5)).numpy(),
        ),
        "relative_norm": normalize_profile(
            rollout_last_row(attention, torch.from_numpy(schedules["relative_norm"])).numpy(),
        ),
        "norm_shapley": normalize_profile(
            rollout_last_row(attention, torch.from_numpy(schedules["norm_shapley"])).numpy(),
        ),
    }
    input_profiles = {
        "attention_only": profiles["attention_only"],
        "fixed_half": profiles["fixed_half"],
        **{
            name: normalize_profile(
                rollout_last_rows(attention, per_sample[name]).mean(dim=0).numpy(),
            )
            for name in LAMBDA_VARIANT_NAMES
        },
    }
    approximation_rows: list[dict[str, str | float]] = []
    for variant in ROLLOUT_VARIANT_NAMES:
        cross_layer = normalized_wasserstein_1(input_profiles[variant], profiles[variant])
        approximation_rows.append(
            {
                "variant": variant,
                "cross_layer": cross_layer,
                "within_layer": 0.0,
                "combined": cross_layer,
            },
        )

    if measured_profile is None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_dir / "approximation_results.npz",
            allow_pickle=True,
            sample_count=np.asarray(sample_count),
            **{f"profile_{name}": profiles[name] for name in ROLLOUT_VARIANT_NAMES},
            **{f"input_profile_{name}": input_profiles[name] for name in LAMBDA_VARIANT_NAMES},
            **{f"lambda_{name}": value for name, value in schedules.items()},
            **{f"lambda_ci95_{name}": value for name, value in confidence_intervals.items()},
        )
        with (output_dir / "approximation_metrics.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(approximation_rows[0]))
            writer.writeheader()
            writer.writerows(approximation_rows)
        with (output_dir / "approximation_summary.json").open("w", encoding="utf-8") as stream:
            json.dump(
                {
                    "num_samples": sample_count,
                    "metrics": {
                        row["variant"]: {
                            "cross_layer": row["cross_layer"],
                            "within_layer": row["within_layer"],
                            "combined": row["combined"],
                        }
                        for row in approximation_rows
                    },
                },
                stream,
                indent=2,
            )
        for row in approximation_rows:
            logger.info("ALiBi approximation metric", **row)
        return

    measured = load_measured_profile(measured_profile, layer)
    metrics = {
        name: profile_distance_metrics(measured, profile) for name, profile in profiles.items()
    }
    _save_results(
        output_dir,
        measured,
        schedules,
        profiles,
        input_profiles,
        confidence_intervals,
        metrics,
        sample_count,
    )
    with (output_dir / "approximation_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(approximation_rows[0]))
        writer.writeheader()
        writer.writerows(approximation_rows)
    for name, values in metrics.items():
        logger.info("ALiBi rollout metric", variant=name, w1=values["wasserstein_normalized"])


if __name__ == "__main__":
    typer.run(main)
