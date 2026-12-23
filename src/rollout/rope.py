"""Evaluate causal RoPE forward-source rollouts on CPU from saved forward statistics."""

import csv
from pathlib import Path
from typing import Annotated, Literal

import matplotlib.pyplot as plt
import numpy as np
import pydantic
import structlog
import torch
import typer

from src.metrics.metrics import LAMBDA_VARIANT_NAMES, profile_distance_metrics
from src.util.profiles import load_measured_profile, normalize_profile
from src.util.pydantic import load_config

logger = structlog.get_logger()

VariantSet = Literal["paper", "diagnostic"]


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
    variant_set: VariantSet = pydantic.Field(
        default="paper",
        description="Rollout variant suite ('paper' or 'diagnostic')",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


_DIAGNOSTIC_NAMES = [
    "Standard attention plus measured lambda",
    "Standard attention plus three-norm Frobenius lambda",
    "Standard attention plus three-norm token-mean lambda",
    "Standard attention plus three-norm ratio-of-mean-norms lambda",
    "Forward ALTI attention kernel plus measured lambda",
    "Forward ALTI attention kernel plus three-norm Frobenius lambda",
    "Forward ALTI attention kernel plus three-norm token-mean lambda",
    "Forward ALTI attention kernel plus three-norm ratio-of-mean-norms lambda",
    "Forward ALTI post-attention",
    "Forward ALTI full block",
    "Standard attention only",
    "Forward ALTI attention only",
]
_PAPER_NAMES = [
    "Forward ALTI attention kernel plus three-norm Frobenius lambda",
    "Forward ALTI attention kernel plus fixed-half lambda",
    "Forward ALTI attention only",
]

_NAME_TO_SLUG = {
    "Standard attention plus measured lambda": "std_original",
    "Standard attention plus three-norm Frobenius lambda": "std_three_norm_frobenius",
    "Standard attention plus three-norm token-mean lambda": "std_three_norm_token_mean",
    "Standard attention plus three-norm ratio-of-mean-norms lambda": (
        "std_three_norm_ratio_of_token_mean_norms"
    ),
    "Forward ALTI attention kernel plus measured lambda": "alti_original",
    "Forward ALTI attention kernel plus three-norm Frobenius lambda": "alti_three_norm_frobenius",
    "Forward ALTI attention kernel plus three-norm token-mean lambda": "alti_three_norm_token_mean",
    "Forward ALTI attention kernel plus three-norm ratio-of-mean-norms lambda": (
        "alti_three_norm_ratio_of_token_mean_norms"
    ),
    "Forward ALTI attention kernel plus fixed-half lambda": "alti_fixed_half",
    "Forward ALTI post-attention": "alti_post_attention",
    "Forward ALTI full block": "alti_full_block",
    "Standard attention only": "std_attention_only",
    "Forward ALTI attention only": "alti_attention_only",
}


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
        typer.Option("--forward-stats", help="Override path to rope_forward_stats.npz."),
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
    variant_set: Annotated[
        VariantSet | None,
        typer.Option(
            "--variant-set",
            help="Use the three paper variants or the full diagnostic suite.",
        ),
    ] = None,
    layer: Annotated[
        int,
        typer.Option("--layer", help="Layer index when measured profile is 2D."),
    ] = -1,
) -> None:
    """Run pure-CPU forward-source rollout analysis for a causal RoPE model."""
    rcfg = load_config(rollout_config, RopeRolloutConfig) if rollout_config is not None else None
    resolved_variant_set: VariantSet = (
        (rcfg.variant_set if rcfg is not None else "paper") if variant_set is None else variant_set
    )
    default_subdir = "rollout_diagnostic" if resolved_variant_set == "diagnostic" else "rollout"
    resolved_forward_stats = (
        forward_stats
        if forward_stats is not None
        else (run_dir / "forward" / "rope_forward_stats.npz" if run_dir is not None else None)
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
        else (run_dir / default_subdir if run_dir is not None else None)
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
        include_diagnostic = bool(archive["include_diagnostic"])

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
        if resolved_variant_set == "diagnostic" and not include_diagnostic:
            raise ValueError(
                "Diagnostic variant_set requires forward stats measured with --include-diagnostic",
            )

        per_sample = {
            name: torch.from_numpy(np.asarray(archive[f"lambdas_{name}"], dtype=np.float64))
            for name in LAMBDA_VARIANT_NAMES
        }
        mean_standard_attention = torch.from_numpy(
            np.asarray(archive["mean_standard_attention"], dtype=np.float32),
        )
        mean_forward_alti_attention = torch.from_numpy(
            np.asarray(archive["mean_forward_alti_attention"], dtype=np.float32),
        )

        names = _PAPER_NAMES if resolved_variant_set == "paper" else _DIAGNOSTIC_NAMES
        identity = torch.eye(sequence_length, dtype=torch.float32)[None]

        mean_kernels: dict[str, torch.Tensor] = {}
        input_profiles: dict[str, np.ndarray] = {}
        for name in names:
            slug = _NAME_TO_SLUG[name]
            input_profiles[name] = normalize_profile(
                np.asarray(archive[f"input_profile_{slug}"], dtype=np.float64),
            )
            if slug == "alti_fixed_half":
                mean_kernels[name] = 0.5 * identity + 0.5 * mean_forward_alti_attention
            elif slug == "alti_attention_only":
                mean_kernels[name] = mean_forward_alti_attention
            elif slug == "std_attention_only":
                mean_kernels[name] = mean_standard_attention
            else:
                mean_kernels[name] = torch.from_numpy(
                    np.asarray(archive[f"mixed_kernel_{slug}"], dtype=np.float32),
                )

    mean_lambda, lambda_ci95 = _mean_and_ci95(per_sample["original"], sample_count)
    mean_three_norm_lambda, three_norm_lambda_ci95 = _mean_and_ci95(
        per_sample["three_norm_frobenius"], sample_count
    )
    mean_token_three_norm_lambda, token_three_norm_lambda_ci95 = _mean_and_ci95(
        per_sample["three_norm_token_mean"], sample_count
    )
    mean_mean_norm_three_norm_lambda, mean_norm_three_norm_lambda_ci95 = _mean_and_ci95(
        per_sample["three_norm_ratio_of_token_mean_norms"], sample_count
    )

    profiles: dict[str, dict[str, np.ndarray]] = {
        "Product of corpus-mean kernels": {},
        "Mean of per-sample rollouts": {},
        "Separate means": {},
    }
    for name in names:
        profiles["Product of corpus-mean kernels"][name] = normalize_profile(
            _rollout(mean_kernels[name].unsqueeze(0))[0].numpy(),
        )
        profiles["Mean of per-sample rollouts"][name] = input_profiles[name]

    if resolved_variant_set == "paper":
        fixed_half_mean = torch.full_like(mean_three_norm_lambda.unsqueeze(0), 0.5)
        separate_mean_variants = {
            names[0]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                mean_three_norm_lambda.unsqueeze(0).float(),
            )[0],
            names[1]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                fixed_half_mean.float(),
            )[0],
            names[2]: mean_forward_alti_attention,
        }
    else:
        separate_mean_variants = {
            names[0]: _mix_raw_attention(
                mean_standard_attention.unsqueeze(0),
                mean_lambda.unsqueeze(0).float(),
            )[0],
            names[1]: _mix_raw_attention(
                mean_standard_attention.unsqueeze(0),
                mean_three_norm_lambda.unsqueeze(0).float(),
            )[0],
            names[2]: _mix_raw_attention(
                mean_standard_attention.unsqueeze(0),
                mean_token_three_norm_lambda.unsqueeze(0).float(),
            )[0],
            names[3]: _mix_raw_attention(
                mean_standard_attention.unsqueeze(0),
                mean_mean_norm_three_norm_lambda.unsqueeze(0).float(),
            )[0],
            names[4]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                mean_lambda.unsqueeze(0).float(),
            )[0],
            names[5]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                mean_three_norm_lambda.unsqueeze(0).float(),
            )[0],
            names[6]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                mean_token_three_norm_lambda.unsqueeze(0).float(),
            )[0],
            names[7]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                mean_mean_norm_three_norm_lambda.unsqueeze(0).float(),
            )[0],
            names[10]: mean_standard_attention,
            names[11]: mean_forward_alti_attention,
        }
    for name, kernels in separate_mean_variants.items():
        profiles["Separate means"][name] = normalize_profile(
            _rollout(kernels.unsqueeze(0))[0].numpy(),
        )

    measured = load_measured_profile(measured_profile, layer)
    results: list[dict[str, str | float]] = []
    for aggregation, aggregation_profiles in profiles.items():
        for name, profile in aggregation_profiles.items():
            results.append(
                {
                    "aggregation": aggregation,
                    "variant": name,
                    **profile_distance_metrics(measured, profile),
                },
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "forward_source_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    np.savetxt(
        output_dir / "lambda_schedule.csv",
        np.column_stack(
            (
                np.arange(num_layers),
                mean_lambda.numpy(),
                (mean_lambda - lambda_ci95).numpy(),
                (mean_lambda + lambda_ci95).numpy(),
                mean_three_norm_lambda.numpy(),
                (mean_three_norm_lambda - three_norm_lambda_ci95).numpy(),
                (mean_three_norm_lambda + three_norm_lambda_ci95).numpy(),
                mean_token_three_norm_lambda.numpy(),
                (mean_token_three_norm_lambda - token_three_norm_lambda_ci95).numpy(),
                (mean_token_three_norm_lambda + token_three_norm_lambda_ci95).numpy(),
                mean_mean_norm_three_norm_lambda.numpy(),
                (mean_mean_norm_three_norm_lambda - mean_norm_three_norm_lambda_ci95).numpy(),
                (mean_mean_norm_three_norm_lambda + mean_norm_three_norm_lambda_ci95).numpy(),
            ),
        ),
        delimiter=",",
        header=(
            "layer,norm_ratio_mean,norm_ratio_ci95_lower,norm_ratio_ci95_upper,"
            "three_norm_frobenius_mean,three_norm_frobenius_ci95_lower,"
            "three_norm_frobenius_ci95_upper,three_norm_token_mean,"
            "three_norm_token_ci95_lower,three_norm_token_ci95_upper,"
            "three_norm_ratio_of_token_mean_norms,"
            "three_norm_ratio_of_token_mean_norms_ci95_lower,"
            "three_norm_ratio_of_token_mean_norms_ci95_upper"
        ),
        comments="",
    )
    np.savez(
        output_dir / "forward_source_profiles.npz",
        allow_pickle=True,
        variant_names=np.asarray(names),
        variant_set=np.asarray(resolved_variant_set),
        sample_count=np.asarray(sample_count),
        batches_processed=np.asarray(batches_processed),
        measured=measured,
        mean_lambda=mean_lambda.numpy(),
        lambda_ci95=lambda_ci95.numpy(),
        mean_three_norm_lambda=mean_three_norm_lambda.numpy(),
        three_norm_lambda_ci95=three_norm_lambda_ci95.numpy(),
        mean_token_three_norm_lambda=mean_token_three_norm_lambda.numpy(),
        token_three_norm_lambda_ci95=token_three_norm_lambda_ci95.numpy(),
        mean_mean_norm_three_norm_lambda=mean_mean_norm_three_norm_lambda.numpy(),
        mean_norm_three_norm_lambda_ci95=mean_norm_three_norm_lambda_ci95.numpy(),
        **{
            f"profile_{aggregation_index}_{variant_index}": profile
            for aggregation_index, aggregation_profiles in enumerate(profiles.values())
            for variant_index, profile in enumerate(aggregation_profiles.values())
        },
    )

    positions = np.arange(sequence_length)
    colors = [
        "#4477AA",
        "#66CCEE",
        "#009988",
        "#CCBB44",
        "#AA3377",
        "#EE99AA",
        "#228833",
        "#EE6677",
        "#BBBBBB",
        "#000000",
        "#332288",
        "#882255",
    ]
    fig, axes = plt.subplots(1, len(profiles), figsize=(17.25, 4.1), dpi=200, sharey=True)
    for ax, (aggregation, aggregation_profiles) in zip(axes, profiles.items(), strict=True):
        ax.plot(positions, measured, color="black", linewidth=2.3, label="Measured")
        for color, (name, profile) in zip(colors, aggregation_profiles.items(), strict=False):
            metric = profile_distance_metrics(measured, profile)["wasserstein_normalized"]
            ax.plot(
                positions,
                profile,
                color=color,
                linewidth=1.7,
                label=f"{name} (W1={metric:.3f})",
            )
        ax.set_title(aggregation)
        ax.set_xlabel("Token position")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Normalized influence")
    fig.tight_layout()
    fig.savefig(output_dir / "forward_source_rollout.png", bbox_inches="tight")
    fig.savefig(output_dir / "forward_source_rollout.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=200)
    layer_positions = np.arange(num_layers)
    series = (
        (mean_lambda, lambda_ci95, "#4477AA", "Original norm ratio"),
        (
            mean_token_three_norm_lambda,
            token_three_norm_lambda_ci95,
            "#009988",
            "Three-norm token mean",
        ),
        (
            mean_mean_norm_three_norm_lambda,
            mean_norm_three_norm_lambda_ci95,
            "#CCBB44",
            "Three-norm ratio of token-mean norms",
        ),
        (mean_three_norm_lambda, three_norm_lambda_ci95, "#AA3377", "Three-norm Frobenius"),
    )
    for mean_curve, ci_curve, color, label in series:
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
        lambda_mean=mean_lambda.tolist(),
        three_norm_lambda_mean=mean_three_norm_lambda.tolist(),
        output_dir=str(output_dir),
    )


if __name__ == "__main__":
    typer.run(main)
