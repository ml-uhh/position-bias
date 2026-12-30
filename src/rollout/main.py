"""Unified pure-CPU rollout engine and Typer CLI for ALiBi and RoPE models."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, get_args

from jaxtyping import Float, Shaped
import numpy as np
import pydantic
import typer

from src.metrics.metrics import (
    AggregationLevel,
    LambdaVariant,
    RolloutVariant,
    profile_distance_metrics,
)
from src.rollout.approximations import (
    compute_approximation_rows,
    save_approximation_csv,
)
from src.rollout.content_prior import ScalarContentPriorConfig
from src.rollout.engine import (
    add_residual,
    mean_and_ci95,
    rollout_last_row,
    rollout_last_rows,
    rollout_matrix,
    rollout_per_layer_last_rows,
)
from src.rollout.kernel import (
    AlibiKernelConfig,
    KernelConfig,
    MeasuredHeadKernelConfig,
    load_kernel_file,
    make_attention_kernels,
)
from src.rollout.lambda_schedule import (
    ConstantLambdaScheduleConfig,
    LambdaScheduleConfig,
    make_lambda_schedule,
)
from src.rollout.monotonicity import analyze_kernels, write_monotonicity_csv
from src.rollout.util import (
    max_offdiag_mass,
    plot_corpus_lambda_schedules,
    plot_corpus_profile_comparison,
    plot_lambda_schedule,
    plot_last_row_distribution,
    row_entropy,
)
from src.util.checkpoint import atomic_write_csv, atomic_write_npy, atomic_write_npz
from src.util.logging import LoggerWrapper, LoggingConfig
from src.util.profiles import load_measured_profile, normalize_profile
from src.util.pydantic import load_config

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Pure-CPU residual-aware attention rollout, evaluation, and monotonicity CLI.",
)


class RolloutConfig(pydantic.BaseModel):
    """Unified configuration for ALiBi and RoPE residual-aware attention rollouts."""

    sequence_length: pydantic.PositiveInt = pydantic.Field(
        description="Sequence length in tokens.",
    )
    num_layers: pydantic.PositiveInt = pydantic.Field(
        description="Number of transformer decoder layers.",
    )
    model_id: str | None = pydantic.Field(
        default=None,
        description="Optional Hugging Face model identifier validated against forward statistics.",
    )
    kernel_config: KernelConfig = pydantic.Field(
        description="Discriminated kernel source specification.",
    )
    lambda_schedule_config: LambdaScheduleConfig = pydantic.Field(
        default_factory=lambda: ConstantLambdaScheduleConfig(lambda_const=0.5),
        description="Mixing schedule used for standalone theoretical rollouts.",
    )
    save_dir: Path | None = pydantic.Field(
        default=None,
        description="Optional default output directory for standalone rollouts.",
    )
    logging_config: LoggingConfig = pydantic.Field(
        default_factory=LoggingConfig,
        description="Structured console and file logging configuration.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="after")
    def validate_layer_counts(self) -> "RolloutConfig":
        """
        Validate kernel layer dimensions against `num_layers`.

        Returns:
            Validated `RolloutConfig` instance.

        """
        match self.kernel_config:
            case AlibiKernelConfig():
                if len(self.kernel_config.attention_config.alibi_slopes) not in (
                    1,
                    self.num_layers,
                ):
                    raise ValueError(
                        "alibi_slopes outer list length must be 1 or match num_layers"
                    )
                if isinstance(
                    self.kernel_config.content_config, ScalarContentPriorConfig
                ):
                    if len(self.kernel_config.content_config.diagonal_scores) not in (
                        1,
                        self.num_layers,
                    ):
                        raise ValueError(
                            "content prior diagonal_scores outer list length must be 1 or match num_layers",
                        )
                    if len(self.kernel_config.content_config.base_scores) not in (
                        1,
                        self.num_layers,
                    ):
                        raise ValueError(
                            "content prior base_scores outer list length must be 1 or match num_layers",
                        )
            case MeasuredHeadKernelConfig():
                weights = self.kernel_config.head_weights
                if weights is not None and len(weights) not in (1, self.num_layers):
                    raise ValueError(
                        "head_weights outer list length must be 1 or match num_layers"
                    )
            case _:
                pass
        return self


@dataclass(frozen=True)
class ModelResults:
    """Outputs of a standalone residual-aware attention rollout."""

    attention_kernels: Float[np.ndarray, "num_layers sequence_length sequence_length"]
    layer_operators: list[Float[np.ndarray, "sequence_length sequence_length"]]
    scores_product: Float[np.ndarray, "sequence_length sequence_length"]
    lambdas: Float[np.ndarray, " num_layers"]


@dataclass(frozen=True)
class ForwardStatsBundle:
    """Validated arrays loaded from a stage-1 `forward_stats.npz` archive."""

    model_id: str | None
    sequence_length: int
    num_layers: int
    sample_count: int
    batches_processed: int
    per_sample_lambdas: dict[str, Float[np.ndarray, "sample_count num_layers"]]
    mixed_kernels: (
        dict[str, Float[np.ndarray, "num_layers sequence_length sequence_length"]]
        | None
    )
    input_profiles: dict[str, Float[np.ndarray, " sequence_length"]] | None
    raw_archive: dict[str, Shaped[np.ndarray, "..."]]


def compute_attention_kernels(
    config: RolloutConfig,
    *,
    archive: Mapping[str, Shaped[np.ndarray, "..."]] | None,
) -> Float[np.ndarray, "num_layers sequence_length sequence_length"]:
    """
    Compute or load layerwise unmixed attention kernels for `config`.

    Args:
        config: Unified rollout configuration.
        archive: Optional loaded `forward_stats.npz` mapping supplying empirical transport kernels.

    Returns:
        Float64 array of shape `(num_layers, sequence_length, sequence_length)`.

    """
    return make_attention_kernels(
        config.kernel_config,
        sequence_length=config.sequence_length,
        num_layers=config.num_layers,
        archive=archive,
    )


def compute_model_results(config: RolloutConfig) -> ModelResults:
    """
    Run a standalone theoretical rollout and return kernels, operators, and product.

    Args:
        config: Unified rollout configuration.

    Returns:
        `ModelResults` containing kernels, residual operators, rollout matrix, and lambdas.

    """
    lambdas: Float[np.ndarray, " num_layers"] = make_lambda_schedule(
        config.lambda_schedule_config,
        num_layers=config.num_layers,
    )
    kernels: Float[np.ndarray, "num_layers sequence_length sequence_length"] = (
        compute_attention_kernels(
            config,
            archive=None,
        )
    )
    layer_operators: list[Float[np.ndarray, "sequence_length sequence_length"]] = [
        add_residual(kernels[layer_idx], attention_weight=float(lambdas[layer_idx]))
        for layer_idx in range(config.num_layers)
    ]
    scores_product: Float[np.ndarray, "sequence_length sequence_length"] = (
        rollout_matrix(
            layer_operators,
        )
    )
    return ModelResults(
        attention_kernels=kernels,
        layer_operators=layer_operators,
        scores_product=scores_product,
        lambdas=lambdas,
    )


def _validate_archive_metadata(
    *,
    config: RolloutConfig | None,
    model_id: str | None,
    sequence_length: int,
    num_layers: int,
) -> None:
    if config is None:
        return
    if config.sequence_length != sequence_length:
        raise ValueError("Forward stats and rollout sequence lengths differ")
    if config.num_layers != num_layers:
        raise ValueError(
            f"Rollout config expects {config.num_layers} layers, forward stats have {num_layers}",
        )
    if (
        config.model_id is not None
        and model_id is not None
        and config.model_id != model_id
    ):
        raise ValueError("Forward stats and rollout model IDs differ")


def load_forward_stats(
    path: Path,
    *,
    config: RolloutConfig | None,
) -> ForwardStatsBundle:
    """
    Load and validate a `forward_stats.npz` archive for corpus rollout evaluation.

    Args:
        path: Path to `forward_stats.npz`.
        config: Optional rollout configuration validated against archive metadata.

    Returns:
        Parsed `ForwardStatsBundle` holding schedules and any pre-averaged kernels or profiles.

    """
    lambda_variants: tuple[str, ...] = get_args(LambdaVariant)
    rollout_variants: tuple[str, ...] = get_args(RolloutVariant)
    with np.load(path, allow_pickle=False) as archive:
        if "kernel_only" in archive and bool(archive["kernel_only"]):
            raise ValueError("Cannot run full rollout from --kernel-only forward stats")
        sample_count = int(archive["sample_count"])
        if sample_count == 0:
            raise RuntimeError("No samples were evaluated")
        sequence_length = int(archive["sequence_length"])
        num_layers = int(archive["num_layers"])
        batches_processed = (
            int(archive["batches_processed"])
            if "batches_processed" in archive
            else sample_count
        )
        model_id = str(archive["model_id"]) if "model_id" in archive else None
        _validate_archive_metadata(
            config=config,
            model_id=model_id,
            sequence_length=sequence_length,
            num_layers=num_layers,
        )
        per_sample_lambdas: dict[str, Float[np.ndarray, "sample_count num_layers"]] = {}
        for name in lambda_variants:
            values: Float[np.ndarray, "sample_count num_layers"] = np.asarray(
                archive[f"lambdas_{name}"],
                dtype=np.float64,
            )
            if values.shape != (sample_count, num_layers):
                raise ValueError(
                    f"Expected lambdas_{name} shape {(sample_count, num_layers)}, got {values.shape}",
                )
            per_sample_lambdas[name] = values

        has_mixed = all(f"mixed_kernel_{name}" in archive for name in lambda_variants)
        mixed_kernels: (
            dict[str, Float[np.ndarray, "num_layers sequence_length sequence_length"]]
            | None
        ) = (
            {
                name: np.asarray(archive[f"mixed_kernel_{name}"], dtype=np.float64)
                for name in lambda_variants
            }
            if has_mixed
            else None
        )
        has_inputs = all(
            f"input_profile_{name}" in archive for name in rollout_variants
        )
        input_profiles: dict[str, Float[np.ndarray, " sequence_length"]] | None = (
            {
                name: normalize_profile(archive[f"input_profile_{name}"])
                for name in rollout_variants
            }
            if has_inputs
            else None
        )
        raw_archive: dict[str, Shaped[np.ndarray, ...]] = {
            key: np.asarray(archive[key]) for key in archive.files
        }

    return ForwardStatsBundle(
        model_id=model_id,
        sequence_length=sequence_length,
        num_layers=num_layers,
        sample_count=sample_count,
        batches_processed=batches_processed,
        per_sample_lambdas=per_sample_lambdas,
        mixed_kernels=mixed_kernels,
        input_profiles=input_profiles,
        raw_archive=raw_archive,
    )


def _resolve_evaluation_paths(
    *,
    run_dir: Path | None,
    forward_stats: Path | None,
    output_dir: Path | None,
    measured_profile: Path | None,
    approximation_only: bool,
) -> tuple[Path, Path, Path | None]:
    resolved_forward = (
        forward_stats
        if forward_stats is not None
        else (
            run_dir / "forward" / "forward_stats.npz" if run_dir is not None else None
        )
    )
    if resolved_forward is None:
        raise ValueError("Provide run_dir or --forward-stats")
    resolved_output = (
        output_dir
        if output_dir is not None
        else (run_dir / "rollout" if run_dir is not None else None)
    )
    if resolved_output is None:
        raise ValueError("Provide run_dir or --output-dir")
    resolved_measured = (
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
    return resolved_forward, resolved_output, resolved_measured


def _resolve_evaluation_kernels(
    *,
    config: RolloutConfig | None,
    attention_kernel: Path | None,
    kernel_key: str,
    forward_bundle: ForwardStatsBundle,
) -> Float[np.ndarray, "num_layers sequence_length sequence_length"]:
    if attention_kernel is not None:
        kernels: Float[np.ndarray, "num_layers sequence_length sequence_length"] = (
            load_kernel_file(
                attention_kernel,
                kernel_key=kernel_key,
                sequence_length=forward_bundle.sequence_length,
            )
        )
    elif config is not None:
        kernels = compute_attention_kernels(config, archive=forward_bundle.raw_archive)
    else:
        if kernel_key not in forward_bundle.raw_archive:
            available = ", ".join(sorted(forward_bundle.raw_archive))
            raise ValueError(
                f"Provide rollout_config or --attention-kernel; key {kernel_key!r} absent from forward stats (available: {available})",
            )
        kernels = np.asarray(forward_bundle.raw_archive[kernel_key], dtype=np.float64)
    if kernels.shape != (
        forward_bundle.num_layers,
        forward_bundle.sequence_length,
        forward_bundle.sequence_length,
    ):
        raise ValueError(
            f"Attention shape {kernels.shape} does not match ({forward_bundle.num_layers}, {forward_bundle.sequence_length}, {forward_bundle.sequence_length})",
        )
    return kernels


def compute_corpus_profiles(
    kernels: Float[np.ndarray, "num_layers sequence_length sequence_length"],
    *,
    forward_bundle: ForwardStatsBundle,
    mean_schedules: Mapping[str, Float[np.ndarray, " num_layers"]],
) -> dict[str, dict[str, Float[np.ndarray, " sequence_length"]]]:
    """
    Compute float64 influence profiles for all aggregation levels and rollout variants.

    Args:
        kernels: Layerwise unmixed transport kernels.
        forward_bundle: Parsed stage-1 forward statistics bundle.
        mean_schedules: Corpus-mean mixing schedules for `relative_norm` and `norm_shapley`.

    Returns:
        Nested mapping from aggregation level to variant profile vector.

    """
    lambda_variants: tuple[str, ...] = get_args(LambdaVariant)
    num_layers = forward_bundle.num_layers
    ones: Float[np.ndarray, " num_layers"] = np.ones(num_layers, dtype=np.float64)
    halves: Float[np.ndarray, " num_layers"] = np.full(
        num_layers, 0.5, dtype=np.float64
    )
    mean_field: dict[str, Float[np.ndarray, " sequence_length"]] = {
        "attention_only": normalize_profile(rollout_last_row(kernels, lambdas=ones)),
        "fixed_half": normalize_profile(rollout_last_row(kernels, lambdas=halves)),
        "relative_norm": normalize_profile(
            rollout_last_row(kernels, lambdas=mean_schedules["relative_norm"]),
        ),
        "norm_shapley": normalize_profile(
            rollout_last_row(kernels, lambdas=mean_schedules["norm_shapley"]),
        ),
    }
    if forward_bundle.mixed_kernels is not None:
        joint: dict[str, Float[np.ndarray, " sequence_length"]] = {
            "attention_only": mean_field["attention_only"],
            "fixed_half": mean_field["fixed_half"],
            **{
                name: normalize_profile(
                    rollout_last_row(forward_bundle.mixed_kernels[name], lambdas=ones),
                )
                for name in lambda_variants
            },
        }
    else:
        joint = dict(mean_field)

    if forward_bundle.input_profiles is not None:
        input_average: dict[str, Float[np.ndarray, " sequence_length"]] = dict(
            forward_bundle.input_profiles,
        )
    else:
        input_average = {
            "attention_only": mean_field["attention_only"],
            "fixed_half": mean_field["fixed_half"],
            **{
                name: normalize_profile(
                    rollout_last_rows(
                        kernels,
                        lambdas=forward_bundle.per_sample_lambdas[name],
                    ).mean(axis=0),
                )
                for name in lambda_variants
            },
        }
    return {
        "joint": joint,
        "input_average": input_average,
        "mean_field": mean_field,
    }


def _save_corpus_results(
    *,
    output_dir: Path,
    measured: Float[np.ndarray, " sequence_length"],
    profiles: Mapping[str, Mapping[str, Float[np.ndarray, " sequence_length"]]],
    schedules: Mapping[str, Float[np.ndarray, " num_layers"]],
    confidence_intervals: Mapping[str, Float[np.ndarray, " num_layers"]],
    forward_bundle: ForwardStatsBundle,
    approximation_rows: list[dict[str, str | float]],
) -> list[dict[str, str | float]]:
    aggregation_levels: tuple[str, ...] = get_args(AggregationLevel)
    rollout_variants: tuple[str, ...] = get_args(RolloutVariant)
    lambda_variants: tuple[str, ...] = get_args(LambdaVariant)

    metric_rows: list[dict[str, str | float]] = [
        {
            "aggregation": aggregation,
            "variant": variant,
            **profile_distance_metrics(measured, profiles[aggregation][variant]),
        }
        for aggregation in aggregation_levels
        for variant in rollout_variants
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(output_dir / "metrics.csv", metric_rows)

    rollout_arrays: dict[str, Shaped[np.ndarray, ...]] = {
        "variant_names": np.asarray(rollout_variants),
        "aggregation_levels": np.asarray(aggregation_levels),
        "sample_count": np.asarray(forward_bundle.sample_count),
        "batches_processed": np.asarray(forward_bundle.batches_processed),
        "measured": measured,
        **{f"lambda_{name}": schedules[name] for name in lambda_variants},
        **{
            f"lambda_ci95_{name}": confidence_intervals[name]
            for name in lambda_variants
        },
        **{
            f"profile_{variant}": profiles["mean_field"][variant]
            for variant in rollout_variants
        },
        **{
            f"input_profile_{name}": profiles["input_average"][name]
            for name in lambda_variants
        },
        **{
            f"profile_{aggregation}_{variant}": profiles[aggregation][variant]
            for aggregation in aggregation_levels
            for variant in rollout_variants
        },
    }
    atomic_write_npz(
        output_dir / "rollout_results.npz", compressed=False, arrays=rollout_arrays
    )
    save_approximation_csv(
        approximation_rows, output_path=output_dir / "approximation_metrics.csv"
    )
    plot_corpus_profile_comparison(
        profiles,
        measured=measured,
        output_path=output_dir / "profile_comparison.pdf",
    )
    plot_corpus_lambda_schedules(
        schedules,
        confidence_intervals=confidence_intervals,
        output_path=output_dir / "lambda_schedule.pdf",
    )
    return metric_rows


def _save_approximation_only_results(
    *,
    output_dir: Path,
    profiles: Mapping[str, Mapping[str, Float[np.ndarray, " sequence_length"]]],
    schedules: Mapping[str, Float[np.ndarray, " num_layers"]],
    confidence_intervals: Mapping[str, Float[np.ndarray, " num_layers"]],
    forward_bundle: ForwardStatsBundle,
    approximation_rows: list[dict[str, str | float]],
) -> None:
    lambda_variants: tuple[str, ...] = get_args(LambdaVariant)
    rollout_variants: tuple[str, ...] = get_args(RolloutVariant)
    output_dir.mkdir(parents=True, exist_ok=True)
    approximation_arrays: dict[str, Shaped[np.ndarray, ...]] = {
        "sample_count": np.asarray(forward_bundle.sample_count),
        **{
            f"profile_{variant}": profiles["mean_field"][variant]
            for variant in rollout_variants
        },
        **{
            f"input_profile_{name}": profiles["input_average"][name]
            for name in lambda_variants
        },
        **{f"lambda_{name}": schedules[name] for name in lambda_variants},
        **{
            f"lambda_ci95_{name}": confidence_intervals[name]
            for name in lambda_variants
        },
    }
    atomic_write_npz(
        output_dir / "approximation_results.npz",
        compressed=False,
        arrays=approximation_arrays,
    )
    save_approximation_csv(
        approximation_rows, output_path=output_dir / "approximation_metrics.csv"
    )


@app.command("evaluate")
def evaluate_command(
    rollout_config: Annotated[
        Path | None,
        typer.Argument(
            help="RolloutConfig YAML defining ALiBi or RoPE kernel specification."
        ),
    ] = None,
    run_dir: Annotated[
        Path | None,
        typer.Argument(
            help="Canonical run directory containing forward/ and attribution/."
        ),
    ] = None,
    forward_stats: Annotated[
        Path | None,
        typer.Option("--forward-stats", help="Override path to forward_stats.npz."),
    ] = None,
    attention_kernel: Annotated[
        Path | None,
        typer.Option(
            "--attention-kernel",
            help="Saved kernel .npy/.npz file overriding rollout_config.",
        ),
    ] = None,
    kernel_key: Annotated[
        str,
        typer.Option(
            "--kernel-key", help="Array key when loading kernels from an NPZ archive."
        ),
    ] = "mean_transport_kernel",
    measured_profile: Annotated[
        Path | None,
        typer.Option(
            "--measured-profile", help="Override measured influence profile (.npy)."
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir", help="Override destination directory for rollout outputs."
        ),
    ] = None,
    approximation_only: Annotated[
        bool,
        typer.Option(
            "--approximation-only",
            help="Write approximation-ladder outputs and skip measured comparison.",
        ),
    ] = False,
    layer: Annotated[
        int,
        typer.Option(
            "--layer", help="Layer index when measured profile is two-dimensional."
        ),
    ] = -1,
) -> None:
    """
    Evaluate corpus rollouts on CPU for ALiBi or RoPE models with one canonical schema.

    Args:
        rollout_config: Optional `RolloutConfig` YAML path defining ALiBi or RoPE kernel settings.
        run_dir: Optional canonical run directory containing `forward/` and `attribution/`.
        forward_stats: Optional override path to `forward_stats.npz`.
        attention_kernel: Optional saved `.npy` or `.npz` kernel file overriding `rollout_config`.
        kernel_key: Array key used when loading kernels from an NPZ archive.
        measured_profile: Optional override path to a measured influence profile `.npy` file.
        output_dir: Optional override destination directory for rollout outputs.
        approximation_only: Whether to emit approximation-ladder outputs only.
        layer: Layer index selected when `measured_profile` is two-dimensional.

    """
    config = (
        load_config(rollout_config, RolloutConfig)
        if rollout_config is not None
        else None
    )
    LoggerWrapper.initialize(
        config.logging_config if config is not None else LoggingConfig(),
        is_main_process=True,
    )
    resolved_forward, resolved_output, resolved_measured = _resolve_evaluation_paths(
        run_dir=run_dir,
        forward_stats=forward_stats,
        output_dir=output_dir,
        measured_profile=measured_profile,
        approximation_only=approximation_only,
    )
    forward_bundle = load_forward_stats(resolved_forward, config=config)
    kernels = _resolve_evaluation_kernels(
        config=config,
        attention_kernel=attention_kernel,
        kernel_key=kernel_key,
        forward_bundle=forward_bundle,
    )

    schedules: dict[str, Float[np.ndarray, " num_layers"]] = {}
    confidence_intervals: dict[str, Float[np.ndarray, " num_layers"]] = {}
    for name in get_args(LambdaVariant):
        schedules[name], confidence_intervals[name] = mean_and_ci95(
            forward_bundle.per_sample_lambdas[name],
        )

    profiles: dict[str, dict[str, Float[np.ndarray, " sequence_length"]]] = (
        compute_corpus_profiles(
            kernels,
            forward_bundle=forward_bundle,
            mean_schedules=schedules,
        )
    )
    approximation_rows = compute_approximation_rows(profiles)

    if resolved_measured is None:
        _save_approximation_only_results(
            output_dir=resolved_output,
            profiles=profiles,
            schedules=schedules,
            confidence_intervals=confidence_intervals,
            forward_bundle=forward_bundle,
            approximation_rows=approximation_rows,
        )
        for row in approximation_rows:
            LoggerWrapper.info("Approximation ladder row", **row)
        return

    measured: Float[np.ndarray, " sequence_length"] = load_measured_profile(
        resolved_measured,
        layer=layer,
    )
    metric_rows = _save_corpus_results(
        output_dir=resolved_output,
        measured=measured,
        profiles=profiles,
        schedules=schedules,
        confidence_intervals=confidence_intervals,
        forward_bundle=forward_bundle,
        approximation_rows=approximation_rows,
    )
    for row in metric_rows:
        if row["aggregation"] == "mean_field":
            LoggerWrapper.info(
                "Rollout metric",
                variant=row["variant"],
                w1=row["wasserstein_normalized"],
            )


@app.command("standalone")
def standalone_command(
    config_file: Annotated[
        Path,
        typer.Argument(help="Path to a RolloutConfig YAML file."),
    ],
    save_dir: Annotated[
        Path | None,
        typer.Option("--save-dir", help="Output directory overriding config.save_dir."),
    ] = None,
) -> None:
    """
    Compute a standalone theoretical rollout matrix, per-layer distributions, and plots.

    Args:
        config_file: Path to a `RolloutConfig` YAML file.
        save_dir: Optional output directory overriding `config.save_dir`.

    """
    config = load_config(config_file, RolloutConfig)
    LoggerWrapper.initialize(config.logging_config, is_main_process=True)
    resolved_save_dir = save_dir if save_dir is not None else config.save_dir
    results = compute_model_results(config)

    LoggerWrapper.info("=== Summary ===")
    LoggerWrapper.info(config)
    LoggerWrapper.info(
        f"row sums max |sum-1| in P: {float(np.max(np.abs(results.scores_product.sum(axis=1) - 1.0))):.3e}",
    )
    LoggerWrapper.info(
        f"min_i P[i,i]: {float(np.min(np.diag(results.scores_product))):.6f}"
    )
    LoggerWrapper.info(
        f"max_i P[i,0]: {float(np.max(results.scores_product[:, 0])):.6f}"
    )
    LoggerWrapper.info(
        f"mean row entropy: {float(np.mean(row_entropy(results.scores_product, eps=1e-12))):.6f} nats",
    )
    deltas: Float[np.ndarray, " num_layers"] = np.array(
        [max_offdiag_mass(kernel) for kernel in results.attention_kernels],
        dtype=np.float64,
    )
    LoggerWrapper.info(
        f"sum_t lambda_t * delta_t: {float(np.sum(results.lambdas * deltas)):.6f}"
    )

    plot_lambda_schedule(results.lambdas, save_dir=resolved_save_dir)
    plot_last_row_distribution(results.scores_product, save_dir=resolved_save_dir)

    if resolved_save_dir is not None:
        resolved_save_dir.mkdir(parents=True, exist_ok=True)
        per_layer_rows: Float[np.ndarray, "num_layers sequence_length"] = (
            rollout_per_layer_last_rows(results.layer_operators)
        )
        atomic_write_npy(
            resolved_save_dir / "per_layer_distributions.npy", per_layer_rows
        )
        atomic_write_npy(
            resolved_save_dir / "rollout_matrix.npy", results.scores_product
        )
        LoggerWrapper.info(
            f"Rollout matrix saved to {resolved_save_dir / 'rollout_matrix.npy'}"
        )


@app.command("monotonicity")
def monotonicity_command(
    profiles: Annotated[
        Path | None,
        typer.Option(
            "--profiles", help="NPZ or NPY file containing transport kernels."
        ),
    ] = None,
    rollout_config: Annotated[
        Path | None,
        typer.Option(
            "--rollout-config", help="RolloutConfig YAML defining layer kernels."
        ),
    ] = None,
    kernel_key: Annotated[
        str,
        typer.Option("--kernel-key", help="NPZ key for unmixed transport kernels."),
    ] = "mean_transport_kernel",
    threshold: Annotated[
        float,
        typer.Option(
            "--threshold", help="Tolerance threshold for monotonicity violations."
        ),
    ] = 1e-6,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", help="Optional CSV path receiving per-layer and aggregate rows."
        ),
    ] = None,
) -> None:
    """
    Report stochastic-monotonicity violations for saved or configured layer kernels.

    Args:
        profiles: Optional NPZ or NPY file containing transport kernels.
        rollout_config: Optional `RolloutConfig` YAML file defining layer kernels.
        kernel_key: NPZ array key for unmixed transport kernels.
        threshold: Tolerance threshold for monotonicity violations.
        output: Optional CSV path receiving per-layer and aggregate rows.

    """
    if (profiles is None) == (rollout_config is None):
        raise ValueError("Provide exactly one of --profiles or --rollout-config")
    if profiles is not None:
        LoggerWrapper.initialize(LoggingConfig(), is_main_process=True)
        if profiles.suffix == ".npy":
            kernels = np.asarray(
                np.load(profiles, allow_pickle=False), dtype=np.float64
            )
        else:
            with np.load(profiles, allow_pickle=False) as archive:
                if kernel_key not in archive:
                    available = ", ".join(archive.files)
                    raise KeyError(
                        f"{kernel_key!r} not found; available keys: {available}"
                    )
                kernels = np.asarray(archive[kernel_key], dtype=np.float64)
    else:
        assert rollout_config is not None
        config = load_config(rollout_config, RolloutConfig)
        LoggerWrapper.initialize(config.logging_config, is_main_process=True)
        kernels = compute_attention_kernels(config, archive=None)

    rows = analyze_kernels(kernels, threshold=threshold)
    if output is not None:
        write_monotonicity_csv(rows, output_path=output)
    LoggerWrapper.info("Computed monotonicity summary", threshold=threshold, **rows[-1])


if __name__ == "__main__":
    app()
