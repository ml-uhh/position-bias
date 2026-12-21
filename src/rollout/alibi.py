"""Compare the original and three-norm lambda definitions on ALiBi models."""

import csv
import gc
from itertools import islice
import json
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import structlog
import torch
from torch import nn
from tqdm import tqdm
import typer

from src.dataset_wrapper import close_dataloader_iterator, setup_dataloader
from src.metrics.metrics import (
    compute_lambda_variants,
    normalized_wasserstein_1,
    profile_distance_metrics,
)
from src.models.architecture import architecture_layers, load_causal_lm
from src.rollout.main import (
    ModelConfig,
    compute_model_results,
    rollout_last_row,
    rollout_last_rows,
)
from src.util.configs import EvalConfig
from src.util.profiles import load_measured_profile, normalize_profile
from src.util.pydantic import load_config

logger = structlog.get_logger()

_KERNEL_3D = 3
_KERNEL_4D = 4


def _register_hooks(
    layers: list[nn.Module],
    attention_modules: list[nn.Module],
) -> tuple[
    list[torch.utils.hooks.RemovableHandle],
    list[torch.Tensor | None],
    list[torch.Tensor | None],
]:
    residuals: list[torch.Tensor | None] = [None] * len(layers)
    attention_outputs: list[torch.Tensor | None] = [None] * len(layers)
    handles: list[torch.utils.hooks.RemovableHandle] = []

    for layer_idx, (layer, attention_module) in enumerate(
        zip(layers, attention_modules, strict=True),
    ):

        def capture_residual(
            _module: nn.Module,
            args: tuple[torch.Tensor, ...],
            *,
            index: int = layer_idx,
        ) -> None:
            residuals[index] = args[0]

        def capture_attention(
            _module: nn.Module,
            _args: tuple[object, ...],
            output: torch.Tensor | tuple[torch.Tensor, ...],
            *,
            index: int = layer_idx,
        ) -> None:
            attention_outputs[index] = output[0] if isinstance(output, tuple) else output

        handles.append(layer.register_forward_pre_hook(capture_residual))
        handles.append(attention_module.register_forward_hook(capture_attention))
    return handles, residuals, attention_outputs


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
        raise ValueError("Evaluation and rollout sequence lengths differ")
    results = compute_model_results(rollout_config)
    return torch.from_numpy(np.stack(results.attention_scores_list)).double()


def _save_results(
    output_dir: Path,
    measured: np.ndarray,
    schedules: dict[str, np.ndarray],
    profiles: dict[str, np.ndarray],
    confidence_intervals: dict[str, np.ndarray],
    metrics: dict[str, dict[str, float]],
    sample_count: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / "alibi_three_norm_results.npz",
        allow_pickle=True,
        measured=measured,
        **{f"lambda_{name}": value for name, value in schedules.items()},
        **{f"lambda_ci95_{name}": value for name, value in confidence_intervals.items()},
        **{f"profile_{name}": value for name, value in profiles.items()},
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

    positions = np.arange(measured.size)
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=200)
    ax.semilogy(positions, measured, color="black", linewidth=2.2, label="Measured")
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    for (name, profile), color in zip(profiles.items(), colors, strict=False):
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

    layers = np.arange(1, next(iter(schedules.values())).size + 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    for (name, schedule), color in zip(schedules.items(), colors, strict=False):
        ci95 = confidence_intervals[name]
        ax.plot(layers, schedule, color=color, linewidth=1.7, label=name)
        ax.fill_between(layers, schedule - ci95, schedule + ci95, color=color, alpha=0.14)
    ax.set(xlabel="Layer", ylabel=r"Effective attention mixing $\lambda_t$")
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "lambda_schedules.png", bbox_inches="tight")
    fig.savefig(output_dir / "lambda_schedules.pdf", bbox_inches="tight")
    plt.close(fig)


def main(  # noqa: C901, PLR0912, PLR0915
    eval_config: Annotated[Path, typer.Option("--eval-config", help="Path to an EvalConfig YAML.")],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="Directory to write rollout results.")
    ],
    attention_kernel: Annotated[
        Path | None,
        typer.Option("--attention-kernel", help="Saved attention-kernel tensor (.pt)."),
    ] = None,
    rollout_config: Annotated[
        Path | None,
        typer.Option("--rollout-config", help="ALiBi ModelConfig YAML defining kernels."),
    ] = None,
    measured_profile: Annotated[
        Path | None,
        typer.Option(
            "--measured-profile",
            help="Measured influence profile (.npy/.pt). Omit for approximation-only runs.",
        ),
    ] = None,
    num_batches: Annotated[
        int | None,
        typer.Option("--num-batches", help="Override eval_config.num_batches."),
    ] = None,
    layer: Annotated[
        int, typer.Option("--layer", help="Layer index when measured profile is 2D.")
    ] = -1,
    model_id: Annotated[
        str | None,
        typer.Option("--model-id", help="Override the configured Hugging Face model ID."),
    ] = None,
) -> None:
    """Evaluate ALiBi rollouts under original and three-norm (norm-Shapley) lambda schedules."""
    if (attention_kernel is None) == (rollout_config is None):
        raise ValueError("Provide exactly one of --attention-kernel or --rollout-config")

    cfg = load_config(eval_config, EvalConfig)
    if model_id is not None:
        cfg = cfg.model_copy(
            update={
                "hf_model_config": cfg.hf_model_config.model_copy(
                    update={"model_id": model_id},
                ),
            },
        )
    # Attention is loaded externally, so wrapping would only duplicate large buffers.
    cfg = cfg.model_copy(update={"enable_qk_stats": False, "num_workers": 0})
    model, tokenizer = load_causal_lm(cfg)
    dataloader = setup_dataloader(cfg, tokenizer)
    layers, attention_modules = architecture_layers(model)
    if attention_kernel is not None:
        attention = _load_attention(attention_kernel, cfg.sequence_length)
    else:
        assert rollout_config is not None
        attention = _load_rollout_attention(rollout_config, cfg.sequence_length)
    if attention.shape[0] != len(layers):
        raise ValueError(
            f"Attention has {attention.shape[0]} layers, model has {len(layers)}",
        )

    names = (
        "original",
        "three_norm_frobenius",
        "three_norm_token_mean",
        "three_norm_ratio_of_token_mean_norms",
    )
    sums = {name: torch.zeros(len(layers), dtype=torch.float64) for name in names}
    sum_squares = {name: torch.zeros(len(layers), dtype=torch.float64) for name in names}
    input_rollout_sum = torch.zeros(cfg.sequence_length, dtype=torch.float64)
    sample_count = 0
    handles, residuals, attention_outputs = _register_hooks(layers, attention_modules)
    batch_limit = num_batches or cfg.num_batches
    data_iterator = iter(dataloader)
    try:
        for inputs in tqdm(islice(data_iterator, batch_limit), total=batch_limit):
            with torch.inference_mode():
                model(
                    input_ids=inputs["input_ids"].to(model.device),
                    attention_mask=inputs["attention_mask"].to(model.device),
                    use_cache=False,
                )
            if any(value is None for value in residuals + attention_outputs):
                raise RuntimeError("Not all layer activations were captured")
            batch_values: list[list[torch.Tensor]] = [[], [], [], []]
            for residual, attention_output in zip(residuals, attention_outputs, strict=True):
                assert residual is not None
                assert attention_output is not None
                for values, value in zip(
                    batch_values,
                    compute_lambda_variants(residual, attention_output),
                    strict=True,
                ):
                    values.append(value.detach().cpu().double())
            batch_size = batch_values[0][0].shape[0]
            for name, values in zip(names, batch_values, strict=True):
                stacked = torch.stack(values, dim=1)
                sums[name] += stacked.sum(dim=0)
                sum_squares[name] += stacked.square().sum(dim=0)
                if name == "three_norm_frobenius":
                    input_rollout_sum += rollout_last_rows(attention, stacked).sum(dim=0)
            sample_count += batch_size
            residuals[:] = [None] * len(layers)
            attention_outputs[:] = [None] * len(layers)
    finally:
        for handle in handles:
            handle.remove()
        close_dataloader_iterator(data_iterator)
        del data_iterator
        del dataloader
        gc.collect()

    if sample_count == 0:
        raise RuntimeError("No samples were evaluated")
    schedules = {name: (sums[name] / sample_count).numpy() for name in names}
    confidence_intervals = {}
    for name in names:
        mean = sums[name] / sample_count
        variance = (sum_squares[name] / sample_count - mean.square()).clamp_min(0.0)
        confidence_intervals[name] = (1.96 * torch.sqrt(variance / sample_count)).numpy()

    if measured_profile is None:
        input_profile = normalize_profile((input_rollout_sum / sample_count).numpy())
        joint_profile = normalize_profile(
            rollout_last_row(
                attention,
                torch.from_numpy(schedules["three_norm_frobenius"]),
            ).numpy(),
        )
        input_vs_joint = normalized_wasserstein_1(input_profile, joint_profile)
        approximation_rows = [
            {"comparison": "input_vs_joint", "wasserstein_normalized": input_vs_joint},
            {"comparison": "joint_vs_mean_field", "wasserstein_normalized": 0.0},
            {"comparison": "input_vs_mean_field", "wasserstein_normalized": input_vs_joint},
        ]
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_dir / "approximation_results.npz",
            sample_count=sample_count,
            input_profile=input_profile,
            joint_profile=joint_profile,
            **{f"lambda_{name}": value for name, value in schedules.items()},
            **{f"lambda_ci95_{name}": value for name, value in confidence_intervals.items()},
        )
        with (output_dir / "approximation_metrics.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=["comparison", "wasserstein_normalized"])
            writer.writeheader()
            writer.writerows(approximation_rows)
        with (output_dir / "approximation_summary.json").open("w", encoding="utf-8") as stream:
            json.dump(
                {
                    "num_samples": sample_count,
                    "metrics": {
                        row["comparison"]: row["wasserstein_normalized"]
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
    reference_schedule = torch.from_numpy(next(iter(schedules.values())))
    profiles = {
        "attention_only": normalize_profile(
            rollout_last_row(attention, torch.ones_like(reference_schedule)).numpy(),
        ),
        "fixed_half": normalize_profile(
            rollout_last_row(attention, torch.full_like(reference_schedule, 0.5)).numpy(),
        ),
        **{
            name: normalize_profile(
                rollout_last_row(attention, torch.from_numpy(schedule)).numpy(),
            )
            for name, schedule in schedules.items()
        },
        "three_norm_frobenius_mean_input_rollout": normalize_profile(
            (input_rollout_sum / sample_count).numpy(),
        ),
    }
    metrics = {
        name: profile_distance_metrics(measured, profile) for name, profile in profiles.items()
    }
    _save_results(
        output_dir,
        measured,
        schedules,
        profiles,
        confidence_intervals,
        metrics,
        sample_count,
    )
    input_profile = profiles["three_norm_frobenius_mean_input_rollout"]
    joint_profile = profiles["three_norm_frobenius"]
    input_vs_joint = normalized_wasserstein_1(input_profile, joint_profile)
    approximation_rows = [
        {"comparison": "input_vs_joint", "wasserstein_normalized": input_vs_joint},
        {"comparison": "joint_vs_mean_field", "wasserstein_normalized": 0.0},
        {"comparison": "input_vs_mean_field", "wasserstein_normalized": input_vs_joint},
    ]
    with (output_dir / "approximation_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=["comparison", "wasserstein_normalized"])
        writer.writeheader()
        writer.writerows(approximation_rows)
    for name, values in metrics.items():
        logger.info("ALiBi rollout metric", variant=name, w1=values["wasserstein_normalized"])


if __name__ == "__main__":
    typer.run(main)
