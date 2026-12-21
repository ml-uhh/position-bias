"""Render paper tables and figures from canonical result directories."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[2] / ".cache" / "matplotlib"),
)

import matplotlib.pyplot as plt
import numpy as np
import pydantic
import structlog
import typer

from src.util.profiles import normalize_profile
from src.util.pydantic import load_config

logger = structlog.get_logger()

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "results"
DEFAULT_OUTPUT = ROOT / "paper_outputs"


class PaperModelMetadata(pydantic.BaseModel):
    """Metadata needed to render paper tables and figures for one model."""

    family: Literal["alibi", "rope"]
    parameters: str
    depth: int

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class PaperRenderConfig(pydantic.BaseModel):
    """Render configuration listing paper models, datasets, and intervention subset."""

    models: dict[str, PaperModelMetadata]
    main_datasets: list[str]
    context_datasets: list[str]
    intervention_models: list[str]
    intervention_betas: tuple[float, ...] = (0.8, 1.2)

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


DEFAULT_PAPER_RENDER_CONFIG = PaperRenderConfig(
    models={
        "falcon-rw-7b": PaperModelMetadata(family="alibi", parameters="7B", depth=36),
        "mpt-7b": PaperModelMetadata(family="alibi", parameters="7B", depth=32),
        "mpt-30b": PaperModelMetadata(family="alibi", parameters="30B", depth=48),
        "bloom-7b1": PaperModelMetadata(family="alibi", parameters="7.1B", depth=30),
        "bloom-176b": PaperModelMetadata(family="alibi", parameters="176B", depth=70),
        "qwen2.5-7b": PaperModelMetadata(family="rope", parameters="7B", depth=28),
        "qwen2.5-32b": PaperModelMetadata(family="rope", parameters="32B", depth=64),
        "qwen2.5-72b": PaperModelMetadata(family="rope", parameters="72B", depth=80),
        "qwen3-8b-base": PaperModelMetadata(family="rope", parameters="8B", depth=36),
        "smollm3-3b-base": PaperModelMetadata(family="rope", parameters="3B", depth=36),
    },
    main_datasets=["fineweb-edu", "dclm-baseline", "wikipedia"],
    context_datasets=["wikipedia"],
    intervention_models=[
        "bloom-7b1",
        "mpt-7b",
        "falcon-rw-7b",
        "qwen2.5-7b",
        "qwen3-8b-base",
        "smollm3-3b-base",
    ],
)


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file as a list of row dicts."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def rollout_metrics(family: str, directory: Path) -> dict[str, float]:
    """Extract normalized W1 metrics for the three manuscript rollout variants."""
    rows = read_csv(
        directory / ("metrics.csv" if family == "alibi" else "forward_source_metrics.csv"),
    )
    if family == "alibi":
        aliases = {
            "attention_only": "attention_only",
            "fixed_half": "fixed_half",
            "adaptive": "three_norm_frobenius",
        }
        by_name = {row["variant"]: row for row in rows}
        return {
            key: float(by_name[value]["wasserstein_normalized"])
            for key, value in aliases.items()
        }
    target_aggregation = "Separate means"
    by_name = {
        row["variant"]: row
        for row in rows
        if row["aggregation"] == target_aggregation
    }
    aliases = {
        "attention_only": "Forward ALTI attention only",
        "fixed_half": "Forward ALTI attention kernel plus fixed-half lambda",
        "adaptive": "Forward ALTI attention kernel plus three-norm Frobenius lambda",
    }
    return {
        key: float(by_name[value]["wasserstein_normalized"])
        for key, value in aliases.items()
    }


def rollout_profiles(family: str, directory: Path) -> dict[str, np.ndarray]:
    """Load normalized rollout profiles and adaptive lambda schedule from NPZ."""
    filename = "alibi_three_norm_results.npz" if family == "alibi" else "forward_source_profiles.npz"
    with np.load(directory / filename) as data:
        if family == "alibi":
            return {
                "measured": normalize_profile(data["measured"]),
                "attention_only": normalize_profile(data["profile_attention_only"]),
                "fixed_half": normalize_profile(data["profile_fixed_half"]),
                "adaptive": normalize_profile(data["profile_three_norm_frobenius"]),
                "lambda": np.asarray(data["lambda_three_norm_frobenius"]),
                "lambda_ci95": np.asarray(data["lambda_ci95_three_norm_frobenius"]),
            }
        variants = [str(value) for value in data["variant_names"]]
        indices = {name: index for index, name in enumerate(variants)}
        aliases = {
            "adaptive": "Forward ALTI attention kernel plus three-norm Frobenius lambda",
            "fixed_half": "Forward ALTI attention kernel plus fixed-half lambda",
            "attention_only": "Forward ALTI attention only",
        }
        profiles = {
            key: normalize_profile(data[f"profile_2_{indices[value]}"])
            for key, value in aliases.items()
        }
        profiles["measured"] = normalize_profile(data["measured"])
        profiles["lambda"] = np.asarray(data["mean_three_norm_lambda"])
        profiles["lambda_ci95"] = np.asarray(data["three_norm_lambda_ci95"])
        return profiles


def write_table(output_dir: Path, stem: str, rows: list[dict[str, Any]]) -> None:
    """Write matching CSV and LaTeX body rows for one paper table."""
    if not rows:
        return
    table_dir = output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (table_dir / f"{stem}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [" & ".join(fields) + " \\\\", r"\midrule"]
    for row in rows:
        formatted = [
            f"{value:.4f}" if isinstance(value, float) else str(value)
            for value in (row[field] for field in fields)
        ]
        lines.append(" & ".join(formatted) + " \\\\")
    (table_dir / f"{stem}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_model_table(config: PaperRenderConfig, output_dir: Path) -> None:
    """Render the model inventory table."""
    rows = [
        {
            "model": model,
            "encoding": "ALIBI" if spec.family == "alibi" else "RoPE",
            "parameters": spec.parameters,
            "depth": spec.depth,
        }
        for model, spec in config.models.items()
    ]
    write_table(output_dir, "models", rows)


def render_rollout_table(
    config: PaperRenderConfig,
    results_dir: Path,
    output_dir: Path,
    length: int,
    datasets: list[str],
) -> None:
    """Render the Wasserstein distance table for one sequence length."""
    rows: list[dict[str, Any]] = []
    for model, spec in config.models.items():
        for dataset in datasets:
            directory = results_dir / dataset / str(length) / model / "rollout"
            try:
                metrics = rollout_metrics(spec.family, directory)
            except (FileNotFoundError, KeyError):
                continue
            rows.append({"model": model, "dataset": dataset, **metrics})
    write_table(output_dir, f"wasserstein_{length}", rows)


def render_blankout_table(
    config: PaperRenderConfig,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """Render the blank-out validation table."""
    rows: list[dict[str, Any]] = []
    for model in config.models:
        path = results_dir / "fineweb-edu" / "256" / model / "blankout" / "metrics.csv"
        if not path.exists():
            continue
        values = {row["profile"]: row for row in read_csv(path)}
        rows.append(
            {
                "model": model,
                "attention_only": float(values["attention_only"]["w1_to_blankout"]),
                "fixed_half": float(values["fixed_half"]["w1_to_blankout"]),
                "adaptive": float(values["adaptive"]["w1_to_blankout"]),
                "blankout_vs_gradient": float(
                    values["matched_probability_gradient"]["w1_to_blankout"],
                ),
            },
        )
    write_table(output_dir, "blankout", rows)


def render_approximation_table(
    config: PaperRenderConfig,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """Render the corpus-rollout approximation-error table."""
    rows: list[dict[str, Any]] = []
    for model, spec in config.models.items():
        for dataset in config.main_datasets:
            directory = results_dir / dataset / "256" / model / "rollout"
            path = directory / (
                "approximation_metrics.csv"
                if spec.family == "alibi"
                else "approximation_ladder_metrics.csv"
            )
            if not path.exists():
                continue
            values = read_csv(path)
            if spec.family == "alibi":
                by_name = {row["comparison"]: row for row in values}
                row = {
                    "model": model,
                    "dataset": dataset,
                    "cross_layer": float(by_name["input_vs_joint"]["wasserstein_normalized"]),
                    "within_layer": float(by_name["joint_vs_mean_field"]["wasserstein_normalized"]),
                    "combined": float(by_name["input_vs_mean_field"]["wasserstein_normalized"]),
                }
            else:
                target = next(
                    item
                    for item in values
                    if "three-norm Frobenius" in item["variant"]
                )
                row = {
                    "model": model,
                    "dataset": dataset,
                    "cross_layer": float(target["cross_layer"]),
                    "within_layer": float(target["within_layer"]),
                    "combined": float(target["combined"]),
                }
            rows.append(row)
    write_table(output_dir, "approximation_errors", rows)


def render_mixing_table(
    config: PaperRenderConfig,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """Render the mixing-schedule ablation table."""
    rows: list[dict[str, Any]] = []
    for model, spec in config.models.items():
        main_dir = results_dir / "fineweb-edu" / "256" / model / "rollout"
        try:
            baseline = rollout_metrics(spec.family, main_dir)
        except (FileNotFoundError, KeyError):
            continue
        if spec.family == "alibi":
            metrics = {row["variant"]: row for row in read_csv(main_dir / "metrics.csv")}
            relative = float(metrics["original"]["wasserstein_normalized"])
        else:
            diagnostic = main_dir.parent / "rollout_diagnostic" / "forward_source_metrics.csv"
            if not diagnostic.exists():
                continue
            metrics = {
                row["variant"]: row
                for row in read_csv(diagnostic)
                if row["aggregation"] == "Separate means"
            }
            relative = float(
                metrics["Forward ALTI attention kernel plus measured lambda"][
                    "wasserstein_normalized"
                ],
            )
        rows.append(
            {
                "model": model,
                "attention_only": baseline["attention_only"],
                "fixed_half": baseline["fixed_half"],
                "relative_norm": relative,
                "norm_shapley": baseline["adaptive"],
            },
        )
    write_table(output_dir, "mixing_ablation", rows)


def render_monotonicity_table(
    config: PaperRenderConfig,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """Render the stochastic-monotonicity table."""
    rows: list[dict[str, Any]] = []
    for model, spec in config.models.items():
        for dataset in config.main_datasets:
            root = results_dir / dataset / "256" / model
            if spec.family == "rope":
                candidates = list((root / "monotonicity").glob("samples-*/monotonicity.csv"))
                if candidates:
                    path = max(
                        candidates,
                        key=lambda item: int(item.parent.name.removeprefix("samples-")),
                    )
                else:
                    path = root / "monotonicity" / "missing.csv"
            else:
                path = root / "monotonicity.csv"
            if not path.exists():
                continue
            aggregate = read_csv(path)[-1]
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "violation_rate": float(aggregate["threshold_violation_rate"]),
                    "conditional_shortfall": float(aggregate["threshold_conditional_mean"]),
                    "unconditional_shortfall": float(aggregate["threshold_unconditional_mean"]),
                },
            )
    write_table(output_dir, "monotonicity", rows)


def render_intervention_table(
    config: PaperRenderConfig,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """Render the attention-branch intervention table (unified or legacy JSON names)."""
    rows: list[dict[str, Any]] = []
    for model in config.intervention_models:
        root = results_dir / "intervention" / model
        primary = root / "beta_results_metrics.json"
        legacy = root / "rope_beta_results_metrics.json"
        path = primary if primary.exists() else legacy
        if not path.exists():
            continue
        values = json.loads(path.read_text(encoding="utf-8"))
        for beta in config.intervention_betas:
            key = str(beta)
            prefix_ci = values["ci_prefix"][key]
            recency_ci = values["ci_recency"][key]
            stability = values["stability"][key]
            rows.append(
                {
                    "model": model,
                    "beta": beta,
                    "predicted_prefix": float(values["delta_prefix_predicted"][key]),
                    "measured_prefix": float(values["delta_prefix_measured"][key]),
                    "prefix_ci_low": float(prefix_ci[0]),
                    "prefix_ci_high": float(prefix_ci[1]),
                    "predicted_recency": float(values["delta_recency_predicted"][key]),
                    "measured_recency": float(values["delta_recency_measured"][key]),
                    "recency_ci_low": float(recency_ci[0]),
                    "recency_ci_high": float(recency_ci[1]),
                    "kl": float(stability["mean_kl"]),
                    "top1": float(stability["top1_unchanged_fraction"]),
                },
            )
    write_table(output_dir, "intervention", rows)


def render_profiles_and_lambdas(
    config: PaperRenderConfig,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """Render 256-token influence profile comparisons and mixing-coefficient plots."""
    figure_root = output_dir / "figures"
    profile_root = figure_root / "profiles"
    profile_root.mkdir(parents=True, exist_ok=True)
    colors = {
        "attention_only": "#4477AA",
        "fixed_half": "#EE6677",
        "adaptive": "#228833",
        "measured": "#AA3377",
    }
    for dataset in config.main_datasets:
        schedules: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {
            "alibi": [],
            "rope": [],
        }
        for model, spec in config.models.items():
            directory = results_dir / dataset / "256" / model / "rollout"
            try:
                profiles = rollout_profiles(spec.family, directory)
            except (FileNotFoundError, KeyError):
                continue
            fig, axis = plt.subplots(figsize=(4.4, 2.8))
            positions = np.arange(1, profiles["measured"].size + 1)
            for name in ("attention_only", "fixed_half", "adaptive", "measured"):
                axis.plot(
                    positions,
                    profiles[name],
                    color=colors[name],
                    label=name.replace("_", " "),
                )
            axis.set_xlabel("Input-token position")
            axis.set_ylabel("Normalized influence")
            axis.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            # Use explicit extension concatenation so dotted model names (e.g. qwen2.5-7b) are preserved.
            base_name = f"{model}_{dataset}_256"
            fig.savefig(profile_root / f"{base_name}.pdf", bbox_inches="tight")
            fig.savefig(profile_root / f"{base_name}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)
            schedules[spec.family].append(
                (model, profiles["lambda"], profiles["lambda_ci95"]),
            )
        for family, entries in schedules.items():
            if not entries:
                continue
            fig, axis = plt.subplots(figsize=(5.2, 3.0))
            for model, values, ci in entries:
                depth = np.arange(1, values.size + 1)
                axis.plot(depth, values, label=model)
                axis.fill_between(depth, values - ci, values + ci, alpha=0.15)
            axis.set_xlabel("Layer")
            axis.set_ylabel("Mixing coefficient")
            axis.legend(frameon=False, fontsize=7, ncol=2)
            fig.tight_layout()
            base_name = f"lambda_{family}_{dataset}_256"
            fig.savefig(figure_root / f"{base_name}.pdf", bbox_inches="tight")
            fig.savefig(figure_root / f"{base_name}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)


def render_context_profiles(
    config: PaperRenderConfig,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """Render 2048-token Wikipedia gradient influence profiles."""
    figure_root = output_dir / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    entries: dict[str, list[tuple[str, np.ndarray]]] = {"alibi": [], "rope": []}
    for model, spec in config.models.items():
        path = (
            results_dir
            / "wikipedia"
            / "2048"
            / model
            / "attribution"
            / "output_prob_input_grad_l2_mean.npy"
        )
        if path.exists():
            entries[spec.family].append((model, normalize_profile(np.load(path))))
    for family, profiles in entries.items():
        if not profiles:
            continue
        fig, axes = plt.subplots(
            1,
            len(profiles),
            figsize=(3.0 * len(profiles), 2.5),
            squeeze=False,
        )
        for axis, (model, profile) in zip(axes[0], profiles, strict=True):
            axis.plot(np.arange(1, profile.size + 1), profile, color="#AA3377")
            axis.set_title(model, fontsize=9)
            axis.set_xlabel("Position")
        axes[0][0].set_ylabel("Normalized influence")
        fig.tight_layout()
        base_name = f"gradient_influence_{family}_wikipedia_2048"
        fig.savefig(figure_root / f"{base_name}.pdf", bbox_inches="tight")
        fig.savefig(figure_root / f"{base_name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main(
    results_dir: Annotated[
        Path,
        typer.Option("--results-dir", help="Root directory containing experiment outputs."),
    ] = DEFAULT_RESULTS,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Destination directory for rendered tables and figures."),
    ] = DEFAULT_OUTPUT,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Optional PaperRenderConfig YAML overriding defaults."),
    ] = None,
) -> None:
    """Render all available paper tables and figures from canonical result directories."""
    config = (
        load_config(config_path, PaperRenderConfig)
        if config_path is not None
        else DEFAULT_PAPER_RENDER_CONFIG
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    render_model_table(config, output_dir)
    render_rollout_table(config, results_dir, output_dir, 256, config.main_datasets)
    render_rollout_table(config, results_dir, output_dir, 2048, config.context_datasets)
    render_blankout_table(config, results_dir, output_dir)
    render_approximation_table(config, results_dir, output_dir)
    render_mixing_table(config, results_dir, output_dir)
    render_monotonicity_table(config, results_dir, output_dir)
    render_intervention_table(config, results_dir, output_dir)
    render_profiles_and_lambdas(config, results_dir, output_dir)
    render_context_profiles(config, results_dir, output_dir)
    logger.info("Rendered available tables and figures", output_dir=str(output_dir))


if __name__ == "__main__":
    typer.run(main)
