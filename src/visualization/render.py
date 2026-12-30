"""Render paper tables and figures from canonical result directories."""

from collections.abc import Mapping, Sequence
import csv
import json
from pathlib import Path
from typing import Annotated, Literal

from jaxtyping import Float, Int
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pydantic
import typer

from src.util.checkpoint import TableScalar, atomic_write_csv
from src.util.logging import LoggerWrapper, LoggingConfig
from src.util.plotting import apply_science_style
from src.util.profiles import normalize_profile
from src.util.pydantic import load_config

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "results"
DEFAULT_OUTPUT = ROOT / "paper_outputs"
DEFAULT_README_FIGURES_DIR = ROOT / "figures" / "readme"
DEFAULT_RENDER_CONFIG_PATH = ROOT / "config" / "render.yaml"

DEFAULT_DATASET_LABELS: dict[str, str] = {
    "fineweb-edu": "FineWeb-Edu",
    "dclm-baseline": "DCLM-Baseline",
    "wikipedia": "Wikipedia",
}
APPROXIMATION_ERROR_SCALE = 1e3
PERCENT_SCALE = 100.0
ROLLOUT_TABLE_VARIANTS: tuple[str, ...] = (
    "attention_only",
    "fixed_half",
    "norm_shapley",
)
APPROXIMATION_COMPONENTS: tuple[str, ...] = ("cross_layer", "within_layer", "combined")
BLANKOUT_COLUMNS: tuple[str, ...] = (
    "attention_only",
    "fixed_half",
    "norm_shapley",
    "blankout_vs_gradient",
)
MIXING_ABLATION_COLUMNS: tuple[str, ...] = (
    "attention_only",
    "fixed_half",
    "relative_norm",
    "norm_shapley",
)
CONTROLLED_PROFILE_COLOR = "#4477AA"
MEASURED_PROFILE_COLOR = "#66CCEE"
LAMBDA_MODEL_PALETTE: tuple[str, ...] = (
    "#4477AA",
    "#EE6677",
    "#228833",
    "#CCBB44",
    "#66CCEE",
    "#AA3377",
    "#BBBBBB",
)
PROFILE_COLUMNS: tuple[tuple[str, str, str, str], ...] = (
    (
        "attention_only",
        "$p^{(T)}(j)$",
        CONTROLLED_PROFILE_COLOR,
        "(a) Attention-only rollout\n($\\lambda_t = 1$)",
    ),
    (
        "fixed_half",
        "$p^{(T)}(j)$",
        CONTROLLED_PROFILE_COLOR,
        "(b) Fixed residual rollout\n($\\lambda_t = \\frac{1}{2}$)",
    ),
    (
        "norm_shapley",
        "$p^{(T)}(j)$",
        CONTROLLED_PROFILE_COLOR,
        "(c) Adaptive residual rollout",
    ),
    (
        "measured",
        "$\\hat{q}_{\\mathrm{grad}}(j)$",
        MEASURED_PROFILE_COLOR,
        "(d) Measured input token\ninfluence",
    ),
)
README_PROFILE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("attention_only", "attention_only", "$p^{(T)}(j)$", CONTROLLED_PROFILE_COLOR),
    ("fixed_half", "fixed_residual", "$p^{(T)}(j)$", CONTROLLED_PROFILE_COLOR),
    ("norm_shapley", "adaptive", "$p^{(T)}(j)$", CONTROLLED_PROFILE_COLOR),
    (
        "measured",
        "measured",
        "$\\hat{q}_{\\mathrm{grad}}(j)$",
        MEASURED_PROFILE_COLOR,
    ),
)


class PaperModelMetadata(pydantic.BaseModel):
    """Metadata needed to render paper tables and figures for one model."""

    family: Literal["alibi", "rope"] = pydantic.Field(
        description="Positional encoding family of the model.",
    )
    parameters: str = pydantic.Field(
        description="Parameter count label displayed in paper tables.",
    )
    depth: pydantic.PositiveInt = pydantic.Field(
        description="Number of transformer decoder layers in the model.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class PaperLicenseEntry(pydantic.BaseModel):
    """License metadata entry for one model family or dataset in Table 10."""

    resource: str = pydantic.Field(
        description="Display name of the model family or evaluation dataset.",
    )
    kind: Literal["model", "dataset"] = pydantic.Field(
        description="Resource category distinguishing pretrained models from evaluation datasets.",
    )
    license: str = pydantic.Field(
        description="License identifier governing distribution and use of the resource.",
    )
    link: str = pydantic.Field(
        description="Public repository URL hosting the model checkpoint or dataset.",
    )
    citation: str = pydantic.Field(
        description="Primary bibliographic citation associated with the resource.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class PaperRenderConfig(pydantic.BaseModel):
    """Render configuration listing paper models, datasets, and intervention subset."""

    models: dict[str, PaperModelMetadata] = pydantic.Field(
        description="Ordered mapping from model name to table and figure metadata.",
    )
    main_datasets: list[str] = pydantic.Field(
        description="Datasets included in the 256-token evaluation tables and figures.",
    )
    dataset_labels: dict[str, str] = pydantic.Field(
        default_factory=lambda: dict(DEFAULT_DATASET_LABELS),
        description="Display titles for dataset identifiers rendered in figure subcaptions.",
    )
    context_datasets: list[str] = pydantic.Field(
        description="Datasets included in the 2048-token long-context tables and figures.",
    )
    figure_1_models: tuple[str, ...] = pydantic.Field(
        default=(),
        description="Ordered model names displayed as rows in Figure 1.",
    )
    figure_2_models: tuple[str, ...] = pydantic.Field(
        default=(),
        description="Ordered ALiBi model names displayed as rows in Figure 2.",
    )
    figure_3_models: tuple[str, ...] = pydantic.Field(
        default=(),
        description="Ordered RoPE model names displayed as rows in Figure 3.",
    )
    figure_6_alibi_models: tuple[str, ...] = pydantic.Field(
        default=(),
        description="Ordered ALiBi model names displayed across the top row of Figure 6.",
    )
    figure_6_rope_models: tuple[str, ...] = pydantic.Field(
        default=(),
        description="Ordered RoPE model names displayed across the bottom row of Figure 6.",
    )
    intervention_models: list[str] = pydantic.Field(
        description="Model names included in the attention-branch intervention table.",
    )
    intervention_betas: tuple[float, ...] = pydantic.Field(
        default=(0.8, 1.2),
        description="Beta scaling values reported in the intervention table.",
    )
    licenses: tuple[PaperLicenseEntry, ...] = pydantic.Field(
        default=(),
        description="Ordered model and dataset license entries rendered in Table 10.",
    )
    logging_config: LoggingConfig = pydantic.Field(
        default_factory=LoggingConfig,
        description="Structured console and file logging configuration.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="after")
    def validate_model_references(self) -> "PaperRenderConfig":
        """
        Validate model membership and positional-encoding families across configured rosters.

        Returns:
            Validated `PaperRenderConfig` instance.

        """
        if not self.models:
            raise ValueError("models must be non-empty.")
        rosters: tuple[
            tuple[str, Sequence[str], Literal["alibi", "rope"] | None], ...
        ] = (
            ("intervention_models", self.intervention_models, None),
            ("figure_1_models", self.figure_1_models, None),
            ("figure_2_models", self.figure_2_models, "alibi"),
            ("figure_3_models", self.figure_3_models, "rope"),
            ("figure_6_alibi_models", self.figure_6_alibi_models, "alibi"),
            ("figure_6_rope_models", self.figure_6_rope_models, "rope"),
        )
        for field_name, names, expected_family in rosters:
            missing = [name for name in names if name not in self.models]
            if missing:
                raise ValueError(
                    f"{field_name} contains unknown model names: {', '.join(missing)}."
                )
            if expected_family is not None:
                mismatched = [
                    name
                    for name in names
                    if self.models[name].family != expected_family
                ]
                if mismatched:
                    raise ValueError(
                        f"{field_name} requires {expected_family} models, got: {', '.join(mismatched)}.",
                    )
        return self

    def _models_for_family(self, family: Literal["alibi", "rope"]) -> tuple[str, ...]:
        return tuple(
            name for name, spec in self.models.items() if spec.family == family
        )

    @property
    def resolved_figure_1_models(self) -> tuple[str, ...]:
        """Return the Figure 1 model order, falling back to the first ALiBi and RoPE models."""
        if self.figure_1_models:
            return self.figure_1_models
        alibi = self._models_for_family("alibi")
        rope = self._models_for_family("rope")
        return alibi[:1] + rope[:1]

    @property
    def resolved_figure_2_models(self) -> tuple[str, ...]:
        """Return the Figure 2 ALiBi model order, falling back to remaining ALiBi models."""
        if self.figure_2_models:
            return self.figure_2_models
        excluded = set(self.resolved_figure_1_models)
        return tuple(
            name for name in self._models_for_family("alibi") if name not in excluded
        )

    @property
    def resolved_figure_3_models(self) -> tuple[str, ...]:
        """Return the Figure 3 RoPE model order, falling back to remaining RoPE models."""
        if self.figure_3_models:
            return self.figure_3_models
        excluded = set(self.resolved_figure_1_models)
        return tuple(
            name for name in self._models_for_family("rope") if name not in excluded
        )

    @property
    def resolved_figure_6_alibi_models(self) -> tuple[str, ...]:
        """Return the Figure 6 top-row ALiBi model order."""
        if self.figure_6_alibi_models:
            return self.figure_6_alibi_models
        return self._models_for_family("alibi")

    @property
    def resolved_figure_6_rope_models(self) -> tuple[str, ...]:
        """Return the Figure 6 bottom-row RoPE model order."""
        if self.figure_6_rope_models:
            return self.figure_6_rope_models
        return self._models_for_family("rope")

    def dataset_display_label(self, dataset: str) -> str:
        """
        Return the display title for a dataset identifier.

        Args:
            dataset: Canonical dataset identifier string.

        Returns:
            Human-readable dataset label.

        """
        return self.dataset_labels.get(dataset, dataset)


def read_csv(path: Path) -> list[dict[str, str]]:
    """
    Read a CSV file as a list of row dicts.

    Args:
        path: Source CSV file path.

    Returns:
        List of row dictionaries parsed by `csv.DictReader`.

    """
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def rollout_metrics(directory: Path) -> dict[str, float]:
    """
    Extract normalized W1 metrics for all four rollout schedules from `metrics.csv`.

    Args:
        directory: Rollout output directory containing `metrics.csv`.

    Returns:
        Dictionary mapping each rollout schedule name to its mean-field normalized Wasserstein-1 distance.

    """
    rows = read_csv(directory / "metrics.csv")
    by_name = {
        row["variant"]: row for row in rows if row["aggregation"] == "mean_field"
    }
    return {
        key: float(by_name[key]["wasserstein_normalized"])
        for key in ("attention_only", "fixed_half", "relative_norm", "norm_shapley")
    }


def rollout_profiles(directory: Path) -> dict[str, Float[np.ndarray, " axis"]]:
    """
    Load normalized rollout profiles and norm-Shapley lambda schedule from NPZ.

    Args:
        directory: Rollout output directory containing `rollout_results.npz`.

    Returns:
        Dictionary containing normalized profiles, mean lambda schedule, and 95% confidence bounds.

    """
    with np.load(directory / "rollout_results.npz", allow_pickle=False) as data:
        return {
            "measured": normalize_profile(data["measured"]),
            "attention_only": normalize_profile(data["profile_attention_only"]),
            "fixed_half": normalize_profile(data["profile_fixed_half"]),
            "norm_shapley": normalize_profile(data["profile_norm_shapley"]),
            "lambda": np.asarray(data["lambda_norm_shapley"]),
            "lambda_ci95": np.asarray(data["lambda_ci95_norm_shapley"]),
        }


TableRow = dict[str, TableScalar]


def write_table(
    output_dir: Path,
    *,
    stem: str,
    rows: Sequence[Mapping[str, TableScalar]],
) -> None:
    """
    Write CSV rows for one paper table.

    Args:
        output_dir: Root paper output directory containing the `tables/` subdirectory.
        stem: Base filename stem for `tables/<stem>.csv`.
        rows: Sequence of row mappings to persist when non-empty.

    """
    if not rows:
        return
    atomic_write_csv(output_dir / "tables" / f"{stem}.csv", rows)


def _append_mean_row(
    *,
    rows: Sequence[Mapping[str, TableScalar]],
    label_key: str,
    metric_keys: Sequence[str],
) -> list[TableRow]:
    if not rows:
        return []
    mean_row: TableRow = {label_key: "Mean"}
    for key in metric_keys:
        mean_row[key] = float(np.mean([float(row[key]) for row in rows]))
    return [dict(row) for row in rows] + [mean_row]


def render_model_table(config: PaperRenderConfig, *, output_dir: Path) -> None:
    """
    Render the model inventory table.

    Args:
        config: Validated paper render configuration listing models and metadata.
        output_dir: Root paper output directory receiving `tables/models.csv`.

    """
    rows = [
        {
            "model": model,
            "encoding": "ALiBi" if spec.family == "alibi" else "RoPE",
            "parameters": spec.parameters,
            "depth": spec.depth,
        }
        for model, spec in config.models.items()
    ]
    write_table(output_dir, stem="models", rows=rows)


def render_main_rollout_table(
    config: PaperRenderConfig,
    *,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """
    Render the primary 256-token Wasserstein distance table.

    Args:
        config: Validated paper render configuration listing models and primary dataset.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Root paper output directory receiving `tables/main_wasserstein_256.csv`.

    """
    if not config.main_datasets:
        return
    primary_dataset = config.main_datasets[0]
    rows: list[TableRow] = []
    for model in config.models:
        directory = results_dir / primary_dataset / "256" / model / "rollout"
        try:
            metrics = rollout_metrics(directory)
        except (FileNotFoundError, KeyError):
            continue
        rows.append(
            {
                "model": model,
                "attention_only": metrics["attention_only"],
                "fixed_half": metrics["fixed_half"],
                "norm_shapley": metrics["norm_shapley"],
            },
        )
    write_table(output_dir, stem="main_wasserstein_256", rows=rows)


def render_rollout_grid_table(
    config: PaperRenderConfig,
    *,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """
    Render the multi-dataset 256-token Wasserstein pivot table.

    Args:
        config: Validated paper render configuration listing models and main datasets.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Root paper output directory receiving `tables/wasserstein_256.csv`.

    """
    collected: dict[tuple[str, str], dict[str, float]] = {}
    for model in config.models:
        for dataset in config.main_datasets:
            directory = results_dir / dataset / "256" / model / "rollout"
            try:
                collected[(model, dataset)] = rollout_metrics(directory)
            except (FileNotFoundError, KeyError):
                continue
    active_datasets = [
        dataset
        for dataset in config.main_datasets
        if any((model, dataset) in collected for model in config.models)
    ]
    rows: list[TableRow] = []
    for model in config.models:
        if not any((model, dataset) in collected for dataset in active_datasets):
            continue
        row: TableRow = {"model": model}
        for dataset in active_datasets:
            metrics = collected.get((model, dataset))
            for variant in ROLLOUT_TABLE_VARIANTS:
                column = f"{dataset}_{variant}"
                row[column] = metrics[variant] if metrics is not None else ""
        rows.append(row)
    write_table(output_dir, stem="wasserstein_256", rows=rows)


def render_context_rollout_table(
    config: PaperRenderConfig,
    *,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """
    Render the 2048-token long-context Wasserstein distance table.

    Args:
        config: Validated paper render configuration listing models and context datasets.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Root paper output directory receiving `tables/wasserstein_2048.csv`.

    """
    include_dataset = len(config.context_datasets) > 1
    rows: list[TableRow] = []
    for model in config.models:
        for dataset in config.context_datasets:
            directory = results_dir / dataset / "2048" / model / "rollout"
            try:
                metrics = rollout_metrics(directory)
            except (FileNotFoundError, KeyError):
                continue
            row: TableRow = {"model": model}
            if include_dataset:
                row["dataset"] = dataset
            row["attention_only"] = metrics["attention_only"]
            row["fixed_half"] = metrics["fixed_half"]
            row["norm_shapley"] = metrics["norm_shapley"]
            rows.append(row)
    write_table(output_dir, stem="wasserstein_2048", rows=rows)


def render_blankout_table(
    config: PaperRenderConfig,
    *,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """
    Render the blank-out validation table with a Mean summary row.

    Args:
        config: Validated paper render configuration listing models.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Root paper output directory receiving `tables/blankout.csv`.

    """
    rows: list[TableRow] = []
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
                "norm_shapley": float(values["norm_shapley"]["w1_to_blankout"]),
                "blankout_vs_gradient": float(
                    values["matched_probability_gradient"]["w1_to_blankout"],
                ),
            },
        )
    table_rows = _append_mean_row(
        rows=rows,
        label_key="model",
        metric_keys=BLANKOUT_COLUMNS,
    )
    write_table(output_dir, stem="blankout", rows=table_rows)


def render_approximation_table(
    config: PaperRenderConfig,
    *,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """
    Render the corpus-rollout approximation-error pivot table scaled by 1e3.

    Args:
        config: Validated paper render configuration listing models and main datasets.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Root paper output directory receiving `tables/approximation_errors.csv`.

    """
    collected: dict[tuple[str, str], dict[str, float]] = {}
    for model in config.models:
        for dataset in config.main_datasets:
            path = (
                results_dir
                / dataset
                / "256"
                / model
                / "rollout"
                / "approximation_metrics.csv"
            )
            if not path.exists():
                continue
            target = next(
                item for item in read_csv(path) if item["variant"] == "norm_shapley"
            )
            collected[(model, dataset)] = {
                component: float(target[component]) * APPROXIMATION_ERROR_SCALE
                for component in APPROXIMATION_COMPONENTS
            }
    active_datasets = [
        dataset
        for dataset in config.main_datasets
        if any((model, dataset) in collected for model in config.models)
    ]
    rows: list[TableRow] = []
    for model in config.models:
        if not any((model, dataset) in collected for dataset in active_datasets):
            continue
        row: TableRow = {"model": model}
        for dataset in active_datasets:
            metrics = collected.get((model, dataset))
            for component in APPROXIMATION_COMPONENTS:
                column = f"{dataset}_{component}"
                row[column] = metrics[component] if metrics is not None else ""
        rows.append(row)
    write_table(output_dir, stem="approximation_errors", rows=rows)


def render_mixing_table(
    config: PaperRenderConfig,
    *,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """
    Render the mixing-schedule ablation table with a Mean summary row.

    Args:
        config: Validated paper render configuration listing models.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Root paper output directory receiving `tables/mixing_ablation.csv`.

    """
    rows: list[TableRow] = []
    for model in config.models:
        main_dir = results_dir / "fineweb-edu" / "256" / model / "rollout"
        try:
            metrics = rollout_metrics(main_dir)
        except (FileNotFoundError, KeyError):
            continue
        rows.append(
            {
                "model": model,
                "attention_only": metrics["attention_only"],
                "fixed_half": metrics["fixed_half"],
                "relative_norm": metrics["relative_norm"],
                "norm_shapley": metrics["norm_shapley"],
            },
        )
    table_rows = _append_mean_row(
        rows=rows,
        label_key="model",
        metric_keys=MIXING_ABLATION_COLUMNS,
    )
    write_table(output_dir, stem="mixing_ablation", rows=table_rows)


def render_monotonicity_table(
    config: PaperRenderConfig,
    *,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """
    Render the stochastic-monotonicity table.

    Args:
        config: Validated paper render configuration listing models and main datasets.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Root paper output directory receiving `tables/monotonicity.csv`.

    """
    rows: list[TableRow] = []
    for model in config.models:
        for dataset in config.main_datasets:
            path = (
                results_dir
                / dataset
                / "256"
                / model
                / "monotonicity"
                / "monotonicity.csv"
            )
            if not path.exists():
                continue
            aggregate = read_csv(path)[-1]
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "violation_rate": float(aggregate["threshold_violation_rate"]),
                    "conditional_shortfall": float(
                        aggregate["threshold_conditional_mean"]
                    ),
                    "unconditional_shortfall": float(
                        aggregate["threshold_unconditional_mean"]
                    ),
                },
            )
    write_table(output_dir, stem="monotonicity", rows=rows)


def render_intervention_tables(
    config: PaperRenderConfig,
    *,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """
    Render percentage-point intervention deltas and pivoted stability tables.

    Args:
        config: Validated paper render configuration listing intervention models and beta values.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Root paper output directory receiving `intervention_deltas.csv` and `intervention_stability.csv`.

    """
    if not config.intervention_betas:
        return
    delta_rows: list[TableRow] = []
    stability_rows: list[TableRow] = []
    for model in config.intervention_models:
        path = (
            results_dir
            / "fineweb-edu"
            / "256"
            / model
            / "intervention"
            / "beta_results_metrics.json"
        )
        if not path.exists():
            continue
        values = json.loads(path.read_text(encoding="utf-8"))
        stability_row: TableRow = {"model": model}
        for beta in config.intervention_betas:
            key = str(beta)
            prefix_ci = values["ci_prefix"][key]
            recency_ci = values["ci_recency"][key]
            stability = values["stability"][key]
            delta_rows.append(
                {
                    "model": model,
                    "beta": beta,
                    "predicted_prefix": float(values["delta_prefix_predicted"][key])
                    * PERCENT_SCALE,
                    "measured_prefix": float(values["delta_prefix_measured"][key])
                    * PERCENT_SCALE,
                    "prefix_ci_low": float(prefix_ci[0]) * PERCENT_SCALE,
                    "prefix_ci_high": float(prefix_ci[1]) * PERCENT_SCALE,
                    "predicted_recency": float(values["delta_recency_predicted"][key])
                    * PERCENT_SCALE,
                    "measured_recency": float(values["delta_recency_measured"][key])
                    * PERCENT_SCALE,
                    "recency_ci_low": float(recency_ci[0]) * PERCENT_SCALE,
                    "recency_ci_high": float(recency_ci[1]) * PERCENT_SCALE,
                },
            )
            stability_row[f"beta_{key}_kl"] = float(stability["mean_kl"])
            stability_row[f"beta_{key}_top1_pct"] = (
                float(stability["top1_unchanged_fraction"]) * PERCENT_SCALE
            )
        stability_rows.append(stability_row)
    write_table(output_dir, stem="intervention_deltas", rows=delta_rows)
    write_table(output_dir, stem="intervention_stability", rows=stability_rows)


def render_license_table(config: PaperRenderConfig, *, output_dir: Path) -> None:
    """
    Render the model and dataset license manifest table.

    Args:
        config: Validated paper render configuration listing license entries.
        output_dir: Root paper output directory receiving `tables/licenses.csv`.

    """
    rows = [
        {
            "resource": entry.resource,
            "kind": entry.kind,
            "license": entry.license,
            "link": entry.link,
            "citation": entry.citation,
        }
        for entry in config.licenses
    ]
    write_table(output_dir, stem="licenses", rows=rows)


def _family_model_colors(
    config: PaperRenderConfig,
    *,
    family: Literal["alibi", "rope"],
) -> dict[str, str]:
    models = [name for name, spec in config.models.items() if spec.family == family]
    return {
        model: LAMBDA_MODEL_PALETTE[index % len(LAMBDA_MODEL_PALETTE)]
        for index, model in enumerate(models)
    }


def _collect_profile_rows(
    models: Sequence[str],
    *,
    dataset_profiles: Mapping[str, Mapping[str, Float[np.ndarray, " axis"]]],
) -> list[tuple[str, Mapping[str, Float[np.ndarray, " axis"]]]]:
    return [
        (model, dataset_profiles[model])
        for model in models
        if model in dataset_profiles
    ]


def _save_pdf(figure: Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight", dpi=400)
    plt.close(figure)


def _save_png(figure: Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight", dpi=400)
    plt.close(figure)


def build_readme_profile_figure(
    *,
    profile: Float[np.ndarray, " sequence_length"],
    y_label: str,
    color: str,
) -> Figure:
    """
    Build a single-panel 256-token influence profile figure for README display.

    Args:
        profile: Normalized one-dimensional token influence distribution.
        y_label: Mathematical y-axis label string.
        color: Hex stroke color for the plotted series.

    Returns:
        Matplotlib figure styled to match the standalone README panel layout.

    """
    values: Float[np.ndarray, " sequence_length"] = np.asarray(
        profile, dtype=np.float64
    )
    if values.ndim != 1 or values.size == 0:
        raise ValueError("profile must be a non-empty one-dimensional array.")
    apply_science_style()
    positions: Int[np.ndarray, " sequence_length"] = np.arange(values.size)
    fig, axis = plt.subplots(figsize=(4.0, 3.0), dpi=400)
    axis.plot(
        positions,
        values,
        color=color,
        marker="o",
        linewidth=1.5,
    )
    axis.set_xlabel("Token position", fontsize=14)
    axis.set_ylabel(y_label, fontsize=14)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    axis.tick_params(axis="both", which="major", labelsize=11)
    axis.margins(x=0.02)
    axis.grid(visible=True, which="major", alpha=0.2)
    fig.tight_layout()
    return fig


def render_readme_figures(
    *,
    config: PaperRenderConfig,
    results_dir: Path,
    output_dir: Path,
) -> list[Path]:
    """
    Render the representative ALiBi and RoPE profile PNG panels embedded in README.md.

    Args:
        config: Validated paper render configuration identifying primary dataset and Figure 1 models.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Destination directory for `{family}_{variant}.png` files.

    Returns:
        Ordered list of PNG file paths written to `output_dir`.

    """
    if not config.main_datasets:
        return []
    primary_dataset = config.main_datasets[0]
    written: list[Path] = []
    for model in config.resolved_figure_1_models:
        family = config.models[model].family
        directory = results_dir / primary_dataset / "256" / model / "rollout"
        try:
            profiles = rollout_profiles(directory)
        except (FileNotFoundError, KeyError):
            continue
        for profile_key, file_stem, y_label, color in README_PROFILE_SPECS:
            fig = build_readme_profile_figure(
                profile=profiles[profile_key],
                y_label=y_label,
                color=color,
            )
            destination = output_dir / f"{family}_{file_stem}.png"
            _save_png(fig, destination)
            written.append(destination)
    return written


def build_profile_grid_figure(
    *,
    rows: Sequence[tuple[str, Mapping[str, Float[np.ndarray, " axis"]]]],
    include_column_captions: bool,
) -> Figure:
    """
    Build a multi-row, four-column profile comparison grid with independent y-axes.

    Args:
        rows: Ordered sequence of `(model_name, profiles_by_key)` entries.
        include_column_captions: Whether to draw `(a)`-`(d)` captions below the bottom row.

    Returns:
        Matplotlib figure containing `len(rows) * 4` profile axes.

    """
    if not rows:
        raise ValueError("rows must be non-empty.")
    apply_science_style()
    num_rows = len(rows)
    num_cols = len(PROFILE_COLUMNS)
    row_height = 2.05
    header_pad = 0.42
    bottom_inches = 0.85 if include_column_captions else 0.48
    top_inches = 0.42
    total_height = (
        top_inches + bottom_inches + num_rows * row_height + (num_rows - 1) * header_pad
    )
    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=(11.2, total_height),
        sharey=False,
        squeeze=False,
        dpi=200,
    )
    fig.subplots_adjust(
        left=0.068,
        right=0.985,
        bottom=bottom_inches / total_height,
        top=1.0 - top_inches / total_height,
        wspace=0.38,
        hspace=(0.45 + header_pad) / row_height,
    )
    for row_index, (model, profiles) in enumerate(rows):
        for col_index, (key, y_label, color, _caption) in enumerate(PROFILE_COLUMNS):
            axis = axes[row_index, col_index]
            values: Float[np.ndarray, " sequence_length"] = np.asarray(
                profiles[key], dtype=np.float64
            )
            positions: Int[np.ndarray, " sequence_length"] = np.arange(values.size)
            axis.plot(
                positions,
                values,
                color=color,
                marker="o",
                markersize=1.8 if values.size >= 64 else 3.0,
                linewidth=1.05,
            )
            axis.set_xlabel("Token position", fontsize=8)
            axis.set_ylabel(y_label, fontsize=8)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
            axis.tick_params(axis="both", which="major", labelsize=7)
            axis.margins(x=0.02)
            axis.grid(visible=True, which="major", alpha=0.2)
        left_box = axes[row_index, 0].get_position()
        right_box = axes[row_index, num_cols - 1].get_position()
        row_center_x = 0.5 * (left_box.x0 + right_box.x1)
        header_y = left_box.y1 + 0.14 / total_height
        fig.text(
            row_center_x,
            header_y,
            model,
            ha="center",
            va="bottom",
            fontsize=10,
            fontfamily="monospace",
        )
    if include_column_captions:
        caption_y = (bottom_inches - 0.50) / total_height
        for col_index, (_key, _y_label, _color, caption) in enumerate(PROFILE_COLUMNS):
            col_box = axes[num_rows - 1, col_index].get_position()
            fig.text(
                0.5 * (col_box.x0 + col_box.x1),
                caption_y,
                caption,
                ha="center",
                va="top",
                fontsize=8.5,
            )
    return fig


def build_lambda_grid_figure(
    *,
    panels: Sequence[
        tuple[
            str,
            Sequence[
                tuple[
                    str,
                    Float[np.ndarray, " num_layers"],
                    Float[np.ndarray, " num_layers"],
                ]
            ],
        ]
    ],
    model_colors: Mapping[str, str],
) -> Figure:
    """
    Build a single-row mixing-coefficient grid with shared `[0, 1]` y-axes.

    Args:
        panels: Ordered sequence of `(dataset_label, model_schedules)` entries.
        model_colors: Mapping from model name to hex stroke color shared across panels.

    Returns:
        Matplotlib figure with one panel per dataset.

    """
    if not panels:
        raise ValueError("panels must be non-empty.")
    apply_science_style()
    num_panels = len(panels)
    total_width = max(4.6, 4.15 * num_panels)
    total_height = 2.95
    fig, axes = plt.subplots(
        1,
        num_panels,
        figsize=(total_width, total_height),
        sharey=True,
        squeeze=False,
        dpi=200,
    )
    fig.subplots_adjust(
        left=0.075 if num_panels > 1 else 0.16,
        right=0.985,
        bottom=0.28,
        top=0.93,
        wspace=0.22,
    )
    y_ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    for index, (dataset_label, entries) in enumerate(panels):
        axis = axes[0, index]
        for model, values, ci in entries:
            color = model_colors[model]
            layers: Int[np.ndarray, " num_layers"] = np.arange(values.size)
            axis.plot(layers, values, label=model, color=color, linewidth=1.4)
            axis.fill_between(
                layers,
                values - ci,
                values + ci,
                color=color,
                alpha=0.2,
                linewidth=0,
            )
        axis.set_ylim(0.0, 1.0)
        axis.set_yticks(y_ticks)
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        axis.set_xlabel("Layer", fontsize=8.5)
        axis.set_ylabel("$\\lambda_t$", fontsize=8.5)
        axis.tick_params(axis="both", which="major", labelsize=7.5, labelleft=True)
        axis.margins(x=0.02, y=0.0)
        axis.grid(visible=True, which="major", alpha=0.2)
        axis.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.4)
        box = axis.get_position()
        caption_label = f"({chr(ord('a') + index)}) {dataset_label}"
        fig.text(
            0.5 * (box.x0 + box.x1),
            0.09,
            caption_label,
            ha="center",
            va="top",
            fontsize=9,
        )
    return fig


def build_context_grid_figure(
    *,
    rows: Sequence[Sequence[tuple[str, Float[np.ndarray, " sequence_length"]]]],
) -> Figure:
    """
    Build a multi-row long-context influence grid with independent y-axes and sequential labels.

    Args:
        rows: Ordered rows of `(model_name, normalized_profile)` entries.

    Returns:
        Matplotlib figure arranged across rows with `(a)`, `(b)`, ... subcaptions.

    """
    non_empty_rows = [row for row in rows if row]
    if not non_empty_rows:
        raise ValueError("rows must contain at least one entry.")
    apply_science_style()
    num_rows = len(non_empty_rows)
    num_cols = max(len(row) for row in non_empty_rows)
    row_height = 2.05
    caption_pad = 0.56
    top_inches = 0.25
    bottom_inches = 0.68
    total_height = (
        top_inches
        + bottom_inches
        + num_rows * row_height
        + (num_rows - 1) * caption_pad
    )
    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=(max(3.6, 2.75 * num_cols), total_height),
        sharey=False,
        squeeze=False,
        dpi=200,
    )
    fig.subplots_adjust(
        left=0.068 if num_cols > 1 else 0.22,
        right=0.985,
        bottom=bottom_inches / total_height,
        top=1.0 - top_inches / total_height,
        wspace=0.40,
        hspace=(0.45 + caption_pad) / row_height,
    )
    label_index = 0
    for row_index, row_entries in enumerate(non_empty_rows):
        for col_index in range(num_cols):
            axis = axes[row_index, col_index]
            if col_index >= len(row_entries):
                axis.set_visible(False)
                continue
            model, profile = row_entries[col_index]
            values: Float[np.ndarray, " sequence_length"] = np.asarray(
                profile, dtype=np.float64
            )
            positions: Int[np.ndarray, " sequence_length"] = np.arange(values.size)
            axis.plot(
                positions,
                values,
                color=MEASURED_PROFILE_COLOR,
                marker="o",
                markersize=0.8 if values.size >= 512 else 2.4,
                linewidth=0.85,
            )
            axis.set_xlabel("Token position", fontsize=8)
            axis.set_ylabel("$\\hat{q}_{\\mathrm{grad}}(j)$", fontsize=8)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
            axis.tick_params(axis="both", which="major", labelsize=7)
            axis.margins(x=0.02)
            axis.grid(visible=True, which="major", alpha=0.2)
            box = axis.get_position()
            caption = f"({chr(ord('a') + label_index)}) {model}"
            fig.text(
                0.5 * (box.x0 + box.x1),
                box.y0 - 0.42 / total_height,
                caption,
                ha="center",
                va="top",
                fontsize=8.5,
                fontfamily="monospace",
            )
            label_index += 1
    return fig


def _render_composite_profile_and_lambda_figures(
    *,
    config: PaperRenderConfig,
    figure_root: Path,
    primary_profiles: Mapping[str, Mapping[str, Float[np.ndarray, " axis"]]],
    lambda_panels: Mapping[
        Literal["alibi", "rope"],
        Sequence[
            tuple[
                str,
                Sequence[
                    tuple[
                        str,
                        Float[np.ndarray, " num_layers"],
                        Float[np.ndarray, " num_layers"],
                    ]
                ],
            ]
        ],
    ],
) -> None:
    composite_profile_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("figure_1_main_profiles.pdf", config.resolved_figure_1_models),
        ("figure_2_alibi_profiles.pdf", config.resolved_figure_2_models),
        ("figure_3_rope_profiles.pdf", config.resolved_figure_3_models),
    )
    for filename, roster in composite_profile_specs:
        rows = _collect_profile_rows(roster, dataset_profiles=primary_profiles)
        if not rows:
            continue
        fig = build_profile_grid_figure(rows=rows, include_column_captions=True)
        _save_pdf(fig, figure_root / filename)

    lambda_specs: tuple[tuple[Literal["alibi", "rope"], str], ...] = (
        ("alibi", "figure_4_alibi_lambda.pdf"),
        ("rope", "figure_5_rope_lambda.pdf"),
    )
    for family, filename in lambda_specs:
        panels = lambda_panels[family]
        if not panels:
            continue
        colors = _family_model_colors(config, family=family)
        fig = build_lambda_grid_figure(panels=panels, model_colors=colors)
        _save_pdf(fig, figure_root / filename)


def render_profiles_and_lambdas(
    config: PaperRenderConfig,
    *,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """
    Render 256-token influence profile grids and mixing-coefficient schedules.

    Args:
        config: Validated paper render configuration listing models, datasets, and figure rosters.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Root paper output directory receiving profile and lambda figures.

    """
    figure_root = output_dir / "figures"
    profile_root = figure_root / "profiles"
    profile_root.mkdir(parents=True, exist_ok=True)
    primary_dataset = config.main_datasets[0] if config.main_datasets else None
    primary_profiles: dict[str, Mapping[str, Float[np.ndarray, " axis"]]] = {}
    lambda_panels: dict[
        Literal["alibi", "rope"],
        list[
            tuple[
                str,
                list[
                    tuple[
                        str,
                        Float[np.ndarray, " num_layers"],
                        Float[np.ndarray, " num_layers"],
                    ]
                ],
            ]
        ],
    ] = {"alibi": [], "rope": []}

    for dataset in config.main_datasets:
        schedules: dict[
            Literal["alibi", "rope"],
            list[
                tuple[
                    str,
                    Float[np.ndarray, " num_layers"],
                    Float[np.ndarray, " num_layers"],
                ]
            ],
        ] = {"alibi": [], "rope": []}
        for model, spec in config.models.items():
            directory = results_dir / dataset / "256" / model / "rollout"
            try:
                profiles = rollout_profiles(directory)
            except (FileNotFoundError, KeyError):
                continue
            # Use explicit extension concatenation so dotted model names (e.g. qwen2.5-7b) are preserved.
            base_name = f"{model}_{dataset}_256"
            strip_fig = build_profile_grid_figure(
                rows=[(model, profiles)],
                include_column_captions=True,
            )
            _save_pdf(strip_fig, profile_root / f"{base_name}.pdf")
            if dataset == primary_dataset:
                primary_profiles[model] = profiles
            schedules[spec.family].append(
                (model, profiles["lambda"], profiles["lambda_ci95"]),
            )
        dataset_label = config.dataset_display_label(dataset)
        for family in ("alibi", "rope"):
            entries = schedules[family]
            if entries:
                lambda_panels[family].append((dataset_label, entries))

    _render_composite_profile_and_lambda_figures(
        config=config,
        figure_root=figure_root,
        primary_profiles=primary_profiles,
        lambda_panels=lambda_panels,
    )


def render_context_profiles(
    config: PaperRenderConfig,
    *,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """
    Render 2048-token gradient influence grids for configured context datasets.

    Args:
        config: Validated paper render configuration listing context datasets and Figure 6 rosters.
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Root paper output directory receiving Figure 6 PDFs.

    """
    figure_root = output_dir / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    for dataset in config.context_datasets:
        rows: list[list[tuple[str, Float[np.ndarray, " sequence_length"]]]] = []
        for roster in (
            config.resolved_figure_6_alibi_models,
            config.resolved_figure_6_rope_models,
        ):
            row_entries: list[tuple[str, Float[np.ndarray, " sequence_length"]]] = []
            for model in roster:
                path = (
                    results_dir
                    / dataset
                    / "2048"
                    / model
                    / "attribution"
                    / "output_prob_input_grad_l2_mean.npy"
                )
                if path.exists():
                    row_entries.append(
                        (model, normalize_profile(np.load(path, allow_pickle=False))),
                    )
            if row_entries:
                rows.append(row_entries)
        if not rows:
            continue
        fig = build_context_grid_figure(rows=rows)
        base_name = f"figure_6_{dataset}_2048_profiles"
        _save_pdf(fig, figure_root / f"{base_name}.pdf")


def main(
    results_dir: Annotated[
        Path,
        typer.Option(
            "--results-dir", help="Root directory containing experiment outputs."
        ),
    ] = DEFAULT_RESULTS,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Destination directory for rendered tables and figures.",
        ),
    ] = DEFAULT_OUTPUT,
    config_path: Annotated[
        Path,
        typer.Option("--config", help="Path to PaperRenderConfig YAML."),
    ] = DEFAULT_RENDER_CONFIG_PATH,
) -> None:
    """
    Render all available paper tables and figures from canonical result directories.

    Args:
        results_dir: Root directory containing canonical experiment outputs.
        output_dir: Destination directory for rendered tables and figures.
        config_path: Path to the `PaperRenderConfig` YAML file.

    """
    config = load_config(config_path, PaperRenderConfig)
    LoggerWrapper.initialize(config.logging_config, is_main_process=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    render_model_table(config, output_dir=output_dir)
    render_main_rollout_table(config, results_dir=results_dir, output_dir=output_dir)
    render_rollout_grid_table(config, results_dir=results_dir, output_dir=output_dir)
    render_context_rollout_table(config, results_dir=results_dir, output_dir=output_dir)
    render_blankout_table(config, results_dir=results_dir, output_dir=output_dir)
    render_approximation_table(config, results_dir=results_dir, output_dir=output_dir)
    render_mixing_table(config, results_dir=results_dir, output_dir=output_dir)
    render_monotonicity_table(config, results_dir=results_dir, output_dir=output_dir)
    render_intervention_tables(config, results_dir=results_dir, output_dir=output_dir)
    render_license_table(config, output_dir=output_dir)
    render_profiles_and_lambdas(config, results_dir=results_dir, output_dir=output_dir)
    render_context_profiles(config, results_dir=results_dir, output_dir=output_dir)
    LoggerWrapper.info(
        "Rendered available tables and figures", output_dir=str(output_dir)
    )


if __name__ == "__main__":
    typer.run(main)
