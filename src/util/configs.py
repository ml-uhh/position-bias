"""Configuration models for paper experiments."""

from pathlib import Path
from typing import Literal

import pydantic

from src.dataset import DatasetConfig, FineWebEduConfig
from src.util.logging import LoggingConfig

DEFAULT_INTERVENTION_CONFIG_PATH = Path("config/intervention.yaml")
DEFAULT_RENDER_CONFIG_PATH = Path("config/render.yaml")

ForwardMode = Literal["branch_only", "alibi_attention", "rope_transport", "rope_kernel_only"]


def _validate_beta_tuple(betas: tuple[float, ...]) -> tuple[float, ...]:
    if len(set(betas)) != len(betas):
        raise ValueError(f"betas must contain unique values, got {betas}.")
    if list(betas) != sorted(betas):
        raise ValueError(f"betas must be sorted ascending, got {betas}.")
    if 1.0 not in betas:
        raise ValueError(f"betas must include 1.0 as the fixed reference point, got {betas}.")
    return betas


class HFModelConfig(pydantic.BaseModel):
    """Hugging Face model loading configuration."""

    model_id: str = pydantic.Field(
        description="Hugging Face Hub model repository identifier.",
    )
    revision: str | None = pydantic.Field(
        default=None,
        min_length=1,
        description="Optional Hugging Face Hub git commit hash or revision identifier.",
    )
    cache_dir: pydantic.DirectoryPath | None = pydantic.Field(
        default=None,
        description="Existing local directory used to cache Hugging Face model files.",
    )
    max_memory: dict[int | str, str] | None = pydantic.Field(
        default=None,
        description="Optional per-device maximum memory allocation map.",
    )
    device_map: dict[int | str, int | str] | str | None = pydantic.Field(
        default=None,
        description="Device placement strategy passed to Hugging Face model loading.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.field_validator("revision")
    @classmethod
    def validate_revision(cls, value: str | None) -> str | None:
        """Reject whitespace-only revision identifiers."""
        if value is not None and not value.strip():
            raise ValueError("revision must contain non-whitespace characters.")
        return value


class WandBConfig(pydantic.BaseModel):
    """Optional experiment logging configuration."""

    project: str = pydantic.Field(
        default="position-bias",
        description="Weights & Biases project name.",
    )
    entity: str | None = pydantic.Field(
        default=None,
        description="Weights & Biases entity or team name.",
    )
    dir: Path | None = pydantic.Field(
        default=None,
        description="Directory where Weights & Biases run files are stored.",
    )
    id: str | None = pydantic.Field(
        default=None,
        description="Weights & Biases run identifier used for resuming.",
    )
    name: str | None = pydantic.Field(
        default=None,
        description="Display name for the Weights & Biases run.",
    )
    notes: str | None = pydantic.Field(
        default=None,
        description="Detailed notes attached to the Weights & Biases run.",
    )
    tags: list[str] | None = pydantic.Field(
        default=None,
        description="Tags used to categorize the Weights & Biases run.",
    )
    group: str | None = pydantic.Field(
        default=None,
        description="Group name for organizing related Weights & Biases runs.",
    )
    job_type: str | None = pydantic.Field(
        default=None,
        description="Job type label within a Weights & Biases group.",
    )
    save_code: bool | None = pydantic.Field(
        default=None,
        description="Whether to upload source code snapshots to Weights & Biases.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class ForwardMeasurementConfig(pydantic.BaseModel):
    """Configuration for forward branch geometry and optional RoPE transport capture."""

    mode: ForwardMode = pydantic.Field(
        description="Forward capture mode selecting branch statistics, ALiBi attention kernels, RoPE transport, or RoPE kernel-only collection.",
    )
    num_batches: pydantic.PositiveInt | None = pydantic.Field(
        default=None,
        description="Optional override for the number of batches processed during forward measurement.",
    )
    skip_batches: pydantic.NonNegativeInt = pydantic.Field(
        default=0,
        description="Number of initial dataset batches skipped before forward capture begins.",
    )
    query_chunk_size: pydantic.PositiveInt = pydantic.Field(
        default=16,
        description="Number of query rows processed per chunk during RoPE transport computation.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class AttributionMeasurementConfig(pydantic.BaseModel):
    """Configuration for input-embedding probability-gradient attribution."""

    num_batches: pydantic.PositiveInt | None = pydantic.Field(
        default=None,
        description="Optional override for the number of batches processed during attribution.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class BlankoutMeasurementConfig(pydantic.BaseModel):
    """Configuration for matched-prompt token blank-out validation."""

    num_samples: pydantic.PositiveInt = pydantic.Field(
        default=100,
        description="Number of prompts evaluated in the token blank-out experiment.",
    )
    position_batch_size: pydantic.PositiveInt = pydantic.Field(
        default=8,
        description="Number of masked token positions evaluated per forward batch.",
    )
    rollout_profiles: Path | None = pydantic.Field(
        default=None,
        description="Optional path to a saved rollout NPZ archive used for comparison.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class InterventionMeasurementConfig(pydantic.BaseModel):
    """Configuration for GPU attention-branch beta-scaling interventions."""

    num_prompts: pydantic.PositiveInt = pydantic.Field(
        default=1024,
        description="Number of prompts evaluated for each beta scaling factor.",
    )
    betas: tuple[pydantic.PositiveFloat, ...] = pydantic.Field(
        default=(0.8, 1.0, 1.2),
        description="Sorted unique attention-branch scaling factors including 1.0.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="after")
    def validate_betas(self) -> "InterventionMeasurementConfig":
        """Ensure betas are sorted ascending, unique, and include 1.0."""
        _validate_beta_tuple(self.betas)
        return self


class EvalConfig(pydantic.BaseModel):
    """Configuration for model measurements."""

    batch_size: pydantic.PositiveInt = pydantic.Field(
        default=1,
        description="Number of sequences processed per evaluation batch.",
    )
    num_batches: pydantic.PositiveInt = pydantic.Field(
        description="Total number of evaluation batches drawn from the dataset.",
    )
    num_workers: pydantic.NonNegativeInt = pydantic.Field(
        default=0,
        description="Number of DataLoader worker processes.",
    )
    sequence_length: pydantic.PositiveInt = pydantic.Field(
        default=256,
        description="Tokenized prompt length in tokens.",
    )
    save_path: Path = pydantic.Field(
        default=Path("./results"),
        description="Root directory where measurement outputs are written.",
    )
    disable_causal_mask: bool = pydantic.Field(
        default=False,
        description="Whether to disable the causal attention mask during evaluation.",
    )
    hf_model_config: HFModelConfig = pydantic.Field(
        description="Hugging Face model loading configuration.",
    )
    dataset_config: DatasetConfig = pydantic.Field(
        default_factory=lambda: FineWebEduConfig(dataset_name="fineweb-edu"),
        description="Evaluation dataset configuration.",
    )
    wandb_config: WandBConfig = pydantic.Field(
        default_factory=WandBConfig,
        description="Optional Weights & Biases logging configuration.",
    )
    run_name: str | None = pydantic.Field(
        default=None,
        description="Optional human-readable identifier for the evaluation run.",
    )
    logging_config: LoggingConfig = pydantic.Field(
        default_factory=LoggingConfig,
        description="Structured console and file logging configuration.",
    )
    forward_config: ForwardMeasurementConfig | None = pydantic.Field(
        default=None,
        description="Optional forward branch and transport measurement configuration.",
    )
    attribution_config: AttributionMeasurementConfig | None = pydantic.Field(
        default=None,
        description="Optional input-embedding attribution measurement configuration.",
    )
    blankout_config: BlankoutMeasurementConfig | None = pydantic.Field(
        default=None,
        description="Optional matched-prompt token blank-out configuration.",
    )
    intervention_config: InterventionMeasurementConfig | None = pydantic.Field(
        default=None,
        description="Optional attention-branch beta-scaling intervention configuration.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @property
    def has_enabled_measurements(self) -> bool:
        """Return whether at least one empirical measurement task is configured."""
        return any(
            task is not None
            for task in (
                self.forward_config,
                self.attribution_config,
                self.blankout_config,
                self.intervention_config,
            )
        )

    @property
    def requires_wrapped_rope_attention(self) -> bool:
        """Return whether the configured tasks require wrapped RoPE attention layers."""
        return self.forward_config is not None and self.forward_config.mode in (
            "rope_transport",
            "rope_kernel_only",
        )

    @property
    def requires_architecture_hooks(self) -> bool:
        """Return whether the configured tasks register architecture forward hooks."""
        return self.forward_config is not None or self.intervention_config is not None


class InterventionConfig(pydantic.BaseModel):
    """Configuration for attention-branch beta-scaling interventions."""

    num_prompts: pydantic.PositiveInt = pydantic.Field(
        default=1024,
        description="Number of prompts evaluated in the intervention study.",
    )
    betas: tuple[pydantic.PositiveFloat, ...] = pydantic.Field(
        default=(0.8, 1.0, 1.2),
        description="Sorted unique attention-branch scaling factors including 1.0.",
    )
    bootstrap_samples: pydantic.PositiveInt = pydantic.Field(
        default=1000,
        description="Number of paired prompt-bootstrap resamples for confidence intervals.",
    )
    tail_fraction: float = pydantic.Field(
        default=0.1,
        gt=0.0,
        le=0.5,
        description="Fraction of sequence positions defining prefix and recency endpoints.",
    )
    seed: int = pydantic.Field(
        default=42,
        description="Random seed controlling paired bootstrap resampling.",
    )
    sweep: bool = pydantic.Field(
        default=False,
        description="Whether to compute multi-beta sweep trend metrics and write beta_sweep_results_metrics.json.",
    )
    logging_config: LoggingConfig = pydantic.Field(
        default_factory=LoggingConfig,
        description="Structured console and file logging configuration.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="after")
    def validate_betas(self) -> "InterventionConfig":
        """Ensure betas are sorted ascending, unique, and include 1.0."""
        _validate_beta_tuple(self.betas)
        return self
