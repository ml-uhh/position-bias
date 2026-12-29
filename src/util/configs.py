"""Configuration models for paper experiments."""

from pathlib import Path
from typing import Literal

import pydantic

from src.dataset import DatasetConfig, FineWebEduConfig

DEFAULT_INTERVENTION_CONFIG_PATH = Path("config/intervention.yaml")

ForwardMode = Literal["branch_only", "rope_transport", "rope_kernel_only"]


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

    model_id: str
    cache_dir: Path | None = None
    max_memory: dict[int | str, str] | None = None
    device_map: dict[int | str, int | str] | str | None = None

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class WandBConfig(pydantic.BaseModel):
    """Optional experiment logging configuration."""

    project: str = "position-bias"
    entity: str | None = None
    dir: Path | None = None
    id: str | None = None
    name: str | None = None
    notes: str | None = None
    tags: list[str] | None = None
    group: str | None = None
    job_type: str | None = None
    save_code: bool | None = None

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class ForwardMeasurementConfig(pydantic.BaseModel):
    """Configuration for forward branch geometry and optional RoPE transport capture."""

    mode: ForwardMode
    num_batches: pydantic.PositiveInt | None = None
    skip_batches: pydantic.NonNegativeInt = 0
    query_chunk_size: pydantic.PositiveInt = 16

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class AttributionMeasurementConfig(pydantic.BaseModel):
    """Configuration for input-embedding probability-gradient attribution."""

    num_batches: pydantic.PositiveInt | None = None

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class BlankoutMeasurementConfig(pydantic.BaseModel):
    """Configuration for matched-prompt token blank-out validation."""

    num_samples: pydantic.PositiveInt = 100
    position_batch_size: pydantic.PositiveInt = 8
    rollout_profiles: Path | None = None

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class InterventionMeasurementConfig(pydantic.BaseModel):
    """Configuration for GPU attention-branch beta-scaling interventions."""

    num_prompts: pydantic.PositiveInt = 1024
    betas: tuple[pydantic.PositiveFloat, ...] = (0.8, 1.0, 1.2)

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="after")
    def validate_betas(self) -> "InterventionMeasurementConfig":
        """Ensure betas are sorted ascending, unique, and include 1.0."""
        _validate_beta_tuple(self.betas)
        return self


class EvalConfig(pydantic.BaseModel):
    """Configuration for model measurements."""

    batch_size: pydantic.PositiveInt = 1
    num_batches: pydantic.PositiveInt
    num_workers: pydantic.NonNegativeInt = 0
    sequence_length: pydantic.PositiveInt = 256
    save_path: Path = Path("./results")
    disable_causal_mask: bool = False
    hf_model_config: HFModelConfig
    dataset_config: DatasetConfig = pydantic.Field(
        default_factory=lambda: FineWebEduConfig(dataset_name="fineweb-edu")
    )
    wandb_config: WandBConfig = pydantic.Field(default_factory=WandBConfig)
    run_name: str | None = None
    forward_config: ForwardMeasurementConfig | None = None
    attribution_config: AttributionMeasurementConfig | None = None
    blankout_config: BlankoutMeasurementConfig | None = None
    intervention_config: InterventionMeasurementConfig | None = None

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

    num_prompts: pydantic.PositiveInt = 1024
    betas: tuple[pydantic.PositiveFloat, ...] = (0.8, 1.0, 1.2)
    bootstrap_samples: pydantic.PositiveInt = 1000
    tail_fraction: float = pydantic.Field(default=0.1, gt=0.0, le=0.5)
    seed: int = 42

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="after")
    def validate_betas(self) -> "InterventionConfig":
        """Ensure betas are sorted ascending, unique, and include 1.0."""
        _validate_beta_tuple(self.betas)
        return self
