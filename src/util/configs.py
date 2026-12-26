"""Configuration models for paper experiments."""

from pathlib import Path

import pydantic

from src.dataset import DatasetConfig, FineWebEduConfig

DEFAULT_INTERVENTION_CONFIG_PATH = Path("config/intervention.yaml")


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

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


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
        if len(set(self.betas)) != len(self.betas):
            raise ValueError(f"betas must not contain duplicates, got {self.betas}")
        if list(self.betas) != sorted(self.betas):
            raise ValueError(f"betas must be sorted ascending, got {self.betas}")
        if 1.0 not in self.betas:
            raise ValueError(
                f"betas must include 1.0 (the fixed reference point), got {self.betas}"
            )
        return self
