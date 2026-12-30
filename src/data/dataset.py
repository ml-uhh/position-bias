"""Dataset Configs."""

from abc import ABC
from typing import Annotated, Literal

import pydantic

FINEWEB_EDU_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
DCLM_BASELINE_REVISION = "a3b142c183aebe5af344955ae20836eb34dcf69b"
WIKIPEDIA_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"


def _validate_revision(value: str) -> str:
    if not value.strip():
        raise ValueError("revision must contain non-whitespace characters.")
    return value


DatasetRevision = Annotated[str, pydantic.AfterValidator(_validate_revision)]


class BaseDatasetConfig(pydantic.BaseModel, ABC):
    """Abstract base class for dataset configurations."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class FineWebEduConfig(BaseDatasetConfig):
    """Configuration for downloading the FineWeb-Edu dataset."""

    dataset_name: Literal["fineweb-edu"] = pydantic.Field(
        description="Name identifier for the FineWeb-Edu dataset.",
    )
    sample: Literal["sample-10BT", "sample-100BT", "sample-350BT"] = pydantic.Field(
        default="sample-10BT",
        description="Dataset sample to use (10BT, 100BT, or 350BT tokens).",
    )
    split: Literal["train"] = pydantic.Field(
        default="train",
        description="Dataset split to load.",
    )
    repo_id: str = pydantic.Field(
        default="HuggingFaceFW/fineweb-edu",
        description="HuggingFace repository identifier for FineWeb-Edu.",
    )
    revision: DatasetRevision = pydantic.Field(
        default=FINEWEB_EDU_REVISION,
        min_length=1,
        description="Pinned Hugging Face dataset git commit hash for FineWeb-Edu v1.4.0.",
    )
    streaming: bool = pydantic.Field(
        default=True,
        description="Whether to load the dataset in streaming mode.",
    )


class DCLMBaselineConfig(BaseDatasetConfig):
    """Configuration for downloading the DCLM Baseline dataset."""

    dataset_name: Literal["dclm-baseline"] = pydantic.Field(
        description="Name identifier for the DCLM Baseline dataset.",
    )
    sample: None = pydantic.Field(
        default=None,
        description="Dataset subset name; fixed to None for DCLM-Baseline.",
    )
    split: Literal["train"] = pydantic.Field(
        default="train",
        description="Dataset split to load.",
    )
    repo_id: str = pydantic.Field(
        default="mlfoundations/dclm-baseline-1.0",
        description="HuggingFace repository identifier for DCLM Baseline.",
    )
    revision: DatasetRevision = pydantic.Field(
        default=DCLM_BASELINE_REVISION,
        min_length=1,
        description="Pinned Hugging Face dataset git commit hash for DCLM-Baseline 1.0.",
    )
    streaming: bool = pydantic.Field(
        default=True,
        description="Whether to load the dataset in streaming mode.",
    )


class WikipediaConfig(BaseDatasetConfig):
    """Configuration for downloading the Wikipedia dataset."""

    dataset_name: Literal["wikipedia"] = pydantic.Field(
        default="wikipedia",
        description="Name identifier for the Wikipedia dataset.",
    )
    sample: str = pydantic.Field(
        default="20231101.en",
        description="Dataset sample to use.",
    )
    split: Literal["train"] = pydantic.Field(
        default="train",
        description="Dataset split to load.",
    )
    repo_id: str = pydantic.Field(
        default="wikimedia/wikipedia",
        description="HuggingFace repository identifier for Wikipedia.",
    )
    revision: DatasetRevision = pydantic.Field(
        default=WIKIPEDIA_REVISION,
        min_length=1,
        description="Pinned Hugging Face dataset git commit hash for Wikipedia 20231101.en.",
    )
    streaming: bool = pydantic.Field(
        default=True,
        description="Whether to load the dataset in streaming mode.",
    )


DatasetConfig = Annotated[
    FineWebEduConfig | DCLMBaselineConfig | WikipediaConfig,
    pydantic.Field(discriminator="dataset_name"),
]
