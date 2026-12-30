"""Canonical provenance metadata schema and persistence helpers for empirical stages."""

import importlib.metadata
from pathlib import Path
import shutil
import subprocess
from typing import Any, Literal

import pydantic

from src.util.checkpoint import atomic_write_json

ProvenanceStage = Literal[
    "forward",
    "attribution",
    "blankout",
    "intervention",
    "intervention_beta",
]


class ProvenanceMetadata(pydantic.BaseModel):
    """Canonical provenance record persisted as `run_meta.json` by empirical stages."""

    stage: ProvenanceStage = pydantic.Field(
        description="Empirical measurement stage identifier.",
    )
    completed: bool = pydantic.Field(
        description="Whether this stage completed all requested samples or batches.",
    )
    model_id: str = pydantic.Field(
        description="Hugging Face model identifier recorded for the run.",
    )
    model_revision: str | None = pydantic.Field(
        description="Commit hash exposed by the loaded model configuration when available.",
    )
    dataset: dict[str, Any] = pydantic.Field(
        description="Serialized dataset configuration dictionary.",
    )
    sequence_length: pydantic.PositiveInt = pydantic.Field(
        description="Sequence length in tokens.",
    )
    seed: int = pydantic.Field(
        description="Random seed passed to deterministic execution setup.",
    )
    sample_count: pydantic.NonNegativeInt = pydantic.Field(
        description="Number of completed samples or prompts represented by the saved outputs.",
    )
    runtime_seconds: pydantic.NonNegativeFloat = pydantic.Field(
        description="Elapsed wall-clock runtime in seconds.",
    )
    peak_gpu_memory_bytes: pydantic.NonNegativeInt = pydantic.Field(
        description="Peak allocated CUDA memory in bytes during the stage.",
    )
    git_commit: str | None = pydantic.Field(
        description="Repository HEAD commit hash when git is available.",
    )
    package_versions: dict[str, str] = pydantic.Field(
        description="Installed versions of core numerical and ML dependencies.",
    )
    details: dict[str, Any] = pydantic.Field(
        default_factory=dict,
        description="Stage-specific provenance attributes.",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


def git_commit() -> str | None:
    """
    Return the current git HEAD commit hash, or `None` if unavailable.

    Returns:
        Commit hash string when git succeeds, and `None` when unavailable.

    """
    git = shutil.which("git")
    if git is None:
        return None
    try:
        result = subprocess.run(  # noqa: S603
            [git, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[2],
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return result.stdout.strip()


def package_versions() -> dict[str, str]:
    """
    Return installed versions of core numerical and ML dependencies.

    Returns:
        Dictionary mapping package names to version strings.

    """
    packages = ("torch", "transformers", "numpy", "datasets")
    versions: dict[str, str] = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unknown"
    return versions


def write_provenance_metadata(path: Path, *, metadata: ProvenanceMetadata) -> None:
    """
    Persist validated provenance metadata atomically as JSON.

    Args:
        path: Destination `run_meta.json` file path.
        metadata: Validated provenance metadata model to serialize.

    """
    atomic_write_json(metadata.model_dump(mode="json"), path)


def read_provenance_metadata(path: Path) -> ProvenanceMetadata:
    """
    Load and validate a `run_meta.json` provenance record.

    Args:
        path: Path to a serialized `run_meta.json` file.

    Returns:
        Validated `ProvenanceMetadata` instance.

    """
    return ProvenanceMetadata.model_validate_json(path.read_text(encoding="utf-8"))


def stage_provenance_is_complete(output_dir: Path, *, stage: ProvenanceStage) -> bool:
    """
    Return whether `output_dir/run_meta.json` marks `stage` as completed.

    Args:
        output_dir: Stage output directory expected to hold `run_meta.json`.
        stage: Empirical stage identifier matched against the metadata record.

    Returns:
        True when `run_meta.json` exists for `stage` and records `completed=True`.

    """
    meta_path = output_dir / "run_meta.json"
    if not meta_path.exists():
        return False
    metadata = read_provenance_metadata(meta_path)
    return metadata.stage == stage and metadata.completed
