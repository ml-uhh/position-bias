"""Pure-CPU blank-out versus rollout Wasserstein evaluation."""

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

from jaxtyping import Float, Int, Shaped
import numpy as np
import typer

from src.metrics.metrics import normalized_wasserstein_1
from src.util.checkpoint import atomic_write_csv, atomic_write_npz
from src.util.logging import LoggerWrapper, LoggingConfig
from src.util.profiles import normalize_profile
from src.util.provenance import read_provenance_metadata, write_provenance_metadata


def paper_rollout_profiles(
    saved: Mapping[str, Shaped[np.ndarray, "..."]],
) -> dict[str, Float[np.ndarray, " sequence_length"]]:
    """
    Load the three rollout variants from a `rollout_results.npz` bundle.

    Args:
        saved: Mapping of archive keys to saved rollout arrays.

    Returns:
        Dictionary mapping each variant name to its normalized profile vector.

    """
    required = ("profile_attention_only", "profile_fixed_half", "profile_norm_shapley")
    if not all(key in saved for key in required):
        raise ValueError("Rollout bundle does not contain the manuscript variants.")
    return {
        "attention_only": normalize_profile(saved["profile_attention_only"]),
        "fixed_half": normalize_profile(saved["profile_fixed_half"]),
        "norm_shapley": normalize_profile(saved["profile_norm_shapley"]),
    }


def evaluate_blankout_directory(
    blankout_dir: Path,
    *,
    rollout_profiles: Path,
) -> list[dict[str, str | float]]:
    """
    Compare saved raw blank-out and gradient scores against a rollout NPZ bundle on CPU.

    Args:
        blankout_dir: Directory containing `blankout_profiles.npz` and optional provenance metadata.
        rollout_profiles: Path to the rollout NPZ bundle used for Wasserstein comparison.

    Returns:
        Summary rows reporting Wasserstein distances for blank-out, gradient, and rollout profiles.

    """
    result_path = blankout_dir / "blankout_profiles.npz"
    with np.load(result_path, allow_pickle=False) as saved_blankout:
        braw: Float[np.ndarray, "samples sequence_length"] = np.asarray(
            saved_blankout["blankout_raw"], dtype=np.float64
        )
        graw: Float[np.ndarray, "samples sequence_length"] = np.asarray(
            saved_blankout["probability_gradient_raw"], dtype=np.float64
        )
        input_ids: Int[np.ndarray, "samples sequence_length"] = np.asarray(
            saved_blankout["input_ids"]
        )
        target_ids: Int[np.ndarray, " samples"] = np.asarray(
            saved_blankout["target_ids"]
        )

    b: Float[np.ndarray, " sequence_length"] = normalize_profile(braw.mean(0))
    g: Float[np.ndarray, " sequence_length"] = normalize_profile(graw.mean(0))
    profiles: dict[str, Float[np.ndarray, " sequence_length"]] = {
        "blankout": b,
        "matched_probability_gradient": g,
    }
    with np.load(rollout_profiles, allow_pickle=False) as saved_rollout:
        rollout_map = paper_rollout_profiles(saved_rollout)
        for key, profile in rollout_map.items():
            if profile.shape != (b.size,):
                raise ValueError(f"Wrong sequence length in saved rollout: {key}.")
        profiles.update(rollout_map)

    rows: list[dict[str, str | float]] = [
        {
            "profile": name,
            "w1_to_blankout": normalized_wasserstein_1(b, profile),
            "w1_to_matched_gradient": normalized_wasserstein_1(g, profile),
        }
        for name, profile in profiles.items()
    ]
    arrays: dict[str, Shaped[np.ndarray, ...]] = {
        "blankout_raw": braw,
        "probability_gradient_raw": graw,
        "input_ids": input_ids,
        "target_ids": target_ids,
        **profiles,
    }
    atomic_write_npz(result_path, compressed=True, arrays=arrays)
    atomic_write_csv(blankout_dir / "metrics.csv", rows)

    meta_path = blankout_dir / "run_meta.json"
    if meta_path.exists():
        metadata = read_provenance_metadata(meta_path)
        updated_details = {
            **metadata.details,
            "rollout_profiles": str(rollout_profiles),
        }
        write_provenance_metadata(
            meta_path,
            metadata=metadata.model_copy(update={"details": updated_details}),
        )

    return rows


def resolve_rollout_profiles(
    *,
    run_dir: Path | None,
    rollout_profiles: Path | None,
) -> Path:
    """
    Resolve the rollout NPZ bundle path from an explicit override or run directory.

    Args:
        run_dir: Run directory containing `rollout/rollout_results.npz`.
        rollout_profiles: Explicit override path to a rollout NPZ bundle.

    Returns:
        Resolved path to the rollout NPZ bundle.

    """
    if rollout_profiles is not None:
        return rollout_profiles
    if run_dir is None:
        raise ValueError("Provide run_dir or --rollout-profiles.")
    candidate = run_dir / "rollout" / "rollout_results.npz"
    if not candidate.exists():
        raise FileNotFoundError(f"Rollout profile bundle not found: {candidate}.")
    return candidate


def main(
    run_dir: Annotated[
        Path | None,
        typer.Argument(
            help="Run directory (<save_path>) containing blankout/ and rollout/.",
        ),
    ] = None,
    blankout_dir: Annotated[
        Path | None,
        typer.Option(
            "--blankout-dir",
            help="Override directory containing blankout_profiles.npz.",
        ),
    ] = None,
    rollout_profiles: Annotated[
        Path | None,
        typer.Option(
            "--rollout-profiles",
            help="Override rollout NPZ bundle for W1 comparison.",
        ),
    ] = None,
) -> None:
    """
    Evaluate blank-out profiles against a saved rollout NPZ bundle on CPU.

    Args:
        run_dir: Run directory containing `blankout/` and `rollout/` subdirectories.
        blankout_dir: Override directory containing `blankout_profiles.npz`.
        rollout_profiles: Override path to the rollout NPZ bundle for Wasserstein comparison.

    """
    LoggerWrapper.initialize(LoggingConfig(), is_main_process=True)
    resolved_blankout_dir = (
        blankout_dir
        if blankout_dir is not None
        else (run_dir / "blankout" if run_dir is not None else None)
    )
    if resolved_blankout_dir is None:
        raise ValueError("Provide run_dir or --blankout-dir.")
    resolved_rollout_profiles = resolve_rollout_profiles(
        run_dir=run_dir,
        rollout_profiles=rollout_profiles,
    )
    rows = evaluate_blankout_directory(
        resolved_blankout_dir,
        rollout_profiles=resolved_rollout_profiles,
    )
    for row in rows:
        LoggerWrapper.info("Blank-out evaluation metric", **row)


if __name__ == "__main__":
    typer.run(main)
