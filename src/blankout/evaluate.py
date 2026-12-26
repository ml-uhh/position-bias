"""Pure-CPU blank-out vs. rollout Wasserstein evaluation."""

from collections.abc import Mapping
import csv
import json
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from numpy.typing import NDArray
import structlog
import typer

from src.metrics.metrics import normalized_wasserstein_1
from src.util.profiles import normalize_profile

logger = structlog.get_logger()


def paper_rollout_profiles(
    saved: Mapping[str, Any],
) -> dict[str, NDArray[np.float64]]:
    """Load the three manuscript rollouts from a unified rollout_results.npz bundle."""
    required = ("profile_attention_only", "profile_fixed_half", "profile_norm_shapley")
    if not all(key in saved for key in required):
        raise ValueError("Rollout bundle does not contain the manuscript variants")
    return {
        "attention_only": normalize_profile(saved["profile_attention_only"]),
        "fixed_half": normalize_profile(saved["profile_fixed_half"]),
        "norm_shapley": normalize_profile(saved["profile_norm_shapley"]),
    }


def evaluate_blankout_directory(
    blankout_dir: Path,
    rollout_profiles: Path,
) -> list[dict[str, str | float]]:
    """Compare saved raw blank-out/gradient scores against a rollout NPZ bundle on CPU."""
    result_path = blankout_dir / "blankout_profiles.npz"
    with np.load(result_path) as saved_blankout:
        braw = np.asarray(saved_blankout["blankout_raw"], dtype=np.float64)
        graw = np.asarray(saved_blankout["probability_gradient_raw"], dtype=np.float64)
        input_ids = np.asarray(saved_blankout["input_ids"])
        target_ids = np.asarray(saved_blankout["target_ids"])

    b = normalize_profile(braw.mean(0))
    g = normalize_profile(graw.mean(0))
    profiles: dict[str, NDArray[np.float64]] = {
        "blankout": b,
        "matched_probability_gradient": g,
    }
    with np.load(rollout_profiles) as saved_rollout:
        rollout_map = paper_rollout_profiles(saved_rollout)
        for key, profile in rollout_map.items():
            if profile.shape != (b.size,):
                raise ValueError(f"Wrong sequence length in saved rollout: {key}")
        profiles.update(rollout_map)
        if "measured" in saved_rollout:
            archival = normalize_profile(saved_rollout["measured"])
            if archival.shape != (b.size,):
                raise ValueError("Wrong sequence length in saved rollout: measured")
            profiles["archival_gradient_reference"] = archival

    rows: list[dict[str, str | float]] = [
        {
            "profile": name,
            "w1_to_blankout": normalized_wasserstein_1(b, profile),
            "w1_to_matched_gradient": normalized_wasserstein_1(g, profile),
        }
        for name, profile in profiles.items()
    ]
    np.savez_compressed(
        result_path,
        allow_pickle=False,
        blankout_raw=braw,
        probability_gradient_raw=graw,
        input_ids=input_ids,
        target_ids=target_ids,
        **profiles,
    )
    with (blankout_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    manifest_path = blankout_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["rollout_profiles"] = str(rollout_profiles)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return rows


def resolve_rollout_profiles(run_dir: Path | None, rollout_profiles: Path | None) -> Path:
    """Resolve the rollout NPZ bundle path from an explicit override or run directory."""
    if rollout_profiles is not None:
        return rollout_profiles
    if run_dir is None:
        raise ValueError("Provide run_dir or --rollout-profiles")
    candidate = run_dir / "rollout" / "rollout_results.npz"
    if not candidate.exists():
        raise FileNotFoundError(f"Rollout profile bundle not found: {candidate}")
    return candidate


def main(
    run_dir: Annotated[
        Path | None,
        typer.Argument(
            help="Canonical run directory (<save_path>) containing blankout/ and rollout/.",
        ),
    ] = None,
    blankout_dir: Annotated[
        Path | None,
        typer.Option("--blankout-dir", help="Override directory containing blankout_profiles.npz."),
    ] = None,
    rollout_profiles: Annotated[
        Path | None,
        typer.Option(
            "--rollout-profiles",
            help="Override rollout NPZ bundle for W1 comparison.",
        ),
    ] = None,
) -> None:
    """Evaluate blank-out profiles against a saved rollout NPZ bundle on CPU."""
    resolved_blankout_dir = (
        blankout_dir
        if blankout_dir is not None
        else (run_dir / "blankout" if run_dir is not None else None)
    )
    if resolved_blankout_dir is None:
        raise ValueError("Provide run_dir or --blankout-dir")
    resolved_rollout_profiles = resolve_rollout_profiles(run_dir, rollout_profiles)
    rows = evaluate_blankout_directory(resolved_blankout_dir, resolved_rollout_profiles)
    for row in rows:
        logger.info("Blank-out evaluation metric", **row)


if __name__ == "__main__":
    typer.run(main)
