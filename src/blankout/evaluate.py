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
    """Load the three manuscript rollouts from a paper rollout bundle."""
    if all(
        key in saved
        for key in (
            "profile_attention_only",
            "profile_fixed_half",
            "profile_three_norm_frobenius",
        )
    ):
        return {
            "attention_only": normalize_profile(saved["profile_attention_only"]),
            "fixed_half": normalize_profile(saved["profile_fixed_half"]),
            "adaptive": normalize_profile(saved["profile_three_norm_frobenius"]),
        }
    if all(key in saved for key in ("profile_0_0", "profile_0_1", "profile_0_2")):
        variant_set = str(saved["variant_set"]) if "variant_set" in saved else ""
        if variant_set == "paper":
            return {
                "attention_only": normalize_profile(saved["profile_0_2"]),
                "fixed_half": normalize_profile(saved["profile_0_1"]),
                "adaptive": normalize_profile(saved["profile_0_0"]),
            }
    if "no_residual_layer_varying" in saved and "layer_varying" in saved:
        profiles = {
            "attention_only": normalize_profile(saved["no_residual_layer_varying"]),
            "adaptive": normalize_profile(saved["layer_varying"]),
        }
        if "fixed_half" in saved:
            profiles["fixed_half"] = normalize_profile(saved["fixed_half"])
        return profiles
    raise ValueError("Rollout bundle does not contain the manuscript variants")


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
        allow_pickle=True,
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


def main(
    blankout_dir: Annotated[
        Path,
        typer.Option("--blankout-dir", help="Directory containing blankout_profiles.npz."),
    ],
    rollout_profiles: Annotated[
        Path,
        typer.Option(
            "--rollout-profiles",
            help="Rollout NPZ bundle (ALiBi or RoPE paper) for W1 comparison.",
        ),
    ],
) -> None:
    """Evaluate blank-out profiles against a saved rollout NPZ bundle on CPU."""
    rows = evaluate_blankout_directory(blankout_dir, rollout_profiles)
    for row in rows:
        logger.info("Blank-out evaluation metric", **row)


if __name__ == "__main__":
    typer.run(main)
