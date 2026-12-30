"""Helpers for loading and normalizing 1D token influence profiles."""

from pathlib import Path

import einops
from jaxtyping import Float, Shaped
import numpy as np


def normalize_profile(
    values: Shaped[np.ndarray, "..."],
) -> Float[np.ndarray, " sequence_length"]:
    """
    Validate and normalize a non-negative 1D influence profile.

    Args:
        values: Input array convertible to a finite nonnegative 1D profile with positive mass.

    Returns:
        Normalized float64 profile vector summing to 1.

    """
    profile: Float[np.ndarray, " sequence_length"] = einops.rearrange(
        np.asarray(values, dtype=np.float64),
        "... -> (...)",
    )
    if not np.all(np.isfinite(profile)) or np.any(profile < 0):
        raise ValueError("Profile must be finite and non-negative.")
    total = float(profile.sum())
    if total <= 0:
        raise ValueError("Profile must have positive mass.")
    return np.asarray(profile / total, dtype=np.float64)


def load_measured_profile(
    path: Path, *, layer: int
) -> Float[np.ndarray, " sequence_length"]:
    """
    Load a measured profile from `.npy` with `allow_pickle=False` and normalize it.

    Args:
        path: Path to a `.npy` file holding a 1D or layer-by-position profile.
        layer: Layer index selected when the loaded array is two-dimensional.

    Returns:
        Normalized float64 profile vector summing to 1.

    """
    if path.suffix != ".npy":
        raise ValueError(f"Expected .npy measured profile, got {path}.")
    values: Shaped[np.ndarray, ...] = np.asarray(
        np.load(path, allow_pickle=False), dtype=np.float64
    )
    if values.ndim == 2:
        values = values[layer]
    if values.ndim != 1:
        raise ValueError(
            f"Expected 1D or layer-by-position profile, got {values.shape}."
        )
    return normalize_profile(values)
