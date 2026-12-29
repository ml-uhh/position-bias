"""Helpers for loading and normalizing 1D token influence profiles."""

from pathlib import Path
from typing import Any

from jaxtyping import Float
import numpy as np
from numpy.typing import NDArray


def normalize_profile(values: NDArray[Any]) -> Float[NDArray, " seq_len"]:
    """Validate and normalize a non-negative 1D influence profile."""
    profile = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(profile)) or np.any(profile < 0):
        raise ValueError("Profile must be finite and non-negative.")
    total = float(profile.sum())
    if total <= 0:
        raise ValueError("Profile must have positive mass.")
    return np.asarray(profile / total, dtype=np.float64)


def load_measured_profile(path: Path, layer: int) -> Float[NDArray, " seq_len"]:
    """Load a measured profile from `.npy` with `allow_pickle=False` and normalize it."""
    if path.suffix != ".npy":
        raise ValueError(f"Expected .npy measured profile, got {path}.")
    values = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if values.ndim == 2:
        values = values[layer]
    if values.ndim != 1:
        raise ValueError(f"Expected 1D or layer-by-position profile, got {values.shape}.")
    return normalize_profile(values)
