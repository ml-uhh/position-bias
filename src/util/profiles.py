"""Helpers for loading and normalizing 1D token influence profiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def normalize_profile(values: np.ndarray) -> np.ndarray:
    """Validate and normalize a non-negative 1D influence profile."""
    profile = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(profile)) or np.any(profile < 0):
        raise ValueError("Profile must be finite and non-negative")
    total = profile.sum()
    if total <= 0:
        raise ValueError("Profile must have positive mass")
    return profile / total


def load_measured_profile(path: Path, layer: int) -> np.ndarray:
    """Load a measured profile from `.npy` or `.pt` and normalize it."""
    if path.suffix == ".npy":
        values = np.load(path)
    else:
        loaded = torch.load(path, map_location="cpu")
        values = loaded.detach().float().numpy()
    if values.ndim == 2:
        values = values[layer]
    if values.ndim != 1:
        raise ValueError(f"Expected 1D or layer-by-position profile, got {values.shape}")
    return normalize_profile(values)
