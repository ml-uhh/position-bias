"""Atomic checkpoint and array persistence helpers."""

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch


def atomic_torch_save(payload: Any, path: Path) -> None:  # noqa: ANN401
    """Write a PyTorch object atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def atomic_write_json(payload: Any, path: Path) -> None:  # noqa: ANN401
    """Write JSON content atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_write_npy(path: Path, array: NDArray[Any]) -> None:
    """Write a NumPy array atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    temporary.replace(path)


def atomic_write_npz(
    path: Path,
    *,
    compressed: bool,
    arrays: Mapping[str, NDArray[Any]],
) -> None:
    """Write a NumPy archive atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    save_fn = np.savez_compressed if compressed else np.savez
    with temporary.open("wb") as handle:
        save_fn(handle, allow_pickle=False, **arrays)
    temporary.replace(path)


def load_validated_checkpoint(
    path: Path,
    *,
    signature: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Load a tensor-only checkpoint and verify its run signature."""
    if not path.exists():
        return None
    saved: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("signature") != dict(signature):
        raise ValueError(f"Checkpoint does not match this run: {path}")
    return saved
