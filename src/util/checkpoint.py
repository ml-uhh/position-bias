"""Atomic checkpoint and array persistence helpers."""

from collections.abc import Mapping, Sequence
import csv
import json
from pathlib import Path
from typing import Any

from jaxtyping import Shaped
import numpy as np
import torch

TableScalar = str | int | float


def atomic_torch_save(payload: Any, path: Path) -> None:  # noqa: ANN401
    """
    Write a PyTorch object atomically via a temporary sibling file.

    Args:
        payload: Object serialized by `torch.save`.
        path: Destination file path.

    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def atomic_write_json(payload: Any, path: Path) -> None:  # noqa: ANN401
    """
    Write JSON content atomically via a temporary sibling file.

    Args:
        payload: JSON-serializable object written to disk.
        path: Destination file path.

    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_write_npy(path: Path, array: Shaped[np.ndarray, "..."]) -> None:
    """
    Write a NumPy array atomically via a temporary sibling file.

    Args:
        path: Destination `.npy` file path.
        array: NumPy array saved with `allow_pickle=False`.

    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    temporary.replace(path)


def atomic_write_npz(
    path: Path,
    *,
    compressed: bool,
    arrays: Mapping[str, Shaped[np.ndarray, "..."]],
) -> None:
    """
    Write a NumPy archive atomically via a temporary sibling file.

    Args:
        path: Destination `.npz` file path.
        compressed: Whether to compress archive entries using `np.savez_compressed`.
        arrays: Mapping from archive entry names to NumPy arrays.

    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    save_fn = np.savez_compressed if compressed else np.savez
    with temporary.open("wb") as handle:
        save_fn(handle, allow_pickle=False, **arrays)
    temporary.replace(path)


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, TableScalar]]) -> None:
    """
    Write non-empty row dictionaries to CSV atomically via a temporary sibling file.

    Args:
        path: Destination CSV file path.
        rows: Non-empty sequence of row mappings sharing column keys.

    """
    if not rows:
        raise ValueError(f"CSV rows must be non-empty when writing {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_npz_arrays(path: Path) -> dict[str, Shaped[np.ndarray, "..."]]:
    """
    Load every array from an NPZ archive with `allow_pickle=False`.

    Args:
        path: Source `.npz` archive path.

    Returns:
        Dictionary mapping each archive key to its loaded NumPy array.

    """
    with np.load(path, allow_pickle=False) as loaded:
        return {key: np.asarray(loaded[key]) for key in loaded.files}


def load_validated_checkpoint(
    path: Path,
    *,
    signature: Mapping[str, Any],
) -> dict[str, Any] | None:
    """
    Load a tensor-only checkpoint and verify its run signature.

    Args:
        path: Checkpoint file path.
        signature: Expected run signature mapping compared against the stored signature.

    Returns:
        Loaded checkpoint dictionary when the file exists, or `None` when the file is absent.

    """
    if not path.exists():
        return None
    saved: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("signature") != dict(signature):
        raise ValueError(f"Checkpoint does not match this run: {path}")
    return saved
