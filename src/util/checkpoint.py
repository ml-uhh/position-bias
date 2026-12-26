"""Atomic checkpoint persistence helpers."""

from pathlib import Path
from typing import Any

import torch


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Write a PyTorch checkpoint atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
