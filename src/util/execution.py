"""Shared determinism, signal handling, cached prompt streaming, and provenance helpers."""

from collections.abc import Iterator
import gc
import importlib.metadata
from pathlib import Path
import shutil
import signal
import subprocess
from types import FrameType, TracebackType
from typing import TYPE_CHECKING, Any, Self

import einops
import structlog
from torch import Tensor
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizer, enable_full_determinism

from src.dataset_wrapper import close_dataloader_iterator, load_wrapped_dataset
from src.util.checkpoint import atomic_torch_save, load_validated_checkpoint

if TYPE_CHECKING:
    from src.util.configs import EvalConfig

logger = structlog.get_logger()

SignalHandler = Any


def configure_determinism(seed: int) -> None:
    """Enable deterministic PyTorch and Transformers execution for the given seed."""
    enable_full_determinism(seed, warn_only=True)


def git_commit() -> str | None:
    """Return the current git HEAD commit hash, or `None` if unavailable."""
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
    """Return installed versions of core numerical and ML dependencies."""
    packages = ("torch", "transformers", "numpy", "datasets")
    versions: dict[str, str] = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unknown"
    return versions


class GracefulStopContext:
    """Track `SIGINT` and `SIGTERM` requests while restoring previous handlers on exit."""

    def __init__(self) -> None:
        """Initialize the stop flag and handler storage."""
        self._stop_requested = False
        self._previous_sigint: SignalHandler = None
        self._previous_sigterm: SignalHandler = None
        self._active = False

    @property
    def stop_requested(self) -> bool:
        """Return whether a termination signal has been received."""
        return self._stop_requested

    def _handle_signal(self, _signum: int, _frame: FrameType | None) -> None:
        if not self._stop_requested:
            logger.info("Stop requested; checkpointing after the current step.")
        self._stop_requested = True

    def __enter__(self) -> Self:
        """Install graceful stop handlers for `SIGINT` and `SIGTERM`."""
        self._stop_requested = False
        self._previous_sigint = signal.getsignal(signal.SIGINT)
        self._previous_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)
        self._active = True
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """Restore the previous `SIGINT` and `SIGTERM` handlers."""
        if self._active:
            signal.signal(signal.SIGINT, self._previous_sigint)
            signal.signal(signal.SIGTERM, self._previous_sigterm)
            self._active = False


class CachedPromptStream:
    """Lazily stream and cache tokenized CPU batches across measurement tasks."""

    def __init__(
        self,
        *,
        eval_config: "EvalConfig",
        tokenizer: PreTrainedTokenizer,
        cache_path: Path,
        skip_batches: int,
    ) -> None:
        """Configure a validated tokenized-batch cache backed by a streaming dataloader."""
        if skip_batches < 0:
            raise ValueError(f"skip_batches must be nonnegative, got {skip_batches}.")
        self._eval_config = eval_config
        self._tokenizer = tokenizer
        self._cache_path = cache_path
        self._skip_batches = skip_batches
        self._signature: dict[str, Any] = {
            "model_id": eval_config.hf_model_config.model_id,
            "dataset": eval_config.dataset_config.model_dump(mode="json"),
            "sequence_length": eval_config.sequence_length,
            "batch_size": eval_config.batch_size,
            "skip_batches": skip_batches,
        }
        saved = load_validated_checkpoint(cache_path, signature=self._signature)
        self._cached_batches: list[dict[str, Tensor]] = (
            list(saved["batches"]) if saved is not None else []
        )
        self._dirty = False
        self._dataloader: DataLoader[dict[str, Tensor]] | None = None
        self._iterator: Iterator[dict[str, Tensor]] | None = None
        self._exhausted = False

    @property
    def cached_batch_count(self) -> int:
        """Return the number of tokenized batches currently cached."""
        return len(self._cached_batches)

    def _ensure_iterator(self) -> Iterator[dict[str, Tensor]] | None:
        if self._exhausted:
            return None
        if self._iterator is None:
            wrapped = load_wrapped_dataset(self._eval_config, self._tokenizer)
            # Single-process iteration avoids duplicating streaming dataset shards.
            dataloader: DataLoader[dict[str, Tensor]] = DataLoader(
                wrapped,
                batch_size=self._eval_config.batch_size,
                num_workers=0,
            )
            iterator = iter(dataloader)
            source_skip = self._skip_batches + len(self._cached_batches)
            for _ in range(source_skip):
                try:
                    next(iterator)
                except StopIteration:
                    close_dataloader_iterator(iterator)
                    self._exhausted = True
                    return None
            self._dataloader = dataloader
            self._iterator = iterator
        return self._iterator

    def get_batch(self, index: int) -> dict[str, Tensor] | None:
        """Return tokenized batch `index`, streaming and caching new batches on demand."""
        if index < 0:
            raise ValueError(f"Batch index must be nonnegative, got {index}.")
        while index >= len(self._cached_batches):
            iterator = self._ensure_iterator()
            if iterator is None:
                return None
            try:
                raw_batch = next(iterator)
            except StopIteration:
                self._exhausted = True
                self.close()
                return None
            cpu_batch = {key: value.detach().cpu() for key, value in raw_batch.items()}
            self._cached_batches.append(cpu_batch)
            self._dirty = True
        return self._cached_batches[index]

    def iter_batches(
        self,
        *,
        start_batch: int,
        total_batches: int,
    ) -> Iterator[tuple[int, dict[str, Tensor]]]:
        """Yield `(batch_index, batch)` pairs across `[start_batch, total_batches)`."""
        for batch_index in range(start_batch, total_batches):
            batch = self.get_batch(batch_index)
            if batch is None:
                break
            yield batch_index, batch

    def iter_prompts(
        self,
        *,
        start_prompt: int,
        total_prompts: int,
    ) -> Iterator[tuple[int, dict[str, Tensor]]]:
        """Yield single-prompt `(prompt_index, batch)` pairs with batch dimension 1."""
        prompt_index = 0
        batch_index = 0
        while prompt_index < total_prompts:
            batch = self.get_batch(batch_index)
            if batch is None:
                break
            batch_size = int(batch["input_ids"].shape[0])
            for offset in range(batch_size):
                if prompt_index >= total_prompts:
                    return
                if prompt_index >= start_prompt:
                    single = {
                        key: einops.rearrange(value[offset], "... -> 1 ...")
                        for key, value in batch.items()
                    }
                    yield prompt_index, single
                prompt_index += 1
            batch_index += 1

    def flush_cache(self) -> None:
        """Persist newly cached batches atomically when dirty."""
        if not self._dirty:
            return
        atomic_torch_save(
            {
                "signature": self._signature,
                "batches": self._cached_batches,
            },
            self._cache_path,
        )
        self._dirty = False

    def close(self) -> None:
        """Close the active dataloader iterator idempotently."""
        if self._iterator is not None:
            close_dataloader_iterator(self._iterator)
            self._iterator = None
            self._dataloader = None
            gc.collect()

    def __enter__(self) -> Self:
        """Return this prompt stream for scoped cleanup."""
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """Close the active dataloader iterator when exiting the context."""
        self.close()
