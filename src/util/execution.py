"""Shared determinism, signal handling, cached prompt streaming, and provenance helpers."""

from collections.abc import Callable, Iterator
import gc
from pathlib import Path
import signal
from types import FrameType, TracebackType
from typing import TYPE_CHECKING, Any, Self

import einops
from jaxtyping import Int
import torch
from torch import Tensor, nn
from torch.autograd.graph import save_on_cpu
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizer, enable_full_determinism

from src.data.dataset_wrapper import close_dataloader_iterator, load_wrapped_dataset
from src.models.architecture import decoder_blocks
from src.util.accelerate import materialize_offloaded_module
from src.util.checkpoint import atomic_torch_save, load_validated_checkpoint
from src.util.logging import LoggerWrapper
from src.util.provenance import git_commit, package_versions

if TYPE_CHECKING:
    from src.util.configs import EvalConfig

__all__ = [
    "CachedPromptStream",
    "GracefulStopContext",
    "GradientMemoryScope",
    "configure_determinism",
    "extract_model_revision",
    "git_commit",
    "materialize_offloaded_module",
    "package_versions",
    "peak_gpu_memory_bytes",
    "reset_peak_gpu_memory",
]

SignalHandler = Callable[[int, FrameType | None], Any] | int | None


def configure_determinism(seed: int) -> None:
    """
    Enable deterministic PyTorch and Transformers execution for the given seed.

    Args:
        seed: Random seed passed to `enable_full_determinism`.

    """
    enable_full_determinism(seed, warn_only=True)


def extract_model_revision(
    model: "PreTrainedModel",
    *,
    fallback: str | None,
) -> str | None:
    """
    Resolve the loaded model commit hash from `model.config` with `fallback` as default.

    Args:
        model: Loaded Hugging Face causal language model.
        fallback: Fallback revision identifier used when `_commit_hash` is absent.

    Returns:
        Resolved commit hash string or `fallback`.

    """
    revision = getattr(model.config, "_commit_hash", None)
    if isinstance(revision, str) and revision:
        return revision
    return fallback


def reset_peak_gpu_memory() -> None:
    """Reset peak CUDA memory counters across all visible CUDA devices."""
    if torch.cuda.is_available():
        for device_idx in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(device_idx)


def peak_gpu_memory_bytes() -> int:
    """
    Return total peak allocated CUDA memory in bytes across visible devices, or `0` on CPU-only runs.

    Returns:
        Total peak CUDA memory allocation in bytes.

    """
    if not torch.cuda.is_available():
        return 0
    return sum(
        int(torch.cuda.max_memory_allocated(device_idx))
        for device_idx in range(torch.cuda.device_count())
    )


def _make_checkpointed_forward(
    original_forward: Callable[..., object],
) -> Callable[..., object]:
    return checkpoint(use_reentrant=False)(original_forward)


class GradientMemoryScope:
    """Apply non-reentrant gradient checkpointing and CPU activation offloading for a single gradient pass."""

    def __init__(self, *, model: nn.Module) -> None:
        """
        Store target model for scoped gradient checkpointing and CPU offloading.

        Args:
            model: Model whose decoder blocks receive non-reentrant checkpoint wrappers.

        """
        self._model = model
        self._saved_block_forwards: list[tuple[nn.Module, bool, object]] = []
        self._enabled_hf_checkpointing = False
        self._save_on_cpu_context: save_on_cpu | None = None
        self._active = False

    def open(self) -> Self:
        """
        Activate non-reentrant checkpointing wrappers and CPU offloading hooks idempotently.

        Returns:
            This `GradientMemoryScope` instance.

        """
        if self._active:
            return self
        self._active = True
        try:
            if isinstance(self._model, PreTrainedModel):
                for block in decoder_blocks(self._model):
                    had_instance_forward = "forward" in block.__dict__
                    previous_entry = block.__dict__.get("forward")
                    original_forward: Callable[..., object] = block.forward
                    self._saved_block_forwards.append(
                        (block, had_instance_forward, previous_entry),
                    )
                    block.forward = _make_checkpointed_forward(original_forward)
                if (
                    self._model.supports_gradient_checkpointing
                    and not self._model.is_gradient_checkpointing
                ):
                    self._model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False},
                    )
                    self._enabled_hf_checkpointing = True

            context = save_on_cpu(pin_memory=torch.cuda.is_available())
            context.__enter__()
            self._save_on_cpu_context = context
        except BaseException:
            self.close()
            raise
        return self

    def close(self) -> None:
        """Restore wrapped decoder-block forwards, checkpointing flags, and CPU offload hooks idempotently."""
        try:
            if self._save_on_cpu_context is not None:
                context = self._save_on_cpu_context
                self._save_on_cpu_context = None
                context.__exit__(None, None, None)
        finally:
            if self._enabled_hf_checkpointing and isinstance(
                self._model, PreTrainedModel
            ):
                self._model.gradient_checkpointing_disable()
                self._enabled_hf_checkpointing = False
            for block, had_instance_forward, previous_entry in reversed(
                self._saved_block_forwards
            ):
                if had_instance_forward:
                    block.__dict__["forward"] = previous_entry
                else:
                    block.__dict__.pop("forward", None)
            self._saved_block_forwards.clear()
            self._active = False

    def __enter__(self) -> Self:
        """
        Activate configured memory-saving controls for the duration of the context.

        Returns:
            This `GradientMemoryScope` instance.

        """
        return self.open()

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """
        Restore all model and autograd state modified by `__enter__`.

        Args:
            _exc_type: Exception class raised inside the context, if any.
            _exc_value: Exception instance raised inside the context, if any.
            _traceback: Traceback associated with the raised exception, if any.

        """
        self.close()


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
            LoggerWrapper.info("Stop requested; checkpointing after the current step.")
        self._stop_requested = True

    def __enter__(self) -> Self:
        """
        Install graceful stop handlers for `SIGINT` and `SIGTERM`.

        Returns:
            This `GracefulStopContext` instance.

        """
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
        """
        Restore the previous `SIGINT` and `SIGTERM` handlers.

        Args:
            _exc_type: Exception class raised inside the context, if any.
            _exc_value: Exception instance raised inside the context, if any.
            _traceback: Traceback associated with the raised exception, if any.

        """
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
        """
        Configure a validated tokenized-batch cache backed by a streaming dataloader.

        Args:
            eval_config: Evaluation configuration specifying dataset, batch size, and sequence length.
            tokenizer: Tokenizer used to encode streamed dataset records.
            cache_path: File path storing cached tokenized CPU batches.
            skip_batches: Number of initial dataset batches skipped before caching begins.

        """
        if skip_batches < 0:
            raise ValueError(f"skip_batches must be nonnegative, got {skip_batches}.")
        self._eval_config = eval_config
        self._tokenizer = tokenizer
        self._cache_path = cache_path
        self._skip_batches = skip_batches
        self._signature: dict[str, Any] = {
            "model_id": eval_config.hf_model_config.model_id,
            "model_revision": eval_config.hf_model_config.revision,
            "dataset": eval_config.dataset_config.model_dump(mode="json"),
            "sequence_length": eval_config.sequence_length,
            "batch_size": eval_config.batch_size,
            "skip_batches": skip_batches,
        }
        saved = load_validated_checkpoint(cache_path, signature=self._signature)
        self._cached_batches: list[dict[str, Int[Tensor, "batch sequence_length"]]] = (
            list(saved["batches"]) if saved is not None else []
        )
        self._dirty = False
        self._dataloader: (
            DataLoader[dict[str, Int[Tensor, "batch sequence_length"]]] | None
        ) = None
        self._iterator: (
            Iterator[dict[str, Int[Tensor, "batch sequence_length"]]] | None
        ) = None
        self._exhausted = False

    @property
    def cached_batch_count(self) -> int:
        """Return the number of tokenized batches currently cached."""
        return len(self._cached_batches)

    def _ensure_iterator(
        self,
    ) -> Iterator[dict[str, Int[Tensor, "batch sequence_length"]]] | None:
        if self._exhausted:
            return None
        if self._iterator is None:
            wrapped = load_wrapped_dataset(self._eval_config, tokenizer=self._tokenizer)
            # Single-process iteration avoids duplicating streaming dataset shards.
            dataloader: DataLoader[dict[str, Int[Tensor, "batch sequence_length"]]] = (
                DataLoader(
                    wrapped,
                    batch_size=self._eval_config.batch_size,
                    num_workers=0,
                )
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

    def get_batch(
        self, index: int
    ) -> dict[str, Int[Tensor, "batch sequence_length"]] | None:
        """
        Return tokenized batch `index`, streaming and caching new batches on demand.

        Args:
            index: Zero-based batch index to retrieve.

        Returns:
            Tokenized CPU batch dictionary when available, and `None` once the dataset ends.

        """
        if index < 0:
            raise ValueError(f"Batch index must be nonnegative, got {index}.")
        while index >= len(self._cached_batches):
            iterator = self._ensure_iterator()
            if iterator is None:
                return None
            try:
                raw_batch: dict[str, Int[Tensor, "batch sequence_length"]] = next(
                    iterator
                )
            except StopIteration:
                self._exhausted = True
                self.close()
                return None
            cpu_batch: dict[str, Int[Tensor, "batch sequence_length"]] = {
                key: value.detach().cpu() for key, value in raw_batch.items()
            }
            self._cached_batches.append(cpu_batch)
            self._dirty = True
        return self._cached_batches[index]

    def iter_batches(
        self,
        *,
        start_batch: int,
        total_batches: int,
    ) -> Iterator[tuple[int, dict[str, Int[Tensor, "batch sequence_length"]]]]:
        """
        Yield `(batch_index, batch)` pairs across `[start_batch, total_batches)`.

        Args:
            start_batch: First batch index to yield.
            total_batches: Exclusive upper bound on batch indices to yield.

        Yields:
            Tuples pairing the batch index with its tokenized CPU batch dictionary.

        """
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
    ) -> Iterator[tuple[int, dict[str, Int[Tensor, "1 sequence_length"]]]]:
        """
        Yield single-prompt `(prompt_index, batch)` pairs with batch dimension 1.

        Args:
            start_prompt: First prompt index to yield.
            total_prompts: Exclusive upper bound on prompt indices to yield.

        Yields:
            Tuples pairing the prompt index with a batch-size-1 tokenized CPU dictionary.

        """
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
                    single: dict[str, Int[Tensor, "1 sequence_length"]] = {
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
        """
        Return this prompt stream for scoped cleanup.

        Returns:
            This `CachedPromptStream` instance.

        """
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """
        Close the active dataloader iterator when exiting the context.

        Args:
            _exc_type: Exception class raised inside the context, if any.
            _exc_value: Exception instance raised inside the context, if any.
            _traceback: Traceback associated with the raised exception, if any.

        """
        self.close()
