"""Dataset wrapper for sequence filtering and dataloader setup helpers."""

from collections.abc import Iterator
import itertools
from typing import TYPE_CHECKING, Any

import datasets
from einops import rearrange
import torch
from torch.utils.data import DataLoader, IterableDataset
from transformers import PreTrainedTokenizer

from src.util.logging import LoggerWrapper

if TYPE_CHECKING:
    from src.util.configs import EvalConfig

class DatasetWrapper(IterableDataset):  # type: ignore[misc]
    """Iterable dataset wrapper applying a character-length prefilter and exact token-length truncation."""

    def __init__(
        self,
        dataset: Any,  # noqa: ANN401
        tokenizer: Any,  # noqa: ANN401
        seq_length: int,
    ) -> None:
        """
        Initialize the dataset wrapper and prefilter records with ``len(x["text"]) >= seq_length``.

        During iteration, retained records are tokenized with ``padding=False``, ``truncation=True``, and ``max_length=seq_length``, yielding sequences whose tokenized length equals ``seq_length``.

        Args:
            dataset: Source Hugging Face map or iterable dataset containing a ``"text"`` column.
            tokenizer: Tokenizer producing PyTorch input tensors.
            seq_length: Target sequence length in tokens (also used as the minimum character count prefilter).

        """
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.seq_length = seq_length

        self.dataset = self.dataset.filter(lambda x: len(x["text"]) >= self.seq_length)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        """
        Iterate over the dataset, yielding only valid-length sequences.

        Yields:
            Dictionary containing tokenized inputs (e.g., input_ids, attention_mask) as tensors.

        """
        if isinstance(self.dataset, (IterableDataset, datasets.IterableDataset)):
            iterator = iter(self.dataset)
        else:
            iterator = (self.dataset[i] for i in range(len(self.dataset)))

        try:
            while True:
                try:
                    sample = next(iterator)
                    text = sample["text"]
                    tokenized = self.tokenizer(
                        text,
                        padding=False,
                        truncation=True,
                        max_length=self.seq_length,
                        return_tensors="pt",
                    )
                    if tokenized["input_ids"].shape[-1] == self.seq_length:
                        yield {k: rearrange(v, "1 ... -> ...") for k, v in tokenized.items()}

                except StopIteration:
                    break
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()


def load_wrapped_dataset(
    eval_config: "EvalConfig",
    tokenizer: PreTrainedTokenizer,
) -> DatasetWrapper:
    """Load the configured Hugging Face dataset and wrap it with length filtering."""
    dataset_config = eval_config.dataset_config
    dataset = datasets.load_dataset(
        dataset_config.repo_id,
        name=dataset_config.sample,
        revision=dataset_config.revision,
        split=dataset_config.split,
        streaming=dataset_config.streaming,
    )
    return DatasetWrapper(
        dataset,
        tokenizer,
        seq_length=eval_config.sequence_length,
    )


def setup_dataloader(
    eval_config: "EvalConfig",
    tokenizer: PreTrainedTokenizer,
) -> DataLoader:
    """Create a wrapped dataset and DataLoader for evaluation."""
    LoggerWrapper.info("Creating DataLoader")
    wrapped_dataset = load_wrapped_dataset(eval_config, tokenizer)
    return DataLoader(
        wrapped_dataset,
        batch_size=eval_config.batch_size,
        num_workers=eval_config.num_workers,
    )


def load_prompts(
    eval_config: "EvalConfig",
    tokenizer: PreTrainedTokenizer,
    num_prompts: int,
) -> list[dict[str, torch.Tensor]]:
    """Load the first length-filtered prompts from the configured streaming dataset."""
    wrapped = load_wrapped_dataset(eval_config, tokenizer)
    return list(itertools.islice(iter(wrapped), num_prompts))


def close_dataloader_iterator(iterator: object) -> None:
    """Close an interrupted DataLoader iterator and its streaming source."""
    if iterator is None:
        return
    fetcher = getattr(iterator, "_dataset_fetcher", None)
    dataset_iterator = getattr(fetcher, "dataset_iter", None)
    close = getattr(dataset_iterator, "close", None)
    if callable(close):
        close()

    shutdown_workers = getattr(iterator, "_shutdown_workers", None)
    if callable(shutdown_workers):
        shutdown_workers()
