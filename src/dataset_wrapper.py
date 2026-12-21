"""Dataset wrapper for sequence filtering and dataloader setup helpers."""

from __future__ import annotations

from collections.abc import Iterator
import itertools
from typing import TYPE_CHECKING

import datasets
from einops import rearrange
import structlog
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset
from transformers import PreTrainedTokenizer

if TYPE_CHECKING:
    from src.util.configs import EvalConfig

logger = structlog.get_logger()


class DatasetWrapper(IterableDataset):  # type: ignore[misc]
    """Dataset wrapper that filters sequences by token length."""

    def __init__(
        self,
        dataset: Dataset | IterableDataset,
        tokenizer: PreTrainedTokenizer,
        seq_length: int,
    ) -> None:
        """
        Initialize the dataset wrapper.

        Store the dataset, tokenizer and sequence length and prefilter the dataset so that only entries with sufficient text length are retained.

        Args:
            dataset: The source iterable dataset.
            tokenizer: Tokenizer to use for length checking.
            seq_length: Required sequence length (tokens).

        """
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.seq_length = seq_length

        self.dataset = self.dataset.filter(lambda x: len(x["text"]) >= self.seq_length)  # pyright: ignore[reportAttributeAccessIssue]

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        """
        Iterate over the dataset, yielding only valid-length sequences.

        Yields:
            Dictionary containing tokenized inputs (e.g., input_ids, attention_mask) as tensors.

        """
        if isinstance(self.dataset, IterableDataset):
            iterator = iter(self.dataset)
        else:
            iterator = (self.dataset[i] for i in range(len(self.dataset)))  # pyright: ignore[reportArgumentType]

        try:
            while True:
                try:
                    sample = next(iterator)
                    text = sample["text"]
                    tokenized = self.tokenizer(  # pyright: ignore[reportCallIssue]
                        text,
                        padding=False,
                        truncation=True,
                        max_length=self.seq_length,
                        return_tensors="pt",
                    )
                    if tokenized["input_ids"].shape[-1] == self.seq_length:  # pyright: ignore[reportAttributeAccessIssue]
                        yield {
                            k: rearrange(v, "1 ... -> ...") for k, v in tokenized.items()
                        }

                except StopIteration:
                    break
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()


def load_wrapped_dataset(
    eval_config: EvalConfig,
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
        dataset,  # pyright: ignore[reportArgumentType]
        tokenizer,
        seq_length=eval_config.sequence_length,
    )


def setup_dataloader(
    eval_config: EvalConfig,
    tokenizer: PreTrainedTokenizer,
) -> DataLoader:
    """Create a wrapped dataset and DataLoader for evaluation."""
    logger.info("Creating DataLoader")
    wrapped_dataset = load_wrapped_dataset(eval_config, tokenizer)
    return DataLoader(
        wrapped_dataset,  # pyright: ignore[reportArgumentType]
        batch_size=eval_config.batch_size,
        num_workers=eval_config.num_workers,
    )


def load_prompts(
    eval_config: EvalConfig,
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
