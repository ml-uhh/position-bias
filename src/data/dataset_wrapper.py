"""Dataset wrapper for sequence filtering and streaming iterator cleanup."""

from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Protocol, Self, override

import datasets
from einops import rearrange
from jaxtyping import Int
import torch
from torch.utils.data import IterableDataset
from transformers import PreTrainedTokenizerBase

if TYPE_CHECKING:
    from src.util.configs import EvalConfig


class FilterableTextDataset(Protocol):
    """Streaming text dataset supporting predicate filtering and iteration."""

    def filter(self, fn: Callable[[dict[str, str]], bool]) -> Self:
        """
        Return a dataset retaining records matched by `fn`.

        Args:
            fn: Predicate evaluated on each text record.

        Returns:
            Filtered dataset preserving the implementing type.

        """
        ...

    def __iter__(self) -> Iterator[dict[str, str]]:
        """
        Yield text records as string-keyed mappings.

        Returns:
            Iterator over text record dictionaries.

        """
        ...


class TextTokenizer(Protocol):
    """Callable tokenizer converting raw text into batch-1 PyTorch input tensors."""

    def __call__(
        self,
        text: str,
        *,
        padding: bool,
        truncation: bool,
        max_length: int,
        return_tensors: str,
    ) -> Mapping[str, torch.Tensor]:
        """
        Tokenize `text` into a mapping of PyTorch tensors.

        Args:
            text: Raw input text string.
            padding: Whether to pad tokenized sequences.
            truncation: Whether to truncate tokenized sequences to `max_length`.
            max_length: Maximum tokenized sequence length.
            return_tensors: Tensor library identifier passed to the tokenizer.

        Returns:
            Mapping from input field names to tokenized PyTorch tensors.

        """
        ...


TextDataset = datasets.Dataset | datasets.IterableDataset | FilterableTextDataset


class DatasetWrapper(IterableDataset[dict[str, Int[torch.Tensor, " sequence_length"]]]):
    """Iterable dataset wrapper applying a character-length prefilter and exact token-length truncation."""

    def __init__(
        self,
        *,
        dataset: TextDataset,
        tokenizer: PreTrainedTokenizerBase | TextTokenizer,
        seq_length: int,
    ) -> None:
        """
        Initialize the dataset wrapper and prefilter records with `len(x["text"]) >= seq_length`.

        During iteration, retained records are tokenized with `padding=False`, `truncation=True`, and `max_length=seq_length`, yielding sequences whose tokenized length equals `seq_length`.

        Args:
            dataset: Source Hugging Face map or iterable dataset containing a `"text"` column.
            tokenizer: Tokenizer producing PyTorch input tensors.
            seq_length: Target sequence length in tokens (also used as the minimum character count prefilter).

        """
        self.tokenizer: PreTrainedTokenizerBase | TextTokenizer = tokenizer
        self.seq_length = seq_length
        self.dataset: TextDataset
        if isinstance(dataset, (datasets.Dataset, datasets.IterableDataset)):
            self.dataset = dataset.filter(lambda x: len(x["text"]) >= self.seq_length)
        else:
            self.dataset = dataset.filter(lambda x: len(x["text"]) >= self.seq_length)

    @override
    def __iter__(self) -> Iterator[dict[str, Int[torch.Tensor, " sequence_length"]]]:
        """
        Iterate over the dataset, yielding only valid-length sequences.

        Yields:
            Dictionary containing tokenized inputs (e.g., input_ids, attention_mask) as tensors.

        """
        iterator: Iterator[Mapping[str, Any]]
        if isinstance(self.dataset, datasets.Dataset):
            iterator = (self.dataset[i] for i in range(len(self.dataset)))
        else:
            iterator = iter(self.dataset)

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
                    input_ids = tokenized["input_ids"]
                    assert isinstance(input_ids, torch.Tensor)
                    if input_ids.shape[-1] == self.seq_length:
                        squeezed: dict[str, Int[torch.Tensor, " sequence_length"]] = {}
                        for key, value in tokenized.items():
                            assert isinstance(value, torch.Tensor)
                            squeezed[key] = rearrange(value, "1 ... -> ...")
                        yield squeezed

                except StopIteration:
                    break
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()


def load_wrapped_dataset(
    eval_config: "EvalConfig",
    *,
    tokenizer: PreTrainedTokenizerBase | TextTokenizer,
) -> DatasetWrapper:
    """
    Load the configured Hugging Face dataset and wrap it with length filtering.

    Args:
        eval_config: Evaluation configuration specifying the dataset and sequence length.
        tokenizer: Tokenizer used to produce PyTorch input tensors.

    Returns:
        Iterable wrapper yielding exact-length tokenized samples.

    """
    dataset_config = eval_config.dataset_config
    dataset = datasets.load_dataset(
        dataset_config.repo_id,
        name=dataset_config.sample,
        revision=dataset_config.revision,
        split=dataset_config.split,
        streaming=dataset_config.streaming,
    )
    assert isinstance(dataset, (datasets.Dataset, datasets.IterableDataset))
    return DatasetWrapper(
        dataset=dataset,
        tokenizer=tokenizer,
        seq_length=eval_config.sequence_length,
    )


def close_dataloader_iterator(iterator: object) -> None:
    """
    Close an interrupted DataLoader iterator and its streaming source.

    Args:
        iterator: Active DataLoader iterator whose source stream and workers should be closed.

    """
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
