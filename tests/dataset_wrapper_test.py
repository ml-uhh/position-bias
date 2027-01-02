"""Tests for DatasetWrapper and dataset config schemas."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast, override

import datasets
import pydantic
import pytest
import torch
from torch.utils.data import IterableDataset

from src.data.dataset import DCLMBaselineConfig, FineWebEduConfig, WikipediaConfig
from src.data.dataset_wrapper import DatasetWrapper
from src.util.configs import EvalConfig, HFModelConfig
from src.util.pydantic import load_config, save_config


class _StubTokenizer:
    """Offline whitespace tokenizer returning PyTorch batch-1 tensors."""

    def __call__(
        self,
        text: str,
        *,
        padding: bool = False,
        truncation: bool = True,
        max_length: int,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        assert padding is False
        assert return_tensors == "pt"
        tokens = text.split()
        if truncation:
            tokens = tokens[:max_length]
        ids = torch.arange(1, len(tokens) + 1, dtype=torch.long).unsqueeze(0)
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}


def test_dataset_wrapper_filters_char_and_token_lengths_on_map_and_iterable_datasets() -> (
    None
):
    """Verify char prefilter, exact token-length filter, and tensor squeezing."""
    ds = datasets.Dataset.from_dict(
        {"text": ["tiny", "a     ", "w1 w2 w3 w4 w5 w6 w7 w8"]},
    )
    tokenizer = _StubTokenizer()

    for source in (ds, ds.to_iterable_dataset()):
        items = list(DatasetWrapper(dataset=source, tokenizer=tokenizer, seq_length=6))
        assert len(items) == 1
        assert items[0]["input_ids"].shape == (6,)
        assert items[0]["attention_mask"].shape == (6,)
        assert torch.equal(items[0]["input_ids"], torch.tensor([1, 2, 3, 4, 5, 6]))


def test_dataset_wrapper_character_prefilter_precedes_tokenization() -> None:
    """Verify the character-length prefilter excludes short texts before tokenization."""

    class _SubCharacterTokenizer:
        """Tokenizer expanding each character into two token IDs."""

        def __call__(
            self,
            text: str,
            *,
            padding: bool = False,
            truncation: bool = True,
            max_length: int,
            return_tensors: str = "pt",
        ) -> dict[str, torch.Tensor]:
            assert padding is False
            assert return_tensors == "pt"
            token_count = len(text) * 2
            if truncation:
                token_count = min(token_count, max_length)
            ids = torch.arange(1, token_count + 1, dtype=torch.long).unsqueeze(0)
            mask = torch.ones_like(ids)
            return {"input_ids": ids, "attention_mask": mask}

    ds = datasets.Dataset.from_dict({"text": ["abcd", "abcdef"]})
    items = list(
        DatasetWrapper(dataset=ds, tokenizer=_SubCharacterTokenizer(), seq_length=6)
    )
    assert len(items) == 1
    assert items[0]["input_ids"].shape == (6,)
    assert items[0]["attention_mask"].shape == (6,)
    assert torch.equal(items[0]["input_ids"], torch.tensor([1, 2, 3, 4, 5, 6]))


def test_dataset_wrapper_closes_underlying_iterator_on_early_stop() -> None:
    """Verify DatasetWrapper closes its underlying iterator when stopped early."""

    class _ClosableIter:
        def __init__(self, rows: list[dict[str, str]]) -> None:
            self._rows = iter(rows)
            self.closed = False

        def __iter__(self) -> "_ClosableIter":
            return self

        def __next__(self) -> dict[str, str]:
            return next(self._rows)

        def close(self) -> None:
            self.closed = True

    class _ClosableDataset(IterableDataset[dict[str, str]]):
        def __init__(self, rows: list[dict[str, str]]) -> None:
            super().__init__()
            self._rows = rows
            self.last_iterator: _ClosableIter | None = None

        def filter(self, fn: Callable[[dict[str, str]], bool]) -> "_ClosableDataset":
            return _ClosableDataset([row for row in self._rows if fn(row)])

        @override
        def __iter__(self) -> Iterator[dict[str, str]]:
            self.last_iterator = _ClosableIter(self._rows)
            return self.last_iterator

    holder: list[_ClosableIter] = []

    class _TrackedDataset(_ClosableDataset):
        @override
        def filter(self, fn: Callable[[dict[str, str]], bool]) -> "_TrackedDataset":
            return _TrackedDataset([row for row in self._rows if fn(row)])

        @override
        def __iter__(self) -> Iterator[dict[str, str]]:
            it = _ClosableIter(self._rows)
            holder.append(it)
            return it

    source = _TrackedDataset(
        [
            {"text": "a b c d e"},
            {"text": "f g h i j"},
        ],
    )
    gen = iter(DatasetWrapper(dataset=source, tokenizer=_StubTokenizer(), seq_length=4))
    first = next(gen)
    assert first["input_ids"].shape == (4,)
    assert len(holder) == 1
    assert holder[0].closed is False
    close_fn = getattr(gen, "close", None)
    assert callable(close_fn)
    close_fn()
    assert holder[0].closed is True


def test_dataset_configs_discriminated_union_roundtrip(tmp_path: Path) -> None:
    """Round-trip all three DatasetConfig variants through EvalConfig YAML I/O."""
    variants: list[tuple[Any, type[Any]]] = [
        (FineWebEduConfig(dataset_name="fineweb-edu"), FineWebEduConfig),
        (DCLMBaselineConfig(dataset_name="dclm-baseline"), DCLMBaselineConfig),
        (WikipediaConfig(dataset_name="wikipedia"), WikipediaConfig),
    ]
    for index, (ds_cfg, expected_type) in enumerate(variants):
        cfg = EvalConfig(
            batch_size=1,
            num_batches=2,
            sequence_length=16,
            hf_model_config=HFModelConfig(model_id="org/model"),
            dataset_config=ds_cfg,
        )
        path = tmp_path / f"eval_{index}.yaml"
        save_config(path, cfg)
        loaded = load_config(path, EvalConfig)
        assert isinstance(loaded.dataset_config, expected_type)
        assert loaded.dataset_config == ds_cfg

    with pytest.raises(pydantic.ValidationError):
        FineWebEduConfig(
            dataset_name="fineweb-edu",
            **cast("dict[str, Any]", {"unexpected_field": 1}),
        )
