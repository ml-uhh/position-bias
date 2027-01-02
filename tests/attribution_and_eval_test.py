"""Tests for output attribution, causal masking, and data and model loading."""

from collections.abc import Iterator
from pathlib import Path
import signal
from typing import TYPE_CHECKING, Any, cast, override

import datasets
import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.data.dataset_wrapper import close_dataloader_iterator, load_wrapped_dataset
from src.empirical import attribution as empirical_attribution, main as empirical_main
from src.models.architecture import load_causal_lm
from src.models.qwen2 import Qwen2AttentionWrapper
from src.util.configs import AttributionMeasurementConfig, EvalConfig, HFModelConfig
from src.util.pydantic import save_config

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType


def _tiny_qwen2() -> Qwen2ForCausalLM:
    torch.manual_seed(5)
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            attn_implementation="eager",
        ),
    ).eval()


def test_output_probability_attribution_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify output-probability gradient norms, padding mask, and checkpoint resume."""
    model = _tiny_qwen2()
    seq_len = 6
    input_ids = torch.tensor([[0, 0, 1, 2, 3, 4]])
    attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)

    attr, prob = empirical_attribution.output_probability_attribution(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    embeds = model.get_input_embeddings()(input_ids).detach()
    embeds.requires_grad = True
    logits = model(
        inputs_embeds=embeds, attention_mask=attention_mask, use_cache=False
    ).logits
    manual_prob = torch.softmax(logits[:, -1, :].float(), dim=-1).max(dim=-1).values
    manual_grad = torch.autograd.grad(manual_prob.sum(), embeds)[0]
    manual_attr = manual_grad.float().norm(dim=-1)
    torch.testing.assert_close(prob, manual_prob.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(attr, manual_attr.detach(), atol=1e-6, rtol=1e-6)

    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=3,
        sequence_length=seq_len,
        save_path=tmp_path / "run_default",
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
        attribution_config=AttributionMeasurementConfig(),
    )
    config_path = tmp_path / "eval.yaml"
    save_config(config_path, eval_cfg)
    batches = [
        {
            "input_ids": torch.tensor([1, 2, 3, 4, 5, 6]),
            "attention_mask": torch.ones(seq_len, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([2, 3, 4, 5, 6, 7]),
            "attention_mask": torch.ones(seq_len, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([3, 4, 5, 6, 7, 8]),
            "attention_mask": torch.ones(seq_len, dtype=torch.long),
        },
    ]

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        monkeypatch.setattr(
            empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
        )
        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: list(batches),
        )

        # Default output directory derived from config.save_path / "attribution"
        default_dir = tmp_path / "run_default" / "attribution"
        empirical_main.main(
            config_path=config_path,
            seed=42,
            checkpoint_every=2,
        )
        mean_npy = np.load(default_dir / "output_prob_input_grad_l2_mean.npy")
        assert mean_npy.shape == (seq_len,)
        assert not (default_dir / "output_prob_input_grad_l2_mean.pt").exists()
        assert not (default_dir / "output_prob_input_grad_l2_mean.csv").exists()
        assert not (default_dir / "output_attribution_checkpoint.pt").exists()

        class InterruptAfterFirst(
            torch.utils.data.IterableDataset[dict[str, torch.Tensor]]
        ):
            def __init__(self, items: list[dict[str, torch.Tensor]]) -> None:
                super().__init__()
                self._items = items

            @override
            def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
                for idx, item in enumerate(self._items, start=1):
                    if idx == 1:
                        handler = signal.getsignal(signal.SIGINT)
                        assert callable(handler)
                        assert not isinstance(handler, int)
                        cast("Callable[[int, FrameType | None], object]", handler)(
                            signal.SIGINT, None
                        )
                    yield item

        resume_cfg = eval_cfg.model_copy(update={"save_path": tmp_path / "resume"})
        resume_dir = resume_cfg.save_path / "attribution"
        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: InterruptAfterFirst(batches),
        )
        assert not empirical_main.run_empirical(
            resume_cfg,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
        )
        assert (resume_dir / "output_attribution_checkpoint.pt").exists()

        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: list(batches),
        )
        assert empirical_main.run_empirical(
            resume_cfg,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
        )
        resumed_npy = np.load(resume_dir / "output_prob_input_grad_l2_mean.npy")
        assert np.allclose(resumed_npy, mean_npy, atol=1e-12)
        assert not (resume_dir / "output_attribution_checkpoint.pt").exists()
    finally:
        assert signal.getsignal(signal.SIGINT) is orig_sigint
        assert signal.getsignal(signal.SIGTERM) is orig_sigterm


def test_close_dataloader_iterator_invokes_cleanup_callbacks() -> None:
    """Verify close_dataloader_iterator invokes close and shutdown callbacks safely."""
    events: list[str] = []

    class _Iter:
        def close(self) -> None:
            events.append("close")

    class _Fetcher:
        dataset_iter = _Iter()

    class _LoaderIter:
        _dataset_fetcher = _Fetcher()

        def _shutdown_workers(self) -> None:
            events.append("shutdown")

    close_dataloader_iterator(_LoaderIter())
    assert events == ["close", "shutdown"]
    close_dataloader_iterator(object())
    close_dataloader_iterator(None)


def test_load_causal_lm_and_wrapped_dataset_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify load_causal_lm options and load_wrapped_dataset offline with mocked HF calls."""

    class _StubTokenizer:
        eos_token = "<eos>"
        pad_token: str | None = None

        def __call__(
            self,
            text: str,
            *,
            truncation: bool = True,
            max_length: int,
            **_kwargs: object,
        ) -> dict[str, torch.Tensor]:
            tokens = text.split()[:max_length] if truncation else text.split()
            ids = torch.arange(1, len(tokens) + 1, dtype=torch.long).unsqueeze(0)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    model_calls: list[dict[str, object]] = []

    def fake_model_from_pretrained(model_id: str, **kwargs: object) -> Qwen2ForCausalLM:
        model_calls.append({"model_id": model_id, **kwargs})
        return _tiny_qwen2()

    offline_ds = datasets.Dataset.from_dict(
        {"text": ["a b c d e f g", "h i j k l m n"]}
    ).to_iterable_dataset()
    monkeypatch.setattr(
        "src.models.architecture.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: _StubTokenizer(),
    )
    monkeypatch.setattr(
        "src.models.architecture.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "src.data.dataset_wrapper.datasets.load_dataset",
        lambda *_args, **_kwargs: offline_ds,
    )

    cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=4,
        save_path=tmp_path,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    loaded_model, loaded_tok = load_causal_lm(
        cfg,
        eager_attention=True,
        wrap_attention=True,
        validate_architecture=False,
    )
    assert loaded_tok.pad_token == "<eos>"
    assert loaded_model.config.use_cache is False
    assert model_calls[-1]["dtype"] is torch.bfloat16
    assert model_calls[-1]["attn_implementation"] == "eager"
    assert isinstance(
        cast("Any", loaded_model).model.layers[0].self_attn, Qwen2AttentionWrapper
    )

    wrapped = load_wrapped_dataset(cfg, tokenizer=loaded_tok)
    item = next(iter(wrapped))
    assert item["input_ids"].shape == (4,)
