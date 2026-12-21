"""Characterization tests for output attribution, evaluation hooks, and causal masking."""

from pathlib import Path
import signal
from typing import TYPE_CHECKING, Any, cast

import datasets
import numpy as np
import pytest
import torch
from transformers import (
    BloomConfig,
    BloomForCausalLM,
    FalconConfig,
    FalconForCausalLM,
    MptConfig,
    MptForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.models.qwen2 import modeling_qwen2
from transformers.models.smollm3.configuration_smollm3 import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM
import typer

from src.attribution import main as measure_output_attribution
from src.dataset_wrapper import close_dataloader_iterator
import src.main as eval_main
from src.models.wrap import wrap_attention_layers
from src.util.causal_mask import disable_causal_mask
from src.util.configs import EvalConfig, HFModelConfig
from src.util.hooks import wandb as hooks_wandb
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

    attr, prob = measure_output_attribution.output_probability_attribution(
        model,
        input_ids,
        attention_mask,
    )
    embeds = model.get_input_embeddings()(input_ids).detach().requires_grad_(requires_grad=True)
    logits = model(inputs_embeds=embeds, attention_mask=attention_mask, use_cache=False).logits
    manual_prob = torch.softmax(logits[:, -1, :].float(), dim=-1).max(dim=-1).values
    manual_grad = torch.autograd.grad(manual_prob.sum(), embeds)[0]
    manual_attr = manual_grad.float().norm(dim=-1)
    torch.testing.assert_close(prob, manual_prob.detach(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(attr, manual_attr.detach(), atol=1e-6, rtol=1e-6)

    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=3,
        sequence_length=seq_len,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    config_path = tmp_path / "eval.yaml"
    save_config(config_path, eval_cfg)
    batches = [
        {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
            "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[2, 3, 4, 5, 6, 7]]),
            "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[3, 4, 5, 6, 7, 8]]),
            "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
        },
    ]

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        monkeypatch.setattr(
            measure_output_attribution, "load_causal_lm", lambda _cfg: (model, object())
        )
        monkeypatch.setattr(
            measure_output_attribution, "setup_dataloader", lambda _cfg, _tok: list(batches)
        )

        full_dir = tmp_path / "full"
        measure_output_attribution.main(
            config_path=config_path,
            output_dir=full_dir,
            seed=42,
            checkpoint_every=2,
        )
        mean_pt = torch.load(
            full_dir / "output_prob_input_grad_l2_mean.pt", map_location="cpu", weights_only=True
        )
        mean_npy = np.load(full_dir / "output_prob_input_grad_l2_mean.npy")
        mean_csv = np.loadtxt(
            full_dir / "output_prob_input_grad_l2_mean.csv", delimiter=",", skiprows=1
        )
        assert mean_pt.shape == (seq_len,)
        assert np.allclose(mean_pt.numpy(), mean_npy, atol=1e-12)
        assert np.allclose(mean_csv[:, 1], mean_npy, atol=1e-12)
        assert not (full_dir / "output_attribution_checkpoint.pt").exists()

        class InterruptAfterFirst:
            def __init__(self, items: list[dict[str, torch.Tensor]]) -> None:
                self._items = iter(items)
                self._count = 0

            def __iter__(self) -> "InterruptAfterFirst":
                return self

            def __next__(self) -> dict[str, torch.Tensor]:
                item = next(self._items)
                self._count += 1
                if self._count == 1:
                    handler = signal.getsignal(signal.SIGINT)
                    assert callable(handler)
                    assert not isinstance(handler, int)
                    cast("Callable[[int, FrameType | None], object]", handler)(signal.SIGINT, None)
                return item

        resume_dir = tmp_path / "resume"
        monkeypatch.setattr(
            measure_output_attribution,
            "setup_dataloader",
            lambda _cfg, _tok: InterruptAfterFirst(batches),
        )
        measure_output_attribution.main(
            config_path=config_path,
            output_dir=resume_dir,
            seed=42,
            checkpoint_every=1,
        )
        assert (resume_dir / "output_attribution_checkpoint.pt").exists()

        monkeypatch.setattr(
            measure_output_attribution, "setup_dataloader", lambda _cfg, _tok: list(batches)
        )
        measure_output_attribution.main(
            config_path=config_path,
            output_dir=resume_dir,
            seed=42,
            checkpoint_every=1,
        )
        resumed_npy = np.load(resume_dir / "output_prob_input_grad_l2_mean.npy")
        assert np.allclose(resumed_npy, mean_npy, atol=1e-12)
        assert not (resume_dir / "output_attribution_checkpoint.pt").exists()
    finally:
        signal.signal(signal.SIGINT, orig_sigint)
        signal.signal(signal.SIGTERM, orig_sigterm)


def test_evaluate_model_attention_stats_and_attribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise evaluate_model attention-strength hooks (both norms) and per-head attribution."""
    logged: list[dict[str, Any]] = []

    def record_log(payload: dict[str, Any], **_kwargs: object) -> None:
        logged.append(payload)

    monkeypatch.setattr(eval_main.wandb, "log", record_log)
    monkeypatch.setattr(hooks_wandb, "log", record_log)

    seq_len = 6
    batch = [
        {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
            "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
        }
    ]

    torch.manual_seed(9)
    models = [
        BloomForCausalLM(
            BloomConfig(
                vocab_size=32,
                hidden_size=16,
                n_layer=2,
                n_head=2,
                pretraining_tp=1,
                slow_but_exact=False,
            )
        ).eval(),
        FalconForCausalLM(
            FalconConfig(
                vocab_size=32,
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                alibi=True,
                new_decoder_architecture=False,
                parallel_attn=False,
                multi_query=False,
            )
        ).eval(),
        MptForCausalLM(
            MptConfig(
                vocab_size=32, d_model=16, n_heads=2, n_layers=2, expansion_ratio=2, max_seq_len=16
            )
        ).eval(),
        _tiny_qwen2(),
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                attn_implementation="eager",
            )
        ).eval(),
        SmolLM3ForCausalLM(
            SmolLM3Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                no_rope_layers=[0, 1],
                pad_token_id=0,
                attn_implementation="eager",
            )
        ).eval(),
    ]
    for model in models:
        logged.clear()
        cfg = EvalConfig(
            batch_size=1,
            num_batches=1,
            sequence_length=seq_len,
            hf_model_config=HFModelConfig(model_id="tiny/model"),
        )
        eval_main.evaluate_model(
            cfg,
            model,
            batch,
            tmp_path / "stats",
            enable_attention_stats=True,
            attention_stats_norm="frobenius",
        )
        assert any("final/attn_mean" in entry for entry in logged)
        assert any("hook/layer_0/attn_strength_mean" in entry for entry in logged)

    # Also verify spectral norm path
    logged.clear()
    spectral_cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=seq_len,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    eval_main.evaluate_model(
        spectral_cfg,
        _tiny_qwen2(),
        batch,
        tmp_path / "spectral",
        enable_attention_stats=True,
        attention_stats_norm="spectral",
    )
    assert any("final/res_mean" in entry for entry in logged)

    # Verify enable_attribution + enable_attribution_per_head
    attr_dir = tmp_path / "attr_eval"
    attr_dir.mkdir()
    attr_cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=seq_len,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    eval_main.evaluate_model(
        attr_cfg,
        _tiny_qwen2(),
        batch,
        attr_dir,
        enable_attribution=True,
        enable_attribution_per_head=True,
    )
    layer_attr = torch.load(
        attr_dir / "input_grad_l2_mean.pt", map_location="cpu", weights_only=True
    )
    head_attr = torch.load(
        attr_dir / "input_grad_l2_per_head.pt", map_location="cpu", weights_only=True
    )
    assert layer_attr.shape == (2, seq_len)
    assert head_attr.shape == (2, 2, seq_len)
    assert torch.isfinite(layer_attr).all()
    assert torch.isfinite(head_attr).all()


def test_disable_causal_mask_enables_future_to_past_influence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify disabling causal mask allows future tokens to affect position 0, then revert globals."""
    for attr in ("create_causal_mask", "create_sliding_window_causal_mask"):
        if hasattr(modeling_qwen2, attr):
            monkeypatch.setattr(modeling_qwen2, attr, getattr(modeling_qwen2, attr))

    model = _tiny_qwen2()
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])

    embeds_causal = (
        model.get_input_embeddings()(input_ids).detach().requires_grad_(requires_grad=True)
    )
    out_causal = (
        model(inputs_embeds=embeds_causal, attention_mask=None, use_cache=False)
        .logits[0, 0, :]
        .sum()
    )
    grad_causal = torch.autograd.grad(out_causal, embeds_causal)[0]
    assert float(grad_causal[0, 3].abs().max().item()) == 0.0

    disable_causal_mask(model)
    embeds_bidir = (
        model.get_input_embeddings()(input_ids).detach().requires_grad_(requires_grad=True)
    )
    out_bidir = (
        model(inputs_embeds=embeds_bidir, attention_mask=None, use_cache=False)
        .logits[0, 0, :]
        .sum()
    )
    grad_bidir = torch.autograd.grad(out_bidir, embeds_bidir)[0]
    assert float(grad_bidir[0, 3].abs().max().item()) > 0.0


def test_setup_save_path_variants_and_overwrite_confirmation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify save-path suffixes and overwrite confirmation handling."""
    base_cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=6,
        save_path=tmp_path,
        hf_model_config=HFModelConfig(model_id="org/model"),
    )
    normal = eval_main.setup_save_path(base_cfg)
    assert normal == tmp_path / "org_model" / "6"
    assert normal.exists()

    named_cfg = base_cfg.model_copy(update={"disable_causal_mask": True, "run_name": "r1"})
    named = eval_main.setup_save_path(named_cfg)
    assert named == tmp_path / "org_model" / "6_unmasked_r1"
    assert named.exists()

    sentinel = normal / "keep.txt"
    sentinel.write_text("data", encoding="utf-8")

    monkeypatch.setattr(typer, "confirm", lambda _msg, **_kwargs: False)
    with pytest.raises(SystemExit):
        eval_main.setup_save_path(base_cfg)
    assert sentinel.exists()

    monkeypatch.setattr(typer, "confirm", lambda _msg, **_kwargs: True)
    recreated = eval_main.setup_save_path(base_cfg)
    assert recreated == normal
    assert recreated.exists()
    assert not sentinel.exists()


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


def test_load_model_setup_dataset_and_main_entry_point_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify load_model options, setup_dataset, and full src.main.main lifecycle offline."""
    for attr in ("create_causal_mask", "create_sliding_window_causal_mask"):
        if hasattr(modeling_qwen2, attr):
            monkeypatch.setattr(modeling_qwen2, attr, getattr(modeling_qwen2, attr))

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

    tok_calls: list[dict[str, object]] = []
    model_calls: list[dict[str, object]] = []
    wandb_events: list[str] = []

    def fake_tok_from_pretrained(model_id: str, **kwargs: object) -> _StubTokenizer:
        tok_calls.append({"model_id": model_id, **kwargs})
        return _StubTokenizer()

    def fake_model_from_pretrained(model_id: str, **kwargs: object) -> Qwen2ForCausalLM:
        model_calls.append({"model_id": model_id, **kwargs})
        return _tiny_qwen2()

    offline_ds = datasets.Dataset.from_dict(
        {"text": ["a b c d e f g", "h i j k l m n"]}
    ).to_iterable_dataset()
    monkeypatch.setattr(
        "src.models.architecture.AutoTokenizer.from_pretrained", fake_tok_from_pretrained
    )
    monkeypatch.setattr(
        "src.models.architecture.AutoModelForCausalLM.from_pretrained", fake_model_from_pretrained
    )
    monkeypatch.setattr(
        "src.dataset_wrapper.datasets.load_dataset", lambda *_args, **_kwargs: offline_ds
    )
    monkeypatch.setattr(eval_main.wandb, "init", lambda **_kwargs: wandb_events.append("init"))
    monkeypatch.setattr(
        eval_main.wandb, "log", lambda *_args, **_kwargs: wandb_events.append("log")
    )
    monkeypatch.setattr(eval_main.wandb, "finish", lambda: wandb_events.append("finish"))
    monkeypatch.setattr(eval_main.wandb, "run", None)

    cfg_unmasked = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=4,
        save_path=tmp_path,
        disable_causal_mask=True,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    loaded_model, loaded_tok = eval_main.load_model(cfg_unmasked, wrap_attention=True)
    assert loaded_tok.pad_token == "<eos>"
    assert loaded_model.config.use_cache is False
    assert model_calls[-1]["dtype"] is torch.bfloat16
    assert model_calls[-1]["attn_implementation"] == "eager"
    assert hasattr(cast("Any", loaded_model).model.layers[0].self_attn, "qk_sum")

    # Full src.main.main lifecycle
    cfg_main = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=4,
        save_path=tmp_path / "main_out",
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    cfg_path = tmp_path / "eval_main.yaml"
    save_config(cfg_path, cfg_main)
    eval_main.main(cfg_path, seed=42)
    assert model_calls[-1]["attn_implementation"] is None
    assert wandb_events == ["init", "finish"]
    assert (tmp_path / "main_out" / "tiny_qwen2" / "4").exists()


def test_evaluate_model_alibi_attribution_and_qk_stats(tmp_path: Path) -> None:
    """Exercise evaluate_model attribution and QK stat saving on Bloom, Falcon, and MPT."""
    assert eval_main._get_decoder_layers(cast("Any", torch.nn.Linear(2, 2))) == []

    seq_len = 6
    batch = [
        {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
            "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
        }
    ]
    torch.manual_seed(17)
    alibi_models = [
        (
            "bloom",
            BloomForCausalLM(
                BloomConfig(
                    vocab_size=32,
                    hidden_size=16,
                    n_layer=2,
                    n_head=2,
                    pretraining_tp=1,
                    slow_but_exact=False,
                )
            ).eval(),
        ),
        (
            "falcon",
            FalconForCausalLM(
                FalconConfig(
                    vocab_size=32,
                    hidden_size=16,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    alibi=True,
                    new_decoder_architecture=False,
                    parallel_attn=False,
                    multi_query=False,
                    attn_implementation="eager",
                ),
            ).eval(),
        ),
        (
            "mpt",
            MptForCausalLM(
                MptConfig(
                    vocab_size=32,
                    d_model=16,
                    n_heads=2,
                    n_layers=2,
                    expansion_ratio=2,
                    max_seq_len=16,
                )
            ).eval(),
        ),
    ]
    for name, model in alibi_models:
        wrap_attention_layers(model, sequence_length=seq_len)
        out_dir = tmp_path / name
        out_dir.mkdir()
        cfg = EvalConfig(
            batch_size=1,
            num_batches=1,
            sequence_length=seq_len,
            hf_model_config=HFModelConfig(model_id=f"tiny/{name}"),
        )
        eval_main.evaluate_model(
            cfg,
            model,
            batch,
            out_dir,
            enable_attribution=True,
            enable_qk_stats=True,
        )
        attr = torch.load(out_dir / "input_grad_l2_mean.pt", map_location="cpu", weights_only=True)
        qk = torch.load(out_dir / "qk_mean.pt", map_location="cpu", weights_only=True)
        assert attr.shape == (2, seq_len)
        assert qk.shape == (2, 2, seq_len, seq_len)
        assert torch.isfinite(attr).all()
        assert torch.isfinite(qk).all()
