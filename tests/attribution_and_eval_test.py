"""Characterization tests for output attribution, evaluation hooks, and causal masking."""

from __future__ import annotations

import signal
from pathlib import Path
from typing import Any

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
)
from transformers.models.qwen2 import modeling_qwen2

import src.main as eval_main
from src import measure_output_attribution
from src.util.causal_mask import disable_causal_mask
from src.util.configs import EvalConfig, HFModelConfig
from src.util.hooks import wandb as hooks_wandb
from src.util.pydantic import save_config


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
    embeds = model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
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
        {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]), "attention_mask": torch.ones(1, seq_len, dtype=torch.long)},
        {"input_ids": torch.tensor([[2, 3, 4, 5, 6, 7]]), "attention_mask": torch.ones(1, seq_len, dtype=torch.long)},
        {"input_ids": torch.tensor([[3, 4, 5, 6, 7, 8]]), "attention_mask": torch.ones(1, seq_len, dtype=torch.long)},
    ]

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        monkeypatch.setattr(measure_output_attribution, "load_model", lambda _cfg: (model, object()))
        monkeypatch.setattr(measure_output_attribution, "setup_dataset", lambda _cfg, _tok: list(batches))

        full_dir = tmp_path / "full"
        measure_output_attribution.main(
            config_path=config_path,
            output_dir=full_dir,
            seed=42,
            checkpoint_every=2,
        )
        mean_pt = torch.load(full_dir / "output_prob_input_grad_l2_mean.pt", map_location="cpu", weights_only=True)
        mean_npy = np.load(full_dir / "output_prob_input_grad_l2_mean.npy")
        mean_csv = np.loadtxt(full_dir / "output_prob_input_grad_l2_mean.csv", delimiter=",", skiprows=1)
        assert mean_pt.shape == (seq_len,)
        assert np.allclose(mean_pt.numpy(), mean_npy, atol=1e-12)
        assert np.allclose(mean_csv[:, 1], mean_npy, atol=1e-12)
        assert not (full_dir / "output_attribution_checkpoint.pt").exists()

        class InterruptAfterFirst:
            def __init__(self, items: list[dict[str, torch.Tensor]]) -> None:
                self._items = iter(items)
                self._count = 0

            def __iter__(self) -> InterruptAfterFirst:
                return self

            def __next__(self) -> dict[str, torch.Tensor]:
                item = next(self._items)
                self._count += 1
                if self._count == 1:
                    handler = signal.getsignal(signal.SIGINT)
                    assert callable(handler)
                    handler(signal.SIGINT, None)
                return item

        resume_dir = tmp_path / "resume"
        monkeypatch.setattr(
            measure_output_attribution,
            "setup_dataset",
            lambda _cfg, _tok: InterruptAfterFirst(batches),
        )
        measure_output_attribution.main(
            config_path=config_path,
            output_dir=resume_dir,
            seed=42,
            checkpoint_every=1,
        )
        assert (resume_dir / "output_attribution_checkpoint.pt").exists()

        monkeypatch.setattr(measure_output_attribution, "setup_dataset", lambda _cfg, _tok: list(batches))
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

    def record_log(payload: dict[str, Any], **_kwargs: Any) -> None:
        logged.append(payload)

    monkeypatch.setattr(eval_main.wandb, "log", record_log)
    monkeypatch.setattr(hooks_wandb, "log", record_log)

    seq_len = 6
    batch = [{"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]), "attention_mask": torch.ones(1, seq_len, dtype=torch.long)}]

    torch.manual_seed(9)
    models = [
        BloomForCausalLM(BloomConfig(vocab_size=32, hidden_size=16, n_layer=2, n_head=2, pretraining_tp=1, slow_but_exact=False)).eval(),
        FalconForCausalLM(FalconConfig(vocab_size=32, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, alibi=True, new_decoder_architecture=False, parallel_attn=False, multi_query=False)).eval(),
        MptForCausalLM(MptConfig(vocab_size=32, d_model=16, n_heads=2, n_layers=2, expansion_ratio=2, max_seq_len=16)).eval(),
        _tiny_qwen2(),
    ]
    for model in models:
        logged.clear()
        cfg = EvalConfig(
            batch_size=1,
            num_batches=1,
            sequence_length=seq_len,
            enable_attention_stats=True,
            attention_stats_norm="frobenius",
            hf_model_config=HFModelConfig(model_id="tiny/model"),
        )
        eval_main.evaluate_model(cfg, model, batch, tmp_path / "stats")  # type: ignore[arg-type]
        assert any("final/attn_mean" in entry for entry in logged)
        assert any("hook/layer_0/attn_strength_mean" in entry for entry in logged)

    # Also verify spectral norm path
    logged.clear()
    spectral_cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=seq_len,
        enable_attention_stats=True,
        attention_stats_norm="spectral",
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    eval_main.evaluate_model(spectral_cfg, _tiny_qwen2(), batch, tmp_path / "spectral")  # type: ignore[arg-type]
    assert any("final/res_mean" in entry for entry in logged)

    # Verify enable_attribution + enable_attribution_per_head
    attr_dir = tmp_path / "attr_eval"
    attr_dir.mkdir()
    attr_cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=seq_len,
        enable_attribution=True,
        enable_attribution_per_head=True,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    eval_main.evaluate_model(attr_cfg, _tiny_qwen2(), batch, attr_dir)  # type: ignore[arg-type]
    layer_attr = torch.load(attr_dir / "input_grad_l2_mean.pt", map_location="cpu", weights_only=True)
    head_attr = torch.load(attr_dir / "input_grad_l2_per_head.pt", map_location="cpu", weights_only=True)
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

    embeds_causal = model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
    out_causal = model(inputs_embeds=embeds_causal, attention_mask=None, use_cache=False).logits[0, 0, :].sum()
    grad_causal = torch.autograd.grad(out_causal, embeds_causal)[0]
    assert float(grad_causal[0, 3].abs().max().item()) == 0.0

    disable_causal_mask(model)
    embeds_bidir = model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
    out_bidir = model(inputs_embeds=embeds_bidir, attention_mask=None, use_cache=False).logits[0, 0, :].sum()
    grad_bidir = torch.autograd.grad(out_bidir, embeds_bidir)[0]
    assert float(grad_bidir[0, 3].abs().max().item()) > 0.0
