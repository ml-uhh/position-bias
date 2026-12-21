"""Characterization tests for the end-to-end intervention pipeline and report parity."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import datasets
import pytest
import torch
from transformers import BloomConfig, BloomForCausalLM, MptConfig, MptForCausalLM

from src.intervention import (
    beta_gradient,
    beta_report,
    intervention,
    make_manifest,
    rope_beta_report,
    shapley_baseline,
)
from src.rollout.attention import AttentionConfig
from src.rollout.content_prior import ContentPriorConfig
from src.rollout.lambda_schedule import CustomLambdaScheduleConfig
from src.rollout.main import ModelConfig, compute_model_results
from src.util.configs import EvalConfig, HFModelConfig
from src.util.pydantic import load_config, save_config


def _tiny_bloom() -> BloomForCausalLM:
    torch.manual_seed(21)
    return BloomForCausalLM(
        BloomConfig(
            vocab_size=32,
            hidden_size=16,
            n_layer=2,
            n_head=2,
            pretraining_tp=1,
            slow_but_exact=False,
        ),
    ).eval()


def test_full_intervention_pipeline_and_alibi_rope_report_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run manifest -> branch stats -> beta gradients -> both reports and verify parity."""
    seq_len = 8
    num_prompts = 4
    model = _tiny_bloom()
    prompts = [
        {
            "input_ids": torch.tensor([1 + i, 2 + i, 3 + i, 4 + i, 5 + i, 6 + i, 7 + i, 8 + i]),
            "attention_mask": torch.ones(seq_len, dtype=torch.long),
            "sample_id": f"p{i}",
        }
        for i in range(num_prompts)
    ]

    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=num_prompts,
        sequence_length=seq_len,
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
    )
    eval_path = tmp_path / "eval.yaml"
    save_config(eval_path, eval_cfg)

    rollout_cfg = ModelConfig(
        sequence_length=seq_len,
        num_layers=2,
        attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
        content_config=ContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    rollout_path = tmp_path / "rollout.yaml"
    save_config(rollout_path, rollout_cfg)

    monkeypatch.setattr(make_manifest, "load_causal_model", lambda _cfg: (model, object()))
    monkeypatch.setattr(make_manifest, "load_prompts", lambda _cfg, _tok, _n: prompts)
    monkeypatch.setattr(shapley_baseline, "load_causal_model", lambda _cfg: (model, object()))
    monkeypatch.setattr(beta_gradient, "load_causal_model", lambda _cfg: (model, object()))

    # beta_report hardcodes PREFIX_RECENCY_M=26 and baseline length 256; adjust for seq_len=8.
    monkeypatch.setattr(beta_report, "PREFIX_RECENCY_M", 2)
    monkeypatch.setattr(beta_report, "_compute_baseline_w1", lambda _cfg, _n, _g: {"stub": 0.0})

    alibi_root = tmp_path / "alibi_intervention"
    manifest_pt = alibi_root / "prompt_manifest.pt"
    branch_stats_pt = alibi_root / "baseline_branch_stats.pt"

    make_manifest.main(config=eval_path, num_prompts=num_prompts, seed=42, output=manifest_pt)
    shapley_baseline.main(config=eval_path, manifest=manifest_pt, output=branch_stats_pt)

    for beta in (0.8, 1.0, 1.2):
        beta_gradient.main(
            config=eval_path,
            manifest=manifest_pt,
            beta=beta,
            output_dir=alibi_root / f"beta_{beta}",
            seed=42,
        )

    beta_report.main(
        root=alibi_root,
        baseline_rollout_config=rollout_path,
        bootstrap_samples=50,
        seed=42,
        betas="0.8,1.0,1.2",
        branch_stats=branch_stats_pt,
    )

    rope_root = tmp_path / "rope_intervention"
    rope_root.mkdir()
    for beta in (0.8, 1.0, 1.2):
        shutil.copytree(alibi_root / f"beta_{beta}", rope_root / f"beta_{beta}")

    kernels = np.stack(compute_model_results(load_config(rollout_path, ModelConfig)).attention_scores_list)
    kernels_npz = tmp_path / "kernels.npz"
    np.savez(kernels_npz, mean_forward_alti_attention=kernels)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rope_beta_report",
            "--root",
            str(rope_root),
            "--kernel-npz",
            str(kernels_npz),
            "--branch-stats",
            str(branch_stats_pt),
            "--betas",
            "0.8,1.0,1.2",
            "--bootstrap",
            "50",
        ],
    )
    rope_beta_report.main()

    alibi_metrics = json.loads((alibi_root / "beta_results_metrics.json").read_text(encoding="utf-8"))
    rope_metrics = json.loads((rope_root / "rope_beta_results_metrics.json").read_text(encoding="utf-8"))

    for key in (
        "w1",
        "delta_prefix_predicted",
        "delta_recency_predicted",
        "delta_prefix_measured",
        "delta_recency_measured",
    ):
        for beta_key, expected in alibi_metrics[key].items():
            assert rope_metrics[key][beta_key] == pytest.approx(expected, abs=1e-12)

    for key in ("ci_prefix", "ci_recency"):
        for beta_key, expected in alibi_metrics[key].items():
            assert np.allclose(rope_metrics[key][beta_key], expected, atol=1e-12)

    for beta_key, expected in alibi_metrics["stability"].items():
        assert rope_metrics["stability"][beta_key]["mean_kl"] == pytest.approx(expected["mean_kl"], abs=1e-12)
        assert rope_metrics["stability"][beta_key]["top1_unchanged_fraction"] == pytest.approx(
            expected["top1_unchanged_fraction"],
            abs=1e-12,
        )

    for beta_key, expected in alibi_metrics["profile_trend"].items():
        actual = rope_metrics["profile_trend"][beta_key]
        assert actual["sign_agreement"] == pytest.approx(expected["sign_agreement"], abs=1e-12)
        assert actual["spearman"] == pytest.approx(expected["spearman"], abs=1e-12)
        assert np.allclose(actual["sign_agreement_ci"], expected["sign_agreement_ci"], atol=1e-12)
        assert np.allclose(actual["spearman_ci"], expected["spearman_ci"], atol=1e-12)

    for beta_key, expected in alibi_metrics["lambda_schedules"].items():
        assert np.allclose(rope_metrics["lambda_schedules"][beta_key], expected, atol=1e-12)

    for beta in (0.8, 1.0, 1.2):
        alibi_pred = torch.load(alibi_root / f"beta_{beta}" / "predicted_rollout.pt", map_location="cpu", weights_only=True)
        rope_pred = torch.load(rope_root / f"beta_{beta}" / "predicted_rollout.pt", map_location="cpu", weights_only=True)
        assert torch.allclose(rope_pred, alibi_pred, atol=1e-12)


def test_compute_baseline_w1_on_length_256() -> None:
    """Directly verify _compute_baseline_w1 at the production sequence length 256."""
    rollout_cfg = ModelConfig(
        sequence_length=256,
        num_layers=2,
        attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
        content_config=ContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    grad_profile = np.full(256, 1.0 / 256.0)
    baselines = beta_report._compute_baseline_w1(rollout_cfg, 2, grad_profile)
    assert set(baselines) == {"First-token", "Identity/last-token", "Uniform", "Attention-only (lambda_t=1)"}
    assert baselines["Uniform"] == pytest.approx(0.0, abs=1e-12)
    assert baselines["First-token"] == pytest.approx(0.5, abs=1e-12)
    assert baselines["Identity/last-token"] == pytest.approx(0.5, abs=1e-12)


def test_mpt_intervention_dispatch_and_mocked_loaders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BetaScale and branch-stat capture on real MptForCausalLM plus mocked loaders."""
    torch.manual_seed(23)
    mpt = MptForCausalLM(
        MptConfig(
            vocab_size=32,
            d_model=16,
            n_heads=2,
            n_layers=2,
            expansion_ratio=2,
            max_seq_len=16,
        ),
    ).eval()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        ref = mpt(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        with intervention.BetaScale(mpt, 1.0):
            scaled_one = mpt(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        with intervention.BetaScale(mpt, 0.5):
            scaled_half = mpt(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    torch.testing.assert_close(scaled_one, ref)
    assert not torch.allclose(scaled_half, ref)

    stats = shapley_baseline.capture_branch_statistics(mpt, input_ids, attention_mask)
    assert stats.shape == (2, 3)
    assert torch.isfinite(stats).all()

    class _StubTokenizer:
        eos_token = "<eos>"
        pad_token: str | None = None

        def __call__(
            self,
            text: str,
            *,
            padding: bool = False,
            truncation: bool = True,
            max_length: int,
            return_tensors: str = "pt",
        ) -> dict[str, torch.Tensor]:
            tokens = text.split()[:max_length] if truncation else text.split()
            ids = torch.arange(1, len(tokens) + 1, dtype=torch.long).unsqueeze(0)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    monkeypatch.setattr(intervention.AutoTokenizer, "from_pretrained", lambda *_a, **_k: _StubTokenizer())
    monkeypatch.setattr(intervention.AutoModelForCausalLM, "from_pretrained", lambda *_a, **_k: mpt)
    cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=4,
        hf_model_config=HFModelConfig(model_id="tiny/mpt"),
    )
    loaded_model, loaded_tok = intervention.load_causal_model(cfg)
    assert loaded_model is mpt
    assert loaded_tok.pad_token == "<eos>"

    offline_ds = datasets.Dataset.from_dict({"text": ["a b c d e", "f g h i j"]}).to_iterable_dataset()
    monkeypatch.setattr(make_manifest.datasets, "load_dataset", lambda *_a, **_k: offline_ds)
    loaded_prompts = make_manifest.load_prompts(cfg, loaded_tok, num_prompts=2)
    assert len(loaded_prompts) == 2
    assert loaded_prompts[0]["input_ids"].shape == (4,)


def test_beta_report_multi_beta_sweep_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify beta_report writes beta_sweep_results.* for non-default beta sweeps."""
    seq_len = 8
    betas = (0.6, 0.8, 1.0, 1.2, 1.4)
    rng = np.random.default_rng(12)
    root = tmp_path / "sweep"
    root.mkdir()
    for beta in betas:
        beta_dir = root / f"beta_{beta}"
        beta_dir.mkdir()
        raw = rng.uniform(0.1, 1.0, size=(4, seq_len)).astype(np.float64)
        mean = raw.mean(axis=0)
        mean /= mean.sum()
        torch.save(torch.from_numpy(raw), beta_dir / "raw_gradient_profiles.pt")
        torch.save(torch.from_numpy(mean), beta_dir / "gradient_profile.pt")
        torch.save(torch.randn(4, 32), beta_dir / "final_logits.pt")

    stats = torch.tensor([[[4.0, 1.0, 0.2], [2.0, 1.5, 0.1]]] * 4, dtype=torch.float64)
    branch_stats = root / "baseline_branch_stats.pt"
    torch.save({"statistics": stats, "definition": "frobenius_norm_shapley"}, branch_stats)

    rollout_cfg = ModelConfig(
        sequence_length=seq_len,
        num_layers=2,
        attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
        content_config=ContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    rollout_path = tmp_path / "rollout.yaml"
    save_config(rollout_path, rollout_cfg)

    monkeypatch.setattr(beta_report, "PREFIX_RECENCY_M", 2)
    monkeypatch.setattr(beta_report, "_compute_baseline_w1", lambda _cfg, _n, _g: {"stub": 0.0})
    beta_report.main(
        root=root,
        baseline_rollout_config=rollout_path,
        bootstrap_samples=25,
        seed=42,
        betas="0.6,0.8,1.0,1.2,1.4",
        branch_stats=branch_stats,
    )

    assert (root / "beta_sweep_results.md").exists()
    assert (root / "beta_sweep_results.csv").exists()
    assert not (root / "beta_results.md").exists()
    metrics = json.loads((root / "beta_sweep_results_metrics.json").read_text(encoding="utf-8"))
    assert metrics["beta_sweep_trend"] is not None
    assert set(metrics["beta_sweep_trend"]) == {"prefix_trend", "prefix_trend_ci", "recency_trend", "recency_trend_ci"}
