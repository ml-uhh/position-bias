"""Tests for the end-to-end intervention pipeline and report parity."""

import json
from pathlib import Path
import shutil

import datasets
import numpy as np
import pytest
import torch
from transformers import BloomConfig, BloomForCausalLM, MptConfig, MptForCausalLM

from src.data.dataset_wrapper import load_wrapped_dataset
from src.empirical import intervention as empirical_intervention, main as empirical_main
from src.intervention import beta_report, intervention
from src.models.architecture import load_causal_lm
from src.rollout.attention import AttentionConfig
from src.rollout.content_prior import ScalarContentPriorConfig
from src.rollout.kernel import AlibiKernelConfig
from src.rollout.lambda_schedule import CustomLambdaScheduleConfig
from src.rollout.main import (
    RolloutConfig,
    compute_attention_kernels,
    compute_model_results,
)
from src.util.configs import (
    EvalConfig,
    HFModelConfig,
    InterventionConfig,
    InterventionMeasurementConfig,
)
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
    """Run intervention measurement and both reports and verify numerical parity."""
    seq_len = 8
    num_prompts = 4
    model = _tiny_bloom()
    batches = [
        {
            "input_ids": torch.tensor(
                [1 + i, 2 + i, 3 + i, 4 + i, 5 + i, 6 + i, 7 + i, 8 + i]
            ),
            "attention_mask": torch.ones(seq_len, dtype=torch.long),
        }
        for i in range(num_prompts)
    ]

    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=num_prompts,
        sequence_length=seq_len,
        save_path=tmp_path / "alibi_run",
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        intervention_config=InterventionMeasurementConfig(
            num_prompts=num_prompts,
            betas=(0.8, 1.0, 1.2),
        ),
    )

    rollout_cfg = RolloutConfig(
        sequence_length=seq_len,
        num_layers=2,
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[0.0]], base_scores=[[0.0]]
            ),
        ),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    rollout_path = tmp_path / "rollout.yaml"
    save_config(rollout_path, rollout_cfg)

    monkeypatch.setattr(
        empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
    )
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _cfg, **_kw: list(batches),
    )

    assert empirical_main.run_empirical(
        eval_cfg, seed=42, checkpoint_every=2, no_resume=False
    )
    alibi_root = eval_cfg.save_path / "intervention"
    branch_stats_npz = alibi_root / "baseline_branch_stats.npz"

    icfg_path = tmp_path / "intervention.yaml"
    save_config(
        icfg_path,
        InterventionConfig(
            num_prompts=num_prompts,
            betas=(0.8, 1.0, 1.2),
            bootstrap_samples=50,
            seed=42,
        ),
    )

    beta_report.main(
        root=alibi_root,
        intervention_config=icfg_path,
        baseline_rollout_config=rollout_path,
        branch_stats=branch_stats_npz,
    )

    rope_root = tmp_path / "rope_intervention"
    rope_root.mkdir()
    for beta in (0.8, 1.0, 1.2):
        shutil.copytree(alibi_root / f"beta_{beta}", rope_root / f"beta_{beta}")

    kernels = compute_model_results(
        load_config(rollout_path, RolloutConfig)
    ).attention_kernels
    kernels_npz = tmp_path / "kernels.npz"
    np.savez(kernels_npz, mean_transport_kernel=kernels)

    beta_report.main(
        root=rope_root,
        intervention_config=icfg_path,
        kernel_npz=kernels_npz,
        branch_stats=branch_stats_npz,
    )

    alibi_metrics = json.loads(
        (alibi_root / "beta_results_metrics.json").read_text(encoding="utf-8")
    )
    rope_metrics = json.loads(
        (rope_root / "beta_results_metrics.json").read_text(encoding="utf-8")
    )
    assert rope_metrics["kernel_source"] == str(kernels_npz)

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
        assert rope_metrics["stability"][beta_key]["mean_kl"] == pytest.approx(
            expected["mean_kl"], abs=1e-12
        )
        assert rope_metrics["stability"][beta_key][
            "top1_unchanged_fraction"
        ] == pytest.approx(
            expected["top1_unchanged_fraction"],
            abs=1e-12,
        )

    for beta_key, expected in alibi_metrics["profile_trend"].items():
        actual = rope_metrics["profile_trend"][beta_key]
        assert actual["sign_agreement"] == pytest.approx(
            expected["sign_agreement"], abs=1e-12
        )
        assert actual["spearman"] == pytest.approx(expected["spearman"], abs=1e-12)
        assert np.allclose(
            actual["sign_agreement_ci"], expected["sign_agreement_ci"], atol=1e-12
        )
        assert np.allclose(actual["spearman_ci"], expected["spearman_ci"], atol=1e-12)

    for beta_key, expected in alibi_metrics["lambda_schedules"].items():
        assert np.allclose(
            rope_metrics["lambda_schedules"][beta_key], expected, atol=1e-12
        )


def test_compute_baseline_w1_on_length_256() -> None:
    """Directly verify compute_baseline_w1 at sequence length 256."""
    rollout_cfg = RolloutConfig(
        sequence_length=256,
        num_layers=2,
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[0.0]], base_scores=[[0.0]]
            ),
        ),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    kernels = compute_attention_kernels(rollout_cfg, archive=None)
    grad_profile = np.full(256, 1.0 / 256.0)
    baselines = beta_report.compute_baseline_w1(
        kernels, grad_profile_beta_one=grad_profile
    )
    assert set(baselines) == {
        "First-token",
        "Identity/last-token",
        "Uniform",
        "Attention-only (lambda_t=1)",
    }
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
        ref = mpt(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits
        with intervention.BetaScale(model=mpt, beta=1.0):
            scaled_one = mpt(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits
        with intervention.BetaScale(model=mpt, beta=0.5):
            scaled_half = mpt(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits
    torch.testing.assert_close(scaled_one, ref)
    assert not torch.allclose(scaled_half, ref)

    stats = empirical_intervention.capture_branch_statistics(
        mpt,
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    assert stats.shape == (2, 3)
    assert torch.isfinite(stats).all()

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

    monkeypatch.setattr(
        "src.models.architecture.AutoTokenizer.from_pretrained",
        lambda *_a, **_k: _StubTokenizer(),
    )
    monkeypatch.setattr(
        "src.models.architecture.AutoModelForCausalLM.from_pretrained",
        lambda *_a, **_k: mpt,
    )
    cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=4,
        hf_model_config=HFModelConfig(model_id="tiny/mpt"),
    )
    loaded_model, loaded_tok = load_causal_lm(
        cfg,
        eager_attention=False,
        wrap_attention=False,
        validate_architecture=True,
    )
    assert loaded_model is mpt
    assert loaded_tok.pad_token == "<eos>"

    offline_ds = datasets.Dataset.from_dict(
        {"text": ["a b c d e", "f g h i j"]}
    ).to_iterable_dataset()
    monkeypatch.setattr(
        "src.data.dataset_wrapper.datasets.load_dataset", lambda *_a, **_k: offline_ds
    )
    loaded_prompts = list(load_wrapped_dataset(cfg, tokenizer=loaded_tok))
    assert len(loaded_prompts) == 2
    assert loaded_prompts[0]["input_ids"].shape == (4,)


def test_beta_report_multi_beta_sweep_mode(
    tmp_path: Path,
) -> None:
    """Verify beta_report writes beta_sweep_results_metrics.json for non-default beta sweeps."""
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
        np.savez(
            beta_dir / "beta_outputs.npz",
            allow_pickle=False,
            raw_gradient_profiles=raw,
            gradient_profile=mean,
            final_logits=rng.standard_normal(size=(4, 32)).astype(np.float32),
        )

    stats = np.asarray([[[4.0, 1.0, 0.2], [2.0, 1.5, 0.1]]] * 4, dtype=np.float64)
    branch_stats = root / "baseline_branch_stats.npz"
    np.savez(
        branch_stats,
        allow_pickle=False,
        statistics=stats,
        definition=np.asarray("frobenius_norm_shapley"),
    )

    rollout_cfg = RolloutConfig(
        sequence_length=seq_len,
        num_layers=2,
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[0.0]], base_scores=[[0.0]]
            ),
        ),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    rollout_path = tmp_path / "rollout.yaml"
    save_config(rollout_path, rollout_cfg)

    sweep_cfg_path = tmp_path / "sweep_intervention.yaml"
    save_config(
        sweep_cfg_path,
        InterventionConfig(
            betas=betas,
            bootstrap_samples=25,
            seed=42,
            sweep=True,
        ),
    )

    beta_report.main(
        root=root,
        intervention_config=sweep_cfg_path,
        baseline_rollout_config=rollout_path,
        branch_stats=branch_stats,
    )

    assert (root / "beta_sweep_results_metrics.json").exists()
    assert not (root / "beta_sweep_results.md").exists()
    assert not (root / "beta_sweep_results.csv").exists()
    assert not (root / "beta_results_metrics.json").exists()
    metrics = json.loads(
        (root / "beta_sweep_results_metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["beta_sweep_trend"] is not None
    assert set(metrics["beta_sweep_trend"]) == {
        "prefix_trend",
        "prefix_trend_ci",
        "recency_trend",
        "recency_trend_ci",
    }


def test_intervention_default_save_path_and_resume_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run single-load intervention via default <save_path>/intervention/ paths and verify resume skip."""
    seq_len = 8
    num_prompts = 2
    model = _tiny_bloom()
    batches = [
        {
            "input_ids": torch.tensor(
                [1 + i, 2 + i, 3 + i, 4 + i, 5 + i, 6 + i, 7 + i, 8 + i]
            ),
            "attention_mask": torch.ones(seq_len, dtype=torch.long),
        }
        for i in range(num_prompts)
    ]

    run_dir = tmp_path / "fineweb-edu" / "256" / "tiny-bloom"
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=num_prompts,
        sequence_length=seq_len,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        intervention_config=InterventionMeasurementConfig(
            num_prompts=num_prompts,
            betas=(0.8, 1.0, 1.2),
        ),
    )

    icfg_path = tmp_path / "intervention.yaml"
    save_config(
        icfg_path,
        InterventionConfig(
            num_prompts=num_prompts,
            betas=(0.8, 1.0, 1.2),
            bootstrap_samples=20,
            tail_fraction=0.25,
            seed=7,
        ),
    )

    rollout_cfg = RolloutConfig(
        sequence_length=seq_len,
        num_layers=2,
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
            content_config=ScalarContentPriorConfig(
                diagonal_scores=[[0.0]], base_scores=[[0.0]]
            ),
        ),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    rollout_path = tmp_path / "rollout.yaml"
    save_config(rollout_path, rollout_cfg)

    load_calls = 0

    def fake_loader(_cfg: EvalConfig, **_kw: object) -> tuple[BloomForCausalLM, object]:
        nonlocal load_calls
        load_calls += 1
        return model, object()

    monkeypatch.setattr(empirical_main, "load_causal_lm", fake_loader)
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _cfg, **_kw: list(batches),
    )

    intervention_dir = run_dir / "intervention"
    assert empirical_main.run_empirical(
        eval_cfg, seed=7, checkpoint_every=1, no_resume=False
    )
    assert load_calls == 1
    assert (intervention_dir / "prompt_manifest.npz").exists()
    assert (intervention_dir / "baseline_branch_stats.npz").exists()
    assert (intervention_dir / "run_meta.json").exists()
    for beta in (0.8, 1.0, 1.2):
        assert (intervention_dir / f"beta_{beta}" / "beta_outputs.npz").exists()
        assert (intervention_dir / f"beta_{beta}" / "run_meta.json").exists()

    assert empirical_main.run_empirical(
        eval_cfg, seed=7, checkpoint_every=1, no_resume=False
    )
    assert load_calls == 1

    beta_report.main(
        root=intervention_dir,
        intervention_config=icfg_path,
        baseline_rollout_config=rollout_path,
    )
    report_path = intervention_dir / "beta_results_metrics.json"
    assert report_path.exists()
    metrics = json.loads(report_path.read_text(encoding="utf-8"))
    assert metrics["bootstrap_samples"] == 20
    assert metrics["tail_fraction"] == 0.25
    assert metrics["seed"] == 7
    assert metrics["betas"] == [0.8, 1.0, 1.2]
