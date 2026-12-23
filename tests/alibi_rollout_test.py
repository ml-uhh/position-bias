"""Characterization tests for ALiBi rollout math and three-norm lambda measurement."""

import csv
import json
from pathlib import Path
import signal
from typing import TYPE_CHECKING, Any, cast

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
)

from src.empirical import alibi as alibi_empirical
from src.intervention.beta_report import _load_base_config
from src.metrics.metrics import compute_lambda_variants, normalized_wasserstein_1
from src.models.architecture import architecture_layers
from src.rollout import alibi as alibi_three_norm
from src.rollout.attention import AttentionConfig, aggregate_measured_attention
from src.rollout.content_prior import (
    ContentPriorConfig,
    _load_attention_heatmap,
    _load_attention_probabilities,
    make_content_prior,
    make_measured_attention,
)
from src.rollout.lambda_schedule import (
    ConstantLambdaScheduleConfig,
    CustomLambdaScheduleConfig,
    PowerDecayLambdaScheduleConfig,
    make_lambda_schedule,
)
from src.rollout.main import (
    ModelConfig,
    compute_model_results,
    main as rollout_main,
    rollout_last_row,
    rollout_last_rows,
)
from src.rollout.mask import MaskConfig, make_mask
from src.rollout.positional_encoding import compute_alibi_scores
from src.util.configs import EvalConfig, HFModelConfig
from src.util.profiles import load_measured_profile, normalize_profile
from src.util.pydantic import load_config, save_config

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType


def _tiny_bloom() -> BloomForCausalLM:
    torch.manual_seed(0)
    return BloomForCausalLM(
        BloomConfig(
            vocab_size=32,
            hidden_size=16,
            n_layer=3,
            n_head=2,
            pretraining_tp=1,
            slow_but_exact=False,
        ),
    ).eval()


def _tiny_falcon() -> FalconForCausalLM:
    torch.manual_seed(0)
    return FalconForCausalLM(
        FalconConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            alibi=True,
            new_decoder_architecture=False,
            parallel_attn=False,
            multi_query=False,
        ),
    ).eval()


def _tiny_mpt() -> MptForCausalLM:
    torch.manual_seed(0)
    return MptForCausalLM(
        MptConfig(
            vocab_size=32,
            d_model=16,
            n_heads=2,
            n_layers=2,
            expansion_ratio=2,
            max_seq_len=16,
        ),
    ).eval()


def _make_rollout_config(
    *,
    sequence_length: int = 6,
    num_layers: int = 3,
    lambdas: list[float] | None = None,
    save_dir: Path | None = None,
) -> ModelConfig:
    schedule = (
        CustomLambdaScheduleConfig(lambdas_custom=lambdas)
        if lambdas is not None
        else ConstantLambdaScheduleConfig(lambda_const=0.5)
    )
    return ModelConfig(
        sequence_length=sequence_length,
        num_layers=num_layers,
        attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
        content_config=ContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
        lambda_schedule_config=schedule,
        save_dir=save_dir,
    )


def _assert_causal_row_stochastic(matrix: np.ndarray) -> None:
    assert np.all(np.isfinite(matrix))
    assert np.min(matrix) >= -1e-12
    assert np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6)
    upper = np.triu(np.ones_like(matrix, dtype=bool), k=1)
    assert np.max(np.abs(matrix[upper])) <= 1e-12


def test_masks_and_alibi_scores() -> None:
    """Verify causal, full, and sliding-window masks and ALiBi positional biases."""
    causal = make_mask(MaskConfig(mask_type="causal"), sequence_length=4)
    expected_causal = np.tril(np.ones((4, 4), dtype=bool))
    assert np.array_equal(causal, expected_causal)

    full = make_mask(MaskConfig(mask_type="full"), sequence_length=4)
    assert np.array_equal(full, np.ones((4, 4), dtype=bool))

    window = make_mask(MaskConfig(mask_type="sliding_window", window_size=2), sequence_length=4)
    expected_window = np.array(
        [
            [True, False, False, False],
            [True, True, False, False],
            [False, True, True, False],
            [False, False, True, True],
        ],
    )
    assert np.array_equal(window, expected_window)

    scores = compute_alibi_scores(alpha=0.5, mask=causal)
    assert np.allclose(np.diag(scores), 0.0)
    assert np.allclose(scores[3, :4], np.array([-1.5, -1.0, -0.5, 0.0]))
    assert np.all(scores[~causal] == -1e30)


def test_lambda_schedules_content_priors_and_rollout_cli(tmp_path: Path) -> None:
    """Verify lambda schedules, all content prior modes, and rollout CLI outputs."""
    const = make_lambda_schedule(ConstantLambdaScheduleConfig(lambda_const=0.3), num_layers=3)
    assert np.allclose(const, np.array([0.3, 0.3, 0.3]))

    decay = make_lambda_schedule(
        PowerDecayLambdaScheduleConfig(lambda_0=1.0, beta=1.0), num_layers=3
    )
    assert np.allclose(decay, np.array([1.0, 0.5, 1.0 / 3.0]))

    custom = make_lambda_schedule(
        CustomLambdaScheduleConfig(lambdas_custom=[-0.2, 0.4, 1.5]), num_layers=3
    )
    assert np.allclose(custom, np.array([0.0, 0.4, 1.0]))

    seq_len = 4
    num_heads = 2
    scalar_cfg = ContentPriorConfig(diagonal_scores=[[1.0, 2.0]], base_scores=[[0.5, 0.0]])
    scalar_prior = make_content_prior(
        scalar_cfg, sequence_length=seq_len, layer_idx=0, num_heads=num_heads
    )
    assert scalar_prior.shape == (num_heads, seq_len, seq_len)
    assert scalar_prior[0, 0, 0] == pytest.approx(1.5)
    assert scalar_prior[0, 1, 0] == pytest.approx(0.5)
    assert scalar_prior[1, 0, 0] == pytest.approx(2.0)

    heatmap_dir = tmp_path / "heatmaps"
    (heatmap_dir / str(seq_len)).mkdir(parents=True)
    qk = torch.randn(2, num_heads, seq_len, seq_len)
    torch.save(qk, heatmap_dir / str(seq_len) / "qk_mean.pt")
    probs_dir = tmp_path / "probs"
    (probs_dir / str(seq_len)).mkdir(parents=True)
    causal = make_mask(MaskConfig(mask_type="causal"), sequence_length=seq_len)
    raw = np.tril(np.ones((num_heads, seq_len, seq_len), dtype=np.float32))
    raw = raw / raw.sum(axis=-1, keepdims=True)
    torch.save(
        torch.from_numpy(raw).unsqueeze(0).repeat(2, 1, 1, 1),
        probs_dir / str(seq_len) / "attention_probs_mean.pt",
    )

    try:
        hm_cfg = ContentPriorConfig(attention_heatmap_path=heatmap_dir)
        hm_prior = make_content_prior(
            hm_cfg, sequence_length=seq_len, layer_idx=1, num_heads=num_heads
        )
        assert np.allclose(hm_prior, qk[1].numpy(), atol=1e-6)

        pr_cfg = ContentPriorConfig(attention_probs_path=probs_dir)
        measured_attn = make_measured_attention(
            pr_cfg, layer_idx=0, sequence_length=seq_len, num_heads=num_heads
        )
        assert measured_attn is not None
        agg = aggregate_measured_attention(
            AttentionConfig(num_heads=num_heads, alibi_slopes=[[0.5, 0.25]]),
            head_attention=measured_attn,
            mask=causal,
            layer_index=0,
        )
        _assert_causal_row_stochastic(agg)
    finally:
        _load_attention_heatmap.cache_clear()
        _load_attention_probabilities.cache_clear()

    save_dir = tmp_path / "rollout_out"
    config_path = tmp_path / "rollout.yaml"
    cfg = _make_rollout_config(
        sequence_length=6, num_layers=3, lambdas=[0.2, 0.5, 0.8], save_dir=save_dir
    )
    save_config(config_path, cfg)
    rollout_main(config_path)

    rollout_matrix = np.load(save_dir / "rollout_matrix.npy")
    per_layer = np.load(save_dir / "per_layer_distributions.npy")
    _assert_causal_row_stochastic(rollout_matrix)
    assert per_layer.shape == (3, 6)
    assert np.allclose(per_layer[-1], rollout_matrix[-1], atol=1e-12)
    for expected in (
        save_dir / "lambda_schedule.pdf",
        save_dir / "lambda_schedule.csv",
        save_dir / "last_row_distribution.pdf",
        save_dir / "last_row_distribution.csv",
    ):
        assert expected.exists()


def test_real_alibi_config_produces_valid_rollout() -> None:
    """Load the committed Falcon-RW-7B ALiBi config and verify rollout invariants."""
    config = load_config(Path("config/rollout/alibi/256/falcon-rw-7b.yaml"), ModelConfig)
    results = compute_model_results(config)
    assert len(results.attention_scores_list) == 36
    assert results.scores_product.shape == (256, 256)
    for attention in results.attention_scores_list:
        assert attention.shape == (256, 256)
        _assert_causal_row_stochastic(attention)
    _assert_causal_row_stochastic(results.scores_product)


def test_three_norm_lambda_formulas_and_last_row_rollout() -> None:
    """Check closed-form three-norm lambda formulas and factorized rollout parity."""
    residual = torch.tensor([[[3.0, 0.0], [0.0, 4.0]]])
    attention = torch.tensor([[[0.0, 4.0], [3.0, 0.0]]])
    original, seq_tn, tok_tn, ratio_mean = compute_lambda_variants(residual, attention)

    r_frob = np.sqrt(25.0)
    a_frob = np.sqrt(25.0)
    c_frob = np.sqrt(9.0 + 16.0 + 9.0 + 16.0)
    assert original.item() == pytest.approx(a_frob / (r_frob + a_frob))
    assert seq_tn.item() == pytest.approx((c_frob + a_frob - r_frob) / (2.0 * c_frob))

    tok0 = (5.0 + 4.0 - 3.0) / (2.0 * 5.0)
    tok1 = (5.0 + 3.0 - 4.0) / (2.0 * 5.0)
    assert tok_tn.item() == pytest.approx(0.5 * (tok0 + tok1))
    assert ratio_mean.item() == pytest.approx((5.0 + 3.5 - 3.5) / (2.0 * 5.0))

    zeros = torch.zeros(1, 2, 2)
    _, seq_z, tok_z, ratio_z = compute_lambda_variants(zeros, zeros)
    assert seq_z.item() == pytest.approx(0.5)
    assert tok_z.item() == pytest.approx(0.5)
    assert ratio_z.item() == pytest.approx(0.5)

    lambdas = [0.25, 0.5, 0.75]
    config = _make_rollout_config(sequence_length=6, num_layers=3, lambdas=lambdas)
    results = compute_model_results(config)
    attn = torch.from_numpy(np.stack(results.attention_scores_list)).double()
    last_row = rollout_last_row(attn, torch.tensor(lambdas, dtype=torch.float64))
    batch_rows = rollout_last_rows(
        attn,
        torch.tensor([lambdas, [1.0, 1.0, 1.0]], dtype=torch.float64),
    )
    expected = results.scores_product[-1]
    assert np.allclose(last_row.numpy(), expected, atol=1e-12)
    assert np.allclose(batch_rows[0].numpy(), expected, atol=1e-12)


def test_alibi_two_stage_empirical_resume_and_cpu_rollout(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test ALiBi hook capture, checkpoint resume, and pure-CPU rollout modes."""
    for model in (_tiny_bloom(), _tiny_falcon(), _tiny_mpt()):
        layers, attn_modules = architecture_layers(model)
        handles, residuals, attn_outputs = alibi_empirical._register_hooks(layers, attn_modules)
        try:
            with torch.inference_mode():
                model(
                    input_ids=torch.tensor([[1, 2, 3, 4]]),
                    attention_mask=torch.ones(1, 4, dtype=torch.long),
                )
            assert all(t is not None for t in residuals)
            assert all(t is not None for t in attn_outputs)
        finally:
            for handle in handles:
                handle.remove()

    run_dir = tmp_path / "alibi_run"
    model = _tiny_bloom()
    seq_len = 6
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=3,
        sequence_length=seq_len,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
    )
    eval_path = tmp_path / "eval.yaml"
    rollout_path = tmp_path / "rollout.yaml"
    measured_path = run_dir / "attribution" / "output_prob_input_grad_l2_mean.npy"
    measured_path.parent.mkdir(parents=True)
    save_config(eval_path, eval_cfg)
    save_config(
        rollout_path,
        _make_rollout_config(sequence_length=seq_len, num_layers=3, lambdas=[0.2, 0.4, 0.6]),
    )
    measured_raw = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    np.save(measured_path, measured_raw)
    assert np.allclose(load_measured_profile(measured_path, -1), normalize_profile(measured_raw))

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
        monkeypatch.setattr(alibi_empirical, "load_causal_lm", lambda _cfg: (model, object()))
        monkeypatch.setattr(alibi_empirical, "setup_dataloader", lambda _cfg, _tok: list(batches))

        # Default output path: <cfg.save_path>/forward/alibi_forward_stats.npz
        forward_dir = run_dir / "forward"
        alibi_empirical.main(
            config_path=eval_path,
            num_batches=3,
            checkpoint_every=2,
        )
        stats_path = forward_dir / "alibi_forward_stats.npz"
        assert stats_path.exists()
        assert not (forward_dir / "alibi_forward_checkpoint.pt").exists()
        with np.load(stats_path) as stats_npz:
            stats_arrays = {key: stats_npz[key].copy() for key in stats_npz.files}
        assert int(stats_arrays["sample_count"]) == 3
        assert stats_arrays["lambdas_three_norm_frobenius"].shape == (3, 3)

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

        resume_dir = tmp_path / "forward_resume"
        monkeypatch.setattr(
            alibi_empirical, "setup_dataloader", lambda _cfg, _tok: InterruptAfterFirst(batches)
        )
        alibi_empirical.main(
            config_path=eval_path,
            output_dir=resume_dir,
            num_batches=3,
            checkpoint_every=1,
        )
        assert (resume_dir / "alibi_forward_checkpoint.pt").exists()

        monkeypatch.setattr(alibi_empirical, "setup_dataloader", lambda _cfg, _tok: list(batches))
        alibi_empirical.main(
            config_path=eval_path,
            output_dir=resume_dir,
            num_batches=3,
            checkpoint_every=1,
        )
        assert not (resume_dir / "alibi_forward_checkpoint.pt").exists()
        with np.load(resume_dir / "alibi_forward_stats.npz") as resume_npz:
            for key, expected_value in stats_arrays.items():
                if expected_value.dtype.kind in ("U", "S"):
                    assert str(resume_npz[key]) == str(expected_value)
                else:
                    assert np.allclose(resume_npz[key], expected_value, atol=1e-12)
    finally:
        signal.signal(signal.SIGINT, orig_sigint)
        signal.signal(signal.SIGTERM, orig_sigterm)

    # 2-arg pure-CPU rollout: <rollout_config> <run_dir> -> <run_dir>/rollout
    full_dir = run_dir / "rollout"
    alibi_three_norm.main(rollout_config=rollout_path, run_dir=run_dir)

    with np.load(full_dir / "alibi_three_norm_results.npz") as archive:
        measured = archive["measured"]
        adaptive = archive["profile_three_norm_frobenius"]
        assert measured.shape == (seq_len,)
        assert archive["lambda_three_norm_frobenius"].shape == (3,)
        assert archive["lambda_ci95_three_norm_frobenius"].shape == (3,)

    summary: dict[str, Any] = json.loads((full_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["num_samples"] == 3
    with (full_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["variant"]: row for row in csv.DictReader(stream)}
    assert float(rows["three_norm_frobenius"]["wasserstein_normalized"]) == pytest.approx(
        normalized_wasserstein_1(measured, adaptive),
        abs=1e-12,
    )
    with (full_dir / "approximation_metrics.csv").open(encoding="utf-8", newline="") as stream:
        approx = {
            row["comparison"]: float(row["wasserstein_normalized"])
            for row in csv.DictReader(stream)
        }
    assert approx["joint_vs_mean_field"] == pytest.approx(0.0)
    assert approx["input_vs_joint"] == pytest.approx(approx["input_vs_mean_field"])
    for fname in (
        "profile_comparison.png",
        "profile_comparison.pdf",
        "lambda_schedules.png",
        "lambda_schedules.pdf",
    ):
        assert (full_dir / fname).exists()

    approx_dir = tmp_path / "approx_out"
    alibi_three_norm.main(
        rollout_config=rollout_path,
        run_dir=run_dir,
        output_dir=approx_dir,
        approximation_only=True,
    )
    assert (approx_dir / "approximation_results.npz").exists()
    assert (approx_dir / "approximation_metrics.csv").exists()
    approx_summary = json.loads(
        (approx_dir / "approximation_summary.json").read_text(encoding="utf-8")
    )
    assert approx_summary["num_samples"] == 3
    assert approx_summary["metrics"]["input_vs_joint"] == pytest.approx(
        approx["input_vs_joint"], abs=1e-12
    )

    # Verify beta_report loads committed dataset-agnostic ALiBi rollout configs cleanly
    loaded_mpt = _load_base_config(Path("config/rollout/alibi/256/mpt-7b.yaml"))
    assert loaded_mpt.num_layers == 32


def test_compute_model_results_with_measured_probs_head_weights_and_temperature(
    tmp_path: Path,
) -> None:
    """Verify compute_model_results with attention_probs_path, head_weights, and temperature."""
    seq_len = 4
    probs_dir = tmp_path / "probs"
    (probs_dir / str(seq_len)).mkdir(parents=True)
    head0 = np.tril(np.ones((seq_len, seq_len), dtype=np.float64))
    head0 /= head0.sum(axis=-1, keepdims=True)
    head1 = np.eye(seq_len, dtype=np.float64)
    per_layer = np.stack([np.stack([head0, head1])] * 2).astype(np.float32)
    torch.save(torch.from_numpy(per_layer), probs_dir / str(seq_len) / "attention_probs_mean.pt")

    try:
        measured_cfg = ModelConfig(
            sequence_length=seq_len,
            num_layers=2,
            attention_config=AttentionConfig(
                num_heads=2,
                alibi_slopes=[[0.5, 0.25]],
                head_weights=[[0.2, 0.8]],
                softmax_temperature=0.5,
            ),
            content_config=ContentPriorConfig(attention_probs_path=probs_dir),
            lambda_schedule_config=ConstantLambdaScheduleConfig(lambda_const=0.5),
        )
        results = compute_model_results(measured_cfg)
        expected_layer = 0.2 * head0 + 0.8 * head1
        assert np.allclose(results.attention_scores_list[0], expected_layer, atol=1e-6)
        _assert_causal_row_stochastic(results.scores_product)
    finally:
        _load_attention_probabilities.cache_clear()

    scalar_cfg = ModelConfig(
        sequence_length=seq_len,
        num_layers=2,
        attention_config=AttentionConfig(
            num_heads=2,
            alibi_slopes=[[0.5, 0.25]],
            head_weights=[[0.25, 0.75]],
            softmax_temperature=0.5,
        ),
        content_config=ContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
        lambda_schedule_config=ConstantLambdaScheduleConfig(lambda_const=0.5),
    )
    scalar_results = compute_model_results(scalar_cfg)
    _assert_causal_row_stochastic(scalar_results.scores_product)


def test_alibi_three_norm_attention_kernel_pt_and_model_id_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --attention-kernel (4D .pt averaging) and --model-id override paths."""
    seq_len = 6
    base = torch.tril(torch.ones(seq_len, seq_len))
    base = base / base.sum(dim=-1, keepdim=True)
    kernel_4d = base.unsqueeze(0).unsqueeze(0).repeat(3, 2, 1, 1)
    kernel_path = tmp_path / "kernel.pt"
    torch.save(kernel_4d, kernel_path)
    loaded_3d = alibi_three_norm._load_attention(kernel_path, seq_len)
    assert loaded_3d.shape == (3, seq_len, seq_len)

    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=seq_len,
        hf_model_config=HFModelConfig(model_id="original/id"),
    )
    eval_path = tmp_path / "eval.yaml"
    measured_path = tmp_path / "measured.npy"
    save_config(eval_path, eval_cfg)
    np.save(measured_path, np.ones(seq_len, dtype=np.float64))

    seen_model_ids: list[str] = []
    model = _tiny_bloom()

    def fake_load_model(cfg: EvalConfig) -> tuple[BloomForCausalLM, object]:
        seen_model_ids.append(cfg.hf_model_config.model_id)
        return model, object()

    batches = [
        {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
            "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
        }
    ]
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        monkeypatch.setattr(alibi_empirical, "load_causal_lm", fake_load_model)
        monkeypatch.setattr(alibi_empirical, "setup_dataloader", lambda _cfg, _tok: list(batches))

        forward_dir = tmp_path / "forward_override"
        alibi_empirical.main(
            config_path=eval_path,
            output_dir=forward_dir,
            model_id="custom/override-id",
            checkpoint_every=0,
        )
    finally:
        signal.signal(signal.SIGINT, orig_sigint)
        signal.signal(signal.SIGTERM, orig_sigterm)
    assert seen_model_ids == ["custom/override-id"]

    out_dir = tmp_path / "kernel_pt_out"
    alibi_three_norm.main(
        forward_stats=forward_dir / "alibi_forward_stats.npz",
        attention_kernel=kernel_path,
        measured_profile=measured_path,
        output_dir=out_dir,
    )
    assert (out_dir / "alibi_three_norm_results.npz").exists()
