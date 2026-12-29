"""Characterization tests for attention wrappers and RoPE forward-source rollouts."""

from collections.abc import Callable, Iterator
import csv
from pathlib import Path
import signal
from typing import TYPE_CHECKING, Any, cast, override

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
from transformers.models.smollm3.configuration_smollm3 import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM

from src.blankout.evaluate import evaluate_blankout_directory
from src.empirical import main as empirical_main
from src.models.architecture import load_causal_lm, source_attention_wrappers
from src.models.wrap import (
    save_attribution_stats,
    save_wrapper_stats,
    wrap_attention_layers,
)
from src.rollout import (
    approximations,
    main as rollout_cli,
)
from src.rollout.engine import rollout_last_row
from src.rollout.kernel import EmpiricalTransportKernelConfig
from src.rollout.main import RolloutConfig
from src.util.configs import EvalConfig, ForwardMeasurementConfig, HFModelConfig
from src.util.hooks import row_normalize_with_identity
from src.util.pydantic import save_config

if TYPE_CHECKING:
    from types import FrameType


def _tiny_models() -> list[tuple[str, Callable[[], torch.nn.Module]]]:
    return [
        (
            "bloom",
            lambda: BloomForCausalLM(
                BloomConfig(
                    vocab_size=32,
                    hidden_size=16,
                    n_layer=2,
                    n_head=2,
                    pretraining_tp=1,
                    slow_but_exact=False,
                ),
            ),
        ),
        (
            "falcon",
            lambda: FalconForCausalLM(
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
            ),
        ),
        (
            "mpt",
            lambda: MptForCausalLM(
                MptConfig(
                    vocab_size=32,
                    d_model=16,
                    n_heads=2,
                    n_layers=2,
                    expansion_ratio=2,
                    max_seq_len=16,
                ),
            ),
        ),
        (
            "qwen2",
            lambda: Qwen2ForCausalLM(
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
            ),
        ),
        (
            "qwen3",
            lambda: Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=32,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=8,
                    attn_implementation="eager",
                ),
            ),
        ),
        (
            "smollm3",
            lambda: SmolLM3ForCausalLM(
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
                ),
            ),
        ),
    ]


def _make_qwen2_factory() -> tuple[Callable[[], Qwen2ForCausalLM], dict[str, torch.Tensor]]:
    torch.manual_seed(11)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        attn_implementation="eager",
    )
    base_model = Qwen2ForCausalLM(cfg).eval()
    state = {key: value.clone() for key, value in base_model.state_dict().items()}

    def factory() -> Qwen2ForCausalLM:
        model = Qwen2ForCausalLM(cfg).eval()
        model.load_state_dict(state)
        model.requires_grad_(requires_grad=False)
        model.config.use_cache = False
        wrap_attention_layers(model, sequence_length=6)
        return model.eval()

    return factory, state


def test_wrap_attention_layers_preserves_logits_and_saves_stats(tmp_path: Path) -> None:
    """Verify every supported attention wrapper preserves logits and saves QK stats."""
    seq_len = 6
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, seq_len, dtype=torch.long)

    for name, builder in _tiny_models():
        torch.manual_seed(7)
        model = builder().eval()
        with torch.inference_mode():
            expected_logits = model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits

        wrap_attention_layers(model, sequence_length=seq_len)
        with torch.inference_mode():
            wrapped_logits = model(
                input_ids=input_ids, attention_mask=attention_mask, use_cache=False
            ).logits

        torch.testing.assert_close(wrapped_logits, expected_logits, atol=1e-5, rtol=1e-5)

        out_dir = tmp_path / name
        out_dir.mkdir()
        if name in ("bloom", "falcon", "mpt"):
            save_wrapper_stats(model, out_dir, seq_len)
            qk_mean = torch.load(out_dir / "qk_mean.pt", map_location="cpu", weights_only=True)
            qk_var = torch.load(out_dir / "qk_var.pt", map_location="cpu", weights_only=True)
            assert qk_mean.shape == (2, 2, seq_len, seq_len)
            assert qk_var.shape == (2, 2, seq_len, seq_len)
            assert torch.isfinite(qk_mean).all()
            assert torch.isfinite(qk_var).all()
        else:
            _blocks, wrappers = source_attention_wrappers(model)
            assert len(wrappers) == 2
            assert all(not hasattr(wrapper, "qk_sum") for wrapper in wrappers)
            with pytest.raises(TypeError, match="do not collect QK wrapper buffers"):
                save_wrapper_stats(model, out_dir, seq_len)

    attr_dir = tmp_path / "attr"
    attr_dir.mkdir()
    attr = torch.rand(2, seq_len)
    per_head = torch.rand(2, 2, seq_len)
    save_attribution_stats(attr, attr_dir)
    assert (attr_dir / "input_grad_l2_mean.pt").exists()
    assert not (attr_dir / "input_grad_l2_per_head.pt").exists()
    save_attribution_stats(attr, attr_dir, per_head_attribution=per_head)
    assert (attr_dir / "input_grad_l2_per_head.pt").exists()


def test_rope_two_stage_forward_resume_and_cpu_rollout(  # noqa: C901, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RoPE forward stats (default/resume/kernel-only) and unified pure-CPU rollout."""
    seq_len = 6
    factory, _state = _make_qwen2_factory()
    paper_cfg = EvalConfig(
        batch_size=1,
        num_batches=3,
        sequence_length=seq_len,
        save_path=tmp_path / "paper_run",
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
        forward_config=ForwardMeasurementConfig(mode="rope_transport", query_chunk_size=2),
    )
    measured_path = tmp_path / "measured.npy"
    np.save(measured_path, np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64))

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
            empirical_main, "load_causal_lm", lambda _cfg, **_kw: (factory(), object())
        )
        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset", lambda _cfg, _tok: list(batches)
        )

        # 1. Forward pass (4 paper schedules from 1 transport kernel per layer)
        assert empirical_main.run_empirical(
            paper_cfg,
            seed=42,
            checkpoint_every=2,
            no_resume=False,
        )
        fwd_dir = paper_cfg.save_path / "forward"
        fwd_stats_path = fwd_dir / "forward_stats.npz"
        assert fwd_stats_path.exists()
        assert (paper_cfg.save_path / "tokenized_inputs.pt").exists()
        assert not (fwd_dir / "forward_checkpoint.pt").exists()
        with np.load(fwd_stats_path) as fwd_npz:
            fwd_arrays = {key: fwd_npz[key].copy() for key in fwd_npz.files}
        assert not bool(fwd_arrays["kernel_only"])
        assert int(fwd_arrays["sample_count"]) == 3
        for required_key in (
            "mean_transport_kernel",
            "lambdas_relative_norm",
            "lambdas_norm_shapley",
            "mixed_kernel_relative_norm",
            "mixed_kernel_norm_shapley",
            "input_profile_attention_only",
            "input_profile_fixed_half",
            "input_profile_relative_norm",
            "input_profile_norm_shapley",
        ):
            assert required_key in fwd_arrays
        assert "mean_standard_attention" not in fwd_arrays

        paper_dir = tmp_path / "rollout_paper"
        rollout_cli.evaluate_command(
            forward_stats=fwd_stats_path,
            measured_profile=measured_path,
            output_dir=paper_dir,
        )
        with np.load(paper_dir / "rollout_results.npz") as paper_npz:
            paper_arrays = {key: paper_npz[key].copy() for key in paper_npz.files}
        assert int(paper_arrays["sample_count"]) == 3
        for agg in ("joint", "input_average", "mean_field"):
            for variant in ("attention_only", "fixed_half", "relative_norm", "norm_shapley"):
                profile = paper_arrays[f"profile_{agg}_{variant}"]
                assert np.all(np.isfinite(profile))
                assert np.all(profile >= 0.0)
                assert profile.sum() == pytest.approx(1.0, abs=1e-12)
        assert "mean_transport_kernel" not in paper_arrays
        assert np.allclose(
            paper_arrays["profile_norm_shapley"],
            paper_arrays["profile_mean_field_norm_shapley"],
            atol=1e-12,
        )

        expected_sep_adaptive = rollout_last_row(
            np.asarray(fwd_arrays["mean_transport_kernel"], dtype=np.float64),
            lambdas=np.asarray(paper_arrays["lambda_norm_shapley"], dtype=np.float64),
        )
        assert np.allclose(paper_arrays["profile_norm_shapley"], expected_sep_adaptive, atol=1e-12)

        with (paper_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            assert len(list(csv.DictReader(stream))) == 12
        assert (paper_dir / "profile_comparison.pdf").exists()
        assert (paper_dir / "lambda_schedule.pdf").exists()
        assert not (paper_dir / "lambda_schedule.csv").exists()
        assert not (paper_dir / "profile_comparison.png").exists()
        assert not (paper_dir / "lambda_schedule.png").exists()

        approx_rows = approximations.write_approximation_metrics(paper_dir)
        assert len(approx_rows) == 4
        assert (paper_dir / "approximation_metrics.csv").exists()
        mono_csv = tmp_path / "monotonicity.csv"
        rollout_cli.monotonicity_command(profiles=fwd_stats_path, output=mono_csv)
        assert mono_csv.exists()
        blankout_dir = tmp_path / "blankout_compat"
        blankout_dir.mkdir()
        np.savez_compressed(
            blankout_dir / "blankout_profiles.npz",
            blankout_raw=np.ones((2, seq_len), dtype=np.float64),
            probability_gradient_raw=np.ones((2, seq_len), dtype=np.float64),
            input_ids=np.arange(seq_len)[None].repeat(2, axis=0),
            target_ids=np.array([1, 2]),
        )
        blankout_rows = evaluate_blankout_directory(
            blankout_dir,
            paper_dir / "rollout_results.npz",
        )
        assert len(blankout_rows) == 5

        # 3. Checkpoint resume parity: interrupt after batch 1, then resume
        class InterruptAfterFirst(torch.utils.data.IterableDataset[dict[str, torch.Tensor]]):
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
                        cast("Callable[[int, FrameType | None], object]", handler)(signal.SIGINT, None)
                    yield item

        resume_cfg = paper_cfg.model_copy(update={"save_path": tmp_path / "resume_run"})
        resume_dir = resume_cfg.save_path / "forward"
        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, _tok: InterruptAfterFirst(batches),
        )
        assert not empirical_main.run_empirical(
            resume_cfg,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
        )
        assert (resume_dir / "forward_checkpoint.pt").exists()

        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset", lambda _cfg, _tok: list(batches)
        )
        assert empirical_main.run_empirical(
            resume_cfg,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
        )
        assert not (resume_dir / "forward_checkpoint.pt").exists()
        with np.load(resume_dir / "forward_stats.npz") as resume_npz:
            for key, expected_value in fwd_arrays.items():
                if expected_value.dtype.kind in ("U", "S"):
                    assert str(resume_npz[key]) == str(expected_value)
                else:
                    assert np.allclose(resume_npz[key], expected_value, atol=1e-12)

        # 4. Kernel-only mode (and rejection by full rollout CLI)
        kernel_cfg = paper_cfg.model_copy(
            update={
                "save_path": tmp_path / "kernel_run",
                "forward_config": ForwardMeasurementConfig(
                    mode="rope_kernel_only", query_chunk_size=2
                ),
            },
        )
        assert empirical_main.run_empirical(
            kernel_cfg,
            seed=42,
            checkpoint_every=0,
            no_resume=False,
        )
        kernel_stats_path = kernel_cfg.save_path / "forward" / "forward_stats.npz"
        with np.load(kernel_stats_path) as kernel_npz:
            assert bool(kernel_npz["kernel_only"])
            assert np.allclose(
                kernel_npz["mean_transport_kernel"],
                fwd_arrays["mean_transport_kernel"],
                atol=1e-6,
            )
        with pytest.raises(ValueError, match="kernel-only"):
            rollout_cli.evaluate_command(
                forward_stats=kernel_stats_path,
                measured_profile=measured_path,
                output_dir=tmp_path / "kernel_rollout_should_fail",
            )

        # 5. Smoke-test Qwen3 and SmolLM3 forward measurement
        for arch_name, builder in _tiny_models()[-2:]:
            torch.manual_seed(3)
            arch_model: Any = builder().eval()
            arch_model.requires_grad_(requires_grad=False)
            arch_model.config.use_cache = False
            wrap_attention_layers(arch_model, sequence_length=seq_len)
            monkeypatch.setattr(
                empirical_main, "load_causal_lm", lambda _cfg, m=arch_model, **_kw: (m, object())
            )
            arch_cfg = paper_cfg.model_copy(
                update={
                    "num_batches": 1,
                    "save_path": tmp_path / f"smoke_{arch_name}",
                },
            )
            assert empirical_main.run_empirical(
                arch_cfg,
                seed=42,
                checkpoint_every=0,
                no_resume=False,
            )
            assert (arch_cfg.save_path / "forward" / "forward_stats.npz").exists()
    finally:
        assert signal.getsignal(signal.SIGINT) is orig_sigint
        assert signal.getsignal(signal.SIGTERM) is orig_sigterm


def test_gqa_wrappers_and_source_removal_scores() -> None:
    """Verify GQA (num_attention_heads=4, num_kv_heads=2) wrappers preserve logits and score shapes."""
    seq_len = 6
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    attention_mask = torch.ones(1, seq_len, dtype=torch.long)

    gqa_builders: list[Callable[[], torch.nn.Module]] = [
        lambda: Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                attn_implementation="eager",
            ),
        ),
        lambda: Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                attn_implementation="eager",
            ),
        ),
        lambda: SmolLM3ForCausalLM(
            SmolLM3Config(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                no_rope_layers=[0, 1],
                pad_token_id=0,
                attn_implementation="eager",
            ),
        ),
    ]
    for builder in gqa_builders:
        torch.manual_seed(19)
        model: Any = builder().eval()
        with torch.inference_mode():
            ref = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        wrap_attention_layers(model, sequence_length=seq_len)
        for layer in model.model.layers:
            layer.self_attn.capture_source_projection_state = True
        with torch.inference_mode():
            got = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            wrapper = model.model.layers[0].self_attn
            (scores,) = wrapper.value_source_removal_scores(
                [(None, torch.randn(1, seq_len, 32))],
                query_chunk_size=2,
            )
            wrapper.clear_source_projection_state()
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
        assert scores.shape == (1, seq_len, seq_len)
        assert torch.isfinite(scores).all()


def test_row_normalize_with_identity_and_load_eager_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero-row identity fallback and mocked _load_eager_model configuration."""
    raw = torch.tensor([[[1.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 2.0]]])
    normalized = row_normalize_with_identity(raw)
    torch.testing.assert_close(
        normalized,
        torch.tensor([[[0.25, 0.75, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 0.5]]]),
    )

    class _StubTokenizer:
        eos_token = "<eos>"
        pad_token: str | None = None

    captured: dict[str, Any] = {}
    factory, _state = _make_qwen2_factory()

    def fake_model(model_id: str, **kwargs: object) -> Qwen2ForCausalLM:
        captured.update({"model_id": model_id, **kwargs})
        return Qwen2ForCausalLM(factory().config).eval()

    monkeypatch.setattr(
        "src.models.architecture.AutoTokenizer.from_pretrained", lambda *_a, **_k: _StubTokenizer()
    )
    monkeypatch.setattr("src.models.architecture.AutoModelForCausalLM.from_pretrained", fake_model)
    cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=6,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    model, tok = load_causal_lm(cfg, eager_attention=True, wrap_attention=True)
    assert tok.pad_token == "<eos>"
    assert captured["attn_implementation"] == "eager"
    assert captured["dtype"] is torch.bfloat16
    assert model.config.use_cache is False
    assert hasattr(cast("Any", model).model.layers[0].self_attn, "capture_source_projection_state")


def test_rope_rollout_config_and_mismatch_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RopeRolloutConfig defaults, <run_dir> CLI resolution, and mismatch guards."""
    seq_len = 6
    run_dir = tmp_path / "rope_run"
    factory, _state = _make_qwen2_factory()
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=seq_len,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
        forward_config=ForwardMeasurementConfig(mode="rope_transport", query_chunk_size=2),
    )
    eval_path = tmp_path / "eval.yaml"
    measured_path = run_dir / "attribution" / "output_prob_input_grad_l2_mean.npy"
    measured_path.parent.mkdir(parents=True)
    save_config(eval_path, eval_cfg)
    np.save(measured_path, np.linspace(1.0, 6.0, seq_len))

    rollout_cfg = RolloutConfig(
        sequence_length=seq_len,
        num_layers=2,
        model_id="tiny/qwen2",
        kernel_config=EmpiricalTransportKernelConfig(),
    )
    rollout_path = tmp_path / "rollout.yaml"
    save_config(rollout_path, rollout_cfg)

    batches = [
        {
            "input_ids": torch.tensor([1, 2, 3, 4, 5, 6]),
            "attention_mask": torch.ones(seq_len, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([2, 3, 4, 5, 6, 7]),
            "attention_mask": torch.ones(seq_len, dtype=torch.long),
        },
    ]

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        monkeypatch.setattr(
            empirical_main, "load_causal_lm", lambda _cfg, **_kw: (factory(), object())
        )
        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset", lambda _cfg, _tok: list(batches)
        )
        empirical_main.main(
            config_path=eval_path,
            checkpoint_every=0,
        )
    finally:
        assert signal.getsignal(signal.SIGINT) is orig_sigint
        assert signal.getsignal(signal.SIGTERM) is orig_sigterm

    fwd_stats_path = run_dir / "forward" / "forward_stats.npz"
    assert fwd_stats_path.exists()

    rollout_cli.evaluate_command(rollout_config=rollout_path, run_dir=run_dir)
    default_out = run_dir / "rollout"
    assert (default_out / "rollout_results.npz").exists()
    with np.load(default_out / "rollout_results.npz") as archive:
        assert int(archive["sample_count"]) == 2

    bad_len_path = tmp_path / "bad_len.yaml"
    save_config(bad_len_path, rollout_cfg.model_copy(update={"sequence_length": 12}))
    with pytest.raises(ValueError, match="sequence lengths differ"):
        rollout_cli.evaluate_command(rollout_config=bad_len_path, run_dir=run_dir)

    bad_model_path = tmp_path / "bad_model.yaml"
    save_config(bad_model_path, rollout_cfg.model_copy(update={"model_id": "other/model"}))
    with pytest.raises(ValueError, match="model IDs differ"):
        rollout_cli.evaluate_command(rollout_config=bad_model_path, run_dir=run_dir)

    bad_layers_path = tmp_path / "bad_layers.yaml"
    save_config(bad_layers_path, rollout_cfg.model_copy(update={"num_layers": 99}))
    with pytest.raises(ValueError, match="expects 99 layers, forward stats have 2"):
        rollout_cli.evaluate_command(rollout_config=bad_layers_path, run_dir=run_dir)

    with pytest.raises(ValueError, match="Provide run_dir or --output-dir"):
        rollout_cli.evaluate_command(
            forward_stats=fwd_stats_path,
            rollout_config=rollout_path,
            measured_profile=measured_path,
        )
