"""Numerical and pipeline tests for RoPE kernel-only monotonicity evaluation."""

from collections.abc import Iterator
import csv
from pathlib import Path
import signal
from typing import TYPE_CHECKING, cast, override

import numpy as np
import pytest
import torch
from transformers import (
    PreTrainedModel,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.models.smollm3.configuration_smollm3 import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM

from src.empirical import main as empirical_main
from src.models.wrap import wrap_attention_layers
from src.rollout.main import monotonicity_command
from src.util.checkpoint import atomic_write_csv
from src.util.configs import EvalConfig, ForwardMeasurementConfig, HFModelConfig
from src.util.provenance import read_provenance_metadata
from src.util.pydantic import load_config
from src.visualization.render import (
    PaperModelMetadata,
    PaperRenderConfig,
    render_monotonicity_table,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType

ROPE_ARCH_NAMES = ("qwen2", "qwen3", "smollm3")

EXPECTED_KERNEL_ONLY_KEYS = {
    "model_id",
    "sequence_length",
    "num_layers",
    "sample_count",
    "batches_processed",
    "kernel_only",
    "mean_transport_kernel",
}

EXPECTED_ROPE_MONOTONICITY: dict[str, dict[str, float | int]] = {
    "qwen2": {
        "triple_count": 180,
        "literal_violation_rate": 0.16666666666666666,
        "literal_conditional_mean": 0.006426588942607244,
        "literal_unconditional_mean": 0.0010710981571012074,
        "threshold_violation_rate": 0.03333333333333333,
        "threshold_conditional_mean": 0.032132877657810845,
        "threshold_unconditional_mean": 0.0010710959219270282,
        "max_gap": 0.05239994078874588,
    },
    "qwen3": {
        "triple_count": 180,
        "literal_violation_rate": 0.2722222222222222,
        "literal_conditional_mean": 0.060588243588501095,
        "literal_unconditional_mean": 0.016493466310203077,
        "threshold_violation_rate": 0.10555555555555556,
        "threshold_conditional_mean": 0.15625384528385966,
        "threshold_unconditional_mean": 0.01649346144662963,
        "max_gap": 0.2754574120044708,
    },
    "smollm3": {
        "triple_count": 180,
        "literal_violation_rate": 0.25555555555555554,
        "literal_conditional_mean": 0.019103110484454944,
        "literal_unconditional_mean": 0.004881906012694041,
        "threshold_violation_rate": 0.05,
        "threshold_conditional_mean": 0.0976380349861251,
        "threshold_unconditional_mean": 0.004881901749306255,
        "max_gap": 0.1936405897140503,
    },
}


def _build_rope_model(arch_name: str) -> PreTrainedModel:
    torch.manual_seed(29)
    model: PreTrainedModel
    match arch_name:
        case "qwen2":
            model = Qwen2ForCausalLM(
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
            )
        case "qwen3":
            model = Qwen3ForCausalLM(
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
            )
        case "smollm3":
            model = SmolLM3ForCausalLM(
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
            )
        case _:
            raise ValueError(f"Unknown RoPE test architecture: {arch_name}")
    model = model.eval()
    model.requires_grad_(requires_grad=False)
    model.config.use_cache = False
    wrap_attention_layers(model)
    return model


def _sample_items() -> list[dict[str, torch.Tensor]]:
    return [
        {
            "input_ids": torch.tensor([1, 2, 3, 4, 5, 6]),
            "attention_mask": torch.ones(6, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([2, 3, 4, 5, 6, 7]),
            "attention_mask": torch.ones(6, dtype=torch.long),
        },
    ]


def _assert_causal_row_stochastic(kernels: np.ndarray) -> None:
    assert kernels.ndim == 3
    assert np.all(np.isfinite(kernels))
    assert np.min(kernels) >= -1e-12
    assert np.allclose(kernels.sum(axis=-1), 1.0, atol=1e-6)
    upper = np.triu(np.ones(kernels.shape[-2:], dtype=bool), k=1)
    assert np.max(np.abs(kernels[:, upper])) <= 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("arch_name", ROPE_ARCH_NAMES)
def test_rope_kernel_only_matches_transport_and_monotonicity(
    arch_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify rope_kernel_only outputs match rope_transport kernels and expected monotonicity metrics."""
    model = _build_rope_model(arch_name)
    items = _sample_items()
    run_dir = tmp_path / "results" / "fineweb-edu" / "256" / arch_name

    monkeypatch.setattr(
        empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
    )
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _cfg, **_kw: list(items),
    )

    transport_cfg = EvalConfig(
        batch_size=1,
        num_batches=len(items),
        sequence_length=6,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
        forward_config=ForwardMeasurementConfig(
            mode="rope_transport", query_chunk_size=2
        ),
    )
    kernel_cfg = EvalConfig(
        batch_size=1,
        num_batches=len(items),
        sequence_length=6,
        save_path=run_dir / "monotonicity",
        hf_model_config=HFModelConfig(model_id=f"tiny/{arch_name}"),
        forward_config=ForwardMeasurementConfig(
            mode="rope_kernel_only", query_chunk_size=2
        ),
    )

    assert empirical_main.run_empirical(
        transport_cfg, seed=42, checkpoint_every=0, no_resume=True
    )
    assert empirical_main.run_empirical(
        kernel_cfg, seed=42, checkpoint_every=0, no_resume=True
    )

    kernel_forward_dir = run_dir / "monotonicity" / "forward"
    kernel_stats_path = kernel_forward_dir / "forward_stats.npz"
    meta = read_provenance_metadata(kernel_forward_dir / "run_meta.json")
    assert meta.stage == "forward"
    assert meta.completed is True
    assert meta.sample_count == len(items)
    assert meta.details["mode"] == "rope_kernel_only"

    with (
        np.load(
            run_dir / "forward" / "forward_stats.npz", allow_pickle=False
        ) as transport_npz,
        np.load(kernel_stats_path, allow_pickle=False) as kernel_npz,
    ):
        assert set(kernel_npz.files) == EXPECTED_KERNEL_ONLY_KEYS
        assert bool(kernel_npz["kernel_only"]) is True
        assert int(kernel_npz["sample_count"]) == len(items)
        assert int(kernel_npz["batches_processed"]) == len(items)
        kernel_array = kernel_npz["mean_transport_kernel"]
        _assert_causal_row_stochastic(kernel_array)
        assert np.array_equal(kernel_array, transport_npz["mean_transport_kernel"])

    mono_csv = run_dir / "monotonicity" / "monotonicity.csv"
    monotonicity_command(profiles=kernel_stats_path, output=mono_csv)
    assert mono_csv.exists()
    with mono_csv.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    aggregate = rows[-1]
    assert aggregate["layer"] == "all"
    expected = EXPECTED_ROPE_MONOTONICITY[arch_name]
    assert int(aggregate["triple_count"]) == int(expected["triple_count"])
    for key in (
        "literal_violation_rate",
        "literal_conditional_mean",
        "literal_unconditional_mean",
        "threshold_violation_rate",
        "threshold_conditional_mean",
        "threshold_unconditional_mean",
        "max_gap",
    ):
        assert np.isclose(
            float(aggregate[key]), float(expected[key]), atol=1e-12, rtol=0.0
        )


@pytest.mark.slow
def test_rope_kernel_only_checkpoint_resume_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SIGINT checkpointing and resume produce bit-identical kernel-only archives."""
    model = _build_rope_model("qwen2")
    items = _sample_items()
    full_cfg = EvalConfig(
        batch_size=1,
        num_batches=len(items),
        sequence_length=6,
        save_path=tmp_path / "full" / "monotonicity",
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
        forward_config=ForwardMeasurementConfig(
            mode="rope_kernel_only", query_chunk_size=2
        ),
    )
    resume_cfg = full_cfg.model_copy(
        update={"save_path": tmp_path / "resume" / "monotonicity"}
    )

    class _InterruptAfterFirst(
        torch.utils.data.IterableDataset[dict[str, torch.Tensor]]
    ):
        def __init__(self, dataset_items: list[dict[str, torch.Tensor]]) -> None:
            super().__init__()
            self._items = dataset_items

        @override
        def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
            for index, item in enumerate(self._items, start=1):
                if index == 1:
                    handler = signal.getsignal(signal.SIGINT)
                    assert callable(handler)
                    assert not isinstance(handler, int)
                    cast("Callable[[int, FrameType | None], object]", handler)(
                        signal.SIGINT, None
                    )
                yield item

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        monkeypatch.setattr(
            empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
        )
        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: list(items),
        )
        assert empirical_main.run_empirical(
            full_cfg, seed=42, checkpoint_every=1, no_resume=True
        )

        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: _InterruptAfterFirst(items),
        )
        assert not empirical_main.run_empirical(
            resume_cfg,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
        )
        assert (resume_cfg.save_path / "forward" / "forward_checkpoint.pt").exists()

        monkeypatch.setattr(
            "src.util.execution.load_wrapped_dataset",
            lambda _cfg, **_kw: list(items),
        )
        assert empirical_main.run_empirical(
            resume_cfg,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
        )
        assert not (resume_cfg.save_path / "forward" / "forward_checkpoint.pt").exists()
    finally:
        assert signal.getsignal(signal.SIGINT) is orig_sigint
        assert signal.getsignal(signal.SIGTERM) is orig_sigterm

    with (
        np.load(
            full_cfg.save_path / "forward" / "forward_stats.npz", allow_pickle=False
        ) as full_npz,
        np.load(
            resume_cfg.save_path / "forward" / "forward_stats.npz",
            allow_pickle=False,
        ) as resume_npz,
    ):
        assert set(full_npz.files) == set(resume_npz.files)
        for key in full_npz.files:
            if full_npz[key].dtype.kind in ("U", "S"):
                assert str(full_npz[key]) == str(resume_npz[key])
            else:
                assert np.array_equal(full_npz[key], resume_npz[key])


def test_render_monotonicity_table_reads_canonical_path(tmp_path: Path) -> None:
    """Verify render_monotonicity_table reads monotonicity/monotonicity.csv for ALiBi and RoPE."""
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "paper_outputs"
    for model, rate, cond, uncond in (
        ("falcon-rw-7b", 0.0, 0.0, 0.0),
        ("qwen2.5-7b", 0.0042, 8.3e-5, 3.5e-7),
    ):
        atomic_write_csv(
            results_dir
            / "fineweb-edu"
            / "256"
            / model
            / "monotonicity"
            / "monotonicity.csv",
            [
                {
                    "layer": "all",
                    "threshold_violation_rate": rate,
                    "threshold_conditional_mean": cond,
                    "threshold_unconditional_mean": uncond,
                },
            ],
        )
    atomic_write_csv(
        results_dir
        / "fineweb-edu"
        / "256"
        / "qwen2.5-7b"
        / "monotonicity"
        / "samples-10000"
        / "monotonicity.csv",
        [
            {
                "layer": "all",
                "threshold_violation_rate": 0.99,
                "threshold_conditional_mean": 0.99,
                "threshold_unconditional_mean": 0.99,
            },
        ],
    )

    render_cfg = PaperRenderConfig(
        models={
            "falcon-rw-7b": PaperModelMetadata(
                family="alibi", parameters="7B", depth=36
            ),
            "qwen2.5-7b": PaperModelMetadata(family="rope", parameters="7B", depth=28),
        },
        main_datasets=["fineweb-edu"],
        context_datasets=[],
        intervention_models=[],
        intervention_betas=(),
    )
    render_monotonicity_table(
        render_cfg, results_dir=results_dir, output_dir=output_dir
    )

    with (output_dir / "tables" / "monotonicity.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = {row["model"]: row for row in csv.DictReader(stream)}
    assert set(rows) == {"falcon-rw-7b", "qwen2.5-7b"}
    assert float(rows["falcon-rw-7b"]["violation_rate"]) == pytest.approx(
        0.0, abs=1e-12
    )
    assert float(rows["qwen2.5-7b"]["violation_rate"]) == pytest.approx(
        0.0042, abs=1e-12
    )
    assert float(rows["qwen2.5-7b"]["conditional_shortfall"]) == pytest.approx(
        8.3e-5, abs=1e-12
    )
    assert float(rows["qwen2.5-7b"]["unconditional_shortfall"]) == pytest.approx(
        3.5e-7, abs=1e-12
    )


def test_rope_monotonicity_configs_match_paired_main_configs() -> None:
    """Verify all 15 RoPE monotonicity configs mirror their paired main 256-token configs."""
    mono_paths = sorted(Path("config/empirical/rope").rglob("monotonicity/*.yaml"))
    assert len(mono_paths) == 15
    for mono_path in mono_paths:
        dataset = mono_path.parts[3]
        model_name = mono_path.stem
        main_path = (
            Path("config/empirical/rope") / dataset / "256" / f"{model_name}.yaml"
        )
        assert main_path.is_file()
        mono_cfg = load_config(mono_path, EvalConfig)
        main_cfg = load_config(main_path, EvalConfig)
        assert mono_cfg.num_batches == 10000
        assert (
            mono_cfg.save_path
            == Path("results") / dataset / "256" / model_name / "monotonicity"
        )
        assert mono_cfg.hf_model_config == main_cfg.hf_model_config
        assert mono_cfg.dataset_config == main_cfg.dataset_config
        assert mono_cfg.sequence_length == main_cfg.sequence_length == 256
        assert mono_cfg.batch_size == main_cfg.batch_size
        assert mono_cfg.num_workers == main_cfg.num_workers
        assert mono_cfg.forward_config is not None
        assert mono_cfg.forward_config.mode == "rope_kernel_only"
        assert mono_cfg.attribution_config is None
        assert mono_cfg.blankout_config is None
        assert mono_cfg.intervention_config is None
