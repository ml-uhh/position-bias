"""Tests for Hugging Face model and dataset revision pinning, forwarding, and provenance."""

from pathlib import Path
import re
from typing import Any, cast

import datasets
import numpy as np
import pydantic
import pytest
import torch
from transformers import BloomConfig, BloomForCausalLM

from src.data.dataset import (
    DCLM_BASELINE_REVISION,
    FINEWEB_EDU_REVISION,
    WIKIPEDIA_REVISION,
    DCLMBaselineConfig,
    FineWebEduConfig,
    WikipediaConfig,
)
from src.data.dataset_wrapper import load_wrapped_dataset
from src.empirical import (
    attribution as empirical_attribution,
    blankout as empirical_blankout,
    forward as empirical_forward,
    main as empirical_main,
)
from src.models.architecture import load_causal_lm
from src.util.checkpoint import atomic_write_npz
from src.util.configs import (
    AttributionMeasurementConfig,
    BlankoutMeasurementConfig,
    EvalConfig,
    ForwardMeasurementConfig,
    HFModelConfig,
)
from src.util.execution import (
    CachedPromptStream,
    GracefulStopContext,
    extract_model_revision,
)
from src.util.provenance import (
    ProvenanceMetadata,
    git_commit,
    package_versions,
    read_provenance_metadata,
    write_provenance_metadata,
)
from src.util.pydantic import load_config

COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

EXPECTED_MODEL_REVISIONS: dict[str, str] = {
    "anas-awadalla/mpt-7b": "b772e556c8e8a17d087db6935e7cd019e5eefb0f",
    "bigscience/bloom": "053d9cd9fbe814e091294f67fcfedb3397b954bb",
    "bigscience/bloom-7b1": "6232703e399354503377bf59dfbb8397fd569e4a",
    "eluzhnica/mpt-30b-peft-compatible": "6e454c1992bb4df993f16a4667e8ff672dd87328",
    "HuggingFaceTB/SmolLM3-3B-Base": "d78a42f79198603e614095753484a04c10c2b940",
    "Qwen/Qwen2.5-7B": "d149729398750b98c0af14eb82c78cfe92750796",
    "Qwen/Qwen2.5-32B": "1818d35814b8319459f4bd55ed1ac8709630f003",
    "Qwen/Qwen2.5-72B": "efba10c8e54e91e0d9570ab5f7b51a958474d4cb",
    "Qwen/Qwen3-8B-Base": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
    "tiiuae/falcon-rw-7b": "7cc3a731c0e3a7d3ece6500f3a018aa9432156ea",
}

EXPECTED_DATASET_SPECS: dict[str, tuple[str, str | None, str]] = {
    "fineweb-edu": (
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        FINEWEB_EDU_REVISION,
    ),
    "dclm-baseline": (
        "mlfoundations/dclm-baseline-1.0",
        None,
        DCLM_BASELINE_REVISION,
    ),
    "wikipedia": (
        "wikimedia/wikipedia",
        "20231101.en",
        WIKIPEDIA_REVISION,
    ),
}


class _StubTokenizer:
    """Offline whitespace tokenizer returning single-item PyTorch tensors."""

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
        assert padding is False
        assert return_tensors == "pt"
        tokens = text.split()[:max_length] if truncation else text.split()
        ids = torch.arange(1, len(tokens) + 1, dtype=torch.long).unsqueeze(0)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _tiny_bloom() -> BloomForCausalLM:
    config = BloomConfig(
        vocab_size=32,
        hidden_size=16,
        n_layer=1,
        n_head=2,
    )
    return BloomForCausalLM(config).eval()


def _make_prompt_stream(
    tmp_path: Path,
    eval_cfg: EvalConfig,
) -> CachedPromptStream:
    stream = CachedPromptStream(
        eval_config=eval_cfg,
        tokenizer=cast("Any", _StubTokenizer()),
        cache_path=tmp_path / "prompt_cache.pt",
        skip_batches=0,
    )
    return stream


def test_empirical_configs_pin_exact_model_and_dataset_revisions() -> None:
    """Verify all 61 empirical configs pin the canonical 40-character model and dataset commit hashes."""
    emp_paths = sorted(Path("config/empirical").rglob("*.yaml"))
    assert len(emp_paths) == 61

    assert FINEWEB_EDU_REVISION == "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
    assert DCLM_BASELINE_REVISION == "a3b142c183aebe5af344955ae20836eb34dcf69b"
    assert WIKIPEDIA_REVISION == "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
    assert FineWebEduConfig(dataset_name="fineweb-edu").revision == FINEWEB_EDU_REVISION
    assert (
        DCLMBaselineConfig(dataset_name="dclm-baseline").revision
        == DCLM_BASELINE_REVISION
    )
    assert WikipediaConfig(dataset_name="wikipedia").revision == WIKIPEDIA_REVISION

    seen_models: set[str] = set()
    for path in emp_paths:
        cfg = load_config(path, EvalConfig)
        model_id = cfg.hf_model_config.model_id
        model_rev = cfg.hf_model_config.revision
        assert model_id in EXPECTED_MODEL_REVISIONS
        assert model_rev == EXPECTED_MODEL_REVISIONS[model_id]
        assert model_rev is not None
        assert COMMIT_SHA_RE.fullmatch(model_rev)
        seen_models.add(model_id)

        dataset_dir = path.parts[3]
        assert dataset_dir in EXPECTED_DATASET_SPECS
        expected_repo, expected_sample, expected_rev = EXPECTED_DATASET_SPECS[
            dataset_dir
        ]
        assert cfg.dataset_config.dataset_name == dataset_dir
        assert cfg.dataset_config.repo_id == expected_repo
        assert cfg.dataset_config.sample == expected_sample
        assert cfg.dataset_config.revision == expected_rev
        assert COMMIT_SHA_RE.fullmatch(cfg.dataset_config.revision)

    assert seen_models == set(EXPECTED_MODEL_REVISIONS)


def test_revision_validators_reject_empty_whitespace_and_null_dataset_revisions() -> (
    None
):
    """Verify model and dataset configs reject blank revisions and dataset configs require a string."""
    assert HFModelConfig(model_id="tiny/bloom").revision is None
    for bad_rev in ("", "   ", "\t\n"):
        with pytest.raises(pydantic.ValidationError):
            HFModelConfig(model_id="tiny/bloom", revision=bad_rev)
        with pytest.raises(pydantic.ValidationError):
            FineWebEduConfig(dataset_name="fineweb-edu", revision=bad_rev)
        with pytest.raises(pydantic.ValidationError):
            DCLMBaselineConfig(dataset_name="dclm-baseline", revision=bad_rev)
        with pytest.raises(pydantic.ValidationError):
            WikipediaConfig(dataset_name="wikipedia", revision=bad_rev)

    with pytest.raises(pydantic.ValidationError):
        DCLMBaselineConfig(dataset_name="dclm-baseline", revision=cast("Any", None))
    with pytest.raises(pydantic.ValidationError):
        WikipediaConfig(dataset_name="wikipedia", revision=cast("Any", None))


@pytest.mark.parametrize(
    "dataset_config",
    [
        FineWebEduConfig(dataset_name="fineweb-edu"),
        DCLMBaselineConfig(dataset_name="dclm-baseline"),
        WikipediaConfig(dataset_name="wikipedia"),
    ],
)
def test_load_wrapped_dataset_forwards_revision_and_config_fields(
    dataset_config: FineWebEduConfig | DCLMBaselineConfig | WikipediaConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify load_wrapped_dataset forwards pinned dataset revision and config fields to datasets.load_dataset."""
    calls: list[dict[str, Any]] = []
    offline_ds = datasets.Dataset.from_dict(
        {"text": ["w1 w2 w3 w4 w5 w6"]},
    ).to_iterable_dataset()

    def fake_load_dataset(repo_id: str, **kwargs: object) -> datasets.IterableDataset:
        calls.append({"repo_id": repo_id, **kwargs})
        return offline_ds

    monkeypatch.setattr(
        "src.data.dataset_wrapper.datasets.load_dataset", fake_load_dataset
    )
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=4,
        hf_model_config=HFModelConfig(model_id="tiny/bloom"),
        dataset_config=dataset_config,
    )
    wrapped = load_wrapped_dataset(eval_cfg, tokenizer=cast("Any", _StubTokenizer()))
    sample = next(iter(wrapped))
    assert sample["input_ids"].shape == (4,)
    assert COMMIT_SHA_RE.fullmatch(dataset_config.revision)
    assert calls == [
        {
            "repo_id": dataset_config.repo_id,
            "name": dataset_config.sample,
            "revision": dataset_config.revision,
            "split": dataset_config.split,
            "streaming": dataset_config.streaming,
        },
    ]


@pytest.mark.parametrize(
    "revision",
    [
        "053d9cd9fbe814e091294f67fcfedb3397b954bb",
        None,
    ],
)
def test_load_causal_lm_forwards_revision_and_resolves_model_revision(
    revision: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify load_causal_lm forwards revision identically to tokenizer and model loaders."""
    tokenizer_calls: list[dict[str, object]] = []
    model_calls: list[dict[str, object]] = []

    def fake_tokenizer_from_pretrained(
        model_id: str, **kwargs: object
    ) -> _StubTokenizer:
        tokenizer_calls.append({"model_id": model_id, **kwargs})
        return _StubTokenizer()

    def fake_model_from_pretrained(model_id: str, **kwargs: object) -> BloomForCausalLM:
        model_calls.append({"model_id": model_id, **kwargs})
        return _tiny_bloom()

    monkeypatch.setattr(
        "src.models.architecture.AutoTokenizer.from_pretrained",
        fake_tokenizer_from_pretrained,
    )
    monkeypatch.setattr(
        "src.models.architecture.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )

    max_memory: dict[int | str, str] = {"cpu": "4GiB"}
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=4,
        save_path=tmp_path,
        hf_model_config=HFModelConfig(
            model_id="tiny/bloom",
            revision=revision,
            cache_dir=tmp_path,
            device_map="cpu",
            max_memory=max_memory,
        ),
    )
    model, tokenizer = load_causal_lm(
        eval_cfg,
        eager_attention=False,
        wrap_attention=False,
        validate_architecture=False,
    )
    assert tokenizer.pad_token == "<eos>"
    assert model.config.use_cache is False
    for call in (tokenizer_calls[-1], model_calls[-1]):
        assert call["model_id"] == "tiny/bloom"
        assert call["revision"] == revision
        assert call["cache_dir"] == tmp_path
    assert "device_map" not in tokenizer_calls[-1]
    assert "max_memory" not in tokenizer_calls[-1]
    assert model_calls[-1]["device_map"] == "cpu"
    assert model_calls[-1]["max_memory"] == max_memory
    assert model_calls[-1]["dtype"] is torch.bfloat16

    fallback = "6232703e399354503377bf59dfbb8397fd569e4a"
    assert extract_model_revision(model, fallback=None) is None
    assert extract_model_revision(model, fallback=fallback) == fallback
    monkeypatch.setattr(model.config, "_commit_hash", "")
    assert extract_model_revision(model, fallback=fallback) == fallback
    monkeypatch.setattr(
        model.config, "_commit_hash", "053d9cd9fbe814e091294f67fcfedb3397b954bb"
    )
    assert (
        extract_model_revision(model, fallback=fallback)
        == "053d9cd9fbe814e091294f67fcfedb3397b954bb"
    )


def test_provenance_records_fallback_revision_and_resume_rejects_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empirical stages record configured revisions in provenance and reject revision mismatches on resume."""
    rev_a = "6232703e399354503377bf59dfbb8397fd569e4a"
    rev_b = "053d9cd9fbe814e091294f67fcfedb3397b954bb"
    model = _tiny_bloom()

    offline_ds = datasets.Dataset.from_dict(
        {"text": ["w1 w2 w3 w4 w5 w6", "a1 a2 a3 a4 a5 a6"]},
    ).to_iterable_dataset()
    monkeypatch.setattr(
        "src.data.dataset_wrapper.datasets.load_dataset",
        lambda *_a, **_k: offline_ds,
    )
    monkeypatch.setattr(
        empirical_main,
        "load_causal_lm",
        lambda _cfg, **_kw: (model, cast("Any", _StubTokenizer())),
    )

    run_dir = tmp_path / "run"
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=1,
        sequence_length=4,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id="tiny/bloom", revision=rev_a),
        forward_config=ForwardMeasurementConfig(mode="branch_only"),
        attribution_config=AttributionMeasurementConfig(),
    )
    assert empirical_main.run_empirical(
        eval_cfg, seed=42, checkpoint_every=1, no_resume=True
    )
    assert (
        read_provenance_metadata(run_dir / "forward" / "run_meta.json").model_revision
        == rev_a
    )
    assert (
        read_provenance_metadata(
            run_dir / "attribution" / "run_meta.json"
        ).model_revision
        == rev_a
    )

    # Verify blank-out resume rejects a different model revision.
    blank_dir = tmp_path / "blankout"
    blank_dir.mkdir()
    atomic_write_npz(
        blank_dir / "blankout_profiles.npz",
        compressed=False,
        arrays={
            "blankout_raw": np.zeros((1, 4), dtype=np.float64),
            "probability_gradient_raw": np.zeros((1, 4), dtype=np.float64),
            "input_ids": np.ones((1, 4), dtype=np.int64),
            "target_ids": np.array([0], dtype=np.int64),
        },
    )
    blank_meta = ProvenanceMetadata(
        stage="blankout",
        completed=False,
        model_id="tiny/bloom",
        model_revision=rev_a,
        dataset=eval_cfg.dataset_config.model_dump(mode="json"),
        sequence_length=4,
        seed=42,
        sample_count=1,
        runtime_seconds=0.1,
        peak_gpu_memory_bytes=0,
        git_commit=git_commit(),
        package_versions=package_versions(),
        details={"prompt_sha256": ["abc"]},
    )
    write_provenance_metadata(blank_dir / "run_meta.json", metadata=blank_meta)

    mismatched_cfg = EvalConfig(
        batch_size=1,
        num_batches=2,
        sequence_length=4,
        save_path=tmp_path / "blankout_run",
        hf_model_config=HFModelConfig(model_id="tiny/bloom", revision=rev_b),
        blankout_config=BlankoutMeasurementConfig(num_samples=2, position_batch_size=2),
    )
    with pytest.raises(ValueError, match="revision"):
        empirical_blankout.run_blankout_measurement(
            model=model,
            eval_config=mismatched_cfg,
            blankout_config=BlankoutMeasurementConfig(
                num_samples=2, position_batch_size=2
            ),
            prompt_stream=_make_prompt_stream(tmp_path, mismatched_cfg),
            output_dir=blank_dir,
            seed=42,
            checkpoint_every=1,
            no_resume=False,
            stop_context=GracefulStopContext(),
        )

    # Verify CachedPromptStream rejects cached batches when model_revision changes.
    cache_path = tmp_path / "shared_cache.pt"
    stream_a = CachedPromptStream(
        eval_config=eval_cfg,
        tokenizer=cast("Any", _StubTokenizer()),
        cache_path=cache_path,
        skip_batches=0,
    )
    list(stream_a.iter_batches(start_batch=0, total_batches=1))
    stream_a.flush_cache()
    assert stream_a.cached_batch_count == 1

    with pytest.raises(ValueError, match="Checkpoint does not match this run"):
        CachedPromptStream(
            eval_config=mismatched_cfg,
            tokenizer=cast("Any", _StubTokenizer()),
            cache_path=cache_path,
            skip_batches=0,
        )

    # Verify direct forward and attribution calls record the fallback revision.
    forward_dir = tmp_path / "forward_sig"
    assert empirical_forward.run_forward_measurement(
        model=model,
        eval_config=eval_cfg,
        forward_config=ForwardMeasurementConfig(mode="branch_only"),
        prompt_stream=_make_prompt_stream(forward_dir, eval_cfg),
        output_dir=forward_dir,
        seed=42,
        checkpoint_every=1,
        no_resume=True,
        stop_context=GracefulStopContext(),
    )
    assert (
        read_provenance_metadata(forward_dir / "run_meta.json").model_revision == rev_a
    )

    attribution_dir = tmp_path / "attribution_sig"
    assert empirical_attribution.run_attribution_measurement(
        model=model,
        eval_config=eval_cfg,
        attribution_config=AttributionMeasurementConfig(),
        prompt_stream=_make_prompt_stream(attribution_dir, eval_cfg),
        output_dir=attribution_dir,
        seed=42,
        checkpoint_every=1,
        no_resume=True,
        stop_context=GracefulStopContext(),
    )
    assert (
        read_provenance_metadata(attribution_dir / "run_meta.json").model_revision
        == rev_a
    )
