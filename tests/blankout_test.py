"""Tests for token blank-out estimation and matched-prompt validation."""

import csv
from pathlib import Path
import signal
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast, override

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.blankout import evaluate as blankout_evaluate
from src.blankout.evaluate import paper_rollout_profiles
from src.empirical import blankout as empirical_blankout, main as empirical_main
from src.metrics.metrics import normalized_wasserstein_1
from src.util.configs import BlankoutMeasurementConfig, EvalConfig, HFModelConfig
from src.util.provenance import read_provenance_metadata, write_provenance_metadata
from src.util.pydantic import save_config

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType


class _ToyCausalLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(18)
        self.embed = torch.nn.Embedding(16, 4)
        self.out = torch.nn.Linear(4, 16)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed

    @override
    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        _ = (attention_mask, use_cache)
        return SimpleNamespace(logits=self.out(inputs_embeds.cumsum(1)))


def _tiny_qwen2() -> Qwen2ForCausalLM:
    torch.manual_seed(13)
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


def _setup_blankout_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[EvalConfig, Path]:
    seq_len = 5
    model = _tiny_qwen2()
    rollout_npz = tmp_path / "rollout_results.npz"
    np.savez(
        rollout_npz,
        profile_attention_only=np.array([0.5, 0.2, 0.1, 0.1, 0.1]),
        profile_fixed_half=np.array([0.2, 0.2, 0.2, 0.2, 0.2]),
        profile_norm_shapley=np.array([0.1, 0.1, 0.2, 0.2, 0.4]),
        measured=np.array([0.15, 0.15, 0.1, 0.2, 0.4]),
    )
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=4,
        sequence_length=seq_len,
        save_path=tmp_path / "full",
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
        blankout_config=BlankoutMeasurementConfig(
            num_samples=4,
            position_batch_size=2,
            rollout_profiles=rollout_npz,
        ),
    )

    samples = [
        {
            "input_ids": torch.tensor([1 + i, 2 + i, 3 + i, 4 + i, 5 + i]),
            "attention_mask": torch.ones(seq_len, dtype=torch.long),
        }
        for i in range(4)
    ]
    monkeypatch.setattr(
        empirical_main, "load_causal_lm", lambda _cfg, **_kw: (model, object())
    )
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _cfg, **_kw: list(samples),
    )
    return eval_cfg, rollout_npz


def test_blank_positions_zeros_single_row_without_mutation() -> None:
    """Verify blank_positions zeros one row per perturbed sample and leaves the input tensor intact."""
    base = torch.ones(1, 7, 4)
    changed = empirical_blankout.blank_positions(base, torch.tensor([0, 3, 6]))
    assert torch.equal((changed == 0).all(-1).sum(-1), torch.ones(3, dtype=torch.long))
    assert bool((base == 1).all())


def test_blankout_batching_fixed_target_and_manual_scores() -> None:
    """Verify batched blank-out matches per-position evaluation and probability gradients."""
    model = _ToyCausalLM().eval()
    ids = torch.arange(7)[None]
    mask = torch.ones_like(ids)
    small, target, z0 = empirical_blankout.blankout_profile(
        cast("Any", model),
        input_ids=ids,
        attention_mask=mask,
        position_batch_size=1,
    )
    batched, t2, z2 = empirical_blankout.blankout_profile(
        cast("Any", model),
        input_ids=ids,
        attention_mask=mask,
        position_batch_size=3,
    )
    torch.testing.assert_close(small, batched, atol=2e-6, rtol=2e-6)
    assert target == t2
    assert z0 == z2
    for j in range(7):
        emb = model.embed(ids).detach()
        emb[:, j] = 0
        expected = abs(z0 - float(model(emb).logits[0, -1, target].detach()))
        assert float(small[j]) == pytest.approx(expected, abs=1e-5)
    gradient = empirical_blankout.probability_gradient(
        cast("Any", model),
        input_ids=ids,
        attention_mask=mask,
        target=target,
    )
    assert tuple(gradient.shape) == (7,)
    assert float(gradient.sum()) > 0


def test_normalized_wasserstein_extremes() -> None:
    """Verify normalized W1 endpoints on delta distributions."""
    assert (
        normalized_wasserstein_1(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        == 1.0
    )
    assert (
        normalized_wasserstein_1(np.array([0.0, 1.0, 0.0]), np.array([0.0, 2.0, 0.0]))
        == 0.0
    )


def test_paper_rollout_profiles_parses_unified_bundle() -> None:
    """Verify paper_rollout_profiles parses unified rollout_results.npz keys."""
    p_att = np.array([0.7, 0.2, 0.1])
    p_half = np.array([0.4, 0.3, 0.3])
    p_ns = np.array([0.2, 0.3, 0.5])

    parsed = paper_rollout_profiles(
        {
            "profile_attention_only": p_att,
            "profile_fixed_half": p_half,
            "profile_norm_shapley": p_ns,
        },
    )
    assert np.allclose(parsed["attention_only"], p_att)
    assert np.allclose(parsed["fixed_half"], p_half)
    assert np.allclose(parsed["norm_shapley"], p_ns)

    with pytest.raises(ValueError, match="manuscript variants"):
        paper_rollout_profiles({"unknown": p_att})


def test_measure_blankout_uninterrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify uninterrupted blank-out outputs, profiles, metrics, and manifest."""
    eval_cfg, _rollout_npz = _setup_blankout_fixture(tmp_path, monkeypatch)
    assert empirical_main.run_empirical(
        eval_cfg, seed=42, checkpoint_every=2, no_resume=False
    )
    full_dir = eval_cfg.save_path / "blankout"

    with np.load(full_dir / "blankout_profiles.npz", allow_pickle=False) as full_npz:
        for key in (
            "blankout",
            "matched_probability_gradient",
            "blankout_raw",
            "probability_gradient_raw",
            "target_ids",
            "attention_only",
            "fixed_half",
            "norm_shapley",
        ):
            assert key in full_npz
        blankout_profile_arr = full_npz["blankout"]
        grad_profile = full_npz["matched_probability_gradient"]
        assert full_npz["blankout_raw"].shape == (4, 5)
        assert full_npz["probability_gradient_raw"].shape == (4, 5)
        assert full_npz["target_ids"].shape == (4,)
        profiles = {
            name: full_npz[name]
            for name in (
                "attention_only",
                "fixed_half",
                "norm_shapley",
            )
        }

    with (full_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["profile"]: row for row in csv.DictReader(stream)}
    for name, profile in profiles.items():
        assert float(rows[name]["w1_to_blankout"]) == pytest.approx(
            normalized_wasserstein_1(blankout_profile_arr, profile),
            abs=1e-12,
        )
        assert float(rows[name]["w1_to_matched_gradient"]) == pytest.approx(
            normalized_wasserstein_1(grad_profile, profile),
            abs=1e-12,
        )

    metadata = read_provenance_metadata(full_dir / "run_meta.json")
    assert metadata.stage == "blankout"
    assert metadata.completed is True
    assert metadata.sample_count == 4


def test_measure_blankout_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify blank-out output parity between uninterrupted and resumed runs."""
    eval_cfg, rollout_npz = _setup_blankout_fixture(tmp_path, monkeypatch)
    assert empirical_main.run_empirical(
        eval_cfg, seed=42, checkpoint_every=2, no_resume=False
    )
    full_dir = eval_cfg.save_path / "blankout"

    resume_root = tmp_path / "resume"
    partial_cfg = eval_cfg.model_copy(
        update={
            "save_path": resume_root,
            "blankout_config": BlankoutMeasurementConfig(
                num_samples=2,
                position_batch_size=2,
                rollout_profiles=rollout_npz,
            ),
        },
    )
    assert empirical_main.run_empirical(
        partial_cfg, seed=42, checkpoint_every=1, no_resume=False
    )
    resume_dir = resume_root / "blankout"
    meta_path = resume_dir / "run_meta.json"
    partial_meta = read_provenance_metadata(meta_path)
    write_provenance_metadata(
        meta_path, metadata=partial_meta.model_copy(update={"completed": False})
    )

    complete_cfg = eval_cfg.model_copy(update={"save_path": resume_root})
    assert empirical_main.run_empirical(
        complete_cfg, seed=42, checkpoint_every=2, no_resume=False
    )

    with (
        np.load(full_dir / "blankout_profiles.npz", allow_pickle=False) as full_npz,
        np.load(resume_dir / "blankout_profiles.npz", allow_pickle=False) as resume_npz,
    ):
        for key in (
            "blankout",
            "matched_probability_gradient",
            "blankout_raw",
            "probability_gradient_raw",
            "target_ids",
        ):
            assert np.allclose(resume_npz[key], full_npz[key], atol=1e-12)

    resume_meta = read_provenance_metadata(meta_path)
    assert resume_meta.completed is True
    assert resume_meta.sample_count == 4
    assert resume_meta.details["resumed_from_samples"] == 2

    with (
        (full_dir / "metrics.csv").open(encoding="utf-8", newline="") as f_full,
        (resume_dir / "metrics.csv").open(encoding="utf-8", newline="") as f_res,
    ):
        assert list(csv.DictReader(f_res)) == list(csv.DictReader(f_full))


def test_blankout_two_stage_measure_then_cpu_evaluate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify two-stage GPU measure (default save_path/blankout) -> 1-arg CPU evaluate parity."""
    eval_cfg, rollout_npz = _setup_blankout_fixture(tmp_path, monkeypatch)
    assert empirical_main.run_empirical(
        eval_cfg, seed=42, checkpoint_every=2, no_resume=False
    )
    oneshot_dir = eval_cfg.save_path / "blankout"

    run_dir = tmp_path / "run_dir"
    run_rollout_dir = run_dir / "rollout"
    run_rollout_dir.mkdir(parents=True)
    run_rollout_npz = run_rollout_dir / "rollout_results.npz"
    run_rollout_npz.write_bytes(rollout_npz.read_bytes())

    run_eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=4,
        sequence_length=5,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
        blankout_config=BlankoutMeasurementConfig(num_samples=4, position_batch_size=2),
    )
    run_config_path = tmp_path / "run_eval.yaml"
    save_config(run_config_path, run_eval_cfg)

    twostage_dir = run_dir / "blankout"
    empirical_main.main(config_path=run_config_path, seed=42, checkpoint_every=2)
    blankout_evaluate.main(run_dir=run_dir)

    with (
        np.load(oneshot_dir / "blankout_profiles.npz") as f_one,
        np.load(twostage_dir / "blankout_profiles.npz") as f_two,
    ):
        assert set(f_two.files) == set(f_one.files)
        for key in f_one.files:
            assert np.allclose(f_two[key], f_one[key], atol=1e-12)

    with (
        (oneshot_dir / "metrics.csv").open(encoding="utf-8", newline="") as f_one_csv,
        (twostage_dir / "metrics.csv").open(encoding="utf-8", newline="") as f_two_csv,
    ):
        assert list(csv.DictReader(f_two_csv)) == list(csv.DictReader(f_one_csv))

    metadata = read_provenance_metadata(twostage_dir / "run_meta.json")
    assert metadata.completed is True
    assert metadata.details["rollout_profiles"] == str(run_rollout_npz)


def test_blankout_interrupted_no_resume_and_hash_reconstruction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify interrupted no-resume blank-out runs stay resumable and rebuild prompt hashes from input_ids."""
    eval_cfg, _rollout_npz = _setup_blankout_fixture(tmp_path, monkeypatch)

    assert empirical_main.run_empirical(
        eval_cfg, seed=42, checkpoint_every=2, no_resume=False
    )
    out_dir = eval_cfg.save_path / "blankout"
    with np.load(out_dir / "blankout_profiles.npz", allow_pickle=False) as full_npz:
        expected_arrays = {key: full_npz[key].copy() for key in full_npz.files}
    expected_hashes = list(
        read_provenance_metadata(out_dir / "run_meta.json").details["prompt_sha256"]
    )
    assert len(expected_hashes) == 4

    real_blankout_profile = empirical_blankout.blankout_profile
    fired = False

    def _interrupt_first_blankout(
        model: object,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_batch_size: int,
    ) -> tuple[torch.Tensor, int, float]:
        nonlocal fired
        result = real_blankout_profile(
            cast("Any", model),
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_batch_size=position_batch_size,
        )
        if not fired:
            fired = True
            active = signal.getsignal(signal.SIGINT)
            assert callable(active)
            assert not isinstance(active, int)
            cast("Callable[[int, FrameType | None], object]", active)(
                signal.SIGINT, None
            )
        return result

    monkeypatch.setattr(
        empirical_blankout, "blankout_profile", _interrupt_first_blankout
    )
    assert not empirical_main.run_empirical(
        eval_cfg, seed=42, checkpoint_every=1, no_resume=True
    )
    assert not empirical_blankout.blankout_is_complete(output_dir=out_dir)

    meta_path = out_dir / "run_meta.json"
    partial_meta = read_provenance_metadata(meta_path)
    assert partial_meta.completed is False
    assert partial_meta.sample_count == 1
    write_provenance_metadata(
        meta_path,
        metadata=partial_meta.model_copy(
            update={"details": {**partial_meta.details, "prompt_sha256": []}}
        ),
    )

    monkeypatch.setattr(empirical_blankout, "blankout_profile", real_blankout_profile)
    assert empirical_main.run_empirical(
        eval_cfg, seed=42, checkpoint_every=2, no_resume=False
    )

    final_meta = read_provenance_metadata(meta_path)
    assert final_meta.completed is True
    assert final_meta.sample_count == 4
    assert final_meta.details["prompt_sha256"] == expected_hashes
    with np.load(out_dir / "blankout_profiles.npz", allow_pickle=False) as resumed_npz:
        for key, expected_value in expected_arrays.items():
            assert np.allclose(resumed_npz[key], expected_value, atol=1e-12)
