"""Tests for token blank-out estimation and matched-prompt validation CLI."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.blankout import evaluate as blankout_evaluate, main as blankout_cli
from src.blankout.blankout import _blank_positions, blankout_profile
from src.metrics.metrics import normalized_wasserstein_1
from src.util.configs import EvalConfig, HFModelConfig
from src.util.pydantic import save_config


class _ToyCausalLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(18)
        self.embed = torch.nn.Embedding(16, 4)
        self.out = torch.nn.Linear(4, 16)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed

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
) -> tuple[Path, Path]:
    seq_len = 5
    model = _tiny_qwen2()
    eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=4,
        sequence_length=seq_len,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    config_path = tmp_path / "eval.yaml"
    save_config(config_path, eval_cfg)

    rollout_npz = tmp_path / "rollout.npz"
    np.savez(
        rollout_npz,
        profile_attention_only=np.array([0.5, 0.2, 0.1, 0.1, 0.1]),
        profile_fixed_half=np.array([0.2, 0.2, 0.2, 0.2, 0.2]),
        profile_three_norm_frobenius=np.array([0.1, 0.1, 0.2, 0.2, 0.4]),
        measured=np.array([0.15, 0.15, 0.1, 0.2, 0.4]),
    )

    samples = [
        {
            "input_ids": torch.tensor([[1 + i, 2 + i, 3 + i, 4 + i, 5 + i]]),
            "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
        }
        for i in range(4)
    ]
    monkeypatch.setattr(blankout_cli, "load_causal_lm", lambda _cfg: (model, object()))
    monkeypatch.setattr(blankout_cli, "setup_dataloader", lambda _cfg, _tok: list(samples))
    return config_path, rollout_npz


def test_blank_positions_zeros_single_row_without_mutation() -> None:
    """Verify _blank_positions zeros one row per perturbed sample without mutating input."""
    base = torch.ones(1, 7, 4)
    changed = _blank_positions(base, torch.tensor([0, 3, 6]))
    assert torch.equal((changed == 0).all(-1).sum(-1), torch.ones(3, dtype=torch.long))
    assert bool((base == 1).all())


def test_blankout_batching_fixed_target_and_manual_scores() -> None:
    """Verify batched blank-out matches per-position evaluation and probability gradients."""
    model = _ToyCausalLM().eval()
    ids = torch.arange(7)[None]
    mask = torch.ones_like(ids)
    small, target, z0 = blankout_profile(cast("Any", model), ids, mask, 1)
    batched, t2, z2 = blankout_profile(cast("Any", model), ids, mask, 3)
    torch.testing.assert_close(small, batched, atol=2e-6, rtol=2e-6)
    assert target == t2
    assert z0 == z2
    for j in range(7):
        emb = model.embed(ids).detach()
        emb[:, j] = 0
        expected = abs(z0 - float(model(emb).logits[0, -1, target].detach()))
        assert float(small[j]) == pytest.approx(expected, abs=1e-5)
    gradient = blankout_cli.probability_gradient(model, ids, mask, target)
    assert tuple(gradient.shape) == (7,)
    assert float(gradient.sum()) > 0


def test_normalized_wasserstein_extremes() -> None:
    """Verify normalized W1 endpoints on delta distributions."""
    assert normalized_wasserstein_1(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])) == 1.0
    assert normalized_wasserstein_1(np.array([0.0, 1.0, 0.0]), np.array([0.0, 2.0, 0.0])) == 0.0


def test_paper_rollout_profiles_parses_alibi_and_rope_bundles() -> None:
    """Verify paper_rollout_profiles accepts ALiBi, RoPE paper, and archival schemas."""
    p_att = np.array([0.7, 0.2, 0.1])
    p_half = np.array([0.4, 0.3, 0.3])
    p_adap = np.array([0.2, 0.3, 0.5])

    alibi_parsed = blankout_cli.paper_rollout_profiles(
        {
            "profile_attention_only": p_att,
            "profile_fixed_half": p_half,
            "profile_three_norm_frobenius": p_adap,
        },
    )
    assert np.allclose(alibi_parsed["attention_only"], p_att)
    assert np.allclose(alibi_parsed["fixed_half"], p_half)
    assert np.allclose(alibi_parsed["adaptive"], p_adap)

    rope_parsed = blankout_cli.paper_rollout_profiles(
        {
            "variant_set": np.asarray("paper"),
            "profile_0_0": p_adap,
            "profile_0_1": p_half,
            "profile_0_2": p_att,
        },
    )
    assert np.allclose(rope_parsed["attention_only"], p_att)
    assert np.allclose(rope_parsed["fixed_half"], p_half)
    assert np.allclose(rope_parsed["adaptive"], p_adap)

    archival_parsed = blankout_cli.paper_rollout_profiles(
        {
            "no_residual_layer_varying": p_att,
            "layer_varying": p_adap,
            "fixed_half": p_half,
        },
    )
    assert np.allclose(archival_parsed["attention_only"], p_att)
    assert np.allclose(archival_parsed["fixed_half"], p_half)
    assert np.allclose(archival_parsed["adaptive"], p_adap)

    with pytest.raises(ValueError, match="manuscript variants"):
        blankout_cli.paper_rollout_profiles({"unknown": p_att})


def test_measure_blankout_cli_uninterrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify uninterrupted blank-out CLI outputs, profiles, metrics, and manifest."""
    config_path, rollout_npz = _setup_blankout_fixture(tmp_path, monkeypatch)
    full_dir = tmp_path / "full"
    blankout_cli.main(
        config_path=config_path,
        output_dir=full_dir,
        rollout_profiles=rollout_npz,
        num_samples=4,
        position_batch_size=2,
        checkpoint_every=2,
    )

    with np.load(full_dir / "blankout_profiles.npz") as full_npz:
        for key in (
            "blankout",
            "matched_probability_gradient",
            "blankout_raw",
            "probability_gradient_raw",
            "target_ids",
            "attention_only",
            "fixed_half",
            "adaptive",
            "archival_gradient_reference",
        ):
            assert key in full_npz
        blankout_profile_arr = full_npz["blankout"]
        grad_profile = full_npz["matched_probability_gradient"]
        assert full_npz["blankout_raw"].shape == (4, 5)
        assert full_npz["probability_gradient_raw"].shape == (4, 5)
        assert full_npz["target_ids"].shape == (4,)
        profiles = {
            name: full_npz[name]
            for name in ("attention_only", "fixed_half", "adaptive", "archival_gradient_reference")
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

    manifest = json.loads((full_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["completed"] is True
    assert manifest["completed_samples"] == 4


def test_measure_blankout_cli_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify blank-out CLI output parity between uninterrupted and resumed runs."""
    config_path, rollout_npz = _setup_blankout_fixture(tmp_path, monkeypatch)

    full_dir = tmp_path / "full"
    blankout_cli.main(
        config_path=config_path,
        output_dir=full_dir,
        rollout_profiles=rollout_npz,
        num_samples=4,
        position_batch_size=2,
        checkpoint_every=2,
    )

    resume_dir = tmp_path / "resume"
    blankout_cli.main(
        config_path=config_path,
        output_dir=resume_dir,
        rollout_profiles=rollout_npz,
        num_samples=2,
        position_batch_size=2,
        checkpoint_every=1,
    )
    blankout_cli.main(
        config_path=config_path,
        output_dir=resume_dir,
        rollout_profiles=rollout_npz,
        num_samples=4,
        position_batch_size=2,
        checkpoint_every=2,
    )

    with (
        np.load(full_dir / "blankout_profiles.npz") as full_npz,
        np.load(resume_dir / "blankout_profiles.npz") as resume_npz,
    ):
        for key in (
            "blankout",
            "matched_probability_gradient",
            "blankout_raw",
            "probability_gradient_raw",
            "target_ids",
        ):
            assert np.allclose(resume_npz[key], full_npz[key], atol=1e-12)

    resume_manifest = json.loads((resume_dir / "manifest.json").read_text(encoding="utf-8"))
    assert resume_manifest["completed"] is True
    assert resume_manifest["completed_samples"] == 4
    assert resume_manifest["resumed_from_samples"] == 2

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
    config_path, rollout_npz = _setup_blankout_fixture(tmp_path, monkeypatch)

    oneshot_dir = tmp_path / "oneshot"
    blankout_cli.main(
        config_path=config_path,
        output_dir=oneshot_dir,
        rollout_profiles=rollout_npz,
        num_samples=4,
        position_batch_size=2,
        checkpoint_every=2,
    )

    # Write a config pointing save_path to run_dir so both CLIs use default subfolders
    run_dir = tmp_path / "run_dir"
    run_rollout_dir = run_dir / "rollout"
    run_rollout_dir.mkdir(parents=True)
    run_rollout_npz = run_rollout_dir / "forward_source_profiles.npz"
    run_rollout_npz.write_bytes(rollout_npz.read_bytes())

    run_eval_cfg = EvalConfig(
        batch_size=1,
        num_batches=4,
        sequence_length=5,
        save_path=run_dir,
        hf_model_config=HFModelConfig(model_id="tiny/qwen2"),
    )
    run_config_path = tmp_path / "run_eval.yaml"
    save_config(run_config_path, run_eval_cfg)

    twostage_dir = run_dir / "blankout"
    blankout_cli.main(
        config_path=run_config_path,
        num_samples=4,
        position_batch_size=2,
        checkpoint_every=2,
    )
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

    manifest = json.loads((twostage_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["completed"] is True
    assert manifest["rollout_profiles"] == str(run_rollout_npz)
