"""Characterization tests for the matched-prompt blank-out and gradient pipeline."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import src.main as eval_main
from src import measure_rope_blankout as blankout_cli
from src.util.configs import EvalConfig, HFModelConfig
from src.util.pydantic import save_config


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


def _run_blankout_fixture(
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
    monkeypatch.setattr(eval_main, "load_model", lambda _cfg: (model, object()))
    monkeypatch.setattr(eval_main, "setup_dataset", lambda _cfg, _tok: list(samples))
    return config_path, rollout_npz


def test_measure_blankout_cli_uninterrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify uninterrupted blank-out CLI outputs, profiles, metrics, and manifest."""
    config_path, rollout_npz = _run_blankout_fixture(tmp_path, monkeypatch)
    full_dir = tmp_path / "full"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure_rope_blankout",
            "--eval-config",
            str(config_path),
            "--output-dir",
            str(full_dir),
            "--rollout-profiles",
            str(rollout_npz),
            "--num-samples",
            "4",
            "--position-batch-size",
            "2",
            "--checkpoint-every",
            "2",
        ],
    )
    blankout_cli.main()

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
        blankout_profile = full_npz["blankout"]
        grad_profile = full_npz["matched_probability_gradient"]
        assert full_npz["blankout_raw"].shape == (4, 5)
        assert full_npz["probability_gradient_raw"].shape == (4, 5)
        assert full_npz["target_ids"].shape == (4,)
        profiles = {name: full_npz[name] for name in ("attention_only", "fixed_half", "adaptive", "archival_gradient_reference")}

    with (full_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["profile"]: row for row in csv.DictReader(stream)}
    for name, profile in profiles.items():
        assert float(rows[name]["w1_to_blankout"]) == pytest.approx(
            blankout_cli.w1(blankout_profile, profile),
            abs=1e-12,
        )
        assert float(rows[name]["w1_to_matched_gradient"]) == pytest.approx(
            blankout_cli.w1(grad_profile, profile),
            abs=1e-12,
        )

    manifest = json.loads((full_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["completed"] is True
    assert manifest["completed_samples"] == 4


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Pre-existing bug in src/measure_rope_blankout.py:185-188: double islice on "
        "DataLoader re-reads from 0 and takes num_samples instead of num_samples - len(blanks)"
    ),
)
def test_measure_blankout_cli_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify blank-out CLI output parity between uninterrupted and resumed runs."""
    config_path, rollout_npz = _run_blankout_fixture(tmp_path, monkeypatch)

    full_dir = tmp_path / "full"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure_rope_blankout",
            "--eval-config",
            str(config_path),
            "--output-dir",
            str(full_dir),
            "--rollout-profiles",
            str(rollout_npz),
            "--num-samples",
            "4",
            "--position-batch-size",
            "2",
            "--checkpoint-every",
            "2",
        ],
    )
    blankout_cli.main()

    resume_dir = tmp_path / "resume"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure_rope_blankout",
            "--eval-config",
            str(config_path),
            "--output-dir",
            str(resume_dir),
            "--rollout-profiles",
            str(rollout_npz),
            "--num-samples",
            "2",
            "--position-batch-size",
            "2",
            "--checkpoint-every",
            "1",
        ],
    )
    blankout_cli.main()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure_rope_blankout",
            "--eval-config",
            str(config_path),
            "--output-dir",
            str(resume_dir),
            "--rollout-profiles",
            str(rollout_npz),
            "--num-samples",
            "4",
            "--position-batch-size",
            "2",
            "--checkpoint-every",
            "2",
        ],
    )
    blankout_cli.main()

    with np.load(full_dir / "blankout_profiles.npz") as full_npz, np.load(resume_dir / "blankout_profiles.npz") as resume_npz:
        for key in ("blankout", "matched_probability_gradient", "blankout_raw", "probability_gradient_raw", "target_ids"):
            assert np.allclose(resume_npz[key], full_npz[key], atol=1e-12)

    resume_manifest = json.loads((resume_dir / "manifest.json").read_text(encoding="utf-8"))
    assert resume_manifest["completed"] is True
    assert resume_manifest["completed_samples"] == 4
    assert resume_manifest["resumed_from_samples"] == 2

    with (full_dir / "metrics.csv").open(encoding="utf-8", newline="") as f_full, (resume_dir / "metrics.csv").open(encoding="utf-8", newline="") as f_res:
        assert list(csv.DictReader(f_res)) == list(csv.DictReader(f_full))
