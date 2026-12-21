"""Characterization tests for committed YAML configs, validators, and metric edge cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pydantic
import pytest
import torch

from src.metrics.metrics import effective_attention_strength, normalized_wasserstein_1
from src.rollout.attention import AttentionConfig, aggregate_measured_attention, make_multihead_attention
from src.rollout.content_prior import ContentPriorConfig, make_content_prior
from src.rollout.lambda_schedule import CustomLambdaScheduleConfig, make_lambda_schedule
from src.rollout.main import ModelConfig, compute_model_results
from src.rollout.mask import MaskConfig, make_mask
from src.util import hooks
from src.util.profiles import load_measured_profile, normalize_profile
from src.util.pydantic import check_is_yaml, load_config, save_config


def _assert_causal_row_stochastic(matrix: np.ndarray) -> None:
    assert np.all(np.isfinite(matrix))
    assert np.min(matrix) >= -1e-12
    assert np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6)
    upper = np.triu(np.ones_like(matrix, dtype=bool), k=1)
    assert np.max(np.abs(matrix[upper])) <= 1e-12


def test_all_committed_alibi_rollout_configs_load_and_validate() -> None:
    """Validate all 10 committed ALiBi rollout YAML configs and their layer kernels."""
    paths = sorted(Path("config/alibi_rollout").rglob("*.yaml"))
    assert len(paths) == 10

    for path in paths:
        cfg = load_config(path, ModelConfig)
        expected_len = 2048 if "2048" in path.parts else 256
        assert cfg.sequence_length == expected_len
        lambdas = make_lambda_schedule(cfg.lambda_schedule_config, cfg.num_layers)
        assert lambdas.shape == (cfg.num_layers,)
        assert np.all((lambdas >= 0.0) & (lambdas <= 1.0))

        if expected_len == 256:
            assert isinstance(cfg.lambda_schedule_config, CustomLambdaScheduleConfig)
            sliced = cfg.model_copy(
                update={
                    "num_layers": 2,
                    "lambda_schedule_config": CustomLambdaScheduleConfig(
                        lambdas_custom=cfg.lambda_schedule_config.lambdas_custom[:2],
                    ),
                },
            )
            results = compute_model_results(sliced)
            assert len(results.attention_scores_list) == 2
            _assert_causal_row_stochastic(results.scores_product)
        else:
            mask = make_mask(cfg.mask_config, expected_len)
            content = make_content_prior(
                cfg.content_config,
                sequence_length=expected_len,
                layer_idx=0,
                num_heads=cfg.attention_config.num_heads,
            )
            layer0 = make_multihead_attention(
                cfg.attention_config,
                mask=mask,
                content_scores=content,
                layer_index=0,
            )
            assert layer0.shape == (expected_len, expected_len)
            _assert_causal_row_stochastic(layer0)


def test_pydantic_yaml_and_rollout_config_validators(tmp_path: Path) -> None:
    """Verify YAML suffix/parse guards and Pydantic validators across rollout configs."""
    json_path = tmp_path / "bad.json"
    with pytest.raises(ValueError, match=r"\.yaml"):
        check_is_yaml(json_path)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("sequence_length: not-an-int\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Failed to load config"):
        load_config(bad_yaml, ModelConfig)

    good_cfg = ModelConfig(
        sequence_length=4,
        num_layers=2,
        attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
        content_config=ContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    with pytest.raises(ValueError, match=r"\.yaml"):
        save_config(json_path, good_cfg)

    with pytest.raises(pydantic.ValidationError):
        MaskConfig(mask_type="sliding_window", window_size=None)

    with pytest.raises(ValueError, match="Unknown mask_type"):
        make_mask(MaskConfig.model_construct(mask_type="invalid", window_size=None), sequence_length=4)

    for bad_attn_kwargs in (
        {"num_heads": 2, "alibi_slopes": []},
        {"num_heads": 3, "alibi_slopes": [[0.5, 0.25]]},
        {"num_heads": 2, "alibi_slopes": [[0.5], [0.5, 0.25]]},
        {"num_heads": 2, "alibi_slopes": [[0.5, 0.25]], "head_weights": [[1.0, 0.0], [0.5, 0.5]]},
        {"num_heads": 2, "alibi_slopes": [[0.5, 0.25]], "head_weights": [[1.0]]},
        {"num_heads": 2, "alibi_slopes": [[0.5, 0.25]], "head_weights": [[0.0, 0.0]]},
    ):
        with pytest.raises(pydantic.ValidationError):
            AttentionConfig(**bad_attn_kwargs)  # type: ignore[arg-type]

    causal = make_mask(MaskConfig(mask_type="causal"), sequence_length=2)
    attn_cfg = AttentionConfig(num_heads=1, alibi_slopes=[[0.5]])
    for bad_probs in (
        np.array([[[np.nan, 0.0], [0.5, 0.5]]]),
        np.array([[[1.0, 0.0], [-0.1, 1.1]]]),
        np.array([[[0.5, 0.5], [0.5, 0.5]]]),
        np.array([[[0.5, 0.0], [0.5, 0.5]]]),
    ):
        with pytest.raises(ValueError):
            aggregate_measured_attention(attn_cfg, head_attention=bad_probs, mask=causal, layer_index=0)

    heatmap_dir = tmp_path / "hm"
    heatmap_dir.mkdir()
    for bad_content_kwargs in (
        {"attention_heatmap_path": heatmap_dir, "diagonal_scores": [[0.0]], "base_scores": [[0.0]]},
        {},
        {"diagonal_scores": [[0.0]], "base_scores": [[0.0], [0.0]]},
        {"diagonal_scores": [], "base_scores": []},
        {"diagonal_scores": [[]], "base_scores": [[]]},
        {"diagonal_scores": [[0.0]], "base_scores": [[0.0, 1.0]]},
    ):
        with pytest.raises(pydantic.ValidationError):
            ContentPriorConfig(**bad_content_kwargs)  # type: ignore[arg-type]

    with pytest.raises(pydantic.ValidationError):
        ModelConfig(
            sequence_length=4,
            num_layers=3,
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25], [0.5, 0.25]]),
            content_config=ContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
            lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5, 0.5]),
        )

    with pytest.raises(ValueError, match="length num_layers"):
        make_lambda_schedule(CustomLambdaScheduleConfig(lambdas_custom=[0.5]), num_layers=2)


def test_metrics_profiles_and_hooks_edge_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover validation errors in W1/profile helpers and all-zero activation hooks."""
    with pytest.raises(ValueError, match="same-length vectors"):
        normalized_wasserstein_1(np.ones((2, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError, match="same-length vectors"):
        normalized_wasserstein_1(np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="at least two positions"):
        normalized_wasserstein_1(np.ones(1), np.ones(1))
    with pytest.raises(ValueError, match="positive total mass"):
        normalized_wasserstein_1(np.zeros(3), np.ones(3))

    for bad_profile in (np.array([-1.0, 2.0]), np.array([np.nan, 1.0]), np.zeros(3)):
        with pytest.raises(ValueError):
            normalize_profile(bad_profile)

    pt_2d = tmp_path / "profile_2d.pt"
    tensor_2d = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 3.0],
        ],
    )
    torch.save(tensor_2d, pt_2d)
    assert np.allclose(load_measured_profile(pt_2d, 1), np.array([0.0, 0.5, 0.5, 0.0, 0.0]))
    assert np.allclose(load_measured_profile(pt_2d, -1), np.array([0.0, 0.0, 0.0, 0.25, 0.75]))

    pt_3d = tmp_path / "profile_3d.pt"
    torch.save(torch.ones(2, 2, 3), pt_3d)
    with pytest.raises(ValueError, match="Expected 1D or layer-by-position"):
        load_measured_profile(pt_3d, 0)

    zeros = torch.zeros(1, 3, 4)
    strength = effective_attention_strength(zeros, zeros, norm_type="frobenius")
    assert torch.isfinite(strength).all()
    assert strength.item() == 0.0

    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(hooks.wandb, "log", lambda payload, **_kwargs: logged.append(payload))
    storage = {"attention_output_0_0": zeros}
    metrics: dict[int, dict[str, float | int]] = {}
    hook = hooks.create_residual_hook(
        batch_idx=0,
        layer_idx=0,
        get_residual=lambda data: data[0],
        storage=storage,
        metrics=metrics,
        norm_type="frobenius",
    )
    hook(torch.nn.Identity(), (zeros,), None)
    assert len(logged) == 1
    assert np.isfinite(logged[0]["hook/layer_0/attn_strength_mean"])
    assert "attention_output_0_0" not in storage
