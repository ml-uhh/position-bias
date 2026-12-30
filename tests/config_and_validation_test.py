"""Characterization tests for committed YAML configs, validators, and metric edge cases."""

import ast
import os
from pathlib import Path
import re
import shutil
import subprocess
import tokenize
import tomllib
from typing import Any, assert_never

import numpy as np
import pydantic
import pytest

from src.metrics.metrics import normalized_wasserstein_1
from src.rollout.attention import (
    AttentionConfig,
    aggregate_measured_attention,
    make_multihead_attention,
    normalize_head_weights,
)
from src.rollout.content_prior import ScalarContentPriorConfig, make_content_priors
from src.rollout.kernel import AlibiKernelConfig, EmpiricalTransportKernelConfig
from src.rollout.lambda_schedule import CustomLambdaScheduleConfig, make_lambda_schedule
from src.rollout.main import (
    RolloutConfig,
    compute_attention_kernels,
    compute_model_results,
)
from src.rollout.mask import CausalMaskConfig, SlidingWindowMaskConfig, make_mask
from src.util.configs import EvalConfig, InterventionConfig
from src.util.profiles import load_measured_profile, normalize_profile
from src.util.pydantic import check_is_yaml, load_config, save_config
from src.visualization.render import PaperRenderConfig


def _assert_causal_row_stochastic(matrix: np.ndarray) -> None:
    assert np.all(np.isfinite(matrix))
    assert np.min(matrix) >= -1e-12
    assert np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6)
    upper = np.triu(np.ones_like(matrix, dtype=bool), k=1)
    assert np.max(np.abs(matrix[upper])) <= 1e-12


_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _validate_empirical_configs(
    paper_models: dict[str, Any],
) -> tuple[set[Path], dict[str, str]]:
    """Validate all 61 empirical configs and return their paths plus RoPE model IDs."""
    validated: set[Path] = set()
    emp_paths = sorted(Path("config/empirical").rglob("*.yaml"))
    assert len(emp_paths) == 61
    rope_model_ids: dict[str, str] = {}
    for path in emp_paths:
        cfg = load_config(path, EvalConfig)
        family, dataset, length_str = path.parts[2], path.parts[3], path.parts[4]
        assert length_str in ("256", "2048")
        model_name = path.stem
        assert not model_name.endswith(("-256", "-2048"))
        expected_len = int(length_str)
        assert model_name in paper_models
        assert paper_models[model_name].family == family
        assert cfg.dataset_config.dataset_name == dataset
        assert cfg.hf_model_config.revision is not None
        assert _COMMIT_SHA_RE.fullmatch(cfg.hf_model_config.revision)
        assert _COMMIT_SHA_RE.fullmatch(cfg.dataset_config.revision)
        assert cfg.sequence_length == expected_len
        assert cfg.has_enabled_measurements
        if "intervention" in path.parts:
            assert cfg.save_path == Path("results") / dataset / length_str / model_name
            assert cfg.num_batches == 1024
            assert cfg.intervention_config is not None
            assert cfg.forward_config is None
        elif "monotonicity" in path.parts:
            assert family == "rope"
            assert expected_len == 256
            assert cfg.save_path == Path("results") / dataset / length_str / model_name / "monotonicity"
            assert cfg.num_batches == 10000
            assert cfg.forward_config is not None
            assert cfg.forward_config.mode == "rope_kernel_only"
            assert cfg.attribution_config is None
            assert cfg.blankout_config is None
            assert cfg.intervention_config is None
        else:
            assert cfg.save_path == Path("results") / dataset / length_str / model_name
            assert cfg.num_batches == 1000
            assert cfg.forward_config is not None
            assert cfg.attribution_config is not None
            if family == "alibi":
                expected_mode = "alibi_attention" if expected_len == 256 else "branch_only"
            else:
                expected_mode = "rope_transport"
            assert cfg.forward_config.mode == expected_mode
            if dataset == "fineweb-edu" and length_str == "256":
                assert cfg.blankout_config is not None
            if family == "rope":
                rope_model_ids[model_name] = cfg.hf_model_config.model_id
        validated.add(path)
    return validated, rope_model_ids


def test_all_committed_configs_load_and_validate() -> None:  # noqa: PLR0915
    """Validate all 83 committed YAML configs and assert legacy manifests are removed."""
    assert not Path("config/paper.json").exists()
    assert not Path("config/alibi_rollout").exists()

    validated: set[Path] = set()
    render_cfg_path = Path("config/render.yaml")
    render_cfg = load_config(render_cfg_path, PaperRenderConfig)
    paper_models = render_cfg.models
    validated.add(render_cfg_path)

    emp_validated, rope_model_ids = _validate_empirical_configs(paper_models)
    validated.update(emp_validated)

    alibi_paths = sorted(Path("config/rollout/alibi").rglob("*.yaml"))
    assert len(alibi_paths) == 10
    for path in alibi_paths:
        raw_text = path.read_text(encoding="utf-8")
        assert "lambda_schedule_config" not in raw_text
        assert "lambdas_custom" not in raw_text
        assert "save_dir" not in raw_text
        cfg = load_config(path, RolloutConfig)
        assert cfg.save_dir is None
        assert isinstance(cfg.kernel_config, AlibiKernelConfig)
        length_str = path.parts[3]
        assert length_str in ("256", "2048")
        model_name = path.stem
        assert not model_name.endswith(("-256", "-2048"))
        expected_len = int(length_str)
        assert paper_models[model_name].family == "alibi"
        assert cfg.sequence_length == expected_len
        assert cfg.num_layers == paper_models[model_name].depth
        lambdas = make_lambda_schedule(cfg.lambda_schedule_config, num_layers=cfg.num_layers)
        assert lambdas.shape == (cfg.num_layers,)
        assert np.all((lambdas >= 0.0) & (lambdas <= 1.0))

        if expected_len == 256:
            sliced = cfg.model_copy(update={"num_layers": 2})
            kernels = compute_attention_kernels(sliced, archive=None)
            assert kernels.shape[0] == 2
            for kernel in kernels:
                _assert_causal_row_stochastic(kernel)
            results = compute_model_results(sliced)
            _assert_causal_row_stochastic(results.scores_product)
        else:
            mask = make_mask(cfg.kernel_config.mask_config, sequence_length=expected_len)
            content = make_content_priors(
                cfg.kernel_config.content_config,
                sequence_length=expected_len,
                num_layers=1,
                num_heads=cfg.kernel_config.attention_config.num_heads,
            )[0]
            layer0 = make_multihead_attention(
                cfg.kernel_config.attention_config,
                mask=mask,
                content_scores=content,
                layer_index=0,
            )
            assert layer0.shape == (expected_len, expected_len)
            _assert_causal_row_stochastic(layer0)
        validated.add(path)

    rope_paths = sorted(Path("config/rollout/rope").rglob("*.yaml"))
    assert len(rope_paths) == 10
    for path in rope_paths:
        raw_text = path.read_text(encoding="utf-8")
        assert "save_dir" not in raw_text
        assert "variant_set" not in raw_text
        cfg = load_config(path, RolloutConfig)
        assert isinstance(cfg.kernel_config, EmpiricalTransportKernelConfig)
        length_str = path.parts[3]
        assert length_str in ("256", "2048")
        model_name = path.stem
        assert not model_name.endswith(("-256", "-2048"))
        expected_len = int(length_str)
        assert paper_models[model_name].family == "rope"
        assert cfg.sequence_length == expected_len
        assert cfg.num_layers == paper_models[model_name].depth
        assert cfg.model_id == rope_model_ids[model_name]
        validated.add(path)

    # 4. Shared intervention config
    intervention_cfg_path = Path("config/intervention.yaml")
    icfg = load_config(intervention_cfg_path, InterventionConfig)
    assert icfg.num_prompts == 1024
    assert icfg.betas == (0.8, 1.0, 1.2)
    assert icfg.bootstrap_samples == 1000
    assert icfg.tail_fraction == 0.1
    assert icfg.seed == 42
    validated.add(intervention_cfg_path)

    # Zero unvalidated files anywhere under config/
    all_config_files = {p for p in Path("config").rglob("*") if p.is_file()}
    assert validated == all_config_files
    assert len(validated) == 83


def test_shell_runner_scripts_syntax_and_referenced_configs() -> None:
    """Verify shell runners are executable, pass bash -n, and honor the GPU/CPU split."""
    bash = shutil.which("bash")
    assert bash is not None
    yaml_ref = re.compile(r"config/[A-Za-z0-9_./-]+\.yaml")
    emp_expected = {
        p.as_posix() for p in Path("config/empirical").rglob("*.yaml") if "intervention" not in p.parts
    }
    intv_expected = {
        p.as_posix() for p in Path("config/empirical").rglob("*.yaml") if "intervention" in p.parts
    }
    rollout_expected = {p.as_posix() for p in Path("config/rollout").rglob("*.yaml")}
    for script_name in ("empirical.sh", "rollout.sh", "intervention.sh"):
        script = Path(script_name)
        assert script.is_file()
        assert os.access(script, os.X_OK), f"{script_name} is not executable"
        result = subprocess.run(  # noqa: S603
            [bash, "-n", str(script)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"bash -n failed for {script_name}: {result.stderr}"
        refs = set(yaml_ref.findall(script.read_text(encoding="utf-8")))
        assert refs, f"No config YAML references found in {script_name}"
        for ref in refs:
            assert Path(ref).is_file(), f"{script_name} references missing config {ref}"
        if script_name == "empirical.sh":
            assert refs == emp_expected
            assert "samples-" not in script.read_text(encoding="utf-8")
        elif script_name == "rollout.sh":
            assert refs == rollout_expected | {"config/render.yaml"}
            assert not any(ref.startswith("config/empirical/") for ref in refs)
            assert "samples-" not in script.read_text(encoding="utf-8")
        elif script_name == "intervention.sh":
            assert "config/intervention.yaml" in refs
            assert intv_expected.issubset(refs)
            assert "results/intervention" not in script.read_text(encoding="utf-8")
        else:
            assert_never(script_name)


def test_rollout_and_blankout_evaluate_are_pure_cpu() -> None:
    """Assert pure-CPU rollout modules exclude torch, model, and data loaders."""
    base_forbidden = ("transformers", "datasets", "src.models", "src.dataset_wrapper")
    rollout_files = sorted(Path("src/rollout").rglob("*.py"))
    files = [*rollout_files, Path("src/blankout/evaluate.py")]
    assert files
    for path in files:
        forbidden_roots = (*base_forbidden, "torch") if path in rollout_files else base_forbidden
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in forbidden_roots:
                        assert alias.name != forbidden, (
                            f"{path} imports forbidden module {alias.name}"
                        )
                        assert not alias.name.startswith(f"{forbidden}."), (
                            f"{path} imports forbidden module {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                for forbidden in forbidden_roots:
                    assert node.module != forbidden, (
                        f"{path} imports from forbidden module {node.module}"
                    )
                    assert not node.module.startswith(f"{forbidden}."), (
                        f"{path} imports from forbidden module {node.module}"
                    )


def test_pydantic_yaml_and_rollout_config_validators(tmp_path: Path) -> None:
    """Verify YAML suffix/parse guards and Pydantic validators across rollout configs."""
    json_path = tmp_path / "bad.json"
    with pytest.raises(ValueError, match=r"\.yaml"):
        check_is_yaml(json_path)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("sequence_length: not-an-int\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Failed to load config"):
        load_config(bad_yaml, RolloutConfig)

    good_cfg = RolloutConfig(
        sequence_length=4,
        num_layers=2,
        kernel_config=AlibiKernelConfig(
            attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
            content_config=ScalarContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
        ),
        lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
    )
    with pytest.raises(ValueError, match=r"\.yaml"):
        save_config(json_path, good_cfg)

    with pytest.raises(pydantic.ValidationError):
        SlidingWindowMaskConfig(window_size=0)

    bad_attn_dicts: tuple[dict[str, Any], ...] = (
        {"num_heads": 2, "alibi_slopes": []},
        {"num_heads": 3, "alibi_slopes": [[0.5, 0.25]]},
        {"num_heads": 2, "alibi_slopes": [[0.5], [0.5, 0.25]]},
        {"num_heads": 2, "alibi_slopes": [[0.5, 0.25]], "head_weights": [[1.0, 0.0], [0.5, 0.5]]},
        {"num_heads": 2, "alibi_slopes": [[0.5, 0.25]], "head_weights": [[1.0]]},
        {"num_heads": 2, "alibi_slopes": [[0.5, 0.25]], "head_weights": [[0.0, 0.0]]},
    )
    for bad_attn_kwargs in bad_attn_dicts:
        with pytest.raises(pydantic.ValidationError):
            AttentionConfig(**bad_attn_kwargs)

    causal = make_mask(CausalMaskConfig(), sequence_length=2)
    uniform_weights = normalize_head_weights(None, num_heads=1, layer_index=0)
    for bad_probs in (
        np.array([[[np.nan, 0.0], [0.5, 0.5]]]),
        np.array([[[1.0, 0.0], [-0.1, 1.1]]]),
        np.array([[[0.5, 0.5], [0.5, 0.5]]]),
        np.array([[[0.5, 0.0], [0.5, 0.5]]]),
    ):
        with pytest.raises(ValueError, match="Measured attention"):
            aggregate_measured_attention(
                head_attention=bad_probs,
                mask=causal,
                head_weights=uniform_weights,
            )

    bad_content_dicts: tuple[dict[str, Any], ...] = (
        {"diagonal_scores": [[0.0]], "base_scores": [[0.0], [0.0]]},
        {"diagonal_scores": [], "base_scores": []},
        {"diagonal_scores": [[]], "base_scores": [[]]},
        {"diagonal_scores": [[0.0]], "base_scores": [[0.0, 1.0]]},
    )
    for bad_content_kwargs in bad_content_dicts:
        with pytest.raises(pydantic.ValidationError):
            ScalarContentPriorConfig(**bad_content_kwargs)

    with pytest.raises(pydantic.ValidationError):
        RolloutConfig(
            sequence_length=4,
            num_layers=3,
            kernel_config=AlibiKernelConfig(
                attention_config=AttentionConfig(
                    num_heads=2,
                    alibi_slopes=[[0.5, 0.25], [0.5, 0.25]],
                ),
                content_config=ScalarContentPriorConfig(
                    diagonal_scores=[[0.0]],
                    base_scores=[[0.0]],
                ),
            ),
            lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5, 0.5]),
        )

    with pytest.raises(ValueError, match="length num_layers"):
        make_lambda_schedule(CustomLambdaScheduleConfig(lambdas_custom=[0.5]), num_layers=2)

    for bad_betas in ((1.2, 1.0, 0.8), (0.8, 0.8, 1.0), (0.8, 1.2)):
        with pytest.raises(pydantic.ValidationError):
            InterventionConfig(betas=bad_betas)
    for bad_tail in (0.0, -0.1, 0.6):
        with pytest.raises(pydantic.ValidationError):
            InterventionConfig(tail_fraction=bad_tail)


def test_metrics_and_profiles_edge_cases(tmp_path: Path) -> None:
    """Cover validation errors in W1/profile helpers and effective strength norms."""
    with pytest.raises(ValueError, match="same-length vectors"):
        normalized_wasserstein_1(np.ones((2, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError, match="same-length vectors"):
        normalized_wasserstein_1(np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="at least two positions"):
        normalized_wasserstein_1(np.ones(1), np.ones(1))
    with pytest.raises(ValueError, match="positive total mass"):
        normalized_wasserstein_1(np.zeros(3), np.ones(3))

    for bad_profile in (np.array([-1.0, 2.0]), np.array([np.nan, 1.0]), np.zeros(3)):
        with pytest.raises(ValueError, match="Profile must"):
            normalize_profile(bad_profile)

    npy_2d = tmp_path / "profile_2d.npy"
    array_2d = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 3.0],
        ],
        dtype=np.float64,
    )
    np.save(npy_2d, array_2d)
    assert np.allclose(load_measured_profile(npy_2d, 1), np.array([0.0, 0.5, 0.5, 0.0, 0.0]))
    assert np.allclose(load_measured_profile(npy_2d, -1), np.array([0.0, 0.0, 0.0, 0.25, 0.75]))

    npy_3d = tmp_path / "profile_3d.npy"
    np.save(npy_3d, np.ones((2, 2, 3), dtype=np.float64))
    with pytest.raises(ValueError, match="Expected 1D or layer-by-position"):
        load_measured_profile(npy_3d, 0)

    with pytest.raises(ValueError, match=r"Expected \.npy"):
        load_measured_profile(tmp_path / "profile.pt", 0)


def test_alibi_rollout_configs_follow_uniform_geometric_slope_convention() -> None:
    """Verify all committed ALiBi rollout configs use unscaled 2^(-8h / H) slopes."""
    paths = sorted(Path("config/rollout/alibi").rglob("*.yaml"))
    assert len(paths) == 10
    for path in paths:
        cfg = load_config(path, RolloutConfig)
        assert isinstance(cfg.kernel_config, AlibiKernelConfig)
        attn = cfg.kernel_config.attention_config
        num_heads = attn.num_heads
        assert num_heads in (32, 64, 112)
        assert attn.head_weights is None
        assert attn.softmax_temperature == 1.0
        assert len(attn.alibi_slopes) == 1
        expected = 2.0 ** (-8.0 * np.arange(1, num_heads + 1, dtype=np.float64) / num_heads)
        assert np.array_equal(np.asarray(attn.alibi_slopes[0], dtype=np.float64), expected)


def test_readme_documents_alibi_slopes_and_character_prefilter() -> None:
    """Verify README.md documents the ALiBi slope convention and character prefilter."""
    readme_text = Path("README.md").read_text(encoding="utf-8")
    for expected in (
        "## Reproducibility Protocol Notes",
        "2^(-8h / H)",
        "bloom-176b",
        "falcon-rw-7b",
        'len(sample["text"]) >= sequence_length',
    ):
        assert expected in readme_text


@pytest.mark.parametrize(
    "extra_key",
    ["unknown_field", "wandb_config", "run_name", "disable_causal_mask"],
)
def test_eval_config_rejects_unknown_top_level_fields(extra_key: str) -> None:
    """Verify EvalConfig rejects unexpected top-level configuration keys."""
    payload: dict[str, Any] = {
        "hf_model_config": {"model_id": "bigscience/bloom-7b1"},
        extra_key: None,
    }
    with pytest.raises(pydantic.ValidationError):
        EvalConfig.model_validate(payload)


def test_models_and_util_contain_only_active_modules() -> None:
    """Verify the package layout contains only active RoPE wrapper and utility modules."""
    excluded_paths = (
        Path("src/models/bloom.py"),
        Path("src/models/falcon.py"),
        Path("src/models/mpt.py"),
        Path("src/util/causal_mask.py"),
    )
    for path in excluded_paths:
        assert not path.exists(), f"Unexpected module present: {path}"


def test_pyproject_enforces_unrestricted_line_length_and_strict_ty() -> None:
    """Verify pyproject.toml leaves line length unrestricted, enables strict ty checks, and forbids type-ignore comments."""
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    ruff_cfg = data.get("tool", {}).get("ruff", {})
    assert "line-length" not in ruff_cfg
    assert "E501" in ruff_cfg["lint"]["ignore"]

    ty_cfg = data["tool"]["ty"]
    assert ty_cfg["analysis"]["respect-type-ignore-comments"] is False
    assert ty_cfg["rules"]["all"] == "error"

    ignore_pattern = re.compile(r"#\s*(type|pyright):\s*ignore")
    offenders: list[str] = []
    for root in (Path("src"), Path("scripts"), Path("tests")):
        for path in sorted(root.rglob("*.py")):
            with tokenize.open(path) as handle:
                offenders.extend(
                    f"{path}:{token.start[0]}: {token.string}"
                    for token in tokenize.generate_tokens(handle.readline)
                    if token.type == tokenize.COMMENT and ignore_pattern.search(token.string)
                )
    assert not offenders, f"Found forbidden type-ignore comments: {offenders}"
