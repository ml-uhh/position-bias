"""Tests for regenerating the representative ALiBi and RoPE profile PNGs in README.md."""

import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scripts import render_readme_figures as readme_script
from src.util.logging import LoggerWrapper, LoggingConfig
from src.util.pydantic import load_config, save_config
from src.visualization import render as render_paper_outputs

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXPECTED_README_FILENAMES: tuple[str, ...] = (
    "alibi_attention_only.png",
    "alibi_fixed_residual.png",
    "alibi_adaptive.png",
    "alibi_measured.png",
    "rope_attention_only.png",
    "rope_fixed_residual.png",
    "rope_adaptive.png",
    "rope_measured.png",
)


def _write_rollout_archive(rollout_dir: Path, *, scale: float) -> None:
    rollout_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        rollout_dir / "rollout_results.npz",
        allow_pickle=False,
        measured=np.array([0.04, 0.01, 0.01, 0.04], dtype=np.float64) * scale,
        profile_attention_only=np.array([0.97, 0.01, 0.01, 0.01], dtype=np.float64) * scale,
        profile_fixed_half=np.array([0.60, 0.20, 0.10, 0.10], dtype=np.float64) * scale,
        profile_relative_norm=np.array([0.30, 0.20, 0.20, 0.30], dtype=np.float64) * scale,
        profile_norm_shapley=np.array([0.05, 0.01, 0.01, 0.03], dtype=np.float64) * scale,
        lambda_norm_shapley=np.array([0.12, 0.24, 0.08], dtype=np.float64),
        lambda_ci95_norm_shapley=np.array([0.01, 0.02, 0.005], dtype=np.float64),
    )


def _build_test_render_config(
    *,
    main_datasets: list[str],
    logging_config: LoggingConfig,
) -> render_paper_outputs.PaperRenderConfig:
    return render_paper_outputs.PaperRenderConfig(
        models={
            "falcon-rw-7b": render_paper_outputs.PaperModelMetadata(
                family="alibi",
                parameters="7B",
                depth=36,
            ),
            "qwen3-8b-base": render_paper_outputs.PaperModelMetadata(
                family="rope",
                parameters="8B",
                depth=36,
            ),
        },
        main_datasets=main_datasets,
        context_datasets=[],
        figure_1_models=("falcon-rw-7b", "qwen3-8b-base"),
        intervention_models=["falcon-rw-7b"],
        logging_config=logging_config,
    )


def test_render_config_resolves_representative_alibi_and_rope_models() -> None:
    """config/render.yaml identifies Falcon-RW-7B and Qwen3-8B-Base on FineWeb-Edu."""
    config = load_config(Path("config/render.yaml"), render_paper_outputs.PaperRenderConfig)
    assert config.resolved_figure_1_models == ("falcon-rw-7b", "qwen3-8b-base")
    assert [config.models[name].family for name in config.resolved_figure_1_models] == [
        "alibi",
        "rope",
    ]
    assert config.main_datasets[0] == "fineweb-edu"


def test_rollout_profiles_extracts_exact_readme_panel_series(tmp_path: Path) -> None:
    """rollout_profiles returns exact normalized arrays for all four README panel keys."""
    rollout_dir = tmp_path / "rollout"
    _write_rollout_archive(rollout_dir, scale=5.0)
    profiles = render_paper_outputs.rollout_profiles(rollout_dir)

    expected = {
        "attention_only": np.array([0.97, 0.01, 0.01, 0.01], dtype=np.float64),
        "fixed_half": np.array([0.60, 0.20, 0.10, 0.10], dtype=np.float64),
        "norm_shapley": np.array([0.50, 0.10, 0.10, 0.30], dtype=np.float64),
        "measured": np.array([0.40, 0.10, 0.10, 0.40], dtype=np.float64),
    }
    for key, array in expected.items():
        np.testing.assert_allclose(profiles[key], array, atol=1e-12)
        assert float(profiles[key].sum()) == pytest.approx(1.0, abs=1e-12)


def test_tracked_readme_pngs_exist_and_have_png_signature() -> None:
    """All eight tracked profile PNGs embedded in README.md exist with valid PNG headers."""
    readme_dir = Path("figures/readme")
    for filename in EXPECTED_README_FILENAMES:
        path = readme_dir / filename
        assert path.is_file(), f"Missing tracked README figure: {path}"
        assert path.read_bytes()[: len(PNG_SIGNATURE)] == PNG_SIGNATURE


def test_build_readme_profile_figure_geometry_and_validation() -> None:
    """build_readme_profile_figure applies the README panel style and rejects invalid arrays."""
    profile = np.array([0.4, 0.1, 0.1, 0.4], dtype=np.float64)
    fig = render_paper_outputs.build_readme_profile_figure(
        profile=profile,
        y_label="$p^{(T)}(j)$",
        color=render_paper_outputs.CONTROLLED_PROFILE_COLOR,
    )
    try:
        assert len(fig.axes) == 1
        axis = fig.axes[0]
        assert len(axis.lines) == 1
        line = axis.lines[0]
        np.testing.assert_allclose(
            np.asarray(line.get_xdata(), dtype=np.float64), np.arange(4), atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(line.get_ydata(), dtype=np.float64), profile, atol=1e-12
        )
        assert line.get_color() == render_paper_outputs.CONTROLLED_PROFILE_COLOR
        assert line.get_marker() == "o"
        assert line.get_linewidth() == pytest.approx(1.5)
        assert axis.get_xlabel() == "Token position"
        assert axis.xaxis.label.get_fontsize() == pytest.approx(14.0)
        assert axis.get_ylabel() == "$p^{(T)}(j)$"
        assert axis.yaxis.label.get_fontsize() == pytest.approx(14.0)
    finally:
        plt.close(fig)

    with pytest.raises(ValueError, match="one-dimensional"):
        render_paper_outputs.build_readme_profile_figure(
            profile=np.array([], dtype=np.float64),
            y_label="$p^{(T)}(j)$",
            color=render_paper_outputs.CONTROLLED_PROFILE_COLOR,
        )
    with pytest.raises(ValueError, match="one-dimensional"):
        render_paper_outputs.build_readme_profile_figure(
            profile=np.ones((2, 2), dtype=np.float64),
            y_label="$p^{(T)}(j)$",
            color=render_paper_outputs.CONTROLLED_PROFILE_COLOR,
        )


def test_render_readme_figures_writes_eight_panels_and_skips_missing(tmp_path: Path) -> None:
    """render_readme_figures exports available family panels and returns empty when datasets are empty."""
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "readme_out"
    config = _build_test_render_config(
        main_datasets=["fineweb-edu"],
        logging_config=LoggingConfig(),
    )

    _write_rollout_archive(
        results_dir / "fineweb-edu" / "256" / "falcon-rw-7b" / "rollout", scale=1.0
    )
    partial_written = render_paper_outputs.render_readme_figures(
        config=config,
        results_dir=results_dir,
        output_dir=output_dir,
    )
    assert [path.name for path in partial_written] == list(EXPECTED_README_FILENAMES[:4])

    _write_rollout_archive(
        results_dir / "fineweb-edu" / "256" / "qwen3-8b-base" / "rollout", scale=2.0
    )
    all_written = render_paper_outputs.render_readme_figures(
        config=config,
        results_dir=results_dir,
        output_dir=output_dir,
    )
    assert [path.name for path in all_written] == list(EXPECTED_README_FILENAMES)
    for path in all_written:
        assert path.read_bytes()[: len(PNG_SIGNATURE)] == PNG_SIGNATURE

    empty_config = _build_test_render_config(main_datasets=[], logging_config=LoggingConfig())
    assert (
        render_paper_outputs.render_readme_figures(
            config=empty_config,
            results_dir=results_dir,
            output_dir=tmp_path / "empty_out",
        )
        == []
    )


def test_render_readme_figures_cli_entrypoint_and_hygiene(tmp_path: Path) -> None:
    """scripts.render_readme_figures writes all eight PNGs with structured logging and clean imports."""
    results_dir = tmp_path / "results"
    output_dir = tmp_path / "readme_out"
    log_path = tmp_path / "render.log"
    config_path = tmp_path / "render.yaml"
    _write_rollout_archive(
        results_dir / "fineweb-edu" / "256" / "falcon-rw-7b" / "rollout", scale=1.0
    )
    _write_rollout_archive(
        results_dir / "fineweb-edu" / "256" / "qwen3-8b-base" / "rollout", scale=1.0
    )
    save_config(
        config_path,
        _build_test_render_config(
            main_datasets=["fineweb-edu"],
            logging_config=LoggingConfig(
                log_file_path=log_path,
                log_format="json",
                console_colors=False,
            ),
        ),
    )

    readme_script.main(
        results_dir=results_dir,
        output_dir=output_dir,
        config_path=config_path,
    )
    LoggerWrapper.reset()

    for filename in EXPECTED_README_FILENAMES:
        assert (output_dir / filename).read_bytes()[: len(PNG_SIGNATURE)] == PNG_SIGNATURE

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    matching = [
        record for record in records if record["event"] == "Rendered README profile figures"
    ]
    assert matching
    assert matching[0]["count"] == 8

    script_path = Path("scripts/render_readme_figures.py")
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    assert "MPLCONFIGDIR" not in source
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "torch" for alias in node.names)
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("torch")
        if isinstance(node, ast.Call):
            assert not (isinstance(node.func, ast.Name) and node.func.id == "print")
            assert not (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "get_logger"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "structlog"
            )
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if (
            isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.Compare)
            and ast.unparse(stmt.test) == "__name__ == '__main__'"
        ):
            continue
        assert not any(
            isinstance(node, ast.Attribute)
            and node.attr in {"environ", "putenv", "set_num_threads"}
            for node in ast.walk(stmt)
        )
