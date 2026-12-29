"""End-to-end entrypoint tests covering empirical, rollout, blank-out, intervention, and rendering stages."""

import ast
import csv
import json
import logging
import os
from pathlib import Path
import re
import signal

import numpy as np
import pytest
import torch
from transformers import BloomConfig, BloomForCausalLM

from src.blankout import evaluate as blankout_evaluate
from src.empirical import main as empirical_main
from src.intervention import beta_report
from src.intervention.intervention import BetaScale
from src.metrics.metrics import effective_attention_strength
from src.rollout import main as rollout_main
from src.rollout.attention import AttentionConfig
from src.rollout.content_prior import ScalarContentPriorConfig
from src.rollout.kernel import AlibiKernelConfig
from src.rollout.lambda_schedule import CustomLambdaScheduleConfig
from src.util.configs import (
    AttributionMeasurementConfig,
    BlankoutMeasurementConfig,
    EvalConfig,
    ForwardMeasurementConfig,
    HFModelConfig,
    InterventionConfig,
    InterventionMeasurementConfig,
)
from src.util.execution import GracefulStopContext
from src.util.logging import LogFormat, LoggerWrapper, LoggingConfig
from src.util.pydantic import save_config
from src.visualization import render as render_paper_outputs

EXPECTED_ROLLOUT_METRICS: dict[str, float] = {
    "attention_only": 0.5244426009366643,
    "fixed_half": 0.27982127085883785,
    "relative_norm": 0.0010923615693784927,
    "norm_shapley": 0.0023324053723864546,
}

EXPECTED_STANDALONE_SUMMARY: dict[str, float] = {
    "max_row_sum_err": 2.220446049250313e-16,
    "min_diag": 0.45522576236583867,
    "max_first_col": 1.0,
}

EXPECTED_MONOTONICITY_SUMMARY: dict[str, float] = {
    "threshold_violation_rate": 0.0,
    "threshold_conditional_mean": 0.0,
    "threshold_unconditional_mean": 0.0,
}

EXPECTED_BLANKOUT_METRICS: dict[str, float] = {
    "blankout": 0.0,
    "matched_probability_gradient": 0.003346643188364509,
    "attention_only": 0.5277892441250287,
    "fixed_half": 0.2831679140472024,
    "norm_shapley": 0.0010142378159780543,
}

EXPECTED_INTERVENTION_W1: dict[str, float] = {
    "0.8": 0.0018748300989717866,
    "1.0": 0.002332389521290031,
    "1.2": 0.0027855767415674404,
}

EXPECTED_INTERVENTION_DELTA_PREFIX_PREDICTED: dict[str, float] = {
    "0.8": -9.428674322609992e-05,
    "1.0": 0.0,
    "1.2": 9.439965925223348e-05,
}


def _build_tiny_bloom() -> BloomForCausalLM:
    torch.manual_seed(17)
    model = BloomForCausalLM(
        BloomConfig(
            vocab_size=32,
            hidden_size=16,
            n_layer=2,
            n_head=2,
            pretraining_tp=1,
            slow_but_exact=False,
        ),
    )
    model = model.eval()
    model.requires_grad_(requires_grad=False)
    model.config.use_cache = False
    return model


def _sample_unbatched() -> list[dict[str, torch.Tensor]]:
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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _assert_expected_pipeline_outputs(
    *,
    run_dir: Path,
    standalone_dir: Path,
    paper_output_dir: Path,
) -> None:
    rollout_rows = {
        row["variant"]: float(row["wasserstein_normalized"])
        for row in _read_csv(run_dir / "rollout" / "metrics.csv")
        if row["aggregation"] == "mean_field"
    }
    assert set(rollout_rows) == set(EXPECTED_ROLLOUT_METRICS)
    for key, expected in EXPECTED_ROLLOUT_METRICS.items():
        assert rollout_rows[key] == pytest.approx(expected, abs=1e-12)

    standalone_matrix = np.load(standalone_dir / "rollout_matrix.npy", allow_pickle=False)
    assert float(np.max(np.abs(standalone_matrix.sum(axis=1) - 1.0))) == pytest.approx(
        EXPECTED_STANDALONE_SUMMARY["max_row_sum_err"],
        abs=1e-12,
    )
    assert float(np.min(np.diag(standalone_matrix))) == pytest.approx(
        EXPECTED_STANDALONE_SUMMARY["min_diag"],
        abs=1e-12,
    )
    assert float(np.max(standalone_matrix[:, 0])) == pytest.approx(
        EXPECTED_STANDALONE_SUMMARY["max_first_col"],
        abs=1e-12,
    )

    mono_rows = _read_csv(run_dir / "monotonicity" / "monotonicity.csv")
    mono_all = next(row for row in mono_rows if row["layer"] == "all")
    for key, expected in EXPECTED_MONOTONICITY_SUMMARY.items():
        assert float(mono_all[key]) == pytest.approx(expected, abs=1e-12)

    blankout_rows = {
        row["profile"]: float(row["w1_to_blankout"])
        for row in _read_csv(run_dir / "blankout" / "metrics.csv")
    }
    assert set(blankout_rows) == set(EXPECTED_BLANKOUT_METRICS)
    for key, expected in EXPECTED_BLANKOUT_METRICS.items():
        assert blankout_rows[key] == pytest.approx(expected, abs=1e-12)

    intv_metrics = json.loads(
        (run_dir / "intervention" / "beta_results_metrics.json").read_text(encoding="utf-8"),
    )
    for key, expected in EXPECTED_INTERVENTION_W1.items():
        assert float(intv_metrics["w1"][key]) == pytest.approx(expected, abs=1e-12)
    for key, expected in EXPECTED_INTERVENTION_DELTA_PREFIX_PREDICTED.items():
        assert float(intv_metrics["delta_prefix_predicted"][key]) == pytest.approx(
            expected,
            abs=1e-12,
        )

    main_w1_table = _read_csv(paper_output_dir / "tables" / "main_wasserstein_256.csv")
    assert len(main_w1_table) == 1
    assert main_w1_table[0]["model"] == "tiny-bloom"
    assert float(main_w1_table[0]["attention_only"]) == pytest.approx(
        EXPECTED_ROLLOUT_METRICS["attention_only"],
        abs=1e-12,
    )
    assert float(main_w1_table[0]["fixed_half"]) == pytest.approx(
        EXPECTED_ROLLOUT_METRICS["fixed_half"],
        abs=1e-12,
    )
    assert float(main_w1_table[0]["norm_shapley"]) == pytest.approx(
        EXPECTED_ROLLOUT_METRICS["norm_shapley"],
        abs=1e-12,
    )

    w1_table = _read_csv(paper_output_dir / "tables" / "wasserstein_256.csv")
    assert len(w1_table) == 1
    assert w1_table[0]["model"] == "tiny-bloom"
    assert float(w1_table[0]["fineweb-edu_attention_only"]) == pytest.approx(
        EXPECTED_ROLLOUT_METRICS["attention_only"],
        abs=1e-12,
    )
    assert float(w1_table[0]["fineweb-edu_fixed_half"]) == pytest.approx(
        EXPECTED_ROLLOUT_METRICS["fixed_half"],
        abs=1e-12,
    )
    assert float(w1_table[0]["fineweb-edu_norm_shapley"]) == pytest.approx(
        EXPECTED_ROLLOUT_METRICS["norm_shapley"],
        abs=1e-12,
    )

    models_table = _read_csv(paper_output_dir / "tables" / "models.csv")
    assert models_table == [
        {
            "model": "tiny-bloom",
            "encoding": "ALiBi",
            "parameters": "7B",
            "depth": "2",
        },
    ]


def test_all_entrypoints_produce_expected_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All five CLI entrypoints execute end-to-end and emit exact expected metrics."""
    results_dir = tmp_path / "results"
    paper_output_dir = tmp_path / "paper_outputs"
    standalone_dir = tmp_path / "standalone"
    run_dir = results_dir / "fineweb-edu" / "256" / "tiny-bloom"

    eval_cfg_path = tmp_path / "eval.yaml"
    save_config(
        eval_cfg_path,
        EvalConfig(
            batch_size=1,
            num_batches=2,
            sequence_length=6,
            save_path=run_dir,
            hf_model_config=HFModelConfig(model_id="tiny/bloom"),
            forward_config=ForwardMeasurementConfig(mode="branch_only", query_chunk_size=2),
            attribution_config=AttributionMeasurementConfig(),
            blankout_config=BlankoutMeasurementConfig(num_samples=2, position_batch_size=3),
            intervention_config=InterventionMeasurementConfig(num_prompts=2, betas=(0.8, 1.0, 1.2)),
        ),
    )
    rollout_cfg_path = tmp_path / "rollout.yaml"
    save_config(
        rollout_cfg_path,
        rollout_main.RolloutConfig(
            sequence_length=6,
            num_layers=2,
            kernel_config=AlibiKernelConfig(
                attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
                content_config=ScalarContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
            ),
            lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
        ),
    )
    icfg_path = tmp_path / "intervention.yaml"
    save_config(
        icfg_path,
        InterventionConfig(
            num_prompts=2,
            betas=(0.8, 1.0, 1.2),
            bootstrap_samples=25,
            tail_fraction=0.25,
            seed=42,
        ),
    )
    render_cfg_path = tmp_path / "render.yaml"
    save_config(
        render_cfg_path,
        render_paper_outputs.PaperRenderConfig(
            models={
                "tiny-bloom": render_paper_outputs.PaperModelMetadata(
                    family="alibi",
                    parameters="7B",
                    depth=2,
                ),
            },
            main_datasets=["fineweb-edu"],
            context_datasets=[],
            intervention_models=["tiny-bloom"],
        ),
    )

    model = _build_tiny_bloom()
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _cfg, _tok: _sample_unbatched(),
    )
    monkeypatch.setattr(
        empirical_main,
        "load_causal_lm",
        lambda _cfg, **_kw: (model, object()),
    )

    empirical_main.main(eval_cfg_path, seed=42, checkpoint_every=1, no_resume=True)
    rollout_main.evaluate_command(rollout_config=rollout_cfg_path, run_dir=run_dir)
    rollout_main.standalone_command(config_file=rollout_cfg_path, save_dir=standalone_dir)
    rollout_main.monotonicity_command(
        rollout_config=rollout_cfg_path,
        output=run_dir / "monotonicity" / "monotonicity.csv",
    )
    blankout_evaluate.main(run_dir=run_dir)
    beta_report.main(
        root=run_dir / "intervention",
        intervention_config=icfg_path,
        baseline_rollout_config=rollout_cfg_path,
    )
    render_paper_outputs.main(
        results_dir=results_dir,
        output_dir=paper_output_dir,
        config_path=render_cfg_path,
    )

    _assert_expected_pipeline_outputs(
        run_dir=run_dir,
        standalone_dir=standalone_dir,
        paper_output_dir=paper_output_dir,
    )


def test_internal_logging_call_sites_execute_cleanly() -> None:
    """Metric warnings, beta scaling hooks, and graceful signal handling execute cleanly."""
    residual = torch.tensor([[[3.0, 0.0], [0.0, 4.0]]])
    attention = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    strength = effective_attention_strength(residual, attention, norm_type="frobenius")
    assert torch.isfinite(strength).all()
    assert float(strength.item()) == pytest.approx(0.225, abs=1e-6)

    zeros = torch.zeros(1, 2, 2)
    zero_strength = effective_attention_strength(zeros, zeros, norm_type="frobenius")
    assert float(zero_strength.item()) == 0.0

    nan_tensor = torch.tensor([[[float("nan"), 1.0]]])
    nan_strength = effective_attention_strength(nan_tensor, nan_tensor, norm_type="frobenius")
    assert torch.isnan(nan_strength).all()

    model = _build_tiny_bloom()
    with BetaScale(model, beta=0.8):
        sample_ids = torch.tensor([[1, 2, 3]])
        outputs = model(input_ids=sample_ids)
        assert outputs.logits.shape == (1, 3, 32)

    with GracefulStopContext() as stop_context:
        assert not stop_context.stop_requested
        os.kill(os.getpid(), signal.SIGINT)
        assert stop_context.stop_requested


def test_logger_wrapper_cannot_be_instantiated() -> None:
    """Direct instantiation of LoggerWrapper raises TypeError."""
    with pytest.raises(TypeError, match="cannot be instantiated"):
        LoggerWrapper()


def test_logger_wrapper_uninitialized_calls_succeed() -> None:
    """Logging calls execute cleanly prior to explicit initialization."""
    LoggerWrapper.debug("debug before init")
    LoggerWrapper.info("info before init", step=1)
    LoggerWrapper.warning("warning before init")
    LoggerWrapper.error("error before init")
    LoggerWrapper.critical("critical before init")
    LoggerWrapper.all_processes().info("all-process event before init")


def _raise_sample_error() -> None:
    raise ValueError("sample failure")


@pytest.mark.parametrize("log_format", ["console", "json", "logfmt", "keyvalue"])
def test_logger_wrapper_formats_and_exception_rendering(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    log_format: LogFormat,
) -> None:
    """All four log formats render structured events and exceptions cleanly with ANSI-free files."""
    log_file = tmp_path / "nested" / f"{log_format}.log"
    LoggerWrapper.initialize(
        LoggingConfig(
            log_file_path=log_file,
            file_log_level="DEBUG",
            console_log_level="INFO",
            console_colors=True,
            log_format=log_format,
        ),
    )

    LoggerWrapper.debug("debug event", detail=1)
    LoggerWrapper.info("info event", metric=0.5)
    pre_exception_stdout = capsys.readouterr().out
    assert "debug event" not in pre_exception_stdout
    assert "info event" in pre_exception_stdout

    try:
        _raise_sample_error()
    except ValueError:
        LoggerWrapper.exception("caught failure")

    exception_stdout = capsys.readouterr().out
    file_text = log_file.read_text(encoding="utf-8")
    ansi_pattern = re.compile(r"\x1b\[[0-9;]*m")

    assert "caught failure" in exception_stdout
    assert "debug event" in file_text
    assert "info event" in file_text
    assert "caught failure" in file_text
    assert "sample failure" in file_text
    assert ansi_pattern.search(file_text) is None

    if log_format == "json":
        records = [json.loads(line) for line in file_text.splitlines()]
        assert len(records) == 3
        for record in records:
            for key in ("timestamp", "level", "process_id", "filename", "lineno", "func_name", "event"):
                assert key in record
            assert record["filename"] != "logging.py"
        assert records[0]["level"] == "debug"
        assert records[1]["level"] == "info"
        assert records[2]["level"] == "error"
        assert records[2]["exception"][0]["exc_type"] == "ValueError"


def test_logger_wrapper_level_filtering_and_file_modes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Console and file log levels filter independently and file_mode controls overwrite versus append."""
    log_file = tmp_path / "run.log"
    LoggerWrapper.initialize(
        LoggingConfig(
            log_file_path=log_file,
            file_log_level="DEBUG",
            console_log_level="WARNING",
            file_mode="w",
            console_colors=False,
            log_format="json",
        ),
    )
    LoggerWrapper.debug("first debug")
    LoggerWrapper.info("first info")
    LoggerWrapper.warning("first warning")
    first_stdout = capsys.readouterr().out
    assert "first debug" not in first_stdout
    assert "first info" not in first_stdout
    assert "first warning" in first_stdout
    first_lines = [json.loads(line)["event"] for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert first_lines == ["first debug", "first info", "first warning"]

    LoggerWrapper.reset()
    LoggerWrapper.initialize(
        LoggingConfig(
            log_file_path=log_file,
            file_log_level="INFO",
            console_log_level="ERROR",
            file_mode="a",
            console_colors=False,
            log_format="json",
        ),
    )
    LoggerWrapper.debug("second debug")
    LoggerWrapper.info("second info")
    appended_lines = [json.loads(line)["event"] for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert appended_lines == ["first debug", "first info", "first warning", "second info"]

    LoggerWrapper.reset()
    LoggerWrapper.initialize(
        LoggingConfig(
            log_file_path=log_file,
            file_log_level="INFO",
            console_log_level="ERROR",
            file_mode="w",
            console_colors=False,
            log_format="json",
        ),
    )
    LoggerWrapper.info("fresh entry")
    overwritten_lines = [json.loads(line)["event"] for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert overwritten_lines == ["fresh entry"]


def test_logger_wrapper_non_main_process_and_idempotent_init(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Secondary processes skip file output while all_processes logs, and repeat initialize keeps handlers stable."""
    log_file = tmp_path / "secondary.log"
    LoggerWrapper.initialize(
        LoggingConfig(
            log_file_path=log_file,
            console_log_level="INFO",
            console_colors=False,
            log_format="json",
        ),
        is_main_process=False,
    )
    LoggerWrapper.debug("hidden debug")
    LoggerWrapper.info("hidden info")
    LoggerWrapper.warning("hidden warning")
    LoggerWrapper.error("hidden error")
    LoggerWrapper.critical("hidden critical")
    LoggerWrapper.all_processes().info("visible secondary event")
    stdout = capsys.readouterr().out
    assert not log_file.exists()
    assert "hidden" not in stdout
    assert "visible secondary event" in stdout

    LoggerWrapper.reset()
    root_logger = logging.getLogger()
    initial_count = len(root_logger.handlers)
    LoggerWrapper.initialize(
        LoggingConfig(
            log_file_path=tmp_path / "main.log",
            console_colors=False,
            log_format="json",
        ),
    )
    after_first_init = len(root_logger.handlers)
    assert after_first_init == initial_count + 2
    LoggerWrapper.initialize(
        LoggingConfig(
            log_file_path=tmp_path / "other.log",
            console_colors=False,
            log_format="json",
        ),
    )
    assert len(root_logger.handlers) == after_first_init
    assert not (tmp_path / "other.log").exists()
    stdout = capsys.readouterr().out
    assert "Logger has already been initialized" in stdout

    LoggerWrapper.reset()
    assert len(root_logger.handlers) == initial_count


def test_declarative_yaml_logging_configs_write_structured_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Declarative logging_config blocks in root YAMLs produce structured JSON log files and identical metrics."""
    results_dir = tmp_path / "results"
    paper_output_dir = tmp_path / "paper_outputs"
    standalone_dir = tmp_path / "standalone"
    logs_dir = tmp_path / "logs"
    run_dir = results_dir / "fineweb-edu" / "256" / "tiny-bloom"

    eval_log = logs_dir / "empirical.log"
    rollout_log = logs_dir / "rollout.log"
    intv_log = logs_dir / "intervention.log"
    render_log = logs_dir / "render.log"

    eval_cfg_path = tmp_path / "eval.yaml"
    save_config(
        eval_cfg_path,
        EvalConfig(
            batch_size=1,
            num_batches=2,
            sequence_length=6,
            save_path=run_dir,
            hf_model_config=HFModelConfig(model_id="tiny/bloom"),
            logging_config=LoggingConfig(
                log_file_path=eval_log,
                log_format="json",
                console_colors=False,
            ),
            forward_config=ForwardMeasurementConfig(mode="branch_only", query_chunk_size=2),
            attribution_config=AttributionMeasurementConfig(),
            blankout_config=BlankoutMeasurementConfig(num_samples=2, position_batch_size=3),
            intervention_config=InterventionMeasurementConfig(num_prompts=2, betas=(0.8, 1.0, 1.2)),
        ),
    )
    rollout_cfg_path = tmp_path / "rollout.yaml"
    save_config(
        rollout_cfg_path,
        rollout_main.RolloutConfig(
            sequence_length=6,
            num_layers=2,
            kernel_config=AlibiKernelConfig(
                attention_config=AttentionConfig(num_heads=2, alibi_slopes=[[0.5, 0.25]]),
                content_config=ScalarContentPriorConfig(diagonal_scores=[[0.0]], base_scores=[[0.0]]),
            ),
            lambda_schedule_config=CustomLambdaScheduleConfig(lambdas_custom=[0.5, 0.5]),
            logging_config=LoggingConfig(
                log_file_path=rollout_log,
                log_format="json",
                console_colors=False,
            ),
        ),
    )
    icfg_path = tmp_path / "intervention.yaml"
    save_config(
        icfg_path,
        InterventionConfig(
            num_prompts=2,
            betas=(0.8, 1.0, 1.2),
            bootstrap_samples=25,
            tail_fraction=0.25,
            seed=42,
            logging_config=LoggingConfig(
                log_file_path=intv_log,
                log_format="json",
                console_colors=False,
            ),
        ),
    )
    render_cfg_path = tmp_path / "render.yaml"
    save_config(
        render_cfg_path,
        render_paper_outputs.PaperRenderConfig(
            models={
                "tiny-bloom": render_paper_outputs.PaperModelMetadata(
                    family="alibi",
                    parameters="7B",
                    depth=2,
                ),
            },
            main_datasets=["fineweb-edu"],
            context_datasets=[],
            intervention_models=["tiny-bloom"],
            logging_config=LoggingConfig(
                log_file_path=render_log,
                log_format="json",
                console_colors=False,
            ),
        ),
    )

    model = _build_tiny_bloom()
    monkeypatch.setattr(
        "src.util.execution.load_wrapped_dataset",
        lambda _cfg, _tok: _sample_unbatched(),
    )
    monkeypatch.setattr(
        empirical_main,
        "load_causal_lm",
        lambda _cfg, **_kw: (model, object()),
    )

    empirical_main.main(eval_cfg_path, seed=42, checkpoint_every=1, no_resume=True)
    LoggerWrapper.reset()
    rollout_main.evaluate_command(rollout_config=rollout_cfg_path, run_dir=run_dir)
    LoggerWrapper.reset()
    rollout_main.standalone_command(config_file=rollout_cfg_path, save_dir=standalone_dir)
    LoggerWrapper.reset()
    rollout_main.monotonicity_command(
        rollout_config=rollout_cfg_path,
        output=run_dir / "monotonicity" / "monotonicity.csv",
    )
    LoggerWrapper.reset()
    blankout_evaluate.main(run_dir=run_dir)
    LoggerWrapper.reset()
    beta_report.main(
        root=run_dir / "intervention",
        intervention_config=icfg_path,
        baseline_rollout_config=rollout_cfg_path,
    )
    LoggerWrapper.reset()
    render_paper_outputs.main(
        results_dir=results_dir,
        output_dir=paper_output_dir,
        config_path=render_cfg_path,
    )

    _assert_expected_pipeline_outputs(
        run_dir=run_dir,
        standalone_dir=standalone_dir,
        paper_output_dir=paper_output_dir,
    )
    for log_path, expected_event, expected_filename in (
        (eval_log, "Saved forward statistics", "forward.py"),
        (rollout_log, "Computed monotonicity summary", "main.py"),
        (intv_log, "Wrote beta_results_metrics.json", "beta_report.py"),
        (render_log, "Rendered available tables and figures", "render.py"),
    ):
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        matching = [record for record in records if record["event"] == expected_event]
        assert matching, log_path
        assert matching[0]["filename"] == expected_filename


def test_only_logging_module_calls_structlog_get_logger() -> None:
    """Only src/util/logging.py calls structlog.get_logger across the src package."""
    allowed = Path("src/util/logging.py")
    offenders: list[str] = []
    for path in sorted(Path("src").rglob("*.py")):
        if path == allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        offenders.extend(
            f"{path}:{node.lineno}"
            for node in ast.walk(tree)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get_logger"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "structlog"
            )
        )
    assert not offenders, f"Unexpected structlog.get_logger calls: {offenders}"
