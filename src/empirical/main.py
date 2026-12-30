"""Single-load, config-driven CLI for empirical GPU model measurements."""

from pathlib import Path
from typing import Annotated

import typer

from src.empirical.attribution import (
    attribution_is_complete,
    run_attribution_measurement,
)
from src.empirical.blankout import blankout_is_complete, run_blankout_measurement
from src.empirical.forward import forward_is_complete, run_forward_measurement
from src.empirical.intervention import (
    intervention_is_complete,
    run_intervention_measurement,
)
from src.models.architecture import load_causal_lm
from src.util.configs import EvalConfig
from src.util.execution import (
    CachedPromptStream,
    GracefulStopContext,
    configure_determinism,
)
from src.util.logging import LoggerWrapper
from src.util.pydantic import load_config


def _pending_tasks(config: EvalConfig, *, no_resume: bool) -> list[str]:
    if no_resume:
        pending: list[str] = []
        if config.forward_config is not None:
            pending.append("forward")
        if config.attribution_config is not None:
            pending.append("attribution")
        if config.blankout_config is not None:
            pending.append("blankout")
        if config.intervention_config is not None:
            pending.append("intervention")
        return pending

    pending = []
    if config.forward_config is not None and not forward_is_complete(
        output_dir=config.save_path / "forward",
    ):
        pending.append("forward")
    if config.attribution_config is not None and not attribution_is_complete(
        output_dir=config.save_path / "attribution",
    ):
        pending.append("attribution")
    if config.blankout_config is not None and not blankout_is_complete(
        output_dir=config.save_path / "blankout",
    ):
        pending.append("blankout")
    if config.intervention_config is not None and not intervention_is_complete(
        output_dir=config.save_path / "intervention",
        intervention_config=config.intervention_config,
    ):
        pending.append("intervention")
    return pending


def run_empirical(
    config: EvalConfig,
    *,
    seed: int,
    checkpoint_every: int,
    no_resume: bool,
) -> bool:
    """
    Execute all pending measurement tasks declared in `config` with a single model load.

    Args:
        config: Declarative evaluation configuration specifying enabled empirical tasks.
        seed: Random seed passed to deterministic execution setup.
        checkpoint_every: Interval in batches or prompts between checkpoint writes, where zero disables periodic checkpoints.
        no_resume: Whether to recompute all enabled tasks from scratch.

    Returns:
        True when all enabled tasks complete, and False when interrupted cleanly after checkpointing.

    """
    if checkpoint_every < 0:
        raise ValueError(
            f"checkpoint_every must be nonnegative, got {checkpoint_every}."
        )
    if not config.has_enabled_measurements:
        raise ValueError(
            "EvalConfig must enable at least one empirical measurement task."
        )

    pending = _pending_tasks(config, no_resume=no_resume)
    if not pending:
        LoggerWrapper.info(
            "All configured empirical outputs already exist; skipping model load."
        )
        return True

    configure_determinism(seed)
    model, tokenizer = load_causal_lm(
        config,
        eager_attention=config.requires_wrapped_rope_attention,
        wrap_attention=config.requires_wrapped_rope_attention,
        validate_architecture=config.requires_architecture_hooks,
    )
    skip_batches = (
        config.forward_config.skip_batches if config.forward_config is not None else 0
    )
    cache_path = config.save_path / "tokenized_inputs.pt"

    with (
        GracefulStopContext() as stop_context,
        CachedPromptStream(
            eval_config=config,
            tokenizer=tokenizer,
            cache_path=cache_path,
            skip_batches=skip_batches,
        ) as prompt_stream,
    ):
        if config.forward_config is not None and not run_forward_measurement(
            model=model,
            eval_config=config,
            forward_config=config.forward_config,
            prompt_stream=prompt_stream,
            output_dir=config.save_path / "forward",
            seed=seed,
            checkpoint_every=checkpoint_every,
            no_resume=no_resume,
            stop_context=stop_context,
        ):
            return False

        if config.attribution_config is not None and not run_attribution_measurement(
            model=model,
            eval_config=config,
            attribution_config=config.attribution_config,
            prompt_stream=prompt_stream,
            output_dir=config.save_path / "attribution",
            seed=seed,
            checkpoint_every=checkpoint_every,
            no_resume=no_resume,
            stop_context=stop_context,
        ):
            return False

        if config.blankout_config is not None and not run_blankout_measurement(
            model=model,
            eval_config=config,
            blankout_config=config.blankout_config,
            prompt_stream=prompt_stream,
            output_dir=config.save_path / "blankout",
            seed=seed,
            checkpoint_every=checkpoint_every,
            no_resume=no_resume,
            stop_context=stop_context,
        ):
            return False

        if config.intervention_config is not None and not run_intervention_measurement(
            model=model,
            eval_config=config,
            intervention_config=config.intervention_config,
            prompt_stream=prompt_stream,
            output_dir=config.save_path / "intervention",
            seed=seed,
            checkpoint_every=checkpoint_every,
            no_resume=no_resume,
            forward_enabled_in_run=config.forward_config is not None,
            stop_context=stop_context,
        ):
            return False

    return True


def main(
    config_path: Annotated[
        Path, typer.Argument(help="Path to an EvalConfig YAML file.")
    ],
    *,
    seed: Annotated[
        int, typer.Option("--seed", help="Random seed for deterministic execution.")
    ] = 42,
    checkpoint_every: Annotated[
        int,
        typer.Option(
            "--checkpoint-every",
            help="Save a resumable checkpoint every N batches or prompts (0 disables).",
        ),
    ] = 25,
    no_resume: Annotated[
        bool,
        typer.Option("--no-resume", help="Recompute all enabled tasks from scratch."),
    ] = False,
) -> None:
    """
    Run all empirical GPU measurements configured in an `EvalConfig` YAML file.

    Args:
        config_path: Path to the `EvalConfig` YAML file.
        seed: Random seed for deterministic execution.
        checkpoint_every: Interval in batches or prompts between checkpoint writes, where zero disables periodic checkpoints.
        no_resume: Whether to recompute all enabled tasks from scratch.

    """
    config = load_config(config_path, EvalConfig)
    LoggerWrapper.initialize(config.logging_config, is_main_process=True)
    run_empirical(
        config,
        seed=seed,
        checkpoint_every=checkpoint_every,
        no_resume=no_resume,
    )


if __name__ == "__main__":
    typer.run(main)
