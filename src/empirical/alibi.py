"""Measure per-sample residual/attention mixing statistics for ALiBi models."""

import gc
from itertools import islice
from pathlib import Path
import signal
from types import FrameType
from typing import Annotated, Any

import numpy as np
import structlog
import torch
from torch import nn
from tqdm import tqdm
from transformers import enable_full_determinism
import typer

from src.dataset_wrapper import close_dataloader_iterator, setup_dataloader
from src.metrics.metrics import LAMBDA_VARIANT_NAMES, compute_lambda_variants
from src.models.architecture import architecture_layers, load_causal_lm
from src.util.configs import EvalConfig
from src.util.pydantic import load_config

logger = structlog.get_logger()


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Write a restart checkpoint without exposing a partially written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _register_hooks(
    layers: list[nn.Module],
    attention_modules: list[nn.Module],
) -> tuple[
    list[torch.utils.hooks.RemovableHandle],
    list[torch.Tensor | None],
    list[torch.Tensor | None],
]:
    """Attach forward hooks capturing each layer's residual input and attention output."""
    residuals: list[torch.Tensor | None] = [None] * len(layers)
    attention_outputs: list[torch.Tensor | None] = [None] * len(layers)
    handles: list[torch.utils.hooks.RemovableHandle] = []

    for layer_idx, (layer, attention_module) in enumerate(
        zip(layers, attention_modules, strict=True),
    ):

        def capture_residual(
            _module: nn.Module,
            args: tuple[torch.Tensor, ...],
            *,
            index: int = layer_idx,
        ) -> None:
            residuals[index] = args[0]

        def capture_attention(
            _module: nn.Module,
            _args: tuple[object, ...],
            output: torch.Tensor | tuple[torch.Tensor, ...],
            *,
            index: int = layer_idx,
        ) -> None:
            attention_outputs[index] = output[0] if isinstance(output, tuple) else output

        handles.append(layer.register_forward_pre_hook(capture_residual))
        handles.append(attention_module.register_forward_hook(capture_attention))
    return handles, residuals, attention_outputs


def main(  # noqa: C901, PLR0912, PLR0915
    config_path: Annotated[Path, typer.Argument(help="Path to an EvalConfig YAML file.")],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Directory to write forward branch statistics (defaults to <save_path>/forward).",
        ),
    ] = None,
    num_batches: Annotated[
        int | None,
        typer.Option("--num-batches", help="Override eval_config.num_batches."),
    ] = None,
    checkpoint_every: Annotated[
        int,
        typer.Option(
            "--checkpoint-every",
            help="Save a restart checkpoint every N batches (0 disables).",
        ),
    ] = 25,
    no_resume: Annotated[
        bool,
        typer.Option("--no-resume", help="Ignore any existing checkpoint and start fresh."),
    ] = False,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for determinism.")] = 42,
    model_id: Annotated[
        str | None,
        typer.Option("--model-id", help="Override the configured Hugging Face model ID."),
    ] = None,
) -> None:
    """Run forward passes on an ALiBi model and save per-sample lambda statistics."""
    if checkpoint_every < 0:
        raise ValueError("--checkpoint-every must be nonnegative")
    enable_full_determinism(seed, warn_only=True)

    cfg = load_config(config_path, EvalConfig)
    if model_id is not None:
        cfg = cfg.model_copy(
            update={
                "hf_model_config": cfg.hf_model_config.model_copy(
                    update={"model_id": model_id},
                ),
            },
        )
    # Force single-process iteration for streaming datasets.
    cfg = cfg.model_copy(update={"num_workers": 0})
    batch_limit = cfg.num_batches if num_batches is None else num_batches
    if batch_limit < 1:
        raise ValueError("--num-batches must be positive")
    output_dir = output_dir if output_dir is not None else cfg.save_path / "forward"

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "alibi_forward_checkpoint.pt"
    signature = {
        "model_id": cfg.hf_model_config.model_id,
        "dataset": cfg.dataset_config.model_dump(mode="json"),
        "sequence_length": cfg.sequence_length,
        "seed": seed,
    }

    per_sample: dict[str, list[torch.Tensor]] = {name: [] for name in LAMBDA_VARIANT_NAMES}
    sample_count = 0
    batches_processed = 0

    if ckpt_path.exists() and not no_resume:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if checkpoint.get("signature") != signature:
            raise ValueError(f"Checkpoint does not match this run: {ckpt_path}")
        per_sample = checkpoint["per_sample"]
        sample_count = int(checkpoint["sample_count"])
        batches_processed = int(checkpoint["batches_processed"])
        logger.info(
            "Resuming ALiBi forward measurement",
            checkpoint=str(ckpt_path),
            batches_processed=batches_processed,
            sample_count=sample_count,
        )

    def save_checkpoint() -> None:
        _atomic_torch_save(
            {
                "signature": signature,
                "per_sample": per_sample,
                "sample_count": sample_count,
                "batches_processed": batches_processed,
            },
            ckpt_path,
        )

    stop_requested = False

    def request_stop(_signum: int, _frame: FrameType | None) -> None:
        nonlocal stop_requested
        stop_requested = True
        logger.info("Stop requested; checkpointing after the current batch.")

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    model, tokenizer = load_causal_lm(cfg)
    dataloader = setup_dataloader(cfg, tokenizer)
    layers, attention_modules = architecture_layers(model)
    num_layers = len(layers)
    handles, residuals, attention_outputs = _register_hooks(layers, attention_modules)
    data_iterator = iter(dataloader)
    try:
        for _ in islice(data_iterator, batches_processed):
            pass

        for batch_index in tqdm(
            range(batches_processed, batch_limit),
            initial=batches_processed,
            total=batch_limit,
            desc="ALiBi forward stats",
        ):
            try:
                inputs = next(data_iterator)
            except StopIteration:
                break
            with torch.inference_mode():
                model(
                    input_ids=inputs["input_ids"].to(model.device),
                    attention_mask=inputs["attention_mask"].to(model.device),
                    use_cache=False,
                )
            if any(value is None for value in residuals + attention_outputs):
                raise RuntimeError("Not all layer activations were captured")
            batch_values: list[list[torch.Tensor]] = [[], [], [], []]
            for residual, attention_output in zip(residuals, attention_outputs, strict=True):
                assert residual is not None
                assert attention_output is not None
                for values, value in zip(
                    batch_values,
                    compute_lambda_variants(residual, attention_output),
                    strict=True,
                ):
                    values.append(value.detach().cpu().double())
            batch_size = batch_values[0][0].shape[0]
            for name, values in zip(LAMBDA_VARIANT_NAMES, batch_values, strict=True):
                per_sample[name].append(torch.stack(values, dim=1))
            sample_count += batch_size
            batches_processed = batch_index + 1
            residuals[:] = [None] * num_layers
            attention_outputs[:] = [None] * num_layers
            if checkpoint_every and batches_processed % checkpoint_every == 0:
                save_checkpoint()
            if stop_requested:
                save_checkpoint()
                logger.info(
                    "Stopped ALiBi forward measurement; resume state saved",
                    batches_processed=batches_processed,
                    sample_count=sample_count,
                    checkpoint=str(ckpt_path),
                )
                return
    finally:
        for handle in handles:
            handle.remove()
        close_dataloader_iterator(data_iterator)
        del data_iterator
        del dataloader
        gc.collect()

    if sample_count == 0:
        raise RuntimeError("No samples were evaluated")
    if batches_processed < batch_limit:
        raise RuntimeError(f"Dataset ended after {batches_processed} of {batch_limit} batches")

    stacked = {name: torch.cat(per_sample[name], dim=0).numpy() for name in LAMBDA_VARIANT_NAMES}
    stats_path = output_dir / "alibi_forward_stats.npz"
    np.savez(
        stats_path,
        allow_pickle=True,
        model_id=np.asarray(cfg.hf_model_config.model_id),
        sequence_length=np.asarray(cfg.sequence_length),
        num_layers=np.asarray(num_layers),
        sample_count=np.asarray(sample_count),
        batches_processed=np.asarray(batches_processed),
        **{f"lambdas_{name}": values for name, values in stacked.items()},
    )
    ckpt_path.unlink(missing_ok=True)
    logger.info(
        "Saved ALiBi forward branch statistics",
        samples=sample_count,
        layers=num_layers,
        path=str(stats_path),
    )


if __name__ == "__main__":
    typer.run(main)
