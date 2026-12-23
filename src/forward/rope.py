"""Measure forward-only transport kernels and mixing statistics for causal RoPE models."""

import os
from pathlib import Path
import signal
from types import FrameType
from typing import Annotated, Any, Protocol, cast

import numpy as np
import structlog
import torch
from torch import nn
from tqdm import tqdm
from transformers import enable_full_determinism
import typer

from src.dataset_wrapper import close_dataloader_iterator, setup_dataloader
from src.metrics.metrics import (
    LAMBDA_VARIANT_NAMES,
    ROLLOUT_VARIANT_NAMES,
    compute_lambda_variants,
)
from src.models.architecture import architecture_layers, load_causal_lm
from src.models.source_contributions import SourceContributionAttention
from src.rollout.main import rollout_last_rows
from src.util.configs import EvalConfig
from src.util.pydantic import load_config

logger = structlog.get_logger()


class ForwardSourceAttention(SourceContributionAttention, Protocol):
    """Attention-wrapper interface needed by RoPE forward source measurement."""

    def clear_source_projection_state(self) -> None:
        """Release source vectors captured for the current sample."""
        ...

    def value_source_removal_scores(
        self,
        decompositions: list[tuple[torch.Tensor | None, torch.Tensor]],
        query_chunk_size: int = 16,
    ) -> list[torch.Tensor]:
        """Calculate forward removal scores for each decomposition."""
        ...


HookOutput = torch.Tensor | tuple[torch.Tensor, ...]

_NORMALIZATION_EPSILON = 1e-30


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Write a restart checkpoint without exposing a partially written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _save_input_cache(
    batches: list[dict[str, torch.Tensor]],
    path: Path,
    signature: dict[str, Any],
) -> None:
    """Persist tokenized inputs so subsequent passes do not tokenize raw documents."""
    _atomic_torch_save(
        {
            "signature": signature,
            "batches": [
                {key: value.detach().cpu() for key, value in batch.items()} for batch in batches
            ],
        },
        path,
    )


def _load_input_cache(
    path: Path,
    signature: dict[str, Any],
) -> list[dict[str, torch.Tensor]]:
    """Load and validate a tokenized-input cache."""
    if not path.exists():
        return []
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("signature") != signature:
        raise ValueError(f"Input cache does not match this run: {path}")
    return saved["batches"]


def _row_normalize_with_identity(scores: torch.Tensor) -> torch.Tensor:
    denominator = scores.sum(dim=-1, keepdim=True)
    normalized = scores / denominator.clamp_min(_NORMALIZATION_EPSILON)
    zero_rows = denominator.squeeze(-1) <= _NORMALIZATION_EPSILON
    if torch.any(zero_rows):
        batch_indices, query_indices = zero_rows.nonzero(as_tuple=True)
        normalized[batch_indices, query_indices] = 0.0
        normalized[batch_indices, query_indices, query_indices] = 1.0
    return normalized


def _accumulate_mixed_kernel_sum(
    target: torch.Tensor,
    attention: torch.Tensor,
    lambdas: torch.Tensor,
) -> None:
    """Accumulate mixed kernels layerwise on CPU to bound peak GPU memory."""
    cpu_lambdas = lambdas.detach().cpu().double()
    diagonal = torch.arange(attention.shape[-1])
    for layer_idx in range(attention.shape[1]):
        layer_attention = attention[:, layer_idx].detach().cpu().double()
        layer_lambda = cpu_lambdas[:, layer_idx]
        target[layer_idx] += (layer_lambda[:, None, None] * layer_attention).sum(dim=0)
        target[layer_idx, diagonal, diagonal] += (1.0 - layer_lambda).sum()


def main(  # noqa: C901, PLR0912, PLR0915
    config_path: Annotated[Path, typer.Argument(help="Path to an EvalConfig YAML file.")],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Directory for forward statistics (defaults to <save_path>/forward).",
        ),
    ] = None,
    num_batches: Annotated[
        int | None,
        typer.Option(
            "--num-batches",
            help="Number of batches to process (defaults to eval_config.num_batches).",
        ),
    ] = None,
    skip_batches: Annotated[
        int,
        typer.Option("--skip-batches", help="Number of initial batches to skip."),
    ] = 0,
    query_chunk_size: Annotated[
        int,
        typer.Option("--query-chunk-size", help="Chunk size along query axis."),
    ] = 16,
    kernel_only: Annotated[
        bool,
        typer.Option(
            "--kernel-only",
            help="Only average unmixed projection-aware transport kernels.",
        ),
    ] = False,
    checkpoint_every: Annotated[
        int,
        typer.Option(
            "--checkpoint-every",
            help="Save restart state every N batches (0 disables).",
        ),
    ] = 25,
    checkpoint_path: Annotated[
        Path | None,
        typer.Option("--checkpoint-path", help="Override checkpoint path."),
    ] = None,
    input_cache: Annotated[
        Path | None,
        typer.Option("--input-cache", help="Override tokenized-input cache path."),
    ] = None,
    no_resume: Annotated[
        bool,
        typer.Option("--no-resume", help="Ignore any existing checkpoint and start fresh."),
    ] = False,
    cpu_threads: Annotated[
        int,
        typer.Option("--cpu-threads", help="Max PyTorch CPU threads (0 leaves unchanged)."),
    ] = 8,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for determinism.")] = 42,
) -> None:
    """Run forward source-contribution measurement for a causal RoPE model."""
    if checkpoint_every < 0:
        raise ValueError("--checkpoint-every must be nonnegative")
    if query_chunk_size < 1:
        raise ValueError("--query-chunk-size must be positive")
    if cpu_threads < 0:
        raise ValueError("--cpu-threads must be nonnegative")
    enable_full_determinism(seed, warn_only=True)
    if cpu_threads:
        torch.set_num_threads(cpu_threads)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    cfg = load_config(config_path, EvalConfig)
    num_batches = cfg.num_batches if num_batches is None else num_batches
    if num_batches < 1:
        raise ValueError("--num-batches must be positive")
    output_dir = output_dir if output_dir is not None else cfg.save_path / "forward"

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_path or (output_dir / "forward_checkpoint.pt")
    cache_path = input_cache or (output_dir / "tokenized_inputs.pt")

    model, tokenizer = load_causal_lm(cfg, eager_attention=True, wrap_attention=True)
    layers, attention_modules = architecture_layers(model)
    num_layers = len(layers)
    sequence_length = cfg.sequence_length

    run_signature = {
        "model_id": cfg.hf_model_config.model_id,
        "dataset": cfg.dataset_config.model_dump(mode="json"),
        "sequence_length": sequence_length,
        "skip_batches": skip_batches,
        "kernel_only": kernel_only,
        "num_layers": num_layers,
        "seed": seed,
    }
    input_signature = {
        "model_id": cfg.hf_model_config.model_id,
        "dataset": cfg.dataset_config.model_dump(mode="json"),
        "sequence_length": sequence_length,
        "skip_batches": skip_batches,
    }
    cached_inputs = _load_input_cache(cache_path, input_signature)

    residual_inputs: list[torch.Tensor | None] = [None] * num_layers
    attention_outputs: list[torch.Tensor | None] = [None] * num_layers
    transport_scores: list[torch.Tensor | None] = [None] * num_layers
    handles: list[torch.utils.hooks.RemovableHandle] = []

    for layer_idx, (layer, attn_module) in enumerate(zip(layers, attention_modules, strict=True)):
        wrapper = cast("ForwardSourceAttention", attn_module)
        required = (
            "capture_source_projection_state",
            "value_source_removal_scores",
            "clear_source_projection_state",
        )
        if not all(hasattr(wrapper, name) for name in required):
            raise TypeError(
                f"{type(wrapper).__name__} does not support forward source attribution",
            )
        wrapper.capture_source_projection_state = True

        def capture_residual(
            _module: nn.Module,
            hook_args: tuple[Any, ...],
            *,
            index: int = layer_idx,
        ) -> None:
            residual_inputs[index] = hook_args[0]

        def capture_attention_output(
            _module: nn.Module,
            _hook_args: tuple[Any, ...],
            output: HookOutput,
            *,
            index: int = layer_idx,
        ) -> None:
            attention_output = output[0] if isinstance(output, tuple) else output
            residual = residual_inputs[index]
            if residual is None:
                raise RuntimeError(f"Layer {index} residual was not captured")
            residual_inputs[index] = residual.to(
                attention_output.device, dtype=torch.float32
            ).detach()
            attention_outputs[index] = attention_output.detach()
            layer_wrapper = cast("ForwardSourceAttention", attention_modules[index])
            (attention_raw,) = layer_wrapper.value_source_removal_scores(
                [(None, attention_output.float())],
                query_chunk_size=query_chunk_size,
            )
            transport_scores[index] = _row_normalize_with_identity(attention_raw).detach()
            layer_wrapper.clear_source_projection_state()

        handles.append(layer.register_forward_pre_hook(capture_residual))
        handles.append(attn_module.register_forward_hook(capture_attention_output))

    mixed_kernel_sums = {
        name: torch.zeros(num_layers, sequence_length, sequence_length, dtype=torch.float64)
        for name in LAMBDA_VARIANT_NAMES
    }
    profile_sums = {
        name: torch.zeros(sequence_length, dtype=torch.float64) for name in ROLLOUT_VARIANT_NAMES
    }
    transport_kernel_sum = torch.zeros(
        num_layers, sequence_length, sequence_length, dtype=torch.float64
    )
    per_sample_lambdas: dict[str, list[torch.Tensor]] = {name: [] for name in LAMBDA_VARIANT_NAMES}
    sample_count = 0
    batches_processed = 0

    if ckpt_path.exists() and not no_resume:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if checkpoint.get("signature") != run_signature:
            raise ValueError(f"Checkpoint does not match this run: {ckpt_path}")
        mixed_kernel_sums = checkpoint["mixed_kernel_sums"]
        profile_sums = checkpoint["profile_sums"]
        transport_kernel_sum = checkpoint["transport_kernel_sum"]
        per_sample_lambdas = checkpoint["per_sample_lambdas"]
        sample_count = int(checkpoint["sample_count"])
        batches_processed = int(checkpoint["batches_processed"])
        logger.info(
            "Resuming RoPE forward measurement",
            checkpoint=str(ckpt_path),
            batches_processed=batches_processed,
            sample_count=sample_count,
        )

    def save_checkpoint() -> None:
        _atomic_torch_save(
            {
                "signature": run_signature,
                "mixed_kernel_sums": mixed_kernel_sums,
                "profile_sums": profile_sums,
                "transport_kernel_sum": transport_kernel_sum,
                "per_sample_lambdas": per_sample_lambdas,
                "sample_count": sample_count,
                "batches_processed": batches_processed,
            },
            ckpt_path,
        )
        _save_input_cache(cached_inputs, cache_path, input_signature)

    stop_requested = False

    def request_stop(_signum: int, _frame: FrameType | None) -> None:
        nonlocal stop_requested
        stop_requested = True
        logger.info("Stop requested; checkpointing after the current batch.")

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    source_iterator = None
    try:
        if len(cached_inputs) < num_batches:
            source_iterator = iter(setup_dataloader(cfg, tokenizer))
            source_skip = skip_batches + len(cached_inputs)
            for _ in tqdm(range(source_skip), desc="Skipping cached corpus samples"):
                try:
                    next(source_iterator)
                except StopIteration:
                    source_iterator = None
                    break
        progress = tqdm(
            range(batches_processed, num_batches),
            initial=batches_processed,
            total=num_batches,
            desc="Corpus samples",
        )
        for batch_index in progress:
            if batch_index < len(cached_inputs):
                inputs = cached_inputs[batch_index]
            else:
                if source_iterator is None:
                    break
                try:
                    inputs = next(source_iterator)
                except StopIteration:
                    break
                cached_inputs.append(
                    {key: value.detach().cpu() for key, value in inputs.items()},
                )
            residual_inputs[:] = [None] * num_layers
            attention_outputs[:] = [None] * num_layers
            transport_scores[:] = [None] * num_layers
            with torch.inference_mode():
                model(
                    input_ids=inputs["input_ids"].to(model.device),
                    attention_mask=inputs["attention_mask"].to(model.device),
                    use_cache=False,
                )

            score_values = [value for value in transport_scores if value is not None]
            if len(score_values) != num_layers:
                raise RuntimeError("Not all projected attention kernels were captured")
            rollout_device = score_values[0].device
            transport_kernels = torch.stack(
                [value.to(rollout_device) for value in score_values],
                dim=1,
            ).float()
            batch_size = transport_kernels.shape[0]
            transport_kernel_sum += transport_kernels.detach().cpu().double().sum(dim=0)

            if not kernel_only:
                lambda_layers: list[list[torch.Tensor]] = [[], []]
                for residual, attention_output in zip(
                    residual_inputs, attention_outputs, strict=True
                ):
                    if residual is None or attention_output is None:
                        raise RuntimeError("Layer state missing while computing lambda")
                    for values, value in zip(
                        lambda_layers,
                        compute_lambda_variants(
                            residual.to(rollout_device),
                            attention_output.to(rollout_device),
                        ),
                        strict=True,
                    ):
                        values.append(value)

                stacked_lambdas = {
                    name: torch.stack(values, dim=1)
                    for name, values in zip(LAMBDA_VARIANT_NAMES, lambda_layers, strict=True)
                }
                for name, batch_lambda in stacked_lambdas.items():
                    per_sample_lambdas[name].append(batch_lambda.detach().cpu().double())
                    _accumulate_mixed_kernel_sum(
                        mixed_kernel_sums[name],
                        transport_kernels,
                        batch_lambda,
                    )

                reference_lambda = stacked_lambdas["norm_shapley"]
                variant_lambdas = {
                    "attention_only": torch.ones_like(reference_lambda),
                    "fixed_half": torch.full_like(reference_lambda, 0.5),
                    **stacked_lambdas,
                }
                for name, batch_lambda in variant_lambdas.items():
                    profile_sums[name] += (
                        rollout_last_rows(transport_kernels, batch_lambda)
                        .detach()
                        .cpu()
                        .double()
                        .sum(dim=0)
                    )

            sample_count += batch_size
            batches_processed += 1
            if checkpoint_every and batches_processed % checkpoint_every == 0:
                save_checkpoint()
            if stop_requested:
                save_checkpoint()
                break
    finally:
        close_dataloader_iterator(source_iterator)
        for handle in handles:
            handle.remove()

    if stop_requested:
        logger.info(
            "Stopped RoPE forward measurement; resume state saved",
            batches_processed=batches_processed,
            sample_count=sample_count,
            checkpoint=str(ckpt_path),
        )
        return

    if sample_count == 0:
        raise RuntimeError("No samples were processed")

    stats_path = output_dir / "forward_stats.npz"
    if kernel_only:
        np.savez(
            stats_path,
            allow_pickle=True,
            model_id=np.asarray(cfg.hf_model_config.model_id),
            sequence_length=np.asarray(sequence_length),
            num_layers=np.asarray(num_layers),
            sample_count=np.asarray(sample_count),
            batches_processed=np.asarray(batches_processed),
            kernel_only=np.asarray(kernel_only),
            mean_transport_kernel=(transport_kernel_sum / sample_count).float().numpy(),
        )
        _save_input_cache(cached_inputs, cache_path, input_signature)
        ckpt_path.unlink(missing_ok=True)
        logger.info(
            "Saved corpus-averaged unmixed RoPE transport kernels",
            samples=sample_count,
            path=str(stats_path),
        )
        return

    payload: dict[str, np.ndarray] = {
        "model_id": np.asarray(cfg.hf_model_config.model_id),
        "sequence_length": np.asarray(sequence_length),
        "num_layers": np.asarray(num_layers),
        "sample_count": np.asarray(sample_count),
        "batches_processed": np.asarray(batches_processed),
        "kernel_only": np.asarray(kernel_only),
        "mean_transport_kernel": (transport_kernel_sum / sample_count).float().numpy(),
    }
    for name in LAMBDA_VARIANT_NAMES:
        payload[f"lambdas_{name}"] = torch.cat(per_sample_lambdas[name], dim=0).numpy()
        payload[f"mixed_kernel_{name}"] = (mixed_kernel_sums[name] / sample_count).float().numpy()
    for name in ROLLOUT_VARIANT_NAMES:
        payload[f"input_profile_{name}"] = (profile_sums[name] / sample_count).numpy()

    np.savez(stats_path, allow_pickle=True, **payload)
    _save_input_cache(cached_inputs, cache_path, input_signature)
    ckpt_path.unlink(missing_ok=True)
    logger.info(
        "Saved RoPE forward statistics",
        samples=sample_count,
        layers=num_layers,
        path=str(stats_path),
    )


if __name__ == "__main__":
    typer.run(main)
