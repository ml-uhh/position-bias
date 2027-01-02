"""Unified forward branch-geometry, ALiBi attention-kernel, and RoPE transport-kernel measurement."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Self, get_args

import einops
from jaxtyping import Float, Int, Shaped
import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm
from transformers import PreTrainedModel

from src.metrics.metrics import LambdaVariant, RolloutVariant, compute_lambda_variants
from src.rollout.engine import rollout_last_rows
from src.util.checkpoint import (
    atomic_torch_save,
    atomic_write_npz,
    load_validated_checkpoint,
)
from src.util.configs import EvalConfig, ForwardMeasurementConfig
from src.util.execution import (
    CachedPromptStream,
    GracefulStopContext,
    extract_model_revision,
    peak_gpu_memory_bytes,
    reset_peak_gpu_memory,
)
from src.util.hooks import (
    AlibiAttentionCapture,
    BranchActivationCapture,
    TransportActivationCapture,
)
from src.util.logging import LoggerWrapper
from src.util.provenance import (
    ProvenanceMetadata,
    git_commit,
    package_versions,
    stage_provenance_is_complete,
    write_provenance_metadata,
)


def forward_is_complete(*, output_dir: Path) -> bool:
    """
    Return whether `output_dir` holds a completed forward measurement.

    Args:
        output_dir: Directory containing forward measurement outputs.

    Returns:
        True when the stats archive and completed provenance record exist with an absent checkpoint file.

    """
    return (
        not (output_dir / "forward_checkpoint.pt").exists()
        and (output_dir / "forward_stats.npz").exists()
        and stage_provenance_is_complete(
            output_dir,
            stage="forward",
        )
    )


def accumulate_mixed_kernel_sum(
    target: Float[Tensor, "layers sequence_length sequence_length"],
    *,
    attention: Float[Tensor, "batch layers sequence_length sequence_length"],
    lambdas: Float[Tensor, "batch layers"],
) -> None:
    """
    Accumulate mixed layerwise kernels on CPU to bound peak GPU memory.

    Args:
        target: Running CPU float64 sum of mixed kernels updated in place.
        attention: Per-batch layerwise attention or transport kernel tensor.
        lambdas: Per-sample, per-layer mixing coefficients matching `attention`.

    """
    cpu_lambdas: Float[Tensor, "batch layers"] = lambdas.detach().cpu().double()
    diagonal: Int[Tensor, " sequence_length"] = torch.arange(attention.shape[-1])
    for layer_idx in range(attention.shape[1]):
        layer_attention: Float[Tensor, "batch sequence_length sequence_length"] = (
            attention[:, layer_idx].detach().cpu().double()
        )
        layer_lambda: Float[Tensor, " batch"] = cpu_lambdas[:, layer_idx]
        weighted: Float[Tensor, "batch sequence_length sequence_length"] = (
            einops.rearrange(layer_lambda, "batch -> batch 1 1") * layer_attention
        )
        target[layer_idx] += einops.reduce(
            weighted, "batch query key -> query key", "sum"
        )
        target[layer_idx, diagonal, diagonal] += (1.0 - layer_lambda).sum()


def _build_capture(
    model: PreTrainedModel,
    *,
    forward_config: ForwardMeasurementConfig,
) -> BranchActivationCapture | AlibiAttentionCapture | TransportActivationCapture:
    match forward_config.mode:
        case "branch_only":
            return BranchActivationCapture.from_model(model)
        case "alibi_attention":
            return AlibiAttentionCapture.from_model(model)
        case "rope_transport" | "rope_kernel_only":
            return TransportActivationCapture.from_model(
                model,
                query_chunk_size=forward_config.query_chunk_size,
            )


@dataclass
class ForwardAccumulatorState:
    """Mutable accumulator state persisted across forward checkpoints."""

    branch_inner_products: list[Tensor]
    per_sample_lambdas: dict[str, list[Float[Tensor, "batch layers"]]]
    sample_count: int
    batches_processed: int
    transport_kernel_sum: (
        Float[Tensor, "layers sequence_length sequence_length"] | None
    ) = None
    mixed_kernel_sums: (
        dict[str, Float[Tensor, "layers sequence_length sequence_length"]] | None
    ) = None
    profile_sums: dict[str, Float[Tensor, " sequence_length"]] | None = None

    def to_checkpoint_payload(
        self,
        *,
        signature: Mapping[str, Any],
    ) -> dict[str, Any]:
        """
        Serialize accumulator state and run signature for atomic checkpoint persistence.

        Args:
            signature: Run signature stored alongside accumulator tensors for resume validation.

        Returns:
            Dictionary ready for `atomic_torch_save`.

        """
        payload: dict[str, Any] = {
            "signature": dict(signature),
            "branch_inner_products": self.branch_inner_products,
            "per_sample_lambdas": self.per_sample_lambdas,
            "sample_count": self.sample_count,
            "batches_processed": self.batches_processed,
        }
        if self.transport_kernel_sum is not None:
            payload["transport_kernel_sum"] = self.transport_kernel_sum
        if self.mixed_kernel_sums is not None:
            payload["mixed_kernel_sums"] = self.mixed_kernel_sums
        if self.profile_sums is not None:
            payload["profile_sums"] = self.profile_sums
        return payload

    @classmethod
    def from_checkpoint_payload(cls, payload: Mapping[str, Any]) -> Self:
        """
        Validate and reconstruct accumulator state from a loaded checkpoint dictionary.

        Args:
            payload: Loaded checkpoint mapping containing saved accumulator fields.

        Returns:
            Reconstructed `ForwardAccumulatorState` instance.

        """
        return cls(
            branch_inner_products=list(payload["branch_inner_products"]),
            per_sample_lambdas=dict(payload["per_sample_lambdas"]),
            sample_count=int(payload["sample_count"]),
            batches_processed=int(payload["batches_processed"]),
            transport_kernel_sum=payload.get("transport_kernel_sum"),
            mixed_kernel_sums=payload.get("mixed_kernel_sums"),
            profile_sums=payload.get("profile_sums"),
        )


def _init_accumulators(
    *,
    mode: str,
    num_layers: int,
    sequence_length: int,
) -> ForwardAccumulatorState:
    lambda_names: tuple[str, ...] = get_args(LambdaVariant)
    rollout_names: tuple[str, ...] = get_args(RolloutVariant)
    transport_kernel_sum = (
        torch.zeros(
            num_layers,
            sequence_length,
            sequence_length,
            dtype=torch.float64,
        )
        if mode in ("alibi_attention", "rope_transport", "rope_kernel_only")
        else None
    )
    mixed_kernel_sums = (
        {
            name: torch.zeros(
                num_layers, sequence_length, sequence_length, dtype=torch.float64
            )
            for name in lambda_names
        }
        if mode == "rope_transport"
        else None
    )
    profile_sums = (
        {
            name: torch.zeros(sequence_length, dtype=torch.float64)
            for name in rollout_names
        }
        if mode == "rope_transport"
        else None
    )
    return ForwardAccumulatorState(
        branch_inner_products=[],
        per_sample_lambdas={name: [] for name in lambda_names},
        sample_count=0,
        batches_processed=0,
        transport_kernel_sum=transport_kernel_sum,
        mixed_kernel_sums=mixed_kernel_sums,
        profile_sums=profile_sums,
    )


def _record_branch_batch(
    capture: BranchActivationCapture
    | AlibiAttentionCapture
    | TransportActivationCapture,
    *,
    state: ForwardAccumulatorState,
    target_device: torch.device | None,
) -> dict[str, Float[Tensor, "batch layers"]]:
    lambda_names: tuple[str, ...] = get_args(LambdaVariant)
    lambda_layers: list[list[Float[Tensor, " batch"]]] = [[], []]
    for raw_residual, raw_attention in capture.layer_pairs():
        residual = (
            raw_residual if target_device is None else raw_residual.to(target_device)
        )
        attention_output = (
            raw_attention if target_device is None else raw_attention.to(target_device)
        )
        pair_values = compute_lambda_variants(residual, attention_output)
        for values, value in zip(lambda_layers, pair_values, strict=True):
            values.append(value.detach().cpu().double())
    stacked: dict[str, Float[Tensor, "batch layers"]] = {
        name: torch.stack(values, dim=1)
        for name, values in zip(lambda_names, lambda_layers, strict=True)
    }
    for name, batch_lambda in stacked.items():
        state.per_sample_lambdas[name].append(batch_lambda)
    state.branch_inner_products.append(capture.branch_inner_products())
    return stacked


def _record_alibi_batch(
    capture: AlibiAttentionCapture,
    *,
    state: ForwardAccumulatorState,
) -> int:
    assert state.transport_kernel_sum is not None
    stacked_lambdas = _record_branch_batch(capture, state=state, target_device=None)
    attention_kernels: Float[Tensor, "batch layers sequence_length sequence_length"] = (
        capture.attention_kernels()
    )
    state.transport_kernel_sum += einops.reduce(
        attention_kernels,
        "batch layers query key -> layers query key",
        "sum",
    )
    return int(next(iter(stacked_lambdas.values())).shape[0])


def _record_transport_batch(
    capture: TransportActivationCapture,
    *,
    state: ForwardAccumulatorState,
    kernel_only: bool,
) -> int:
    assert state.transport_kernel_sum is not None
    transport_kernels: Float[Tensor, "batch layers sequence_length sequence_length"] = (
        capture.transport_kernels()
    )
    rollout_device = transport_kernels.device
    batch_size = int(transport_kernels.shape[0])
    state.transport_kernel_sum += einops.reduce(
        transport_kernels.detach().cpu().double(),
        "batch layers query key -> layers query key",
        "sum",
    )
    if kernel_only:
        return batch_size

    assert state.mixed_kernel_sums is not None
    assert state.profile_sums is not None
    stacked_lambdas = _record_branch_batch(
        capture, state=state, target_device=rollout_device
    )
    for name, batch_lambda in stacked_lambdas.items():
        accumulate_mixed_kernel_sum(
            state.mixed_kernel_sums[name],
            attention=transport_kernels,
            lambdas=batch_lambda,
        )

    reference_lambda: Float[Tensor, "batch layers"] = stacked_lambdas["norm_shapley"]
    variant_lambdas: dict[str, Float[Tensor, "batch layers"]] = {
        "attention_only": torch.ones_like(reference_lambda),
        "fixed_half": torch.full_like(reference_lambda, 0.5),
        **stacked_lambdas,
    }
    cpu_kernels: Float[np.ndarray, "batch layers sequence_length sequence_length"] = (
        transport_kernels.detach().cpu().double().numpy()
    )
    for name, batch_lambda in variant_lambdas.items():
        profiles: Float[np.ndarray, "batch sequence_length"] = rollout_last_rows(
            cpu_kernels,
            lambdas=batch_lambda.numpy(),
        )
        state.profile_sums[name] += torch.from_numpy(
            einops.reduce(profiles, "batch seq -> seq", "sum"),
        )
    return batch_size


def _build_forward_payload(
    state: ForwardAccumulatorState,
    *,
    eval_config: EvalConfig,
    forward_config: ForwardMeasurementConfig,
    num_layers: int,
) -> dict[str, Shaped[np.ndarray, "..."]]:
    sample_count = state.sample_count
    batches_processed = state.batches_processed
    payload: dict[str, Shaped[np.ndarray, ...]] = {
        "model_id": np.asarray(eval_config.hf_model_config.model_id),
        "sequence_length": np.asarray(eval_config.sequence_length),
        "num_layers": np.asarray(num_layers),
        "sample_count": np.asarray(sample_count),
        "batches_processed": np.asarray(batches_processed),
    }
    if forward_config.mode == "branch_only":
        payload["branch_inner_products"] = torch.cat(
            state.branch_inner_products, dim=0
        ).numpy()
        for name in get_args(LambdaVariant):
            payload[f"lambdas_{name}"] = torch.cat(
                state.per_sample_lambdas[name], dim=0
            ).numpy()
        return payload

    assert state.transport_kernel_sum is not None
    if forward_config.mode == "alibi_attention":
        payload["branch_inner_products"] = torch.cat(
            state.branch_inner_products, dim=0
        ).numpy()
        for name in get_args(LambdaVariant):
            payload[f"lambdas_{name}"] = torch.cat(
                state.per_sample_lambdas[name], dim=0
            ).numpy()
        payload["mean_transport_kernel"] = (
            (state.transport_kernel_sum / sample_count).float().numpy()
        )
        return payload

    is_kernel_only = forward_config.mode == "rope_kernel_only"
    payload["kernel_only"] = np.asarray(is_kernel_only)
    payload["mean_transport_kernel"] = (
        (state.transport_kernel_sum / sample_count).float().numpy()
    )
    if is_kernel_only:
        return payload

    assert state.mixed_kernel_sums is not None
    assert state.profile_sums is not None
    payload["branch_inner_products"] = torch.cat(
        state.branch_inner_products, dim=0
    ).numpy()
    for name in get_args(LambdaVariant):
        payload[f"lambdas_{name}"] = torch.cat(
            state.per_sample_lambdas[name], dim=0
        ).numpy()
        payload[f"mixed_kernel_{name}"] = (
            (state.mixed_kernel_sums[name] / sample_count).float().numpy()
        )
    for name in get_args(RolloutVariant):
        payload[f"input_profile_{name}"] = (
            state.profile_sums[name] / sample_count
        ).numpy()
    return payload


def _save_forward_checkpoint(
    *,
    checkpoint_path: Path,
    signature: Mapping[str, Any],
    state: ForwardAccumulatorState,
    prompt_stream: CachedPromptStream,
) -> None:
    atomic_torch_save(
        state.to_checkpoint_payload(signature=signature),
        checkpoint_path,
    )
    prompt_stream.flush_cache()


def _forward_batch_step(
    model: PreTrainedModel,
    *,
    capture: BranchActivationCapture
    | AlibiAttentionCapture
    | TransportActivationCapture,
    batch: dict[str, Int[Tensor, "batch sequence_length"]],
    state: ForwardAccumulatorState,
    mode: str,
) -> int:
    capture.clear()
    input_ids: Int[Tensor, "batch sequence_length"] = batch["input_ids"].to(
        model.device
    )
    attention_mask: Int[Tensor, "batch sequence_length"] = batch["attention_mask"].to(
        model.device
    )
    with torch.inference_mode():
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    if isinstance(capture, TransportActivationCapture):
        return _record_transport_batch(
            capture,
            state=state,
            kernel_only=mode == "rope_kernel_only",
        )
    if isinstance(capture, AlibiAttentionCapture):
        return _record_alibi_batch(capture, state=state)
    stacked = _record_branch_batch(capture, state=state, target_device=None)
    return int(next(iter(stacked.values())).shape[0])


def run_forward_measurement(
    *,
    model: PreTrainedModel,
    eval_config: EvalConfig,
    forward_config: ForwardMeasurementConfig,
    prompt_stream: CachedPromptStream,
    output_dir: Path,
    seed: int,
    checkpoint_every: int,
    no_resume: bool,
    stop_context: GracefulStopContext,
) -> bool:
    """
    Measure forward branch geometry, ALiBi attention kernels, and optional RoPE transport kernels.

    Args:
        model: Loaded causal language model.
        eval_config: Evaluation configuration specifying sequence length, batch limit, and dataset settings.
        forward_config: Forward-stage configuration specifying measurement mode and batch options.
        prompt_stream: Cached stream supplying tokenized prompt batches.
        output_dir: Destination directory for forward statistics, checkpoints, and provenance metadata.
        seed: Random seed recorded for determinism and checkpoint validation.
        checkpoint_every: Interval in batches between checkpoint writes, where zero disables periodic checkpoints.
        no_resume: Whether to recompute from scratch and ignore existing outputs.
        stop_context: Signal tracker controlling graceful checkpointed exits.

    Returns:
        True when the measurement finishes completely, and False when stopped early for resume.

    """
    if forward_is_complete(output_dir=output_dir) and not no_resume:
        LoggerWrapper.info(
            "Skipping completed forward measurement", output_dir=str(output_dir)
        )
        return True

    output_dir.mkdir(parents=True, exist_ok=True)
    reset_peak_gpu_memory()
    start_time = time.monotonic()
    batch_limit = (
        eval_config.num_batches
        if forward_config.num_batches is None
        else forward_config.num_batches
    )
    checkpoint_path = output_dir / "forward_checkpoint.pt"
    if no_resume:
        checkpoint_path.unlink(missing_ok=True)
        (output_dir / "run_meta.json").unlink(missing_ok=True)

    with _build_capture(model, forward_config=forward_config) as capture:
        num_layers = capture.num_layers
        signature: dict[str, Any] = {
            "model_id": eval_config.hf_model_config.model_id,
            "model_revision": eval_config.hf_model_config.revision,
            "dataset": eval_config.dataset_config.model_dump(mode="json"),
            "sequence_length": eval_config.sequence_length,
            "batch_size": eval_config.batch_size,
            "skip_batches": forward_config.skip_batches,
            "mode": forward_config.mode,
            "num_layers": num_layers,
            "seed": seed,
        }
        saved = (
            None
            if no_resume
            else load_validated_checkpoint(checkpoint_path, signature=signature)
        )
        if saved is not None:
            state = ForwardAccumulatorState.from_checkpoint_payload(saved)
            LoggerWrapper.info(
                "Resuming forward measurement",
                batches_processed=state.batches_processed,
                sample_count=state.sample_count,
                checkpoint=str(checkpoint_path),
            )
        else:
            state = _init_accumulators(
                mode=forward_config.mode,
                num_layers=num_layers,
                sequence_length=eval_config.sequence_length,
            )

        skip = forward_config.skip_batches
        start_batch = state.batches_processed
        progress = tqdm(
            prompt_stream.iter_batches(
                start_batch=skip + start_batch, total_batches=skip + batch_limit
            ),
            initial=start_batch,
            total=batch_limit,
            desc=f"Forward ({forward_config.mode})",
        )
        for batch_index, batch in progress:
            batch_size = _forward_batch_step(
                model,
                capture=capture,
                batch=batch,
                state=state,
                mode=forward_config.mode,
            )
            state.sample_count += batch_size
            state.batches_processed = batch_index - skip + 1
            batches_done = state.batches_processed
            if checkpoint_every and batches_done % checkpoint_every == 0:
                _save_forward_checkpoint(
                    checkpoint_path=checkpoint_path,
                    signature=signature,
                    state=state,
                    prompt_stream=prompt_stream,
                )
            if stop_context.stop_requested:
                _save_forward_checkpoint(
                    checkpoint_path=checkpoint_path,
                    signature=signature,
                    state=state,
                    prompt_stream=prompt_stream,
                )
                LoggerWrapper.info(
                    "Stopped forward measurement; resume state saved",
                    batches_processed=batches_done,
                    sample_count=state.sample_count,
                    checkpoint=str(checkpoint_path),
                )
                return False

    if state.sample_count == 0:
        raise RuntimeError("No samples were evaluated during forward measurement.")
    if state.batches_processed < batch_limit:
        raise RuntimeError(
            f"Dataset ended after {state.batches_processed} of {batch_limit} batches."
        )

    payload = _build_forward_payload(
        state,
        eval_config=eval_config,
        forward_config=forward_config,
        num_layers=num_layers,
    )
    stats_path = output_dir / "forward_stats.npz"
    atomic_write_npz(stats_path, compressed=False, arrays=payload)
    metadata = ProvenanceMetadata(
        stage="forward",
        completed=True,
        model_id=eval_config.hf_model_config.model_id,
        model_revision=extract_model_revision(
            model,
            fallback=eval_config.hf_model_config.revision,
        ),
        dataset=eval_config.dataset_config.model_dump(mode="json"),
        sequence_length=eval_config.sequence_length,
        seed=seed,
        sample_count=state.sample_count,
        runtime_seconds=time.monotonic() - start_time,
        peak_gpu_memory_bytes=peak_gpu_memory_bytes(),
        git_commit=git_commit(),
        package_versions=package_versions(),
        details={
            "mode": forward_config.mode,
            "batches_processed": state.batches_processed,
            "num_layers": num_layers,
            "skip_batches": forward_config.skip_batches,
        },
    )
    write_provenance_metadata(output_dir / "run_meta.json", metadata=metadata)
    prompt_stream.flush_cache()
    checkpoint_path.unlink(missing_ok=True)
    LoggerWrapper.info(
        "Saved forward statistics",
        mode=forward_config.mode,
        samples=state.sample_count,
        layers=num_layers,
        path=str(stats_path),
    )
    return True
