"""Input-embedding next-token probability attribution measurement."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, Any, Self

import einops
import torch
from torch import Tensor, nn
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from jaxtyping import Float, Int
    import numpy as np
    from transformers import PreTrainedModel

    from src.util.configs import AttributionMeasurementConfig, EvalConfig
    from src.util.execution import CachedPromptStream

from src.util.checkpoint import (
    atomic_torch_save,
    atomic_write_npy,
    load_validated_checkpoint,
)
from src.util.execution import (
    GracefulStopContext,
    GradientMemoryScope,
    extract_model_revision,
    peak_gpu_memory_bytes,
    reset_peak_gpu_memory,
)
from src.util.logging import LoggerWrapper
from src.util.provenance import (
    ProvenanceMetadata,
    git_commit,
    package_versions,
    stage_provenance_is_complete,
    write_provenance_metadata,
)


def attribution_is_complete(*, output_dir: Path) -> bool:
    """
    Return whether `output_dir` holds a completed attribution measurement.

    Args:
        output_dir: Directory containing attribution measurement outputs.

    Returns:
        True when the output array and completed provenance record exist with an absent checkpoint file.

    """
    return (
        not (output_dir / "output_attribution_checkpoint.pt").exists()
        and (output_dir / "output_prob_input_grad_l2_mean.npy").exists()
        and stage_provenance_is_complete(output_dir, stage="attribution")
    )


def output_probability_attribution(
    model: PreTrainedModel,
    *,
    input_ids: Int[Tensor, "batch sequence_length"],
    attention_mask: Int[Tensor, "batch sequence_length"],
) -> tuple[Float[Tensor, "batch sequence_length"], Float[Tensor, " batch"]]:
    """
    Return per-token input-embedding gradient norms and predicted-token probabilities.

    Args:
        model: Causal language model evaluated in inference mode.
        input_ids: Token ID batch tensor.
        attention_mask: Binary attention mask matching `input_ids`.

    Returns:
        Pair containing per-token gradient L2 norms and maximum next-token probabilities.

    """
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    embed_device = embed.weight.device
    device_mask: Int[Tensor, "batch sequence_length"] = attention_mask.to(embed_device)
    inputs_embeds: Float[Tensor, "batch sequence_length hidden"] = embed(
        input_ids.to(embed_device)
    ).detach()
    inputs_embeds.requires_grad = True

    with GradientMemoryScope(model=model):
        outputs = model(
            inputs_embeds=inputs_embeds,
            attention_mask=device_mask,
            use_cache=False,
        )
        next_token_probabilities: Float[Tensor, "batch vocab"] = torch.softmax(
            outputs.logits[:, -1, :].float(),
            dim=-1,
        )
        predicted_probabilities: Float[Tensor, " batch"] = next_token_probabilities.max(
            dim=-1
        ).values
        gradients: Float[Tensor, "batch sequence_length hidden"] = torch.autograd.grad(
            predicted_probabilities.sum(),
            inputs_embeds,
        )[0]
    attribution: Float[Tensor, "batch sequence_length"] = gradients.float().norm(dim=-1)
    return attribution.detach(), predicted_probabilities.detach()


@dataclass
class AttributionAccumulatorState:
    """Mutable accumulator state persisted across attribution checkpoints."""

    attribution_sum: Float[Tensor, " sequence_length"]
    attribution_count: Int[Tensor, " sequence_length"]
    confidence_sum: float
    sample_count: int
    batches_processed: int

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
        return {
            "signature": dict(signature),
            "attribution_sum": self.attribution_sum,
            "attribution_count": self.attribution_count,
            "confidence_sum": self.confidence_sum,
            "sample_count": self.sample_count,
            "batches_processed": self.batches_processed,
        }

    @classmethod
    def from_checkpoint_payload(cls, payload: Mapping[str, Any]) -> Self:
        """
        Validate and reconstruct accumulator state from a loaded checkpoint dictionary.

        Args:
            payload: Loaded checkpoint mapping containing saved accumulator fields.

        Returns:
            Reconstructed `AttributionAccumulatorState` instance.

        """
        raw_sum = payload["attribution_sum"]
        raw_count = payload["attribution_count"]
        assert isinstance(raw_sum, Tensor)
        assert isinstance(raw_count, Tensor)
        return cls(
            attribution_sum=raw_sum,
            attribution_count=raw_count,
            confidence_sum=float(payload["confidence_sum"]),
            sample_count=int(payload["sample_count"]),
            batches_processed=int(payload["batches_processed"]),
        )


def _save_attribution_checkpoint(
    *,
    checkpoint_path: Path,
    signature: Mapping[str, Any],
    state: AttributionAccumulatorState,
    prompt_stream: CachedPromptStream,
) -> None:
    atomic_torch_save(state.to_checkpoint_payload(signature=signature), checkpoint_path)
    prompt_stream.flush_cache()


def _compute_attribution_mean(
    state: AttributionAccumulatorState,
    *,
    batch_limit: int,
) -> tuple[Float[np.ndarray, " sequence_length"], int, int, float]:
    batches_done = state.batches_processed
    sample_count = state.sample_count
    attribution_sum: Float[Tensor, " sequence_length"] = state.attribution_sum
    attribution_count: Int[Tensor, " sequence_length"] = state.attribution_count
    if batches_done != batch_limit:
        raise RuntimeError(
            f"Dataset ended after {batches_done} of {batch_limit} batches."
        )
    if sample_count == 0 or bool(torch.any(attribution_count == 0).item()):
        raise RuntimeError("No valid samples were measured for one or more positions.")
    attribution_mean: Float[np.ndarray, " sequence_length"] = (
        attribution_sum / attribution_count
    ).numpy()
    mean_predicted_probability = state.confidence_sum / sample_count
    return attribution_mean, batches_done, sample_count, mean_predicted_probability


def run_attribution_measurement(
    *,
    model: PreTrainedModel,
    eval_config: EvalConfig,
    attribution_config: AttributionMeasurementConfig,
    prompt_stream: CachedPromptStream,
    output_dir: Path,
    seed: int,
    checkpoint_every: int,
    no_resume: bool,
    stop_context: GracefulStopContext,
) -> bool:
    """
    Measure and save the corpus-mean final-output attribution profile.

    Args:
        model: Loaded causal language model.
        eval_config: Evaluation configuration specifying sequence length, batch limit, and dataset settings.
        attribution_config: Attribution-stage configuration overrides.
        prompt_stream: Cached stream supplying tokenized prompt batches.
        output_dir: Destination directory for attribution arrays, checkpoints, and provenance metadata.
        seed: Random seed recorded for determinism and checkpoint validation.
        checkpoint_every: Interval in batches between checkpoint writes, where zero disables periodic checkpoints.
        no_resume: Whether to recompute from scratch and ignore existing outputs.
        stop_context: Signal tracker controlling graceful checkpointed exits.

    Returns:
        True when the measurement finishes completely, and False when stopped early for resume.

    """
    if attribution_is_complete(output_dir=output_dir) and not no_resume:
        LoggerWrapper.info(
            "Skipping completed attribution measurement", output_dir=str(output_dir)
        )
        return True

    output_dir.mkdir(parents=True, exist_ok=True)
    reset_peak_gpu_memory()
    start_time = time.monotonic()
    batch_limit = (
        eval_config.num_batches
        if attribution_config.num_batches is None
        else attribution_config.num_batches
    )
    checkpoint_path = output_dir / "output_attribution_checkpoint.pt"
    if no_resume:
        checkpoint_path.unlink(missing_ok=True)
        (output_dir / "run_meta.json").unlink(missing_ok=True)
    signature: dict[str, Any] = {
        "model_id": eval_config.hf_model_config.model_id,
        "model_revision": eval_config.hf_model_config.revision,
        "dataset": eval_config.dataset_config.model_dump(mode="json"),
        "sequence_length": eval_config.sequence_length,
        "batch_size": eval_config.batch_size,
        "seed": seed,
    }
    saved = (
        None
        if no_resume
        else load_validated_checkpoint(checkpoint_path, signature=signature)
    )
    if saved is not None:
        state = AttributionAccumulatorState.from_checkpoint_payload(saved)
        LoggerWrapper.info(
            "Resuming attribution measurement",
            batches_processed=state.batches_processed,
            sample_count=state.sample_count,
        )
    else:
        attribution_sum: Float[Tensor, " sequence_length"] = torch.zeros(
            eval_config.sequence_length, dtype=torch.float64
        )
        attribution_count: Int[Tensor, " sequence_length"] = torch.zeros(
            eval_config.sequence_length, dtype=torch.int64
        )
        state = AttributionAccumulatorState(
            attribution_sum=attribution_sum,
            attribution_count=attribution_count,
            confidence_sum=0.0,
            sample_count=0,
            batches_processed=0,
        )

    start_batch = state.batches_processed
    progress = tqdm(
        prompt_stream.iter_batches(start_batch=start_batch, total_batches=batch_limit),
        initial=start_batch,
        total=batch_limit,
        desc="Output attribution",
    )
    for batch_index, batch in progress:
        attribution_result: tuple[
            Float[Tensor, "batch sequence_length"], Float[Tensor, " batch"]
        ] = output_probability_attribution(
            model,
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        attribution, confidence = attribution_result
        mask: Float[Tensor, "batch sequence_length"] = batch["attention_mask"].to(
            device=attribution.device,
            dtype=attribution.dtype,
        )
        state.attribution_sum += (
            einops.reduce(attribution * mask, "batch seq -> seq", "sum")
            .cpu()
            .to(torch.float64)
        )
        state.attribution_count += (
            einops.reduce(batch["attention_mask"], "batch seq -> seq", "sum")
            .cpu()
            .to(torch.int64)
        )
        state.confidence_sum += float(confidence.sum().item())
        state.sample_count += confidence.numel()
        state.batches_processed = batch_index + 1
        batches_done = state.batches_processed
        if checkpoint_every and batches_done % checkpoint_every == 0:
            _save_attribution_checkpoint(
                checkpoint_path=checkpoint_path,
                signature=signature,
                state=state,
                prompt_stream=prompt_stream,
            )
        if stop_context.stop_requested:
            _save_attribution_checkpoint(
                checkpoint_path=checkpoint_path,
                signature=signature,
                state=state,
                prompt_stream=prompt_stream,
            )
            LoggerWrapper.info(
                "Stopped attribution measurement; resume state saved",
                batches_processed=batches_done,
                sample_count=state.sample_count,
                checkpoint=str(checkpoint_path),
            )
            return False

    attribution_mean, batches_done, sample_count, mean_predicted_probability = (
        _compute_attribution_mean(state, batch_limit=batch_limit)
    )
    atomic_write_npy(
        output_dir / "output_prob_input_grad_l2_mean.npy", attribution_mean
    )
    metadata = ProvenanceMetadata(
        stage="attribution",
        completed=True,
        model_id=eval_config.hf_model_config.model_id,
        model_revision=extract_model_revision(
            model,
            fallback=eval_config.hf_model_config.revision,
        ),
        dataset=eval_config.dataset_config.model_dump(mode="json"),
        sequence_length=eval_config.sequence_length,
        seed=seed,
        sample_count=sample_count,
        runtime_seconds=time.monotonic() - start_time,
        peak_gpu_memory_bytes=peak_gpu_memory_bytes(),
        git_commit=git_commit(),
        package_versions=package_versions(),
        details={
            "batches_processed": batches_done,
            "mean_predicted_probability": mean_predicted_probability,
        },
    )
    write_provenance_metadata(output_dir / "run_meta.json", metadata=metadata)
    prompt_stream.flush_cache()
    checkpoint_path.unlink(missing_ok=True)
    LoggerWrapper.info(
        "Saved output attribution",
        samples=sample_count,
        output_dir=str(output_dir),
        mean_predicted_prob=mean_predicted_probability,
    )
    return True
