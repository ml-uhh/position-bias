"""Input-embedding next-token probability attribution measurement."""

from pathlib import Path
import time
from typing import Any

import einops
from jaxtyping import Float, Int
import torch
from torch import Tensor, nn
from tqdm import tqdm
from transformers import PreTrainedModel

from src.util.checkpoint import (
    atomic_torch_save,
    atomic_write_npy,
    load_validated_checkpoint,
)
from src.util.configs import AttributionMeasurementConfig, EvalConfig
from src.util.execution import (
    CachedPromptStream,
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
    """Return whether `output_prob_input_grad_l2_mean.npy` and completed provenance metadata exist in `output_dir`."""
    return (
        output_dir / "output_prob_input_grad_l2_mean.npy"
    ).exists() and stage_provenance_is_complete(output_dir, stage="attribution")


def output_probability_attribution(
    model: PreTrainedModel,
    input_ids: Int[Tensor, "batch seq"],
    attention_mask: Int[Tensor, "batch seq"],
) -> tuple[Float[Tensor, "batch seq"], Float[Tensor, " batch"]]:
    """Return per-token input-embedding gradient norms and predicted-token probabilities."""
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    embed_device = embed.weight.device
    device_mask = attention_mask.to(embed_device)
    inputs_embeds = embed(input_ids.to(embed_device)).detach()
    inputs_embeds.requires_grad = True

    with GradientMemoryScope(model):
        outputs = model(
            inputs_embeds=inputs_embeds,
            attention_mask=device_mask,
            use_cache=False,
        )
        next_token_probabilities = torch.softmax(outputs.logits[:, -1, :].float(), dim=-1)
        predicted_probabilities = next_token_probabilities.max(dim=-1).values
        gradients = torch.autograd.grad(predicted_probabilities.sum(), inputs_embeds)[0]
    attribution = gradients.float().norm(dim=-1)
    return attribution.detach(), predicted_probabilities.detach()


def _save_attribution_checkpoint(
    *,
    checkpoint_path: Path,
    signature: dict[str, Any],
    state: dict[str, Any],
    prompt_stream: CachedPromptStream,
) -> None:
    atomic_torch_save({"signature": signature, **state}, checkpoint_path)
    prompt_stream.flush_cache()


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
    """Measure and save the corpus-mean final-output attribution profile."""
    if attribution_is_complete(output_dir=output_dir) and not no_resume:
        LoggerWrapper.info("Skipping completed attribution measurement", output_dir=str(output_dir))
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
    signature: dict[str, Any] = {
        "model_id": eval_config.hf_model_config.model_id,
        "model_revision": eval_config.hf_model_config.revision,
        "dataset": eval_config.dataset_config.model_dump(mode="json"),
        "sequence_length": eval_config.sequence_length,
        "seed": seed,
    }
    saved = (
        None
        if no_resume
        else load_validated_checkpoint(checkpoint_path, signature=signature)
    )
    if saved is not None:
        saved.pop("signature", None)
        state = saved
        LoggerWrapper.info(
            "Resuming attribution measurement",
            batches_processed=int(state["batches_processed"]),
            sample_count=int(state["sample_count"]),
        )
    else:
        state = {
            "attribution_sum": torch.zeros(eval_config.sequence_length, dtype=torch.float64),
            "attribution_count": torch.zeros(eval_config.sequence_length, dtype=torch.int64),
            "confidence_sum": 0.0,
            "sample_count": 0,
            "batches_processed": 0,
        }

    start_batch = int(state["batches_processed"])
    progress = tqdm(
        prompt_stream.iter_batches(start_batch=start_batch, total_batches=batch_limit),
        initial=start_batch,
        total=batch_limit,
        desc="Output attribution",
    )
    for batch_index, batch in progress:
        attribution, confidence = output_probability_attribution(
            model,
            batch["input_ids"],
            batch["attention_mask"],
        )
        mask = batch["attention_mask"].to(device=attribution.device, dtype=attribution.dtype)
        state["attribution_sum"] += (
            einops.reduce(attribution * mask, "batch seq -> seq", "sum").cpu().to(torch.float64)
        )
        state["attribution_count"] += (
            einops.reduce(batch["attention_mask"], "batch seq -> seq", "sum").cpu().to(torch.int64)
        )
        state["confidence_sum"] = float(state["confidence_sum"]) + float(confidence.sum().item())
        state["sample_count"] = int(state["sample_count"]) + confidence.numel()
        state["batches_processed"] = batch_index + 1
        batches_done = int(state["batches_processed"])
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
                sample_count=int(state["sample_count"]),
                checkpoint=str(checkpoint_path),
            )
            return False

    batches_done = int(state["batches_processed"])
    sample_count = int(state["sample_count"])
    attribution_sum = state["attribution_sum"]
    attribution_count = state["attribution_count"]
    assert isinstance(attribution_sum, Tensor)
    assert isinstance(attribution_count, Tensor)
    if batches_done != batch_limit:
        raise RuntimeError(f"Dataset ended after {batches_done} of {batch_limit} batches.")
    if sample_count == 0 or bool(torch.any(attribution_count == 0).item()):
        raise RuntimeError("No valid samples were measured for one or more positions.")

    attribution_mean = (attribution_sum / attribution_count).numpy()
    atomic_write_npy(output_dir / "output_prob_input_grad_l2_mean.npy", attribution_mean)
    mean_predicted_probability = float(state["confidence_sum"]) / sample_count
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
