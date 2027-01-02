"""Matched-prompt token blank-out and probability-gradient validation measurement."""

import hashlib
from pathlib import Path
import time
from typing import Any

import einops
from jaxtyping import Float, Int, Shaped
import numpy as np
import torch
from torch import Tensor, nn
from tqdm import tqdm
from transformers import PreTrainedModel

from src.blankout.evaluate import paper_rollout_profiles
from src.metrics.metrics import normalized_wasserstein_1
from src.util.checkpoint import atomic_write_csv, atomic_write_npz
from src.util.configs import BlankoutMeasurementConfig, EvalConfig
from src.util.execution import (
    CachedPromptStream,
    GracefulStopContext,
    GradientMemoryScope,
    extract_model_revision,
    peak_gpu_memory_bytes,
    reset_peak_gpu_memory,
)
from src.util.logging import LoggerWrapper
from src.util.profiles import normalize_profile
from src.util.provenance import (
    ProvenanceMetadata,
    git_commit,
    package_versions,
    read_provenance_metadata,
    stage_provenance_is_complete,
    write_provenance_metadata,
)


def blankout_is_complete(*, output_dir: Path) -> bool:
    """
    Return whether `output_dir` holds a completed blank-out run.

    Args:
        output_dir: Directory containing blank-out measurement outputs.

    Returns:
        True when the archive and completed provenance record exist.

    """
    return (
        output_dir / "blankout_profiles.npz"
    ).exists() and stage_provenance_is_complete(
        output_dir,
        stage="blankout",
    )


def blank_positions(
    base_embeds: Float[Tensor, "1 sequence_length hidden"],
    positions: Int[Tensor, " batch"],
) -> Float[Tensor, "batch sequence_length hidden"]:
    """
    Build a perturbation batch that zeros one embedding row per sample.

    Args:
        base_embeds: Unperturbed single-prompt input embedding tensor.
        positions: Token indices zeroed in each row of the resulting batch.

    Returns:
        Perturbed embedding batch with one blanked position per sample.

    """
    batch_size = int(positions.shape[0])
    emb: Float[Tensor, "batch sequence_length hidden"] = einops.repeat(
        base_embeds,
        "1 seq hidden -> batch seq hidden",
        batch=batch_size,
    ).clone()
    emb[torch.arange(batch_size, device=positions.device), positions, :] = 0.0
    return emb


@torch.no_grad()
def blankout_profile(
    model: PreTrainedModel,
    *,
    input_ids: Int[Tensor, "..."],
    attention_mask: Int[Tensor, "..."],
    position_batch_size: int,
) -> tuple[Float[Tensor, " sequence_length"], int, float]:
    """
    Compute per-position blank-out influence for a single prompt.

    Args:
        model: Causal language model evaluated on perturbed embeddings.
        input_ids: Single-prompt token ID tensor.
        attention_mask: Attention mask matching `input_ids`.
        position_batch_size: Number of blanked token positions evaluated per forward batch.

    Returns:
        Tuple containing absolute target-logit changes per position, original argmax target token ID, and baseline target logit.

    """
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    flat_ids: Int[Tensor, " sequence_length"] = einops.rearrange(
        input_ids.to(device), "... -> (...)"
    )
    flat_mask: Int[Tensor, " sequence_length"] = einops.rearrange(
        attention_mask.to(device), "... -> (...)"
    )
    seq_len = int(flat_ids.shape[0])

    base_embeds: Float[Tensor, "1 sequence_length hidden"] = einops.rearrange(
        embed(flat_ids),
        "seq hidden -> 1 seq hidden",
    )
    mask_row: Int[Tensor, "1 sequence_length"] = einops.rearrange(
        flat_mask, "seq -> 1 seq"
    )
    base_logits: Float[Tensor, " vocab"] = (
        model(inputs_embeds=base_embeds, attention_mask=mask_row, use_cache=False)
        .logits[0, -1]
        .float()
    )
    target_id = int(base_logits.argmax().item())
    z0 = float(base_logits[target_id].item())

    scores: Float[Tensor, " sequence_length"] = torch.zeros(
        seq_len, dtype=torch.float64
    )
    for start in range(0, seq_len, position_batch_size):
        positions: Int[Tensor, " batch"] = torch.arange(
            start,
            min(start + position_batch_size, seq_len),
            device=device,
        )
        perturbed: Float[Tensor, "batch sequence_length hidden"] = blank_positions(
            base_embeds, positions
        )
        mask: Int[Tensor, "batch sequence_length"] = einops.repeat(
            flat_mask,
            "seq -> batch seq",
            batch=int(positions.shape[0]),
        )
        logits: Float[Tensor, " batch"] = (
            model(inputs_embeds=perturbed, attention_mask=mask, use_cache=False)
            .logits[:, -1, target_id]
            .float()
        )
        scores[start : start + int(positions.shape[0])] = (
            (z0 - logits).abs().double().cpu()
        )

    return scores, target_id, z0


def probability_gradient(
    model: PreTrainedModel,
    *,
    input_ids: Int[Tensor, "1 sequence_length"],
    attention_mask: Int[Tensor, "1 sequence_length"],
    target: int,
) -> Float[Tensor, " sequence_length"]:
    """
    Compute per-position input-embedding L2 gradient norms for a fixed target token.

    Args:
        model: Causal language model evaluated with gradient checkpointing and CPU offloading.
        input_ids: Single-prompt token ID tensor.
        attention_mask: Attention mask matching `input_ids`.
        target: Target token ID whose probability is differentiated with respect to input embeddings.

    Returns:
        Float64 CPU vector holding per-position gradient L2 norms.

    """
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    embeddings: Float[Tensor, "1 sequence_length hidden"] = embed(
        input_ids.to(device)
    ).detach()
    embeddings.requires_grad = True
    with GradientMemoryScope(model=model):
        logits: Float[Tensor, "1 vocab"] = (
            model(
                inputs_embeds=embeddings,
                attention_mask=attention_mask.to(device),
                use_cache=False,
            )
            .logits[:, -1]
            .float()
        )
        probabilities: Float[Tensor, "1 vocab"] = logits.softmax(-1)
        if int(probabilities.argmax(-1).item()) != target:
            raise RuntimeError(
                "Unperturbed target changed between blank-out and gradient forwards."
            )
        gradient: Float[Tensor, "1 sequence_length hidden"] = torch.autograd.grad(
            probabilities[:, target].sum(),
            embeddings,
        )[0]
    return gradient.float().norm(dim=-1)[0].detach().double().cpu()


def save_blankout_results(
    *,
    output_dir: Path,
    blanks: list[Float[np.ndarray, " sequence_length"]],
    gradients: list[Float[np.ndarray, " sequence_length"]],
    ids: list[Int[np.ndarray, " sequence_length"]],
    targets: list[int],
    metadata: ProvenanceMetadata,
    rollout_path: Path | None,
) -> None:
    """
    Persist aggregated blank-out and gradient profiles, metrics CSV, and `run_meta.json`.

    Args:
        output_dir: Destination directory for blank-out outputs.
        blanks: Per-prompt raw blank-out score vectors.
        gradients: Per-prompt raw probability-gradient score vectors.
        ids: Per-prompt token ID vectors matching `blanks` and `gradients`.
        targets: Per-prompt original argmax target token IDs.
        metadata: Provenance metadata updated with the saved sample count.
        rollout_path: Optional rollout NPZ bundle included in the Wasserstein metrics table.

    """
    braw: Float[np.ndarray, "samples sequence_length"] = np.stack(blanks)
    graw: Float[np.ndarray, "samples sequence_length"] = np.stack(gradients)
    b_profile: Float[np.ndarray, " sequence_length"] = normalize_profile(
        einops.reduce(braw, "batch seq -> seq", "mean"),
    )
    g_profile: Float[np.ndarray, " sequence_length"] = normalize_profile(
        einops.reduce(graw, "batch seq -> seq", "mean"),
    )
    profiles: dict[str, Float[np.ndarray, " sequence_length"]] = {
        "blankout": b_profile,
        "matched_probability_gradient": g_profile,
    }
    if rollout_path is not None:
        with np.load(rollout_path, allow_pickle=False) as saved:
            profiles.update(paper_rollout_profiles(saved))
    rows = [
        {
            "profile": name,
            "w1_to_blankout": normalized_wasserstein_1(b_profile, profile),
            "w1_to_matched_gradient": normalized_wasserstein_1(g_profile, profile),
        }
        for name, profile in profiles.items()
    ]
    arrays: dict[str, Shaped[np.ndarray, ...]] = {
        "blankout_raw": braw,
        "probability_gradient_raw": graw,
        "input_ids": np.stack(ids),
        "target_ids": np.asarray(targets),
        **profiles,
    }
    updated_metadata = metadata.model_copy(update={"sample_count": len(blanks)})
    if not updated_metadata.completed:
        write_provenance_metadata(
            output_dir / "run_meta.json",
            metadata=updated_metadata,
        )
    atomic_write_npz(
        output_dir / "blankout_profiles.npz", compressed=True, arrays=arrays
    )
    atomic_write_csv(output_dir / "metrics.csv", rows)
    if updated_metadata.completed:
        write_provenance_metadata(
            output_dir / "run_meta.json",
            metadata=updated_metadata,
        )


def _check_blankout_metadata_matches(
    *,
    previous_meta: ProvenanceMetadata,
    meta_path: Path,
    eval_config: EvalConfig,
    expected_model_revision: str | None,
    seed: int,
) -> None:
    if previous_meta.stage != "blankout":
        raise ValueError(
            f"Expected blankout provenance in {meta_path}, got {previous_meta.stage}."
        )
    if (
        previous_meta.model_id != eval_config.hf_model_config.model_id
        or previous_meta.model_revision != expected_model_revision
        or previous_meta.dataset != eval_config.dataset_config.model_dump(mode="json")
        or previous_meta.sequence_length != eval_config.sequence_length
    ):
        raise ValueError(
            "Existing checkpoint uses a different model, revision, corpus, or sequence length."
        )
    if previous_meta.seed != seed:
        raise ValueError("Existing checkpoint uses a different seed.")


def _validate_blankout_state(
    *,
    model: PreTrainedModel,
    output_dir: Path,
    eval_config: EvalConfig,
    blankout_config: BlankoutMeasurementConfig,
    seed: int,
    no_resume: bool,
) -> tuple[
    list[Float[np.ndarray, " sequence_length"]],
    list[Float[np.ndarray, " sequence_length"]],
    list[Int[np.ndarray, " sequence_length"]],
    list[int],
    ProvenanceMetadata,
    list[str],
    dict[str, Any],
]:
    if blankout_config.rollout_profiles is not None:
        with np.load(blankout_config.rollout_profiles, allow_pickle=False) as saved:
            for key, profile in paper_rollout_profiles(saved).items():
                if profile.shape != (eval_config.sequence_length,):
                    raise ValueError(f"Wrong sequence length in saved rollout: {key}.")

    result_path = output_dir / "blankout_profiles.npz"
    meta_path = output_dir / "run_meta.json"
    details: dict[str, Any] = {
        "protocol": "zero embedding; fixed original argmax next-token logit; absolute logit change",
        "gradient_target": "original argmax next-token probability; input embedding L2 gradient norm",
        "aggregation": "normalize corpus mean of raw per-prompt scores",
        "requested_samples": blankout_config.num_samples,
        "position_batch_size": blankout_config.position_batch_size,
        "rollout_profiles": (
            str(blankout_config.rollout_profiles)
            if blankout_config.rollout_profiles is not None
            else None
        ),
        "prompt_sha256": [],
    }
    expected_model_revision = extract_model_revision(
        model,
        fallback=eval_config.hf_model_config.revision,
    )
    metadata = ProvenanceMetadata(
        stage="blankout",
        completed=False,
        model_id=eval_config.hf_model_config.model_id,
        model_revision=expected_model_revision,
        dataset=eval_config.dataset_config.model_dump(mode="json"),
        sequence_length=eval_config.sequence_length,
        seed=seed,
        sample_count=0,
        runtime_seconds=0.0,
        peak_gpu_memory_bytes=0,
        git_commit=git_commit(),
        package_versions=package_versions(),
        details=details,
    )
    output_has_files = output_dir.exists() and any(output_dir.iterdir())
    if not output_has_files or no_resume:
        return [], [], [], [], metadata, [], details

    if not result_path.exists() or not meta_path.exists():
        raise ValueError(
            "Output directory is non-empty and lacks a complete resumable checkpoint."
        )
    previous_meta = read_provenance_metadata(meta_path)
    _check_blankout_metadata_matches(
        previous_meta=previous_meta,
        meta_path=meta_path,
        eval_config=eval_config,
        expected_model_revision=expected_model_revision,
        seed=seed,
    )
    with np.load(result_path, allow_pickle=False) as saved:
        blanks = list(saved["blankout_raw"])
        gradients = list(saved["probability_gradient_raw"])
        ids = list(saved["input_ids"])
        targets = [int(value) for value in saved["target_ids"]]
    if len(blanks) > blankout_config.num_samples:
        raise ValueError("Existing checkpoint has more samples than requested.")
    prompt_hashes = [
        hashlib.sha256(np.asarray(row, dtype="<i8").tobytes()).hexdigest()
        for row in ids
    ]
    details["prompt_sha256"] = prompt_hashes
    details["resumed_from_samples"] = len(blanks)
    LoggerWrapper.info("Resuming blank-out measurement", completed_samples=len(blanks))
    return blanks, gradients, ids, targets, metadata, prompt_hashes, details


def _prepare_blankout_output_dir(*, output_dir: Path, no_resume: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if no_resume:
        for filename in ("run_meta.json", "blankout_profiles.npz", "metrics.csv"):
            (output_dir / filename).unlink(missing_ok=True)


def run_blankout_measurement(
    *,
    model: PreTrainedModel,
    eval_config: EvalConfig,
    blankout_config: BlankoutMeasurementConfig,
    prompt_stream: CachedPromptStream,
    output_dir: Path,
    seed: int,
    checkpoint_every: int,
    no_resume: bool,
    stop_context: GracefulStopContext,
) -> bool:
    """
    Run matched-prompt token blank-out and probability-gradient validation.

    Args:
        model: Loaded causal language model.
        eval_config: Evaluation configuration specifying sequence length and dataset settings.
        blankout_config: Blank-out stage configuration specifying prompt count and chunk size.
        prompt_stream: Cached stream supplying tokenized prompts.
        output_dir: Destination directory for blank-out archives, metrics, and provenance metadata.
        seed: Random seed recorded for determinism and resume validation.
        checkpoint_every: Interval in prompts between checkpoint writes, where zero disables periodic checkpoints.
        no_resume: Whether to recompute from scratch and ignore existing outputs.
        stop_context: Signal tracker controlling graceful checkpointed exits.

    Returns:
        True when the measurement finishes completely, and False when stopped early for resume.

    """
    if blankout_is_complete(output_dir=output_dir) and not no_resume:
        LoggerWrapper.info(
            "Skipping completed blank-out measurement", output_dir=str(output_dir)
        )
        return True

    blanks, gradients, ids, targets, metadata, prompt_hashes, details = (
        _validate_blankout_state(
            model=model,
            output_dir=output_dir,
            eval_config=eval_config,
            blankout_config=blankout_config,
            seed=seed,
            no_resume=no_resume,
        )
    )
    _prepare_blankout_output_dir(output_dir=output_dir, no_resume=no_resume)
    reset_peak_gpu_memory()
    started = time.monotonic()
    start_prompt = len(blanks)
    progress = tqdm(
        prompt_stream.iter_prompts(
            start_prompt=start_prompt,
            total_prompts=blankout_config.num_samples,
        ),
        initial=start_prompt,
        total=blankout_config.num_samples,
        desc="Blank-out validation",
    )
    stopped = False
    completed = False
    try:
        for _prompt_index, sample in progress:
            token_ids: Int[Tensor, "1 sequence_length"] = sample["input_ids"]
            mask: Int[Tensor, "1 sequence_length"] = sample["attention_mask"]
            if not bool(mask.all()):
                raise ValueError(
                    "Blank-out validation requires full-length unpadded prompts."
                )
            b_scores: Float[Tensor, " sequence_length"]
            b_scores, target, _ = blankout_profile(
                model,
                input_ids=token_ids,
                attention_mask=mask,
                position_batch_size=blankout_config.position_batch_size,
            )
            g_scores: Float[Tensor, " sequence_length"] = probability_gradient(
                model,
                input_ids=token_ids,
                attention_mask=mask,
                target=target,
            )
            blanks.append(b_scores.numpy())
            gradients.append(g_scores.numpy())
            ids.append(token_ids[0].cpu().numpy())
            targets.append(target)
            prompt_hashes.append(
                hashlib.sha256(ids[-1].astype("<i8").tobytes()).hexdigest(),
            )
            details["prompt_sha256"] = list(prompt_hashes)
            if checkpoint_every and len(blanks) % checkpoint_every == 0:
                metadata = metadata.model_copy(
                    update={
                        "completed": False,
                        "runtime_seconds": time.monotonic() - started,
                        "peak_gpu_memory_bytes": peak_gpu_memory_bytes(),
                        "details": dict(details),
                    },
                )
                save_blankout_results(
                    output_dir=output_dir,
                    blanks=blanks,
                    gradients=gradients,
                    ids=ids,
                    targets=targets,
                    metadata=metadata,
                    rollout_path=blankout_config.rollout_profiles,
                )
                prompt_stream.flush_cache()
            if stop_context.stop_requested:
                stopped = True
                LoggerWrapper.info(
                    "Stopped blank-out measurement; resume state saved",
                    completed_samples=len(blanks),
                    output_dir=str(output_dir),
                )
                break
        if not stopped:
            if len(blanks) != blankout_config.num_samples:
                raise RuntimeError(
                    "Dataset ended before the requested blank-out sample count."
                )
            completed = True
    finally:
        if blanks:
            metadata = metadata.model_copy(
                update={
                    "completed": completed,
                    "runtime_seconds": time.monotonic() - started,
                    "peak_gpu_memory_bytes": peak_gpu_memory_bytes(),
                    "details": dict(details),
                },
            )
            save_blankout_results(
                output_dir=output_dir,
                blanks=blanks,
                gradients=gradients,
                ids=ids,
                targets=targets,
                metadata=metadata,
                rollout_path=blankout_config.rollout_profiles,
            )
            prompt_stream.flush_cache()

    if stopped:
        return False
    LoggerWrapper.info(
        "Saved blank-out validation results",
        samples=len(blanks),
        output_dir=str(output_dir),
    )
    return True
