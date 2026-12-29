"""Matched-prompt token blank-out and probability-gradient validation measurement."""

import csv
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import einops
from jaxtyping import Float, Int
import numpy as np
from numpy.typing import NDArray
import structlog
import torch
from torch import Tensor, nn
from tqdm import tqdm
from transformers import PreTrainedModel

from src.blankout.evaluate import paper_rollout_profiles
from src.metrics.metrics import normalized_wasserstein_1
from src.util.checkpoint import atomic_write_json, atomic_write_npz
from src.util.configs import BlankoutMeasurementConfig, EvalConfig
from src.util.execution import CachedPromptStream, GracefulStopContext
from src.util.profiles import normalize_profile

logger = structlog.get_logger()


def blankout_is_complete(*, output_dir: Path) -> bool:
    """Return whether `output_dir` holds a completed blank-out run."""
    manifest_path = output_dir / "manifest.json"
    result_path = output_dir / "blankout_profiles.npz"
    if not manifest_path.exists() or not result_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return bool(manifest.get("completed"))


def blank_positions(
    base_embeds: Float[Tensor, "1 seq hidden"],
    positions: Int[Tensor, " batch"],
) -> Float[Tensor, "batch seq hidden"]:
    """Build a perturbation batch that zeros one embedding row per sample."""
    batch_size = int(positions.shape[0])
    emb = einops.repeat(base_embeds, "1 seq hidden -> batch seq hidden", batch=batch_size).clone()
    emb[torch.arange(batch_size, device=positions.device), positions, :] = 0.0
    return emb


@torch.no_grad()
def blankout_profile(
    model: PreTrainedModel,
    input_ids: Int[Tensor, "..."],
    attention_mask: Int[Tensor, "..."],
    *,
    position_batch_size: int,
) -> tuple[Float[Tensor, " seq"], int, float]:
    """Compute per-position blank-out influence for a single prompt."""
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    flat_ids = einops.rearrange(input_ids.to(device), "... -> (...)")
    flat_mask = einops.rearrange(attention_mask.to(device), "... -> (...)")
    seq_len = int(flat_ids.shape[0])

    base_embeds = einops.rearrange(embed(flat_ids), "seq hidden -> 1 seq hidden")
    mask_row = einops.rearrange(flat_mask, "seq -> 1 seq")
    base_logits = (
        model(inputs_embeds=base_embeds, attention_mask=mask_row, use_cache=False)
        .logits[0, -1]
        .float()
    )
    target_id = int(base_logits.argmax().item())
    z0 = float(base_logits[target_id].item())

    scores = torch.zeros(seq_len, dtype=torch.float64)
    for start in range(0, seq_len, position_batch_size):
        positions = torch.arange(
            start,
            min(start + position_batch_size, seq_len),
            device=device,
        )
        perturbed = blank_positions(base_embeds, positions)
        mask = einops.repeat(flat_mask, "seq -> batch seq", batch=int(positions.shape[0]))
        logits = (
            model(inputs_embeds=perturbed, attention_mask=mask, use_cache=False)
            .logits[:, -1, target_id]
            .float()
        )
        scores[start : start + int(positions.shape[0])] = (z0 - logits).abs().double().cpu()

    return scores, target_id, z0


def probability_gradient(
    model: PreTrainedModel,
    input_ids: Int[Tensor, "1 seq"],
    attention_mask: Int[Tensor, "1 seq"],
    *,
    target: int,
) -> Float[Tensor, " seq"]:
    """Compute per-position input-embedding L2 gradient norms for a fixed target token."""
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    embeddings = embed(input_ids.to(device)).detach()
    embeddings.requires_grad = True
    logits = (
        model(
            inputs_embeds=embeddings,
            attention_mask=attention_mask.to(device),
            use_cache=False,
        )
        .logits[:, -1]
        .float()
    )
    probabilities = logits.softmax(-1)
    if int(probabilities.argmax(-1).item()) != target:
        raise RuntimeError("Unperturbed target changed between blank-out and gradient forwards.")
    gradient = torch.autograd.grad(probabilities[:, target].sum(), embeddings)[0]
    return gradient.float().norm(dim=-1)[0].detach().double().cpu()


def save_blankout_results(
    *,
    output_dir: Path,
    blanks: list[NDArray[np.float64]],
    gradients: list[NDArray[np.float64]],
    ids: list[NDArray[np.int64]],
    targets: list[int],
    meta: dict[str, Any],
    rollout_path: Path | None,
) -> None:
    """Persist aggregated blank-out and gradient profiles, metrics CSV, and manifest JSON."""
    braw = np.stack(blanks)
    graw = np.stack(gradients)
    b_profile = normalize_profile(einops.reduce(braw, "batch seq -> seq", "mean"))
    g_profile = normalize_profile(einops.reduce(graw, "batch seq -> seq", "mean"))
    profiles: dict[str, NDArray[np.float64]] = {
        "blankout": b_profile,
        "matched_probability_gradient": g_profile,
    }
    if rollout_path is not None:
        with np.load(rollout_path) as saved:
            profiles.update(paper_rollout_profiles(saved))
            if "measured" in saved:
                profiles["archival_gradient_reference"] = normalize_profile(saved["measured"])
    rows = [
        {
            "profile": name,
            "w1_to_blankout": normalized_wasserstein_1(b_profile, profile),
            "w1_to_matched_gradient": normalized_wasserstein_1(g_profile, profile),
        }
        for name, profile in profiles.items()
    ]
    arrays: dict[str, NDArray[Any]] = {
        "blankout_raw": braw,
        "probability_gradient_raw": graw,
        "input_ids": np.stack(ids),
        "target_ids": np.asarray(targets),
        **profiles,
    }
    atomic_write_npz(output_dir / "blankout_profiles.npz", compressed=True, arrays=arrays)
    csv_path = output_dir / "metrics.csv"
    temporary_csv = csv_path.with_suffix(".csv.tmp")
    with temporary_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary_csv.replace(csv_path)
    meta["completed_samples"] = len(blanks)
    atomic_write_json(meta, output_dir / "manifest.json")


def _validate_blankout_state(
    *,
    output_dir: Path,
    eval_config: EvalConfig,
    blankout_config: BlankoutMeasurementConfig,
    seed: int,
    no_resume: bool,
) -> tuple[
    list[NDArray[np.float64]],
    list[NDArray[np.float64]],
    list[NDArray[np.int64]],
    list[int],
    dict[str, Any],
]:
    if eval_config.disable_causal_mask:
        raise ValueError("Blank-out validation requires the causal model.")
    if blankout_config.rollout_profiles is not None:
        with np.load(blankout_config.rollout_profiles) as saved:
            for key, profile in paper_rollout_profiles(saved).items():
                if profile.shape != (eval_config.sequence_length,):
                    raise ValueError(f"Wrong sequence length in saved rollout: {key}.")

    result_path = output_dir / "blankout_profiles.npz"
    manifest_path = output_dir / "manifest.json"
    meta: dict[str, Any] = {
        "protocol": "zero embedding; fixed original argmax next-token logit; absolute logit change",
        "gradient_target": "original argmax next-token probability; input embedding L2 gradient norm",
        "aggregation": "normalize corpus mean of raw per-prompt scores",
        "config": eval_config.model_dump(mode="json"),
        "seed": seed,
        "requested_samples": blankout_config.num_samples,
        "position_batch_size": blankout_config.position_batch_size,
        "rollout_profiles": str(blankout_config.rollout_profiles),
        "completed": False,
        "torch_version": torch.__version__,
        "prompt_sha256": [],
    }
    output_has_files = output_dir.exists() and any(output_dir.iterdir())
    if not output_has_files or no_resume:
        return [], [], [], [], meta

    if not result_path.exists() or not manifest_path.exists():
        raise ValueError("Output directory is non-empty and lacks a complete resumable checkpoint.")
    previous_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    previous_config = previous_meta.get("config", {})
    current_config = eval_config.model_dump(mode="json")
    signature_fields = ("sequence_length", "hf_model_config", "dataset_config")
    if any(previous_config.get(field) != current_config.get(field) for field in signature_fields):
        raise ValueError("Existing checkpoint uses a different model, corpus, or sequence length.")
    if previous_meta.get("seed") != seed:
        raise ValueError("Existing checkpoint uses a different seed.")
    with np.load(result_path) as saved:
        blanks = list(saved["blankout_raw"])
        gradients = list(saved["probability_gradient_raw"])
        ids = list(saved["input_ids"])
        targets = [int(value) for value in saved["target_ids"]]
    if len(blanks) > blankout_config.num_samples:
        raise ValueError("Existing checkpoint has more samples than requested.")
    meta["prompt_sha256"] = list(previous_meta.get("prompt_sha256", []))
    meta["resumed_from_samples"] = len(blanks)
    logger.info("Resuming blank-out measurement", completed_samples=len(blanks))
    return blanks, gradients, ids, targets, meta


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
    """Run matched-prompt token blank-out and probability-gradient validation."""
    if blankout_is_complete(output_dir=output_dir) and not no_resume:
        logger.info("Skipping completed blank-out measurement", output_dir=str(output_dir))
        return True

    blanks, gradients, ids, targets, meta = _validate_blankout_state(
        output_dir=output_dir,
        eval_config=eval_config,
        blankout_config=blankout_config,
        seed=seed,
        no_resume=no_resume,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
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
    try:
        for _prompt_index, sample in progress:
            token_ids = sample["input_ids"]
            mask = sample["attention_mask"]
            if not bool(mask.all()):
                raise ValueError("Blank-out validation requires full-length unpadded prompts.")
            b_scores, target, _ = blankout_profile(
                model,
                token_ids,
                mask,
                position_batch_size=blankout_config.position_batch_size,
            )
            g_scores = probability_gradient(model, token_ids, mask, target=target)
            blanks.append(b_scores.numpy())
            gradients.append(g_scores.numpy())
            ids.append(token_ids[0].cpu().numpy())
            targets.append(target)
            meta["prompt_sha256"].append(
                hashlib.sha256(ids[-1].astype("<i8").tobytes()).hexdigest(),
            )
            meta["elapsed_seconds"] = time.monotonic() - started
            if checkpoint_every and len(blanks) % checkpoint_every == 0:
                save_blankout_results(
                    output_dir=output_dir,
                    blanks=blanks,
                    gradients=gradients,
                    ids=ids,
                    targets=targets,
                    meta=meta,
                    rollout_path=blankout_config.rollout_profiles,
                )
                prompt_stream.flush_cache()
            if stop_context.stop_requested:
                stopped = True
                logger.info(
                    "Stopped blank-out measurement; resume state saved",
                    completed_samples=len(blanks),
                    output_dir=str(output_dir),
                )
                break
        if not stopped:
            if len(blanks) != blankout_config.num_samples:
                raise RuntimeError("Dataset ended before the requested blank-out sample count.")
            meta["completed"] = True
    finally:
        if blanks:
            meta["elapsed_seconds"] = time.monotonic() - started
            save_blankout_results(
                output_dir=output_dir,
                blanks=blanks,
                gradients=gradients,
                ids=ids,
                targets=targets,
                meta=meta,
                rollout_path=blankout_config.rollout_profiles,
            )
            prompt_stream.flush_cache()

    if stopped:
        return False
    logger.info("Saved blank-out validation results", samples=len(blanks), output_dir=str(output_dir))
    return True
