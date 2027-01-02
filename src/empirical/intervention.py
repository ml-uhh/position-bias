"""Single-load attention-branch beta-scaling intervention measurement."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Self

import einops
from jaxtyping import Float, Int
import numpy as np
import torch
from torch import Tensor, nn
from tqdm import tqdm
from transformers import PreTrainedModel, Qwen2ForCausalLM, Qwen3ForCausalLM
from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM

from src.intervention.intervention import BetaScale
from src.util.checkpoint import (
    atomic_torch_save,
    atomic_write_json,
    atomic_write_npz,
    load_validated_checkpoint,
    read_npz_arrays,
)
from src.util.configs import EvalConfig, InterventionMeasurementConfig
from src.util.execution import (
    CachedPromptStream,
    GracefulStopContext,
    GradientMemoryScope,
    extract_model_revision,
    peak_gpu_memory_bytes,
    reset_peak_gpu_memory,
)
from src.util.hooks import BranchActivationCapture
from src.util.logging import LoggerWrapper
from src.util.provenance import (
    ProvenanceMetadata,
    git_commit,
    package_versions,
    stage_provenance_is_complete,
    write_provenance_metadata,
)

BETA_ONE_LOGIT_RTOL = 1e-2
BETA_ONE_LOGIT_ATOL = 1e-2


def is_rope_model(model: PreTrainedModel) -> bool:
    """
    Return whether `model` uses a RoPE causal LM architecture.

    Args:
        model: Loaded causal language model instance.

    Returns:
        True when `model` is a supported Qwen2, Qwen3, or SmolLM3 causal LM.

    """
    return isinstance(model, (Qwen2ForCausalLM, Qwen3ForCausalLM, SmolLM3ForCausalLM))


def validate_rope_intervention_prerequisites(
    *,
    model: PreTrainedModel,
    save_path: Path,
    forward_enabled_in_run: bool,
) -> None:
    """
    Ensure RoPE interventions have transport kernels available before GPU work begins.

    Args:
        model: Loaded causal language model instance.
        save_path: Run root directory containing `forward/forward_stats.npz`.
        forward_enabled_in_run: Whether the forward stage is enabled in the same invocation.

    """
    if not is_rope_model(model) or forward_enabled_in_run:
        return
    forward_stats = save_path / "forward" / "forward_stats.npz"
    if not forward_stats.exists():
        raise FileNotFoundError(
            f"RoPE intervention requires forward transport statistics at {forward_stats}."
        )


def intervention_is_complete(
    *,
    output_dir: Path,
    intervention_config: InterventionMeasurementConfig,
) -> bool:
    """
    Return whether `output_dir` holds a completed intervention measurement.

    Args:
        output_dir: Directory containing intervention stage outputs.
        intervention_config: Intervention configuration listing required beta conditions.

    Returns:
        True when all expected intervention files and completed provenance records exist with absent checkpoint files.

    """
    return (
        not (output_dir / "baseline_checkpoint.pt").exists()
        and (output_dir / "prompt_manifest.npz").exists()
        and (output_dir / "baseline_branch_stats.npz").exists()
        and stage_provenance_is_complete(output_dir, stage="intervention")
        and all(
            not (output_dir / f"beta_{beta}" / "beta_gradient_checkpoint.pt").exists()
            and (output_dir / f"beta_{beta}" / "beta_outputs.npz").exists()
            and stage_provenance_is_complete(
                output_dir / f"beta_{beta}", stage="intervention_beta"
            )
            for beta in intervention_config.betas
        )
    )


def _clear_intervention_outputs(
    *,
    output_dir: Path,
    betas: Sequence[float],
) -> None:
    for filename in (
        "run_meta.json",
        "prompt_manifest.npz",
        "baseline_branch_stats.npz",
        "baseline_checkpoint.pt",
    ):
        (output_dir / filename).unlink(missing_ok=True)
    for beta_value in betas:
        beta_dir = output_dir / f"beta_{beta_value}"
        for filename in (
            "run_meta.json",
            "beta_outputs.npz",
            "prompt_ids.json",
            "beta_gradient_checkpoint.pt",
        ):
            (beta_dir / filename).unlink(missing_ok=True)


def capture_branch_statistics(
    model: PreTrainedModel,
    *,
    input_ids: Int[Tensor, "1 sequence_length"],
    attention_mask: Int[Tensor, "1 sequence_length"],
) -> Float[Tensor, "layers 3"]:
    """
    Return per-layer `[||r||^2, ||a||^2, <r, a>]` for a single prompt.

    Args:
        model: Causal language model evaluated under branch capture hooks.
        input_ids: Single-prompt token ID tensor.
        attention_mask: Attention mask matching `input_ids`.

    Returns:
        Float tensor of shape `(layers, 3)` holding branch norms and inner products.

    """
    with BranchActivationCapture.from_model(model) as capture, torch.no_grad():
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        inner_products: Float[Tensor, "1 layers 3"] = capture.branch_inner_products()
    if inner_products.shape[0] != 1:
        raise ValueError(
            f"Expected single-prompt batch size 1, got {inner_products.shape[0]}."
        )
    return inner_products[0]


def process_beta_prompt(
    model: PreTrainedModel,
    *,
    beta: float,
    input_ids: Int[Tensor, "1 sequence_length"],
    attention_mask: Int[Tensor, "1 sequence_length"],
    target_id: int,
) -> tuple[Float[Tensor, " sequence_length"], Float[Tensor, " vocab"]]:
    """
    Compute the raw gradient-norm profile and final-position logits for one prompt under `beta`.

    Args:
        model: Causal language model whose attention branches are scaled by `beta`.
        beta: Multiplicative scale factor applied to pre-residual attention outputs.
        input_ids: Single-prompt token ID tensor.
        attention_mask: Attention mask matching `input_ids`.
        target_id: Fixed target token ID whose probability is differentiated with respect to input embeddings.

    Returns:
        Pair containing the float64 CPU gradient-norm profile and final-position logits.

    """
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    device_ids: Int[Tensor, "1 sequence_length"] = input_ids.to(device)
    device_mask: Int[Tensor, "1 sequence_length"] = attention_mask.to(device)

    inputs_embeds: Float[Tensor, "1 sequence_length hidden"] = embed(
        device_ids
    ).detach()
    inputs_embeds.requires_grad = True

    with BetaScale(model=model, beta=beta), GradientMemoryScope(model=model):
        outputs = model(
            inputs_embeds=inputs_embeds, attention_mask=device_mask, use_cache=False
        )
        final_logits: Float[Tensor, " vocab"] = outputs.logits[0, -1, :].float()
        probs: Float[Tensor, " vocab"] = torch.softmax(final_logits, dim=-1)
        grad: Float[Tensor, "1 sequence_length hidden"] = torch.autograd.grad(
            probs[target_id], inputs_embeds
        )[0]
    grad_norm: Float[Tensor, "1 sequence_length"] = grad.norm(dim=-1)
    mask: Float[Tensor, "1 sequence_length"] = device_mask.to(dtype=grad_norm.dtype)
    score: Float[Tensor, " sequence_length"] = (
        einops.rearrange(grad_norm * mask, "1 seq -> seq")
        .detach()
        .to(torch.float64)
        .cpu()
    )
    return score, final_logits.detach().cpu()


def _verify_beta_one_matches_unmodified(
    model: PreTrainedModel,
    *,
    input_ids: Int[Tensor, "1 sequence_length"],
    attention_mask: Int[Tensor, "1 sequence_length"],
    beta_one_logits: Float[Tensor, " vocab"],
    prompt_idx: int,
) -> None:
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    with torch.no_grad():
        unmodified_logits: Float[Tensor, " vocab"] = (
            model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                use_cache=False,
            )
            .logits[0, -1, :]
            .float()
            .cpu()
        )
    max_abs_diff = float((unmodified_logits - beta_one_logits).abs().max())
    assert torch.allclose(
        unmodified_logits,
        beta_one_logits,
        rtol=BETA_ONE_LOGIT_RTOL,
        atol=BETA_ONE_LOGIT_ATOL,
    ), (
        f"Prompt {prompt_idx}: beta=1.0 diverges from the unmodified model (max abs logit diff={max_abs_diff:.6f})."
    )


@dataclass(frozen=True)
class PromptManifest:
    """Validated intervention prompt manifest arrays."""

    input_ids: Int[np.ndarray, "prompts sequence_length"]
    attention_mask: Int[np.ndarray, "prompts sequence_length"]
    target_ids: Int[np.ndarray, " prompts"]
    prompt_ids: list[str]

    @classmethod
    def from_npz(cls, path: Path) -> Self:
        """
        Load and validate an intervention prompt manifest NPZ archive.

        Args:
            path: Path to `prompt_manifest.npz`.

        Returns:
            Populated `PromptManifest` instance.

        """
        arrays = read_npz_arrays(path)
        return cls(
            input_ids=np.asarray(arrays["input_ids"]),
            attention_mask=np.asarray(arrays["attention_mask"]),
            target_ids=np.asarray(arrays["target_ids"]),
            prompt_ids=[str(item) for item in arrays["prompt_ids"].tolist()],
        )


def _measure_baseline_from_existing_manifest(
    model: PreTrainedModel,
    *,
    eval_config: EvalConfig,
    manifest: PromptManifest,
    branch_stats_path: Path,
    checkpoint_path: Path,
    seed: int,
    checkpoint_every: int,
    no_resume: bool,
    stop_context: GracefulStopContext,
) -> bool:
    input_ids_all: Int[Tensor, "prompts sequence_length"] = torch.from_numpy(
        manifest.input_ids
    )
    attention_mask_all: Int[Tensor, "prompts sequence_length"] = torch.from_numpy(
        manifest.attention_mask,
    )
    prompt_ids = manifest.prompt_ids
    num_prompts = int(input_ids_all.shape[0])
    signature: dict[str, Any] = {
        "model_id": eval_config.hf_model_config.model_id,
        "model_revision": eval_config.hf_model_config.revision,
        "sequence_length": eval_config.sequence_length,
        "num_prompts": num_prompts,
        "seed": seed,
        "stage": "branch_stats_only",
    }
    saved = (
        None
        if no_resume
        else load_validated_checkpoint(checkpoint_path, signature=signature)
    )
    statistics_list: list[Float[Tensor, "layers 3"]] = (
        list(saved["statistics"]) if saved is not None else []
    )
    start_idx = len(statistics_list)
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device

    for index in tqdm(
        range(start_idx, num_prompts),
        initial=start_idx,
        total=num_prompts,
        desc="Baseline branch stats",
    ):
        input_ids: Int[Tensor, "1 sequence_length"] = einops.rearrange(
            input_ids_all[index], "seq -> 1 seq"
        ).to(device)
        attention_mask: Int[Tensor, "1 sequence_length"] = einops.rearrange(
            attention_mask_all[index], "seq -> 1 seq"
        ).to(device)
        statistics_list.append(
            capture_branch_statistics(
                model,
                input_ids=input_ids,
                attention_mask=attention_mask,
            ),
        )
        done = index + 1
        if checkpoint_every and done % checkpoint_every == 0:
            atomic_torch_save(
                {"signature": signature, "statistics": statistics_list}, checkpoint_path
            )
        if stop_context.stop_requested:
            atomic_torch_save(
                {"signature": signature, "statistics": statistics_list}, checkpoint_path
            )
            LoggerWrapper.info(
                "Stopped baseline branch capture; resume state saved",
                completed_prompts=done,
            )
            return False

    _write_baseline_branch_stats(
        branch_stats_path=branch_stats_path,
        statistics_list=statistics_list,
        prompt_ids=prompt_ids,
        eval_config=eval_config,
    )
    checkpoint_path.unlink(missing_ok=True)
    return True


def _write_baseline_branch_stats(
    *,
    branch_stats_path: Path,
    statistics_list: list[Float[Tensor, "layers 3"]],
    prompt_ids: list[str],
    eval_config: EvalConfig,
) -> None:
    atomic_write_npz(
        branch_stats_path,
        compressed=False,
        arrays={
            "statistics": torch.stack(statistics_list).to(torch.float64).cpu().numpy(),
            "prompt_ids": np.asarray(prompt_ids),
            "model_id": np.asarray(eval_config.hf_model_config.model_id),
            "sequence_length": np.asarray(eval_config.sequence_length),
            "definition": np.asarray("frobenius_norm_shapley"),
            "columns": np.asarray(
                ["residual_squared_norm", "attention_squared_norm", "inner_product"],
            ),
        },
    )


def _save_baseline_checkpoint(
    *,
    checkpoint_path: Path,
    signature: Mapping[str, Any],
    input_ids_list: list[Int[Tensor, " sequence_length"]],
    attention_mask_list: list[Int[Tensor, " sequence_length"]],
    target_ids_list: list[int],
    statistics_list: list[Float[Tensor, "layers 3"]],
    prompt_stream: CachedPromptStream,
) -> None:
    atomic_torch_save(
        {
            "signature": dict(signature),
            "input_ids": input_ids_list,
            "attention_mask": attention_mask_list,
            "target_ids": target_ids_list,
            "statistics": statistics_list,
        },
        checkpoint_path,
    )
    prompt_stream.flush_cache()


def _load_or_init_baseline_state(
    *,
    checkpoint_path: Path,
    signature: Mapping[str, Any],
    no_resume: bool,
) -> tuple[
    list[Int[Tensor, " sequence_length"]],
    list[Int[Tensor, " sequence_length"]],
    list[int],
    list[Float[Tensor, "layers 3"]],
]:
    saved = (
        None
        if no_resume
        else load_validated_checkpoint(checkpoint_path, signature=signature)
    )
    if saved is None:
        return [], [], [], []
    return (
        list(saved["input_ids"]),
        list(saved["attention_mask"]),
        [int(value) for value in saved["target_ids"]],
        list(saved["statistics"]),
    )


def _ensure_manifest_and_branch_stats(
    model: PreTrainedModel,
    *,
    eval_config: EvalConfig,
    intervention_config: InterventionMeasurementConfig,
    prompt_stream: CachedPromptStream,
    output_dir: Path,
    seed: int,
    checkpoint_every: int,
    no_resume: bool,
    stop_context: GracefulStopContext,
) -> bool:
    manifest_path = output_dir / "prompt_manifest.npz"
    branch_stats_path = output_dir / "baseline_branch_stats.npz"
    checkpoint_path = output_dir / "baseline_checkpoint.pt"
    if no_resume:
        checkpoint_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        branch_stats_path.unlink(missing_ok=True)
    if (
        manifest_path.exists()
        and branch_stats_path.exists()
        and not checkpoint_path.exists()
        and not no_resume
    ):
        return True

    if manifest_path.exists() and not branch_stats_path.exists() and not no_resume:
        manifest = PromptManifest.from_npz(manifest_path)
        return _measure_baseline_from_existing_manifest(
            model,
            eval_config=eval_config,
            manifest=manifest,
            branch_stats_path=branch_stats_path,
            checkpoint_path=checkpoint_path,
            seed=seed,
            checkpoint_every=checkpoint_every,
            no_resume=no_resume,
            stop_context=stop_context,
        )

    num_prompts = intervention_config.num_prompts
    signature: dict[str, Any] = {
        "model_id": eval_config.hf_model_config.model_id,
        "model_revision": eval_config.hf_model_config.revision,
        "dataset": eval_config.dataset_config.model_dump(mode="json"),
        "sequence_length": eval_config.sequence_length,
        "num_prompts": num_prompts,
        "seed": seed,
        "stage": "manifest_and_branch_stats",
    }
    input_ids_list, attention_mask_list, target_ids_list, statistics_list = (
        _load_or_init_baseline_state(
            checkpoint_path=checkpoint_path,
            signature=signature,
            no_resume=no_resume,
        )
    )
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    start_prompt = len(target_ids_list)

    with BranchActivationCapture.from_model(model) as capture, torch.no_grad():
        progress = tqdm(
            prompt_stream.iter_prompts(
                start_prompt=start_prompt, total_prompts=num_prompts
            ),
            initial=start_prompt,
            total=num_prompts,
            desc="Intervention baseline",
        )
        for prompt_index, prompt in progress:
            input_ids: Int[Tensor, "1 sequence_length"] = prompt["input_ids"]
            attention_mask: Int[Tensor, "1 sequence_length"] = prompt["attention_mask"]
            capture.clear()
            logits: Float[Tensor, " vocab"] = (
                model(
                    input_ids=input_ids.to(device),
                    attention_mask=attention_mask.to(device),
                    use_cache=False,
                )
                .logits[0, -1, :]
                .float()
            )
            input_ids_list.append(input_ids[0].cpu())
            attention_mask_list.append(attention_mask[0].cpu())
            target_ids_list.append(int(logits.argmax().item()))
            statistics_list.append(capture.branch_inner_products()[0])

            done = prompt_index + 1
            if checkpoint_every and done % checkpoint_every == 0:
                _save_baseline_checkpoint(
                    checkpoint_path=checkpoint_path,
                    signature=signature,
                    input_ids_list=input_ids_list,
                    attention_mask_list=attention_mask_list,
                    target_ids_list=target_ids_list,
                    statistics_list=statistics_list,
                    prompt_stream=prompt_stream,
                )
            if stop_context.stop_requested:
                _save_baseline_checkpoint(
                    checkpoint_path=checkpoint_path,
                    signature=signature,
                    input_ids_list=input_ids_list,
                    attention_mask_list=attention_mask_list,
                    target_ids_list=target_ids_list,
                    statistics_list=statistics_list,
                    prompt_stream=prompt_stream,
                )
                LoggerWrapper.info(
                    "Stopped baseline capture; resume state saved",
                    completed_prompts=done,
                )
                return False

    if len(target_ids_list) != num_prompts:
        raise RuntimeError(
            f"Dataset ended after {len(target_ids_list)} of {num_prompts} intervention prompts."
        )

    prompt_ids = [f"prompt:{idx}" for idx in range(num_prompts)]
    atomic_write_npz(
        manifest_path,
        compressed=False,
        arrays={
            "input_ids": torch.stack(input_ids_list).cpu().numpy(),
            "attention_mask": torch.stack(attention_mask_list).cpu().numpy(),
            "target_ids": np.asarray(target_ids_list, dtype=np.int64),
            "prompt_ids": np.asarray(prompt_ids),
        },
    )
    _write_baseline_branch_stats(
        branch_stats_path=branch_stats_path,
        statistics_list=statistics_list,
        prompt_ids=prompt_ids,
        eval_config=eval_config,
    )
    prompt_stream.flush_cache()
    checkpoint_path.unlink(missing_ok=True)
    LoggerWrapper.info(
        "Saved intervention manifest and baseline branch stats", prompts=num_prompts
    )
    return True


def _run_beta_condition(
    model: PreTrainedModel,
    *,
    manifest: PromptManifest,
    beta: float,
    output_dir: Path,
    eval_config: EvalConfig,
    seed: int,
    checkpoint_every: int,
    no_resume: bool,
    stop_context: GracefulStopContext,
) -> bool:
    outputs_path = output_dir / "beta_outputs.npz"
    checkpoint_path = output_dir / "beta_gradient_checkpoint.pt"
    if (
        outputs_path.exists()
        and not checkpoint_path.exists()
        and stage_provenance_is_complete(output_dir, stage="intervention_beta")
        and not no_resume
    ):
        LoggerWrapper.info(
            "Skipping completed beta condition", beta=beta, output_dir=str(output_dir)
        )
        return True

    output_dir.mkdir(parents=True, exist_ok=True)
    if no_resume:
        checkpoint_path.unlink(missing_ok=True)
        (output_dir / "run_meta.json").unlink(missing_ok=True)
    reset_peak_gpu_memory()
    start_time = time.monotonic()

    model_id = eval_config.hf_model_config.model_id
    input_ids_all: Int[Tensor, "prompts sequence_length"] = torch.from_numpy(
        manifest.input_ids
    )
    attention_mask_all: Int[Tensor, "prompts sequence_length"] = torch.from_numpy(
        manifest.attention_mask,
    )
    target_ids_all: Int[Tensor, " prompts"] = torch.from_numpy(manifest.target_ids)
    prompt_ids = manifest.prompt_ids
    num_prompts = int(input_ids_all.shape[0])

    signature: dict[str, Any] = {
        "model_id": model_id,
        "model_revision": eval_config.hf_model_config.revision,
        "beta": beta,
        "num_prompts": num_prompts,
        "seed": seed,
    }
    saved = (
        None
        if no_resume
        else load_validated_checkpoint(checkpoint_path, signature=signature)
    )
    scores: list[Float[Tensor, " sequence_length"]] = (
        list(saved["scores"]) if saved is not None else []
    )
    logits_list: list[Float[Tensor, " vocab"]] = (
        list(saved["logits"]) if saved is not None else []
    )
    start_idx = len(scores)

    for idx in tqdm(
        range(start_idx, num_prompts),
        initial=start_idx,
        total=num_prompts,
        desc=f"Intervention beta={beta}",
    ):
        input_ids: Int[Tensor, "1 sequence_length"] = einops.rearrange(
            input_ids_all[idx], "seq -> 1 seq"
        )
        attention_mask: Int[Tensor, "1 sequence_length"] = einops.rearrange(
            attention_mask_all[idx], "seq -> 1 seq"
        )
        target_id = int(target_ids_all[idx].item())
        score, final_logits = process_beta_prompt(
            model,
            beta=beta,
            input_ids=input_ids,
            attention_mask=attention_mask,
            target_id=target_id,
        )
        if beta == 1.0:
            _verify_beta_one_matches_unmodified(
                model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                beta_one_logits=final_logits,
                prompt_idx=idx,
            )
        scores.append(score)
        logits_list.append(final_logits)
        done = idx + 1
        if checkpoint_every and done % checkpoint_every == 0:
            atomic_torch_save(
                {"signature": signature, "scores": scores, "logits": logits_list},
                checkpoint_path,
            )
        if stop_context.stop_requested:
            atomic_torch_save(
                {"signature": signature, "scores": scores, "logits": logits_list},
                checkpoint_path,
            )
            LoggerWrapper.info(
                "Stopped beta gradient pass; resume state saved",
                beta=beta,
                completed_prompts=done,
                checkpoint=str(checkpoint_path),
            )
            return False

    raw_gradient_profiles: Float[Tensor, "prompts sequence_length"] = torch.stack(
        scores
    )
    gradient_profile: Float[Tensor, " sequence_length"] = raw_gradient_profiles.mean(
        dim=0
    )
    gradient_profile = gradient_profile / gradient_profile.sum()
    final_logits_all: Float[Tensor, "prompts vocab"] = torch.stack(logits_list)

    atomic_write_npz(
        outputs_path,
        compressed=False,
        arrays={
            "raw_gradient_profiles": raw_gradient_profiles.cpu().numpy(),
            "gradient_profile": gradient_profile.cpu().numpy(),
            "final_logits": final_logits_all.cpu().numpy(),
        },
    )
    atomic_write_json(prompt_ids, output_dir / "prompt_ids.json")

    metadata = ProvenanceMetadata(
        stage="intervention_beta",
        completed=True,
        model_id=model_id,
        model_revision=extract_model_revision(
            model,
            fallback=eval_config.hf_model_config.revision,
        ),
        dataset=eval_config.dataset_config.model_dump(mode="json"),
        sequence_length=eval_config.sequence_length,
        seed=seed,
        sample_count=num_prompts,
        runtime_seconds=time.monotonic() - start_time,
        peak_gpu_memory_bytes=peak_gpu_memory_bytes(),
        git_commit=git_commit(),
        package_versions=package_versions(),
        details={
            "beta": beta,
            "prompt_ids": prompt_ids,
        },
    )
    write_provenance_metadata(output_dir / "run_meta.json", metadata=metadata)
    checkpoint_path.unlink(missing_ok=True)
    LoggerWrapper.info(
        "Saved beta gradient outputs", beta=beta, output_dir=str(output_dir)
    )
    return True


def run_intervention_measurement(
    *,
    model: PreTrainedModel,
    eval_config: EvalConfig,
    intervention_config: InterventionMeasurementConfig,
    prompt_stream: CachedPromptStream,
    output_dir: Path,
    seed: int,
    checkpoint_every: int,
    no_resume: bool,
    forward_enabled_in_run: bool,
    stop_context: GracefulStopContext,
) -> bool:
    """
    Run single-load baseline capture and per-beta gradient measurements.

    Args:
        model: Loaded causal language model.
        eval_config: Evaluation configuration specifying sequence length, save path, and dataset settings.
        intervention_config: Intervention configuration specifying prompt count and beta grid.
        prompt_stream: Cached stream supplying tokenized prompts.
        output_dir: Destination directory for intervention outputs and per-beta subdirectories.
        seed: Random seed recorded for determinism and checkpoint validation.
        checkpoint_every: Interval in prompts between checkpoint writes, where zero disables periodic checkpoints.
        no_resume: Whether to recompute from scratch and ignore existing outputs.
        forward_enabled_in_run: Whether the forward stage runs in the same invocation.
        stop_context: Signal tracker controlling graceful checkpointed exits.

    Returns:
        True when all baseline and beta conditions finish, and False when stopped early for resume.

    """
    if (
        intervention_is_complete(
            output_dir=output_dir, intervention_config=intervention_config
        )
        and not no_resume
    ):
        LoggerWrapper.info(
            "Skipping completed intervention measurement", output_dir=str(output_dir)
        )
        return True

    validate_rope_intervention_prerequisites(
        model=model,
        save_path=eval_config.save_path,
        forward_enabled_in_run=forward_enabled_in_run,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if no_resume:
        _clear_intervention_outputs(
            output_dir=output_dir,
            betas=intervention_config.betas,
        )
    reset_peak_gpu_memory()
    start_time = time.monotonic()

    baseline_done = _ensure_manifest_and_branch_stats(
        model,
        eval_config=eval_config,
        intervention_config=intervention_config,
        prompt_stream=prompt_stream,
        output_dir=output_dir,
        seed=seed,
        checkpoint_every=checkpoint_every,
        no_resume=no_resume,
        stop_context=stop_context,
    )
    if not baseline_done:
        return False

    manifest = PromptManifest.from_npz(output_dir / "prompt_manifest.npz")
    for beta_value in intervention_config.betas:
        completed = _run_beta_condition(
            model,
            manifest=manifest,
            beta=beta_value,
            output_dir=output_dir / f"beta_{beta_value}",
            eval_config=eval_config,
            seed=seed,
            checkpoint_every=checkpoint_every,
            no_resume=no_resume,
            stop_context=stop_context,
        )
        if not completed:
            return False

    prompt_ids = manifest.prompt_ids
    metadata = ProvenanceMetadata(
        stage="intervention",
        completed=True,
        model_id=eval_config.hf_model_config.model_id,
        model_revision=extract_model_revision(
            model,
            fallback=eval_config.hf_model_config.revision,
        ),
        dataset=eval_config.dataset_config.model_dump(mode="json"),
        sequence_length=eval_config.sequence_length,
        seed=seed,
        sample_count=len(prompt_ids),
        runtime_seconds=time.monotonic() - start_time,
        peak_gpu_memory_bytes=peak_gpu_memory_bytes(),
        git_commit=git_commit(),
        package_versions=package_versions(),
        details={
            "betas": list(intervention_config.betas),
            "definition": "frobenius_norm_shapley",
            "columns": [
                "residual_squared_norm",
                "attention_squared_norm",
                "inner_product",
            ],
            "prompt_ids": prompt_ids,
        },
    )
    write_provenance_metadata(output_dir / "run_meta.json", metadata=metadata)
    return True
