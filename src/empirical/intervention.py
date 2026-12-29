"""Single-load attention-branch beta-scaling intervention measurement."""

from pathlib import Path
import time
from typing import Any

import einops
from jaxtyping import Float, Int
import structlog
import torch
from torch import Tensor, nn
from tqdm import tqdm
from transformers import PreTrainedModel, Qwen2ForCausalLM, Qwen3ForCausalLM
from transformers.models.smollm3.modeling_smollm3 import SmolLM3ForCausalLM

from src.intervention.intervention import BetaScale
from src.util.checkpoint import atomic_torch_save, atomic_write_json, load_validated_checkpoint
from src.util.configs import EvalConfig, InterventionMeasurementConfig
from src.util.execution import (
    CachedPromptStream,
    GracefulStopContext,
    git_commit,
    package_versions,
)
from src.util.hooks import BranchActivationCapture

logger = structlog.get_logger()

BETA_ONE_LOGIT_RTOL = 1e-2
BETA_ONE_LOGIT_ATOL = 1e-2


def is_rope_model(model: PreTrainedModel) -> bool:
    """Return whether `model` uses a RoPE causal LM architecture."""
    return isinstance(model, (Qwen2ForCausalLM, Qwen3ForCausalLM, SmolLM3ForCausalLM))


def validate_rope_intervention_prerequisites(
    *,
    model: PreTrainedModel,
    save_path: Path,
    forward_enabled_in_run: bool,
) -> None:
    """Ensure RoPE interventions have transport kernels available before GPU work begins."""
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
    """Return whether manifest, baseline branch statistics, and all beta outputs exist."""
    required = [
        output_dir / "prompt_manifest.pt",
        output_dir / "baseline_branch_stats.pt",
        *[output_dir / f"beta_{beta}" / "gradient_profile.pt" for beta in intervention_config.betas],
    ]
    return all(path.exists() for path in required)


def capture_branch_statistics(
    model: PreTrainedModel,
    input_ids: Int[Tensor, "1 seq"],
    attention_mask: Int[Tensor, "1 seq"],
) -> Float[Tensor, "layers 3"]:
    """Return per-layer `[||r||^2, ||a||^2, <r, a>]` for a single prompt."""
    with BranchActivationCapture.from_model(model) as capture, torch.no_grad():
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        inner_products = capture.branch_inner_products()
    if inner_products.shape[0] != 1:
        raise ValueError(f"Expected single-prompt batch size 1, got {inner_products.shape[0]}.")
    return inner_products[0]


def process_beta_prompt(
    model: PreTrainedModel,
    *,
    beta: float,
    input_ids: Int[Tensor, "1 seq"],
    attention_mask: Int[Tensor, "1 seq"],
    target_id: int,
) -> tuple[Float[Tensor, " seq"], Float[Tensor, " vocab"]]:
    """Compute the raw gradient-norm profile and final-position logits for one prompt under `beta`."""
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    device_ids = input_ids.to(device)
    device_mask = attention_mask.to(device)

    inputs_embeds = embed(device_ids).detach()
    inputs_embeds.requires_grad = True

    with BetaScale(model, beta):
        outputs = model(inputs_embeds=inputs_embeds, attention_mask=device_mask, use_cache=False)

    final_logits = outputs.logits[0, -1, :].float()
    probs = torch.softmax(final_logits, dim=-1)
    grad = torch.autograd.grad(probs[target_id], inputs_embeds)[0]
    grad_norm = grad.norm(dim=-1)
    mask = device_mask.to(dtype=grad_norm.dtype)
    score = einops.rearrange(grad_norm * mask, "1 seq -> seq").detach().to(torch.float64).cpu()
    return score, final_logits.detach().cpu()


def _verify_beta_one_matches_unmodified(
    model: PreTrainedModel,
    *,
    input_ids: Int[Tensor, "1 seq"],
    attention_mask: Int[Tensor, "1 seq"],
    beta_one_logits: Float[Tensor, " vocab"],
    prompt_idx: int,
) -> None:
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    with torch.no_grad():
        unmodified_logits = (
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
    ), f"Prompt {prompt_idx}: beta=1.0 diverges from the unmodified model (max abs logit diff={max_abs_diff:.6f})."


def _measure_baseline_from_existing_manifest(
    model: PreTrainedModel,
    *,
    eval_config: EvalConfig,
    manifest_data: dict[str, Any],
    branch_stats_path: Path,
    checkpoint_path: Path,
    seed: int,
    checkpoint_every: int,
    no_resume: bool,
    stop_context: GracefulStopContext,
) -> bool:
    input_ids_all: Int[Tensor, "prompts seq"] = manifest_data["input_ids"]
    attention_mask_all: Int[Tensor, "prompts seq"] = manifest_data["attention_mask"]
    num_prompts = int(input_ids_all.shape[0])
    signature: dict[str, Any] = {
        "model_id": eval_config.hf_model_config.model_id,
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
    statistics_list: list[Tensor] = list(saved["statistics"]) if saved is not None else []
    start_idx = len(statistics_list)
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device

    for index in tqdm(range(start_idx, num_prompts), initial=start_idx, total=num_prompts, desc="Baseline branch stats"):
        input_ids = einops.rearrange(input_ids_all[index], "seq -> 1 seq").to(device)
        attention_mask = einops.rearrange(attention_mask_all[index], "seq -> 1 seq").to(device)
        statistics_list.append(capture_branch_statistics(model, input_ids, attention_mask))
        done = index + 1
        if checkpoint_every and done % checkpoint_every == 0:
            atomic_torch_save({"signature": signature, "statistics": statistics_list}, checkpoint_path)
        if stop_context.stop_requested:
            atomic_torch_save({"signature": signature, "statistics": statistics_list}, checkpoint_path)
            logger.info("Stopped baseline branch capture; resume state saved", completed_prompts=done)
            return False

    payload = {
        "statistics": torch.stack(statistics_list),
        "prompt_ids": manifest_data["prompt_ids"],
        "model_id": eval_config.hf_model_config.model_id,
        "sequence_length": eval_config.sequence_length,
        "definition": "frobenius_norm_shapley",
        "columns": ["residual_squared_norm", "attention_squared_norm", "inner_product"],
    }
    atomic_torch_save(payload, branch_stats_path)
    checkpoint_path.unlink(missing_ok=True)
    return True


def _save_baseline_checkpoint(
    *,
    checkpoint_path: Path,
    signature: dict[str, Any],
    input_ids_list: list[Tensor],
    attention_mask_list: list[Tensor],
    target_ids_list: list[int],
    statistics_list: list[Tensor],
    prompt_stream: CachedPromptStream,
) -> None:
    atomic_torch_save(
        {
            "signature": signature,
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
    signature: dict[str, Any],
    no_resume: bool,
) -> tuple[list[Tensor], list[Tensor], list[int], list[Tensor]]:
    saved = None if no_resume else load_validated_checkpoint(checkpoint_path, signature=signature)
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
    manifest_path = output_dir / "prompt_manifest.pt"
    branch_stats_path = output_dir / "baseline_branch_stats.pt"
    if manifest_path.exists() and branch_stats_path.exists() and not no_resume:
        return True

    checkpoint_path = output_dir / "baseline_checkpoint.pt"
    if manifest_path.exists() and not branch_stats_path.exists() and not no_resume:
        manifest_data = torch.load(manifest_path, map_location="cpu", weights_only=False)
        return _measure_baseline_from_existing_manifest(
            model,
            eval_config=eval_config,
            manifest_data=manifest_data,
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
            prompt_stream.iter_prompts(start_prompt=start_prompt, total_prompts=num_prompts),
            initial=start_prompt,
            total=num_prompts,
            desc="Intervention baseline",
        )
        for prompt_index, prompt in progress:
            input_ids = prompt["input_ids"]
            attention_mask = prompt["attention_mask"]
            capture.clear()
            logits = (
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
                logger.info("Stopped baseline capture; resume state saved", completed_prompts=done)
                return False

    if len(target_ids_list) != num_prompts:
        raise RuntimeError(
            f"Dataset ended after {len(target_ids_list)} of {num_prompts} intervention prompts."
        )

    prompt_ids = [f"prompt:{idx}" for idx in range(num_prompts)]
    atomic_torch_save(
        {
            "input_ids": torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list),
            "target_ids": torch.tensor(target_ids_list, dtype=torch.long),
            "prompt_ids": prompt_ids,
            "seed": seed,
        },
        manifest_path,
    )
    atomic_torch_save(
        {
            "statistics": torch.stack(statistics_list),
            "prompt_ids": prompt_ids,
            "model_id": eval_config.hf_model_config.model_id,
            "sequence_length": eval_config.sequence_length,
            "definition": "frobenius_norm_shapley",
            "columns": ["residual_squared_norm", "attention_squared_norm", "inner_product"],
        },
        branch_stats_path,
    )
    prompt_stream.flush_cache()
    checkpoint_path.unlink(missing_ok=True)
    logger.info("Saved intervention manifest and baseline branch stats", prompts=num_prompts)
    return True


def _run_beta_condition(
    model: PreTrainedModel,
    manifest_data: dict[str, Any],
    *,
    beta: float,
    output_dir: Path,
    model_id: str,
    seed: int,
    checkpoint_every: int,
    no_resume: bool,
    stop_context: GracefulStopContext,
) -> bool:
    final_profile_path = output_dir / "gradient_profile.pt"
    if final_profile_path.exists() and not no_resume:
        logger.info("Skipping completed beta condition", beta=beta, output_dir=str(output_dir))
        return True

    output_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start_time = time.monotonic()

    input_ids_all: Int[Tensor, "prompts seq"] = manifest_data["input_ids"]
    attention_mask_all: Int[Tensor, "prompts seq"] = manifest_data["attention_mask"]
    target_ids_all: Int[Tensor, " prompts"] = manifest_data["target_ids"]
    prompt_ids: list[str] = manifest_data["prompt_ids"]
    num_prompts = int(input_ids_all.shape[0])

    checkpoint_path = output_dir / "beta_gradient_checkpoint.pt"
    signature: dict[str, Any] = {
        "model_id": model_id,
        "beta": beta,
        "num_prompts": num_prompts,
        "seed": seed,
    }
    saved = (
        None
        if no_resume
        else load_validated_checkpoint(checkpoint_path, signature=signature)
    )
    scores: list[Tensor] = list(saved["scores"]) if saved is not None else []
    logits_list: list[Tensor] = list(saved["logits"]) if saved is not None else []
    start_idx = len(scores)

    for idx in tqdm(
        range(start_idx, num_prompts),
        initial=start_idx,
        total=num_prompts,
        desc=f"Intervention beta={beta}",
    ):
        input_ids = einops.rearrange(input_ids_all[idx], "seq -> 1 seq")
        attention_mask = einops.rearrange(attention_mask_all[idx], "seq -> 1 seq")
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
            logger.info(
                "Stopped beta gradient pass; resume state saved",
                beta=beta,
                completed_prompts=done,
                checkpoint=str(checkpoint_path),
            )
            return False

    raw_gradient_profiles = torch.stack(scores)
    gradient_profile = raw_gradient_profiles.mean(dim=0)
    gradient_profile = gradient_profile / gradient_profile.sum()
    final_logits_all = torch.stack(logits_list)

    atomic_torch_save(raw_gradient_profiles, output_dir / "raw_gradient_profiles.pt")
    atomic_torch_save(gradient_profile, output_dir / "gradient_profile.pt")
    atomic_torch_save(final_logits_all, output_dir / "final_logits.pt")
    atomic_write_json(prompt_ids, output_dir / "prompt_ids.json")

    run_meta: dict[str, Any] = {
        "beta": beta,
        "seed": seed,
        "num_prompts": num_prompts,
        "prompt_ids": prompt_ids,
        "model_id": model_id,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "git_commit": git_commit(),
        "runtime_seconds": time.monotonic() - start_time,
        "peak_gpu_memory_bytes": (
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        ),
        "package_versions": package_versions(),
    }
    atomic_write_json(run_meta, output_dir / "run_meta.json")
    checkpoint_path.unlink(missing_ok=True)
    logger.info("Saved beta gradient outputs", beta=beta, output_dir=str(output_dir))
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
    """Run single-load baseline capture and per-beta gradient measurements."""
    if intervention_is_complete(output_dir=output_dir, intervention_config=intervention_config) and not no_resume:
        logger.info("Skipping completed intervention measurement", output_dir=str(output_dir))
        return True

    validate_rope_intervention_prerequisites(
        model=model,
        save_path=eval_config.save_path,
        forward_enabled_in_run=forward_enabled_in_run,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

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

    manifest_data = torch.load(
        output_dir / "prompt_manifest.pt",
        map_location="cpu",
        weights_only=False,
    )
    for beta_value in intervention_config.betas:
        completed = _run_beta_condition(
            model,
            manifest_data,
            beta=beta_value,
            output_dir=output_dir / f"beta_{beta_value}",
            model_id=eval_config.hf_model_config.model_id,
            seed=seed,
            checkpoint_every=checkpoint_every,
            no_resume=no_resume,
            stop_context=stop_context,
        )
        if not completed:
            return False
    return True
