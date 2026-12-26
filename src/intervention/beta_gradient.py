r"""
measured input-gradient attribution under a fixed attention-scaling intervention.

For each configured beta condition, runs ``src.intervention.intervention.BetaScale(model, beta)``
around the paper's input-gradient attribution recipe
(``src.attribution.main.output_probability_attribution``), but against the shared manifest's
*fixed* target ``y(x)`` rather than a fresh argmax on the beta-modified model. When ``beta == 1.0``,
additionally verifies that this pipeline reproduces the unmodified model's final-position logits
(the "beta=1 reproduces the unmodified model" acceptance criterion), so every real beta=1.0 run is
self-checking rather than relying only on a separate smoke test.

Run, e.g.::

    CUDA_VISIBLE_DEVICES=1 uv run \
        -m src.intervention.beta_gradient \
        --config config/empirical/alibi/fineweb-edu/256/mpt-7b.yaml

"""

import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Annotated, Any

import structlog
import torch
from torch import nn
from transformers import PreTrainedModel
import typer

from src.intervention.intervention import BetaScale, load_causal_model
from src.util.configs import DEFAULT_INTERVENTION_CONFIG_PATH, EvalConfig, InterventionConfig
from src.util.pydantic import load_config

logger = structlog.get_logger()

# Two separate forward calls under bf16 can differ slightly due to kernel nondeterminism (e.g.
# flash-attention); generous relative to logit magnitude, still tight enough to catch a real bug
# in BetaScale (e.g. scaling something other than the attention branch).
BETA_ONE_LOGIT_RTOL = 1e-2
BETA_ONE_LOGIT_ATOL = 1e-2


def git_commit() -> str | None:
    """Return the current git HEAD commit hash, or ``None`` if unavailable."""
    git = shutil.which("git")
    if git is None:
        return None
    try:
        result = subprocess.run(  # noqa: S603 (fixed argv, resolved via shutil.which, no user input)
            [git, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[2],
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return result.stdout.strip()


def package_versions() -> dict[str, str]:
    """Return installed versions of key numerical and ML packages."""
    packages = ["torch", "transformers", "numpy", "datasets"]
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unknown"
    return versions


def process_prompt(
    model: PreTrainedModel,
    beta: float,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the raw gradient-norm profile and final-position logits for one prompt under `beta`.

    Args:
        model: The causal LM (see ``src.intervention.intervention`` for supported architectures).
        beta: Attention-branch scale factor.
        input_ids: Token ids, shape ``[1, n]``.
        attention_mask: Attention mask, shape ``[1, n]``.
        target_id: The manifest's fixed target token id for this prompt.

    Returns:
        Tuple ``(score, final_logits)``: ``score`` is the length-``n`` masked gradient-norm profile
        (float64, CPU); ``final_logits`` is the float32 CPU final-position logit vector.

    """
    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    inputs_embeds = embed(input_ids).detach()
    inputs_embeds.requires_grad_(requires_grad=True)

    with BetaScale(model, beta):
        outputs = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)

    final_logits = outputs.logits[0, -1, :].float()
    probs = torch.softmax(final_logits, dim=-1)
    target_prob = probs[target_id]

    grad = torch.autograd.grad(target_prob, inputs_embeds)[0]
    grad_norm = grad.norm(dim=-1)  # [1, n]
    mask = attention_mask.to(dtype=grad_norm.dtype)
    score = (grad_norm * mask).squeeze(0).detach().to(torch.float64).cpu()

    return score, final_logits.detach().cpu()


def verify_beta_one_matches_unmodified(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    beta_one_logits: torch.Tensor,
    prompt_idx: int,
) -> None:
    """Assert an unmodified (no BetaScale) forward pass reproduces beta=1's final logits."""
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
        unmodified_logits, beta_one_logits, rtol=BETA_ONE_LOGIT_RTOL, atol=BETA_ONE_LOGIT_ATOL
    ), (
        f"prompt {prompt_idx}: beta=1.0 does not reproduce the unmodified model "
        f"(max abs logit diff={max_abs_diff:.6f})"
    )
    logger.info(
        f"prompt {prompt_idx}: beta=1.0 self-check passed (max abs logit diff={max_abs_diff:.6f})"
    )


def run_beta_condition(
    model: PreTrainedModel,
    manifest_data: dict[str, Any],
    *,
    beta: float,
    output_dir: Path,
    model_id: str,
    seed: int,
) -> None:
    """Compute and save gradient profiles, logits, and metadata for one beta condition."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    input_ids_all = manifest_data["input_ids"]
    attention_mask_all = manifest_data["attention_mask"]
    target_ids_all = manifest_data["target_ids"]
    prompt_ids = manifest_data["prompt_ids"]
    num_prompts = input_ids_all.shape[0]
    logger.info(f"Running beta={beta} across {num_prompts} prompts", output_dir=str(output_dir))

    scores = []
    logits = []
    for idx in range(num_prompts):
        input_ids = input_ids_all[idx].unsqueeze(0)
        attention_mask = attention_mask_all[idx].unsqueeze(0)
        target_id = int(target_ids_all[idx].item())

        score, final_logits = process_prompt(model, beta, input_ids, attention_mask, target_id)
        if beta == 1.0:
            verify_beta_one_matches_unmodified(model, input_ids, attention_mask, final_logits, idx)

        scores.append(score)
        logits.append(final_logits)
        torch.cuda.empty_cache()
        logger.info(f"Processed prompt {idx + 1}/{num_prompts}")

    raw_gradient_profiles = torch.stack(scores)  # [N, n], float64
    gradient_profile = raw_gradient_profiles.mean(dim=0)
    gradient_profile = gradient_profile / gradient_profile.sum()
    final_logits_all = torch.stack(logits)  # [N, vocab], float32

    runtime_seconds = time.time() - start_time
    peak_gpu_memory_bytes = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )

    torch.save(raw_gradient_profiles, output_dir / "raw_gradient_profiles.pt")
    torch.save(gradient_profile, output_dir / "gradient_profile.pt")
    torch.save(final_logits_all, output_dir / "final_logits.pt")
    (output_dir / "prompt_ids.json").write_text(json.dumps(prompt_ids, indent=2))

    run_meta = {
        "beta": beta,
        "seed": seed,
        "num_prompts": num_prompts,
        "prompt_ids": prompt_ids,
        "model_id": model_id,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "git_commit": git_commit(),
        "runtime_seconds": runtime_seconds,
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
        "package_versions": package_versions(),
    }
    (output_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    logger.info(
        "Wrote beta_gradient outputs",
        output_dir=str(output_dir),
        beta=beta,
        runtime_seconds=runtime_seconds,
    )


def main(
    config: Annotated[Path, typer.Option("--config", help="Path to an EvalConfig YAML.")],
    intervention_config: Annotated[
        Path,
        typer.Option("--intervention-config", help="Path to InterventionConfig YAML."),
    ] = DEFAULT_INTERVENTION_CONFIG_PATH,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Path to prompt_manifest.pt (defaults to <save_path>/intervention/prompt_manifest.pt).",
        ),
    ] = None,
    beta: Annotated[
        float | None,
        typer.Option(
            "--beta",
            help="Single beta value to run (defaults to all betas in intervention_config).",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Override output directory for a single --beta run (defaults to <save_path>/intervention/beta_<beta>).",
        ),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Override random seed."),
    ] = None,
    no_resume: Annotated[
        bool,
        typer.Option(
            "--no-resume",
            help="Recompute all configured betas even if gradient_profile.pt exists.",
        ),
    ] = False,
) -> None:
    """
    Compute measured input-gradient attribution under fixed beta interventions against fixed targets.

    Args:
        config: Path to an EvalConfig YAML (only ``hf_model_config``/``dataset_config``/
            ``save_path`` are used).
        intervention_config: Path to an ``InterventionConfig`` YAML providing defaults.
        manifest: Optional override for ``prompt_manifest.pt``.
        beta: Optional single attention-branch scale factor. If omitted, runs all configured betas
            in a single model load, skipping any beta whose ``gradient_profile.pt`` already exists
            unless ``no_resume`` is True.
        output_dir: Optional override directory for a single ``--beta`` run.
        seed: Optional override recorded in ``run_meta.json``.
        no_resume: Recompute all configured betas even if outputs already exist.

    """
    if output_dir is not None and beta is None:
        raise ValueError("--output-dir requires --beta")

    eval_config = load_config(config, EvalConfig)
    icfg = load_config(intervention_config, InterventionConfig)
    intervention_dir = eval_config.save_path / "intervention"
    resolved_manifest = (
        manifest if manifest is not None else intervention_dir / "prompt_manifest.pt"
    )
    resolved_seed = icfg.seed if seed is None else seed

    if beta is not None:
        targets = [
            (beta, output_dir if output_dir is not None else intervention_dir / f"beta_{beta}")
        ]
    else:
        targets = [(value, intervention_dir / f"beta_{value}") for value in icfg.betas]
        if not no_resume:
            targets = [
                (value, target_dir)
                for value, target_dir in targets
                if not (target_dir / "gradient_profile.pt").exists()
            ]
        if not targets:
            logger.info(
                "All configured beta gradient profiles already exist; skipping",
                intervention_dir=str(intervention_dir),
                betas=list(icfg.betas),
            )
            return

    model, _tokenizer = load_causal_model(eval_config)
    # weights_only=False: the manifest is a self-produced artifact holding non-tensor fields
    # (prompt_ids: list[str], seed: int), not untrusted input.
    manifest_data = torch.load(resolved_manifest, map_location="cpu", weights_only=False)
    for beta_value, target_dir in targets:
        run_beta_condition(
            model,
            manifest_data,
            beta=beta_value,
            output_dir=target_dir,
            model_id=eval_config.hf_model_config.model_id,
            seed=resolved_seed,
        )


if __name__ == "__main__":
    typer.run(main)
