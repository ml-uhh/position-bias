"""
Measure baseline branch geometry for a forward norm-Shapley beta intervention.

The script uses forward activations of the unmodified model.
For every prompt and layer it records the three scalar sufficient statistics `||r||^2`, `||a||^2`, and `<r, a>`.
These statistics determine the norm-Shapley coefficient after attention-branch scaling `a -> beta * a` from the unmodified model alone.
"""

from pathlib import Path
from typing import Annotated

import structlog
import torch
from torch import nn
from transformers import PreTrainedModel
import typer

from src.intervention.intervention import load_causal_model
from src.util.configs import EvalConfig
from src.util.hooks import BranchActivationCapture
from src.util.pydantic import load_config

logger = structlog.get_logger()


def capture_branch_statistics(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Return per-layer `[||r||^2, ||a||^2, <r, a>]` for one prompt."""
    with BranchActivationCapture.from_model(model) as capture, torch.no_grad():
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        inner_products = capture.branch_inner_products()
    if inner_products.shape[0] != 1:
        raise ValueError(f"Expected single-prompt batch size 1, got {inner_products.shape[0]}.")
    return inner_products[0]


def shapley_lambdas_from_statistics(statistics: torch.Tensor, beta: float) -> torch.Tensor:
    """
    Compute per-prompt, per-layer norm-Shapley coefficients at `beta`.

    The final dimension of `statistics` stores `[r_sq, a_sq, dot]`.
    The original residual and attention directions remain fixed to compute the baseline forward prediction.
    """
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}")
    if statistics.shape[-1] != 3:
        raise ValueError(f"statistics must have final dimension 3, got {statistics.shape}")

    r_sq, a_sq, dot = statistics.unbind(dim=-1)
    r_norm = torch.sqrt(torch.clamp(r_sq, min=0.0))
    a_norm = torch.sqrt(torch.clamp(a_sq, min=0.0))
    sum_sq = r_sq + 2.0 * beta * dot + beta * beta * a_sq
    sum_norm = torch.sqrt(torch.clamp(sum_sq, min=0.0))
    numerator = sum_norm + beta * a_norm - r_norm
    coefficient = torch.where(
        sum_norm > 0, numerator / (2.0 * sum_norm), torch.full_like(sum_norm, 0.5)
    )
    return torch.clamp(coefficient, min=0.0, max=1.0)


def mean_shapley_schedule(statistics: torch.Tensor, beta: float) -> list[float]:
    """Average per-input norm-Shapley coefficients within each layer."""
    if statistics.ndim != 3:
        raise ValueError(f"expected [prompts,layers,3] statistics, got {statistics.shape}")
    return shapley_lambdas_from_statistics(statistics, beta).mean(dim=0).tolist()


def main(
    config: Annotated[Path, typer.Option("--config", help="Path to an EvalConfig YAML.")],
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Prompt manifest path (defaults to <save_path>/intervention/prompt_manifest.pt).",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Output branch-statistics path (defaults to <save_path>/intervention/baseline_branch_stats.pt).",
        ),
    ] = None,
) -> None:
    """Measure and save baseline branch statistics for all manifest prompts."""
    eval_config = load_config(config, EvalConfig)
    intervention_dir = eval_config.save_path / "intervention"
    resolved_manifest = (
        manifest if manifest is not None else intervention_dir / "prompt_manifest.pt"
    )
    resolved_output = (
        output if output is not None else intervention_dir / "baseline_branch_stats.pt"
    )
    model, _tokenizer = load_causal_model(eval_config)
    manifest_data = torch.load(resolved_manifest, map_location="cpu", weights_only=False)
    input_ids_all = manifest_data["input_ids"]
    attention_mask_all = manifest_data["attention_mask"]

    embed = model.get_input_embeddings()
    assert isinstance(embed, nn.Embedding)
    device = embed.weight.device
    all_statistics = []
    for index, (input_ids, attention_mask) in enumerate(
        zip(input_ids_all, attention_mask_all, strict=True)
    ):
        statistics = capture_branch_statistics(
            model,
            input_ids.unsqueeze(0).to(device),
            attention_mask.unsqueeze(0).to(device),
        )
        all_statistics.append(statistics)
        logger.info("Measured baseline branch geometry", prompt=index + 1, total=len(input_ids_all))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "statistics": torch.stack(all_statistics),
        "prompt_ids": manifest_data["prompt_ids"],
        "model_id": eval_config.hf_model_config.model_id,
        "sequence_length": eval_config.sequence_length,
        "definition": "frobenius_norm_shapley",
        "columns": ["residual_squared_norm", "attention_squared_norm", "inner_product"],
    }
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, resolved_output)
    logger.info(
        "Wrote baseline branch statistics",
        path=str(resolved_output),
        prompts=len(all_statistics),
    )


if __name__ == "__main__":
    typer.run(main)
