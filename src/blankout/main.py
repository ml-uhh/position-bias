"""Matched-prompt blank-out and probability-gradient validation for ALiBi and RoPE models."""

from collections.abc import Mapping
import csv
import hashlib
from itertools import islice
import json
from pathlib import Path
import time
from typing import Annotated, Any, cast

import numpy as np
from numpy.typing import NDArray
import structlog
import torch
from transformers import PreTrainedModel, enable_full_determinism
import typer

from src.blankout.blankout import blankout_profile
from src.dataset_wrapper import close_dataloader_iterator, setup_dataloader
from src.metrics.metrics import normalized_wasserstein_1
from src.models.architecture import load_causal_lm
from src.util.configs import EvalConfig
from src.util.profiles import normalize_profile
from src.util.pydantic import load_config

logger = structlog.get_logger()


def probability_gradient(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target: int,
) -> torch.Tensor:
    """Compute per-position input embedding L2 gradient norms for a fixed target token."""
    embed = cast("PreTrainedModel", model).get_input_embeddings()
    assert isinstance(embed, torch.nn.Embedding)
    device = embed.weight.device
    embeddings = embed(input_ids.to(device)).detach().requires_grad_(requires_grad=True)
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
        raise RuntimeError(
            "Unperturbed target changed between blank-out and gradient forwards",
        )
    gradient = torch.autograd.grad(probabilities[:, target].sum(), embeddings)[0]
    return gradient.float().norm(dim=-1)[0].detach().double().cpu()


def paper_rollout_profiles(
    saved: Mapping[str, Any],
) -> dict[str, NDArray[np.float64]]:
    """Load the three manuscript rollouts from a paper rollout bundle."""
    if all(
        key in saved
        for key in (
            "profile_attention_only",
            "profile_fixed_half",
            "profile_three_norm_frobenius",
        )
    ):
        return {
            "attention_only": normalize_profile(saved["profile_attention_only"]),
            "fixed_half": normalize_profile(saved["profile_fixed_half"]),
            "adaptive": normalize_profile(saved["profile_three_norm_frobenius"]),
        }
    if all(key in saved for key in ("profile_0_0", "profile_0_1", "profile_0_2")):
        variant_set = str(saved["variant_set"]) if "variant_set" in saved else ""
        if variant_set == "paper":
            return {
                "attention_only": normalize_profile(saved["profile_0_2"]),
                "fixed_half": normalize_profile(saved["profile_0_1"]),
                "adaptive": normalize_profile(saved["profile_0_0"]),
            }
    if "no_residual_layer_varying" in saved and "layer_varying" in saved:
        profiles = {
            "attention_only": normalize_profile(saved["no_residual_layer_varying"]),
            "adaptive": normalize_profile(saved["layer_varying"]),
        }
        if "fixed_half" in saved:
            profiles["fixed_half"] = normalize_profile(saved["fixed_half"])
        return profiles
    raise ValueError("Rollout bundle does not contain the manuscript variants")


def save_results(
    output: Path,
    blank: list[NDArray[np.float64]],
    gradients: list[NDArray[np.float64]],
    ids: list[NDArray[np.int64]],
    targets: list[int],
    meta: dict[str, Any],
    rollout_path: Path | None,
) -> None:
    """Persist aggregated blank-out/gradient profiles, metrics CSV, and manifest JSON."""
    braw = np.stack(blank)
    graw = np.stack(gradients)
    b = normalize_profile(braw.mean(0))
    g = normalize_profile(graw.mean(0))
    profiles: dict[str, NDArray[np.float64]] = {
        "blankout": b,
        "matched_probability_gradient": g,
    }
    if rollout_path is not None:
        with np.load(rollout_path) as saved:
            profiles.update(paper_rollout_profiles(saved))
            if "measured" in saved:
                profiles["archival_gradient_reference"] = normalize_profile(saved["measured"])
    rows = [
        {
            "profile": name,
            "w1_to_blankout": normalized_wasserstein_1(b, profile),
            "w1_to_matched_gradient": normalized_wasserstein_1(g, profile),
        }
        for name, profile in profiles.items()
    ]
    np.savez_compressed(
        output / "blankout_profiles.npz",
        allow_pickle=True,
        blankout_raw=braw,
        probability_gradient_raw=graw,
        input_ids=np.stack(ids),
        target_ids=np.asarray(targets),
        **profiles,
    )
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    meta["completed_samples"] = len(blank)
    (output / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main(  # noqa: C901, PLR0912, PLR0915
    eval_config: Annotated[Path, typer.Option("--eval-config", help="Path to an EvalConfig YAML.")],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="Directory for blank-out outputs.")
    ],
    rollout_profiles: Annotated[
        Path | None,
        typer.Option("--rollout-profiles", help="Optional rollout NPZ bundle for W1 comparison."),
    ] = None,
    num_samples: Annotated[
        int, typer.Option("--num-samples", help="Number of prompts to evaluate.")
    ] = 100,
    position_batch_size: Annotated[
        int,
        typer.Option(
            "--position-batch-size", help="Number of blanked positions per forward batch."
        ),
    ] = 8,
    checkpoint_every: Annotated[
        int,
        typer.Option(
            "--checkpoint-every", help="Save resumable results every N prompts (0 disables)."
        ),
    ] = 25,
    no_resume: Annotated[
        bool,
        typer.Option("--no-resume", help="Require an empty output directory instead of resuming."),
    ] = False,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for determinism.")] = 42,
) -> None:
    """Run matched-prompt token blank-out and probability-gradient validation."""
    if num_samples < 1 or position_batch_size < 1 or checkpoint_every < 0:
        raise ValueError(
            "Sample and batch counts must be positive and checkpoint_every nonnegative"
        )
    result_path = output_dir / "blankout_profiles.npz"
    manifest_path = output_dir / "manifest.json"
    output_has_files = output_dir.exists() and any(output_dir.iterdir())
    if output_has_files and no_resume:
        raise ValueError("--no-resume requires an empty output directory")
    if output_has_files and (not result_path.exists() or not manifest_path.exists()):
        raise ValueError(
            "Output directory is non-empty but has no complete resumable checkpoint",
        )

    enable_full_determinism(seed, warn_only=True)
    config = load_config(eval_config, EvalConfig)
    if rollout_profiles is not None:
        with np.load(rollout_profiles) as saved:
            for key, profile in paper_rollout_profiles(saved).items():
                if profile.shape != (config.sequence_length,):
                    raise ValueError(f"Wrong sequence length in saved rollout: {key}")
    if config.enable_attention_stats or config.enable_qk_stats or config.enable_attribution:
        raise ValueError(
            "Disable statistics and attribution hooks; gradients are measured explicitly",
        )
    if config.disable_causal_mask:
        raise ValueError("This validation requires the unmodified causal model")

    config = config.model_copy(
        update={"batch_size": 1, "num_workers": 0, "num_batches": num_samples},
    )
    model, tokenizer = load_causal_lm(config)
    loader = setup_dataloader(config, tokenizer)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    meta: dict[str, Any] = {
        "protocol": "zero embedding; fixed original argmax next-token logit; absolute logit change",
        "gradient_target": "original argmax next-token probability; input embedding L2 gradient norm",
        "aggregation": "normalize corpus mean of raw per-prompt scores",
        "config": config.model_dump(mode="json"),
        "seed": seed,
        "requested_samples": num_samples,
        "position_batch_size": position_batch_size,
        "rollout_profiles": str(rollout_profiles),
        "completed": False,
        "torch_version": torch.__version__,
        "prompt_sha256": [],
    }
    blanks: list[NDArray[np.float64]] = []
    gradients: list[NDArray[np.float64]] = []
    ids: list[NDArray[np.int64]] = []
    targets: list[int] = []

    if output_has_files:
        previous_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous_config = previous_meta.get("config", {})
        current_config = config.model_dump(mode="json")
        signature_fields = ("sequence_length", "hf_model_config", "dataset_config")
        if any(previous_config.get(k) != current_config.get(k) for k in signature_fields):
            raise ValueError("Existing checkpoint uses a different model, corpus, or length")
        if previous_meta.get("seed") != seed:
            raise ValueError("Existing checkpoint uses a different seed")
        with np.load(result_path) as saved:
            blanks = list(saved["blankout_raw"])
            gradients = list(saved["probability_gradient_raw"])
            ids = list(saved["input_ids"])
            targets = [int(value) for value in saved["target_ids"]]
        if len(blanks) > num_samples:
            raise ValueError("Existing checkpoint has more samples than requested")
        meta["prompt_sha256"] = previous_meta.get("prompt_sha256", [])
        meta["resumed_from_samples"] = len(blanks)
        logger.info("Resuming blank-out run", completed_samples=len(blanks))

    data_iterator = iter(loader)
    try:
        for _ in islice(data_iterator, len(blanks)):
            pass
        remaining = num_samples - len(blanks)
        for sample in islice(data_iterator, remaining):
            token_ids, mask = sample["input_ids"], sample["attention_mask"]
            if not bool(mask.all()):
                raise ValueError("Use full-length unpadded prompts to match the paper protocol")
            b, target, _ = blankout_profile(model, token_ids, mask, position_batch_size)
            g = probability_gradient(model, token_ids, mask, target)
            blanks.append(b.numpy())
            gradients.append(g.numpy())
            ids.append(token_ids[0].cpu().numpy())
            targets.append(target)
            meta["prompt_sha256"].append(
                hashlib.sha256(ids[-1].astype("<i8").tobytes()).hexdigest(),
            )
            meta["elapsed_seconds"] = time.monotonic() - started
            logger.info(
                "Processed blank-out prompt",
                completed=len(blanks),
                total=num_samples,
                elapsed_seconds=round(meta["elapsed_seconds"], 1),
            )
            if checkpoint_every and len(blanks) % checkpoint_every == 0:
                save_results(output_dir, blanks, gradients, ids, targets, meta, rollout_profiles)
        if len(blanks) != num_samples:
            raise RuntimeError("Dataset ended before the requested sample count")
        meta["completed"] = True
    finally:
        close_dataloader_iterator(data_iterator)
        if blanks:
            meta["elapsed_seconds"] = time.monotonic() - started
            save_results(output_dir, blanks, gradients, ids, targets, meta, rollout_profiles)


if __name__ == "__main__":
    typer.run(main)
