"""Measure forward-only source-vector rollouts for causal RoPE models."""

import csv
import os
from pathlib import Path
import signal
from types import FrameType
from typing import Annotated, Any, Literal, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import pydantic
import structlog
import torch
from torch import nn
from tqdm import tqdm
import typer

from src.dataset_wrapper import close_dataloader_iterator, setup_dataloader
from src.metrics.metrics import compute_lambda_variants, profile_distance_metrics
from src.models.architecture import architecture_layers, load_causal_lm
from src.models.source_contributions import SourceContributionAttention
from src.rollout.main import rollout_last_rows
from src.util.configs import EvalConfig
from src.util.profiles import load_measured_profile, normalize_profile
from src.util.pydantic import load_config

logger = structlog.get_logger()


class ForwardSourceAttention(SourceContributionAttention, Protocol):
    """Attention-wrapper interface needed by this experiment."""

    last_attention_probs: torch.Tensor | None

    def clear_source_projection_state(self) -> None:
        """Release source vectors captured for the current sample."""
        ...

    def value_source_removal_scores(
        self,
        decompositions: list[tuple[torch.Tensor | None, torch.Tensor]],
        query_chunk_size: int = 16,
    ) -> list[torch.Tensor]:
        """Calculate forward removal scores for each decomposition."""
        ...


HookOutput = torch.Tensor | tuple[torch.Tensor, ...]
VariantSet = Literal["paper", "diagnostic"]


class RopeRolloutConfig(pydantic.BaseModel):
    """Configuration for forward source-vector rollout on a causal RoPE model."""

    sequence_length: pydantic.PositiveInt = pydantic.Field(
        description="Sequence length (number of tokens)",
    )
    num_layers: pydantic.PositiveInt = pydantic.Field(
        description="Expected number of transformer decoder layers",
    )
    model_id: str = pydantic.Field(
        description="Hugging Face model identifier",
    )
    variant_set: VariantSet = pydantic.Field(
        default="paper",
        description="Rollout variant suite ('paper' or 'diagnostic')",
    )
    query_chunk_size: pydantic.PositiveInt = pydantic.Field(
        default=16,
        description="Chunk size along the query axis",
    )
    checkpoint_every: pydantic.NonNegativeInt = pydantic.Field(
        default=25,
        description="Save restart state every N batches (0 disables)",
    )
    save_dir: Path | None = pydantic.Field(
        default=None,
        description="Default output directory when --output-dir is omitted",
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


_NORMALIZATION_EPSILON = 1e-30

_DIAGNOSTIC_NAMES = [
    "Standard attention plus measured lambda",
    "Standard attention plus three-norm Frobenius lambda",
    "Standard attention plus three-norm token-mean lambda",
    "Standard attention plus three-norm ratio-of-mean-norms lambda",
    "Forward ALTI attention kernel plus measured lambda",
    "Forward ALTI attention kernel plus three-norm Frobenius lambda",
    "Forward ALTI attention kernel plus three-norm token-mean lambda",
    "Forward ALTI attention kernel plus three-norm ratio-of-mean-norms lambda",
    "Forward ALTI post-attention",
    "Forward ALTI full block",
    "Standard attention only",
    "Forward ALTI attention only",
]
_PAPER_NAMES = [
    "Forward ALTI attention kernel plus three-norm Frobenius lambda",
    "Forward ALTI attention kernel plus fixed-half lambda",
    "Forward ALTI attention only",
]


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Write a restart checkpoint without exposing a partially written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _save_input_cache(
    batches: list[dict[str, torch.Tensor]],
    path: Path,
    signature: dict[str, Any],
) -> None:
    """Persist tokenized inputs so subsequent passes do not tokenize raw documents."""
    _atomic_torch_save(
        {
            "signature": signature,
            "batches": [
                {key: value.detach().cpu() for key, value in batch.items()} for batch in batches
            ],
        },
        path,
    )


def _load_input_cache(
    path: Path,
    signature: dict[str, Any],
) -> list[dict[str, torch.Tensor]]:
    """Load and validate a tokenized-input cache."""
    if not path.exists():
        return []
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("signature") != signature:
        raise ValueError(f"Input cache does not match this run: {path}")
    return saved["batches"]


def _row_normalize_with_identity(scores: torch.Tensor) -> torch.Tensor:
    denominator = scores.sum(dim=-1, keepdim=True)
    normalized = scores / denominator.clamp_min(_NORMALIZATION_EPSILON)
    zero_rows = denominator.squeeze(-1) <= _NORMALIZATION_EPSILON
    if torch.any(zero_rows):
        batch_indices, query_indices = zero_rows.nonzero(as_tuple=True)
        normalized[batch_indices, query_indices] = 0.0
        normalized[batch_indices, query_indices, query_indices] = 1.0
    return normalized


def _rollout(kernels: torch.Tensor) -> torch.Tensor:
    batch_size, _, sequence_length, _ = kernels.shape
    profile = torch.zeros(
        batch_size,
        sequence_length,
        device=kernels.device,
        dtype=torch.float64,
    )
    profile[:, -1] = 1.0
    for layer_idx in range(kernels.shape[1] - 1, -1, -1):
        profile = torch.bmm(
            profile.unsqueeze(1),
            kernels[:, layer_idx].double(),
        ).squeeze(1)
    return profile / profile.sum(dim=-1, keepdim=True).clamp_min(1e-300)


def _mix_raw_attention(
    attention: torch.Tensor,
    lambdas: torch.Tensor,
) -> torch.Tensor:
    sequence_length = attention.shape[-1]
    identity = torch.eye(
        sequence_length,
        device=attention.device,
        dtype=attention.dtype,
    )[None, None]
    return (1.0 - lambdas[:, :, None, None]) * identity + lambdas[:, :, None, None] * attention


def _accumulate_mixed_kernel_sum(
    target: torch.Tensor,
    attention: torch.Tensor,
    lambdas: torch.Tensor,
) -> None:
    """Accumulate mixed kernels layerwise on CPU to bound peak GPU memory."""
    cpu_lambdas = lambdas.detach().cpu().double()
    diagonal = torch.arange(attention.shape[-1])
    for layer_idx in range(attention.shape[1]):
        layer_attention = attention[:, layer_idx].detach().cpu().double()
        layer_lambda = cpu_lambdas[:, layer_idx]
        target[layer_idx] += (layer_lambda[:, None, None] * layer_attention).sum(dim=0)
        target[layer_idx, diagonal, diagonal] += (1.0 - layer_lambda).sum()


def main(  # noqa: C901, PLR0912, PLR0915
    eval_config: Annotated[Path, typer.Option("--eval-config", help="Path to an EvalConfig YAML.")],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Directory for rollout outputs (defaults to rollout_config.save_dir).",
        ),
    ] = None,
    rollout_config: Annotated[
        Path | None,
        typer.Option(
            "--rollout-config",
            help="Optional RopeRolloutConfig YAML defining RoPE rollout settings.",
        ),
    ] = None,
    measured_profile: Annotated[
        Path | None,
        typer.Option(
            "--measured-profile", help="Measured profile (.npy/.pt); required unless --kernel-only."
        ),
    ] = None,
    num_batches: Annotated[
        int | None,
        typer.Option(
            "--num-batches",
            help="Number of batches to process (defaults to eval_config.num_batches).",
        ),
    ] = None,
    skip_batches: Annotated[
        int, typer.Option("--skip-batches", help="Number of initial batches to skip.")
    ] = 0,
    query_chunk_size: Annotated[
        int | None,
        typer.Option(
            "--query-chunk-size",
            help="Chunk size along query axis (defaults to rollout_config or 16).",
        ),
    ] = None,
    variant_set: Annotated[
        VariantSet | None,
        typer.Option(
            "--variant-set",
            help="Use the three paper variants or the full diagnostic suite.",
        ),
    ] = None,
    kernel_only: Annotated[
        bool,
        typer.Option(
            "--kernel-only", help="Only average unmixed projection-aware transport kernels."
        ),
    ] = False,
    checkpoint_every: Annotated[
        int | None,
        typer.Option(
            "--checkpoint-every",
            help="Save restart state every N batches (0 disables).",
        ),
    ] = None,
    checkpoint_path: Annotated[
        Path | None,
        typer.Option("--checkpoint-path", help="Override checkpoint path."),
    ] = None,
    input_cache: Annotated[
        Path | None,
        typer.Option("--input-cache", help="Override tokenized-input cache path."),
    ] = None,
    no_resume: Annotated[
        bool,
        typer.Option("--no-resume", help="Ignore any existing checkpoint and start fresh."),
    ] = False,
    cpu_threads: Annotated[
        int,
        typer.Option("--cpu-threads", help="Max PyTorch CPU threads (0 leaves unchanged)."),
    ] = 8,
) -> None:
    """Run the forward source-contribution rollout experiment for RoPE models."""
    cfg = load_config(eval_config, EvalConfig)
    rcfg = load_config(rollout_config, RopeRolloutConfig) if rollout_config is not None else None
    if rcfg is not None:
        if rcfg.sequence_length != cfg.sequence_length:
            raise ValueError("Evaluation and rollout sequence lengths differ")
        if rcfg.model_id != cfg.hf_model_config.model_id:
            raise ValueError("Evaluation and rollout model IDs differ")

    resolved_output_dir = (
        output_dir if output_dir is not None else (rcfg.save_dir if rcfg is not None else None)
    )
    if resolved_output_dir is None:
        raise ValueError("--output-dir is required when --rollout-config has no save_dir")
    output_dir = resolved_output_dir
    num_batches = cfg.num_batches if num_batches is None else num_batches
    query_chunk_size = (
        (rcfg.query_chunk_size if rcfg is not None else 16)
        if query_chunk_size is None
        else query_chunk_size
    )
    variant_set = (
        (rcfg.variant_set if rcfg is not None else "paper") if variant_set is None else variant_set
    )
    checkpoint_every = (
        (rcfg.checkpoint_every if rcfg is not None else 25)
        if checkpoint_every is None
        else checkpoint_every
    )

    if not kernel_only and measured_profile is None:
        raise ValueError("--measured-profile is required unless --kernel-only is set")
    if checkpoint_every < 0:
        raise ValueError("--checkpoint-every must be nonnegative")
    if query_chunk_size < 1:
        raise ValueError("--query-chunk-size must be positive")
    if cpu_threads < 0:
        raise ValueError("--cpu-threads must be nonnegative")
    if cpu_threads:
        torch.set_num_threads(cpu_threads)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_path or (output_dir / "rollout_checkpoint.pt")
    cache_path = input_cache or (output_dir / "tokenized_inputs.pt")
    model, tokenizer = load_causal_lm(cfg, eager_attention=True, wrap_attention=True)
    layers, attention_modules = architecture_layers(model)
    num_layers = len(layers)
    if rcfg is not None and rcfg.num_layers != num_layers:
        raise ValueError(
            f"Rollout config expects {rcfg.num_layers} layers, model has {num_layers}",
        )
    sequence_length = cfg.sequence_length
    run_signature = {
        "model_id": cfg.hf_model_config.model_id,
        "dataset": cfg.dataset_config.model_dump(mode="json"),
        "sequence_length": sequence_length,
        "skip_batches": skip_batches,
        "variant_set": variant_set,
        "kernel_only": kernel_only,
        "num_layers": num_layers,
    }
    input_signature = {
        "model_id": cfg.hf_model_config.model_id,
        "dataset": cfg.dataset_config.model_dump(mode="json"),
        "sequence_length": sequence_length,
        "skip_batches": skip_batches,
    }
    cached_inputs = _load_input_cache(cache_path, input_signature)

    residual_inputs: list[torch.Tensor | None] = [None] * num_layers
    attention_outputs: list[torch.Tensor | None] = [None] * num_layers
    post_attention: list[torch.Tensor | None] = [None] * num_layers
    attention_scores: list[torch.Tensor | None] = [None] * num_layers
    post_scores: list[torch.Tensor | None] = [None] * num_layers
    full_scores: list[torch.Tensor | None] = [None] * num_layers
    handles: list[torch.utils.hooks.RemovableHandle] = []

    for layer_idx, (layer, attn_module) in enumerate(zip(layers, attention_modules, strict=True)):
        wrapper = cast("ForwardSourceAttention", attn_module)
        required = (
            "capture_source_projection_state",
            "value_source_removal_scores",
            "clear_source_projection_state",
        )
        if not all(hasattr(wrapper, name) for name in required):
            raise TypeError(
                f"{type(wrapper).__name__} does not support forward source attribution",
            )
        wrapper.capture_source_projection_state = True

        def capture_residual(
            _module: nn.Module,
            hook_args: tuple[Any, ...],
            *,
            index: int = layer_idx,
        ) -> None:
            residual_inputs[index] = hook_args[0]

        def capture_attention_output(
            _module: nn.Module,
            _hook_args: tuple[Any, ...],
            output: HookOutput,
            *,
            index: int = layer_idx,
        ) -> None:
            attention_output = output[0] if isinstance(output, tuple) else output
            residual = residual_inputs[index]
            if residual is None:
                raise RuntimeError(f"Layer {index} residual was not captured")
            residual = residual.to(attention_output.device, dtype=torch.float32)
            residual_inputs[index] = residual.detach()
            attention_outputs[index] = attention_output.detach()
            post_attention[index] = (residual + attention_output.float()).detach()
            if variant_set == "paper":
                layer_wrapper = cast("ForwardSourceAttention", attention_modules[index])
                (attention_raw,) = layer_wrapper.value_source_removal_scores(
                    [(None, attention_output.float())],
                    query_chunk_size=query_chunk_size,
                )
                attention_scores[index] = _row_normalize_with_identity(attention_raw).detach()
                layer_wrapper.clear_source_projection_state()

        def capture_block_output(
            _module: nn.Module,
            _hook_args: tuple[Any, ...],
            output: HookOutput,
            *,
            index: int = layer_idx,
        ) -> None:
            if variant_set == "paper":
                return
            block_output = output[0] if isinstance(output, tuple) else output
            residual = residual_inputs[index]
            attention_output = attention_outputs[index]
            post = post_attention[index]
            if residual is None or attention_output is None or post is None:
                raise RuntimeError(f"Layer {index} forward state was not captured")
            block_float = block_output.float()
            residual = residual.to(block_float.device)
            attention_output = attention_output.to(block_float.device)
            post = post.to(block_float.device)
            mlp_update = block_float - post
            layer_wrapper = cast("ForwardSourceAttention", attention_modules[index])
            attention_raw, post_raw, full_raw = layer_wrapper.value_source_removal_scores(
                [
                    (None, attention_output.float()),
                    (residual.float(), post),
                    (residual.float() + mlp_update, block_float),
                ],
                query_chunk_size=query_chunk_size,
            )
            attention_scores[index] = _row_normalize_with_identity(attention_raw).detach()
            post_scores[index] = _row_normalize_with_identity(post_raw).detach()
            full_scores[index] = _row_normalize_with_identity(full_raw).detach()
            layer_wrapper.clear_source_projection_state()

        handles.append(layer.register_forward_pre_hook(capture_residual))
        handles.append(attn_module.register_forward_hook(capture_attention_output))
        handles.append(layer.register_forward_hook(capture_block_output))

    names = _PAPER_NAMES if variant_set == "paper" else _DIAGNOSTIC_NAMES
    kernel_sums = {
        name: torch.zeros(num_layers, sequence_length, sequence_length, dtype=torch.float64)
        for name in names
    }
    profile_sums = {name: torch.zeros(sequence_length, dtype=torch.float64) for name in names}
    base_kernel_sums = {
        "standard_attention": torch.zeros(
            num_layers, sequence_length, sequence_length, dtype=torch.float64
        ),
        "forward_alti_attention": torch.zeros(
            num_layers, sequence_length, sequence_length, dtype=torch.float64
        ),
    }
    lambda_sum = torch.zeros(num_layers, dtype=torch.float64)
    lambda_sq_sum = torch.zeros(num_layers, dtype=torch.float64)
    three_norm_lambda_sum = torch.zeros(num_layers, dtype=torch.float64)
    three_norm_lambda_sq_sum = torch.zeros(num_layers, dtype=torch.float64)
    token_three_norm_lambda_sum = torch.zeros(num_layers, dtype=torch.float64)
    token_three_norm_lambda_sq_sum = torch.zeros(num_layers, dtype=torch.float64)
    mean_norm_three_norm_lambda_sum = torch.zeros(num_layers, dtype=torch.float64)
    mean_norm_three_norm_lambda_sq_sum = torch.zeros(num_layers, dtype=torch.float64)
    sample_count = 0
    batches_processed = 0

    accumulator_names = (
        "kernel_sums",
        "profile_sums",
        "base_kernel_sums",
        "lambda_sum",
        "lambda_sq_sum",
        "three_norm_lambda_sum",
        "three_norm_lambda_sq_sum",
        "token_three_norm_lambda_sum",
        "token_three_norm_lambda_sq_sum",
        "mean_norm_three_norm_lambda_sum",
        "mean_norm_three_norm_lambda_sq_sum",
    )

    if ckpt_path.exists() and not no_resume:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if checkpoint.get("signature") != run_signature:
            raise ValueError(f"Checkpoint does not match this run: {ckpt_path}")
        if checkpoint.get("variant_names") != names:
            raise ValueError(f"Checkpoint variants do not match this run: {ckpt_path}")
        kernel_sums = checkpoint["kernel_sums"]
        profile_sums = checkpoint["profile_sums"]
        base_kernel_sums = checkpoint["base_kernel_sums"]
        lambda_sum = checkpoint["lambda_sum"]
        lambda_sq_sum = checkpoint["lambda_sq_sum"]
        three_norm_lambda_sum = checkpoint["three_norm_lambda_sum"]
        three_norm_lambda_sq_sum = checkpoint["three_norm_lambda_sq_sum"]
        token_three_norm_lambda_sum = checkpoint["token_three_norm_lambda_sum"]
        token_three_norm_lambda_sq_sum = checkpoint["token_three_norm_lambda_sq_sum"]
        mean_norm_three_norm_lambda_sum = checkpoint["mean_norm_three_norm_lambda_sum"]
        mean_norm_three_norm_lambda_sq_sum = checkpoint["mean_norm_three_norm_lambda_sq_sum"]
        sample_count = int(checkpoint["sample_count"])
        batches_processed = int(checkpoint["batches_processed"])
        logger.info(
            "Resuming RoPE rollout run",
            checkpoint=str(ckpt_path),
            batches_processed=batches_processed,
            sample_count=sample_count,
        )

    accumulators = {
        "kernel_sums": kernel_sums,
        "profile_sums": profile_sums,
        "base_kernel_sums": base_kernel_sums,
        "lambda_sum": lambda_sum,
        "lambda_sq_sum": lambda_sq_sum,
        "three_norm_lambda_sum": three_norm_lambda_sum,
        "three_norm_lambda_sq_sum": three_norm_lambda_sq_sum,
        "token_three_norm_lambda_sum": token_three_norm_lambda_sum,
        "token_three_norm_lambda_sq_sum": token_three_norm_lambda_sq_sum,
        "mean_norm_three_norm_lambda_sum": mean_norm_three_norm_lambda_sum,
        "mean_norm_three_norm_lambda_sq_sum": mean_norm_three_norm_lambda_sq_sum,
    }

    def save_checkpoint() -> None:
        state: dict[str, Any] = {
            "signature": run_signature,
            "variant_names": names,
            "sample_count": sample_count,
            "batches_processed": batches_processed,
        }
        state.update({name: accumulators[name] for name in accumulator_names})
        _atomic_torch_save(state, ckpt_path)
        _save_input_cache(cached_inputs, cache_path, input_signature)

    stop_requested = False

    def request_stop(_signum: int, _frame: FrameType | None) -> None:
        nonlocal stop_requested
        stop_requested = True
        logger.info("Stop requested; checkpointing after the current batch.")

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    source_iterator = None
    try:
        if len(cached_inputs) < num_batches:
            source_iterator = iter(setup_dataloader(cfg, tokenizer))
            source_skip = skip_batches + len(cached_inputs)
            for _ in tqdm(range(source_skip), desc="Skipping cached corpus samples"):
                try:
                    next(source_iterator)
                except StopIteration:
                    source_iterator = None
                    break
        progress = tqdm(
            range(batches_processed, num_batches),
            initial=batches_processed,
            total=num_batches,
            desc="Corpus samples",
        )
        for batch_index in progress:
            if batch_index < len(cached_inputs):
                inputs = cached_inputs[batch_index]
            else:
                if source_iterator is None:
                    break
                try:
                    inputs = next(source_iterator)
                except StopIteration:
                    break
                cached_inputs.append(
                    {key: value.detach().cpu() for key, value in inputs.items()},
                )
            residual_inputs[:] = [None] * num_layers
            attention_outputs[:] = [None] * num_layers
            post_attention[:] = [None] * num_layers
            attention_scores[:] = [None] * num_layers
            post_scores[:] = [None] * num_layers
            full_scores[:] = [None] * num_layers
            with torch.inference_mode():
                model(
                    input_ids=inputs["input_ids"].to(model.device),
                    attention_mask=inputs["attention_mask"].to(model.device),
                    use_cache=False,
                )

            score_values = [value for value in attention_scores if value is not None]
            if len(score_values) != num_layers:
                raise RuntimeError("Not all projected attention kernels were captured")
            rollout_device = score_values[0].device
            contribution_attention = torch.stack(
                [value.to(rollout_device) for value in score_values],
                dim=1,
            ).float()
            if kernel_only:
                batch_size = contribution_attention.shape[0]
                base_kernel_sums["forward_alti_attention"] += (
                    contribution_attention.detach().cpu().double().sum(dim=0)
                )
                sample_count += batch_size
                batches_processed += 1
                if checkpoint_every and batches_processed % checkpoint_every == 0:
                    save_checkpoint()
                if stop_requested:
                    save_checkpoint()
                    break
                continue

            raw_probabilities = [
                cast("ForwardSourceAttention", attn_module).last_attention_probs
                for attn_module in attention_modules
            ]
            if any(value is None for value in raw_probabilities):
                raise RuntimeError("Not all raw attention kernels were captured")
            raw = torch.stack(
                [cast("torch.Tensor", value).to(rollout_device) for value in raw_probabilities],
                dim=1,
            ).float()
            if variant_set == "diagnostic":
                post = torch.stack(
                    [value.to(rollout_device) for value in post_scores if value is not None],
                    dim=1,
                ).float()
                full = torch.stack(
                    [value.to(rollout_device) for value in full_scores if value is not None],
                    dim=1,
                ).float()

            lambda_layers: list[torch.Tensor] = []
            three_norm_lambda_layers: list[torch.Tensor] = []
            token_three_norm_lambda_layers: list[torch.Tensor] = []
            mean_norm_three_norm_lambda_layers: list[torch.Tensor] = []
            for residual, attention_output in zip(residual_inputs, attention_outputs, strict=True):
                if residual is None or attention_output is None:
                    raise RuntimeError("Layer state missing while computing lambda")
                original, seq_tn, tok_tn, ratio_mean = compute_lambda_variants(
                    residual.to(rollout_device),
                    attention_output.to(rollout_device),
                )
                lambda_layers.append(original)
                three_norm_lambda_layers.append(seq_tn)
                token_three_norm_lambda_layers.append(tok_tn)
                mean_norm_three_norm_lambda_layers.append(ratio_mean)

            batch_lambdas = torch.stack(lambda_layers, dim=1)
            batch_three_norm_lambdas = torch.stack(three_norm_lambda_layers, dim=1)
            batch_token_three_norm_lambdas = torch.stack(token_three_norm_lambda_layers, dim=1)
            batch_mean_norm_three_norm_lambdas = torch.stack(
                mean_norm_three_norm_lambda_layers, dim=1
            )

            if variant_set == "paper":
                paper_variant_lambdas = {
                    names[0]: batch_three_norm_lambdas,
                    names[1]: torch.full_like(batch_three_norm_lambdas, 0.5),
                    names[2]: torch.ones_like(batch_three_norm_lambdas),
                }
            else:
                variants = {
                    names[0]: _mix_raw_attention(raw, batch_lambdas),
                    names[1]: _mix_raw_attention(raw, batch_three_norm_lambdas),
                    names[2]: _mix_raw_attention(raw, batch_token_three_norm_lambdas),
                    names[3]: _mix_raw_attention(raw, batch_mean_norm_three_norm_lambdas),
                    names[4]: _mix_raw_attention(contribution_attention, batch_lambdas),
                    names[5]: _mix_raw_attention(contribution_attention, batch_three_norm_lambdas),
                    names[6]: _mix_raw_attention(
                        contribution_attention, batch_token_three_norm_lambdas
                    ),
                    names[7]: _mix_raw_attention(
                        contribution_attention, batch_mean_norm_three_norm_lambdas
                    ),
                    names[8]: post,
                    names[9]: full,
                    names[10]: raw,
                    names[11]: contribution_attention,
                }
            batch_size = raw.shape[0]
            base_kernel_sums["standard_attention"] += raw.detach().cpu().double().sum(dim=0)
            base_kernel_sums["forward_alti_attention"] += (
                contribution_attention.detach().cpu().double().sum(dim=0)
            )
            if variant_set == "paper":
                for name, variant_lambdas in paper_variant_lambdas.items():
                    _accumulate_mixed_kernel_sum(
                        kernel_sums[name],
                        contribution_attention,
                        variant_lambdas,
                    )
                    profile_sums[name] += (
                        rollout_last_rows(contribution_attention, variant_lambdas)
                        .detach()
                        .cpu()
                        .double()
                        .sum(dim=0)
                    )
            else:
                for name, kernels in variants.items():
                    kernel_sums[name] += kernels.detach().cpu().double().sum(dim=0)
                    profile_sums[name] += _rollout(kernels).detach().cpu().double().sum(dim=0)

            lambda_sum += batch_lambdas.detach().cpu().double().sum(dim=0)
            lambda_sq_sum += batch_lambdas.detach().cpu().double().square().sum(dim=0)
            three_norm_lambda_sum += batch_three_norm_lambdas.detach().cpu().double().sum(dim=0)
            three_norm_lambda_sq_sum += (
                batch_three_norm_lambdas.detach().cpu().double().square().sum(dim=0)
            )
            token_three_norm_lambda_sum += (
                batch_token_three_norm_lambdas.detach().cpu().double().sum(dim=0)
            )
            token_three_norm_lambda_sq_sum += (
                batch_token_three_norm_lambdas.detach().cpu().double().square().sum(dim=0)
            )
            mean_norm_three_norm_lambda_sum += (
                batch_mean_norm_three_norm_lambdas.detach().cpu().double().sum(dim=0)
            )
            mean_norm_three_norm_lambda_sq_sum += (
                batch_mean_norm_three_norm_lambdas.detach().cpu().double().square().sum(dim=0)
            )
            sample_count += batch_size
            batches_processed += 1
            if checkpoint_every and batches_processed % checkpoint_every == 0:
                save_checkpoint()
            if stop_requested:
                save_checkpoint()
                break
    finally:
        close_dataloader_iterator(source_iterator)
        for handle in handles:
            handle.remove()

    if stop_requested:
        logger.info(
            "Stopped RoPE rollout run; resume state saved",
            batches_processed=batches_processed,
            sample_count=sample_count,
            checkpoint=str(ckpt_path),
        )
        return

    if sample_count == 0:
        raise RuntimeError("No samples were processed")

    if kernel_only:
        np.savez(
            output_dir / "transport_kernels.npz",
            sample_count=np.asarray(sample_count),
            batches_processed=np.asarray(batches_processed),
            mean_forward_alti_attention=(base_kernel_sums["forward_alti_attention"] / sample_count)
            .float()
            .numpy(),
        )
        ckpt_path.unlink(missing_ok=True)
        logger.info(
            "Saved corpus-averaged unmixed transport kernels",
            samples=sample_count,
            path=str(output_dir / "transport_kernels.npz"),
        )
        return

    mean_lambda = lambda_sum / sample_count
    lambda_variance = (lambda_sq_sum / sample_count - mean_lambda.square()).clamp_min(0.0)
    lambda_ci95 = 1.96 * torch.sqrt(lambda_variance / sample_count)
    mean_three_norm_lambda = three_norm_lambda_sum / sample_count
    three_norm_lambda_variance = (
        three_norm_lambda_sq_sum / sample_count - mean_three_norm_lambda.square()
    ).clamp_min(0.0)
    three_norm_lambda_ci95 = 1.96 * torch.sqrt(three_norm_lambda_variance / sample_count)
    mean_token_three_norm_lambda = token_three_norm_lambda_sum / sample_count
    token_three_norm_lambda_variance = (
        token_three_norm_lambda_sq_sum / sample_count - mean_token_three_norm_lambda.square()
    ).clamp_min(0.0)
    token_three_norm_lambda_ci95 = 1.96 * torch.sqrt(
        token_three_norm_lambda_variance / sample_count,
    )
    mean_mean_norm_three_norm_lambda = mean_norm_three_norm_lambda_sum / sample_count
    mean_norm_three_norm_lambda_variance = (
        mean_norm_three_norm_lambda_sq_sum / sample_count
        - mean_mean_norm_three_norm_lambda.square()
    ).clamp_min(0.0)
    mean_norm_three_norm_lambda_ci95 = 1.96 * torch.sqrt(
        mean_norm_three_norm_lambda_variance / sample_count,
    )

    profiles: dict[str, dict[str, np.ndarray]] = {
        "Product of corpus-mean kernels": {},
        "Mean of per-sample rollouts": {},
        "Separate means": {},
    }
    mean_kernels: dict[str, np.ndarray] = {}
    for name in names:
        mean_kernel = (kernel_sums[name] / sample_count).float().to(model.device)
        profiles["Product of corpus-mean kernels"][name] = normalize_profile(
            _rollout(mean_kernel.unsqueeze(0))[0].cpu().numpy(),
        )
        profiles["Mean of per-sample rollouts"][name] = normalize_profile(
            (profile_sums[name] / sample_count).numpy(),
        )
        mean_kernels[name] = mean_kernel.cpu().numpy()

    mean_standard_attention = (
        (base_kernel_sums["standard_attention"] / sample_count).float().to(model.device)
    )
    mean_forward_alti_attention = (
        (base_kernel_sums["forward_alti_attention"] / sample_count).float().to(model.device)
    )

    if variant_set == "paper":
        fixed_half_mean = torch.full_like(mean_three_norm_lambda.unsqueeze(0), 0.5).to(
            model.device,
        )
        separate_mean_variants = {
            names[0]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                mean_three_norm_lambda.unsqueeze(0).to(model.device),
            )[0],
            names[1]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                fixed_half_mean,
            )[0],
            names[2]: mean_forward_alti_attention,
        }
    else:
        separate_mean_variants = {
            names[0]: _mix_raw_attention(
                mean_standard_attention.unsqueeze(0),
                mean_lambda.unsqueeze(0).to(model.device),
            )[0],
            names[1]: _mix_raw_attention(
                mean_standard_attention.unsqueeze(0),
                mean_three_norm_lambda.unsqueeze(0).to(model.device),
            )[0],
            names[2]: _mix_raw_attention(
                mean_standard_attention.unsqueeze(0),
                mean_token_three_norm_lambda.unsqueeze(0).to(model.device),
            )[0],
            names[3]: _mix_raw_attention(
                mean_standard_attention.unsqueeze(0),
                mean_mean_norm_three_norm_lambda.unsqueeze(0).to(model.device),
            )[0],
            names[4]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                mean_lambda.unsqueeze(0).to(model.device),
            )[0],
            names[5]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                mean_three_norm_lambda.unsqueeze(0).to(model.device),
            )[0],
            names[6]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                mean_token_three_norm_lambda.unsqueeze(0).to(model.device),
            )[0],
            names[7]: _mix_raw_attention(
                mean_forward_alti_attention.unsqueeze(0),
                mean_mean_norm_three_norm_lambda.unsqueeze(0).to(model.device),
            )[0],
            names[10]: mean_standard_attention,
            names[11]: mean_forward_alti_attention,
        }
    for name, kernels in separate_mean_variants.items():
        profiles["Separate means"][name] = normalize_profile(
            _rollout(kernels.unsqueeze(0))[0].cpu().numpy(),
        )

    assert measured_profile is not None
    measured = load_measured_profile(measured_profile, -1)
    results: list[dict[str, str | float]] = []
    for aggregation, aggregation_profiles in profiles.items():
        for name, profile in aggregation_profiles.items():
            results.append(
                {
                    "aggregation": aggregation,
                    "variant": name,
                    **profile_distance_metrics(measured, profile),
                },
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "forward_source_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    np.savetxt(
        output_dir / "lambda_schedule.csv",
        np.column_stack(
            (
                np.arange(num_layers),
                mean_lambda.numpy(),
                (mean_lambda - lambda_ci95).numpy(),
                (mean_lambda + lambda_ci95).numpy(),
                mean_three_norm_lambda.numpy(),
                (mean_three_norm_lambda - three_norm_lambda_ci95).numpy(),
                (mean_three_norm_lambda + three_norm_lambda_ci95).numpy(),
                mean_token_three_norm_lambda.numpy(),
                (mean_token_three_norm_lambda - token_three_norm_lambda_ci95).numpy(),
                (mean_token_three_norm_lambda + token_three_norm_lambda_ci95).numpy(),
                mean_mean_norm_three_norm_lambda.numpy(),
                (mean_mean_norm_three_norm_lambda - mean_norm_three_norm_lambda_ci95).numpy(),
                (mean_mean_norm_three_norm_lambda + mean_norm_three_norm_lambda_ci95).numpy(),
            ),
        ),
        delimiter=",",
        header=(
            "layer,norm_ratio_mean,norm_ratio_ci95_lower,norm_ratio_ci95_upper,"
            "three_norm_frobenius_mean,three_norm_frobenius_ci95_lower,"
            "three_norm_frobenius_ci95_upper,three_norm_token_mean,"
            "three_norm_token_ci95_lower,three_norm_token_ci95_upper,"
            "three_norm_ratio_of_token_mean_norms,"
            "three_norm_ratio_of_token_mean_norms_ci95_lower,"
            "three_norm_ratio_of_token_mean_norms_ci95_upper"
        ),
        comments="",
    )
    np.savez(
        output_dir / "forward_source_profiles.npz",
        allow_pickle=True,
        variant_names=np.asarray(names),
        variant_set=np.asarray(variant_set),
        sample_count=np.asarray(sample_count),
        batches_processed=np.asarray(batches_processed),
        measured=measured,
        mean_lambda=mean_lambda.numpy(),
        lambda_ci95=lambda_ci95.numpy(),
        mean_three_norm_lambda=mean_three_norm_lambda.numpy(),
        three_norm_lambda_ci95=three_norm_lambda_ci95.numpy(),
        mean_token_three_norm_lambda=mean_token_three_norm_lambda.numpy(),
        token_three_norm_lambda_ci95=token_three_norm_lambda_ci95.numpy(),
        mean_mean_norm_three_norm_lambda=mean_mean_norm_three_norm_lambda.numpy(),
        mean_norm_three_norm_lambda_ci95=mean_norm_three_norm_lambda_ci95.numpy(),
        mean_standard_attention=mean_standard_attention.cpu().numpy(),
        mean_forward_alti_attention=mean_forward_alti_attention.cpu().numpy(),
        **{
            f"profile_{aggregation_index}_{variant_index}": profile
            for aggregation_index, aggregation_profiles in enumerate(profiles.values())
            for variant_index, profile in enumerate(aggregation_profiles.values())
        },
        **{f"kernel_{index}": mean_kernels[name] for index, name in enumerate(names)},
    )

    positions = np.arange(sequence_length)
    colors = [
        "#4477AA",
        "#66CCEE",
        "#009988",
        "#CCBB44",
        "#AA3377",
        "#EE99AA",
        "#228833",
        "#EE6677",
        "#BBBBBB",
        "#000000",
        "#332288",
        "#882255",
    ]
    fig, axes = plt.subplots(1, len(profiles), figsize=(17.25, 4.1), dpi=200, sharey=True)
    for ax, (aggregation, aggregation_profiles) in zip(axes, profiles.items(), strict=True):
        ax.plot(positions, measured, color="black", linewidth=2.3, label="Measured")
        for color, (name, profile) in zip(colors, aggregation_profiles.items(), strict=False):
            metric = profile_distance_metrics(measured, profile)["wasserstein_normalized"]
            ax.plot(
                positions,
                profile,
                color=color,
                linewidth=1.7,
                label=f"{name} (W1={metric:.3f})",
            )
        ax.set_title(aggregation)
        ax.set_xlabel("Token position")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Normalized influence")
    fig.tight_layout()
    fig.savefig(output_dir / "forward_source_rollout.png", bbox_inches="tight")
    fig.savefig(output_dir / "forward_source_rollout.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=200)
    layer_positions = np.arange(num_layers)
    series = (
        (mean_lambda, lambda_ci95, "#4477AA", "Original norm ratio"),
        (
            mean_token_three_norm_lambda,
            token_three_norm_lambda_ci95,
            "#009988",
            "Three-norm token mean",
        ),
        (
            mean_mean_norm_three_norm_lambda,
            mean_norm_three_norm_lambda_ci95,
            "#CCBB44",
            "Three-norm ratio of token-mean norms",
        ),
        (mean_three_norm_lambda, three_norm_lambda_ci95, "#AA3377", "Three-norm Frobenius"),
    )
    for mean_curve, ci_curve, color, label in series:
        ax.plot(layer_positions, mean_curve.numpy(), color=color, linewidth=2, label=label)
        ax.fill_between(
            layer_positions,
            (mean_curve - ci_curve).numpy(),
            (mean_curve + ci_curve).numpy(),
            color=color,
            alpha=0.2,
        )
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"Effective attention mixing $\lambda_t$")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "lambda_schedule.png", bbox_inches="tight")
    fig.savefig(output_dir / "lambda_schedule.pdf", bbox_inches="tight")
    plt.close(fig)

    _save_input_cache(cached_inputs, cache_path, input_signature)
    ckpt_path.unlink(missing_ok=True)

    logger.info(
        "Completed RoPE forward-source rollout",
        samples=sample_count,
        lambda_mean=mean_lambda.tolist(),
        three_norm_lambda_mean=mean_three_norm_lambda.tolist(),
        output_dir=str(output_dir),
    )


if __name__ == "__main__":
    typer.run(main)
