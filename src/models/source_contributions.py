"""Forward-only source-vector attribution utilities for attention wrappers."""

from typing import Protocol

import einops
from jaxtyping import Float, Int
import torch
from torch import nn

from src.util.accelerate import materialize_offloaded_module


class SourceContributionAttention(Protocol):
    """Structural interface required by the source-contribution routines."""

    o_proj: nn.Linear
    capture_source_projection_state: bool
    last_source_attention_probs: Float[torch.Tensor, "batch heads query key"] | None
    last_source_value_states: Float[torch.Tensor, "batch heads key head_dim"] | None


def project_values_by_head(
    module: SourceContributionAttention,
    value_states: Float[torch.Tensor, "batch heads key head_dim"],
) -> Float[torch.Tensor, "batch heads key hidden"]:
    """
    Project each head and value vector through its block of the output map.

    Args:
        module: Attention wrapper exposing a bias-free `o_proj` linear layer.
        value_states: Expanded value tensor of shape `(batch, heads, key, head_dim)`.

    Returns:
        Projected value tensor of shape `(batch, heads, key, hidden)`.

    """
    with materialize_offloaded_module(module.o_proj):
        if module.o_proj.bias is not None:
            raise NotImplementedError(
                "Source-vector decomposition currently requires a bias-free output projection",
            )
        head_count = value_states.shape[1]
        head_dimension = value_states.shape[-1]
        _output_dimension, input_dimension = module.o_proj.weight.shape
        if input_dimension != head_count * head_dimension:
            raise ValueError(
                "Output projection shape does not match the captured heads"
            )
        head_projection_weights: Float[torch.Tensor, "hidden heads head_dim"] = (
            einops.rearrange(
                module.o_proj.weight,
                "hidden (heads head_dim) -> hidden heads head_dim",
                heads=head_count,
                head_dim=head_dimension,
            )
        )
        return einops.einsum(
            value_states,
            head_projection_weights,
            "batch heads key head_dim, hidden heads head_dim -> batch heads key hidden",
        )


def initialize_source_contribution_state(
    module: SourceContributionAttention,
) -> None:
    """
    Initialize the transient tensors used by forward contribution hooks.

    Args:
        module: Attention wrapper whose capture attributes are initialized.

    """
    module.capture_source_projection_state = False
    module.last_source_attention_probs = None
    module.last_source_value_states = None


def capture_source_contribution_state(
    module: SourceContributionAttention,
    *,
    attention_probs: Float[torch.Tensor, "batch heads query key"],
    expanded_value_states: Float[torch.Tensor, "batch heads key head_dim"],
) -> None:
    """
    Retain exact attention probabilities and repeated value vectors.

    Args:
        module: Attention wrapper receiving captured tensors when capture mode is enabled.
        attention_probs: Attention probability tensor of shape `(batch, heads, query, key)`.
        expanded_value_states: Head-expanded value tensor of shape `(batch, heads, key, head_dim)`.

    """
    if not module.capture_source_projection_state:
        return
    module.last_source_attention_probs = attention_probs.to(
        device=expanded_value_states.device,
        dtype=expanded_value_states.dtype,
    ).detach()
    module.last_source_value_states = expanded_value_states.detach()


def clear_source_contribution_state(module: SourceContributionAttention) -> None:
    """
    Release tensors retained for the current forward-hook invocation.

    Args:
        module: Attention wrapper whose captured tensors are cleared.

    """
    module.last_source_attention_probs = None
    module.last_source_value_states = None


def value_source_removal_scores(
    module: SourceContributionAttention,
    decompositions: list[
        tuple[
            Float[torch.Tensor, "batch query hidden"] | None,
            Float[torch.Tensor, "batch query hidden"],
        ]
    ],
    *,
    query_chunk_size: int,
) -> list[Float[torch.Tensor, "batch query key"]]:
    """
    Return ALTI scores for exact per-source `A V W_O` vectors.

    Each decomposition pairs an optional vector added to source `j=i` with the corresponding local output vector.
    The score equals the positive reduction in the output L1 norm upon removing that source contribution, capturing vector direction and cancellation directly from forward activations.

    Args:
        module: Attention wrapper holding captured attention probabilities and value states.
        decompositions: Per-output tuples pairing an optional diagonal addition tensor with the local target tensor.
        query_chunk_size: Number of query positions processed per chunk.

    Returns:
        List of source removal score tensors matching the order of `decompositions`.

    """
    attention_probs = module.last_source_attention_probs
    value_states = module.last_source_value_states
    if attention_probs is None or value_states is None:
        raise RuntimeError("Source-projection state was not captured")
    batch_size, _, query_count, key_count = attention_probs.shape
    # Linearity of W_O lets us project each head-value vector once and weight the projected vectors by attention probabilities.
    projected_values: Float[torch.Tensor, "batch heads key hidden"] = (
        project_values_by_head(
            module,
            value_states,
        )
    )
    results: list[Float[torch.Tensor, "batch query key"]] = [
        torch.empty(
            batch_size,
            query_count,
            key_count,
            device=value_states.device,
            dtype=torch.float32,
        )
        for _ in decompositions
    ]
    for query_start in range(0, query_count, query_chunk_size):
        query_stop = min(query_start + query_chunk_size, query_count)
        probabilities: Float[torch.Tensor, "batch heads chunk key"] = attention_probs[
            :,
            :,
            query_start:query_stop,
            :,
        ]
        projected_sources: Float[torch.Tensor, "batch chunk key hidden"] = (
            einops.einsum(
                probabilities,
                projected_values,
                "batch heads chunk key, batch heads key hidden -> batch chunk key hidden",
            )
        )
        local_queries: Int[torch.Tensor, " chunk"] = torch.arange(
            query_stop - query_start,
            device=value_states.device,
        )
        global_queries: Int[torch.Tensor, " chunk"] = torch.arange(
            query_start,
            query_stop,
            device=value_states.device,
        )
        for result, (diagonal_addition, target) in zip(
            results,
            decompositions,
            strict=True,
        ):
            if diagonal_addition is None:
                contribution: Float[torch.Tensor, "batch chunk key hidden"] = (
                    projected_sources
                )
            else:
                contribution = projected_sources.clone()
                contribution[:, local_queries, global_queries] += diagonal_addition[
                    :,
                    global_queries,
                ].to(dtype=contribution.dtype)
            target_chunk: Float[torch.Tensor, "batch chunk hidden"] = target[
                :,
                query_start:query_stop,
            ].float()
            target_norm: Float[torch.Tensor, "batch chunk 1"] = (
                torch.linalg.vector_norm(
                    target_chunk,
                    ord=1,
                    dim=-1,
                    keepdim=True,
                )
            )
            removed_norm: Float[torch.Tensor, "batch chunk key"] = (
                torch.linalg.vector_norm(
                    einops.rearrange(
                        target_chunk, "batch chunk hidden -> batch chunk 1 hidden"
                    )
                    - contribution.float(),
                    ord=1,
                    dim=-1,
                )
            )
            result[:, query_start:query_stop] = (target_norm - removed_norm).clamp_min(
                0.0,
            )
    return results
