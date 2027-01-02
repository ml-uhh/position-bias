"""Centralized typed forward hooks for activation capture, transport kernels, and branch scaling."""

from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Self

import einops
from jaxtyping import Bool, Float, Int, Shaped
import torch
from torch import Tensor, nn
from transformers.models.bloom.modeling_bloom import BloomAttention
from transformers.models.falcon.modeling_falcon import FalconAttention

from src.models.architecture import (
    AlibiAttentionModule,
    RopeAttentionWrapper,
    alibi_attention_modules,
    architecture_layers,
    attention_branch_modules,
    source_attention_wrappers,
)

NORMALIZATION_EPSILON = 1e-30
HookOutput = Shaped[Tensor, "..."] | tuple[Shaped[Tensor, "..."], ...]


def extract_attention_tensor(
    output: HookOutput,
) -> Float[Tensor, "batch sequence_length hidden"]:
    """
    Return the pre-residual attention branch tensor from a hook output.

    Args:
        output: Raw module hook output tensor or tuple containing the hidden tensor at index 0.

    Returns:
        Pre-residual attention output tensor.

    """
    if isinstance(output, tuple):
        return output[0]
    return output


def row_normalize_with_identity(
    scores: Float[Tensor, "batch query key"],
) -> Float[Tensor, "batch query key"]:
    """
    Normalize nonnegative score rows and assign identity rows where a row sums near zero.

    Args:
        scores: Nonnegative score matrix tensor of shape `(batch, query, key)`.

    Returns:
        Row-stochastic kernel tensor matching the shape of `scores`.

    """
    denominator: Float[Tensor, "batch query 1"] = einops.reduce(
        scores,
        "batch query key -> batch query 1",
        "sum",
    )
    normalized: Float[Tensor, "batch query key"] = scores / denominator.clamp_min(
        NORMALIZATION_EPSILON,
    )
    zero_rows: Bool[Tensor, "batch query"] = (
        einops.rearrange(denominator, "batch query 1 -> batch query")
        <= NORMALIZATION_EPSILON
    )
    if torch.any(zero_rows):
        batch_indices: Int[Tensor, " zero_count"]
        query_indices: Int[Tensor, " zero_count"]
        batch_indices, query_indices = zero_rows.nonzero(as_tuple=True)
        normalized[batch_indices, query_indices] = 0.0
        normalized[batch_indices, query_indices, query_indices] = 1.0
    return normalized


def _split_falcon_query_key(
    attention_module: FalconAttention,
    fused_qkv: Float[Tensor, "batch sequence_length qkv_width"],
) -> tuple[
    Float[Tensor, "batch heads sequence_length head_dim"],
    Float[Tensor, "batch kv_heads sequence_length head_dim"],
]:
    if attention_module.multi_query:
        qkv_heads: Float[Tensor, "batch total_heads sequence_length head_dim"] = (
            einops.rearrange(
                fused_qkv,
                "batch seq (total_heads head_dim) -> batch total_heads seq head_dim",
                total_heads=attention_module.num_heads + 2,
                head_dim=attention_module.head_dim,
            )
        )
        return qkv_heads[:, :-2], qkv_heads[:, [-2]]
    qkv: Float[Tensor, "three batch heads sequence_length head_dim"] = einops.rearrange(
        fused_qkv,
        "batch seq (heads three head_dim) -> three batch heads seq head_dim",
        heads=attention_module.num_heads,
        three=3,
        head_dim=attention_module.head_dim,
    )
    return qkv[0], qkv[1]


def _compute_falcon_attention_kernel(
    attention_module: FalconAttention,
    *,
    fused_qkv: Float[Tensor, "batch sequence_length qkv_width"],
    attention_mask: Float[Tensor, "batch mask_heads sequence_length target_length"],
) -> Float[Tensor, "batch sequence_length sequence_length"]:
    query_layer, key_layer = _split_falcon_query_key(attention_module, fused_qkv)
    key_length = int(key_layer.shape[-2])
    mask_slice: Float[Tensor, "batch mask_heads sequence_length sequence_length"] = (
        attention_mask[:, :, :, :key_length].float()
    )
    logits: Float[Tensor, "batch heads sequence_length sequence_length"] = (
        query_layer.float()
        @ einops.rearrange(
            key_layer.float(),
            "batch kv_heads key head_dim -> batch kv_heads head_dim key",
        )
    ) * float(attention_module.inv_norm_factor) + mask_slice
    probabilities: Float[Tensor, "batch heads sequence_length sequence_length"] = (
        torch.softmax(logits, dim=-1)
    )
    head_mean: Float[Tensor, "batch sequence_length sequence_length"] = einops.reduce(
        probabilities.to(dtype=torch.float64),
        "batch heads query key -> batch query key",
        "mean",
    ).cpu()
    return row_normalize_with_identity(head_mean)


def _compute_branch_inner_products(
    layer_pairs: Sequence[
        tuple[
            Float[Tensor, "batch sequence_length hidden"],
            Float[Tensor, "batch sequence_length hidden"],
        ]
    ],
) -> Float[Tensor, "batch layers 3"]:
    per_layer: list[Float[Tensor, "batch 3"]] = []
    for residual, attention_output in layer_pairs:
        residual_f32: Float[Tensor, "batch sequence_length hidden"] = residual.to(
            device=attention_output.device,
            dtype=torch.float32,
        )
        attention_f32: Float[Tensor, "batch sequence_length hidden"] = (
            attention_output.to(dtype=torch.float32)
        )
        r_sq: Float[Tensor, " batch"] = einops.reduce(
            residual_f32 * residual_f32,
            "batch seq hidden -> batch",
            "sum",
        )
        a_sq: Float[Tensor, " batch"] = einops.reduce(
            attention_f32 * attention_f32,
            "batch seq hidden -> batch",
            "sum",
        )
        dot: Float[Tensor, " batch"] = einops.reduce(
            residual_f32 * attention_f32,
            "batch seq hidden -> batch",
            "sum",
        )
        per_layer.append(torch.stack((r_sq, a_sq, dot), dim=-1).cpu())
    return torch.stack(per_layer, dim=1).to(dtype=torch.float64)


class BranchActivationCapture:
    """Capture per-layer pre-residual inputs and attention-branch outputs via forward hooks."""

    def __init__(
        self,
        *,
        decoder_layers: Sequence[nn.Module],
        attention_modules: Sequence[nn.Module],
    ) -> None:
        """
        Store matched decoder layers and attention-branch submodules for hook registration.

        Args:
            decoder_layers: Ordered sequence of transformer decoder block modules.
            attention_modules: Ordered sequence of pre-residual attention modules aligned with `decoder_layers`.

        """
        if not decoder_layers:
            raise ValueError("decoder_layers must be non-empty.")
        if len(decoder_layers) != len(attention_modules):
            raise ValueError(
                f"Expected equal numbers of decoder layers and attention modules, got {len(decoder_layers)} and {len(attention_modules)}."
            )
        self._decoder_layers = list(decoder_layers)
        self._attention_modules = list(attention_modules)
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._residuals: list[Float[Tensor, "batch sequence_length hidden"] | None] = [
            None
        ] * len(self._decoder_layers)
        self._attention_outputs: list[
            Float[Tensor, "batch sequence_length hidden"] | None
        ] = [None] * len(self._decoder_layers)

    @classmethod
    def from_model(cls, model: nn.Module) -> Self:
        """
        Create a branch capture context resolved from a supported causal LM.

        Args:
            model: Supported causal language model instance.

        Returns:
            Configured `BranchActivationCapture` instance.

        """
        decoder_layers, attention_modules = architecture_layers(model)
        return cls(decoder_layers=decoder_layers, attention_modules=attention_modules)

    @property
    def num_layers(self) -> int:
        """Return the number of hooked decoder layers."""
        return len(self._decoder_layers)

    def clear(self) -> None:
        """Release all captured tensors for the current batch."""
        self._residuals = [None] * self.num_layers
        self._attention_outputs = [None] * self.num_layers

    def _make_residual_hook(
        self,
        index: int,
    ) -> Callable[[nn.Module, tuple[object, ...]], None]:
        def capture_residual(_module: nn.Module, args: tuple[object, ...]) -> None:
            residual = args[0]
            if not isinstance(residual, Tensor):
                raise TypeError(
                    f"Layer {index} decoder input must be a Tensor, got {type(residual).__name__}."
                )
            self._residuals[index] = residual.detach()

        return capture_residual

    def _make_attention_hook(
        self,
        index: int,
    ) -> Callable[[nn.Module, tuple[object, ...], HookOutput], None]:
        def capture_attention(
            _module: nn.Module,
            _args: tuple[object, ...],
            output: HookOutput,
        ) -> None:
            self._attention_outputs[index] = extract_attention_tensor(output).detach()

        return capture_attention

    def open(self) -> Self:
        """
        Register pre-hooks on decoder layers and forward hooks on attention submodules.

        Returns:
            This `BranchActivationCapture` instance.

        """
        if self._handles:
            raise RuntimeError("BranchActivationCapture hooks are already registered.")
        self.clear()
        for layer_idx, (layer, attention_module) in enumerate(
            zip(self._decoder_layers, self._attention_modules, strict=True),
        ):
            self._handles.append(
                layer.register_forward_pre_hook(self._make_residual_hook(layer_idx)),
            )
            self._handles.append(
                attention_module.register_forward_hook(
                    self._make_attention_hook(layer_idx)
                ),
            )
        return self

    def close(self) -> None:
        """Remove all registered hooks and release captured tensors."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.clear()

    def layer_pairs(
        self,
    ) -> list[
        tuple[
            Float[Tensor, "batch sequence_length hidden"],
            Float[Tensor, "batch sequence_length hidden"],
        ]
    ]:
        """
        Return validated `(residual, attention_output)` pairs in layer order.

        Returns:
            List of `(residual, attention_output)` tensor pairs for each hooked layer.

        """
        pairs: list[
            tuple[
                Float[Tensor, "batch sequence_length hidden"],
                Float[Tensor, "batch sequence_length hidden"],
            ]
        ] = []
        for layer_idx, (residual, attention_output) in enumerate(
            zip(self._residuals, self._attention_outputs, strict=True),
        ):
            if residual is None or attention_output is None:
                raise RuntimeError(
                    f"Layer {layer_idx} activation pair was not captured."
                )
            if residual.shape != attention_output.shape:
                raise ValueError(
                    f"Layer {layer_idx} residual shape {tuple(residual.shape)} and attention shape {tuple(attention_output.shape)} must match."
                )
            pairs.append((residual, attention_output))
        return pairs

    def branch_inner_products(self) -> Float[Tensor, "batch layers 3"]:
        """
        Return per-sample, per-layer `[||r||^2, ||a||^2, <r, a>]` in CPU float64.

        Returns:
            CPU float64 tensor of shape `(batch, layers, 3)`.

        """
        return _compute_branch_inner_products(self.layer_pairs())

    def __enter__(self) -> Self:
        """
        Register hooks for the duration of the context.

        Returns:
            This `BranchActivationCapture` instance.

        """
        return self.open()

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """
        Remove hooks and clear captured tensors when exiting the context.

        Args:
            _exc_type: Exception class raised inside the context, if any.
            _exc_value: Exception instance raised inside the context, if any.
            _traceback: Traceback associated with the raised exception, if any.

        """
        self.close()


class AlibiAttentionCapture:
    """Capture ALiBi branch activations and head-averaged attention kernels in bounded memory."""

    def __init__(
        self,
        *,
        decoder_layers: Sequence[nn.Module],
        branch_modules: Sequence[nn.Module],
        attention_modules: Sequence[AlibiAttentionModule],
    ) -> None:
        """
        Store matched decoder layers, branch modules, and ALiBi attention modules.

        Args:
            decoder_layers: Ordered sequence of transformer decoder block modules.
            branch_modules: Ordered sequence of pre-residual branch modules aligned with `decoder_layers`.
            attention_modules: Ordered sequence of ALiBi attention modules aligned with `decoder_layers`.

        """
        if not decoder_layers:
            raise ValueError("decoder_layers must be non-empty.")
        if len(decoder_layers) != len(branch_modules) or len(decoder_layers) != len(
            attention_modules
        ):
            raise ValueError(
                f"Expected equal numbers of decoder layers, branch modules, and attention modules, got {len(decoder_layers)}, {len(branch_modules)}, and {len(attention_modules)}."
            )
        self._decoder_layers = list(decoder_layers)
        self._branch_modules = list(branch_modules)
        self._attention_modules = list(attention_modules)
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._residuals: list[Float[Tensor, "batch sequence_length hidden"] | None] = [
            None
        ] * len(self._decoder_layers)
        self._attention_outputs: list[
            Float[Tensor, "batch sequence_length hidden"] | None
        ] = [None] * len(self._decoder_layers)
        self._attention_kernels: list[
            Float[Tensor, "batch sequence_length sequence_length"] | None
        ] = [None] * len(self._decoder_layers)
        self._falcon_qkv: list[
            Float[Tensor, "batch sequence_length qkv_width"] | None
        ] = [None] * len(self._decoder_layers)

    @classmethod
    def from_model(cls, model: nn.Module) -> Self:
        """
        Create a streaming ALiBi attention capture context resolved from a supported model.

        Args:
            model: Supported ALiBi causal language model instance.

        Returns:
            Configured `AlibiAttentionCapture` instance.

        """
        decoder_layers, branch_modules, attention_modules = alibi_attention_modules(
            model
        )
        return cls(
            decoder_layers=decoder_layers,
            branch_modules=branch_modules,
            attention_modules=attention_modules,
        )

    @property
    def num_layers(self) -> int:
        """Return the number of hooked decoder layers."""
        return len(self._decoder_layers)

    def clear(self) -> None:
        """Release all captured tensors for the current batch."""
        self._residuals = [None] * self.num_layers
        self._attention_outputs = [None] * self.num_layers
        self._attention_kernels = [None] * self.num_layers
        self._falcon_qkv = [None] * self.num_layers

    def _make_residual_hook(
        self,
        index: int,
    ) -> Callable[[nn.Module, tuple[object, ...]], None]:
        def capture_residual(_module: nn.Module, args: tuple[object, ...]) -> None:
            residual = args[0]
            if not isinstance(residual, Tensor):
                raise TypeError(
                    f"Layer {index} decoder input must be a Tensor, got {type(residual).__name__}."
                )
            self._residuals[index] = residual.detach()

        return capture_residual

    def _make_branch_output_hook(
        self,
        index: int,
    ) -> Callable[[nn.Module, tuple[object, ...], HookOutput], None]:
        def capture_branch_output(
            _module: nn.Module,
            _args: tuple[object, ...],
            output: HookOutput,
        ) -> None:
            self._attention_outputs[index] = extract_attention_tensor(output).detach()

        return capture_branch_output

    def _make_attention_kernel_hook(
        self,
        index: int,
    ) -> Callable[
        [nn.Module, tuple[object, ...], tuple[object, ...]], tuple[object, ...]
    ]:
        def capture_attention_kernel(
            _module: nn.Module,
            _args: tuple[object, ...],
            output: tuple[object, ...],
        ) -> tuple[object, ...]:
            if len(output) < 2 or not isinstance(output[1], Tensor):
                raise RuntimeError(
                    f"Layer {index} ALiBi attention module did not return attention probabilities."
                )
            head_mean: Float[Tensor, "batch query key"] = einops.reduce(
                output[1].detach().to(dtype=torch.float64),
                "batch heads query key -> batch query key",
                "mean",
            ).cpu()
            self._attention_kernels[index] = row_normalize_with_identity(head_mean)
            # Return None in slot 1 so the outer model loop releases the 4D attention tensor immediately.
            return (output[0], None, *output[2:])

        return capture_attention_kernel

    def _make_falcon_qkv_hook(
        self,
        index: int,
    ) -> Callable[[nn.Module, tuple[object, ...], HookOutput], None]:
        def capture_falcon_qkv(
            _module: nn.Module,
            _args: tuple[object, ...],
            output: HookOutput,
        ) -> None:
            if not isinstance(output, Tensor) or output.ndim != 3:
                raise RuntimeError(
                    f"Layer {index} Falcon query_key_value output must be a 3D tensor."
                )
            self._falcon_qkv[index] = output.detach()

        return capture_falcon_qkv

    def _make_falcon_attention_kernel_hook(
        self,
        index: int,
        *,
        attention_module: FalconAttention,
    ) -> Callable[
        [nn.Module, tuple[object, ...], dict[str, object], tuple[object, ...]],
        tuple[object, ...],
    ]:
        def capture_falcon_attention_kernel(
            _module: nn.Module,
            args: tuple[object, ...],
            kwargs: dict[str, object],
            output: tuple[object, ...],
        ) -> tuple[object, ...]:
            try:
                fused_qkv = self._falcon_qkv[index]
                if not isinstance(fused_qkv, Tensor) or fused_qkv.ndim != 3:
                    raise RuntimeError(
                        f"Layer {index} Falcon query_key_value output was not captured as a 3D tensor."
                    )
                raw_mask = kwargs.get(
                    "attention_mask",
                    args[2] if len(args) > 2 else None,
                )
                if not isinstance(raw_mask, Tensor) or raw_mask.ndim != 4:
                    raise RuntimeError(
                        f"Layer {index} Falcon attention_mask must be a 4D ALiBi mask tensor."
                    )
                self._attention_kernels[index] = _compute_falcon_attention_kernel(
                    attention_module,
                    fused_qkv=fused_qkv,
                    attention_mask=raw_mask,
                )
            finally:
                self._falcon_qkv[index] = None
            if len(output) >= 2:
                return (output[0], None, *output[2:])
            return output

        return capture_falcon_attention_kernel

    def open(self) -> Self:
        """
        Register layer, branch, and streaming attention-probability hooks.

        Returns:
            This `AlibiAttentionCapture` instance.

        """
        if self._handles:
            raise RuntimeError("AlibiAttentionCapture hooks are already registered.")
        self.clear()

        def enable_attentions(
            _module: nn.Module,
            args: tuple[object, ...],
            kwargs: dict[str, object],
        ) -> tuple[tuple[object, ...], dict[str, object]]:
            return args, {**kwargs, "output_attentions": True}

        for layer_idx, (layer, branch_module, attention_module) in enumerate(
            zip(
                self._decoder_layers,
                self._branch_modules,
                self._attention_modules,
                strict=True,
            ),
        ):
            self._handles.append(
                layer.register_forward_pre_hook(self._make_residual_hook(layer_idx)),
            )
            # Register branch capture first so Falcon and MPT read the original output tuple.
            self._handles.append(
                branch_module.register_forward_hook(
                    self._make_branch_output_hook(layer_idx)
                ),
            )
            if isinstance(attention_module, BloomAttention):
                self._handles.append(
                    attention_module.register_forward_pre_hook(
                        enable_attentions,
                        with_kwargs=True,
                    )
                )
            if isinstance(attention_module, FalconAttention):
                # Reconstruct 1x-ALiBi probabilities from query_key_value while keeping FalconAttention on SDPA.
                self._handles.append(
                    attention_module.query_key_value.register_forward_hook(
                        self._make_falcon_qkv_hook(layer_idx),
                    )
                )
                self._handles.append(
                    attention_module.register_forward_hook(
                        self._make_falcon_attention_kernel_hook(
                            layer_idx,
                            attention_module=attention_module,
                        ),
                        with_kwargs=True,
                    )
                )
            else:
                self._handles.append(
                    attention_module.register_forward_hook(
                        self._make_attention_kernel_hook(layer_idx),
                    ),
                )
        return self

    def close(self) -> None:
        """Remove all registered hooks and release captured tensors."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.clear()

    def layer_pairs(
        self,
    ) -> list[
        tuple[
            Float[Tensor, "batch sequence_length hidden"],
            Float[Tensor, "batch sequence_length hidden"],
        ]
    ]:
        """
        Return validated `(residual, attention_output)` pairs in layer order.

        Returns:
            List of `(residual, attention_output)` tensor pairs for each hooked layer.

        """
        pairs: list[
            tuple[
                Float[Tensor, "batch sequence_length hidden"],
                Float[Tensor, "batch sequence_length hidden"],
            ]
        ] = []
        for layer_idx, (residual, attention_output) in enumerate(
            zip(self._residuals, self._attention_outputs, strict=True),
        ):
            if residual is None or attention_output is None:
                raise RuntimeError(
                    f"Layer {layer_idx} activation pair was not captured."
                )
            if residual.shape != attention_output.shape:
                raise ValueError(
                    f"Layer {layer_idx} residual shape {tuple(residual.shape)} and attention shape {tuple(attention_output.shape)} must match."
                )
            pairs.append((residual, attention_output))
        return pairs

    def branch_inner_products(self) -> Float[Tensor, "batch layers 3"]:
        """
        Return per-sample, per-layer `[||r||^2, ||a||^2, <r, a>]` in CPU float64.

        Returns:
            CPU float64 tensor of shape `(batch, layers, 3)`.

        """
        return _compute_branch_inner_products(self.layer_pairs())

    def attention_kernels(
        self,
    ) -> Float[Tensor, "batch layers sequence_length sequence_length"]:
        """
        Return stacked row-normalized head-averaged attention kernels in CPU float64.

        Returns:
            CPU float64 tensor of shape `(batch, layers, sequence_length, sequence_length)`.

        """
        kernels: list[Float[Tensor, "batch sequence_length sequence_length"]] = [
            value for value in self._attention_kernels if value is not None
        ]
        if len(kernels) != self.num_layers:
            raise RuntimeError(
                "ALiBi attention kernels are missing for one or more layers."
            )
        return torch.stack(kernels, dim=1)

    def __enter__(self) -> Self:
        """
        Register hooks for the duration of the context.

        Returns:
            This `AlibiAttentionCapture` instance.

        """
        return self.open()

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """
        Remove hooks and clear captured tensors when exiting the context.

        Args:
            _exc_type: Exception class raised inside the context, if any.
            _exc_value: Exception instance raised inside the context, if any.
            _traceback: Traceback associated with the raised exception, if any.

        """
        self.close()


class TransportActivationCapture:
    """Capture branch activations and projected RoPE transport kernels via forward hooks."""

    def __init__(
        self,
        *,
        decoder_layers: Sequence[nn.Module],
        attention_wrappers: Sequence[RopeAttentionWrapper],
        query_chunk_size: int,
    ) -> None:
        """
        Store matched decoder layers, RoPE wrappers, and chunk size for transport capture.

        Args:
            decoder_layers: Ordered sequence of transformer decoder block modules.
            attention_wrappers: Ordered sequence of wrapped RoPE attention modules aligned with `decoder_layers`.
            query_chunk_size: Number of query rows processed per chunk during transport computation.

        """
        if query_chunk_size < 1:
            raise ValueError(
                f"query_chunk_size must be positive, got {query_chunk_size}."
            )
        if not decoder_layers:
            raise ValueError("decoder_layers must be non-empty.")
        if len(decoder_layers) != len(attention_wrappers):
            raise ValueError(
                f"Expected equal numbers of decoder layers and attention wrappers, got {len(decoder_layers)} and {len(attention_wrappers)}."
            )
        self._decoder_layers = list(decoder_layers)
        self._attention_wrappers = list(attention_wrappers)
        self._query_chunk_size = query_chunk_size
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._residuals: list[Float[Tensor, "batch sequence_length hidden"] | None] = [
            None
        ] * len(self._decoder_layers)
        self._attention_outputs: list[
            Float[Tensor, "batch sequence_length hidden"] | None
        ] = [None] * len(self._decoder_layers)
        self._transport_scores: list[
            Float[Tensor, "batch sequence_length sequence_length"] | None
        ] = [None] * len(self._decoder_layers)

    @classmethod
    def from_model(cls, model: nn.Module, *, query_chunk_size: int) -> Self:
        """
        Create a transport capture context resolved from a wrapped RoPE model.

        Args:
            model: Wrapped RoPE causal language model instance.
            query_chunk_size: Number of query rows processed per chunk during transport computation.

        Returns:
            Configured `TransportActivationCapture` instance.

        """
        decoder_layers, attention_wrappers = source_attention_wrappers(model)
        return cls(
            decoder_layers=decoder_layers,
            attention_wrappers=attention_wrappers,
            query_chunk_size=query_chunk_size,
        )

    @property
    def num_layers(self) -> int:
        """Return the number of hooked decoder layers."""
        return len(self._decoder_layers)

    def clear(self) -> None:
        """Release all captured tensors for the current batch."""
        self._residuals = [None] * self.num_layers
        self._attention_outputs = [None] * self.num_layers
        self._transport_scores = [None] * self.num_layers

    def _make_residual_hook(
        self,
        index: int,
    ) -> Callable[[nn.Module, tuple[object, ...]], None]:
        def capture_residual(_module: nn.Module, args: tuple[object, ...]) -> None:
            residual = args[0]
            if not isinstance(residual, Tensor):
                raise TypeError(
                    f"Layer {index} decoder input must be a Tensor, got {type(residual).__name__}."
                )
            self._residuals[index] = residual.detach()

        return capture_residual

    def _make_transport_hook(
        self,
        index: int,
        *,
        layer_wrapper: RopeAttentionWrapper,
    ) -> Callable[[nn.Module, tuple[object, ...], HookOutput], None]:
        def capture_transport(
            _module: nn.Module,
            _args: tuple[object, ...],
            output: HookOutput,
        ) -> None:
            attention_output: Float[Tensor, "batch sequence_length hidden"] = (
                extract_attention_tensor(
                    output,
                )
            )
            residual = self._residuals[index]
            if residual is None:
                raise RuntimeError(f"Layer {index} residual was not captured.")
            try:
                self._residuals[index] = residual.to(
                    device=attention_output.device,
                    dtype=torch.float32,
                ).detach()
                self._attention_outputs[index] = attention_output.detach()
                attention_raw: Float[Tensor, "batch sequence_length sequence_length"]
                (attention_raw,) = layer_wrapper.value_source_removal_scores(
                    [(None, attention_output.float())],
                    query_chunk_size=self._query_chunk_size,
                )
                self._transport_scores[index] = row_normalize_with_identity(
                    attention_raw
                ).detach()
            finally:
                layer_wrapper.clear_source_projection_state()

        return capture_transport

    def open(self) -> Self:
        """
        Enable wrapper source-projection capture and register layer hooks.

        Returns:
            This `TransportActivationCapture` instance.

        """
        if self._handles:
            raise RuntimeError(
                "TransportActivationCapture hooks are already registered."
            )
        self.clear()
        for layer_idx, (layer, wrapper) in enumerate(
            zip(self._decoder_layers, self._attention_wrappers, strict=True),
        ):
            wrapper.capture_source_projection_state = True
            self._handles.append(
                layer.register_forward_pre_hook(self._make_residual_hook(layer_idx)),
            )
            self._handles.append(
                wrapper.register_forward_hook(
                    self._make_transport_hook(layer_idx, layer_wrapper=wrapper),
                ),
            )
        return self

    def close(self) -> None:
        """Remove hooks, disable wrapper projection capture, and release all transient tensors."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for wrapper in self._attention_wrappers:
            wrapper.capture_source_projection_state = False
            wrapper.clear_source_projection_state()
        self.clear()

    def layer_pairs(
        self,
    ) -> list[
        tuple[
            Float[Tensor, "batch sequence_length hidden"],
            Float[Tensor, "batch sequence_length hidden"],
        ]
    ]:
        """
        Return validated `(residual, attention_output)` pairs in layer order.

        Returns:
            List of `(residual, attention_output)` tensor pairs for each hooked layer.

        """
        pairs: list[
            tuple[
                Float[Tensor, "batch sequence_length hidden"],
                Float[Tensor, "batch sequence_length hidden"],
            ]
        ] = []
        for layer_idx, (residual, attention_output) in enumerate(
            zip(self._residuals, self._attention_outputs, strict=True),
        ):
            if residual is None or attention_output is None:
                raise RuntimeError(
                    f"Layer {layer_idx} activation pair was not captured."
                )
            pairs.append((residual, attention_output))
        return pairs

    def branch_inner_products(self) -> Float[Tensor, "batch layers 3"]:
        """
        Return per-sample, per-layer `[||r||^2, ||a||^2, <r, a>]` in CPU float64.

        Returns:
            CPU float64 tensor of shape `(batch, layers, 3)`.

        """
        return _compute_branch_inner_products(self.layer_pairs())

    def transport_kernels(
        self,
    ) -> Float[Tensor, "batch layers sequence_length sequence_length"]:
        """
        Return stacked row-normalized transport kernels across all layers.

        Returns:
            Float32 tensor of shape `(batch, layers, sequence_length, sequence_length)`.

        """
        score_values: list[Float[Tensor, "batch sequence_length sequence_length"]] = [
            value for value in self._transport_scores if value is not None
        ]
        if len(score_values) != self.num_layers:
            raise RuntimeError(
                "Projected attention kernels are missing for one or more layers."
            )
        target_device = score_values[0].device
        return torch.stack(
            [value.to(target_device) for value in score_values], dim=1
        ).float()

    def __enter__(self) -> Self:
        """
        Enable projection capture and register hooks for the duration of the context.

        Returns:
            This `TransportActivationCapture` instance.

        """
        return self.open()

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """
        Disable projection capture, remove hooks, and clear transient tensors.

        Args:
            _exc_type: Exception class raised inside the context, if any.
            _exc_value: Exception instance raised inside the context, if any.
            _traceback: Traceback associated with the raised exception, if any.

        """
        self.close()


class AttentionScaleHook:
    """Scale each hooked attention module's pre-residual output tensor differentiably by `beta`."""

    def __init__(
        self,
        *,
        attention_modules: Sequence[nn.Module],
        beta: float,
    ) -> None:
        """
        Store attention submodules and scale factor for hook registration.

        Args:
            attention_modules: Non-empty sequence of pre-residual attention modules to scale.
            beta: Multiplicative scale factor applied to attention branch outputs.

        """
        if not attention_modules:
            raise ValueError("attention_modules must be non-empty.")
        self._attention_modules = list(attention_modules)
        self.beta = beta
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    @classmethod
    def from_model(cls, model: nn.Module, *, beta: float) -> Self:
        """
        Create a scaling hook context resolved from a supported causal LM.

        Args:
            model: Supported causal language model instance.
            beta: Multiplicative scale factor applied to attention branch outputs.

        Returns:
            Configured `AttentionScaleHook` instance.

        """
        return cls(attention_modules=attention_branch_modules(model), beta=beta)

    def _scale_output(
        self,
        _module: nn.Module,
        _input_data: tuple[object, ...],
        output: HookOutput,
    ) -> HookOutput:
        if isinstance(output, tuple):
            return (self.beta * output[0], *output[1:])
        return self.beta * output

    def open(self) -> Self:
        """
        Register scaling forward hooks on every target attention module.

        Returns:
            This `AttentionScaleHook` instance.

        """
        if self._handles:
            raise RuntimeError("AttentionScaleHook hooks are already registered.")
        for attention_module in self._attention_modules:
            self._handles.append(
                attention_module.register_forward_hook(self._scale_output)
            )
        return self

    def close(self) -> None:
        """Remove all registered scaling hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> Self:
        """
        Register scaling hooks for the duration of the context.

        Returns:
            This `AttentionScaleHook` instance.

        """
        return self.open()

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """
        Remove scaling hooks when exiting the context.

        Args:
            _exc_type: Exception class raised inside the context, if any.
            _exc_value: Exception instance raised inside the context, if any.
            _traceback: Traceback associated with the raised exception, if any.

        """
        self.close()
