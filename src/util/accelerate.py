"""Shared Accelerate hook helpers."""

from collections.abc import Generator
from contextlib import contextmanager

from accelerate.hooks import ModelHook
from torch import nn


@contextmanager
def materialize_offloaded_module(module: nn.Module) -> Generator[None]:
    """
    Temporarily materialize direct `meta` parameters managed by an Accelerate `ModelHook`.

    Args:
        module: Target PyTorch module whose direct parameters are accessed outside `forward`.

    Yields:
        Control once direct parameters are materialized on the execution device.

    """
    hook = module.__dict__.get("_hf_hook")
    has_meta_params = any(
        parameter.device.type == "meta"
        for parameter in module.parameters(recurse=False)
    )
    if not has_meta_params or not isinstance(hook, ModelHook):
        yield
        return
    hook.pre_forward(module)
    try:
        yield
    finally:
        hook.post_forward(module, None)
