"""Local beta scaling intervention on the pre-residual attention branch across architectures."""

from types import TracebackType
from typing import Self

import structlog
from transformers import PreTrainedModel, PreTrainedTokenizer

from src.models.architecture import load_causal_lm
from src.util.configs import EvalConfig
from src.util.hooks import AttentionScaleHook

logger = structlog.get_logger()


def load_causal_model(eval_config: EvalConfig) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a causal LM for beta intervention and validate architecture support."""
    return load_causal_lm(eval_config, validate_architecture=True)


class BetaScale:
    """Scale each supported model's pre-residual attention branch output by `beta`."""

    def __init__(self, model: PreTrainedModel, beta: float) -> None:
        """
        Prepare a beta-scaling intervention for `model`.

        Args:
            model: Causal LM whose pre-residual attention submodules will be hooked.
            beta: Scale factor applied to each attention module's output tensor.

        """
        self.model = model
        self.beta = beta
        self._hook = AttentionScaleHook.from_model(model, beta=beta)

    def __enter__(self) -> Self:
        """Register the beta-scaling forward hook on every target attention module."""
        self._hook.open()
        logger.info("BetaScale entered", beta=self.beta)
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """Remove every hook registered by `__enter__`."""
        self._hook.close()
