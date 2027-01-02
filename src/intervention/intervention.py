"""Local beta scaling intervention on the pre-residual attention branch across architectures."""

from types import TracebackType
from typing import Self

from transformers import PreTrainedModel

from src.util.hooks import AttentionScaleHook
from src.util.logging import LoggerWrapper


class BetaScale:
    """Scale each supported model's pre-residual attention branch output by `beta`."""

    def __init__(self, *, model: PreTrainedModel, beta: float) -> None:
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
        """
        Register the beta-scaling forward hook on every target attention module.

        Returns:
            This context manager instance.

        """
        self._hook.open()
        LoggerWrapper.debug("BetaScale entered", beta=self.beta)
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """
        Remove every hook registered by `__enter__`.

        Args:
            _exc_type: Exception class raised inside the context, if any.
            _exc_value: Exception instance raised inside the context, if any.
            _traceback: Traceback associated with the raised exception, if any.

        """
        self._hook.close()
