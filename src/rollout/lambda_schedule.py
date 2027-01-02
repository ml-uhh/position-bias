"""Lambda schedule configurations and builders for rollout analysis."""

from typing import Annotated, Literal

from jaxtyping import Float
import numpy as np
import pydantic


class BaseLambdaScheduleConfig(pydantic.BaseModel):
    """Base configuration for residual-aware mixing schedules."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class ConstantLambdaScheduleConfig(BaseLambdaScheduleConfig):
    """Constant layer mixing schedule configuration."""

    schedule_type: Literal["constant"] = pydantic.Field(
        default="constant",
        description="Discriminator selecting a constant mixing coefficient across layers.",
    )
    lambda_const: float = pydantic.Field(
        ge=0.0,
        le=1.0,
        description="Constant mixing coefficient applied at every layer.",
    )


class PowerDecayLambdaScheduleConfig(BaseLambdaScheduleConfig):
    """Power-law decaying mixing schedule configuration."""

    schedule_type: Literal["power_decay"] = pydantic.Field(
        default="power_decay",
        description="Discriminator selecting a power-law decaying mixing schedule.",
    )
    lambda_0: pydantic.PositiveFloat = pydantic.Field(
        description="Initial mixing coefficient at layer index 0.",
    )
    beta: pydantic.PositiveFloat = pydantic.Field(
        description="Positive decay exponent applied to layer index plus one.",
    )


class CustomLambdaScheduleConfig(BaseLambdaScheduleConfig):
    """Explicit per-layer mixing schedule configuration."""

    schedule_type: Literal["custom"] = pydantic.Field(
        default="custom",
        description="Discriminator selecting an explicit per-layer mixing schedule.",
    )
    lambdas_custom: list[float] = pydantic.Field(
        description="Explicit mixing coefficients of length num_layers.",
    )


LambdaScheduleConfig = Annotated[
    ConstantLambdaScheduleConfig
    | PowerDecayLambdaScheduleConfig
    | CustomLambdaScheduleConfig,
    pydantic.Field(discriminator="schedule_type"),
]


def make_lambda_schedule(
    config: LambdaScheduleConfig,
    *,
    num_layers: int,
) -> Float[np.ndarray, " num_layers"]:
    """
    Build a layerwise mixing schedule clipped to `[0, 1]`.

    Args:
        config: Mixing schedule configuration specifying constant, power-decay, or custom values.
        num_layers: Total number of transformer layers.

    Returns:
        Float64 array of mixing coefficients with length `num_layers`.

    """
    match config:
        case ConstantLambdaScheduleConfig():
            lambdas: Float[np.ndarray, " num_layers"] = np.full(
                num_layers,
                config.lambda_const,
                dtype=np.float64,
            )
        case PowerDecayLambdaScheduleConfig():
            layer_indices: Float[np.ndarray, " num_layers"] = np.arange(
                num_layers, dtype=np.float64
            )
            lambdas = config.lambda_0 / (layer_indices + 1.0) ** config.beta
        case CustomLambdaScheduleConfig():
            if len(config.lambdas_custom) != num_layers:
                raise ValueError(
                    f"lambdas_custom must have length num_layers ({num_layers}), got {len(config.lambdas_custom)}",
                )
            lambdas = np.asarray(config.lambdas_custom, dtype=np.float64)
    return np.asarray(np.clip(lambdas, 0.0, 1.0), dtype=np.float64)
