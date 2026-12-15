"""Closed-loop MLOps: versioned model registry and Champion vs. Challenger promotion gates."""

from gnc_quant.mlops.registry import (
    ModelRegistry,
    ModelScorecard,
    PromotionGateConfig,
    RegistryState,
    evaluate_promotion_gate,
)

__all__ = [
    "ModelRegistry",
    "ModelScorecard",
    "PromotionGateConfig",
    "RegistryState",
    "evaluate_promotion_gate",
]
