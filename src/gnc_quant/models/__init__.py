"""Guidance layer: benchmark strategies, ONNX runtime, and Adaptive Ensemble meta-controller."""

from gnc_quant.models.base import BaseStrategy, compute_training_targets
from gnc_quant.models.buy_hold import BuyHoldStrategy
from gnc_quant.models.ensemble import AdaptiveEnsembleConfig, AdaptiveEnsemblePredictor
from gnc_quant.models.kalman_control import KalmanControlConfig, KalmanProportionalStrategy
from gnc_quant.models.lgbm_strategy import LightGBMConfig, LightGBMStrategy
from gnc_quant.models.lgbm_universal import (
    UniversalLGBMConfig,
    UniversalLGBMMetadata,
    UniversalLGBMPredictor,
    train_universal_lgbm_model,
)
from gnc_quant.models.onnx_runtime import (
    MultiSymbolOnnxPredictor,
    OnnxModelMetadata,
    OnnxSequencePredictor,
    build_causal_windows,
)

__all__ = [
    "AdaptiveEnsembleConfig",
    "AdaptiveEnsemblePredictor",
    "BaseStrategy",
    "BuyHoldStrategy",
    "KalmanControlConfig",
    "KalmanProportionalStrategy",
    "LightGBMConfig",
    "LightGBMStrategy",
    "MultiSymbolOnnxPredictor",
    "OnnxModelMetadata",
    "OnnxSequencePredictor",
    "UniversalLGBMConfig",
    "UniversalLGBMMetadata",
    "UniversalLGBMPredictor",
    "build_causal_windows",
    "compute_training_targets",
    "train_universal_lgbm_model",
]

try:
    from gnc_quant.models.torch_sequence import (
        GNCSequenceNet as GNCSequenceNet,
    )
    from gnc_quant.models.torch_sequence import (
        PyTorchSequenceStrategy as PyTorchSequenceStrategy,
    )
    from gnc_quant.models.torch_sequence import (
        TorchSequenceConfig as TorchSequenceConfig,
    )

    __all__.extend(
        [
            "GNCSequenceNet",
            "PyTorchSequenceStrategy",
            "TorchSequenceConfig",
        ]
    )
except ImportError:
    # Slim production container intentionally excludes PyTorch; ONNX + LightGBM remain available.
    pass
