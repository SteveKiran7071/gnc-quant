"""Navigation layer: Kalman state estimation, causal features, cross-asset fusion, and plots."""

from gnc_quant.estimation.cross_asset import (
    ALL_ML_FEATURE_COLUMNS,
    CROSS_ASSET_FEATURE_COLUMNS,
    CrossAssetConfig,
    build_cross_asset_features,
    build_multi_asset_features,
)
from gnc_quant.estimation.features import (
    ML_FEATURE_COLUMNS,
    FeatureConfig,
    build_causal_features,
    estimate_bars_per_year,
)
from gnc_quant.estimation.kalman import (
    KALMAN_OUTPUT_COLUMNS,
    KalmanConfig,
    KalmanStateEstimator,
    KalmanStateSnapshot,
)
from gnc_quant.estimation.plots import plot_kalman_diagnostics

__all__ = [
    "ALL_ML_FEATURE_COLUMNS",
    "CROSS_ASSET_FEATURE_COLUMNS",
    "CrossAssetConfig",
    "FeatureConfig",
    "KALMAN_OUTPUT_COLUMNS",
    "KalmanConfig",
    "KalmanStateEstimator",
    "KalmanStateSnapshot",
    "ML_FEATURE_COLUMNS",
    "build_causal_features",
    "build_cross_asset_features",
    "build_multi_asset_features",
    "estimate_bars_per_year",
    "plot_kalman_diagnostics",
]
