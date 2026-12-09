"""Abstract strategy interface and strictly causal training target builder."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


def compute_training_targets(
    train_df: pd.DataFrame,
    horizon: int = 1,
    clip_z: float = 5.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute volatility-normalized forward log-return targets strictly inside ``train_df``.

    Drops the final ``horizon`` rows so targets never reference any bar beyond ``train_df``.
    """
    if horizon < 1:
        raise ValueError(f"Target horizon must be >= 1, got {horizon}.")
    if len(train_df) <= horizon:
        raise ValueError(
            f"Training fold length ({len(train_df)}) must exceed target horizon ({horizon})."
        )

    log_close = np.log(train_df["close"].to_numpy(dtype=np.float64))
    fwd_ret = log_close[horizon:] - log_close[:-horizon]

    if "kf_innovation_std" in train_df.columns:
        scale = train_df["kf_innovation_std"].iloc[:-horizon].to_numpy(dtype=np.float64)
        scale = np.maximum(scale * np.sqrt(float(horizon)), 1e-4)
    else:
        scale = np.full_like(fwd_ret, 1e-2)

    norm_targets = np.clip(fwd_ret / scale, -clip_z, clip_z)
    valid_features = train_df.iloc[:-horizon].copy()
    return valid_features, norm_targets.astype(np.float64)


class BaseStrategy(ABC):
    """Common Guidance interface for all 4 benchmark strategies."""

    name: str = "base"
    warmup_bars: int = 0

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, target_horizon: int = 1) -> None:
        """Fit any model parameters strictly on historical ``train_df``."""

    @abstractmethod
    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Return bounded conviction signals in ``[-1.0, 1.0]`` for each row in ``test_df``.

        ``context_df`` may optionally supply strictly past bars immediately preceding
        ``test_df`` (for sequence window warmup). Implementations must remain causal.
        """

    def feature_importances(self) -> dict[str, float] | None:
        """Return normalized feature importances when supported by the model."""
        return None
