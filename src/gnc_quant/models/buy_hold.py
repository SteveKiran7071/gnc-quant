"""Strategy 1: Passive Buy & Hold benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gnc_quant.models.base import BaseStrategy


class BuyHoldStrategy(BaseStrategy):
    """Constant +1.0 conviction baseline routed through the shared backtester & controller."""

    name = "Buy & Hold"

    def fit(self, train_df: pd.DataFrame, target_horizon: int = 1) -> None:
        return None

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        return np.ones(len(test_df), dtype=np.float64)
