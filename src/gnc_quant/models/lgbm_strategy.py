"""Strategy 3: LightGBM tabular ML trained on Kalman state & rolling market features.

Uses native ``lightgbm.train`` / ``lightgbm.Dataset`` directly so the slim k3s
runtime container does not need ``scikit-learn``.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from gnc_quant.estimation.cross_asset import ALL_ML_FEATURE_COLUMNS, CROSS_ASSET_FEATURE_COLUMNS
from gnc_quant.estimation.features import ML_FEATURE_COLUMNS
from gnc_quant.models.base import BaseStrategy, compute_training_targets


class LightGBMConfig(BaseModel):
    """Regularized LightGBM hyperparameters for walk-forward return forecasting."""

    feature_columns: tuple[str, ...] | None = None
    n_estimators: int = Field(default=250, ge=10)
    learning_rate: float = Field(default=0.03, gt=0.0, le=0.5)
    num_leaves: int = Field(default=15, ge=4, le=63)
    max_depth: int = Field(default=4, ge=2, le=10)
    min_child_samples: int = Field(default=20, ge=5)
    subsample: float = Field(default=0.8, gt=0.1, le=1.0)
    colsample_bytree: float = Field(default=0.8, gt=0.1, le=1.0)
    reg_alpha: float = Field(default=0.5, ge=0.0)
    reg_lambda: float = Field(default=2.0, ge=0.0)
    val_fraction: float = Field(default=0.15, ge=0.0, lt=0.4)
    early_stopping_rounds: int = Field(default=25, ge=5)
    signal_gain: float = Field(default=1.25, gt=0.0)
    random_state: int = 42


class LightGBMStrategy(BaseStrategy):
    """Gradient-boosted tree strategy with chronological internal early stopping."""

    name = "LightGBM"

    def __init__(self, config: LightGBMConfig | None = None) -> None:
        self.config = config or LightGBMConfig()
        self._booster: lgb.Booster | None = None
        self._active_features: tuple[str, ...] = ML_FEATURE_COLUMNS
        self._pred_scale: float = 1.0
        self._importances: dict[str, float] | None = None

    def _resolve_features(self, df: pd.DataFrame) -> tuple[str, ...]:
        if self.config.feature_columns is not None:
            return self.config.feature_columns
        if all(col in df.columns for col in CROSS_ASSET_FEATURE_COLUMNS):
            return ALL_ML_FEATURE_COLUMNS
        return ML_FEATURE_COLUMNS

    def fit(self, train_df: pd.DataFrame, target_horizon: int = 1) -> None:
        feat_df, y = compute_training_targets(train_df, horizon=target_horizon)
        self._active_features = self._resolve_features(feat_df)
        cols = list(self._active_features)
        x_all = feat_df.loc[:, cols].to_numpy(dtype=np.float64)

        params: dict[str, object] = {
            "objective": "huber",
            "metric": "huber",
            "learning_rate": self.config.learning_rate,
            "num_leaves": self.config.num_leaves,
            "max_depth": self.config.max_depth,
            "min_child_samples": self.config.min_child_samples,
            "bagging_fraction": self.config.subsample,
            "bagging_freq": 1,
            "feature_fraction": self.config.colsample_bytree,
            "lambda_l1": self.config.reg_alpha,
            "lambda_l2": self.config.reg_lambda,
            "seed": self.config.random_state,
            "num_threads": 1,
            "verbosity": -1,
        }

        n = len(x_all)
        val_size = int(n * self.config.val_fraction)
        use_val = val_size >= 20 and (n - val_size - target_horizon) >= 40

        if use_val:
            split_idx = n - val_size
            train_end = split_idx - target_horizon
            x_tr, y_tr = x_all[:train_end], y[:train_end]
            x_val, y_val = x_all[split_idx:], y[split_idx:]
            dtrain = lgb.Dataset(x_tr, label=y_tr, feature_name=cols, free_raw_data=False)
            dval = lgb.Dataset(
                x_val,
                label=y_val,
                feature_name=cols,
                reference=dtrain,
                free_raw_data=False,
            )
            booster = lgb.train(
                params=params,
                train_set=dtrain,
                num_boost_round=self.config.n_estimators,
                valid_sets=[dval],
                callbacks=[
                    lgb.early_stopping(
                        stopping_rounds=self.config.early_stopping_rounds,
                        verbose=False,
                    )
                ],
            )
            cal_preds = np.asarray(
                booster.predict(x_val, num_iteration=booster.best_iteration),
                dtype=np.float64,
            )
        else:
            dtrain = lgb.Dataset(x_all, label=y, feature_name=cols, free_raw_data=False)
            booster = lgb.train(
                params=params,
                train_set=dtrain,
                num_boost_round=self.config.n_estimators,
            )
            cal_preds = np.asarray(booster.predict(x_all), dtype=np.float64)

        self._booster = booster
        scale = float(np.std(cal_preds))
        self._pred_scale = max(scale, 0.1)

        raw_imp = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
        total_imp = float(np.sum(raw_imp))
        if total_imp > 0.0:
            self._importances = {
                col: float(val / total_imp) for col, val in zip(cols, raw_imp, strict=True)
            }
        else:
            self._importances = {col: 0.0 for col in cols}

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if test_df.empty:
            return np.empty(0, dtype=np.float64)
        if self._booster is None:
            raise RuntimeError("LightGBMStrategy must be fitted before calling predict_signals().")

        cols = list(self._active_features)
        x_test = test_df.loc[:, cols].to_numpy(dtype=np.float64)
        best_iter = self._booster.best_iteration if self._booster.best_iteration > 0 else None
        raw_preds = np.asarray(
            self._booster.predict(x_test, num_iteration=best_iter),
            dtype=np.float64,
        )
        signals = np.tanh(self.config.signal_gain * raw_preds / self._pred_scale)
        return np.clip(np.nan_to_num(signals, nan=0.0), -1.0, 1.0).astype(np.float64)

    def feature_importances(self) -> dict[str, float] | None:
        return None if self._importances is None else dict(self._importances)
