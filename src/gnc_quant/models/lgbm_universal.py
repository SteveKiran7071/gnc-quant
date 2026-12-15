"""Universal pooled native LightGBM predictor (zero scikit-learn dependency).

Trains one scale-invariant 27-feature gradient-boosted tree model across the
entire screened stock + crypto universe and saves a compact ~500 KB booster
artifact (.lgbm.txt + .meta.json) for millisecond CPU inference inside k3s.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from gnc_quant.estimation.cross_asset import ALL_ML_FEATURE_COLUMNS
from gnc_quant.models.base import compute_training_targets


class UniversalLGBMConfig(BaseModel):
    """Hyperparameters for the universal pooled LightGBM model."""

    feature_columns: tuple[str, ...] = ALL_ML_FEATURE_COLUMNS
    n_estimators: int = Field(default=350, ge=20)
    learning_rate: float = Field(default=0.03, gt=0.0, le=0.3)
    num_leaves: int = Field(default=31, ge=4, le=127)
    max_depth: int = Field(default=5, ge=2, le=12)
    min_child_samples: int = Field(default=100, ge=10)
    subsample: float = Field(default=0.8, gt=0.1, le=1.0)
    colsample_bytree: float = Field(default=0.8, gt=0.1, le=1.0)
    reg_alpha: float = Field(default=1.0, ge=0.0)
    reg_lambda: float = Field(default=5.0, ge=0.0)
    val_fraction: float = Field(default=0.15, gt=0.05, lt=0.4)
    early_stopping_rounds: int = Field(default=30, ge=5)
    target_horizon: int = Field(default=1, ge=1)
    max_rows_per_symbol: int = Field(default=6000, ge=200)
    signal_gain: float = Field(default=1.25, gt=0.0)
    seed: int = 42


class UniversalLGBMMetadata(BaseModel):
    """Serialization metadata saved alongside a native LightGBM booster file."""

    feature_columns: tuple[str, ...]
    pred_scale: float = Field(gt=0.0)
    signal_gain: float = Field(gt=0.0)
    best_iteration: int = Field(ge=1)


def train_universal_lgbm_model(
    fused_features_by_symbol: dict[str, pd.DataFrame],
    output_model_path: str | Path,
    config: UniversalLGBMConfig | None = None,
) -> dict[str, object]:
    """Train a universal pooled LightGBM booster across all symbols and save to disk."""
    cfg = config or UniversalLGBMConfig()
    cols = list(cfg.feature_columns)
    horizon = cfg.target_horizon

    x_tr_list: list[np.ndarray] = []
    y_tr_list: list[np.ndarray] = []
    x_val_list: list[np.ndarray] = []
    y_val_list: list[np.ndarray] = []

    for _sym, df in sorted(fused_features_by_symbol.items()):
        if len(df) < horizon + 80:
            continue
        feat_df, y_all = compute_training_targets(df, horizon=horizon)
        raw_x = feat_df.loc[:, cols].to_numpy(dtype=np.float32)
        if len(raw_x) > cfg.max_rows_per_symbol:
            raw_x = raw_x[-cfg.max_rows_per_symbol :]
            y_all = y_all[-cfg.max_rows_per_symbol :]

        n = len(raw_x)
        val_n = max(30, int(n * cfg.val_fraction))
        tr_end = n - val_n - horizon
        if tr_end < 40:
            continue

        x_tr_list.append(raw_x[:tr_end])
        y_tr_list.append(y_all[:tr_end])
        x_val_list.append(raw_x[n - val_n :])
        y_val_list.append(y_all[n - val_n :])

    if not x_tr_list:
        raise ValueError("No symbols had sufficient bars to train universal LightGBM.")

    x_tr = np.concatenate(x_tr_list, axis=0)
    y_tr = np.concatenate(y_tr_list, axis=0)
    x_val = np.concatenate(x_val_list, axis=0)
    y_val = np.concatenate(y_val_list, axis=0)

    t0 = time.perf_counter()
    params: dict[str, object] = {
        "objective": "huber",
        "metric": "huber",
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "max_depth": cfg.max_depth,
        "min_child_samples": cfg.min_child_samples,
        "bagging_fraction": cfg.subsample,
        "bagging_freq": 1,
        "feature_fraction": cfg.colsample_bytree,
        "lambda_l1": cfg.reg_alpha,
        "lambda_l2": cfg.reg_lambda,
        "seed": cfg.seed,
        "num_threads": 4,
        "verbosity": -1,
    }
    dtrain = lgb.Dataset(x_tr, label=y_tr, feature_name=cols, free_raw_data=False)
    dval = lgb.Dataset(x_val, label=y_val, feature_name=cols, reference=dtrain, free_raw_data=False)

    booster = lgb.train(
        params=params,
        train_set=dtrain,
        num_boost_round=cfg.n_estimators,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=cfg.early_stopping_rounds, verbose=False)],
    )
    best_iter = max(1, int(booster.best_iteration))
    val_preds = np.asarray(booster.predict(x_val, num_iteration=best_iter), dtype=np.float64)
    pred_scale = max(float(np.std(val_preds)), 0.05)
    val_ic = float(np.corrcoef(val_preds, y_val)[0, 1]) if np.std(val_preds) > 1e-9 else 0.0

    target_path = Path(output_model_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = target_path.with_suffix(".meta.json")

    booster.save_model(str(target_path), num_iteration=best_iter)
    meta = UniversalLGBMMetadata(
        feature_columns=cfg.feature_columns,
        pred_scale=pred_scale,
        signal_gain=cfg.signal_gain,
        best_iteration=best_iter,
    )
    meta_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    return {
        "model_path": str(target_path),
        "n_symbols": len(x_tr_list),
        "train_rows": int(len(x_tr)),
        "val_rows": int(len(x_val)),
        "best_iteration": best_iter,
        "val_ic": round(val_ic, 4),
        "pred_scale": round(pred_scale, 5),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


class UniversalLGBMPredictor:
    """CPU-only native LightGBM booster predictor compatible with ``SignalPredictor``."""

    def __init__(self, model_path: str | Path, metadata_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = (
            Path(metadata_path)
            if metadata_path is not None
            else self.model_path.with_suffix(".meta.json")
        )
        if not self.model_path.exists():
            raise FileNotFoundError(f"Universal LightGBM model not found: {self.model_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Universal LightGBM metadata not found: {self.metadata_path}")

        self.metadata = UniversalLGBMMetadata.model_validate(
            json.loads(self.metadata_path.read_text(encoding="utf-8"))
        )
        self._booster = lgb.Booster(model_file=str(self.model_path))

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if test_df.empty:
            return np.empty(0, dtype=np.float64)
        cols = list(self.metadata.feature_columns)
        x_test = test_df.loc[:, cols].to_numpy(dtype=np.float64)
        raw_preds = np.asarray(
            self._booster.predict(x_test, num_iteration=self.metadata.best_iteration),
            dtype=np.float64,
        )
        signals = np.tanh(self.metadata.signal_gain * raw_preds / self.metadata.pred_scale)
        return np.clip(np.nan_to_num(signals, nan=0.0), -1.0, 1.0).astype(np.float64)
