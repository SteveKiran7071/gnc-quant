"""Strictly causal feature engineering built on Kalman state estimates and OHLCV bars."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from gnc_quant.data.schema import AssetClass, infer_asset_class, timeframe_to_seconds
from gnc_quant.estimation.kalman import KalmanConfig, KalmanStateEstimator

ML_FEATURE_COLUMNS: tuple[str, ...] = (
    "kf_velocity",
    "kf_acceleration",
    "kf_innovation_z",
    "kf_nis",
    "kf_trend_snr",
    "kf_price_z",
    "kf_annual_vol",
    "kf_gain_level",
    "vol_regime_z",
    "log_ret_1",
    "log_ret_5",
    "log_ret_20",
    "realized_vol",
    "parkinson_vol",
    "volume_z",
    "hl_spread",
    "oc_return",
)


class FeatureConfig(BaseModel):
    """Rolling lookback windows for strictly causal market and Kalman features."""

    vol_window: int = Field(default=24, ge=5)
    vol_regime_window: int = Field(default=72, ge=10)
    volume_window: int = Field(default=24, ge=5)
    min_periods: int = Field(default=5, ge=2)


def estimate_bars_per_year(asset_class: AssetClass, timeframe: str = "1Hour") -> float:
    """Return nominal annualization factor (bars/year) for equity vs. 24/7 crypto."""
    bar_sec = timeframe_to_seconds(timeframe)
    if asset_class == "crypto":
        trading_seconds_per_year = 365.0 * 24.0 * 3600.0
    else:
        # US equities: ~252 trading days * 6.5 regular session hours (23,400 sec/day)
        if bar_sec >= 86400.0:
            return 252.0 / (bar_sec / 86400.0)
        trading_seconds_per_year = 252.0 * 6.5 * 3600.0
    return trading_seconds_per_year / bar_sec


def build_causal_features(
    bars_df: pd.DataFrame,
    kalman_config: KalmanConfig | None = None,
    feature_config: FeatureConfig | None = None,
    timeframe: str = "1Hour",
) -> pd.DataFrame:
    """Compute Kalman state estimates and causal ML features from canonical OHLCV bars.

    Every feature at row ``t`` depends exclusively on observations at indices ``<= t``.
    No centered rolling windows, global scalers, or future shifts are used.
    """
    if bars_df.empty:
        return pd.DataFrame(columns=["timestamp", *ML_FEATURE_COLUMNS])

    fcfg = feature_config or FeatureConfig()
    kcfg = kalman_config or KalmanConfig()

    asset_class: AssetClass
    if "asset_class" in bars_df.columns and not bars_df["asset_class"].empty:
        raw_ac = str(bars_df["asset_class"].iloc[0])
        asset_class = "crypto" if raw_ac == "crypto" else "equity"
    elif "symbol" in bars_df.columns and not bars_df["symbol"].empty:
        asset_class = infer_asset_class(str(bars_df["symbol"].iloc[0]))
    else:
        asset_class = "equity"

    bars_per_year = estimate_bars_per_year(asset_class=asset_class, timeframe=timeframe)
    ann_scale = float(np.sqrt(bars_per_year))
    nominal_bar_sec = timeframe_to_seconds(timeframe)

    estimator = KalmanStateEstimator(kcfg)
    kf_df = estimator.filter_dataframe(
        bars_df,
        price_col="close",
        nominal_bar_seconds=nominal_bar_sec,
    )

    out = pd.DataFrame(index=bars_df.index)
    for col in ("timestamp", "symbol", "asset_class", "open", "high", "low", "close", "volume"):
        if col in bars_df.columns:
            out[col] = bars_df[col]

    for col in kf_df.columns:
        if col != "timestamp":
            out[col] = kf_df[col]

    eps = 1e-12
    log_close = out["log_close"]

    # Kalman-derived dimensionless signals
    out["kf_innovation_z"] = out["kf_innovation"] / (out["kf_innovation_std"] + eps)
    out["kf_trend_snr"] = out["kf_velocity"] / (out["kf_std_velocity"] + eps)
    out["kf_price_z"] = (log_close - out["kf_level"]) / (out["kf_innovation_std"] + eps)
    out["kf_annual_vol"] = out["kf_innovation_std"] * ann_scale

    # Strictly causal volatility regime z-score
    vol_mean = (
        out["kf_annual_vol"]
        .rolling(window=fcfg.vol_regime_window, min_periods=fcfg.min_periods)
        .mean()
    )
    vol_std = (
        out["kf_annual_vol"]
        .rolling(window=fcfg.vol_regime_window, min_periods=fcfg.min_periods)
        .std(ddof=0)
    )
    out["vol_regime_z"] = ((out["kf_annual_vol"] - vol_mean) / (vol_std + eps)).fillna(0.0)

    # Backward-only log returns
    out["log_ret_1"] = log_close.diff(1).fillna(0.0)
    out["log_ret_5"] = log_close.diff(5).fillna(0.0)
    out["log_ret_20"] = log_close.diff(20).fillna(0.0)

    # Realized close-to-close volatility (annualized)
    realized_std = (
        out["log_ret_1"].rolling(window=fcfg.vol_window, min_periods=fcfg.min_periods).std(ddof=0)
    )
    out["realized_vol"] = (realized_std * ann_scale).fillna(out["kf_annual_vol"])

    # Parkinson high-low range volatility (annualized)
    log_hl_sq = np.square(np.log(bars_df["high"].to_numpy() / bars_df["low"].to_numpy()))
    pk_mean = (
        pd.Series(log_hl_sq, index=bars_df.index)
        .rolling(window=fcfg.vol_window, min_periods=fcfg.min_periods)
        .mean()
    )
    out["parkinson_vol"] = (np.sqrt(pk_mean / (4.0 * np.log(2.0))) * ann_scale).fillna(
        out["kf_annual_vol"]
    )

    # Causal volume z-score & intrabar microstructure ratios
    log_vol = np.log1p(bars_df["volume"].astype("float64"))
    vol_mu = log_vol.rolling(window=fcfg.volume_window, min_periods=fcfg.min_periods).mean()
    vol_sd = log_vol.rolling(window=fcfg.volume_window, min_periods=fcfg.min_periods).std(ddof=0)
    out["volume_z"] = ((log_vol - vol_mu) / (vol_sd + eps)).fillna(0.0)

    out["hl_spread"] = (bars_df["high"] - bars_df["low"]) / (bars_df["close"] + eps)
    out["oc_return"] = np.log(bars_df["close"] / (bars_df["open"] + eps))

    return out
