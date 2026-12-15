"""Strictly causal cross-asset multi-sensor fusion across US Equities and 24/7 Crypto.

Aligns asynchronous peer streams (regular-hours US equities + 24/7 crypto) using
backward-only ``pd.merge_asof(..., direction="backward")`` so every cross-asset
interdependence feature at timestamp ``t`` depends exclusively on peer bars with
``peer_timestamp <= t``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from gnc_quant.data.schema import infer_asset_class
from gnc_quant.estimation.features import (
    ML_FEATURE_COLUMNS,
    FeatureConfig,
    build_causal_features,
)
from gnc_quant.estimation.kalman import KalmanConfig

CROSS_ASSET_FEATURE_COLUMNS: tuple[str, ...] = (
    "xasset_equity_snr",
    "xasset_crypto_snr",
    "xasset_equity_vol_z",
    "xasset_crypto_vol_z",
    "xasset_peer_ret_1",
    "xasset_peer_ret_5",
    "xasset_corr_equity",
    "xasset_corr_crypto",
    "xasset_rel_strength_z",
    "xasset_lead_lag_spread",
    "xasset_bond_snr",
    "xasset_gold_snr",
    "xasset_usd_snr",
)

MACRO_ANCHOR_SYMBOL_MAP: dict[str, str] = {
    "TLT": "xasset_bond_snr",
    "GLD": "xasset_gold_snr",
    "UUP": "xasset_usd_snr",
}

ALL_ML_FEATURE_COLUMNS: tuple[str, ...] = (*ML_FEATURE_COLUMNS, *CROSS_ASSET_FEATURE_COLUMNS)


class CrossAssetConfig(BaseModel):
    """Rolling windows for causal cross-asset correlation and lead-lag sensors."""

    corr_window: int = Field(default=48, ge=10)
    spread_window: int = Field(default=72, ge=10)
    min_periods: int = Field(default=12, ge=5)


def _align_peer_causally(
    target_ts: pd.Series,
    peer_df: pd.DataFrame,
) -> pd.DataFrame:
    """Backward-only as-of alignment of one peer's causal features onto ``target_ts``.

    When the peer market is closed (e.g. US equities over the weekend relative to
    24/7 crypto), ``peer_ts`` does not advance, so incremental step return ``log_ret_1``
    is zeroed on stale rows while state sensors (Kalman SNR, vol regime) carry forward.
    """
    left = pd.DataFrame({"timestamp": pd.to_datetime(target_ts, utc=True)})
    right = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(peer_df["timestamp"], utc=True),
            "peer_ts": pd.to_datetime(peer_df["timestamp"], utc=True),
            "kf_trend_snr": peer_df["kf_trend_snr"].to_numpy(dtype=np.float64),
            "vol_regime_z": peer_df["vol_regime_z"].to_numpy(dtype=np.float64),
            "log_ret_1": peer_df["log_ret_1"].to_numpy(dtype=np.float64),
            "log_ret_5": peer_df["log_ret_5"].to_numpy(dtype=np.float64),
        }
    ).sort_values("timestamp", kind="mergesort")

    aligned = pd.merge_asof(
        left.sort_values("timestamp", kind="mergesort"),
        right,
        on="timestamp",
        direction="backward",
    )

    # Zero out stale 1-bar returns when peer timestamp did not advance (closed market)
    same_bar = aligned["peer_ts"].notna() & (aligned["peer_ts"] == aligned["peer_ts"].shift(1))
    aligned.loc[same_bar, "log_ret_1"] = 0.0
    return aligned


def _causal_rolling_corr(
    series_a: pd.Series,
    series_b: pd.Series,
    window: int,
    min_periods: int,
) -> pd.Series:
    """Strictly backward rolling Pearson correlation clipped safely to ``[-1, 1]``."""
    corr = series_a.rolling(window=window, min_periods=min_periods).corr(series_b)
    return corr.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 1.0)


def build_cross_asset_features(
    target_features: pd.DataFrame,
    peer_features_map: dict[str, pd.DataFrame],
    target_symbol: str | None = None,
    config: CrossAssetConfig | None = None,
) -> pd.DataFrame:
    """Augment ``target_features`` with strictly causal cross-asset interdependence sensors."""
    if target_features.empty:
        out = target_features.copy()
        for col in CROSS_ASSET_FEATURE_COLUMNS:
            out[col] = pd.Series(dtype="float64")
        return out

    cfg = config or CrossAssetConfig()
    out = target_features.copy()
    n = len(out)

    resolved_target = (
        target_symbol.strip().upper()
        if target_symbol is not None
        else (
            str(out["symbol"].iloc[0]).strip().upper()
            if "symbol" in out.columns and not out["symbol"].empty
            else ""
        )
    )

    eq_snrs: list[np.ndarray] = []
    cr_snrs: list[np.ndarray] = []
    eq_vols: list[np.ndarray] = []
    cr_vols: list[np.ndarray] = []
    eq_ret1: list[np.ndarray] = []
    cr_ret1: list[np.ndarray] = []
    all_ret1: list[np.ndarray] = []
    all_ret5: list[np.ndarray] = []
    macro_snrs: dict[str, np.ndarray] = {
        col: np.zeros(n, dtype=np.float64) for col in MACRO_ANCHOR_SYMBOL_MAP.values()
    }

    target_ts = out["timestamp"]

    for raw_peer_sym, peer_df in peer_features_map.items():
        peer_sym = raw_peer_sym.strip().upper()
        if peer_df.empty:
            continue

        if peer_sym == resolved_target:
            # Record own causal SNR if this symbol itself is a macro anchor (TLT/GLD/UUP)
            macro_col = MACRO_ANCHOR_SYMBOL_MAP.get(peer_sym)
            if macro_col is not None:
                own_snr = out["kf_trend_snr"].to_numpy(dtype=np.float64)
                macro_snrs[macro_col] = np.nan_to_num(own_snr, nan=0.0, posinf=0.0, neginf=0.0)
            continue

        aligned = _align_peer_causally(target_ts=target_ts, peer_df=peer_df)
        snr = aligned["kf_trend_snr"].to_numpy(dtype=np.float64)
        vol_z = aligned["vol_regime_z"].to_numpy(dtype=np.float64)
        r1 = aligned["log_ret_1"].to_numpy(dtype=np.float64)
        r5 = aligned["log_ret_5"].to_numpy(dtype=np.float64)

        macro_col = MACRO_ANCHOR_SYMBOL_MAP.get(peer_sym)
        if macro_col is not None:
            macro_snrs[macro_col] = np.nan_to_num(snr, nan=0.0, posinf=0.0, neginf=0.0)
            continue

        all_ret1.append(r1)
        all_ret5.append(r5)

        if "asset_class" in peer_df.columns and not peer_df["asset_class"].empty:
            ac = "crypto" if str(peer_df["asset_class"].iloc[0]) == "crypto" else "equity"
        else:
            ac = infer_asset_class(peer_sym)

        if ac == "crypto":
            cr_snrs.append(snr)
            cr_vols.append(vol_z)
            cr_ret1.append(r1)
        else:
            eq_snrs.append(snr)
            eq_vols.append(vol_z)
            eq_ret1.append(r1)

    def _nanmean_stack(arrays: list[np.ndarray]) -> np.ndarray:
        if not arrays:
            return np.zeros(n, dtype=np.float64)
        stacked = np.vstack(arrays)
        valid_counts = np.sum(np.isfinite(stacked), axis=0)
        safe_sum = np.nansum(stacked, axis=0)
        return np.where(valid_counts > 0, safe_sum / np.maximum(valid_counts, 1), 0.0)

    equity_snr = _nanmean_stack(eq_snrs)
    crypto_snr = _nanmean_stack(cr_snrs)
    equity_vol_z = _nanmean_stack(eq_vols)
    crypto_vol_z = _nanmean_stack(cr_vols)
    peer_ret_1 = _nanmean_stack(all_ret1)
    peer_ret_5 = _nanmean_stack(all_ret5)
    eq_r1_mean = _nanmean_stack(eq_ret1)
    cr_r1_mean = _nanmean_stack(cr_ret1)

    target_r1 = pd.Series(out["log_ret_1"].to_numpy(dtype=np.float64), index=out.index)
    corr_eq = _causal_rolling_corr(
        target_r1,
        pd.Series(eq_r1_mean, index=out.index),
        window=cfg.corr_window,
        min_periods=cfg.min_periods,
    ).to_numpy(dtype=np.float64)
    corr_cr = _causal_rolling_corr(
        target_r1,
        pd.Series(cr_r1_mean, index=out.index),
        window=cfg.corr_window,
        min_periods=cfg.min_periods,
    ).to_numpy(dtype=np.float64)

    # Strictly causal relative-strength divergence z-score vs. peer basket
    rel_spread = pd.Series(
        out["log_ret_5"].to_numpy(dtype=np.float64) - peer_ret_5,
        index=out.index,
    )
    rs_mean = rel_spread.rolling(window=cfg.spread_window, min_periods=cfg.min_periods).mean()
    rs_std = rel_spread.rolling(window=cfg.spread_window, min_periods=cfg.min_periods).std(ddof=0)
    rel_strength_z = ((rel_spread - rs_mean) / (rs_std + 1e-12)).fillna(0.0).clip(-6.0, 6.0)

    # Correlation-weighted cross-asset lead-lag spread:
    # positive when strongly correlated peers accelerate ahead of the target asset.
    w_eq = np.abs(corr_eq)
    w_cr = np.abs(corr_cr)
    weighted_peer_snr = (corr_eq * equity_snr + corr_cr * crypto_snr) / (w_eq + w_cr + 0.25)
    lead_lag_spread = np.clip(
        weighted_peer_snr - out["kf_trend_snr"].to_numpy(dtype=np.float64),
        -8.0,
        8.0,
    )

    out["xasset_equity_snr"] = equity_snr
    out["xasset_crypto_snr"] = crypto_snr
    out["xasset_equity_vol_z"] = equity_vol_z
    out["xasset_crypto_vol_z"] = crypto_vol_z
    out["xasset_peer_ret_1"] = peer_ret_1
    out["xasset_peer_ret_5"] = peer_ret_5
    out["xasset_corr_equity"] = corr_eq
    out["xasset_corr_crypto"] = corr_cr
    out["xasset_rel_strength_z"] = rel_strength_z.to_numpy(dtype=np.float64)
    out["xasset_lead_lag_spread"] = lead_lag_spread
    for macro_col, arr in macro_snrs.items():
        out[macro_col] = np.clip(arr, -8.0, 8.0)
    return out


def build_multi_asset_features(
    bars_by_symbol: dict[str, pd.DataFrame],
    kalman_config: KalmanConfig | None = None,
    feature_config: FeatureConfig | None = None,
    cross_asset_config: CrossAssetConfig | None = None,
    timeframe: str = "1Hour",
    anchor_symbols: tuple[str, ...] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build single-asset Kalman features for every symbol, then fuse cross-asset sensors.

    When ``anchor_symbols`` is provided (e.g. for an 80-symbol screened universe), each
    symbol fuses against the available anchor sensors so alignment stays O(N) and stationary
    even as the daily Top-N equity roster rotates.
    """
    base_features: dict[str, pd.DataFrame] = {}
    for raw_sym, bars_df in bars_by_symbol.items():
        sym = raw_sym.strip().upper()
        base_features[sym] = build_causal_features(
            bars_df=bars_df,
            kalman_config=kalman_config,
            feature_config=feature_config,
            timeframe=timeframe,
        )

    if anchor_symbols is not None:
        anchor_set = {s.strip().upper() for s in anchor_symbols}
        peer_pool = {k: v for k, v in base_features.items() if k in anchor_set}
        if not peer_pool:
            peer_pool = base_features
    else:
        peer_pool = base_features

    fused: dict[str, pd.DataFrame] = {}
    for sym, feat_df in base_features.items():
        fused[sym] = build_cross_asset_features(
            target_features=feat_df,
            peer_features_map=peer_pool,
            target_symbol=sym,
            config=cross_asset_config,
        )
    return fused
