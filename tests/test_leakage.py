"""Strict automated look-ahead leakage tests for CI.

Every estimator and feature builder in GNC-Quant MUST satisfy strict causality:
outputs at timestamp t may depend ONLY on data at timestamps <= t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gnc_quant.data import generate_synthetic_bars
from gnc_quant.estimation import (
    ALL_ML_FEATURE_COLUMNS,
    CROSS_ASSET_FEATURE_COLUMNS,
    KALMAN_OUTPUT_COLUMNS,
    ML_FEATURE_COLUMNS,
    KalmanConfig,
    build_causal_features,
    build_multi_asset_features,
)


@pytest.mark.parametrize("model", ["ca", "cv"])
@pytest.mark.parametrize("use_calendar_dt", [False, True])
def test_truncation_invariance_zero_lookahead(model: str, use_calendar_dt: bool) -> None:
    """Running features on bars[:T] must be bit-for-bit identical to bars[:T+N][:T]."""
    bars, _ = generate_synthetic_bars(symbol="SPY", seed=314)
    cutoff = 250
    cfg = KalmanConfig(model=model, adaptive_r=True, use_calendar_dt=use_calendar_dt)  # type: ignore[arg-type]

    full_feat = build_causal_features(bars, kalman_config=cfg, timeframe="1Hour")
    prefix_feat = build_causal_features(
        bars.iloc[:cutoff].copy(), kalman_config=cfg, timeframe="1Hour"
    )

    cols_to_check = [
        c
        for c in (*KALMAN_OUTPUT_COLUMNS, *ML_FEATURE_COLUMNS)
        if c != "timestamp" and c in full_feat.columns
    ]
    for col in cols_to_check:
        lhs = full_feat[col].iloc[:cutoff].to_numpy(dtype=np.float64)
        rhs = prefix_feat[col].to_numpy(dtype=np.float64)
        max_diff = float(np.max(np.abs(lhs - rhs)))
        assert max_diff == 0.0, f"Look-ahead leakage detected in '{col}' (max_diff={max_diff})"


def test_future_price_and_volume_shock_cannot_affect_past() -> None:
    """A 10x price shock and 1000x volume shock after index T must cause 0.0 change for t <= T."""
    bars, _ = generate_synthetic_bars(symbol="BTC/USD", seed=271)
    cutoff = 300

    shocked = bars.copy()
    for col in ("open", "high", "low", "close", "vwap"):
        shocked.loc[shocked.index > cutoff, col] = shocked.loc[shocked.index > cutoff, col] * 10.0
    shocked.loc[shocked.index > cutoff, "volume"] = (
        shocked.loc[shocked.index > cutoff, "volume"] * 1000.0
    )

    base_feat = build_causal_features(bars, timeframe="1Hour")
    shock_feat = build_causal_features(shocked, timeframe="1Hour")

    # Rows 0..cutoff (inclusive) must be completely unaffected
    for col in ML_FEATURE_COLUMNS:
        past_base = base_feat[col].iloc[: cutoff + 1].to_numpy(dtype=np.float64)
        past_shock = shock_feat[col].iloc[: cutoff + 1].to_numpy(dtype=np.float64)
        pd.testing.assert_series_equal(
            pd.Series(past_base, name=col),
            pd.Series(past_shock, name=col),
            check_exact=True,
        )

    # Sanity check: row cutoff + 1 MUST actually react to the future shock
    assert (
        shock_feat["kf_innovation"].iloc[cutoff + 1] != base_feat["kf_innovation"].iloc[cutoff + 1]
    )
    assert shock_feat["volume_z"].iloc[cutoff + 1] != base_feat["volume_z"].iloc[cutoff + 1]


def test_cross_asset_fusion_has_zero_lookahead_from_peer_future_shock() -> None:
    """Shocking a peer asset strictly after timestamp T must cause 0.0 change for t <= T."""
    spy_bars, _ = generate_synthetic_bars(symbol="SPY", freq="1h", seed=42)
    btc_bars, _ = generate_synthetic_bars(symbol="BTC/USD", freq="1h", seed=43)

    base_fused = build_multi_asset_features({"SPY": spy_bars, "BTC/USD": btc_bars})
    # Pick cutoff inside the overlapping calendar window (BTC/USD runs 24/7 for ~27 days)
    cutoff_ts = spy_bars["timestamp"].iloc[60]

    # Shock BTC/USD strictly AFTER cutoff_ts and confirm SPY features at <= cutoff_ts are untouched
    btc_shocked = btc_bars.copy()
    mask_future = btc_shocked["timestamp"] > cutoff_ts
    assert bool(mask_future.any()), "Test setup error: shock mask must cover future peer bars"
    for col in ("open", "high", "low", "close", "vwap"):
        btc_shocked.loc[mask_future, col] = btc_shocked.loc[mask_future, col] * 10.0

    shocked_fused = build_multi_asset_features({"SPY": spy_bars, "BTC/USD": btc_shocked})
    spy_base = base_fused["SPY"]
    spy_shock = shocked_fused["SPY"]
    past_mask = spy_base["timestamp"] <= cutoff_ts

    for col in ALL_ML_FEATURE_COLUMNS:
        lhs = spy_base.loc[past_mask, col].to_numpy(dtype=np.float64)
        rhs = spy_shock.loc[past_mask, col].to_numpy(dtype=np.float64)
        assert float(np.max(np.abs(lhs - rhs))) == 0.0, f"Cross-asset leakage in '{col}'"

    # Sanity check: future SPY bars strictly AFTER cutoff_ts DO react to the BTC/USD shock
    future_mask = spy_base["timestamp"] > cutoff_ts
    diffs = [
        float(
            np.max(
                np.abs(
                    spy_base.loc[future_mask, col].to_numpy(dtype=np.float64)
                    - spy_shock.loc[future_mask, col].to_numpy(dtype=np.float64)
                )
            )
        )
        for col in CROSS_ASSET_FEATURE_COLUMNS
    ]
    assert max(diffs) > 0.0
