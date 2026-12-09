"""Unit tests for purged walk-forward splits, causal execution timing, and cost accounting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gnc_quant.backtest import (
    BacktestConfig,
    WalkForwardBacktester,
    generate_walk_forward_folds,
)
from gnc_quant.control import ControllerConfig
from gnc_quant.data import generate_synthetic_bars
from gnc_quant.estimation import build_causal_features
from gnc_quant.models import BuyHoldStrategy


@pytest.mark.parametrize("window_type", ["expanding", "rolling"])
def test_walk_forward_folds_are_purged_and_non_overlapping(window_type: str) -> None:
    cfg = BacktestConfig(
        train_bars=200,
        test_bars=50,
        purge_bars=3,
        target_horizon=1,
        window_type=window_type,  # type: ignore[arg-type]
    )
    folds = generate_walk_forward_folds(n_rows=420, config=cfg)
    assert len(folds) == 4

    for idx, fold in enumerate(folds):
        assert fold.train_end + 3 == fold.test_start
        assert fold.test_end - fold.test_start == 50
        if window_type == "expanding":
            assert fold.train_start == 0
        else:
            assert fold.train_end - fold.train_start == 200
        if idx > 0:
            assert fold.test_start == folds[idx - 1].test_end


def test_execution_timing_has_zero_same_bar_lookahead_and_exact_costs() -> None:
    """Weight decided at bar t earns ONLY bar t+1 return and pays exact fee + slippage."""
    n = 100
    ts = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    # Flat prices at 100.0, then a +10% jump on bar 81 (OOS step index 1)
    closes = np.full(n, 100.0, dtype=np.float64)
    closes[81:] = 110.0

    feat = pd.DataFrame(
        {
            "timestamp": ts,
            "symbol": "SPY",
            "asset_class": "equity",
            "close": closes,
            "kf_annual_vol": np.full(n, 0.15, dtype=np.float64),
        }
    )

    bt_cfg = BacktestConfig(
        initial_capital=100_000.0,
        train_bars=70,
        test_bars=20,
        purge_bars=10,
        fee_bps=10.0,
        slippage_bps=10.0,  # 20 bps = 0.0020 round cost per unit weight traded
    )
    ctrl_cfg = ControllerConfig(
        max_position_weight=0.50,
        target_annual_vol=0.15,
        max_turnover_per_step=0.50,
        min_rebalance_delta=0.0,
    )

    result = WalkForwardBacktester(bt_cfg, ctrl_cfg).run(feat, strategy_factory=BuyHoldStrategy)
    eq_df = result.equity_df

    # Bar 0 (row 80): entered with 0 weight, rebalances to +0.50, pays 0.50 * 0.0020 = 0.10% cost
    assert eq_df["held_weight"].iloc[0] == 0.0
    assert eq_df["target_weight"].iloc[0] == pytest.approx(0.50)
    assert eq_df["cost_frac"].iloc[0] == pytest.approx(0.001)
    expected_eq0 = 100_000.0 * (1.0 - 0.001)
    assert eq_df["equity"].iloc[0] == pytest.approx(expected_eq0)

    # Bar 1 (row 81): held +0.50 across the +10% price jump -> +5% gross return, zero new trade cost
    assert eq_df["held_weight"].iloc[1] == pytest.approx(0.50)
    assert eq_df["gross_return"].iloc[1] == pytest.approx(0.05)
    assert eq_df["cost_frac"].iloc[1] == pytest.approx(0.0)
    assert eq_df["equity"].iloc[1] == pytest.approx(expected_eq0 * 1.05)


def test_backtest_runs_cleanly_on_synthetic_features() -> None:
    bars, _ = generate_synthetic_bars(symbol="SPY", seed=42)
    features = build_causal_features(bars, timeframe="1Hour")
    bt_cfg = BacktestConfig(train_bars=220, test_bars=80, purge_bars=2)
    res = WalkForwardBacktester(bt_cfg).run(features, strategy_factory=BuyHoldStrategy)
    assert len(res.folds) >= 4
    assert res.metrics.n_oos_bars == len(res.folds) * 80
    assert np.isfinite(res.metrics.sharpe_ratio)
    assert -1.0 <= res.metrics.max_drawdown <= 0.0
