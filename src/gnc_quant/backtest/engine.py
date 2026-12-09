"""Purged walk-forward backtesting engine with realistic fees, slippage, and closed-loop control."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from gnc_quant.backtest.metrics import PerformanceMetrics, compute_performance_metrics
from gnc_quant.control import ClosedLoopRiskController, ControllerConfig
from gnc_quant.data.schema import AssetClass, infer_asset_class
from gnc_quant.estimation.features import estimate_bars_per_year
from gnc_quant.models.base import BaseStrategy


class BacktestConfig(BaseModel):
    """Configuration for purged walk-forward validation and execution costs."""

    initial_capital: float = Field(default=100_000.0, gt=0.0)
    train_bars: int = Field(default=260, ge=60)
    test_bars: int = Field(default=80, ge=10)
    purge_bars: int = Field(
        default=2,
        ge=1,
        description="Gap bars dropped between train_end and test_start to avoid target leakage.",
    )
    target_horizon: int = Field(default=1, ge=1)
    window_type: Literal["expanding", "rolling"] = "expanding"
    fee_bps: float = Field(default=5.0, ge=0.0, le=500.0)
    slippage_bps: float = Field(default=3.0, ge=0.0, le=500.0)
    timeframe: str = "1Hour"


@dataclass(frozen=True)
class WalkForwardFold:
    """Index boundaries for one strictly chronological, purged walk-forward split."""

    fold_id: int
    train_start: int
    train_end: int  # exclusive
    test_start: int
    test_end: int  # exclusive


@dataclass
class BacktestResult:
    """Complete out-of-sample output from a single strategy walk-forward run."""

    strategy_name: str
    metrics: PerformanceMetrics
    equity_df: pd.DataFrame
    fold_metrics: list[PerformanceMetrics]
    folds: list[WalkForwardFold]
    last_fitted_strategy: BaseStrategy
    mean_feature_importances: dict[str, float] | None = None


def generate_walk_forward_folds(
    n_rows: int,
    config: BacktestConfig,
) -> list[WalkForwardFold]:
    """Generate contiguous, non-overlapping OOS walk-forward folds with a purge gap."""
    purge = max(config.purge_bars, config.target_horizon)
    min_needed = config.train_bars + purge + config.test_bars
    if n_rows < min_needed:
        raise ValueError(
            f"Not enough rows ({n_rows}) for even 1 walk-forward fold "
            f"(need at least {min_needed} = train_bars + purge + test_bars)."
        )

    folds: list[WalkForwardFold] = []
    fold_id = 0
    test_start = config.train_bars + purge

    while test_start + config.test_bars <= n_rows:
        train_end = test_start - purge
        train_start = (
            0 if config.window_type == "expanding" else max(0, train_end - config.train_bars)
        )
        test_end = test_start + config.test_bars
        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        fold_id += 1
        test_start = test_end

    return folds


class WalkForwardBacktester:
    """Executes strategies identically through purged walk-forward folds and closed-loop control."""

    def __init__(
        self,
        backtest_config: BacktestConfig | None = None,
        controller_config: ControllerConfig | None = None,
    ) -> None:
        self.config = backtest_config or BacktestConfig()
        self.controller_config = controller_config or ControllerConfig()

    def run(
        self,
        features_df: pd.DataFrame,
        strategy_factory: Callable[[], BaseStrategy],
    ) -> BacktestResult:
        """Run one strategy through purged walk-forward training, OOS prediction, and simulation."""
        if features_df.empty:
            raise ValueError("Cannot run backtest on an empty features DataFrame.")

        df = features_df.reset_index(drop=True)
        folds = generate_walk_forward_folds(len(df), self.config)

        asset_class: AssetClass = "equity"
        if "asset_class" in df.columns and not df["asset_class"].empty:
            asset_class = "crypto" if str(df["asset_class"].iloc[0]) == "crypto" else "equity"
        elif "symbol" in df.columns and not df["symbol"].empty:
            asset_class = infer_asset_class(str(df["symbol"].iloc[0]))

        bars_per_year = estimate_bars_per_year(
            asset_class=asset_class, timeframe=self.config.timeframe
        )

        # 1. Fit & generate strictly out-of-sample raw signals per fold
        oos_indices: list[int] = []
        oos_fold_ids: list[int] = []
        oos_signals: list[float] = []
        fold_importances: list[dict[str, float]] = []
        last_strategy: BaseStrategy | None = None
        strategy_name = "unknown"

        for fold in folds:
            strategy = strategy_factory()
            strategy_name = strategy.name
            train_slice = df.iloc[fold.train_start : fold.train_end]
            test_slice = df.iloc[fold.test_start : fold.test_end]

            strategy.fit(train_slice, target_horizon=self.config.target_horizon)

            warmup = max(0, int(strategy.warmup_bars))
            ctx_start = max(0, fold.test_start - warmup)
            context_slice = df.iloc[ctx_start : fold.test_start] if warmup > 0 else None

            fold_sigs = strategy.predict_signals(test_slice, context_df=context_slice)
            if len(fold_sigs) != len(test_slice):
                raise RuntimeError(
                    f"Strategy '{strategy_name}' returned {len(fold_sigs)} signals "
                    f"for {len(test_slice)} test bars."
                )

            imp = strategy.feature_importances()
            if imp is not None:
                fold_importances.append(imp)

            oos_indices.extend(range(fold.test_start, fold.test_end))
            oos_fold_ids.extend([fold.fold_id] * len(test_slice))
            oos_signals.extend(float(s) for s in fold_sigs)
            last_strategy = strategy

        assert last_strategy is not None

        # 2. Simulate closed-loop execution over the contiguous OOS bar sequence.
        # Strictly causal: weight decided at close[t] earns return from close[t] -> close[t+1].
        controller = ClosedLoopRiskController(self.controller_config)
        cost_rate = (self.config.fee_bps + self.config.slippage_bps) / 1e4

        equity = float(self.config.initial_capital)
        held_weight = 0.0
        records: list[dict[str, object]] = []

        closes = df["close"].to_numpy(dtype=np.float64)
        ann_vols = df["kf_annual_vol"].to_numpy(dtype=np.float64)
        timestamps = pd.to_datetime(df["timestamp"], utc=True)

        for step_idx, row_idx in enumerate(oos_indices):
            price = float(closes[row_idx])
            ts = timestamps.iloc[row_idx]
            prev_equity = equity

            if step_idx == 0:
                bar_asset_ret = 0.0
            else:
                prev_price = float(closes[oos_indices[step_idx - 1]])
                bar_asset_ret = (price / prev_price) - 1.0

            # Realize PnL from position held entering bar t
            gross_ret = held_weight * bar_asset_ret
            equity_pre_trade = max(equity * (1.0 + gross_ret), 1e-6)

            # Closed-loop control decision at close[t] for next bar t -> t+1
            action = controller.step(
                raw_signal=oos_signals[step_idx],
                annual_vol=float(ann_vols[row_idx]),
                equity=equity_pre_trade,
                price=price,
                timestamp=ts,
            )

            cost_frac = abs(action.applied_delta) * cost_rate
            equity = max(equity_pre_trade * (1.0 - cost_frac), 1e-6)
            net_ret = (equity / prev_equity) - 1.0

            records.append(
                {
                    "timestamp": ts,
                    "fold_id": oos_fold_ids[step_idx],
                    "close": price,
                    "asset_return": bar_asset_ret,
                    "raw_signal": action.raw_signal,
                    "held_weight": held_weight,
                    "target_weight": action.target_weight,
                    "applied_delta": action.applied_delta,
                    "gross_return": gross_ret,
                    "cost_frac": cost_frac,
                    "net_return": net_ret,
                    "equity": equity,
                    "daily_drawdown": action.daily_drawdown,
                    "kill_switch_active": action.kill_switch_active,
                    "stop_loss_triggered": action.stop_loss_triggered,
                }
            )
            held_weight = action.target_weight

        equity_df = pd.DataFrame.from_records(records)

        # 3. Compute per-fold and aggregate OOS metrics
        fold_metrics_list: list[PerformanceMetrics] = []
        fold_returns: list[float] = []
        for fold in folds:
            sub = equity_df.loc[equity_df["fold_id"] == fold.fold_id].reset_index(drop=True)
            if sub.empty:
                continue
            start_eq = float(
                sub["equity"].iloc[0] / max(1.0 + float(sub["net_return"].iloc[0]), 1e-9)
            )
            end_eq = float(sub["equity"].iloc[-1])
            fold_ret = (end_eq / start_eq) - 1.0
            fold_returns.append(fold_ret)
            fold_metrics_list.append(
                compute_performance_metrics(
                    strategy_name=strategy_name,
                    equity_df=sub,
                    bars_per_year=bars_per_year,
                    initial_capital=start_eq,
                    fold_returns=[fold_ret],
                )
            )

        agg_metrics = compute_performance_metrics(
            strategy_name=strategy_name,
            equity_df=equity_df,
            bars_per_year=bars_per_year,
            initial_capital=self.config.initial_capital,
            fold_returns=fold_returns,
        )

        mean_imp: dict[str, float] | None = None
        if fold_importances:
            keys = list(fold_importances[0].keys())
            mean_imp = {k: float(np.mean([d.get(k, 0.0) for d in fold_importances])) for k in keys}

        return BacktestResult(
            strategy_name=strategy_name,
            metrics=agg_metrics,
            equity_df=equity_df,
            fold_metrics=fold_metrics_list,
            folds=folds,
            last_fitted_strategy=last_strategy,
            mean_feature_importances=mean_imp,
        )
