"""Quantitative performance and out-of-sample consistency metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel


class PerformanceMetrics(BaseModel):
    """Standardized evaluation metrics for the 4-way GNC-Quant benchmark."""

    strategy: str
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    profit_factor: float
    annualized_turnover: float
    win_rate: float
    oos_fold_consistency: float
    final_equity: float
    total_cost_pct: float
    kill_switch_bars: int
    n_folds: int
    n_oos_bars: int

    def to_display_row(self) -> dict[str, str]:
        """Format metrics as clean human-readable strings for Markdown tables."""
        return {
            "Strategy": self.strategy,
            "Ann. Return": f"{self.annualized_return * 100:+.2f}%",
            "Sharpe": f"{self.sharpe_ratio:.2f}",
            "Sortino": f"{self.sortino_ratio:.2f}",
            "Max DD": f"{self.max_drawdown * 100:.2f}%",
            "Calmar": f"{self.calmar_ratio:.2f}",
            "Profit Factor": f"{self.profit_factor:.2f}",
            "Turnover/yr": f"{self.annualized_turnover:.1f}x",
            "Win Rate": f"{self.win_rate * 100:.1f}%",
            "OOS Consistency": f"{self.oos_fold_consistency * 100:.0f}%",
        }


def compute_drawdown_series(equity: pd.Series | np.ndarray) -> np.ndarray:
    """Return underwater drawdown series in ``(-1, 0]``."""
    eq = np.asarray(equity, dtype=np.float64)
    if len(eq) == 0:
        return np.empty(0, dtype=np.float64)
    running_peak = np.maximum.accumulate(eq)
    return (eq / np.maximum(running_peak, 1e-12)) - 1.0


def compute_performance_metrics(
    strategy_name: str,
    equity_df: pd.DataFrame,
    bars_per_year: float,
    initial_capital: float = 100_000.0,
    fold_returns: list[float] | None = None,
) -> PerformanceMetrics:
    """Compute full GNC-Quant benchmark metrics from an OOS backtest ledger DataFrame."""
    n = len(equity_df)
    if n == 0:
        return PerformanceMetrics(
            strategy=strategy_name,
            total_return=0.0,
            annualized_return=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            calmar_ratio=0.0,
            profit_factor=0.0,
            annualized_turnover=0.0,
            win_rate=0.0,
            oos_fold_consistency=0.0,
            final_equity=initial_capital,
            total_cost_pct=0.0,
            kill_switch_bars=0,
            n_folds=len(fold_returns or []),
            n_oos_bars=0,
        )

    eq = equity_df["equity"].to_numpy(dtype=np.float64)
    net_ret = equity_df["net_return"].to_numpy(dtype=np.float64)
    turnover = np.abs(equity_df["applied_delta"].to_numpy(dtype=np.float64))
    costs = equity_df["cost_frac"].to_numpy(dtype=np.float64)
    weights = equity_df["held_weight"].to_numpy(dtype=np.float64)

    final_eq = float(eq[-1])
    total_ret = (final_eq / initial_capital) - 1.0
    years = max(float(n) / max(bars_per_year, 1.0), 1e-6)
    ann_ret = float((final_eq / initial_capital) ** (1.0 / years) - 1.0) if final_eq > 0.0 else -1.0

    mean_r = float(np.mean(net_ret))
    std_r = float(np.std(net_ret, ddof=1)) if n > 1 else 0.0
    sharpe = (mean_r / std_r) * float(np.sqrt(bars_per_year)) if std_r > 1e-12 else 0.0

    downside = np.minimum(net_ret, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    sortino = (
        (mean_r / downside_dev) * float(np.sqrt(bars_per_year)) if downside_dev > 1e-12 else 0.0
    )

    dd = compute_drawdown_series(eq)
    max_dd = float(np.min(dd)) if len(dd) > 0 else 0.0
    calmar = (ann_ret / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    gross_gains = float(np.sum(net_ret[net_ret > 0.0]))
    gross_losses = float(np.abs(np.sum(net_ret[net_ret < 0.0])))
    if gross_losses > 1e-12:
        profit_factor = gross_gains / gross_losses
    elif gross_gains > 0.0:
        profit_factor = 99.0
    else:
        profit_factor = 0.0

    ann_turnover = float(np.sum(turnover) / years)

    active_mask = np.abs(weights) > 1e-9
    win_rate = float(np.mean(net_ret[active_mask] > 0.0)) if np.any(active_mask) else 0.0

    if fold_returns:
        oos_consistency = float(np.mean([r > 0.0 for r in fold_returns]))
        n_folds = len(fold_returns)
    else:
        oos_consistency = 1.0 if total_ret > 0.0 else 0.0
        n_folds = 1

    ks_bars = int(equity_df["kill_switch_active"].sum()) if "kill_switch_active" in equity_df else 0

    return PerformanceMetrics(
        strategy=strategy_name,
        total_return=float(total_ret),
        annualized_return=float(ann_ret),
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
        max_drawdown=float(max_dd),
        calmar_ratio=float(calmar),
        profit_factor=float(profit_factor),
        annualized_turnover=float(ann_turnover),
        win_rate=float(win_rate),
        oos_fold_consistency=float(oos_consistency),
        final_equity=final_eq,
        total_cost_pct=float(np.sum(costs)),
        kill_switch_bars=ks_bars,
        n_folds=n_folds,
        n_oos_bars=n,
    )
