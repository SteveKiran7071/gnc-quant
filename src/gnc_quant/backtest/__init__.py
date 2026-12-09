"""Walk-forward backtesting engine, quantitative metrics, benchmark runner, and plots."""

from gnc_quant.backtest.benchmark import format_markdown_table, run_four_way_benchmark
from gnc_quant.backtest.engine import (
    BacktestConfig,
    BacktestResult,
    WalkForwardBacktester,
    WalkForwardFold,
    generate_walk_forward_folds,
)
from gnc_quant.backtest.metrics import (
    PerformanceMetrics,
    compute_drawdown_series,
    compute_performance_metrics,
)
from gnc_quant.backtest.plots import plot_benchmark_comparison, plot_feature_importance

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "PerformanceMetrics",
    "WalkForwardBacktester",
    "WalkForwardFold",
    "compute_drawdown_series",
    "compute_performance_metrics",
    "format_markdown_table",
    "generate_walk_forward_folds",
    "plot_benchmark_comparison",
    "plot_feature_importance",
    "run_four_way_benchmark",
]
