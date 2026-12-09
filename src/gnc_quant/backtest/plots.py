"""Publication-grade benchmark equity/drawdown and feature-importance visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gnc_quant.backtest.engine import BacktestResult
from gnc_quant.backtest.metrics import compute_drawdown_series

_STRATEGY_PALETTE: dict[str, str] = {
    "Buy & Hold": "#8b949e",
    "Kalman Control": "#58a6ff",
    "LightGBM": "#3fb950",
    "PyTorch LSTM→ONNX": "#ffa657",
}


def plot_benchmark_comparison(
    results: list[BacktestResult],
    output_path: str | Path,
    symbol: str = "ASSET",
    title: str | None = None,
) -> Path:
    """Plot OOS equity curves, underwater drawdowns, and controlled weights for all strategies."""
    if not results:
        raise ValueError("Cannot plot benchmark comparison with zero results.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(13, 10.5),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.3, 1.2]},
    )
    fig.patch.set_facecolor("#0d1117")

    bg_color = "#161b22"
    grid_color = "#30363d"
    text_color = "#e6edf3"
    fallback_colors = ["#d2a8ff", "#f778ba", "#79c0ff", "#e3b341"]

    for ax in axes:
        ax.set_facecolor(bg_color)
        ax.tick_params(colors=text_color, labelsize=9)
        ax.grid(True, color=grid_color, linestyle="--", linewidth=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

    ax_eq, ax_dd, ax_wt = axes

    # Shade alternating walk-forward OOS folds on the background
    ref_df = results[0].equity_df
    if not ref_df.empty and "fold_id" in ref_df.columns:
        ref_ts = pd.to_datetime(ref_df["timestamp"], utc=True)
        for fid in sorted(ref_df["fold_id"].unique()):
            if int(fid) % 2 == 1:
                mask = ref_df["fold_id"] == fid
                f_ts = ref_ts.loc[mask]
                if not f_ts.empty:
                    for ax in axes:
                        ax.axvspan(f_ts.iloc[0], f_ts.iloc[-1], color="#ffffff", alpha=0.03)

    for idx, res in enumerate(results):
        eq_df = res.equity_df
        if eq_df.empty:
            continue
        ts = pd.to_datetime(eq_df["timestamp"], utc=True)
        color = _STRATEGY_PALETTE.get(
            res.strategy_name,
            fallback_colors[idx % len(fallback_colors)],
        )
        lw = 1.9 if res.strategy_name != "Buy & Hold" else 1.4
        ls = "--" if res.strategy_name == "Buy & Hold" else "-"

        eq_norm = (eq_df["equity"].to_numpy(dtype=np.float64) / eq_df["equity"].iloc[0]) * 100.0
        dd_pct = compute_drawdown_series(eq_df["equity"]) * 100.0
        wt_pct = eq_df["target_weight"].to_numpy(dtype=np.float64) * 100.0

        label = (
            f"{res.strategy_name} "
            f"(Sharpe {res.metrics.sharpe_ratio:.2f}, MaxDD {res.metrics.max_drawdown * 100:.1f}%)"
        )
        ax_eq.plot(ts, eq_norm, color=color, linewidth=lw, linestyle=ls, label=label)
        ax_dd.plot(ts, dd_pct, color=color, linewidth=1.3, linestyle=ls, label=res.strategy_name)
        ax_wt.plot(ts, wt_pct, color=color, linewidth=1.1, alpha=0.85, label=res.strategy_name)

    ax_eq.axhline(100.0, color="#6e7681", linestyle=":", linewidth=0.8)
    ax_eq.set_ylabel("OOS Equity (Base=100)", color=text_color, fontsize=10)
    header = title or f"GNC-Quant 4-Way Walk-Forward Benchmark — {symbol}"
    ax_eq.set_title(header, color=text_color, fontsize=12.5, fontweight="bold", pad=10)
    ax_eq.legend(
        loc="upper left",
        facecolor=bg_color,
        edgecolor=grid_color,
        labelcolor=text_color,
        fontsize=8.5,
    )

    ax_dd.axhline(0.0, color="#6e7681", linestyle=":", linewidth=0.8)
    ax_dd.set_ylabel("Drawdown (%)", color=text_color, fontsize=10)

    ax_wt.axhline(0.0, color="#6e7681", linestyle=":", linewidth=0.8)
    ax_wt.set_ylabel("Target Weight (%)", color=text_color, fontsize=10)
    ax_wt.set_xlabel(
        "UTC Timestamp (Shaded Bands = Alternating OOS Folds)", color=text_color, fontsize=10
    )

    ax_wt.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def plot_feature_importance(
    importances: dict[str, float],
    output_path: str | Path,
    symbol: str = "ASSET",
    top_k: int = 15,
) -> Path:
    """Plot horizontal bar chart of LightGBM normalized gain importances."""
    if not importances:
        raise ValueError("Feature importances dictionary is empty.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_items = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    sorted_items.reverse()
    names = [k for k, _ in sorted_items]
    vals = np.array([v * 100.0 for _, v in sorted_items], dtype=np.float64)
    colors = [
        "#ffa657"
        if name.startswith("kf_")
        else ("#d2a8ff" if name.startswith("xasset_") else "#58a6ff")
        for name in names
    ]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#e6edf3", labelsize=9)
    ax.grid(True, axis="x", color="#30363d", linestyle="--", linewidth=0.6, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    ax.barh(names, vals, color=colors, edgecolor="#0d1117", height=0.68)
    ax.set_xlabel("Mean Walk-Forward Gain Share (%)", color="#e6edf3", fontsize=10)
    ax.set_title(
        f"LightGBM Feature Importance — {symbol} (Orange=Kalman, Purple=Cross-Asset, Blue=Market)",
        color="#e6edf3",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
