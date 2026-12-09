"""GNC diagnostic visualization plots for the Kalman Filter state estimator."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gnc_quant.data.storage import ParquetBarStore
from gnc_quant.data.synthetic import generate_synthetic_bars
from gnc_quant.estimation.features import build_causal_features
from gnc_quant.estimation.kalman import KalmanConfig


def plot_kalman_diagnostics(
    features_df: pd.DataFrame,
    output_path: str | Path,
    symbol: str | None = None,
    truth_df: pd.DataFrame | None = None,
    title: str | None = None,
) -> Path:
    """Render a 4-panel aerospace GNC diagnostic plot and save it to disk.

    Panels:
    1. Raw price vs. Kalman filtered trend (+ 95% posterior confidence band)
    2. Latent log-velocity (trend drift) + 95% uncertainty band & SNR
    3. Standardized innovation residuals (filter consistency envelope) & NIS
    4. Adaptive Kalman volatility vs. rolling realized volatility
    """
    if features_df.empty:
        raise ValueError("Cannot plot diagnostics for an empty features DataFrame.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sym = symbol or (
        str(features_df["symbol"].iloc[0]) if "symbol" in features_df.columns else "ASSET"
    )
    ts = pd.to_datetime(features_df["timestamp"], utc=True)

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(13, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.3, 1.2, 1.3]},
    )
    fig.patch.set_facecolor("#0d1117")

    bg_color = "#161b22"
    grid_color = "#30363d"
    text_color = "#e6edf3"
    muted_color = "#8b949e"

    for ax in axes:
        ax.set_facecolor(bg_color)
        ax.tick_params(colors=text_color, labelsize=9)
        ax.grid(True, color=grid_color, linestyle="--", linewidth=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

    # Panel 1: Price & Kalman filtered level with +/- 2-sigma envelope
    ax0 = axes[0]
    kf_upper = np.exp(features_df["kf_level"] + 2.0 * features_df["kf_std_level"])
    kf_lower = np.exp(features_df["kf_level"] - 2.0 * features_df["kf_std_level"])

    ax0.plot(
        ts, features_df["close"], color="#79c0ff", linewidth=0.9, alpha=0.65, label="Measured Close"
    )
    ax0.plot(ts, features_df["kf_price"], color="#ffa657", linewidth=1.8, label="Kalman Level Est.")
    ax0.fill_between(
        ts, kf_lower, kf_upper, color="#ffa657", alpha=0.18, label="95% Posterior Band"
    )
    if truth_df is not None and "true_price" in truth_df.columns:
        ax0.plot(
            ts,
            truth_df["true_price"],
            color="#56d364",
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            label="Latent Truth",
        )
    ax0.set_ylabel("Price", color=text_color, fontsize=10)
    ax0.legend(
        loc="upper left",
        facecolor=bg_color,
        edgecolor=grid_color,
        labelcolor=text_color,
        fontsize=8.5,
    )
    header = title or f"GNC Navigation Diagnostics — {sym} (Causal Kalman State Estimator)"
    ax0.set_title(header, color=text_color, fontsize=12.5, fontweight="bold", pad=10)

    # Panel 2: Estimated velocity (bps/bar) and uncertainty
    ax1 = axes[1]
    vel_bps = features_df["kf_velocity"] * 1e4
    vel_std_bps = features_df["kf_std_velocity"] * 1e4
    ax1.axhline(0.0, color=muted_color, linewidth=0.8, linestyle=":")
    ax1.plot(ts, vel_bps, color="#3fb950", linewidth=1.4, label="Kalman Velocity (bps/bar)")
    ax1.fill_between(
        ts,
        vel_bps - 2.0 * vel_std_bps,
        vel_bps + 2.0 * vel_std_bps,
        color="#3fb950",
        alpha=0.15,
        label="±2σ Velocity Uncertainty",
    )
    if truth_df is not None and "true_velocity" in truth_df.columns:
        ax1.plot(
            ts,
            truth_df["true_velocity"] * 1e4,
            color="#d2a8ff",
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            label="True Velocity (bps/bar)",
        )
    ax1.set_ylabel("Velocity (bps)", color=text_color, fontsize=10)
    ax1.legend(
        loc="upper left",
        facecolor=bg_color,
        edgecolor=grid_color,
        labelcolor=text_color,
        fontsize=8.5,
    )

    # Panel 3: Standardized innovation z-score & NIS consistency
    ax2 = axes[2]
    innov_z = features_df["kf_innovation_z"]
    mean_nis = float(features_df["kf_nis"].iloc[5:].mean()) if len(features_df) > 5 else 0.0
    ax2.plot(
        ts,
        innov_z,
        color="#d2a8ff",
        linewidth=0.95,
        alpha=0.9,
        label=f"Std. Innovation (Mean NIS={mean_nis:.2f})",
    )
    ax2.axhline(
        2.0,
        color="#f85149",
        linestyle="--",
        linewidth=0.8,
        alpha=0.75,
        label="±2σ Consistency Gate",
    )
    ax2.axhline(-2.0, color="#f85149", linestyle="--", linewidth=0.8, alpha=0.75)
    ax2.axhline(0.0, color=muted_color, linewidth=0.7, linestyle=":")
    ax2.set_ylabel("Innov. z-score", color=text_color, fontsize=10)
    ax2.set_ylim(-4.5, 4.5)
    ax2.legend(
        loc="upper left",
        facecolor=bg_color,
        edgecolor=grid_color,
        labelcolor=text_color,
        fontsize=8.5,
    )

    # Panel 4: Volatility Regime (Kalman adaptive vs. realized)
    ax3 = axes[3]
    ax3.plot(
        ts,
        features_df["kf_annual_vol"] * 100.0,
        color="#f0883e",
        linewidth=1.5,
        label="Kalman Adaptive Vol (% ann.)",
    )
    ax3.plot(
        ts,
        features_df["realized_vol"] * 100.0,
        color="#58a6ff",
        linewidth=1.1,
        alpha=0.8,
        label="Rolling Realized Vol (% ann.)",
    )
    ax3.set_ylabel("Annual Vol (%)", color=text_color, fontsize=10)
    ax3.set_xlabel("UTC Timestamp", color=text_color, fontsize=10)
    ax3.legend(
        loc="upper left",
        facecolor=bg_color,
        edgecolor=grid_color,
        labelcolor=text_color,
        fontsize=8.5,
    )

    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Kalman Filter diagnostic plot.")
    parser.add_argument("--symbol", default="SPY", help="Ticker symbol (default: SPY).")
    parser.add_argument("--timeframe", default="1Hour", help="Bar timeframe (default: 1Hour).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory holding Parquet bar files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/plots/kalman_diagnostics.png"),
        help="Output PNG file path.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on deterministic synthetic data with ground-truth overlay.",
    )
    args = parser.parse_args(argv)

    truth_df: pd.DataFrame | None = None
    if args.synthetic:
        bars_df, truth_df = generate_synthetic_bars(symbol=args.symbol)
    else:
        store = ParquetBarStore(root_dir=args.data_dir)
        bars_df = store.load(args.symbol, args.timeframe)

    features_df = build_causal_features(
        bars_df,
        kalman_config=KalmanConfig(),
        timeframe=args.timeframe,
    )
    saved = plot_kalman_diagnostics(
        features_df=features_df,
        output_path=args.out,
        symbol=args.symbol,
        truth_df=truth_df,
    )
    print(f"Saved Kalman diagnostic plot -> {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
