"""End-to-end 4-way head-to-head walk-forward benchmark with cross-asset fusion & ONNX parity."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gnc_quant.backtest.engine import BacktestConfig, BacktestResult, WalkForwardBacktester
from gnc_quant.backtest.plots import plot_benchmark_comparison, plot_feature_importance
from gnc_quant.config import Settings
from gnc_quant.control import ControllerConfig
from gnc_quant.data import ParquetBarStore, generate_synthetic_bars, symbol_to_slug
from gnc_quant.estimation import (
    KalmanConfig,
    build_causal_features,
    build_cross_asset_features,
)
from gnc_quant.models import (
    BuyHoldStrategy,
    KalmanControlConfig,
    KalmanProportionalStrategy,
    LightGBMConfig,
    LightGBMStrategy,
    PyTorchSequenceStrategy,
    TorchSequenceConfig,
)


def format_markdown_table(results: list[BacktestResult]) -> str:
    """Format benchmark results into a clean GitHub-flavored Markdown comparison table."""
    rows = [res.metrics.to_display_row() for res in results]
    if not rows:
        return ""
    headers = list(rows[0].keys())
    sep = ["---"] + ["---:" for _ in headers[1:]]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row[h] for h in headers) + " |")
    return "\n".join(lines)


def run_four_way_benchmark(
    bars_df: pd.DataFrame,
    symbol: str,
    timeframe: str = "1Hour",
    peer_bars: dict[str, pd.DataFrame] | None = None,
    backtest_config: BacktestConfig | None = None,
    controller_config: ControllerConfig | None = None,
    torch_config: TorchSequenceConfig | None = None,
    artifacts_dir: str | Path = "artifacts",
) -> tuple[list[BacktestResult], dict[str, object]]:
    """Run all 4 strategies identically, fuse cross-asset peers, export ONNX, and plot."""
    out_root = Path(artifacts_dir)
    sym_upper = symbol.strip().upper()
    slug = symbol_to_slug(sym_upper)

    features_df = build_causal_features(
        bars_df,
        kalman_config=KalmanConfig(),
        timeframe=timeframe,
    )

    used_peers: list[str] = []
    if peer_bars:
        peer_feat_map: dict[str, pd.DataFrame] = {}
        for raw_peer, peer_df in peer_bars.items():
            psym = raw_peer.strip().upper()
            if psym == sym_upper or peer_df.empty:
                continue
            peer_feat_map[psym] = build_causal_features(
                peer_df,
                kalman_config=KalmanConfig(),
                timeframe=timeframe,
            )
            used_peers.append(psym)
        if peer_feat_map:
            features_df = build_cross_asset_features(
                target_features=features_df,
                peer_features_map=peer_feat_map,
                target_symbol=sym_upper,
            )

    bt_cfg = backtest_config or BacktestConfig(timeframe=timeframe)
    ctrl_cfg = controller_config or ControllerConfig(allow_short=False)
    t_cfg = torch_config or TorchSequenceConfig()

    engine = WalkForwardBacktester(backtest_config=bt_cfg, controller_config=ctrl_cfg)

    factories = [
        lambda: BuyHoldStrategy(),
        lambda: KalmanProportionalStrategy(KalmanControlConfig()),
        lambda: LightGBMStrategy(LightGBMConfig()),
        lambda: PyTorchSequenceStrategy(t_cfg),
    ]

    results: list[BacktestResult] = []
    timings: dict[str, float] = {}
    for factory in factories:
        t0 = time.perf_counter()
        res = engine.run(features_df, strategy_factory=factory)
        elapsed = time.perf_counter() - t0
        results.append(res)
        timings[res.strategy_name] = round(elapsed, 3)

    # Export last fitted PyTorch sequence model to ONNX & verify CPU vs GPU/PyTorch parity
    onnx_summary: dict[str, object] = {}
    torch_res = results[-1]
    if isinstance(torch_res.last_fitted_strategy, PyTorchSequenceStrategy):
        model_path = out_root / "models" / f"{slug}_gnc_sequence.onnx"
        predictor = torch_res.last_fitted_strategy.to_onnx_predictor(model_path)

        last_fold = torch_res.folds[-1]
        test_slice = features_df.iloc[last_fold.test_start : last_fold.test_end]
        ctx_start = max(0, last_fold.test_start - torch_res.last_fitted_strategy.warmup_bars)
        ctx_slice = features_df.iloc[ctx_start : last_fold.test_start]

        pt_sigs = torch_res.last_fitted_strategy.predict_signals(test_slice, context_df=ctx_slice)
        t_inf0 = time.perf_counter()
        ort_sigs = predictor.predict_signals(test_slice, context_df=ctx_slice)
        ort_ms = (time.perf_counter() - t_inf0) * 1000.0
        max_abs_diff = float(np.max(np.abs(pt_sigs - ort_sigs))) if len(pt_sigs) else 0.0

        onnx_summary = {
            "onnx_path": str(model_path),
            "torch_device": str(torch_res.last_fitted_strategy.device),
            "n_features": len(predictor.metadata.feature_columns),
            "parity_max_abs_diff": max_abs_diff,
            "onnx_batch_ms": round(ort_ms, 3),
            "onnx_per_bar_ms": round(ort_ms / max(len(test_slice), 1), 4),
        }

    eq_plot = plot_benchmark_comparison(
        results=results,
        output_path=out_root / "plots" / f"benchmark_{slug}.png",
        symbol=sym_upper,
    )
    fi_plot: Path | None = None
    for res in results:
        if res.mean_feature_importances:
            fi_plot = plot_feature_importance(
                importances=res.mean_feature_importances,
                output_path=out_root / "plots" / f"feature_importance_{slug}.png",
                symbol=sym_upper,
            )
            break

    summary_payload: dict[str, object] = {
        "symbol": sym_upper,
        "timeframe": timeframe,
        "peers": sorted(used_peers),
        "n_bars": len(bars_df),
        "n_folds": len(results[0].folds),
        "controller": ctrl_cfg.model_dump(),
        "timings_sec": timings,
        "onnx": onnx_summary,
        "plots": {
            "benchmark": str(eq_plot),
            "feature_importance": str(fi_plot) if fi_plot else None,
        },
        "metrics": [res.metrics.model_dump() for res in results],
    }

    bench_dir = out_root / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / f"benchmark_{slug}.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )
    return results, summary_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 4-way GNC-Quant walk-forward benchmark.")
    parser.add_argument("--symbol", default="SPY", help="Symbol to benchmark (default: SPY).")
    parser.add_argument("--timeframe", default="1Hour", help="Bar timeframe (default: 1Hour).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--peers",
        nargs="*",
        default=None,
        help="Peer symbols for cross-asset fusion (defaults to Settings universe).",
    )
    parser.add_argument(
        "--no-cross-asset",
        action="store_true",
        help="Disable cross-asset peer fusion (single-asset mode).",
    )
    parser.add_argument("--allow-short", action="store_true", help="Allow short positions [-1, 1].")
    parser.add_argument("--epochs", type=int, default=20, help="PyTorch training epochs per fold.")
    parser.add_argument("--train-bars", type=int, default=None, help="Initial train fold length.")
    parser.add_argument("--test-bars", type=int, default=None, help="OOS test fold length.")
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Target OOS fold count when train/test sizes are auto-scaled (default: 5).",
    )
    parser.add_argument("--fee-bps", type=float, default=None, help="Commission fee in bps.")
    parser.add_argument("--slippage-bps", type=float, default=None, help="Slippage in bps.")
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.15,
        help="Controller low-pass command filter alpha in (0, 1] (default: 0.15).",
    )
    parser.add_argument(
        "--deadband",
        type=float,
        default=0.03,
        help="Controller rebalance deadband delta (default: 0.03).",
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="Use deterministic synthetic bars."
    )
    args = parser.parse_args(argv)

    settings = Settings(_env_file=None)
    default_peers = (*settings.equity_symbols, *settings.crypto_symbols)
    peer_list = (
        []
        if args.no_cross_asset
        else (args.peers if args.peers is not None else list(default_peers))
    )

    peer_bars: dict[str, pd.DataFrame] = {}
    if args.synthetic:
        bars_df, _ = generate_synthetic_bars(symbol=args.symbol, seed=42)
        for idx, psym in enumerate(peer_list):
            if psym.strip().upper() != args.symbol.strip().upper():
                peer_bars[psym], _ = generate_synthetic_bars(symbol=psym, seed=100 + idx)
    else:
        store = ParquetBarStore(root_dir=args.data_dir)
        bars_df = store.load(args.symbol, args.timeframe)
        for psym in peer_list:
            if psym.strip().upper() == args.symbol.strip().upper():
                continue
            try:
                peer_bars[psym] = store.load(psym, args.timeframe)
            except FileNotFoundError:
                continue

    n_rows = len(bars_df)
    is_crypto = "/" in args.symbol
    fee_bps = args.fee_bps if args.fee_bps is not None else (10.0 if is_crypto else 2.0)
    slippage_bps = (
        args.slippage_bps if args.slippage_bps is not None else (5.0 if is_crypto else 3.0)
    )

    if args.train_bars is not None and args.test_bars is not None:
        train_bars = args.train_bars
        test_bars = args.test_bars
    else:
        train_bars = max(120, int(n_rows * 0.40))
        remaining = max(50, n_rows - train_bars - 2)
        test_bars = max(25, remaining // max(1, args.n_folds))

    bt_cfg = BacktestConfig(
        timeframe=args.timeframe,
        train_bars=train_bars,
        test_bars=test_bars,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
    )
    ctrl_cfg = ControllerConfig(
        allow_short=args.allow_short,
        signal_ema_alpha=args.ema_alpha,
        min_rebalance_delta=args.deadband,
    )

    results, summary = run_four_way_benchmark(
        bars_df=bars_df,
        symbol=args.symbol,
        timeframe=args.timeframe,
        peer_bars=peer_bars,
        backtest_config=bt_cfg,
        controller_config=ctrl_cfg,
        torch_config=TorchSequenceConfig(epochs=args.epochs),
        artifacts_dir=args.artifacts_dir,
    )

    ts_start = pd.to_datetime(bars_df["timestamp"].iloc[0], utc=True).strftime("%Y-%m-%d")
    ts_end = pd.to_datetime(bars_df["timestamp"].iloc[-1], utc=True).strftime("%Y-%m-%d")
    print(
        f"\n=== GNC-Quant 4-Way Walk-Forward Benchmark "
        f"({args.symbol}, {args.timeframe}, {len(bars_df)} bars [{ts_start}..{ts_end}], "
        f"peers={summary['peers']}, ema_alpha={args.ema_alpha}, deadband={args.deadband}, "
        f"{fee_bps + slippage_bps:.0f} bps cost) ===\n"
    )
    print(format_markdown_table(results))
    print("\nONNX Export & Parity:", json.dumps(summary["onnx"], indent=2))
    print("Saved plots:", json.dumps(summary["plots"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
