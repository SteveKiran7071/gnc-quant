"""Runtime entrypoint for ``python -m gnc_quant`` (local or Kubernetes k3s pod)."""

from __future__ import annotations

import argparse
import json
import logging
import socket
from pathlib import Path

import pandas as pd

from gnc_quant.config import Settings
from gnc_quant.control import (
    AllocatorConfig,
    ControllerConfig,
    CrossSectionalPortfolioAllocator,
)
from gnc_quant.data import (
    AlpacaHistoricalFetcher,
    AlpacaUniverseScreener,
    UniverseScreenerConfig,
    generate_synthetic_bars,
)
from gnc_quant.execution import (
    AlpacaPaperBroker,
    BrokerSafetyConfig,
    LoopConfig,
    PaperBroker,
    PaperTradingLoop,
    SignalPredictor,
    SimulatedPaperBroker,
)
from gnc_quant.models import (
    AdaptiveEnsembleConfig,
    AdaptiveEnsemblePredictor,
    BuyHoldStrategy,
    KalmanProportionalStrategy,
    MultiSymbolOnnxPredictor,
    OnnxSequencePredictor,
    UniversalLGBMPredictor,
)
from gnc_quant.telemetry import TelemetryMetrics, TelemetryServer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gnc-quant",
        description="Run the closed-loop GNC-Quant paper-trading pod and Prometheus exporter.",
    )
    parser.add_argument(
        "--strategy",
        choices=["kalman", "onnx", "ensemble", "buy_hold"],
        default="kalman",
        help="Guidance strategy to run live (default: kalman).",
    )
    parser.add_argument(
        "--onnx-model",
        type=Path,
        default=None,
        help="Path to a single .onnx model file (e.g. universal_gnc_sequence.onnx).",
    )
    parser.add_argument(
        "--lgbm-model",
        type=Path,
        default=None,
        help="Path to universal LightGBM booster file (used by --strategy=ensemble).",
    )
    parser.add_argument(
        "--ensemble-state",
        type=Path,
        default=None,
        help="Optional JSON path to persist online Hedge meta-controller weights.",
    )
    parser.add_argument(
        "--model-version-file",
        type=Path,
        default=None,
        help="Optional path to champion_version.json for Prometheus model_version gauge.",
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=None,
        help="Directory of per-symbol *_gnc_sequence.onnx artifacts for --strategy=onnx.",
    )
    parser.add_argument(
        "--full-universe",
        action="store_true",
        help="Scan all ~13,500 Alpaca equities + crypto with Long/Flat/Short portfolio allocator.",
    )
    parser.add_argument(
        "--top-n-equities",
        type=int,
        default=50,
        help="Top liquid US equities selected by full-universe snapshot scan (default: 50).",
    )
    parser.add_argument(
        "--max-longs",
        type=int,
        default=6,
        help="Maximum simultaneous Long positions in portfolio allocator (default: 6).",
    )
    parser.add_argument(
        "--max-shorts",
        type=int,
        default=4,
        help="Maximum simultaneous Short equity positions in portfolio allocator (default: 4).",
    )
    parser.add_argument(
        "--entry-threshold",
        type=float,
        default=0.18,
        help="Minimum |signal| required to open Long or Short; below stays Flat (default: 0.18).",
    )
    parser.add_argument(
        "--max-position-weight",
        type=float,
        default=0.15,
        help="Max single-symbol weight in full-universe allocator (default: 0.15).",
    )
    parser.add_argument(
        "--max-gross",
        type=float,
        default=1.00,
        help="Hard portfolio gross exposure cap (default: 1.00).",
    )
    parser.add_argument(
        "--max-short-exposure",
        type=float,
        default=0.40,
        help="Hard portfolio total short book exposure cap (default: 0.40).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Explicit symbol list when --full-universe is not set.",
    )
    parser.add_argument("--timeframe", default="1Hour", help="Bar timeframe (default: 1Hour).")
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=300.0,
        help="Seconds between closed-loop control cycles (default: 300).",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.20,
        help="Controller low-pass command filter alpha in (0, 1] (default: 0.20).",
    )
    parser.add_argument(
        "--deadband",
        type=float,
        default=0.025,
        help="Controller rebalance hysteresis deadband delta (default: 0.025).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with Alpaca data & account reads, but do not submit real paper orders.",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run fully offline using deterministic synthetic market streams & simulated broker.",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional cycle cap before exiting cleanly (useful for smoke tests).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def _build_predictor(
    strategy_name: str,
    onnx_model: Path | None,
    onnx_dir: Path | None,
    lgbm_model: Path | None,
    ensemble_state: Path | None,
) -> tuple[SignalPredictor, str]:
    if strategy_name == "ensemble":
        experts: dict[str, SignalPredictor] = {
            "kalman_control": KalmanProportionalStrategy(),
        }
        if lgbm_model is not None and lgbm_model.exists():
            experts["universal_lgbm"] = UniversalLGBMPredictor(lgbm_model)
        if onnx_model is not None and onnx_model.exists():
            experts["universal_onnx"] = OnnxSequencePredictor(onnx_model)
        elif onnx_dir is not None and onnx_dir.exists():
            experts["universal_onnx"] = MultiSymbolOnnxPredictor(onnx_dir)
        cfg = AdaptiveEnsembleConfig(state_path=ensemble_state)
        priors = {
            "universal_lgbm": 0.45,
            "universal_onnx": 0.40,
            "kalman_control": 0.15,
        }
        return (
            AdaptiveEnsemblePredictor(experts=experts, config=cfg, initial_weights=priors),
            "adaptive_ensemble",
        )
    if strategy_name == "onnx":
        if onnx_dir is not None:
            return MultiSymbolOnnxPredictor(onnx_dir, fallback_model=onnx_model), "pytorch_onnx"
        if onnx_model is None:
            raise ValueError("--onnx-model or --onnx-dir is required when --strategy=onnx.")
        return OnnxSequencePredictor(onnx_model), "pytorch_onnx"
    if strategy_name == "buy_hold":
        return BuyHoldStrategy(), "buy_hold"
    return KalmanProportionalStrategy(), "kalman_control"


def main(argv: list[str] | None = None) -> int:
    # Prevent indefinite blocking on dropped Wi-Fi / upstream HTTP sockets
    socket.setdefaulttimeout(30.0)
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("gnc_quant")

    settings = Settings()
    symbols = (
        tuple(s.strip().upper() for s in args.symbols)
        if args.symbols
        else (*settings.equity_symbols, *settings.crypto_symbols)
    )
    predictor, strategy_label = _build_predictor(
        args.strategy,
        args.onnx_model,
        args.onnx_dir,
        args.lgbm_model,
        args.ensemble_state,
    )

    safety = BrokerSafetyConfig(
        stop_loss_pct=settings.risk_envelope().stop_loss_pct,
        dry_run=args.dry_run,
    )
    ctrl_cfg = ControllerConfig.from_risk_envelope(
        settings.risk_envelope(),
        allow_short=args.full_universe,
        signal_ema_alpha=args.ema_alpha,
        min_rebalance_delta=args.deadband,
    )

    allocator: CrossSectionalPortfolioAllocator | None = None
    if args.full_universe:
        allocator = CrossSectionalPortfolioAllocator(
            AllocatorConfig(
                max_long_positions=args.max_longs,
                max_short_positions=args.max_shorts,
                entry_threshold=args.entry_threshold,
                max_position_weight=args.max_position_weight,
                max_gross_exposure=args.max_gross,
                max_short_exposure=args.max_short_exposure,
                target_annual_vol=settings.target_annual_vol,
            )
        )

    broker: PaperBroker
    bar_provider = None
    batch_bar_provider = None
    universe_provider = None

    if args.simulate:
        broker = SimulatedPaperBroker(initial_cash=100_000.0, safety=safety)
        synthetic_cache: dict[str, pd.DataFrame] = {
            sym: generate_synthetic_bars(symbol=sym, seed=42 + idx)[0]
            for idx, sym in enumerate(symbols)
        }
        step_cursor: dict[str, int] = {sym: 120 for sym in symbols}

        def _sim_provider(sym: str) -> pd.DataFrame:
            df = synthetic_cache[sym]
            end_idx = min(step_cursor[sym], len(df))
            step_cursor[sym] = min(end_idx + 1, len(df))
            return df.iloc[:end_idx].copy()

        bar_provider = _sim_provider
        logger.info("Starting GNC-Quant in OFFLINE SIMULATION mode (symbols=%s)", symbols)
    else:
        broker = AlpacaPaperBroker.from_settings(settings, safety=safety)
        fetcher = AlpacaHistoricalFetcher.from_settings(settings)

        if args.full_universe:
            screener = AlpacaUniverseScreener.from_settings(
                settings,
                config=UniverseScreenerConfig(top_n_equities=args.top_n_equities),
            )
            universe_provider = screener.get_universe

            def _batch_provider(syms: tuple[str, ...]) -> dict[str, pd.DataFrame]:
                return fetcher.fetch_bars_batch(
                    symbols=syms,
                    timeframe=args.timeframe,
                    days=30,
                    chunk_size=25,
                )

            batch_bar_provider = _batch_provider
            logger.info(
                "Starting GNC-Quant in FULL-UNIVERSE ALPACA PAPER mode "
                "(dry_run=%s, top_n_equities=%d, Long/Flat/Short allocator active)",
                args.dry_run,
                args.top_n_equities,
            )
        else:

            def _single_provider(sym: str) -> pd.DataFrame:
                return fetcher.fetch_bars(
                    symbol=sym,
                    timeframe=args.timeframe,
                    days=30,
                )

            bar_provider = _single_provider
            logger.info(
                "Starting GNC-Quant in ALPACA PAPER mode (dry_run=%s, symbols=%s)",
                args.dry_run,
                symbols,
            )

    metrics = TelemetryMetrics()
    if args.model_version_file is not None and args.model_version_file.exists():
        try:
            ver_payload = json.loads(args.model_version_file.read_text(encoding="utf-8"))
            metrics.record_model_version(int(ver_payload.get("version", 1)))
        except Exception:
            logger.warning("Could not parse model version file %s", args.model_version_file)
    if isinstance(predictor, AdaptiveEnsemblePredictor):
        metrics.record_ensemble(predictor.weights, predictor.scores)
    watchdog_sec = None if args.simulate else max(1200.0, args.poll_seconds * 4.0)
    server = TelemetryServer(
        metrics=metrics,
        host=settings.metrics_host,
        port=settings.metrics_port,
        mode=settings.trading_mode,
        watchdog_timeout_seconds=watchdog_sec,
    )
    loop = PaperTradingLoop(
        broker=broker,
        bar_provider=bar_provider,
        batch_bar_provider=batch_bar_provider,
        universe_provider=universe_provider,
        allocator=allocator,
        predictor=predictor,
        metrics=metrics,
        loop_config=LoopConfig(
            symbols=symbols,
            timeframe=args.timeframe,
            poll_interval_seconds=args.poll_seconds,
            strategy_name=strategy_label,
        ),
        controller_config=ctrl_cfg,
    )

    logger.info(
        "Prometheus ground station listening on http://%s:%d/metrics",
        settings.metrics_host,
        settings.metrics_port,
    )
    completed = loop.run_forever(telemetry_server=server, max_cycles=args.max_cycles)
    logger.info("GNC-Quant shut down cleanly after %d cycle(s).", completed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
