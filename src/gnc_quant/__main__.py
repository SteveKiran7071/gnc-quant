"""Runtime entrypoint for ``python -m gnc_quant`` (local or Kubernetes k3s pod)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from gnc_quant.config import Settings
from gnc_quant.control import ControllerConfig
from gnc_quant.data import AlpacaHistoricalFetcher, generate_synthetic_bars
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
    BuyHoldStrategy,
    KalmanProportionalStrategy,
    OnnxSequencePredictor,
)
from gnc_quant.telemetry import TelemetryMetrics, TelemetryServer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gnc-quant",
        description="Run the closed-loop GNC-Quant paper-trading pod and Prometheus exporter.",
    )
    parser.add_argument(
        "--strategy",
        choices=["kalman", "onnx", "buy_hold"],
        default="kalman",
        help="Guidance strategy to run live (default: kalman).",
    )
    parser.add_argument(
        "--onnx-model",
        type=Path,
        default=None,
        help="Path to exported .onnx model artifact (required when --strategy=onnx).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Symbols to trade (defaults to Settings equity + crypto universe).",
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
        default=0.15,
        help="Controller low-pass command filter alpha in (0, 1] (default: 0.15).",
    )
    parser.add_argument(
        "--deadband",
        type=float,
        default=0.03,
        help="Controller rebalance hysteresis deadband delta (default: 0.03).",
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


def _build_predictor(strategy_name: str, onnx_model: Path | None) -> tuple[SignalPredictor, str]:
    if strategy_name == "onnx":
        if onnx_model is None:
            raise ValueError("--onnx-model path is required when --strategy=onnx.")
        return OnnxSequencePredictor(onnx_model), "pytorch_onnx"
    if strategy_name == "buy_hold":
        return BuyHoldStrategy(), "buy_hold"
    return KalmanProportionalStrategy(), "kalman_control"


def main(argv: list[str] | None = None) -> int:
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
    predictor, strategy_label = _build_predictor(args.strategy, args.onnx_model)

    safety = BrokerSafetyConfig(
        stop_loss_pct=settings.risk_envelope().stop_loss_pct,
        dry_run=args.dry_run,
    )
    ctrl_cfg = ControllerConfig.from_risk_envelope(
        settings.risk_envelope(),
        allow_short=False,
        signal_ema_alpha=args.ema_alpha,
        min_rebalance_delta=args.deadband,
    )

    broker: PaperBroker
    if args.simulate:
        broker = SimulatedPaperBroker(initial_cash=100_000.0, safety=safety)
        synthetic_cache: dict[str, pd.DataFrame] = {
            sym: generate_synthetic_bars(symbol=sym, seed=42 + idx)[0]
            for idx, sym in enumerate(symbols)
        }
        step_cursor: dict[str, int] = {sym: 120 for sym in symbols}

        def bar_provider(sym: str) -> pd.DataFrame:
            df = synthetic_cache[sym]
            end_idx = min(step_cursor[sym], len(df))
            step_cursor[sym] = min(end_idx + 1, len(df))
            return df.iloc[:end_idx].copy()

        logger.info("Starting GNC-Quant in OFFLINE SIMULATION mode (symbols=%s)", symbols)
    else:
        broker = AlpacaPaperBroker.from_settings(settings, safety=safety)
        fetcher = AlpacaHistoricalFetcher.from_settings(settings)

        def bar_provider(sym: str) -> pd.DataFrame:
            return fetcher.fetch_bars(
                symbol=sym,
                timeframe=args.timeframe,
                days=30,
            )

        logger.info(
            "Starting GNC-Quant in ALPACA PAPER mode (dry_run=%s, symbols=%s)",
            args.dry_run,
            symbols,
        )

    metrics = TelemetryMetrics()
    server = TelemetryServer(
        metrics=metrics,
        host=settings.metrics_host,
        port=settings.metrics_port,
        mode=settings.trading_mode,
    )
    loop = PaperTradingLoop(
        broker=broker,
        bar_provider=bar_provider,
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
