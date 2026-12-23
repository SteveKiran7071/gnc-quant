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
    AlpacaNewsSentimentSensor,
    AlpacaUniverseScreener,
    NewsSentimentConfig,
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
from gnc_quant.telemetry import (
    NtfyConfig,
    NtfyNotifier,
    TelemetryMetrics,
    TelemetryServer,
    TradeAuditLogger,
)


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
        "--exit-threshold",
        type=float,
        default=0.10,
        help="Schmitt-trigger exit floor for open equity positions (default: 0.10).",
    )
    parser.add_argument(
        "--min-hold-minutes",
        type=float,
        default=55.0,
        help="Minimum hold cooldown in minutes between voluntary trades per symbol (default: 55).",
    )
    parser.add_argument(
        "--completed-bars-only",
        action="store_true",
        help="Compute features only on completed bars and rebalance signals once per bar close.",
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
        "--shared-models-dir",
        type=Path,
        default=None,
        help="Optional PVC directory checked first for newly promoted Champion artifacts.",
    )
    parser.add_argument(
        "--audit-log",
        type=Path,
        default=None,
        help="Optional append-only JSONL path for persistent order & cycle audit logging.",
    )
    parser.add_argument(
        "--crypto-entry-threshold",
        type=float,
        default=0.26,
        help="Higher minimum |signal| for 24/7 crypto to offset wider spreads (default: 0.26).",
    )
    parser.add_argument(
        "--max-pair-corr",
        type=float,
        default=0.78,
        help="Pairwise correlation threshold for portfolio diversification guard (default: 0.78).",
    )
    parser.add_argument(
        "--news-sentiment",
        action="store_true",
        help="Enable free Alpaca News API recency-weighted sentiment tilt (+/-0.10 max).",
    )
    parser.add_argument(
        "--news-max-tilt",
        type=float,
        default=0.10,
        help="Max additive news sentiment tilt applied to guidance signal (default: 0.10).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with Alpaca data & account reads, but do not submit real orders.",
    )
    parser.add_argument(
        "--pdt-guard",
        action="store_true",
        help="Block same-day voluntary equity exits on sub-$25k Margin accounts (PDT rule).",
    )
    parser.add_argument(
        "--cash-settlement-guard",
        action="store_true",
        help="Only buy US equities using settled cash (prevents Cash-account GFVs).",
    )
    parser.add_argument(
        "--min-equity-floor",
        type=float,
        default=None,
        help="Hard all-time USD equity floor; flattens & halts trading if equity drops below it.",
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
    # Prefer newly promoted Champion artifacts from shared PVC dir if present
    onnx_model_path = args.onnx_model
    lgbm_model_path = args.lgbm_model
    ver_file_path = args.model_version_file
    if args.shared_models_dir is not None and args.shared_models_dir.exists():
        cand_onnx = args.shared_models_dir / "universal_gnc_sequence.onnx"
        cand_lgbm = args.shared_models_dir / "universal_gnc_lgbm.txt"
        cand_ver = args.shared_models_dir / "champion_version.json"
        if cand_onnx.exists():
            onnx_model_path = cand_onnx
        if cand_lgbm.exists():
            lgbm_model_path = cand_lgbm
        if cand_ver.exists():
            ver_file_path = cand_ver

    predictor, strategy_label = _build_predictor(
        args.strategy,
        onnx_model_path,
        args.onnx_dir,
        lgbm_model_path,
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
                exit_threshold=args.exit_threshold,
                crypto_entry_threshold=args.crypto_entry_threshold,
                max_position_weight=args.max_position_weight,
                max_gross_exposure=args.max_gross,
                max_short_exposure=args.max_short_exposure,
                target_annual_vol=settings.target_annual_vol,
                max_pair_correlation=args.max_pair_corr,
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
            mode_banner = "LIVE REAL-MONEY" if settings.trading_mode == "live" else "PAPER"
            logger.info(
                "Starting GNC-Quant in FULL-UNIVERSE ALPACA %s mode "
                "(dry_run=%s, top_n_equities=%d, Long/Flat/Short allocator active)",
                mode_banner,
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
            mode_banner = "LIVE REAL-MONEY" if settings.trading_mode == "live" else "PAPER"
            logger.info(
                "Starting GNC-Quant in ALPACA %s mode (dry_run=%s, symbols=%s)",
                mode_banner,
                args.dry_run,
                symbols,
            )

    metrics = TelemetryMetrics()
    model_version = 1
    if ver_file_path is not None and ver_file_path.exists():
        try:
            ver_payload = json.loads(ver_file_path.read_text(encoding="utf-8"))
            model_version = int(ver_payload.get("version", 1))
            metrics.record_model_version(model_version)
        except Exception:
            logger.warning("Could not parse model version file %s", ver_file_path)
    if isinstance(predictor, AdaptiveEnsemblePredictor):
        metrics.record_ensemble(predictor.weights, predictor.scores)

    notifier: NtfyNotifier | None = None
    if not args.simulate and settings.ntfy_topic.get_secret_value().strip():
        notifier = NtfyNotifier(
            NtfyConfig(
                topic=settings.ntfy_topic.get_secret_value(),
                server_url=settings.ntfy_server_url,
                rebalance_priority=settings.ntfy_rebalance_priority,
            )
        )
        notifier.notify_startup(
            mode="full-universe" if args.full_universe else "standard",
            monitored=args.top_n_equities + 33 if args.full_universe else len(symbols),
            model_version=model_version,
        )
    audit_logger = TradeAuditLogger(args.audit_log) if args.audit_log is not None else None

    sentiment_provider = None
    if args.news_sentiment and not args.simulate:
        news_sensor = AlpacaNewsSentimentSensor.from_settings(
            settings,
            config=NewsSentimentConfig(max_tilt=args.news_max_tilt),
        )
        sentiment_provider = news_sensor.get_scores
        logger.info("Alpaca News Sentiment sensor enabled (max_tilt=+/-%.2f).", args.news_max_tilt)

    # Live Champion hot-reload hook watching shared PVC models directory
    active_version_box = [model_version]

    def _check_champion_hot_reload() -> SignalPredictor | None:
        if args.shared_models_dir is None or not args.shared_models_dir.exists():
            return None
        cand_ver = args.shared_models_dir / "champion_version.json"
        if not cand_ver.exists():
            return None
        payload = json.loads(cand_ver.read_text(encoding="utf-8"))
        new_ver = int(payload.get("version", 0))
        if new_ver <= active_version_box[0]:
            return None
        cand_onnx = args.shared_models_dir / "universal_gnc_sequence.onnx"
        cand_lgbm = args.shared_models_dir / "universal_gnc_lgbm.txt"
        if not cand_onnx.exists() or not cand_lgbm.exists():
            return None
        reloaded, _ = _build_predictor(
            args.strategy,
            cand_onnx,
            args.onnx_dir,
            cand_lgbm,
            args.ensemble_state,
        )
        active_version_box[0] = new_ver
        metrics.record_model_version(new_ver)
        logger.info(
            "Hot-reloaded newly promoted Champion v%d from %s!",
            new_ver,
            args.shared_models_dir,
        )
        return reloaded

    watchdog_sec = None if args.simulate else max(1200.0, args.poll_seconds * 4.0)
    server = TelemetryServer(
        metrics=metrics,
        host=settings.metrics_host,
        port=settings.metrics_port,
        mode=settings.trading_mode,
        watchdog_timeout_seconds=watchdog_sec,
    )
    eff_equity_floor = (
        max(0.0, float(args.min_equity_floor))
        if args.min_equity_floor is not None
        else settings.min_equity_floor_usd
    )
    loop = PaperTradingLoop(
        broker=broker,
        bar_provider=bar_provider,
        batch_bar_provider=batch_bar_provider,
        universe_provider=universe_provider,
        allocator=allocator,
        predictor=predictor,
        metrics=metrics,
        notifier=notifier,
        audit_logger=audit_logger,
        sentiment_provider=sentiment_provider,
        news_max_tilt=args.news_max_tilt,
        model_reload_hook=(
            _check_champion_hot_reload if args.shared_models_dir is not None else None
        ),
        loop_config=LoopConfig(
            symbols=symbols,
            timeframe=args.timeframe,
            poll_interval_seconds=args.poll_seconds,
            strategy_name=strategy_label,
            min_hold_seconds=0.0 if args.simulate else max(0.0, args.min_hold_minutes * 60.0),
            completed_bars_only=(args.completed_bars_only and not args.simulate),
            pdt_guard=args.pdt_guard,
            cash_settlement_guard=args.cash_settlement_guard,
            account_type=settings.account_type,
            min_equity_floor_usd=eff_equity_floor,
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
