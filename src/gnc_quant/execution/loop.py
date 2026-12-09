"""Closed-loop live paper-trading execution runner with Prometheus telemetry."""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from gnc_quant.control import ClosedLoopRiskController, ControlAction, ControllerConfig
from gnc_quant.estimation import KalmanConfig, build_multi_asset_features
from gnc_quant.execution.broker import OrderReceipt, PaperBroker, SimulatedPaperBroker
from gnc_quant.telemetry import TelemetryMetrics, TelemetryServer

logger = logging.getLogger(__name__)


class SignalPredictor(Protocol):
    """Minimal causal guidance interface satisfied by all strategies and OnnxSequencePredictor."""

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray: ...


class LoopConfig(BaseModel):
    """Scheduling and bar-window configuration for the live GNC trading loop."""

    symbols: tuple[str, ...] = ("SPY", "QQQ", "BTC/USD", "ETH/USD")
    timeframe: str = "1Hour"
    lookback_days: int = Field(default=30, ge=3, le=365)
    poll_interval_seconds: float = Field(default=300.0, ge=0.05)
    strategy_name: str = "kalman_control"
    context_bars: int = Field(default=64, ge=8)


@dataclass(frozen=True)
class SymbolCycleResult:
    """Telemetry record for one symbol within a single GNC loop cycle."""

    symbol: str
    price: float
    kf_price: float
    raw_signal: float
    action: ControlAction
    inference_ms: float
    receipt: OrderReceipt | None


class PaperTradingLoop:
    """Orchestrates Navigation -> Guidance -> Control -> Actuation -> Telemetry."""

    def __init__(
        self,
        broker: PaperBroker,
        bar_provider: Callable[[str], pd.DataFrame],
        predictor: SignalPredictor,
        metrics: TelemetryMetrics | None = None,
        loop_config: LoopConfig | None = None,
        controller_config: ControllerConfig | None = None,
        kalman_config: KalmanConfig | None = None,
    ) -> None:
        self.broker = broker
        self.bar_provider = bar_provider
        self.predictor = predictor
        self.metrics = metrics or TelemetryMetrics()
        self.config = loop_config or LoopConfig()
        self.controller_config = controller_config or ControllerConfig()
        self.kalman_config = kalman_config or KalmanConfig()

        self._controllers: dict[str, ClosedLoopRiskController] = {
            sym.strip().upper(): ClosedLoopRiskController(self.controller_config)
            for sym in self.config.symbols
        }
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        """Signal the continuous loop to exit cleanly after the active cycle."""
        self._stop_event.set()

    def run_once(self) -> list[SymbolCycleResult]:
        """Execute one full closed-loop GNC pass across all configured symbols."""
        cycle_results: list[SymbolCycleResult] = []
        had_error = False

        try:
            acct = self.broker.get_account()
            self.metrics.record_account(equity=acct.equity, cash=acct.cash)
        except Exception:
            logger.exception("Failed to query paper broker account.")
            self.metrics.record_cycle(status="error")
            raise

        # 0. Collect latest bars across the entire stock + crypto universe for cross-asset fusion
        bars_by_symbol: dict[str, pd.DataFrame] = {}
        for raw_sym in self.config.symbols:
            sym = raw_sym.strip().upper()
            try:
                bars_df = self.bar_provider(sym)
                if bars_df.empty:
                    logger.warning("No bars returned for %s; skipping cycle.", sym)
                    continue
                bars_by_symbol[sym] = bars_df
            except Exception:
                had_error = True
                logger.exception("Error fetching bars for %s in GNC loop.", sym)

        # 1. Navigation + Cross-Asset Sensor Fusion across all fetched symbols
        fused_features = build_multi_asset_features(
            bars_by_symbol=bars_by_symbol,
            kalman_config=self.kalman_config,
            timeframe=self.config.timeframe,
        )

        for sym, bars_df in bars_by_symbol.items():
            try:
                latest_price = float(bars_df["close"].iloc[-1])
                latest_ts = pd.Timestamp(bars_df["timestamp"].iloc[-1])
                if isinstance(self.broker, SimulatedPaperBroker):
                    self.broker.update_market_price(sym, latest_price)

                # Refresh account & current position weight for feedback
                acct = self.broker.get_account()
                pos = self.broker.get_position(sym)
                current_weight = (
                    (pos.market_value / acct.equity)
                    if (pos is not None and acct.equity > 0.0)
                    else 0.0
                )

                features_df = fused_features[sym]
                latest_row = features_df.iloc[-1]
                self.metrics.record_navigation(
                    symbol=sym,
                    price=latest_price,
                    kf_price=float(latest_row["kf_price"]),
                    kf_velocity=float(latest_row["kf_velocity"]),
                    kf_trend_snr=float(latest_row["kf_trend_snr"]),
                    kf_nis=float(latest_row["kf_nis"]),
                    kf_annual_vol=float(latest_row["kf_annual_vol"]),
                )

                # 2. Guidance: compute bounded conviction signal and measure latency
                test_slice = features_df.iloc[-1:]
                ctx_slice = features_df.iloc[-(self.config.context_bars + 1) : -1]
                t0 = time.perf_counter()
                sigs = self.predictor.predict_signals(test_slice, context_df=ctx_slice)
                inf_ms = (time.perf_counter() - t0) * 1000.0
                raw_signal = float(sigs[-1]) if len(sigs) > 0 else 0.0
                self.metrics.inference_latency_ms.labels(
                    strategy=self.config.strategy_name
                ).observe(inf_ms)

                # 3. Control & Safety Envelope: sync controller with actual weight & compute target
                ctrl = self._controllers.setdefault(
                    sym,
                    ClosedLoopRiskController(self.controller_config),
                )
                action = ctrl.step(
                    raw_signal=raw_signal,
                    annual_vol=float(latest_row["kf_annual_vol"]),
                    equity=acct.equity,
                    price=latest_price,
                    timestamp=latest_ts,
                )

                self.metrics.record_control(
                    symbol=sym,
                    strategy=self.config.strategy_name,
                    raw_signal=action.raw_signal,
                    current_weight=current_weight,
                    target_weight=action.target_weight,
                    daily_drawdown=action.daily_drawdown,
                    kill_switch_active=action.kill_switch_active,
                )

                # 4. Actuation: submit paper order (or emergency flatten) through safety guards
                receipt = self.broker.rebalance_to_weight(
                    symbol=sym,
                    target_weight=action.target_weight,
                    price=latest_price,
                    equity=acct.equity,
                    emergency_flatten=action.kill_switch_active or action.stop_loss_triggered,
                )
                if receipt is not None:
                    self.metrics.record_order(
                        symbol=sym,
                        side=receipt.side,
                        order_class=receipt.order_class,
                        status=receipt.status,
                    )

                cycle_results.append(
                    SymbolCycleResult(
                        symbol=sym,
                        price=latest_price,
                        kf_price=float(latest_row["kf_price"]),
                        raw_signal=action.raw_signal,
                        action=action,
                        inference_ms=inf_ms,
                        receipt=receipt,
                    )
                )
            except Exception:
                had_error = True
                logger.exception("Error processing symbol %s in GNC loop.", sym)

        # Refresh post-trade account snapshot for telemetry
        acct_after = self.broker.get_account()
        self.metrics.record_account(equity=acct_after.equity, cash=acct_after.cash)
        self.metrics.record_cycle(status="error" if had_error else "ok")
        return cycle_results

    def run_forever(
        self,
        telemetry_server: TelemetryServer | None = None,
        max_cycles: int | None = None,
        install_signal_handlers: bool = True,
    ) -> int:
        """Start the telemetry server and run the GNC control loop until stopped."""
        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: self.request_stop())

        if telemetry_server is not None:
            telemetry_server.start()

        cycles = 0
        try:
            while not self._stop_event.is_set():
                self.run_once()
                cycles += 1
                if max_cycles is not None and cycles >= max_cycles:
                    break
                self._stop_event.wait(timeout=self.config.poll_interval_seconds)
        finally:
            if telemetry_server is not None:
                telemetry_server.stop()
        return cycles
