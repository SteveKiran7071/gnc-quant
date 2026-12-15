"""Closed-loop live paper-trading execution runner with full-universe Long/Flat/Short support."""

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

from gnc_quant.control import (
    AssetCandidate,
    ClosedLoopRiskController,
    ControlAction,
    ControllerConfig,
    CrossSectionalPortfolioAllocator,
    DirectionCall,
)
from gnc_quant.data import ScreenedUniverse, is_crypto_symbol
from gnc_quant.estimation import KalmanConfig, build_multi_asset_features
from gnc_quant.execution.broker import OrderReceipt, PaperBroker, SimulatedPaperBroker
from gnc_quant.models.ensemble import AdaptiveEnsemblePredictor
from gnc_quant.telemetry import TelemetryMetrics, TelemetryServer

logger = logging.getLogger(__name__)

ANCHOR_SENSORS: tuple[str, ...] = ("SPY", "QQQ", "NVDA", "BTC/USD", "ETH/USD")


class SignalPredictor(Protocol):
    """Minimal causal guidance interface satisfied by all strategies and ONNX predictors."""

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray: ...


class LoopConfig(BaseModel):
    """Scheduling and bar-window configuration for the live GNC trading loop."""

    symbols: tuple[str, ...] = ("SPY", "QQQ", "NVDA", "BTC/USD", "ETH/USD")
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
    direction: DirectionCall = "flat"


class PaperTradingLoop:
    """Orchestrates Navigation -> Cross-Asset Fusion -> Guidance -> Allocator -> Actuation."""

    def __init__(
        self,
        broker: PaperBroker,
        bar_provider: Callable[[str], pd.DataFrame] | None = None,
        predictor: SignalPredictor | None = None,
        metrics: TelemetryMetrics | None = None,
        loop_config: LoopConfig | None = None,
        controller_config: ControllerConfig | None = None,
        kalman_config: KalmanConfig | None = None,
        batch_bar_provider: Callable[[tuple[str, ...]], dict[str, pd.DataFrame]] | None = None,
        universe_provider: Callable[[], ScreenedUniverse] | None = None,
        allocator: CrossSectionalPortfolioAllocator | None = None,
    ) -> None:
        if bar_provider is None and batch_bar_provider is None:
            raise ValueError("Provide either bar_provider or batch_bar_provider.")
        if predictor is None:
            raise ValueError("A SignalPredictor must be provided.")

        self.broker = broker
        self.bar_provider = bar_provider
        self.batch_bar_provider = batch_bar_provider
        self.universe_provider = universe_provider
        self.allocator = allocator
        self.predictor = predictor
        self.metrics = metrics or TelemetryMetrics()
        self.config = loop_config or LoopConfig()
        self.controller_config = controller_config or ControllerConfig()
        self.kalman_config = kalman_config or KalmanConfig()

        self._controllers: dict[str, ClosedLoopRiskController] = {}
        self._ema_signals: dict[str, float] = {}
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        """Signal the continuous loop to exit cleanly after the active cycle."""
        self._stop_event.set()

    def _fetch_bars_for_symbols(
        self, symbols: tuple[str, ...]
    ) -> tuple[dict[str, pd.DataFrame], bool]:
        had_error = False
        if self.batch_bar_provider is not None:
            try:
                return self.batch_bar_provider(symbols), False
            except Exception:
                logger.exception("Batch bar fetch failed.")
                return {}, True

        assert self.bar_provider is not None
        bars_by_symbol: dict[str, pd.DataFrame] = {}
        for raw_sym in symbols:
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
        return bars_by_symbol, had_error

    def _smooth_signal(self, symbol: str, raw_signal: float) -> float:
        alpha = self.controller_config.signal_ema_alpha
        clipped = float(np.clip(raw_signal, -1.0, 1.0)) if np.isfinite(raw_signal) else 0.0
        if symbol not in self._ema_signals or alpha >= 1.0:
            self._ema_signals[symbol] = clipped
        else:
            self._ema_signals[symbol] = (alpha * clipped) + (
                (1.0 - alpha) * self._ema_signals[symbol]
            )
        return self._ema_signals[symbol]

    def run_once(self) -> list[SymbolCycleResult]:
        """Execute one full closed-loop GNC pass across the active or full-screened universe."""
        cycle_results: list[SymbolCycleResult] = []
        had_error = False

        try:
            acct = self.broker.get_account()
            self.metrics.record_account(equity=acct.equity, cash=acct.cash)
        except Exception:
            logger.exception("Failed to query paper broker account.")
            self.metrics.record_cycle(status="error")
            raise

        # 0. Determine active symbols & shortability from ScreenedUniverse or static LoopConfig
        open_positions = {p.symbol: p for p in self.broker.get_all_positions()}
        shortable_symbols: frozenset[str] = frozenset()

        if self.universe_provider is not None:
            universe = self.universe_provider()
            shortable_symbols = universe.shortable_symbols
            active_symbols = list(universe.all_symbols)
            # Ensure any existing open position is still monitored so it can be managed/closed
            for held_sym in open_positions:
                if held_sym not in active_symbols:
                    active_symbols.append(held_sym)
            symbols_tuple = tuple(active_symbols)
        else:
            symbols_tuple = tuple(s.strip().upper() for s in self.config.symbols)
            if self.controller_config.allow_short:
                shortable_symbols = frozenset(s for s in symbols_tuple if not is_crypto_symbol(s))

        # 1. Fetch bars in batch & run O(N) anchor-fused Navigation across all symbols
        bars_by_symbol, fetch_err = self._fetch_bars_for_symbols(symbols_tuple)
        had_error = had_error or fetch_err

        anchor_arg = ANCHOR_SENSORS if len(bars_by_symbol) > 8 else None
        fused_features = build_multi_asset_features(
            bars_by_symbol=bars_by_symbol,
            kalman_config=self.kalman_config,
            timeframe=self.config.timeframe,
            anchor_symbols=anchor_arg,
        )

        # 1b. Online Adaptive Meta-Controller feedback: update expert weights strictly causally
        # from realized returns since the previous cycle BEFORE scoring new signals.
        if isinstance(self.predictor, AdaptiveEnsemblePredictor):
            latest_px = {
                sym: float(df["close"].iloc[-1])
                for sym, df in bars_by_symbol.items()
                if not df.empty
            }
            latest_vol = {
                sym: float(fdf["kf_innovation_std"].iloc[-1])
                for sym, fdf in fused_features.items()
                if not fdf.empty and "kf_innovation_std" in fdf.columns
            }
            self.predictor.update_with_realized_outcomes(latest_px, latest_vol)
            self.metrics.record_ensemble(self.predictor.weights, self.predictor.scores)

        # 2. Guidance: score every symbol and apply causal low-pass command smoothing
        scored: dict[str, tuple[pd.Series, float, float, float, float, pd.Timestamp]] = {}
        for sym, bars_df in bars_by_symbol.items():
            if sym not in fused_features or fused_features[sym].empty:
                continue
            try:
                latest_price = float(bars_df["close"].iloc[-1])
                latest_ts = pd.Timestamp(bars_df["timestamp"].iloc[-1])
                if isinstance(self.broker, SimulatedPaperBroker):
                    self.broker.update_market_price(sym, latest_price)

                feat_df = fused_features[sym]
                latest_row = feat_df.iloc[-1]
                test_slice = feat_df.iloc[-1:]
                ctx_slice = feat_df.iloc[-(self.config.context_bars + 1) : -1]

                t0 = time.perf_counter()
                sigs = self.predictor.predict_signals(test_slice, context_df=ctx_slice)
                inf_ms = (time.perf_counter() - t0) * 1000.0
                raw_signal = float(sigs[-1]) if len(sigs) > 0 else 0.0
                self.metrics.inference_latency_ms.labels(
                    strategy=self.config.strategy_name
                ).observe(inf_ms)

                filt_signal = self._smooth_signal(sym, raw_signal)
                scored[sym] = (latest_row, latest_price, raw_signal, filt_signal, inf_ms, latest_ts)
            except Exception:
                had_error = True
                logger.exception("Error scoring symbol %s in GNC loop.", sym)

        # 3. Portfolio-Level Automated Long / Flat / Short Allocation (when allocator is enabled)
        alloc_decisions = None
        if self.allocator is not None:
            min_short_eq = getattr(
                getattr(self.broker, "safety", None), "min_short_equity_usd", 2_000.0
            )
            margin_short_ok = acct.equity >= float(min_short_eq)
            candidates = [
                AssetCandidate(
                    symbol=sym,
                    raw_signal=filt_sig,
                    annual_vol=float(row["kf_annual_vol"]),
                    is_shortable=(
                        margin_short_ok and sym in shortable_symbols and not is_crypto_symbol(sym)
                    ),
                )
                for sym, (row, _px, _raw, filt_sig, _ms, _ts) in scored.items()
            ]
            alloc_decisions = self.allocator.allocate(candidates)

        # 4. Compute Control Actions first, then execute in TWO PHASES:
        #    Phase A (risk-reducing: exits, flips, trims) -> frees buying power first
        #    Phase B (risk-increasing: new entries, scale-ups)
        acct = self.broker.get_account()
        open_positions = {p.symbol: p for p in self.broker.get_all_positions()}
        equity_market_open = self.broker.is_equity_market_open()
        open_working_symbols = self.broker.get_open_working_order_symbols()

        long_exp = 0.0
        short_exp = 0.0
        n_longs = 0
        n_shorts = 0
        orders_sent = 0
        anchor_set = set(ANCHOR_SENSORS)

        planned: list[
            tuple[
                int,
                str,
                pd.Series,
                float,
                float,
                float,
                float,
                float,
                ControlAction,
                DirectionCall,
                bool,
                object,
            ]
        ] = []

        for sym, (
            latest_row,
            latest_price,
            raw_signal,
            filt_sig,
            inf_ms,
            latest_ts,
        ) in scored.items():
            try:
                pos = open_positions.get(sym)
                current_weight = (
                    (pos.market_value / acct.equity)
                    if (pos is not None and acct.equity > 0.0)
                    else 0.0
                )

                if alloc_decisions is not None:
                    dec = alloc_decisions[sym]
                    direction: DirectionCall = dec.direction
                    ctrl_cfg = self.controller_config.model_copy(
                        update={
                            "allow_short": True,
                            "signal_ema_alpha": 1.0,
                            "max_position_weight": self.allocator.config.max_position_weight,
                            "target_annual_vol": 1.0,
                            "vol_floor": 1.0,
                        }
                    )
                    ctrl = self._controllers.setdefault(sym, ClosedLoopRiskController(ctrl_cfg))
                    # Pass dec.target_weight directly (vol_scalar=1.0) so allocator's gross & short
                    # caps are preserved verbatim while daily drawdown & stop-loss still guard it.
                    action = ctrl.step(
                        raw_signal=dec.target_weight,
                        annual_vol=1.0,
                        equity=acct.equity,
                        price=latest_price,
                        timestamp=latest_ts,
                    )
                    final_target = (
                        0.0
                        if (
                            dec.direction == "flat"
                            or action.kill_switch_active
                            or action.stop_loss_triggered
                        )
                        else action.target_weight
                    )
                    action = ControlAction(
                        raw_signal=raw_signal,
                        filtered_signal=filt_sig,
                        vol_scaled_weight=dec.target_weight,
                        target_weight=final_target,
                        applied_delta=final_target - current_weight,
                        daily_drawdown=action.daily_drawdown,
                        kill_switch_active=action.kill_switch_active,
                        stop_loss_triggered=action.stop_loss_triggered,
                    )
                else:
                    ctrl = self._controllers.setdefault(
                        sym, ClosedLoopRiskController(self.controller_config)
                    )
                    action = ctrl.step(
                        raw_signal=raw_signal,
                        annual_vol=float(latest_row["kf_annual_vol"]),
                        equity=acct.equity,
                        price=latest_price,
                        timestamp=latest_ts,
                    )
                    direction = (
                        "long"
                        if action.target_weight > 1e-6
                        else ("short" if action.target_weight < -1e-6 else "flat")
                    )

                if action.target_weight > 1e-6:
                    long_exp += action.target_weight
                    n_longs += 1
                elif action.target_weight < -1e-6:
                    short_exp += abs(action.target_weight)
                    n_shorts += 1

                needs_trade = (
                    action.kill_switch_active
                    or action.stop_loss_triggered
                    or (pos is not None and abs(action.target_weight) < 1e-6)
                    or abs(action.target_weight - current_weight)
                    >= self.controller_config.min_rebalance_delta
                )

                # Priority 0 = Phase A (exits, emergency flattens, direction flips, trims)
                # Priority 1 = Phase B (new entries and position scale-ups)
                is_risk_reducing = (
                    action.kill_switch_active
                    or action.stop_loss_triggered
                    or (
                        pos is not None
                        and (
                            abs(action.target_weight) < abs(current_weight)
                            or np.sign(action.target_weight) != np.sign(current_weight)
                        )
                    )
                )
                phase = 0 if is_risk_reducing else 1
                planned.append(
                    (
                        phase,
                        sym,
                        latest_row,
                        latest_price,
                        raw_signal,
                        filt_sig,
                        inf_ms,
                        current_weight,
                        action,
                        direction,
                        needs_trade,
                        pos,
                    )
                )
            except Exception:
                had_error = True
                logger.exception("Error planning control action for %s in GNC loop.", sym)

        # Execute Phase A (exits/trims) strictly before Phase B (entries/adds)
        planned.sort(key=lambda item: item[0])
        phase_a_traded = False
        refreshed_for_phase_b = False

        for (
            phase,
            sym,
            latest_row,
            latest_price,
            raw_signal,
            _filt_sig,
            inf_ms,
            current_weight,
            action,
            direction,
            needs_trade,
            pos,
        ) in planned:
            try:
                if phase == 1 and phase_a_traded and not refreshed_for_phase_b:
                    acct = self.broker.get_account()
                    refreshed_for_phase_b = True

                is_crypto = is_crypto_symbol(sym)
                skip_reason: str | None = None
                receipt: OrderReceipt | None = None

                if needs_trade:
                    if not is_crypto and not equity_market_open:
                        skip_reason = "mkt_closed"
                    elif (
                        not (action.kill_switch_active or action.stop_loss_triggered)
                        and sym in open_working_symbols
                    ):
                        skip_reason = "in_flight"
                    else:
                        receipt = self.broker.rebalance_to_weight(
                            symbol=sym,
                            target_weight=action.target_weight,
                            price=latest_price,
                            equity=acct.equity,
                            emergency_flatten=action.kill_switch_active
                            or action.stop_loss_triggered,
                            equity_market_open=equity_market_open,
                            open_working_symbols=open_working_symbols,
                        )
                        if receipt is not None:
                            orders_sent += 1
                            open_working_symbols.add(sym)
                            if phase == 0:
                                phase_a_traded = True
                            self.metrics.record_order(
                                symbol=sym,
                                side=receipt.side,
                                order_class=receipt.order_class,
                                status=receipt.status,
                            )

                is_telemetry_symbol = (
                    len(scored) <= 10
                    or sym in anchor_set
                    or pos is not None
                    or abs(action.target_weight) > 1e-6
                    or receipt is not None
                )
                if is_telemetry_symbol:
                    self.metrics.record_navigation(
                        symbol=sym,
                        price=latest_price,
                        kf_price=float(latest_row["kf_price"]),
                        kf_velocity=float(latest_row["kf_velocity"]),
                        kf_trend_snr=float(latest_row["kf_trend_snr"]),
                        kf_nis=float(latest_row["kf_nis"]),
                        kf_annual_vol=float(latest_row["kf_annual_vol"]),
                    )
                    self.metrics.record_control(
                        symbol=sym,
                        strategy=self.config.strategy_name,
                        raw_signal=raw_signal,
                        current_weight=current_weight,
                        target_weight=action.target_weight,
                        daily_drawdown=action.daily_drawdown,
                        kill_switch_active=action.kill_switch_active,
                    )

                    if receipt is not None:
                        order_summary = (
                            f"{receipt.side.upper()} {receipt.qty:g} "
                            f"({receipt.order_class}/{receipt.status})"
                        )
                    elif skip_reason is not None:
                        order_summary = f"skip({skip_reason})"
                    else:
                        order_summary = "hold"
                    logger.info(
                        "%-7s [%-5s] | px=%9.2f kf=%9.2f snr=%+5.2f vol=%5.1f%% | "
                        "sig=%+6.3f filt=%+6.3f | wt=%+5.1f%%->%+5.1f%% | lat=%.2fms | %s",
                        sym,
                        direction.upper(),
                        latest_price,
                        float(latest_row["kf_price"]),
                        float(latest_row["kf_trend_snr"]),
                        float(latest_row["kf_annual_vol"]) * 100.0,
                        raw_signal,
                        action.filtered_signal,
                        current_weight * 100.0,
                        action.target_weight * 100.0,
                        inf_ms,
                        order_summary,
                    )

                cycle_results.append(
                    SymbolCycleResult(
                        symbol=sym,
                        price=latest_price,
                        kf_price=float(latest_row["kf_price"]),
                        raw_signal=raw_signal,
                        action=action,
                        inference_ms=inf_ms,
                        receipt=receipt,
                        direction=direction,
                    )
                )
            except Exception:
                had_error = True
                logger.exception("Error managing symbol %s in GNC loop.", sym)

        # Refresh post-trade account & portfolio exposure telemetry
        acct_after = self.broker.get_account()
        self.metrics.record_account(equity=acct_after.equity, cash=acct_after.cash)
        self.metrics.record_portfolio_exposure(
            long_exposure=long_exp,
            short_exposure=short_exp,
            n_longs=n_longs,
            n_shorts=n_shorts,
            monitored_symbols=len(scored),
        )
        self.metrics.record_cycle(status="error" if had_error else "ok")
        ens_info = ""
        if isinstance(self.predictor, AdaptiveEnsemblePredictor):
            w_str = ", ".join(f"{k}={v:.2f}" for k, v in self.predictor.weights.items())
            ens_info = f" | ensemble=[{w_str}]"
        logger.info(
            "Cycle complete | eq_mkt=%s | equity=$%.2f cash=$%.2f | monitored=%d | "
            "longs=%d (+%.1f%%) shorts=%d (-%.1f%%) gross=%.1f%% | orders=%d%s",
            "OPEN" if equity_market_open else "CLOSED",
            acct_after.equity,
            acct_after.cash,
            len(scored),
            n_longs,
            long_exp * 100.0,
            n_shorts,
            short_exp * 100.0,
            (long_exp + short_exp) * 100.0,
            orders_sent,
            ens_info,
        )
        return cycle_results

    def run_forever(
        self,
        telemetry_server: TelemetryServer | None = None,
        max_cycles: int | None = None,
        install_signal_handlers: bool = True,
    ) -> int:
        """Start the telemetry server and run the GNC control loop with transient-error backoff."""
        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: self.request_stop())

        if telemetry_server is not None:
            telemetry_server.start()

        cycles = 0
        try:
            while not self._stop_event.is_set():
                try:
                    self.run_once()
                    if telemetry_server is not None:
                        telemetry_server.mark_heartbeat()
                    cycles += 1
                    wait_sec = self.config.poll_interval_seconds
                except Exception:
                    logger.exception("Transient error during GNC cycle; backing off before retry.")
                    wait_sec = min(60.0, self.config.poll_interval_seconds)

                if max_cycles is not None and cycles >= max_cycles:
                    break
                self._stop_event.wait(timeout=wait_sec)
        finally:
            if telemetry_server is not None:
                telemetry_server.stop()
        return cycles
