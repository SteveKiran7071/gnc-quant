"""Closed-loop live paper-trading execution runner with full-universe Long/Flat/Short support."""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol
from zoneinfo import ZoneInfo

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
from gnc_quant.data import (
    CASH_EQUIVALENT_ETFS,
    ScreenedUniverse,
    is_crypto_symbol,
    timeframe_to_seconds,
)
from gnc_quant.estimation import KalmanConfig, build_multi_asset_features
from gnc_quant.execution.broker import (
    OrderReceipt,
    PaperBroker,
    SimulatedPaperBroker,
    compute_adaptive_stop_pct,
)
from gnc_quant.models.ensemble import AdaptiveEnsemblePredictor
from gnc_quant.telemetry import NtfyNotifier, TelemetryMetrics, TelemetryServer, TradeAuditLogger

logger = logging.getLogger(__name__)

ANCHOR_SENSORS: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "NVDA",
    "TLT",
    "GLD",
    "UUP",
    "BTC/USD",
    "ETH/USD",
)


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
    min_hold_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Minimum cooldown (seconds) between voluntary trades on the same symbol.",
    )
    completed_bars_only: bool = Field(
        default=False,
        description="Drop incomplete in-progress bars for features & rebalance only on bar close.",
    )
    adaptive_stop_loss: bool = Field(
        default=True,
        description="Scale broker OTO stop-loss distance using live Kalman daily volatility.",
    )
    pdt_guard: bool = Field(
        default=False,
        description="Prevent same-day voluntary equity exits on sub-$25k margin accounts (PDT).",
    )
    max_pdt_daytrades: int = Field(
        default=2,
        ge=0,
        le=3,
        description="Stop voluntary same-day exits once rolling 5d daytrade_count hits this cap.",
    )
    cash_settlement_guard: bool = Field(
        default=False,
        description="Restrict US equity buys to settled cash (prevents Cash-account GFVs).",
    )
    account_type: Literal["auto", "cash", "margin"] = "auto"
    min_equity_floor_usd: float = Field(
        default=0.0,
        ge=0.0,
        description="Hard all-time account equity floor in USD (0.0 disables).",
    )


def _today_us_eastern_iso() -> str:
    """Return today's US/Eastern calendar date (YYYY-MM-DD) for PDT tracking."""
    try:
        return datetime.now(tz=ZoneInfo("America/New_York")).date().isoformat()
    except Exception:
        return datetime.now(tz=UTC).date().isoformat()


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
        notifier: NtfyNotifier | None = None,
        audit_logger: TradeAuditLogger | None = None,
        sentiment_provider: Callable[[tuple[str, ...]], dict[str, float]] | None = None,
        news_max_tilt: float = 0.10,
        model_reload_hook: Callable[[], SignalPredictor | None] | None = None,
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
        self.notifier = notifier
        self.audit_logger = audit_logger
        self.sentiment_provider = sentiment_provider
        self.news_max_tilt = max(0.0, min(0.35, float(news_max_tilt)))
        self.model_reload_hook = model_reload_hook
        self.config = loop_config or LoopConfig()
        self.controller_config = controller_config or ControllerConfig()
        self.kalman_config = kalman_config or KalmanConfig()

        self._controllers: dict[str, ClosedLoopRiskController] = {}
        self._ema_signals: dict[str, float] = {}
        self._last_trade_mono: dict[str, float] = {}
        self._last_rebalance_bar_ts: dict[str, pd.Timestamp] = {}
        self._equity_opened_date_et: dict[str, str] = {}
        self._pdt_hydrated_date_et: str = ""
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
        # 0. Optional live Champion hot-reload (e.g., promoted by weekly k3s retraining CronJob)
        if self.model_reload_hook is not None:
            try:
                updated_predictor = self.model_reload_hook()
                if updated_predictor is not None:
                    self.predictor = updated_predictor
                    if isinstance(self.predictor, AdaptiveEnsemblePredictor):
                        self.metrics.record_ensemble(self.predictor.weights, self.predictor.scores)
            except Exception:
                logger.exception("Live Champion hot-reload check failed; keeping active model.")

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

        # 1. Fetch bars in batch & strip incomplete in-progress bars for clean ML features
        bars_by_symbol, fetch_err = self._fetch_bars_for_symbols(symbols_tuple)
        had_error = had_error or fetch_err

        live_prices: dict[str, float] = {
            sym: float(df["close"].iloc[-1]) for sym, df in bars_by_symbol.items() if not df.empty
        }
        feature_bars = bars_by_symbol
        rebalance_due: dict[str, bool] = {"equity": True, "crypto": True}
        latest_closed_by_ac: dict[str, pd.Timestamp] = {}

        if self.config.completed_bars_only and bars_by_symbol:
            bar_sec = max(60, int(timeframe_to_seconds(self.config.timeframe)))
            now_epoch = int(datetime.now(tz=UTC).timestamp())
            current_bar_start = pd.Timestamp((now_epoch // bar_sec) * bar_sec, unit="s", tz="UTC")
            filtered_bars: dict[str, pd.DataFrame] = {}
            for sym, df in bars_by_symbol.items():
                if df.empty:
                    continue
                ts = pd.to_datetime(df["timestamp"], utc=True)
                closed = df[ts < current_bar_start]
                use_df = closed if len(closed) >= 32 else df
                filtered_bars[sym] = use_df
                ac = "crypto" if is_crypto_symbol(sym) else "equity"
                last_ts = pd.Timestamp(use_df["timestamp"].iloc[-1])
                prev_best = latest_closed_by_ac.get(ac)
                if prev_best is None or last_ts > prev_best:
                    latest_closed_by_ac[ac] = last_ts
            feature_bars = filtered_bars
            for ac in ("equity", "crypto"):
                last_ts = latest_closed_by_ac.get(ac)
                prev_rebal = self._last_rebalance_bar_ts.get(ac)
                rebalance_due[ac] = last_ts is not None and (
                    prev_rebal is None or last_ts > prev_rebal
                )

        anchor_arg = ANCHOR_SENSORS if len(feature_bars) > 8 else None
        fused_features = build_multi_asset_features(
            bars_by_symbol=feature_bars,
            kalman_config=self.kalman_config,
            timeframe=self.config.timeframe,
            anchor_symbols=anchor_arg,
        )

        # 1b. Online Adaptive Meta-Controller feedback: update expert weights strictly causally
        # from realized returns since the previous cycle BEFORE scoring new signals.
        if isinstance(self.predictor, AdaptiveEnsemblePredictor):
            latest_vol = {
                sym: float(fdf["kf_innovation_std"].iloc[-1])
                for sym, fdf in fused_features.items()
                if not fdf.empty and "kf_innovation_std" in fdf.columns
            }
            self.predictor.update_with_realized_outcomes(live_prices, latest_vol)
            self.metrics.record_ensemble(self.predictor.weights, self.predictor.scores)

        # 2. Guidance: score every symbol, apply optional bounded news tilt & low-pass filter
        sentiment_scores: dict[str, float] = {}
        if self.sentiment_provider is not None and self.news_max_tilt > 0.0:
            try:
                sentiment_scores = self.sentiment_provider(tuple(feature_bars.keys()))
            except Exception:
                logger.exception("News sentiment fetch failed; continuing with neutral sentiment.")

        scored: dict[str, tuple[pd.Series, float, float, float, float, pd.Timestamp]] = {}
        for sym, bars_df in feature_bars.items():
            if sym not in fused_features or fused_features[sym].empty:
                continue
            try:
                latest_price = live_prices.get(sym, float(bars_df["close"].iloc[-1]))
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
                sent_val = sentiment_scores.get(sym, 0.0)
                if abs(sent_val) > 1e-9:
                    tilt = max(-1.0, min(1.0, float(sent_val))) * self.news_max_tilt
                    raw_signal = float(max(-1.0, min(1.0, raw_signal + tilt)))
                self.metrics.inference_latency_ms.labels(
                    strategy=self.config.strategy_name
                ).observe(inf_ms)

                filt_signal = self._smooth_signal(sym, raw_signal)
                scored[sym] = (latest_row, latest_price, raw_signal, filt_signal, inf_ms, latest_ts)
            except Exception:
                had_error = True
                logger.exception("Error scoring symbol %s in GNC loop.", sym)

        # 3. Portfolio-Level Automated Long / Flat / Short Allocation (when allocator is enabled)
        acct = self.broker.get_account()
        open_positions = {p.symbol: p for p in self.broker.get_all_positions()}
        today_et = _today_us_eastern_iso()
        effective_is_cash = (self.config.account_type == "cash") or (
            self.config.account_type == "auto" and acct.is_cash_account
        )
        pdt_active = self.config.pdt_guard and (not effective_is_cash) and (acct.equity < 25_000.0)
        cash_guard_active = self.config.cash_settlement_guard or effective_is_cash
        equity_floor_breached = (
            self.config.min_equity_floor_usd > 0.0
            and acct.equity <= self.config.min_equity_floor_usd
        )
        if equity_floor_breached:
            logger.critical(
                "HARD EQUITY FLOOR BREACHED: equity=$%.2f <= floor=$%.2f. Halting & flattening!",
                acct.equity,
                self.config.min_equity_floor_usd,
            )

        # Hydrate today's filled equity entries once per Eastern day so PDT survives restarts
        if pdt_active and self._pdt_hydrated_date_et != today_et:
            for entry_sym in self.broker.get_today_equity_entry_symbols():
                self._equity_opened_date_et[entry_sym] = today_et
            self._pdt_hydrated_date_et = today_et

        alloc_decisions = None
        market_vol_z = self._estimate_market_vol_z(fused_features)
        if self.allocator is not None:
            min_short_eq = getattr(
                getattr(self.broker, "safety", None), "min_short_equity_usd", 2_000.0
            )
            margin_short_ok = (
                (not effective_is_cash)
                and acct.shorting_enabled
                and (acct.equity >= float(min_short_eq))
            )
            corr_map = self._compute_return_correlations(fused_features, list(scored.keys()))
            candidates = []
            now_mono = time.monotonic()
            for sym, (row, _px, _raw, filt_sig, _ms, _ts) in scored.items():
                held_pos = open_positions.get(sym)
                cur_wt = (
                    (held_pos.market_value / acct.equity)
                    if (held_pos is not None and acct.equity > 0.0)
                    else 0.0
                )
                last_t = self._last_trade_mono.get(sym)
                is_cash_etf = sym in CASH_EQUIVALENT_ETFS
                is_pdt_locked = (
                    pdt_active
                    and not equity_floor_breached
                    and held_pos is not None
                    and not is_crypto_symbol(sym)
                    and (
                        self._equity_opened_date_et.get(sym) == today_et
                        or acct.daytrade_count >= self.config.max_pdt_daytrades
                    )
                )
                is_locked = (
                    not is_cash_etf
                    and not equity_floor_breached
                    and held_pos is not None
                    and (
                        is_pdt_locked
                        or (
                            self.config.min_hold_seconds > 0.0
                            and last_t is not None
                            and (now_mono - last_t) < self.config.min_hold_seconds
                        )
                    )
                )
                candidates.append(
                    AssetCandidate(
                        symbol=sym,
                        raw_signal=0.0 if (is_cash_etf or equity_floor_breached) else filt_sig,
                        annual_vol=float(row["kf_annual_vol"]),
                        is_shortable=(
                            margin_short_ok
                            and sym in shortable_symbols
                            and not is_crypto_symbol(sym)
                        ),
                        current_weight=cur_wt,
                        locked_in_cooldown=is_locked,
                    )
                )
            alloc_decisions = self.allocator.allocate(
                candidates,
                correlation_matrix=corr_map,
                market_vol_z=market_vol_z,
            )

        # 4. Compute Control Actions first, then execute in TWO PHASES:
        #    Phase A (risk-reducing: exits, flips, trims) -> frees buying power first
        #    Phase B (risk-increasing: new entries, scale-ups)
        equity_market_open = self.broker.is_equity_market_open()
        open_working_symbols = self.broker.get_open_working_order_symbols()

        long_exp = 0.0
        short_exp = 0.0
        n_longs = 0
        n_shorts = 0
        orders_sent = 0
        order_alert_lines: list[str] = []
        any_kill_switch = False
        worst_daily_dd = 0.0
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
                            equity_floor_breached
                            or dec.direction == "flat"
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
                        kill_switch_active=action.kill_switch_active or equity_floor_breached,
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
                    if equity_floor_breached:
                        action = ControlAction(
                            raw_signal=action.raw_signal,
                            filtered_signal=action.filtered_signal,
                            vol_scaled_weight=0.0,
                            target_weight=0.0,
                            applied_delta=-current_weight,
                            daily_drawdown=action.daily_drawdown,
                            kill_switch_active=True,
                            stop_loss_triggered=action.stop_loss_triggered,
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
        remaining_settled_cash = (
            acct.settled_cash if acct.settled_cash is not None else max(0.0, acct.cash)
        )
        safety_obj = getattr(self.broker, "safety", None)
        min_buy_notional = (
            safety_obj.effective_min_order_notional(acct.equity) if safety_obj is not None else 1.0
        )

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
                    if acct.settled_cash is not None:
                        remaining_settled_cash = min(remaining_settled_cash, acct.settled_cash)
                    refreshed_for_phase_b = True

                is_crypto = is_crypto_symbol(sym)
                skip_reason: str | None = None
                receipt: OrderReceipt | None = None

                if needs_trade:
                    is_emergency = (
                        action.kill_switch_active
                        or action.stop_loss_triggered
                        or equity_floor_breached
                    )
                    ac_key = "crypto" if is_crypto else "equity"
                    last_t = self._last_trade_mono.get(sym)
                    in_cooldown = (
                        not is_emergency
                        and self.config.min_hold_seconds > 0.0
                        and last_t is not None
                        and (time.monotonic() - last_t) < self.config.min_hold_seconds
                    )
                    is_pdt_blocked = (
                        pdt_active
                        and not is_emergency
                        and not is_crypto
                        and phase == 0
                        and pos is not None
                        and (
                            self._equity_opened_date_et.get(sym) == today_et
                            or acct.daytrade_count >= self.config.max_pdt_daytrades
                        )
                    )
                    exec_target_weight = action.target_weight
                    is_unsettled_blocked = False
                    if (
                        cash_guard_active
                        and not is_crypto
                        and phase == 1
                        and exec_target_weight > current_weight
                        and acct.equity > 0.0
                    ):
                        desired_buy_usd = (exec_target_weight - current_weight) * acct.equity
                        if remaining_settled_cash < min_buy_notional:
                            is_unsettled_blocked = True
                        elif desired_buy_usd > remaining_settled_cash:
                            exec_target_weight = current_weight + (
                                remaining_settled_cash / acct.equity
                            )

                    if equity_floor_breached and phase == 1:
                        skip_reason = "equity_floor_halt"
                    elif not is_crypto and not equity_market_open:
                        skip_reason = "mkt_closed"
                    elif not is_emergency and not rebalance_due.get(ac_key, True):
                        skip_reason = "await_bar_close"
                    elif not is_emergency and sym in open_working_symbols:
                        skip_reason = "in_flight"
                    elif is_pdt_blocked:
                        skip_reason = "pdt_next_day_hold"
                    elif is_unsettled_blocked:
                        skip_reason = "unsettled_cash"
                    elif in_cooldown:
                        skip_reason = "cooldown"
                    else:
                        stop_override = (
                            compute_adaptive_stop_pct(
                                float(latest_row["kf_annual_vol"]),
                                is_crypto=is_crypto,
                            )
                            if self.config.adaptive_stop_loss
                            else None
                        )
                        receipt = self.broker.rebalance_to_weight(
                            symbol=sym,
                            target_weight=exec_target_weight,
                            price=latest_price,
                            equity=acct.equity,
                            emergency_flatten=is_emergency,
                            equity_market_open=equity_market_open,
                            open_working_symbols=open_working_symbols,
                            stop_loss_pct_override=stop_override,
                        )
                        if receipt is not None:
                            orders_sent += 1
                            open_working_symbols.add(sym)
                            self._last_trade_mono[sym] = time.monotonic()
                            if phase == 0:
                                phase_a_traded = True
                            if not is_crypto and receipt.side == "buy":
                                self._equity_opened_date_et[sym] = today_et
                                if cash_guard_active:
                                    remaining_settled_cash = max(
                                        0.0, remaining_settled_cash - receipt.notional_usd
                                    )
                            self.metrics.record_order(
                                symbol=sym,
                                side=receipt.side,
                                order_class=receipt.order_class,
                                status=receipt.status,
                            )
                            order_alert_lines.append(
                                f"{sym}: {receipt.side.upper()} {receipt.qty:g} "
                                f"(${receipt.notional_usd:,.0f}, {receipt.order_class})"
                            )
                            if self.audit_logger is not None:
                                self.audit_logger.log_order(
                                    symbol=sym,
                                    side=receipt.side,
                                    qty=receipt.qty,
                                    notional_usd=receipt.notional_usd,
                                    price=latest_price,
                                    order_class=receipt.order_class,
                                    status=receipt.status,
                                    reason=receipt.reason,
                                    target_weight=action.target_weight,
                                    raw_signal=raw_signal,
                                    stop_loss_price=receipt.stop_loss_price,
                                    order_id=receipt.order_id,
                                )

                if action.kill_switch_active:
                    any_kill_switch = True
                    worst_daily_dd = min(worst_daily_dd, action.daily_drawdown)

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

        # Record processed completed bar timestamps (only when market was tradable)
        if self.config.completed_bars_only:
            if equity_market_open and "equity" in latest_closed_by_ac and rebalance_due["equity"]:
                self._last_rebalance_bar_ts["equity"] = latest_closed_by_ac["equity"]
            if "crypto" in latest_closed_by_ac and rebalance_due["crypto"]:
                self._last_rebalance_bar_ts["crypto"] = latest_closed_by_ac["crypto"]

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
        ens_weights: dict[str, float] | None = None
        if isinstance(self.predictor, AdaptiveEnsemblePredictor):
            ens_weights = self.predictor.weights
            w_str = ", ".join(f"{k}={v:.2f}" for k, v in ens_weights.items())
            ens_info = f" | ensemble=[{w_str}]"

        if self.audit_logger is not None:
            self.audit_logger.log_cycle(
                equity=acct_after.equity,
                cash=acct_after.cash,
                equity_market_open=equity_market_open,
                monitored=len(scored),
                long_exposure=long_exp,
                short_exposure=short_exp,
                gross_exposure=long_exp + short_exp,
                market_vol_z=market_vol_z,
                orders_submitted=orders_sent,
                kill_switch_active=any_kill_switch,
                ensemble_weights=ens_weights,
            )

        if self.notifier is not None:
            if any_kill_switch:
                self.notifier.notify_kill_switch(
                    equity=acct_after.equity,
                    drawdown_pct=worst_daily_dd * 100.0,
                )
            elif order_alert_lines:
                self.notifier.notify_rebalance(
                    order_summaries=order_alert_lines,
                    equity=acct_after.equity,
                    gross_exposure=long_exp + short_exp,
                    market_vol_z=market_vol_z,
                )

        logger.info(
            "Cycle complete | eq_mkt=%s | vol_z=%+.2f | equity=$%.2f cash=$%.2f | monitored=%d | "
            "longs=%d (+%.1f%%) shorts=%d (-%.1f%%) gross=%.1f%% | orders=%d%s",
            "OPEN" if equity_market_open else "CLOSED",
            market_vol_z,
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

    @staticmethod
    def _estimate_market_vol_z(fused_features: dict[str, pd.DataFrame]) -> float:
        """Compute causal aggregate cross-asset volatility stress z-score from anchor sensors."""
        vals: list[float] = []
        for sym in ANCHOR_SENSORS:
            df = fused_features.get(sym)
            if df is not None and not df.empty and "vol_regime_z" in df.columns:
                v = float(df["vol_regime_z"].iloc[-1])
                if np.isfinite(v):
                    vals.append(v)
        if not vals:
            for df in fused_features.values():
                if not df.empty and "vol_regime_z" in df.columns:
                    v = float(df["vol_regime_z"].iloc[-1])
                    if np.isfinite(v):
                        vals.append(v)
        return float(np.mean(vals)) if vals else 0.0

    @staticmethod
    def _compute_return_correlations(
        fused_features: dict[str, pd.DataFrame],
        symbols: list[str],
        window: int = 48,
    ) -> dict[tuple[str, str], float]:
        """Compute strictly causal trailing pairwise return correlations across scored symbols."""
        if len(symbols) < 2:
            return {}
        series_map: dict[str, pd.Series] = {}
        for sym in symbols:
            df = fused_features.get(sym)
            if df is None or len(df) < 12 or "log_ret_1" not in df.columns:
                continue
            tail = df.iloc[-window:]
            ts = pd.to_datetime(tail["timestamp"], utc=True)
            s = pd.Series(tail["log_ret_1"].to_numpy(dtype=np.float64), index=ts)
            s = s[~s.index.duplicated(keep="last")]
            series_map[sym] = s

        if len(series_map) < 2:
            return {}
        ret_df = pd.DataFrame(series_map)
        corr_df = ret_df.corr(min_periods=12)
        out: dict[tuple[str, str], float] = {}
        cols = list(corr_df.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr_df.iloc[i, j]
                if pd.notna(val) and np.isfinite(val):
                    out[(cols[i], cols[j])] = float(val)
        return out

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
                except Exception as exc:
                    logger.exception("Transient error during GNC cycle; backing off before retry.")
                    if self.notifier is not None:
                        self.notifier.notify_error("GNC Loop Cycle", f"{type(exc).__name__}: {exc}")
                    wait_sec = min(60.0, self.config.poll_interval_seconds)

                if max_cycles is not None and cycles >= max_cycles:
                    break
                self._stop_event.wait(timeout=wait_sec)
        finally:
            if telemetry_server is not None:
                telemetry_server.stop()
        return cycles
