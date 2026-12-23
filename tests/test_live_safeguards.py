"""Unit tests for live-money safeguards: dual-key interlock, PDT, cash settlement & equity floor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gnc_quant.config import LIVE_TRADING_CONFIRMATION_PHRASE
from gnc_quant.control import (
    AllocatorConfig,
    ControllerConfig,
    CrossSectionalPortfolioAllocator,
)
from gnc_quant.data import ScreenedUniverse, generate_synthetic_bars
from gnc_quant.execution import (
    AlpacaPaperBroker,
    BrokerSafetyConfig,
    LoopConfig,
    PaperTradingLoop,
    SimulatedPaperBroker,
)
from gnc_quant.telemetry import TelemetryMetrics


class _DynamicSignalPredictor:
    """Deterministic per-symbol signal predictor for testing execution safeguards."""

    def __init__(self, signals: dict[str, float]) -> None:
        self.signals = dict(signals)

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        sym = str(test_df["symbol"].iloc[-1]).strip().upper()
        val = self.signals.get(sym, 0.0)
        return np.full(len(test_df), val, dtype=np.float64)


def test_broker_refuses_live_mode_without_exact_confirmation_or_key_match() -> None:
    with pytest.raises(RuntimeError):
        AlpacaPaperBroker(
            api_key="AK_LIVE_KEY",
            secret_key="secret",
            trading_mode="live",
            confirm_live_trading="",
        )
    with pytest.raises(RuntimeError):
        AlpacaPaperBroker(
            api_key="PK_PAPER_KEY",
            secret_key="secret",
            trading_mode="live",
            confirm_live_trading=LIVE_TRADING_CONFIRMATION_PHRASE,
        )
    with pytest.raises(RuntimeError):
        AlpacaPaperBroker(
            api_key="AK_LIVE_KEY",
            secret_key="secret",
            trading_mode="paper",
        )


def test_pdt_guard_blocks_same_day_voluntary_equity_exit_under_25k() -> None:
    symbols = ("SPY", "BTC/USD")
    bars_map = {s: generate_synthetic_bars(symbol=s, seed=50 + i)[0] for i, s in enumerate(symbols)}
    universe = ScreenedUniverse(
        equities=("SPY",),
        crypto=("BTC/USD",),
        shortable_symbols=frozenset({"SPY"}),
        dollar_volumes={"SPY": 1e8, "BTC/USD": 1e7},
        scanned_equities_count=100,
        scanned_crypto_count=10,
    )
    broker = SimulatedPaperBroker(
        initial_cash=5_000.0,
        safety=BrokerSafetyConfig(min_order_notional_usd=5.0),
        is_cash_account=False,
    )
    pred = _DynamicSignalPredictor({"SPY": 0.90, "BTC/USD": 0.90})
    loop = PaperTradingLoop(
        broker=broker,
        batch_bar_provider=lambda syms: {s: bars_map[s].iloc[:200].copy() for s in syms},
        universe_provider=lambda: universe,
        allocator=CrossSectionalPortfolioAllocator(
            AllocatorConfig(entry_threshold=0.18, exit_threshold=0.10, crypto_entry_threshold=0.20)
        ),
        predictor=pred,
        metrics=TelemetryMetrics(),
        loop_config=LoopConfig(symbols=symbols, pdt_guard=True),
        controller_config=ControllerConfig(
            allow_short=True, signal_ema_alpha=1.0, min_rebalance_delta=0.01
        ),
    )

    # Cycle 1: Buy SPY and BTC/USD today
    loop.run_once()
    assert broker.get_position("SPY") is not None
    assert broker.get_position("BTC/USD") is not None

    # Cycle 2 (same day): Both signals flip flat -> SPY must stay held (PDT), BTC/USD exits freely
    pred.signals["SPY"] = 0.0
    pred.signals["BTC/USD"] = 0.0
    loop.run_once()
    assert broker.get_position("SPY") is not None
    assert broker.get_position("BTC/USD") is None

    # Simulate next US/Eastern trading day -> SPY can now exit cleanly
    loop._equity_opened_date_et["SPY"] = "2020-01-01"
    loop.run_once()
    assert broker.get_position("SPY") is None


def test_cash_settlement_guard_prevents_spending_unsettled_proceeds() -> None:
    symbols = ("SPY", "QQQ")
    bars_map = {s: generate_synthetic_bars(symbol=s, seed=80 + i)[0] for i, s in enumerate(symbols)}
    universe = ScreenedUniverse(
        equities=("SPY", "QQQ"),
        crypto=(),
        shortable_symbols=frozenset(),
        dollar_volumes={"SPY": 1e8, "QQQ": 1e8},
        scanned_equities_count=100,
        scanned_crypto_count=0,
    )
    # $100 Cash account, but only $10 of cash is settled today (rest is unsettled T+1 proceeds)
    broker = SimulatedPaperBroker(
        initial_cash=100.0,
        safety=BrokerSafetyConfig(
            min_order_notional_usd=50.0,
            allow_fractional_fallback=True,
        ),
        is_cash_account=True,
        settled_cash=10.0,
    )
    pred = _DynamicSignalPredictor({"SPY": 0.90, "QQQ": 0.85})
    loop = PaperTradingLoop(
        broker=broker,
        batch_bar_provider=lambda syms: {s: bars_map[s].iloc[:200].copy() for s in syms},
        universe_provider=lambda: universe,
        allocator=CrossSectionalPortfolioAllocator(
            AllocatorConfig(max_position_weight=0.15, entry_threshold=0.18)
        ),
        predictor=pred,
        metrics=TelemetryMetrics(),
        loop_config=LoopConfig(symbols=symbols, cash_settlement_guard=True, account_type="cash"),
        controller_config=ControllerConfig(
            allow_short=False, signal_ema_alpha=1.0, min_rebalance_delta=0.01
        ),
    )

    loop.run_once()
    total_bought = sum(o.notional_usd for o in broker.orders if o.side == "buy")
    # Total equity buys MUST NOT exceed $10 settled cash (impossible to trigger GFV!)
    assert total_bought <= 10.05
    assert total_bought >= 9.0
    assert broker.get_account().settled_cash == pytest.approx(0.0, abs=0.05)

    # Same-day exit on a Cash account (bought with settled cash) is 100% legal & executes!
    pred.signals["SPY"] = 0.0
    pred.signals["QQQ"] = 0.0
    loop.run_once()
    assert broker.get_position("SPY") is None
    assert broker.get_position("QQQ") is None


def test_hard_equity_floor_kill_switch_flattens_and_halts() -> None:
    symbols = ("SPY",)
    bars_map = {"SPY": generate_synthetic_bars(symbol="SPY", seed=91)[0]}
    universe = ScreenedUniverse(
        equities=("SPY",),
        crypto=(),
        shortable_symbols=frozenset({"SPY"}),
        dollar_volumes={"SPY": 1e8},
        scanned_equities_count=100,
        scanned_crypto_count=0,
    )
    broker = SimulatedPaperBroker(
        initial_cash=100.0,
        safety=BrokerSafetyConfig(allow_fractional_fallback=True),
        is_cash_account=True,
    )
    pred = _DynamicSignalPredictor({"SPY": 0.90})
    loop = PaperTradingLoop(
        broker=broker,
        batch_bar_provider=lambda syms: {s: bars_map[s].iloc[:200].copy() for s in syms},
        universe_provider=lambda: universe,
        allocator=CrossSectionalPortfolioAllocator(
            AllocatorConfig(max_position_weight=0.15, entry_threshold=0.18)
        ),
        predictor=pred,
        metrics=TelemetryMetrics(),
        loop_config=LoopConfig(symbols=symbols, min_equity_floor_usd=85.0),
        controller_config=ControllerConfig(
            allow_short=False, signal_ema_alpha=1.0, min_rebalance_delta=0.01
        ),
    )

    # Cycle 1 at $100 equity (> $85 floor) -> opens SPY cleanly
    loop.run_once()
    assert broker.get_position("SPY") is not None

    # Simulate equity dropping below the $85 hard floor -> must emergency-flatten & refuse buys
    broker._cash -= 20.0
    assert broker.get_account().equity <= 85.0
    results = loop.run_once()
    assert broker.get_position("SPY") is None
    assert results[0].action.kill_switch_active is True

    # Subsequent cycle while still below $85 floor -> refuses any new buys even on strong signal
    orders_before = len(broker.orders)
    loop.run_once()
    assert len(broker.orders) == orders_before
    assert broker.get_position("SPY") is None
