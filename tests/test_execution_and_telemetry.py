"""Unit and integration tests for paper execution, safety guards, and Prometheus telemetry."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gnc_quant.control import ControllerConfig
from gnc_quant.data import generate_synthetic_bars
from gnc_quant.estimation import build_causal_features
from gnc_quant.execution import (
    AlpacaPaperBroker,
    BrokerSafetyConfig,
    LoopConfig,
    PaperTradingLoop,
    SimulatedPaperBroker,
    SlidingWindowRateLimiter,
)
from gnc_quant.models import (
    KalmanProportionalStrategy,
    PyTorchSequenceStrategy,
    TorchSequenceConfig,
)
from gnc_quant.telemetry import TelemetryMetrics, TelemetryServer


def test_alpaca_paper_broker_rejects_live_mode_and_missing_keys() -> None:
    with pytest.raises(RuntimeError, match="non-paper"):
        AlpacaPaperBroker(api_key="k", secret_key="s", trading_mode="live")

    with pytest.raises(RuntimeError, match="credentials are missing"):
        AlpacaPaperBroker(api_key="", secret_key="", trading_mode="paper")


def test_rate_limiter_enforces_rolling_minute_cap() -> None:
    limiter = SlidingWindowRateLimiter(max_per_minute=2)
    assert limiter.allow(now=100.0)
    assert limiter.allow(now=120.0)
    assert not limiter.allow(now=130.0)
    # Once t=100.0 ages past 60s window, slot opens again
    assert limiter.allow(now=161.0)


def test_simulated_broker_enforces_notional_cap_oto_stop_and_flatten() -> None:
    safety = BrokerSafetyConfig(
        min_order_notional_usd=50.0,
        max_order_notional_usd=10_000.0,
        stop_loss_pct=0.05,
    )
    broker = SimulatedPaperBroker(initial_cash=100_000.0, safety=safety)

    # Equity buy gets capped at $10k and attaches a 5% OTO stop-loss
    rec_eq = broker.rebalance_to_weight("SPY", target_weight=0.25, price=500.0, equity=100_000.0)
    assert rec_eq is not None
    assert rec_eq.side == "buy"
    assert rec_eq.qty == 20.0
    assert rec_eq.order_class == "oto"
    assert rec_eq.stop_loss_price == pytest.approx(475.0)

    # Crypto buy uses simple GTC fractional order with no broker-side OTO leg
    rec_cr = broker.rebalance_to_weight(
        "BTC/USD", target_weight=0.05, price=50_000.0, equity=100_000.0
    )
    assert rec_cr is not None
    assert rec_cr.order_class == "simple"
    assert rec_cr.stop_loss_price is None
    assert rec_cr.qty == pytest.approx(0.1)

    # Emergency flatten closes SPY position cleanly
    rec_close = broker.rebalance_to_weight(
        "SPY", target_weight=0.0, price=480.0, equity=100_000.0, emergency_flatten=True
    )
    assert rec_close is not None
    assert rec_close.reason == "emergency_flatten"
    assert broker.get_position("SPY") is None


def test_live_loop_with_onnx_and_prometheus_http_ground_station(tmp_path: Path) -> None:
    """End-to-end: train PyTorch -> export ONNX -> run live GNC loop -> scrape /metrics."""
    bars_spy, _ = generate_synthetic_bars(symbol="SPY", seed=42)
    bars_btc, _ = generate_synthetic_bars(symbol="BTC/USD", seed=43)

    # Export a compact ONNX model for live CPU inference
    train_feat = build_causal_features(bars_spy.iloc[:240], timeframe="1Hour")
    pt_strat = PyTorchSequenceStrategy(
        TorchSequenceConfig(seq_len=12, conv_channels=8, hidden_size=8, epochs=3, seed=42)
    )
    pt_strat.fit(train_feat, target_horizon=1)
    onnx_predictor = pt_strat.to_onnx_predictor(tmp_path / "live_model.onnx")

    broker = SimulatedPaperBroker(initial_cash=100_000.0)
    metrics = TelemetryMetrics()
    server = TelemetryServer(metrics=metrics, host="127.0.0.1", port=0, mode="paper")

    cursors = {"SPY": 260, "BTC/USD": 260}
    data_map = {"SPY": bars_spy, "BTC/USD": bars_btc}

    def bar_provider(sym: str):
        end = cursors[sym]
        cursors[sym] += 1
        return data_map[sym].iloc[:end].copy()

    loop = PaperTradingLoop(
        broker=broker,
        bar_provider=bar_provider,
        predictor=onnx_predictor,
        metrics=metrics,
        loop_config=LoopConfig(
            symbols=("SPY", "BTC/USD"),
            timeframe="1Hour",
            poll_interval_seconds=0.05,
            strategy_name="pytorch_onnx",
        ),
        controller_config=ControllerConfig(allow_short=False),
    )

    with server:
        port = server.bound_port
        results = loop.run_once()
        assert len(results) == 2

        # Probe /healthz
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["mode"] == "paper"

        # Probe /readyz
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=3) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["ready"] is True

        # Scrape /metrics and verify GNC telemetry families
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=3) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert "gnc_quant_account_equity_usd" in body
            assert 'gnc_quant_kalman_nis{symbol="SPY"}' in body
            assert 'gnc_quant_kalman_nis{symbol="BTC/USD"}' in body
            assert 'gnc_quant_strategy_signal{strategy="pytorch_onnx",symbol="SPY"}' in body
            assert 'gnc_quant_inference_latency_ms_count{strategy="pytorch_onnx"} 2.0' in body
            assert 'gnc_quant_loop_cycles_total{status="ok"} 1.0' in body


def test_loop_run_forever_respects_max_cycles() -> None:
    bars, _ = generate_synthetic_bars(symbol="SPY", seed=7)
    broker = SimulatedPaperBroker(initial_cash=100_000.0)
    loop = PaperTradingLoop(
        broker=broker,
        bar_provider=lambda _: bars.iloc[:200].copy(),
        predictor=KalmanProportionalStrategy(),
        loop_config=LoopConfig(symbols=("SPY",), poll_interval_seconds=0.05),
    )
    cycles = loop.run_forever(telemetry_server=None, max_cycles=2, install_signal_handlers=False)
    assert cycles == 2


def test_market_clock_gate_and_inflight_order_deduplication() -> None:
    """Equities must skip when NYSE is closed or order is in flight; 24/7 crypto still trades."""
    broker = SimulatedPaperBroker(initial_cash=100_000.0, equity_market_open=False)

    # Market closed -> equity skipped, crypto executes
    assert (
        broker.rebalance_to_weight("SPY", target_weight=0.15, price=500.0, equity=100_000.0) is None
    )
    rec_btc = broker.rebalance_to_weight(
        "BTC/USD", target_weight=0.10, price=50_000.0, equity=100_000.0
    )
    assert rec_btc is not None and rec_btc.side == "buy"

    # Market open, but SPY already has an in-flight working order -> skipped (no stacking!)
    broker.set_equity_market_open(True)
    broker.set_open_working_symbols({"SPY"})
    assert (
        broker.rebalance_to_weight("SPY", target_weight=0.15, price=500.0, equity=100_000.0) is None
    )

    # Once working order clears, SPY executes cleanly
    broker.set_open_working_symbols(set())
    rec_spy = broker.rebalance_to_weight("SPY", target_weight=0.15, price=500.0, equity=100_000.0)
    assert rec_spy is not None and rec_spy.side == "buy"


def test_two_phase_loop_executes_exits_before_new_entries() -> None:
    """Phase A exits/trims must execute strictly before Phase B new entries to free buying power."""
    bars_a, _ = generate_synthetic_bars(symbol="AAPL", seed=1)
    bars_z, _ = generate_synthetic_bars(symbol="MSFT", seed=2)

    broker = SimulatedPaperBroker(initial_cash=100_000.0, equity_market_open=True)
    # Pre-load an open MSFT position (alphabetically AFTER AAPL!) that should exit to flat
    broker.rebalance_to_weight(
        "MSFT", target_weight=0.20, price=float(bars_z["close"].iloc[199]), equity=100_000.0
    )
    broker.orders.clear()

    class _RotatePredictor:
        def predict_signals(
            self, test_df: pd.DataFrame, context_df: pd.DataFrame | None = None
        ) -> np.ndarray:
            sym = str(test_df["symbol"].iloc[0])
            # Buy AAPL (Phase B), Exit MSFT (Phase A)
            return np.array([1.0 if sym == "AAPL" else 0.0], dtype=np.float64)

    loop = PaperTradingLoop(
        broker=broker,
        batch_bar_provider=lambda syms: {
            "AAPL": bars_a.iloc[:200].copy(),
            "MSFT": bars_z.iloc[:200].copy(),
        },
        predictor=_RotatePredictor(),
        loop_config=LoopConfig(symbols=("AAPL", "MSFT"), strategy_name="rotate_test"),
        controller_config=ControllerConfig(
            max_position_weight=0.20,
            target_annual_vol=1.0,
            vol_floor=1.0,
            max_turnover_per_step=0.25,
            min_rebalance_delta=0.01,
            signal_ema_alpha=1.0,
            allow_short=False,
        ),
    )
    loop.run_once()

    assert len(broker.orders) == 2
    # MSFT sell (Phase A) MUST run BEFORE AAPL buy (Phase B), despite AAPL being listed first!
    assert broker.orders[0].symbol == "MSFT"
    assert broker.orders[0].side == "sell"
    assert broker.orders[1].symbol == "AAPL"
    assert broker.orders[1].side == "buy"


def test_healthz_watchdog_reports_503_when_loop_stalls() -> None:
    metrics = TelemetryMetrics()
    server = TelemetryServer(
        metrics=metrics,
        host="127.0.0.1",
        port=0,
        mode="paper",
        watchdog_timeout_seconds=0.05,
    )
    with server:
        url = f"http://127.0.0.1:{server.bound_port}/healthz"
        with urllib.request.urlopen(url, timeout=3) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"

        time.sleep(0.08)
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(url, timeout=3)
        assert exc_info.value.code == 503

        # Refreshing heartbeat brings /healthz right back to 200 OK
        server.mark_heartbeat()
        with urllib.request.urlopen(url, timeout=3) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"
