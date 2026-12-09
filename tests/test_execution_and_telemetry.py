"""Unit and integration tests for paper execution, safety guards, and Prometheus telemetry."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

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
