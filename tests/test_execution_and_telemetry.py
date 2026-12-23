"""Unit and integration tests for paper execution, safety guards, and Prometheus telemetry."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gnc_quant.control import ControllerConfig
from gnc_quant.data import (
    AlpacaNewsSentimentSensor,
    NewsSentimentConfig,
    generate_synthetic_bars,
    score_headline_text,
)
from gnc_quant.estimation import build_causal_features
from gnc_quant.execution import (
    AlpacaPaperBroker,
    BrokerSafetyConfig,
    LoopConfig,
    PaperTradingLoop,
    SimulatedPaperBroker,
    SlidingWindowRateLimiter,
)
from gnc_quant.execution.broker import compute_adaptive_stop_pct
from gnc_quant.models import (
    KalmanProportionalStrategy,
    PyTorchSequenceStrategy,
    TorchSequenceConfig,
)
from gnc_quant.telemetry import (
    NtfyConfig,
    NtfyNotifier,
    TelemetryMetrics,
    TelemetryServer,
    TradeAuditLogger,
)


def test_alpaca_paper_broker_rejects_live_mode_and_missing_keys() -> None:
    with pytest.raises(RuntimeError, match="confirmation phrase"):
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


def test_ntfy_notifier_posts_headers_and_deduplicates_and_audit_logs_jsonl(
    tmp_path: Path,
) -> None:
    received: list[tuple[str, str, str, str]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            received.append(
                (
                    self.path,
                    str(self.headers.get("Title", "")),
                    str(self.headers.get("Priority", "")),
                    body,
                )
            )
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    port = int(httpd.server_address[1])
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        # Disabled notifier is a clean no-op
        disabled = NtfyNotifier(NtfyConfig(topic=""))
        assert not disabled.enabled
        assert disabled.send("Ignored", "msg") is False

        notifier = NtfyNotifier(
            NtfyConfig(
                topic="gnc-test-topic",
                server_url=f"http://127.0.0.1:{port}",
                min_interval_seconds=60.0,
            )
        )
        assert notifier.notify_kill_switch(equity=95_000.0, drawdown_pct=-3.5) is True
        # Second call within cooldown is suppressed so phone isn't spammed
        assert notifier.notify_kill_switch(equity=94_900.0, drawdown_pct=-3.6) is False
        assert len(received) == 1
        assert received[0][0] == "/gnc-test-topic"
        assert "KILL SWITCH" in received[0][1]
        assert received[0][2] == "urgent"

        # Routine buy/sell rebalances default to 'low' (silent on ntfy)
        assert (
            notifier.notify_rebalance(
                order_summaries=["SPY: BUY 10 ($5,000, oto)"],
                equity=100_000.0,
                gross_exposure=0.50,
                market_vol_z=0.1,
            )
            is True
        )
        assert received[1][2] == "low"
    finally:
        httpd.shutdown()
        httpd.server_close()

    audit_path = tmp_path / "state" / "trade_audit.jsonl"
    audit = TradeAuditLogger(audit_path)
    audit.log_order(
        symbol="SPY",
        side="buy",
        qty=10.0,
        notional_usd=5000.0,
        price=500.0,
        order_class="oto",
        status="filled",
        reason="rebalance",
        target_weight=0.15,
        raw_signal=0.45,
        stop_loss_price=480.0,
    )
    audit.log_cycle(
        equity=100_000.0,
        cash=95_000.0,
        equity_market_open=True,
        monitored=83,
        long_exposure=0.15,
        short_exposure=0.0,
        gross_exposure=0.15,
        market_vol_z=0.5,
        orders_submitted=1,
        kill_switch_active=False,
        ensemble_weights={"kalman_control": 0.15, "universal_lgbm": 0.45, "universal_onnx": 0.40},
    )
    lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["event"] == "order"
    assert lines[0]["symbol"] == "SPY"
    assert lines[1]["event"] == "cycle"
    assert lines[1]["orders_submitted"] == 1


def test_news_sentiment_scoring_and_live_champion_hot_reload() -> None:
    bull = score_headline_text("NVIDIA beats earnings, raises strong growth guidance, shares surge")
    bear = score_headline_text("Company misses profit targets amid fraud probe and layoffs crash")
    neutral = score_headline_text("Quarterly board meeting scheduled for Tuesday afternoon")
    assert bull > 0.3
    assert bear < -0.3
    assert neutral == 0.0

    sensor = AlpacaNewsSentimentSensor(
        api_key="dummy",
        secret_key="dummy",
        config=NewsSentimentConfig(max_tilt=0.10),
    )
    assert sensor.apply_tilt(0.50, 1.0) == pytest.approx(0.60)
    assert sensor.apply_tilt(0.95, 1.0) == pytest.approx(1.0)
    assert sensor.apply_tilt(-0.95, -1.0) == pytest.approx(-1.0)

    bars, _ = generate_synthetic_bars(symbol="SPY", seed=303)
    broker = SimulatedPaperBroker(initial_cash=100_000.0)

    class _ConstPredictor:
        def __init__(self, val: float) -> None:
            self.val = val

        def predict_signals(
            self, test_df: pd.DataFrame, context_df: pd.DataFrame | None = None
        ) -> np.ndarray:
            return np.full(len(test_df), self.val, dtype=np.float64)

    reloaded_once = [False]

    def _reload_hook():
        if not reloaded_once[0]:
            return None
        return _ConstPredictor(0.80)

    loop = PaperTradingLoop(
        broker=broker,
        bar_provider=lambda _sym: bars.iloc[:200].copy(),
        predictor=_ConstPredictor(0.10),
        sentiment_provider=lambda _syms: {"SPY": 1.0},
        news_max_tilt=0.10,
        model_reload_hook=_reload_hook,
        loop_config=LoopConfig(symbols=("SPY",), strategy_name="hot_reload_test"),
        controller_config=ControllerConfig(signal_ema_alpha=1.0),
    )

    res1 = loop.run_once()
    # Cycle 1: base 0.10 + bounded news tilt (+0.10) = 0.20
    assert res1[0].raw_signal == pytest.approx(0.20)

    # Simulate weekly CronJob promoting new Champion v4 -> hot-reload on cycle 2!
    reloaded_once[0] = True
    res2 = loop.run_once()
    assert res2[0].raw_signal == pytest.approx(0.90)


def test_min_hold_cooldown_blocks_rapid_voluntary_churn() -> None:
    bars, _ = generate_synthetic_bars(symbol="SPY", seed=404)
    broker = SimulatedPaperBroker(initial_cash=100_000.0)
    sig_val = [1.0]

    class _TogglePredictor:
        def predict_signals(
            self, test_df: pd.DataFrame, context_df: pd.DataFrame | None = None
        ) -> np.ndarray:
            return np.full(len(test_df), sig_val[0], dtype=np.float64)

    loop = PaperTradingLoop(
        broker=broker,
        bar_provider=lambda _sym: bars.iloc[:200].copy(),
        predictor=_TogglePredictor(),
        loop_config=LoopConfig(
            symbols=("SPY",),
            strategy_name="cooldown_test",
            min_hold_seconds=3300.0,
        ),
        controller_config=ControllerConfig(
            max_position_weight=0.20,
            target_annual_vol=1.0,
            vol_floor=1.0,
            signal_ema_alpha=1.0,
            min_rebalance_delta=0.01,
        ),
    )

    # Cycle 1: opens SPY long cleanly
    r1 = loop.run_once()
    assert r1[0].receipt is not None
    assert len(broker.orders) == 1

    # Cycle 2 (immediately after): signal drops to 0.0, but cooldown suppresses rapid churn!
    sig_val[0] = 0.0
    r2 = loop.run_once()
    assert r2[0].receipt is None
    assert len(broker.orders) == 1


def test_adaptive_vol_stop_loss_and_completed_bar_rebalance_gating() -> None:
    # Calm blue chip (16% annual vol) -> tighter stop (~2.5%); wild stock (68% vol) -> 6.5% cap
    calm_stop = compute_adaptive_stop_pct(0.16, is_crypto=False)
    wild_stop = compute_adaptive_stop_pct(0.68, is_crypto=False)
    assert 0.02 <= calm_stop < 0.03
    assert wild_stop == pytest.approx(0.065)

    broker = SimulatedPaperBroker(initial_cash=100_000.0)
    r_calm = broker.rebalance_to_weight(
        "KO", target_weight=0.10, price=100.0, equity=100_000.0, stop_loss_pct_override=calm_stop
    )
    r_wild = broker.rebalance_to_weight(
        "SNDK", target_weight=-0.10, price=100.0, equity=100_000.0, stop_loss_pct_override=wild_stop
    )
    assert r_calm is not None and r_calm.stop_loss_price == pytest.approx(
        round(100.0 * (1.0 - calm_stop), 2)
    )
    assert r_wild is not None and r_wild.stop_loss_price == pytest.approx(106.50)

    # Completed-bar gating: same latest completed bar on cycle 2 suppresses duplicate rebalance
    bars, _ = generate_synthetic_bars(symbol="SPY", seed=505)
    broker2 = SimulatedPaperBroker(initial_cash=100_000.0)
    sig_val = [1.0]

    class _TogglePred:
        def predict_signals(
            self, test_df: pd.DataFrame, context_df: pd.DataFrame | None = None
        ) -> np.ndarray:
            return np.full(len(test_df), sig_val[0], dtype=np.float64)

    loop = PaperTradingLoop(
        broker=broker2,
        bar_provider=lambda _sym: bars.iloc[:200].copy(),
        predictor=_TogglePred(),
        loop_config=LoopConfig(
            symbols=("SPY",),
            strategy_name="bar_close_test",
            completed_bars_only=True,
        ),
        controller_config=ControllerConfig(
            max_position_weight=0.20,
            target_annual_vol=1.0,
            vol_floor=1.0,
            signal_ema_alpha=1.0,
            min_rebalance_delta=0.01,
        ),
    )
    # Cycle 1: trades on initial completed bar
    c1 = loop.run_once()
    assert c1[0].receipt is not None
    # Cycle 2: same completed bar timestamp -> skips voluntary rebalance (await_bar_close)
    sig_val[0] = 0.0
    c2 = loop.run_once()
    assert c2[0].receipt is None
    assert len(broker2.orders) == 1
