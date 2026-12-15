"""Tests for Long/Flat/Short portfolio allocator, short OTO stop-loss, and full-universe loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gnc_quant.control import (
    AllocatorConfig,
    AssetCandidate,
    ControllerConfig,
    CrossSectionalPortfolioAllocator,
)
from gnc_quant.data import ScreenedUniverse, generate_synthetic_bars
from gnc_quant.estimation import build_multi_asset_features
from gnc_quant.execution import (
    BrokerSafetyConfig,
    LoopConfig,
    PaperTradingLoop,
    SimulatedPaperBroker,
)
from gnc_quant.models import KalmanProportionalStrategy
from gnc_quant.models.universal import UniversalTrainConfig, train_universal_onnx_model
from gnc_quant.telemetry import TelemetryMetrics


def test_allocator_auto_decides_long_flat_short_with_caps() -> None:
    cfg = AllocatorConfig(
        max_long_positions=2,
        max_short_positions=2,
        entry_threshold=0.20,
        max_position_weight=0.15,
        max_gross_exposure=0.50,
        max_short_exposure=0.20,
        target_annual_vol=0.20,
    )
    alloc = CrossSectionalPortfolioAllocator(cfg)
    candidates = [
        AssetCandidate("SPY", raw_signal=0.80, annual_vol=0.15, is_shortable=True),
        AssetCandidate("NVDA", raw_signal=0.70, annual_vol=0.40, is_shortable=True),
        AssetCandidate("QQQ", raw_signal=0.30, annual_vol=0.25, is_shortable=True),
        AssetCandidate("META", raw_signal=0.05, annual_vol=0.25, is_shortable=True),
        AssetCandidate("TSLA", raw_signal=-0.85, annual_vol=0.20, is_shortable=True),
        AssetCandidate("AMD", raw_signal=-0.75, annual_vol=0.25, is_shortable=True),
        AssetCandidate("BTC/USD", raw_signal=-0.95, annual_vol=0.60, is_shortable=False),
    ]

    decisions = alloc.allocate(candidates)

    # Top 2 longs selected; 3rd long rejected to flat; neutral META -> flat
    assert decisions["SPY"].direction == "long"
    assert decisions["NVDA"].direction == "long"
    assert decisions["QQQ"].direction == "flat"
    assert decisions["META"].direction == "flat"

    # Shortable bearish equities go Short; non-shortable bearish crypto stays Flat!
    assert decisions["TSLA"].direction == "short"
    assert decisions["AMD"].direction == "short"
    assert decisions["BTC/USD"].direction == "flat"
    assert decisions["BTC/USD"].reason == "bearish_non_shortable"

    # Hard short-book and gross exposure caps enforced
    short_exp = sum(abs(d.target_weight) for d in decisions.values() if d.direction == "short")
    gross_exp = sum(abs(d.target_weight) for d in decisions.values())
    assert short_exp <= cfg.max_short_exposure + 1e-9
    assert gross_exp <= cfg.max_gross_exposure + 1e-9
    for d in decisions.values():
        assert abs(d.target_weight) <= cfg.max_position_weight + 1e-9


def test_broker_short_entry_attaches_upward_oto_stop_and_safe_flip() -> None:
    broker = SimulatedPaperBroker(
        initial_cash=100_000.0,
        safety=BrokerSafetyConfig(stop_loss_pct=0.04, min_order_notional_usd=50.0),
    )

    # 1. Open short equity position -> SELL with upward +4% OTO stop-loss ($104.00)
    r_short = broker.rebalance_to_weight("TSLA", target_weight=-0.10, price=100.0, equity=100_000.0)
    assert r_short is not None
    assert r_short.side == "sell"
    assert r_short.order_class == "oto"
    assert r_short.stop_loss_price == pytest.approx(104.0)
    pos = broker.get_position("TSLA")
    assert pos is not None and pos.qty == pytest.approx(-100.0)

    # 2. Crypto short is unconditionally blocked at broker layer
    assert (
        broker.rebalance_to_weight("BTC/USD", target_weight=-0.10, price=50_000.0, equity=100_000.0)
        is None
    )

    # 3. Flipping Short -> Long closes the short cleanly first (no crossing order)
    r_flip = broker.rebalance_to_weight("TSLA", target_weight=0.10, price=98.0, equity=100_000.0)
    assert r_flip is not None
    assert r_flip.reason == "direction_flip_close"
    assert r_flip.side == "buy"
    assert broker.get_position("TSLA") is None


def test_universal_pooled_trainer_and_full_universe_loop(tmp_path: Path) -> None:
    symbols = ("SPY", "QQQ", "NVDA", "BTC/USD", "ETH/USD")
    bars_map = {
        sym: generate_synthetic_bars(symbol=sym, seed=42 + i)[0] for i, sym in enumerate(symbols)
    }
    fused = build_multi_asset_features(bars_map, timeframe="1Hour", anchor_symbols=symbols)

    onnx_path = tmp_path / "universal_gnc_sequence.onnx"
    summary = train_universal_onnx_model(
        fused_features_by_symbol=fused,
        output_onnx_path=onnx_path,
        config=UniversalTrainConfig(
            seq_len=12,
            conv_channels=16,
            hidden_size=16,
            epochs=2,
            batch_size=64,
            max_windows_per_symbol=200,
        ),
    )
    assert onnx_path.exists()
    assert summary["n_symbols"] == 5
    assert float(summary["parity_max_abs_diff"]) < 1e-3

    # Wire full-universe ScreenedUniverse + CrossSectionalPortfolioAllocator into PaperTradingLoop
    universe = ScreenedUniverse(
        equities=("SPY", "QQQ", "NVDA"),
        crypto=("BTC/USD", "ETH/USD"),
        shortable_symbols=frozenset({"SPY", "QQQ", "NVDA"}),
        dollar_volumes={s: 1e7 for s in symbols},
        scanned_equities_count=13500,
        scanned_crypto_count=33,
    )
    broker = SimulatedPaperBroker(initial_cash=100_000.0)
    metrics = TelemetryMetrics()
    loop = PaperTradingLoop(
        broker=broker,
        batch_bar_provider=lambda syms: {s: bars_map[s].iloc[:260].copy() for s in syms},
        universe_provider=lambda: universe,
        allocator=CrossSectionalPortfolioAllocator(AllocatorConfig(entry_threshold=0.05)),
        predictor=KalmanProportionalStrategy(),
        metrics=metrics,
        loop_config=LoopConfig(symbols=symbols, strategy_name="universal_test"),
        controller_config=ControllerConfig(allow_short=True, min_rebalance_delta=0.01),
    )
    results = loop.run_once()
    assert len(results) == 5
    assert all(r.direction in ("long", "flat", "short") for r in results)
    assert all(np.isfinite(r.action.target_weight) for r in results)

    # Regression check: loop must strictly preserve allocator's gross & short exposure caps
    gross = sum(abs(r.action.target_weight) for r in results)
    short = sum(abs(r.action.target_weight) for r in results if r.action.target_weight < 0.0)
    assert gross <= 1.0 + 1e-9
    assert short <= 0.40 + 1e-9


def test_small_account_100_usd_uses_fractional_fallback_and_blocks_shorts() -> None:
    """A $100 account must trade high-priced stocks fractionally and auto-disable shorting."""
    broker = SimulatedPaperBroker(
        initial_cash=100.0,
        safety=BrokerSafetyConfig(
            min_order_notional_usd=50.0,
            allow_fractional_fallback=True,
            min_short_equity_usd=2_000.0,
        ),
    )

    # 1. Buying $15 of $720 SPY automatically falls back to fractional SIMPLE order
    rec_spy = broker.rebalance_to_weight("SPY", target_weight=0.15, price=720.0, equity=100.0)
    assert rec_spy is not None
    assert rec_spy.side == "buy"
    assert rec_spy.order_class == "simple"
    assert rec_spy.reason == "fractional_fallback"
    assert rec_spy.stop_loss_price is None
    assert 0.0 < rec_spy.qty < 1.0
    assert rec_spy.notional_usd == pytest.approx(15.0, abs=0.05)

    # 2. Attempting to short TSLA with $100 equity (< $2,000 FINRA floor) is automatically blocked
    rec_short = broker.rebalance_to_weight("TSLA", target_weight=-0.15, price=350.0, equity=100.0)
    assert rec_short is None
    assert broker.get_position("TSLA") is None

    # 3. Buying $15 of $50,000 BTC/USD works fractionally as well
    rec_btc = broker.rebalance_to_weight(
        "BTC/USD", target_weight=0.15, price=50_000.0, equity=100.0
    )
    assert rec_btc is not None
    assert rec_btc.qty == pytest.approx(0.0003, abs=1e-6)

    # 4. Flattening the fractional SPY position closes cleanly
    rec_close = broker.rebalance_to_weight("SPY", target_weight=0.0, price=730.0, equity=100.2)
    assert rec_close is not None
    assert rec_close.reason == "flatten_to_cash"
    assert broker.get_position("SPY") is None
