"""Unit tests for bar schema, Parquet storage, Alpaca client guards, and synthetic data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from gnc_quant.data import (
    AlpacaHistoricalFetcher,
    ParquetBarStore,
    generate_synthetic_bars,
    infer_asset_class,
    normalize_bars_df,
    parse_timeframe,
    symbol_to_slug,
    timeframe_to_seconds,
)


def test_symbol_and_timeframe_helpers() -> None:
    assert infer_asset_class("SPY") == "equity"
    assert infer_asset_class("BTC/USD") == "crypto"
    assert symbol_to_slug("btc/usd") == "BTC_USD"

    tf = parse_timeframe("1Hour")
    assert tf.amount == 1
    assert timeframe_to_seconds("1Hour") == 3600.0
    assert timeframe_to_seconds("15Min") == 900.0

    with pytest.raises(ValueError):
        parse_timeframe("bad_tf")


def test_normalize_bars_sorts_deduplicates_and_validates() -> None:
    raw = pd.DataFrame(
        {
            "timestamp": [
                "2025-01-02T16:00:00Z",
                "2025-01-02T15:00:00Z",
                "2025-01-02T15:00:00Z",
            ],
            "open": [101.0, 99.0, 100.0],
            "high": [102.0, 100.0, 101.5],
            "low": [100.5, 98.5, 99.5],
            "close": [101.5, 99.5, 101.0],
            "volume": [1000.0, 500.0, 750.0],
        }
    )
    clean = normalize_bars_df(raw, symbol="spy")
    assert len(clean) == 2
    assert list(clean["close"]) == [101.0, 101.5]
    assert clean["symbol"].iloc[0] == "SPY"
    assert clean["asset_class"].iloc[0] == "equity"
    assert clean["timestamp"].is_monotonic_increasing

    bad = raw.copy()
    bad.loc[0, "close"] = -5.0
    with pytest.raises(ValueError, match="non-positive"):
        normalize_bars_df(bad, symbol="SPY")

    bad_hl = raw.copy()
    bad_hl.loc[0, "high"] = 90.0
    bad_hl.loc[0, "low"] = 95.0
    with pytest.raises(ValueError, match="high"):
        normalize_bars_df(bad_hl, symbol="SPY")


def test_parquet_store_roundtrip_and_upsert(tmp_path: Path) -> None:
    bars, _ = generate_synthetic_bars(symbol="BTC/USD", freq="1h", seed=7)
    store = ParquetBarStore(root_dir=tmp_path)

    first_half = bars.iloc[:200]
    second_half = bars.iloc[150:]

    saved = store.save(first_half, symbol="BTC/USD", timeframe="1Hour")
    assert saved.exists()
    assert len(store.load("BTC/USD", "1Hour")) == 200

    store.upsert(second_half, symbol="BTC/USD", timeframe="1Hour")
    merged = store.load("BTC/USD", "1Hour")
    assert len(merged) == len(bars)
    assert merged["timestamp"].is_monotonic_increasing

    sliced = store.load(
        "BTC/USD",
        "1Hour",
        start=bars["timestamp"].iloc[50],
        end=bars["timestamp"].iloc[99],
    )
    assert len(sliced) == 50
    assert len(store.list_cached()) == 1


def test_synthetic_generator_is_deterministic() -> None:
    bars_a, truth_a = generate_synthetic_bars(symbol="SPY", seed=123)
    bars_b, truth_b = generate_synthetic_bars(symbol="SPY", seed=123)
    pd.testing.assert_frame_equal(bars_a, bars_b)
    pd.testing.assert_frame_equal(truth_a, truth_b)


def test_alpaca_equity_fetcher_requires_credentials() -> None:
    fetcher = AlpacaHistoricalFetcher(api_key="", secret_key="")
    with pytest.raises(RuntimeError, match="Alpaca API credentials"):
        fetcher.fetch_bars("SPY", timeframe="1Hour", days=5)
