"""CLI for ingesting Alpaca market data or generating synthetic research datasets."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from alpaca.data.enums import DataFeed

from gnc_quant.config import Settings
from gnc_quant.data.alpaca_fetcher import AlpacaHistoricalFetcher
from gnc_quant.data.storage import ParquetBarStore
from gnc_quant.data.synthetic import generate_synthetic_bars


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gnc-quant-data",
        description="Fetch Alpaca historical bars or generate synthetic bars into Parquet storage.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Symbols to ingest (defaults to Settings equity + crypto universe).",
    )
    parser.add_argument(
        "--timeframe",
        default="1Hour",
        help="Bar timeframe, e.g. 15Min, 1Hour, 1Day (default: 1Hour).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=365,
        help="Historical lookback window in calendar days for Alpaca fetch (default: 365).",
    )
    parser.add_argument(
        "--max-history",
        action="store_true",
        help="Fetch maximum available Alpaca history in chunks (2016+ equities, 2021+ crypto).",
    )
    parser.add_argument(
        "--start",
        default=None,
        help=(
            "Optional explicit UTC start date YYYY-MM-DD (used with --max-history or single fetch)."
        ),
    )
    parser.add_argument(
        "--feed",
        choices=["iex", "sip"],
        default="iex",
        help="Alpaca US equity data feed (default: iex).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw"),
        help="Output directory for Parquet bar files (default: data/raw).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate deterministic synthetic regime-switching bars offline (no API keys needed).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    symbols = (
        tuple(args.symbols)
        if args.symbols
        else (
            *settings.equity_symbols,
            *settings.crypto_symbols,
        )
    )
    store = ParquetBarStore(root_dir=args.out_dir)

    if args.synthetic:
        freq_map = {"1Min": "1min", "15Min": "15min", "1Hour": "1h", "1Day": "1D"}
        freq = freq_map.get(args.timeframe, "1h")
        base_prices = {
            "SPY": 520.0,
            "QQQ": 460.0,
            "NVDA": 130.0,
            "BTC/USD": 75000.0,
            "ETH/USD": 3200.0,
        }
        for idx, sym in enumerate(symbols):
            bars, _ = generate_synthetic_bars(
                symbol=sym,
                freq=freq,
                initial_price=base_prices.get(sym.upper(), 100.0),
                seed=42 + idx,
            )
            path = store.save(bars, symbol=sym, timeframe=args.timeframe)
            print(f"[synthetic] Saved {len(bars):5d} bars for {sym:<8s} -> {path}")
        return 0

    start_dt = (
        datetime.fromisoformat(args.start).replace(tzinfo=UTC) if args.start is not None else None
    )
    feed = DataFeed.IEX if args.feed == "iex" else DataFeed.SIP
    fetcher = AlpacaHistoricalFetcher.from_settings(settings, feed=feed)
    saved = fetcher.fetch_and_store_universe(
        symbols=symbols,
        store=store,
        timeframe=args.timeframe,
        start=start_dt,
        days=args.days,
        max_history=args.max_history,
    )
    for sym, path in saved.items():
        df = store.load(sym, args.timeframe)
        ts_min = df["timestamp"].iloc[0].strftime("%Y-%m-%d")
        ts_max = df["timestamp"].iloc[-1].strftime("%Y-%m-%d")
        print(f"[alpaca] Saved {len(df):6d} bars ({ts_min} .. {ts_max}) for {sym:<8s} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
