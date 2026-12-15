"""Alpaca Market Data API historical bar fetcher for US equities/ETFs and 24/7 crypto."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, StockBarsRequest

from gnc_quant.config import Settings
from gnc_quant.data.schema import is_crypto_symbol, normalize_bars_df, parse_timeframe
from gnc_quant.data.storage import ParquetBarStore

logger = logging.getLogger(__name__)

# Earliest reliable historical availability on Alpaca Market Data API
DEFAULT_EQUITY_EARLIEST = datetime(2016, 1, 1, tzinfo=UTC)
DEFAULT_CRYPTO_EARLIEST = datetime(2021, 1, 1, tzinfo=UTC)


class AlpacaHistoricalFetcher:
    """Unified historical OHLCV bar fetcher for Alpaca US Equities and Crypto."""

    def __init__(
        self,
        api_key: str | None = None,
        secret_key: str | None = None,
        feed: DataFeed = DataFeed.IEX,
        adjustment: Adjustment = Adjustment.ALL,
        hybrid_sip: bool = True,
        sip_delay_minutes: int = 16,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self._secret_key = (secret_key or "").strip()
        self.feed = feed
        self.adjustment = adjustment
        self.hybrid_sip = hybrid_sip
        self.sip_delay_minutes = max(16, int(sip_delay_minutes))

        self._stock_client: StockHistoricalDataClient | None = None
        self._crypto_client: CryptoHistoricalDataClient | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        feed: DataFeed = DataFeed.IEX,
        adjustment: Adjustment = Adjustment.ALL,
        hybrid_sip: bool = True,
    ) -> AlpacaHistoricalFetcher:
        """Construct a fetcher from typed application settings."""
        return cls(
            api_key=settings.alpaca_api_key.get_secret_value(),
            secret_key=settings.alpaca_secret_key.get_secret_value(),
            feed=feed,
            adjustment=adjustment,
            hybrid_sip=hybrid_sip,
        )

    def _get_stock_client(self) -> StockHistoricalDataClient:
        if self._stock_client is None:
            if not self._api_key or not self._secret_key:
                raise RuntimeError(
                    "Alpaca API credentials are required for US equity bars. "
                    "Copy .env.example to .env and set ALPACA_API_KEY and ALPACA_SECRET_KEY."
                )
            self._stock_client = StockHistoricalDataClient(
                api_key=self._api_key,
                secret_key=self._secret_key,
            )
        return self._stock_client

    def _get_crypto_client(self) -> CryptoHistoricalDataClient:
        if self._crypto_client is None:
            # Alpaca crypto historical data can be queried with or without API keys.
            if self._api_key and self._secret_key:
                self._crypto_client = CryptoHistoricalDataClient(
                    api_key=self._api_key,
                    secret_key=self._secret_key,
                )
            else:
                self._crypto_client = CryptoHistoricalDataClient()
        return self._crypto_client

    def _fetch_stock_barset_hybrid(
        self,
        symbol_or_symbols: str | list[str],
        timeframe,
        start_dt: datetime,
        end_dt: datetime,
    ) -> list[pd.DataFrame]:
        """Fetch consolidated SIP bars older than 16 min (free) + live IEX tail.

        Falls back transparently to pure ``self.feed`` if SIP is unavailable.
        """
        client = self._get_stock_client()
        if not self.hybrid_sip or self.feed != DataFeed.IEX:
            req = StockBarsRequest(
                symbol_or_symbols=symbol_or_symbols,
                timeframe=timeframe,
                start=start_dt,
                end=end_dt,
                feed=self.feed,
                adjustment=self.adjustment,
            )
            df = client.get_stock_bars(req).df
            return [df] if not df.empty else []

        sip_cutoff = datetime.now(tz=UTC) - timedelta(minutes=self.sip_delay_minutes)
        frames: list[pd.DataFrame] = []

        # 1. Live IEX tail first (lower priority on timestamp overlap with keep='last')
        if end_dt > sip_cutoff:
            tail_start = max(start_dt, sip_cutoff - timedelta(hours=2))
            try:
                iex_req = StockBarsRequest(
                    symbol_or_symbols=symbol_or_symbols,
                    timeframe=timeframe,
                    start=tail_start,
                    end=end_dt,
                    feed=DataFeed.IEX,
                    adjustment=self.adjustment,
                )
                iex_df = client.get_stock_bars(iex_req).df
                if not iex_df.empty:
                    frames.append(iex_df)
            except Exception as exc:
                logger.warning("Hybrid IEX tail fetch failed (%s).", exc)

        # 2. Full consolidated SIP history up to sip_cutoff (free on Alpaca!)
        if start_dt < sip_cutoff:
            sip_end = min(end_dt, sip_cutoff)
            try:
                sip_req = StockBarsRequest(
                    symbol_or_symbols=symbol_or_symbols,
                    timeframe=timeframe,
                    start=start_dt,
                    end=sip_end,
                    feed=DataFeed.SIP,
                    adjustment=self.adjustment,
                )
                sip_df = client.get_stock_bars(sip_req).df
                if not sip_df.empty:
                    frames.append(sip_df)
            except Exception as exc:
                logger.warning("Hybrid SIP fetch failed (%s); falling back to IEX.", exc)
                fb_req = StockBarsRequest(
                    symbol_or_symbols=symbol_or_symbols,
                    timeframe=timeframe,
                    start=start_dt,
                    end=sip_end,
                    feed=DataFeed.IEX,
                    adjustment=self.adjustment,
                )
                fb_df = client.get_stock_bars(fb_req).df
                if not fb_df.empty:
                    frames.append(fb_df)

        return frames

    def fetch_bars(
        self,
        symbol: str,
        timeframe: str = "1Hour",
        start: datetime | None = None,
        end: datetime | None = None,
        days: int = 365,
    ) -> pd.DataFrame:
        """Fetch and normalize historical bars for a single equity or crypto symbol."""
        end_dt = end or datetime.now(tz=UTC)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=UTC)

        start_dt = start or (end_dt - timedelta(days=days))
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=UTC)

        tf = parse_timeframe(timeframe)
        sym = symbol.strip().upper()

        if is_crypto_symbol(sym):
            request = CryptoBarsRequest(
                symbol_or_symbols=sym,
                timeframe=tf,
                start=start_dt,
                end=end_dt,
            )
            barset = self._get_crypto_client().get_crypto_bars(request)
            raw_frames = [barset.df] if not barset.df.empty else []
        else:
            raw_frames = self._fetch_stock_barset_hybrid(
                symbol_or_symbols=sym,
                timeframe=tf,
                start_dt=start_dt,
                end_dt=end_dt,
            )

        if not raw_frames:
            return normalize_bars_df(pd.DataFrame(), symbol=sym)

        parts: list[pd.DataFrame] = []
        for raw_df in raw_frames:
            if raw_df.empty:
                continue
            if isinstance(raw_df.index, pd.MultiIndex):
                if sym in raw_df.index.get_level_values(0):
                    sub = raw_df.xs(sym, level=0)
                else:
                    sub = raw_df.reset_index(level=0, drop=True)
            else:
                sub = raw_df
            parts.append(sub.reset_index())

        if not parts:
            return normalize_bars_df(pd.DataFrame(), symbol=sym)
        return normalize_bars_df(pd.concat(parts, ignore_index=True), symbol=sym)

    def fetch_max_history(
        self,
        symbol: str,
        timeframe: str = "1Hour",
        earliest: datetime | None = None,
        end: datetime | None = None,
        chunk_days: int = 365,
    ) -> pd.DataFrame:
        """Fetch maximum available history in chunks from ``earliest`` up to ``end``."""
        sym = symbol.strip().upper()
        end_dt = end or datetime.now(tz=UTC)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=UTC)

        if earliest is not None:
            start_dt = earliest if earliest.tzinfo is not None else earliest.replace(tzinfo=UTC)
        else:
            start_dt = DEFAULT_CRYPTO_EARLIEST if is_crypto_symbol(sym) else DEFAULT_EQUITY_EARLIEST

        chunks: list[pd.DataFrame] = []
        cursor = start_dt
        step = timedelta(days=max(30, chunk_days))

        while cursor < end_dt:
            chunk_end = min(cursor + step, end_dt)
            part = self.fetch_bars(
                symbol=sym,
                timeframe=timeframe,
                start=cursor,
                end=chunk_end,
            )
            if not part.empty:
                chunks.append(part)
            cursor = chunk_end

        if not chunks:
            return normalize_bars_df(pd.DataFrame(), symbol=sym)
        combined = pd.concat(chunks, ignore_index=True)
        return normalize_bars_df(combined, symbol=sym)

    def fetch_bars_batch(
        self,
        symbols: Iterable[str],
        timeframe: str = "1Hour",
        start: datetime | None = None,
        end: datetime | None = None,
        days: int = 30,
        chunk_size: int = 25,
    ) -> dict[str, pd.DataFrame]:
        """Fetch historical bars for many symbols efficiently using Alpaca batch requests."""
        end_dt = end or datetime.now(tz=UTC)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=UTC)

        start_dt = start or (end_dt - timedelta(days=days))
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=UTC)

        tf = parse_timeframe(timeframe)
        norm_syms = [s.strip().upper() for s in symbols]
        eq_syms = [s for s in norm_syms if not is_crypto_symbol(s)]
        cr_syms = [s for s in norm_syms if is_crypto_symbol(s)]

        results: dict[str, pd.DataFrame] = {}

        per_sym_parts: dict[str, list[pd.DataFrame]] = {}

        def _extract_barset(raw_df: pd.DataFrame, expected: list[str]) -> None:
            if raw_df.empty:
                return
            if isinstance(raw_df.index, pd.MultiIndex):
                present = set(raw_df.index.get_level_values(0).unique())
                for sym in expected:
                    if sym not in present:
                        continue
                    sub = raw_df.xs(sym, level=0).reset_index()
                    per_sym_parts.setdefault(sym, []).append(sub)
            elif len(expected) == 1:
                per_sym_parts.setdefault(expected[0], []).append(raw_df.reset_index())

        for i in range(0, len(eq_syms), chunk_size):
            batch = eq_syms[i : i + chunk_size]
            for raw_df in self._fetch_stock_barset_hybrid(
                symbol_or_symbols=batch,
                timeframe=tf,
                start_dt=start_dt,
                end_dt=end_dt,
            ):
                _extract_barset(raw_df, batch)

        for i in range(0, len(cr_syms), chunk_size):
            batch = cr_syms[i : i + chunk_size]
            req = CryptoBarsRequest(
                symbol_or_symbols=batch,
                timeframe=tf,
                start=start_dt,
                end=end_dt,
            )
            _extract_barset(self._get_crypto_client().get_crypto_bars(req).df, batch)

        for sym, parts in per_sym_parts.items():
            clean = normalize_bars_df(pd.concat(parts, ignore_index=True), symbol=sym)
            if not clean.empty:
                results[sym] = clean

        return results

    def fetch_and_store_universe(
        self,
        symbols: Iterable[str],
        store: ParquetBarStore | None = None,
        timeframe: str = "1Hour",
        start: datetime | None = None,
        end: datetime | None = None,
        days: int = 365,
        max_history: bool = False,
    ) -> dict[str, Path]:
        """Fetch historical bars for multiple symbols and upsert them into Parquet storage."""
        bar_store = store or ParquetBarStore()
        saved: dict[str, Path] = {}
        for sym in symbols:
            if max_history:
                df = self.fetch_max_history(
                    symbol=sym,
                    timeframe=timeframe,
                    earliest=start,
                    end=end,
                )
            else:
                df = self.fetch_bars(
                    symbol=sym,
                    timeframe=timeframe,
                    start=start,
                    end=end,
                    days=days,
                )
            if not df.empty:
                saved[sym] = bar_store.upsert(df, symbol=sym, timeframe=timeframe)
        return saved
