"""Full-universe Alpaca asset discovery and dynamic liquidity screener.

Scans ALL active, tradable US equities (~13,500+) via Alpaca's batch snapshot API
plus all active non-stablecoin USD crypto pairs (~33), ranking by dollar volume to
surface the most liquid opportunities while recording exact shortability metadata.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from alpaca.data.enums import DataFeed
from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import CryptoSnapshotRequest, StockSnapshotRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import AssetClass, AssetStatus
from alpaca.trading.requests import GetAssetsRequest
from pydantic import BaseModel, Field

from gnc_quant.config import LIVE_TRADING_CONFIRMATION_PHRASE, Settings

logger = logging.getLogger(__name__)

_CLEAN_EQUITY_SYMBOL = re.compile(r"^[A-Z]{1,5}$")

STABLECOIN_PAIRS: frozenset[str] = frozenset(
    {
        "USDC/USD",
        "USDT/USD",
        "USDG/USD",
        "DAI/USD",
        "PYUSD/USD",
        "USDP/USD",
        "TUSD/USD",
        "BUSD/USD",
    }
)

# Ultra-short T-bill / money-market / cash-parking ETFs whose near-zero volatility
# inflates inverse-vol risk-adjusted scores (signal / vol) without adding real alpha.
CASH_EQUIVALENT_ETFS: frozenset[str] = frozenset(
    {
        "BIL",
        "SGOV",
        "SHV",
        "USFR",
        "TFLO",
        "JPST",
        "MINT",
        "PULS",
        "GBIL",
        "VGSH",
        "BILS",
        "TBIL",
        "CLTL",
        "BOXX",
    }
)


class UniverseScreenerConfig(BaseModel):
    """Configuration for Stage-1 full-universe liquidity & tradability screening."""

    top_n_equities: int = Field(default=50, ge=5, le=500)
    include_all_crypto: bool = True
    min_equity_price: float = Field(default=5.0, ge=0.0)
    top_n_crypto: int = Field(default=8, ge=2, le=50)
    max_crypto_spread_pct: float = Field(
        default=0.004,
        gt=0.0,
        le=0.25,
        description="Max allowed live crypto bid-ask spread (0.004 = 0.40%).",
    )
    min_crypto_dollar_volume: float = Field(
        default=1_000.0,
        ge=0.0,
        description="Minimum daily Alpaca dollar volume to exclude zero-volume altcoins.",
    )
    anchor_symbols: tuple[str, ...] = (
        "SPY",
        "QQQ",
        "NVDA",
        "TLT",
        "GLD",
        "UUP",
        "BTC/USD",
        "ETH/USD",
    )
    inverse_hedge_symbols: tuple[str, ...] = (
        "SH",
        "PSQ",
        "TBF",
    )
    excluded_equity_symbols: frozenset[str] = CASH_EQUIVALENT_ETFS
    snapshot_chunk_size: int = Field(default=1000, ge=50, le=2000)
    refresh_interval_hours: float = Field(default=6.0, ge=0.1)


@dataclass(frozen=True)
class ScreenedUniverse:
    """Result of one full-universe Alpaca scan."""

    equities: tuple[str, ...]
    crypto: tuple[str, ...]
    shortable_symbols: frozenset[str]
    dollar_volumes: dict[str, float]
    scanned_equities_count: int
    scanned_crypto_count: int

    @property
    def all_symbols(self) -> tuple[str, ...]:
        return (*self.equities, *self.crypto)


class AlpacaUniverseScreener:
    """Monitors all tradable Alpaca equities and crypto via batch snapshots."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        config: UniverseScreenerConfig | None = None,
        feed: DataFeed = DataFeed.IEX,
        trading_mode: str = "paper",
        confirm_live_trading: str = "",
    ) -> None:
        clean_key = api_key.strip()
        clean_secret = secret_key.strip()
        if not clean_key or not clean_secret:
            raise RuntimeError("Alpaca API credentials are required for universe screening.")
        mode = trading_mode.strip().lower()
        if mode == "live" and confirm_live_trading.strip() != LIVE_TRADING_CONFIRMATION_PHRASE:
            raise RuntimeError(
                "Refusing to connect universe screener to live endpoint without confirmation."
            )
        if mode not in ("paper", "live"):
            raise RuntimeError(f"Unsupported trading_mode for universe screener: '{trading_mode}'.")

        self.config = config or UniverseScreenerConfig()
        self.feed = feed
        self._trading = TradingClient(
            api_key=clean_key,
            secret_key=clean_secret,
            paper=(mode != "live"),
        )
        self._stock_data = StockHistoricalDataClient(
            api_key=clean_key,
            secret_key=clean_secret,
        )
        self._crypto_data = CryptoHistoricalDataClient(
            api_key=clean_key,
            secret_key=clean_secret,
        )
        self._cached: ScreenedUniverse | None = None
        self._cached_at: float = 0.0

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        config: UniverseScreenerConfig | None = None,
        feed: DataFeed = DataFeed.IEX,
    ) -> AlpacaUniverseScreener:
        return cls(
            api_key=settings.alpaca_api_key.get_secret_value(),
            secret_key=settings.alpaca_secret_key.get_secret_value(),
            config=config,
            feed=feed,
            trading_mode=settings.trading_mode,
            confirm_live_trading=settings.confirm_live_trading,
        )

    def get_universe(self, force_refresh: bool = False) -> ScreenedUniverse:
        """Return cached screened universe, refreshing when stale or forced."""
        age_hours = (time.monotonic() - self._cached_at) / 3600.0
        if (
            not force_refresh
            and self._cached is not None
            and age_hours < self.config.refresh_interval_hours
        ):
            return self._cached

        universe = self.scan()
        self._cached = universe
        self._cached_at = time.monotonic()
        return universe

    def scan(self) -> ScreenedUniverse:
        """Scan ALL active tradable Alpaca equities and crypto and return the Top-N liquid set."""
        t0 = time.perf_counter()

        # 1. Discover all active, tradable US equities (excluding T-bill/cash-parking ETFs)
        excluded_eq = {s.upper() for s in self.config.excluded_equity_symbols}
        eq_assets = self._trading.get_all_assets(
            GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
        )
        tradable_eq = [
            a
            for a in eq_assets
            if a.tradable
            and _CLEAN_EQUITY_SYMBOL.match(str(a.symbol))
            and str(a.symbol).upper() not in excluded_eq
        ]
        shortable_set = {
            str(a.symbol).upper()
            for a in tradable_eq
            if bool(getattr(a, "shortable", False))
            and (
                str(getattr(a, "borrow_status", "")).lower() in ("", "easy_to_borrow", "available")
                or bool(getattr(a, "easy_to_borrow", False))
            )
        }

        # 2. Discover all active, tradable non-stablecoin USD crypto pairs
        cr_assets = self._trading.get_all_assets(
            GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.CRYPTO)
        )
        crypto_symbols = sorted(
            {
                str(a.symbol).upper()
                for a in cr_assets
                if a.tradable
                and str(a.symbol).upper().endswith("/USD")
                and str(a.symbol).upper() not in STABLECOIN_PAIRS
            }
        )

        # 3. Batch snapshot scan across ALL tradable US equities to rank by dollar volume
        all_eq_syms = [str(a.symbol).upper() for a in tradable_eq]
        dollar_vols: dict[str, float] = {}
        chunk_sz = self.config.snapshot_chunk_size

        for start in range(0, len(all_eq_syms), chunk_sz):
            chunk = all_eq_syms[start : start + chunk_sz]
            try:
                snaps = self._stock_data.get_stock_snapshot(
                    StockSnapshotRequest(symbol_or_symbols=chunk, feed=self.feed)
                )
            except Exception:
                logger.warning(
                    "Snapshot batch failed for chunk %d..%d; skipping.", start, start + len(chunk)
                )
                continue

            for sym, snap in snaps.items():
                bar = snap.daily_bar
                if bar is None or float(bar.volume) <= 0.0:
                    bar = snap.previous_daily_bar
                if bar is None:
                    continue
                close_px = float(bar.close)
                vol = float(bar.volume)
                if close_px < self.config.min_equity_price or vol <= 0.0:
                    continue
                dollar_vols[str(sym).upper()] = close_px * vol

        ranked_eq = sorted(dollar_vols.keys(), key=lambda s: dollar_vols[s], reverse=True)

        # Ensure anchor equities and 1x inverse bear-hedge ETFs (SH, PSQ, TBF) are monitored
        selected_eq: list[str] = []
        anchor_eq = [s.upper() for s in self.config.anchor_symbols if "/" not in s]
        inverse_eq = [s.upper() for s in self.config.inverse_hedge_symbols if "/" not in s]
        for sym in (*anchor_eq, *inverse_eq):
            if sym not in selected_eq:
                selected_eq.append(sym)
        for sym in ranked_eq:
            if len(selected_eq) >= self.config.top_n_equities:
                break
            if sym not in selected_eq:
                selected_eq.append(sym)

        selected_cr: list[str] = []
        filtered_out_crypto = 0
        if self.config.include_all_crypto and crypto_symbols:
            try:
                cr_snaps = self._crypto_data.get_crypto_snapshot(
                    CryptoSnapshotRequest(symbol_or_symbols=crypto_symbols)
                )
                ranked_cr: list[tuple[float, str]] = []
                for sym in crypto_symbols:
                    snap = cr_snaps.get(sym)
                    q = getattr(snap, "latest_quote", None) if snap is not None else None
                    if q is None:
                        filtered_out_crypto += 1
                        continue
                    bid = float(getattr(q, "bid_price", 0.0) or 0.0)
                    ask = float(getattr(q, "ask_price", 0.0) or 0.0)
                    mid = 0.5 * (bid + ask)
                    if bid <= 0.0 or ask <= 0.0 or mid <= 0.0:
                        filtered_out_crypto += 1
                        continue
                    spread_pct = (ask - bid) / mid
                    bar = getattr(snap, "daily_bar", None)
                    day_vol = (
                        float(bar.close) * float(bar.volume)
                        if (bar is not None and float(bar.volume) > 0.0)
                        else 0.0
                    )
                    if day_vol <= 0.0:
                        prev_bar = getattr(snap, "previous_daily_bar", None)
                        if prev_bar is not None and float(prev_bar.volume) > 0.0:
                            day_vol = float(prev_bar.close) * float(prev_bar.volume)

                    if (
                        spread_pct <= self.config.max_crypto_spread_pct
                        and day_vol >= self.config.min_crypto_dollar_volume
                    ):
                        ranked_cr.append((day_vol, sym))
                        dollar_vols[sym] = day_vol
                    else:
                        filtered_out_crypto += 1

                ranked_cr.sort(key=lambda item: item[0], reverse=True)
                selected_cr = [sym for _, sym in ranked_cr[: self.config.top_n_crypto]]
            except Exception as exc:
                logger.warning(
                    "Crypto liquidity snapshot check failed (%s); falling back to anchor crypto.",
                    exc,
                )
        for sym in self.config.anchor_symbols:
            if "/" in sym and sym.upper() not in selected_cr:
                selected_cr.append(sym.upper())

        elapsed = time.perf_counter() - t0
        logger.info(
            "Full-universe Alpaca scan complete in %.2fs: scanned %d equities & %d crypto "
            "(filtered %d illiquid/wide-spread crypto) -> selected top %d equities (%d shortable) "
            "+ %d liquid crypto = %d active symbols.",
            elapsed,
            len(all_eq_syms),
            len(crypto_symbols),
            filtered_out_crypto,
            len(selected_eq),
            len(set(selected_eq) & shortable_set),
            len(selected_cr),
            len(selected_eq) + len(selected_cr),
        )
        return ScreenedUniverse(
            equities=tuple(selected_eq),
            crypto=tuple(selected_cr),
            shortable_symbols=frozenset(shortable_set),
            dollar_volumes=dollar_vols,
            scanned_equities_count=len(all_eq_syms),
            scanned_crypto_count=len(crypto_symbols),
        )
