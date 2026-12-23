"""Paper-trading broker abstraction, Alpaca paper client, and Long/Short order safety guards."""

from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, OrderType, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)
from pydantic import BaseModel, Field

from gnc_quant.config import LIVE_TRADING_CONFIRMATION_PHRASE, Settings
from gnc_quant.data.schema import is_crypto_symbol

logger = logging.getLogger(__name__)


class BrokerSafetyConfig(BaseModel):
    """Hard actuation safety interlocks enforced before every broker order."""

    min_order_notional_usd: float = Field(default=50.0, ge=1.0)
    min_order_equity_fraction: float = Field(
        default=0.01,
        gt=0.0,
        le=0.5,
        description="Dynamic minimum order floor for small accounts (equity * fraction, min $1).",
    )
    min_order_notional_floor_usd: float = Field(default=1.0, ge=1.0)
    max_order_notional_usd: float = Field(default=25_000.0, gt=0.0)
    max_orders_per_minute: int = Field(default=25, ge=1, le=120)
    stop_loss_pct: float = Field(default=0.04, gt=0.0, le=0.5)
    take_profit_pct: float | None = Field(default=None, gt=0.0, le=2.0)
    allow_fractional_fallback: bool = Field(
        default=True,
        description="Use fractional notional SIMPLE orders on US equities when order < 1 share.",
    )
    min_short_equity_usd: float = Field(
        default=2_000.0,
        ge=0.0,
        description="Minimum equity required before permitting equity short sales (FINRA $2k).",
    )
    dry_run: bool = Field(
        default=False,
        description="If True, log and return simulated receipts without calling Alpaca orders API.",
    )

    def effective_min_order_notional(self, equity: float) -> float:
        """Scale minimum order threshold down cleanly for small accounts (e.g. $100)."""
        scaled = max(self.min_order_notional_floor_usd, equity * self.min_order_equity_fraction)
        return float(min(self.min_order_notional_usd, scaled))


@dataclass(frozen=True)
class AccountSnapshot:
    """Point-in-time brokerage account valuation and compliance telemetry."""

    equity: float
    cash: float
    buying_power: float
    settled_cash: float | None = None
    daytrade_count: int = 0
    is_cash_account: bool = False
    pattern_day_trader: bool = False
    shorting_enabled: bool = True


@dataclass(frozen=True)
class PositionSnapshot:
    """Point-in-time open position for a single symbol (negative qty = short)."""

    symbol: str
    qty: float
    market_value: float
    avg_entry_price: float


@dataclass(frozen=True)
class OrderReceipt:
    """Normalized record of an attempted or submitted paper order."""

    symbol: str
    side: str
    qty: float
    notional_usd: float
    order_class: str
    status: str
    order_id: str
    stop_loss_price: float | None = None
    reason: str = ""


class SlidingWindowRateLimiter:
    """Enforces a strict maximum number of order submissions per rolling 60-second window."""

    def __init__(self, max_per_minute: int) -> None:
        self.max_per_minute = max_per_minute
        self._timestamps: deque[float] = deque()

    def allow(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        cutoff = t - 60.0
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) >= self.max_per_minute:
            return False
        self._timestamps.append(t)
        return True


def compute_adaptive_stop_pct(
    annual_vol: float,
    *,
    is_crypto: bool = False,
    vol_multiple: float = 2.5,
    min_pct: float = 0.02,
    max_pct: float = 0.065,
    fallback_pct: float = 0.04,
) -> float:
    """Scale OTO stop-loss distance proportionally to Kalman daily volatility."""
    if not math.isfinite(annual_vol) or annual_vol <= 0.0:
        return fallback_pct
    days_per_year = 365.0 if is_crypto else 252.0
    daily_vol = annual_vol / math.sqrt(days_per_year)
    return float(max(min_pct, min(max_pct, vol_multiple * daily_vol)))


class PaperBroker(ABC):
    """Abstract paper-trading broker interface shared by Alpaca Paper and local simulation."""

    @abstractmethod
    def get_account(self) -> AccountSnapshot:
        """Fetch current paper account equity, cash, and buying power."""

    @abstractmethod
    def get_all_positions(self) -> list[PositionSnapshot]:
        """Return all currently open paper positions."""

    @abstractmethod
    def get_position(self, symbol: str) -> PositionSnapshot | None:
        """Return open position for ``symbol``, or None if flat."""

    def is_equity_market_open(self) -> bool:
        """Return True if US equity markets are open for regular-session trading."""
        return True

    def get_open_working_order_symbols(self) -> set[str]:
        """Return symbols that currently have an open non-stop (market/limit) order in flight."""
        return set()

    def get_today_equity_entry_symbols(self) -> set[str]:
        """Return US equity symbols with filled opening orders earlier today (for PDT tracking)."""
        return set()

    @abstractmethod
    def rebalance_to_weight(
        self,
        symbol: str,
        target_weight: float,
        price: float,
        equity: float,
        emergency_flatten: bool = False,
        equity_market_open: bool | None = None,
        open_working_symbols: set[str] | None = None,
        stop_loss_pct_override: float | None = None,
    ) -> OrderReceipt | None:
        """Compute delta and submit a bounded Long/Flat/Short paper order (or None)."""


def _normalize_alpaca_position_symbol(symbol: str) -> str:
    """Alpaca crypto positions often report 'BTCUSD' whereas data uses 'BTC/USD'."""
    return symbol.strip().upper().replace("/", "")


def _canonicalize_position_symbol(raw_symbol: str) -> str:
    sym = raw_symbol.strip().upper()
    if "/" not in sym and sym.endswith("USD") and len(sym) > 5:
        return f"{sym[:-3]}/USD"
    return sym


class AlpacaPaperBroker(PaperBroker):
    """Alpaca Trading broker with dual-key paper/live interlock and Long/Short OTO guards."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        safety: BrokerSafetyConfig | None = None,
        trading_mode: str = "paper",
        confirm_live_trading: str = "",
    ) -> None:
        mode = trading_mode.strip().lower()
        clean_key = api_key.strip()
        clean_secret = secret_key.strip()

        if mode == "live":
            if confirm_live_trading.strip() != LIVE_TRADING_CONFIRMATION_PHRASE:
                raise RuntimeError(
                    "Refusing to initialize live broker without exact confirmation phrase "
                    f"({LIVE_TRADING_CONFIRMATION_PHRASE})."
                )
            if clean_key.startswith("PK"):
                raise RuntimeError(
                    "Refusing to initialize live broker with an Alpaca Paper API key (PK...)."
                )
        elif mode == "paper":
            if clean_key.startswith("AK"):
                raise RuntimeError(
                    "Refusing to initialize paper broker with an Alpaca Live API key (AK...)."
                )
        else:
            raise RuntimeError(f"Unsupported trading_mode: '{trading_mode}'.")

        if not clean_key or not clean_secret:
            raise RuntimeError(
                "Alpaca API credentials are missing. "
                "Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env or k8s Secret."
            )

        self.trading_mode = mode
        self.safety = safety or BrokerSafetyConfig()
        self._rate_limiter = SlidingWindowRateLimiter(self.safety.max_orders_per_minute)
        use_paper = mode != "live"
        if not use_paper:
            logger.warning(
                "LIVE REAL-MONEY TRADING MODE ARMED (dry_run=%s). All risk interlocks active.",
                self.safety.dry_run,
            )
        self._client = TradingClient(
            api_key=clean_key,
            secret_key=clean_secret,
            paper=use_paper,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        safety: BrokerSafetyConfig | None = None,
    ) -> AlpacaPaperBroker:
        return cls(
            api_key=settings.alpaca_api_key.get_secret_value(),
            secret_key=settings.alpaca_secret_key.get_secret_value(),
            safety=safety,
            trading_mode=settings.trading_mode,
            confirm_live_trading=settings.confirm_live_trading,
        )

    def get_account(self) -> AccountSnapshot:
        acct = self._client.get_account()
        mult = float(getattr(acct, "multiplier", 2) or 2)
        is_cash = mult <= 1.0
        cash_val = float(acct.cash)
        raw_nmbp = getattr(acct, "non_marginable_buying_power", None)
        if is_cash and raw_nmbp is not None:
            settled_cash = max(0.0, float(raw_nmbp))
        else:
            settled_cash = max(0.0, cash_val)
        return AccountSnapshot(
            equity=float(acct.equity),
            cash=cash_val,
            buying_power=float(acct.buying_power),
            settled_cash=settled_cash,
            daytrade_count=int(getattr(acct, "daytrade_count", 0) or 0),
            is_cash_account=is_cash,
            pattern_day_trader=bool(getattr(acct, "pattern_day_trader", False)),
            shorting_enabled=bool(getattr(acct, "shorting_enabled", not is_cash)),
        )

    def get_all_positions(self) -> list[PositionSnapshot]:
        positions: list[PositionSnapshot] = []
        for pos in self._client.get_all_positions():
            raw_sym = str(pos.symbol).upper()
            asset_cls = str(getattr(pos, "asset_class", "")).lower()
            sym = _canonicalize_position_symbol(raw_sym) if "crypto" in asset_cls else raw_sym
            positions.append(
                PositionSnapshot(
                    symbol=sym,
                    qty=float(pos.qty),
                    market_value=float(pos.market_value),
                    avg_entry_price=float(pos.avg_entry_price),
                )
            )
        return positions

    def get_position(self, symbol: str) -> PositionSnapshot | None:
        sym = symbol.strip().upper()
        alt = _normalize_alpaca_position_symbol(sym)
        for pos in self._client.get_all_positions():
            pos_sym = str(pos.symbol).upper()
            if pos_sym in (sym, alt):
                return PositionSnapshot(
                    symbol=sym,
                    qty=float(pos.qty),
                    market_value=float(pos.market_value),
                    avg_entry_price=float(pos.avg_entry_price),
                )
        return None

    def is_equity_market_open(self) -> bool:
        """Query Alpaca market clock; fails closed (False) on API error."""
        try:
            clock = self._client.get_clock()
            return bool(getattr(clock, "is_open", False))
        except Exception:
            logger.warning("Failed to query Alpaca market clock; treating equity market as closed.")
            return False

    def get_open_working_order_symbols(self) -> set[str]:
        """Return symbols with open market/limit orders (ignores child stop-loss legs)."""
        working: set[str] = set()
        stop_types = {OrderType.STOP, OrderType.STOP_LIMIT, OrderType.TRAILING_STOP}
        try:
            open_orders = self._client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
            for order in open_orders:
                otype = getattr(order, "type", None) or getattr(order, "order_type", None)
                if otype in stop_types:
                    continue
                raw_sym = str(getattr(order, "symbol", "")).upper()
                if not raw_sym:
                    continue
                working.add(raw_sym)
                working.add(_canonicalize_position_symbol(raw_sym))
        except Exception:
            logger.warning("Failed to query open working orders from Alpaca.")
        return working

    def get_today_equity_entry_symbols(self) -> set[str]:
        """Return US equity symbols with filled orders since midnight US/Eastern (PDT guard)."""
        entries: set[str] = set()
        try:
            et_tz = ZoneInfo("America/New_York")
            now_et = datetime.now(tz=et_tz)
            midnight_utc = now_et.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(UTC)
            orders = self._client.get_orders(
                GetOrdersRequest(status=QueryOrderStatus.CLOSED, after=midnight_utc, limit=200)
            )
            for order in orders:
                status = str(getattr(order, "status", "")).lower()
                if "filled" not in status:
                    continue
                raw_sym = str(getattr(order, "symbol", "")).upper()
                if not raw_sym or is_crypto_symbol(raw_sym):
                    continue
                side = str(getattr(order, "side", "")).lower()
                if "buy" in side:
                    entries.add(raw_sym)
        except Exception:
            logger.warning("Failed to hydrate today's equity entries for PDT guard.")
        return entries

    def _cancel_open_orders_for_symbol(self, symbol: str) -> None:
        """Cancel open stop-loss / pending orders for ``symbol`` before trimming or closing."""
        if self.safety.dry_run:
            return
        sym = symbol.strip().upper()
        alt = _normalize_alpaca_position_symbol(sym)
        try:
            open_orders = self._client.get_orders(
                GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym, alt])
            )
            for order in open_orders:
                oid = getattr(order, "id", None)
                if oid is not None:
                    self._client.cancel_order_by_id(oid)
        except Exception:
            logger.debug("Could not cancel open orders for %s before rebalance.", sym)

    def _close_open_position(
        self,
        symbol: str,
        pos: PositionSnapshot,
        reason: str,
    ) -> OrderReceipt:
        side = "sell" if pos.qty > 0.0 else "buy"
        if self.safety.dry_run:
            return OrderReceipt(
                symbol=symbol,
                side=side,
                qty=abs(pos.qty),
                notional_usd=abs(pos.market_value),
                order_class="simple",
                status="dry_run_closed",
                order_id="dry-run-close",
                reason=reason,
            )
        self._cancel_open_orders_for_symbol(symbol)
        close_sym = (
            _normalize_alpaca_position_symbol(symbol) if is_crypto_symbol(symbol) else symbol
        )
        order = self._client.close_position(close_sym)
        return OrderReceipt(
            symbol=symbol,
            side=side,
            qty=abs(pos.qty),
            notional_usd=abs(pos.market_value),
            order_class="simple",
            status=str(getattr(order, "status", "submitted")),
            order_id=str(getattr(order, "id", "")),
            reason=reason,
        )

    def rebalance_to_weight(
        self,
        symbol: str,
        target_weight: float,
        price: float,
        equity: float,
        emergency_flatten: bool = False,
        equity_market_open: bool | None = None,
        open_working_symbols: set[str] | None = None,
        stop_loss_pct_override: float | None = None,
    ) -> OrderReceipt | None:
        sym = symbol.strip().upper()
        is_crypto = is_crypto_symbol(sym)

        # Market clock gate: never queue US equity orders while NYSE/NASDAQ is closed
        if not is_crypto:
            mkt_open = (
                self.is_equity_market_open() if equity_market_open is None else equity_market_open
            )
            if not mkt_open:
                return None

        # In-flight order deduplication: never stack duplicate working orders for the same symbol
        if not emergency_flatten:
            in_flight = (
                self.get_open_working_order_symbols()
                if open_working_symbols is None
                else open_working_symbols
            )
            if sym in in_flight or _normalize_alpaca_position_symbol(sym) in in_flight:
                return None

        # Defense-in-depth: Alpaca spot crypto and sub-$2k accounts cannot short
        if target_weight < 0.0 and (
            is_crypto or self._is_cash_account or equity < self.safety.min_short_equity_usd
        ):
            target_weight = 0.0

        pos = self.get_position(sym)
        current_value = pos.market_value if pos is not None else 0.0
        has_open_pos = pos is not None and abs(pos.qty) > 1e-9

        # 1. Emergency flatten or intentional move to Flat (0.0)
        if has_open_pos and pos is not None:
            if emergency_flatten:
                return self._close_open_position(sym, pos, reason="emergency_flatten")
            if abs(target_weight) < 1e-6:
                return self._close_open_position(sym, pos, reason="flatten_to_cash")
            # Safe direction flip: close current side first; next cycle opens opposite side cleanly
            if (pos.qty > 0.0 and target_weight < 0.0) or (pos.qty < 0.0 and target_weight > 0.0):
                return self._close_open_position(sym, pos, reason="direction_flip_close")

        target_value = target_weight * equity
        delta_usd = target_value - current_value
        if abs(delta_usd) < self.safety.effective_min_order_notional(equity):
            return None

        # Enforce hard single-order notional cap
        capped_delta_usd = math.copysign(
            min(abs(delta_usd), self.safety.max_order_notional_usd),
            delta_usd,
        )
        side_enum = OrderSide.BUY if capped_delta_usd > 0.0 else OrderSide.SELL
        side_str = "buy" if side_enum == OrderSide.BUY else "sell"

        if not self._rate_limiter.allow():
            return OrderReceipt(
                symbol=sym,
                side=side_str,
                qty=0.0,
                notional_usd=abs(capped_delta_usd),
                order_class="none",
                status="rate_limited",
                order_id="",
                reason="max_orders_per_minute exceeded",
            )

        raw_qty = abs(capped_delta_usd) / price
        order_reason = ""

        if is_crypto:
            qty = round(raw_qty, 6)
            order_class_enum = OrderClass.SIMPLE
            tif = TimeInForce.GTC
            stop_price: float | None = None
            req = MarketOrderRequest(
                symbol=sym,
                qty=qty,
                side=side_enum,
                time_in_force=tif,
                order_class=order_class_enum,
            )
        else:
            whole_qty = int(math.floor(raw_qty))
            tif = TimeInForce.DAY

            if whole_qty < 1:
                # Small-account fractional fallback: Alpaca supports notional SIMPLE orders on longs
                is_long_flow = target_weight >= 0.0 and (pos is None or pos.qty >= 0.0)
                notional_amt = round(abs(capped_delta_usd), 2)
                if (
                    not self.safety.allow_fractional_fallback
                    or not is_long_flow
                    or notional_amt < self.safety.min_order_notional_floor_usd
                ):
                    return None
                if side_enum == OrderSide.SELL and pos is not None:
                    self._cancel_open_orders_for_symbol(sym)
                qty = round(notional_amt / price, 6)
                order_class_enum = OrderClass.SIMPLE
                stop_price = None
                order_reason = "fractional_fallback"
                req = MarketOrderRequest(
                    symbol=sym,
                    notional=notional_amt,
                    side=side_enum,
                    time_in_force=tif,
                    order_class=order_class_enum,
                )
            else:
                qty = float(whole_qty)

                # Entering/adding Long (BUY when flat or long) -> downward OTO/BRACKET stop-loss
                # Entering/adding Short (SELL when flat or short) -> upward OTO/BRACKET buy-stop
                is_opening_or_adding_long = side_enum == OrderSide.BUY and (
                    pos is None or pos.qty >= 0.0
                )
                is_opening_or_adding_short = side_enum == OrderSide.SELL and (
                    pos is None or pos.qty <= 0.0
                )

                if is_opening_or_adding_long or is_opening_or_adding_short:
                    eff_stop_pct = (
                        float(stop_loss_pct_override)
                        if (stop_loss_pct_override is not None and stop_loss_pct_override > 0.0)
                        else self.safety.stop_loss_pct
                    )
                    if is_opening_or_adding_long:
                        stop_price = round(price * (1.0 - eff_stop_pct), 2)
                        tp_price = (
                            round(price * (1.0 + self.safety.take_profit_pct), 2)
                            if self.safety.take_profit_pct is not None
                            else None
                        )
                    else:
                        stop_price = round(price * (1.0 + eff_stop_pct), 2)
                        tp_price = (
                            round(price * (1.0 - self.safety.take_profit_pct), 2)
                            if self.safety.take_profit_pct is not None
                            else None
                        )

                    if tp_price is not None:
                        order_class_enum = OrderClass.BRACKET
                        req = MarketOrderRequest(
                            symbol=sym,
                            qty=whole_qty,
                            side=side_enum,
                            time_in_force=tif,
                            order_class=order_class_enum,
                            stop_loss=StopLossRequest(stop_price=stop_price),
                            take_profit=TakeProfitRequest(limit_price=tp_price),
                        )
                    else:
                        order_class_enum = OrderClass.OTO
                        req = MarketOrderRequest(
                            symbol=sym,
                            qty=whole_qty,
                            side=side_enum,
                            time_in_force=tif,
                            order_class=order_class_enum,
                            stop_loss=StopLossRequest(stop_price=stop_price),
                        )
                else:
                    # Trimming a Long or covering part of a Short: cancel held OTO legs first
                    self._cancel_open_orders_for_symbol(sym)
                    order_class_enum = OrderClass.SIMPLE
                    stop_price = None
                    req = MarketOrderRequest(
                        symbol=sym,
                        qty=whole_qty,
                        side=side_enum,
                        time_in_force=tif,
                        order_class=order_class_enum,
                    )

        if self.safety.dry_run:
            return OrderReceipt(
                symbol=sym,
                side=side_str,
                qty=qty,
                notional_usd=qty * price,
                order_class=order_class_enum.value,
                status="dry_run",
                order_id=f"dry-run-{sym}-{int(time.time())}",
                stop_loss_price=stop_price,
                reason=order_reason,
            )

        order = self._client.submit_order(req)
        return OrderReceipt(
            symbol=sym,
            side=side_str,
            qty=qty,
            notional_usd=qty * price,
            order_class=order_class_enum.value,
            status=str(getattr(order, "status", "submitted")),
            order_id=str(getattr(order, "id", "")),
            stop_loss_price=stop_price,
            reason=order_reason,
        )


class SimulatedPaperBroker(PaperBroker):
    """In-memory paper broker supporting Long, Flat, and Short equity positions."""

    def __init__(
        self,
        initial_cash: float = 100_000.0,
        safety: BrokerSafetyConfig | None = None,
        equity_market_open: bool = True,
        is_cash_account: bool = False,
        settled_cash: float | None = None,
        daytrade_count: int = 0,
    ) -> None:
        self.safety = safety or BrokerSafetyConfig()
        self._equity_market_open = equity_market_open
        self._open_working_symbols: set[str] = set()
        self._today_equity_entries: set[str] = set()
        self._cash = float(initial_cash)
        self._is_cash_account = bool(is_cash_account)
        self._settled_cash = float(initial_cash) if settled_cash is None else float(settled_cash)
        self._daytrade_count = int(daytrade_count)
        self._positions: dict[str, tuple[float, float]] = {}  # sym -> (qty, avg_entry)
        self._last_prices: dict[str, float] = {}
        self._rate_limiter = SlidingWindowRateLimiter(self.safety.max_orders_per_minute)
        self._order_seq = 0
        self.orders: list[OrderReceipt] = []

    def set_equity_market_open(self, is_open: bool) -> None:
        self._equity_market_open = is_open

    def set_open_working_symbols(self, symbols: set[str]) -> None:
        self._open_working_symbols = {s.strip().upper() for s in symbols}

    def set_settled_cash(self, settled_cash: float) -> None:
        self._settled_cash = max(0.0, float(settled_cash))

    def set_daytrade_count(self, count: int) -> None:
        self._daytrade_count = max(0, int(count))

    def set_today_equity_entries(self, symbols: set[str]) -> None:
        self._today_equity_entries = {s.strip().upper() for s in symbols}

    def is_equity_market_open(self) -> bool:
        return self._equity_market_open

    def get_open_working_order_symbols(self) -> set[str]:
        return set(self._open_working_symbols)

    def get_today_equity_entry_symbols(self) -> set[str]:
        return set(self._today_equity_entries)

    def update_market_price(self, symbol: str, price: float) -> None:
        self._last_prices[symbol.strip().upper()] = float(price)

    def get_account(self) -> AccountSnapshot:
        pos_val = sum(
            qty * self._last_prices.get(sym, avg_px)
            for sym, (qty, avg_px) in self._positions.items()
        )
        equity = self._cash + pos_val
        settled = (
            min(max(self._settled_cash, 0.0), max(self._cash, 0.0))
            if self._is_cash_account
            else max(self._cash, 0.0)
        )
        return AccountSnapshot(
            equity=equity,
            cash=self._cash,
            buying_power=max(equity, 0.0),
            settled_cash=settled,
            daytrade_count=self._daytrade_count,
            is_cash_account=self._is_cash_account,
            pattern_day_trader=False,
            shorting_enabled=not self._is_cash_account,
        )

    def get_all_positions(self) -> list[PositionSnapshot]:
        out: list[PositionSnapshot] = []
        for sym, (qty, avg_px) in self._positions.items():
            if abs(qty) < 1e-9:
                continue
            px = self._last_prices.get(sym, avg_px)
            out.append(
                PositionSnapshot(
                    symbol=sym,
                    qty=qty,
                    market_value=qty * px,
                    avg_entry_price=avg_px,
                )
            )
        return out

    def get_position(self, symbol: str) -> PositionSnapshot | None:
        sym = symbol.strip().upper()
        if sym not in self._positions:
            return None
        qty, avg_px = self._positions[sym]
        if abs(qty) < 1e-9:
            return None
        px = self._last_prices.get(sym, avg_px)
        return PositionSnapshot(
            symbol=sym,
            qty=qty,
            market_value=qty * px,
            avg_entry_price=avg_px,
        )

    def rebalance_to_weight(
        self,
        symbol: str,
        target_weight: float,
        price: float,
        equity: float,
        emergency_flatten: bool = False,
        equity_market_open: bool | None = None,
        open_working_symbols: set[str] | None = None,
        stop_loss_pct_override: float | None = None,
    ) -> OrderReceipt | None:
        sym = symbol.strip().upper()
        is_crypto = is_crypto_symbol(sym)

        if not is_crypto:
            mkt_open = (
                self._equity_market_open if equity_market_open is None else equity_market_open
            )
            if not mkt_open:
                return None

        if not emergency_flatten:
            in_flight = (
                self._open_working_symbols if open_working_symbols is None else open_working_symbols
            )
            if sym in in_flight:
                return None

        if target_weight < 0.0 and (
            is_crypto or self._is_cash_account or equity < self.safety.min_short_equity_usd
        ):
            target_weight = 0.0

        self._last_prices[sym] = float(price)
        pos = self.get_position(sym)
        current_value = pos.market_value if pos is not None else 0.0

        if pos is not None and (
            emergency_flatten
            or abs(target_weight) < 1e-6
            or (pos.qty > 0.0 and target_weight < 0.0)
            or (pos.qty < 0.0 and target_weight > 0.0)
        ):
            self._cash += pos.qty * price
            self._positions.pop(sym, None)
            self._order_seq += 1
            reason = (
                "emergency_flatten"
                if emergency_flatten
                else ("flatten_to_cash" if abs(target_weight) < 1e-6 else "direction_flip_close")
            )
            receipt = OrderReceipt(
                symbol=sym,
                side="sell" if pos.qty > 0.0 else "buy",
                qty=abs(pos.qty),
                notional_usd=abs(pos.qty * price),
                order_class="simple",
                status="filled",
                order_id=f"sim-{self._order_seq}",
                reason=reason,
            )
            self.orders.append(receipt)
            return receipt

        delta_usd = (target_weight * equity) - current_value
        if abs(delta_usd) < self.safety.effective_min_order_notional(equity):
            return None

        capped_delta = math.copysign(
            min(abs(delta_usd), self.safety.max_order_notional_usd),
            delta_usd,
        )
        side = "buy" if capped_delta > 0.0 else "sell"
        if not self._rate_limiter.allow():
            return OrderReceipt(
                symbol=sym,
                side=side,
                qty=0.0,
                notional_usd=abs(capped_delta),
                order_class="none",
                status="rate_limited",
                order_id="",
                reason="max_orders_per_minute exceeded",
            )

        raw_qty = abs(capped_delta) / price
        order_reason = ""
        used_fractional = False
        if is_crypto:
            qty = round(raw_qty, 6)
        else:
            whole_qty = int(math.floor(raw_qty))
            if whole_qty >= 1:
                qty = float(whole_qty)
            elif (
                self.safety.allow_fractional_fallback
                and target_weight >= 0.0
                and (pos is None or pos.qty >= 0.0)
                and abs(capped_delta) >= self.safety.min_order_notional_floor_usd
            ):
                qty = round(raw_qty, 6)
                used_fractional = True
                order_reason = "fractional_fallback"
            else:
                return None
        if qty <= 0.0:
            return None

        signed_qty = qty if side == "buy" else -qty
        prev_qty, prev_avg = self._positions.get(sym, (0.0, price))
        new_qty = prev_qty + signed_qty
        self._cash -= signed_qty * price
        if self._is_cash_account and signed_qty > 0.0:
            self._settled_cash = max(0.0, self._settled_cash - (signed_qty * price))

        if abs(new_qty) < 1e-9:
            self._positions.pop(sym, None)
        else:
            if (prev_qty >= 0.0 and signed_qty > 0.0) or (prev_qty <= 0.0 and signed_qty < 0.0):
                new_avg = ((abs(prev_qty) * prev_avg) + (qty * price)) / abs(new_qty)
            else:
                new_avg = prev_avg
            self._positions[sym] = (new_qty, new_avg)

        is_opening_long = (
            not is_crypto and not used_fractional and side == "buy" and prev_qty >= 0.0
        )
        is_opening_short = (
            not is_crypto and not used_fractional and side == "sell" and prev_qty <= 0.0
        )
        eff_stop_pct = (
            float(stop_loss_pct_override)
            if (stop_loss_pct_override is not None and stop_loss_pct_override > 0.0)
            else self.safety.stop_loss_pct
        )
        if is_opening_long:
            stop_price: float | None = round(price * (1.0 - eff_stop_pct), 2)
            order_class = "oto"
        elif is_opening_short:
            stop_price = round(price * (1.0 + eff_stop_pct), 2)
            order_class = "oto"
        else:
            stop_price = None
            order_class = "simple"

        self._order_seq += 1
        receipt = OrderReceipt(
            symbol=sym,
            side=side,
            qty=qty,
            notional_usd=qty * price,
            order_class=order_class,
            status="filled",
            order_id=f"sim-{self._order_seq}",
            stop_loss_price=stop_price,
            reason=order_reason,
        )
        self.orders.append(receipt)
        return receipt
