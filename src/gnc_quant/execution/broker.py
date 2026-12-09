"""Paper-trading broker abstraction, Alpaca paper client, and order safety interlocks."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest, StopLossRequest, TakeProfitRequest
from pydantic import BaseModel, Field

from gnc_quant.config import Settings
from gnc_quant.data.schema import is_crypto_symbol


class BrokerSafetyConfig(BaseModel):
    """Hard actuation safety interlocks enforced before every broker order."""

    min_order_notional_usd: float = Field(default=25.0, ge=1.0)
    max_order_notional_usd: float = Field(default=25_000.0, gt=0.0)
    max_orders_per_minute: int = Field(default=10, ge=1, le=120)
    stop_loss_pct: float = Field(default=0.04, gt=0.0, le=0.5)
    take_profit_pct: float | None = Field(default=None, gt=0.0, le=2.0)
    dry_run: bool = Field(
        default=False,
        description="If True, log and return simulated receipts without calling Alpaca orders API.",
    )


@dataclass(frozen=True)
class AccountSnapshot:
    """Point-in-time paper account valuation."""

    equity: float
    cash: float
    buying_power: float


@dataclass(frozen=True)
class PositionSnapshot:
    """Point-in-time open position for a single symbol."""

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


class PaperBroker(ABC):
    """Abstract paper-trading broker interface shared by Alpaca Paper and local simulation."""

    @abstractmethod
    def get_account(self) -> AccountSnapshot:
        """Fetch current paper account equity, cash, and buying power."""

    @abstractmethod
    def get_position(self, symbol: str) -> PositionSnapshot | None:
        """Return open position for ``symbol``, or None if flat."""

    @abstractmethod
    def rebalance_to_weight(
        self,
        symbol: str,
        target_weight: float,
        price: float,
        equity: float,
        emergency_flatten: bool = False,
    ) -> OrderReceipt | None:
        """Compute delta and submit a bounded paper order (or None if below threshold)."""


def _normalize_alpaca_position_symbol(symbol: str) -> str:
    """Alpaca crypto positions often report 'BTCUSD' whereas data uses 'BTC/USD'."""
    return symbol.strip().upper().replace("/", "")


class AlpacaPaperBroker(PaperBroker):
    """Alpaca Paper Trading broker with hardcoded ``paper=True`` and order safety guards."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        safety: BrokerSafetyConfig | None = None,
        trading_mode: str = "paper",
    ) -> None:
        if trading_mode != "paper":
            raise RuntimeError(
                f"Refusing to initialize broker in non-paper mode: '{trading_mode}'."
            )
        if not api_key.strip() or not secret_key.strip():
            raise RuntimeError(
                "Alpaca Paper API credentials are missing. "
                "Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env or k8s Secret."
            )

        self.safety = safety or BrokerSafetyConfig()
        self._rate_limiter = SlidingWindowRateLimiter(self.safety.max_orders_per_minute)
        # Hard safety interlock: paper=True is unconditionally locked.
        self._client = TradingClient(
            api_key=api_key.strip(),
            secret_key=secret_key.strip(),
            paper=True,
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
        )

    def get_account(self) -> AccountSnapshot:
        acct = self._client.get_account()
        return AccountSnapshot(
            equity=float(acct.equity),
            cash=float(acct.cash),
            buying_power=float(acct.buying_power),
        )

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

    def rebalance_to_weight(
        self,
        symbol: str,
        target_weight: float,
        price: float,
        equity: float,
        emergency_flatten: bool = False,
    ) -> OrderReceipt | None:
        sym = symbol.strip().upper()
        pos = self.get_position(sym)
        current_value = pos.market_value if pos is not None else 0.0
        target_value = target_weight * equity
        delta_usd = target_value - current_value

        # Emergency kill-switch / stop-loss closes any open position immediately
        if emergency_flatten and pos is not None and abs(pos.qty) > 1e-9:
            side = "sell" if pos.qty > 0.0 else "buy"
            if self.safety.dry_run:
                return OrderReceipt(
                    symbol=sym,
                    side=side,
                    qty=abs(pos.qty),
                    notional_usd=abs(pos.market_value),
                    order_class="simple",
                    status="dry_run_closed",
                    order_id="dry-run-close",
                    reason="emergency_flatten",
                )
            close_sym = _normalize_alpaca_position_symbol(sym) if is_crypto_symbol(sym) else sym
            order = self._client.close_position(close_sym)
            return OrderReceipt(
                symbol=sym,
                side=side,
                qty=abs(pos.qty),
                notional_usd=abs(pos.market_value),
                order_class="simple",
                status=str(getattr(order, "status", "submitted")),
                order_id=str(getattr(order, "id", "")),
                reason="emergency_flatten",
            )

        if abs(delta_usd) < self.safety.min_order_notional_usd:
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

        is_crypto = is_crypto_symbol(sym)
        raw_qty = abs(capped_delta_usd) / price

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
            if whole_qty < 1:
                return None
            qty = float(whole_qty)
            tif = TimeInForce.DAY

            # Attach broker-side stop-loss (OTO / BRACKET) on equity buys
            if side_enum == OrderSide.BUY:
                stop_price = round(price * (1.0 - self.safety.stop_loss_pct), 2)
                if self.safety.take_profit_pct is not None:
                    tp_price = round(price * (1.0 + self.safety.take_profit_pct), 2)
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
        )


class SimulatedPaperBroker(PaperBroker):
    """In-memory paper broker for offline testing, CI, and synthetic ground-station demos."""

    def __init__(
        self,
        initial_cash: float = 100_000.0,
        safety: BrokerSafetyConfig | None = None,
    ) -> None:
        self.safety = safety or BrokerSafetyConfig()
        self._cash = float(initial_cash)
        self._positions: dict[str, tuple[float, float]] = {}  # sym -> (qty, avg_entry)
        self._last_prices: dict[str, float] = {}
        self._rate_limiter = SlidingWindowRateLimiter(self.safety.max_orders_per_minute)
        self._order_seq = 0
        self.orders: list[OrderReceipt] = []

    def update_market_price(self, symbol: str, price: float) -> None:
        self._last_prices[symbol.strip().upper()] = float(price)

    def get_account(self) -> AccountSnapshot:
        pos_val = sum(
            qty * self._last_prices.get(sym, avg_px)
            for sym, (qty, avg_px) in self._positions.items()
        )
        equity = self._cash + pos_val
        return AccountSnapshot(equity=equity, cash=self._cash, buying_power=max(self._cash, 0.0))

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
    ) -> OrderReceipt | None:
        sym = symbol.strip().upper()
        self._last_prices[sym] = float(price)
        pos = self.get_position(sym)
        current_value = pos.market_value if pos is not None else 0.0

        if emergency_flatten and pos is not None:
            self._cash += pos.qty * price
            self._positions.pop(sym, None)
            self._order_seq += 1
            receipt = OrderReceipt(
                symbol=sym,
                side="sell" if pos.qty > 0.0 else "buy",
                qty=abs(pos.qty),
                notional_usd=abs(pos.qty * price),
                order_class="simple",
                status="filled",
                order_id=f"sim-{self._order_seq}",
                reason="emergency_flatten",
            )
            self.orders.append(receipt)
            return receipt

        delta_usd = (target_weight * equity) - current_value
        if abs(delta_usd) < self.safety.min_order_notional_usd:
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

        is_crypto = is_crypto_symbol(sym)
        raw_qty = abs(capped_delta) / price
        qty = round(raw_qty, 6) if is_crypto else float(int(math.floor(raw_qty)))
        if qty <= 0.0:
            return None

        signed_qty = qty if side == "buy" else -qty
        prev_qty, prev_avg = self._positions.get(sym, (0.0, price))
        new_qty = prev_qty + signed_qty
        self._cash -= signed_qty * price

        if abs(new_qty) < 1e-9:
            self._positions.pop(sym, None)
        else:
            if side == "buy" and prev_qty >= 0.0:
                new_avg = ((prev_qty * prev_avg) + (qty * price)) / new_qty
            else:
                new_avg = prev_avg
            self._positions[sym] = (new_qty, new_avg)

        stop_price = (
            round(price * (1.0 - self.safety.stop_loss_pct), 2)
            if (not is_crypto and side == "buy")
            else None
        )
        order_class = "oto" if stop_price is not None else "simple"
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
        )
        self.orders.append(receipt)
        return receipt
