"""Append-only JSONL execution & portfolio state audit ledger for persistent PVC storage."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class TradeAuditLogger:
    """Writes structured JSON-lines records of executed orders and cycle telemetry."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("Could not initialize audit directory %s: %s", self.path, exc)

    def _append(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        payload = {"timestamp": datetime.now(tz=UTC).isoformat(), **record}
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, default=str) + "\n")
        except OSError as exc:
            logger.warning("Failed to append trade audit record: %s", exc)

    def log_order(
        self,
        *,
        symbol: str,
        side: str,
        qty: float,
        notional_usd: float,
        price: float,
        order_class: str,
        status: str,
        reason: str,
        target_weight: float,
        raw_signal: float,
        stop_loss_price: float | None = None,
        order_id: str | None = None,
    ) -> None:
        self._append(
            {
                "event": "order",
                "symbol": symbol,
                "side": side,
                "qty": round(float(qty), 6),
                "notional_usd": round(float(notional_usd), 2),
                "price": round(float(price), 6),
                "order_class": order_class,
                "status": status,
                "reason": reason,
                "target_weight": round(float(target_weight), 4),
                "raw_signal": round(float(raw_signal), 4),
                "stop_loss_price": (
                    round(float(stop_loss_price), 4) if stop_loss_price is not None else None
                ),
                "order_id": order_id,
            }
        )

    def log_cycle(
        self,
        *,
        equity: float,
        cash: float,
        equity_market_open: bool,
        monitored: int,
        long_exposure: float,
        short_exposure: float,
        gross_exposure: float,
        market_vol_z: float,
        orders_submitted: int,
        kill_switch_active: bool,
        ensemble_weights: dict[str, float] | None = None,
    ) -> None:
        self._append(
            {
                "event": "cycle",
                "equity": round(float(equity), 2),
                "cash": round(float(cash), 2),
                "equity_market_open": bool(equity_market_open),
                "monitored": int(monitored),
                "long_exposure": round(float(long_exposure), 4),
                "short_exposure": round(float(short_exposure), 4),
                "gross_exposure": round(float(gross_exposure), 4),
                "market_vol_z": round(float(market_vol_z), 3),
                "orders_submitted": int(orders_submitted),
                "kill_switch_active": bool(kill_switch_active),
                "ensemble_weights": (
                    {k: round(float(v), 4) for k, v in ensemble_weights.items()}
                    if ensemble_weights
                    else None
                ),
            }
        )
