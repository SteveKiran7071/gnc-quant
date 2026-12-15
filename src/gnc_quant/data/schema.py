"""Canonical market bar schema, validation, and timeframe utilities."""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
import pandas as pd
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

AssetClass = Literal["equity", "crypto"]

CANONICAL_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "symbol",
    "asset_class",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "vwap",
    "trade_count",
)

REQUIRED_OHLCV_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
)

_TIMEFRAME_PATTERN = re.compile(r"^(\d+)(Min|Hour|Day|Week|Month)$", re.IGNORECASE)

_UNIT_MAP: dict[str, TimeFrameUnit] = {
    "min": TimeFrameUnit.Minute,
    "hour": TimeFrameUnit.Hour,
    "day": TimeFrameUnit.Day,
    "week": TimeFrameUnit.Week,
    "month": TimeFrameUnit.Month,
}

_UNIT_SECONDS: dict[str, float] = {
    "min": 60.0,
    "hour": 3600.0,
    "day": 86400.0,
    "week": 7.0 * 86400.0,
    "month": 30.0 * 86400.0,
}


def is_crypto_symbol(symbol: str) -> bool:
    """Return True if the ticker uses Alpaca's BASE/QUOTE crypto format (e.g. BTC/USD)."""
    return "/" in symbol


def infer_asset_class(symbol: str) -> AssetClass:
    """Infer whether a symbol is a US equity/ETF or a 24/7 crypto pair."""
    return "crypto" if is_crypto_symbol(symbol) else "equity"


def symbol_to_slug(symbol: str) -> str:
    """Convert a ticker symbol to a filesystem-safe slug (e.g. BTC/USD -> BTC_USD)."""
    return symbol.strip().upper().replace("/", "_").replace(" ", "_")


def parse_timeframe(timeframe: str) -> TimeFrame:
    """Parse a canonical timeframe string (e.g. '1Hour', '1Day', '15Min') to Alpaca TimeFrame."""
    match = _TIMEFRAME_PATTERN.match(timeframe.strip())
    if not match:
        raise ValueError(
            f"Unsupported timeframe '{timeframe}'. Expected format like '1Min', '15Min', "
            "'1Hour', '1Day', '1Week', or '1Month'."
        )
    amount = int(match.group(1))
    unit_key = match.group(2).lower()
    if amount <= 0:
        raise ValueError(f"Timeframe amount must be positive, got {amount}.")
    return TimeFrame(amount=amount, unit=_UNIT_MAP[unit_key])


def timeframe_to_seconds(timeframe: str) -> float:
    """Convert a canonical timeframe string to its nominal bar duration in seconds."""
    match = _TIMEFRAME_PATTERN.match(timeframe.strip())
    if not match:
        raise ValueError(f"Unsupported timeframe '{timeframe}'.")
    amount = int(match.group(1))
    unit_key = match.group(2).lower()
    return float(amount) * _UNIT_SECONDS[unit_key]


def normalize_bars_df(
    df: pd.DataFrame,
    symbol: str,
    asset_class: AssetClass | None = None,
) -> pd.DataFrame:
    """Normalize a raw OHLCV DataFrame into the canonical GNC-Quant bar schema.

    Guarantees:
    - UTC timezone-aware ``timestamp`` column sorted strictly ascending with duplicates removed
    - Finite strictly positive OHLC prices and non-negative volumes
    - Consistent column order matching ``CANONICAL_COLUMNS``
    """
    if df.empty:
        return pd.DataFrame(columns=list(CANONICAL_COLUMNS))

    out = df.copy()
    if "timestamp" not in out.columns and isinstance(out.index, pd.DatetimeIndex):
        out = out.reset_index(names="timestamp")

    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in out.columns]
    if missing:
        raise ValueError(f"Bars DataFrame missing required columns: {missing}")

    resolved_class: AssetClass = asset_class or infer_asset_class(symbol)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out["symbol"] = symbol.strip().upper()
    out["asset_class"] = resolved_class

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    if "vwap" not in out.columns:
        out["vwap"] = (out["high"] + out["low"] + out["close"]) / 3.0
    else:
        out["vwap"] = pd.to_numeric(out["vwap"], errors="coerce").astype("float64")
        out["vwap"] = out["vwap"].fillna((out["high"] + out["low"] + out["close"]) / 3.0)

    if "trade_count" not in out.columns:
        out["trade_count"] = 0.0
    else:
        out["trade_count"] = (
            pd.to_numeric(out["trade_count"], errors="coerce").fillna(0.0).astype("float64")
        )

    out = out.sort_values("timestamp", kind="mergesort")
    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    out = out.loc[:, list(CANONICAL_COLUMNS)].reset_index(drop=True)

    validate_bars_df(out)
    return out


def validate_bars_df(df: pd.DataFrame) -> None:
    """Raise ValueError if a canonical bars DataFrame violates data quality invariants."""
    missing = [col for col in CANONICAL_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Bars DataFrame missing canonical columns: {missing}")

    if df.empty:
        return

    ts = df["timestamp"]
    if not isinstance(ts.dtype, pd.DatetimeTZDtype):
        raise ValueError("Column 'timestamp' must be timezone-aware (UTC).")
    if not ts.is_monotonic_increasing:
        raise ValueError("Column 'timestamp' must be monotonically increasing.")
    if ts.duplicated().any():
        raise ValueError("Column 'timestamp' contains duplicate timestamps.")

    for col in ("open", "high", "low", "close"):
        vals = df[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Column '{col}' contains non-finite values.")
        if np.any(vals <= 0.0):
            raise ValueError(f"Column '{col}' contains non-positive prices.")

    if (df["high"] < df["low"]).any():
        raise ValueError("Detected bars where 'high' < 'low'.")

    vol = df["volume"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(vol)) or np.any(vol < 0.0):
        raise ValueError("Column 'volume' contains NaN, inf, or negative values.")
