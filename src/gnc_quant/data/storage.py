"""Local Parquet storage for normalized historical market bars."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from gnc_quant.data.schema import (
    CANONICAL_COLUMNS,
    normalize_bars_df,
    symbol_to_slug,
    validate_bars_df,
)


class ParquetBarStore:
    """Read, write, and incrementally upsert OHLCV bars in Parquet format."""

    def __init__(self, root_dir: str | Path = "data/raw") -> None:
        self.root_dir = Path(root_dir)

    def path_for(self, symbol: str, timeframe: str) -> Path:
        """Return the canonical Parquet file path for a (symbol, timeframe) pair."""
        slug = symbol_to_slug(symbol)
        tf_clean = timeframe.strip()
        return self.root_dir / f"{slug}_{tf_clean}.parquet"

    def save(self, df: pd.DataFrame, symbol: str, timeframe: str) -> Path:
        """Validate and persist bars to Parquet, overwriting any existing file."""
        normalized = normalize_bars_df(df, symbol=symbol)
        target = self.path_for(symbol, timeframe)
        target.parent.mkdir(parents=True, exist_ok=True)
        normalized.to_parquet(target, engine="pyarrow", index=False)
        return target

    def load(
        self,
        symbol: str,
        timeframe: str,
        start: pd.Timestamp | str | None = None,
        end: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        """Load cached bars for a symbol/timeframe with optional UTC date filtering."""
        target = self.path_for(symbol, timeframe)
        if not target.exists():
            raise FileNotFoundError(f"No cached bars found at {target}")

        df = pd.read_parquet(target, engine="pyarrow")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        validate_bars_df(df)

        if start is not None:
            start_ts = pd.Timestamp(start)
            if start_ts.tzinfo is None:
                start_ts = start_ts.tz_localize("UTC")
            df = df.loc[df["timestamp"] >= start_ts]

        if end is not None:
            end_ts = pd.Timestamp(end)
            if end_ts.tzinfo is None:
                end_ts = end_ts.tz_localize("UTC")
            df = df.loc[df["timestamp"] <= end_ts]

        return df.loc[:, list(CANONICAL_COLUMNS)].reset_index(drop=True)

    def upsert(self, new_df: pd.DataFrame, symbol: str, timeframe: str) -> Path:
        """Merge new bars with any existing cache, keeping the latest record per timestamp."""
        target = self.path_for(symbol, timeframe)
        if target.exists():
            existing = self.load(symbol, timeframe)
            combined = pd.concat([existing, new_df], ignore_index=True)
        else:
            combined = new_df
        return self.save(combined, symbol=symbol, timeframe=timeframe)

    def list_cached(self) -> list[Path]:
        """Return sorted paths to all cached Parquet bar files."""
        if not self.root_dir.exists():
            return []
        return sorted(self.root_dir.glob("*.parquet"))
