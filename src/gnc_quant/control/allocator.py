"""Cross-sectional automated Long / Flat / Short portfolio allocator.

Evaluates the entire screened Alpaca stock + crypto universe simultaneously,
ranks risk-adjusted convictions, automatically decides Long, Flat, or Short
(strictly respecting broker shortability on US equities vs. long-only crypto),
and enforces hard single-name, short-book, and gross-exposure safety caps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

DirectionCall = Literal["long", "flat", "short"]


class AllocatorConfig(BaseModel):
    """Portfolio-level concentration, directionality, and gross/short exposure limits."""

    max_long_positions: int = Field(default=6, ge=1, le=50)
    max_short_positions: int = Field(default=4, ge=0, le=50)
    entry_threshold: float = Field(
        default=0.18,
        ge=0.0,
        le=1.0,
        description="Minimum |signal| required to enter a Long or Short position; else Flat.",
    )
    max_position_weight: float = Field(default=0.15, gt=0.0, le=1.0)
    max_gross_exposure: float = Field(default=1.00, gt=0.0, le=2.0)
    max_short_exposure: float = Field(default=0.40, ge=0.0, le=1.0)
    target_annual_vol: float = Field(default=0.20, gt=0.0, le=2.0)
    vol_floor: float = Field(default=0.08, gt=0.0, le=1.0)


@dataclass(frozen=True)
class AssetCandidate:
    """Per-symbol guidance & risk inputs submitted to the portfolio allocator."""

    symbol: str
    raw_signal: float
    annual_vol: float
    is_shortable: bool = False


@dataclass(frozen=True)
class AssetDecision:
    """Automated Long / Flat / Short portfolio decision for one symbol."""

    symbol: str
    direction: DirectionCall
    raw_signal: float
    risk_adjusted_score: float
    target_weight: float
    reason: str


class CrossSectionalPortfolioAllocator:
    """Decides Long, Flat, or Short across an entire multi-asset universe."""

    def __init__(self, config: AllocatorConfig | None = None) -> None:
        self.config = config or AllocatorConfig()

    def allocate(self, candidates: list[AssetCandidate]) -> dict[str, AssetDecision]:
        """Rank all candidates and return bounded portfolio weights with Long/Flat/Short calls."""
        if not candidates:
            return {}

        cfg = self.config
        long_pool: list[tuple[float, AssetCandidate, float]] = []
        short_pool: list[tuple[float, AssetCandidate, float]] = []
        decisions: dict[str, AssetDecision] = {}

        for cand in candidates:
            sym = cand.symbol.strip().upper()
            sig = (
                float(np.clip(cand.raw_signal, -1.0, 1.0)) if np.isfinite(cand.raw_signal) else 0.0
            )
            eff_vol = max(
                float(cand.annual_vol)
                if np.isfinite(cand.annual_vol) and cand.annual_vol > 0.0
                else cfg.vol_floor,
                cfg.vol_floor,
            )
            score = sig / eff_vol

            if sig >= cfg.entry_threshold:
                long_pool.append((score, cand, eff_vol))
            elif sig <= -cfg.entry_threshold:
                if (
                    cand.is_shortable
                    and cfg.max_short_positions > 0
                    and cfg.max_short_exposure > 0.0
                ):
                    short_pool.append((abs(score), cand, eff_vol))
                else:
                    decisions[sym] = AssetDecision(
                        symbol=sym,
                        direction="flat",
                        raw_signal=sig,
                        risk_adjusted_score=score,
                        target_weight=0.0,
                        reason="bearish_non_shortable",
                    )
            else:
                decisions[sym] = AssetDecision(
                    symbol=sym,
                    direction="flat",
                    raw_signal=sig,
                    risk_adjusted_score=score,
                    target_weight=0.0,
                    reason="neutral_band",
                )

        # Rank long & short pools by risk-adjusted conviction
        long_pool.sort(key=lambda item: item[0], reverse=True)
        short_pool.sort(key=lambda item: item[0], reverse=True)

        selected_longs = long_pool[: cfg.max_long_positions]
        rejected_longs = long_pool[cfg.max_long_positions :]
        selected_shorts = short_pool[: cfg.max_short_positions]
        rejected_shorts = short_pool[cfg.max_short_positions :]

        for score, cand, _ in rejected_longs:
            sym = cand.symbol.strip().upper()
            decisions[sym] = AssetDecision(
                symbol=sym,
                direction="flat",
                raw_signal=float(cand.raw_signal),
                risk_adjusted_score=score,
                target_weight=0.0,
                reason="below_top_k_long",
            )
        for abs_score, cand, _ in rejected_shorts:
            sym = cand.symbol.strip().upper()
            decisions[sym] = AssetDecision(
                symbol=sym,
                direction="flat",
                raw_signal=float(cand.raw_signal),
                risk_adjusted_score=-abs_score,
                target_weight=0.0,
                reason="below_top_k_short",
            )

        # Compute initial vol-targeted weights capped by max_position_weight
        long_weights: dict[str, tuple[float, float, float]] = {}
        for score, cand, eff_vol in selected_longs:
            sym = cand.symbol.strip().upper()
            sig = float(np.clip(cand.raw_signal, 0.0, 1.0))
            wt = min(sig * (cfg.target_annual_vol / eff_vol), cfg.max_position_weight)
            long_weights[sym] = (wt, sig, score)

        short_weights: dict[str, tuple[float, float, float]] = {}
        for abs_score, cand, eff_vol in selected_shorts:
            sym = cand.symbol.strip().upper()
            sig = float(np.clip(cand.raw_signal, -1.0, 0.0))
            wt = -min(abs(sig) * (cfg.target_annual_vol / eff_vol), cfg.max_position_weight)
            short_weights[sym] = (wt, sig, -abs_score)

        # Enforce hard short-book exposure cap
        total_short = sum(abs(v[0]) for v in short_weights.values())
        if total_short > cfg.max_short_exposure and total_short > 0.0:
            scale = cfg.max_short_exposure / total_short
            short_weights = {
                sym: (wt * scale, sig, sc) for sym, (wt, sig, sc) in short_weights.items()
            }

        # Enforce hard portfolio gross exposure cap
        total_gross = sum(abs(v[0]) for v in long_weights.values()) + sum(
            abs(v[0]) for v in short_weights.values()
        )
        gross_scale = (
            cfg.max_gross_exposure / total_gross
            if total_gross > cfg.max_gross_exposure and total_gross > 0.0
            else 1.0
        )

        for sym, (wt, sig, score) in long_weights.items():
            decisions[sym] = AssetDecision(
                symbol=sym,
                direction="long",
                raw_signal=sig,
                risk_adjusted_score=score,
                target_weight=float(wt * gross_scale),
                reason="selected_top_k_long",
            )

        for sym, (wt, sig, score) in short_weights.items():
            decisions[sym] = AssetDecision(
                symbol=sym,
                direction="short",
                raw_signal=sig,
                risk_adjusted_score=score,
                target_weight=float(wt * gross_scale),
                reason="selected_top_k_short",
            )

        return decisions
