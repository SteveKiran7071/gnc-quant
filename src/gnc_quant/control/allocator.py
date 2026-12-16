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
        description="Minimum |signal| required for US equities to enter Long/Short; else Flat.",
    )
    exit_threshold: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Schmitt-trigger exit floor for open equity positions.",
    )
    crypto_entry_threshold: float = Field(
        default=0.26,
        ge=0.0,
        le=1.0,
        description="Higher conviction threshold for 24/7 crypto to offset wider spreads/fees.",
    )
    crypto_exit_threshold: float = Field(
        default=0.14,
        ge=0.0,
        le=1.0,
        description="Schmitt-trigger exit floor for open 24/7 crypto positions.",
    )
    incumbent_score_bonus: float = Field(
        default=0.15,
        ge=0.0,
        le=2.0,
        description="Ranking hysteresis bonus for already-held positions to suppress top-K churn.",
    )
    max_position_weight: float = Field(default=0.15, gt=0.0, le=1.0)
    max_gross_exposure: float = Field(default=1.00, gt=0.0, le=2.0)
    max_short_exposure: float = Field(default=0.40, ge=0.0, le=1.0)
    target_annual_vol: float = Field(default=0.20, gt=0.0, le=2.0)
    vol_floor: float = Field(default=0.08, gt=0.0, le=1.0)
    max_pair_correlation: float = Field(
        default=0.78,
        ge=0.0,
        le=1.0,
        description="Pairwise correlation threshold used to limit correlated sector clustering.",
    )
    max_correlated_peers: int = Field(
        default=1,
        ge=0,
        le=10,
        description="Max already-selected same-side peers allowed above max_pair_correlation.",
    )
    near_duplicate_correlation: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
        description="Hard ceiling preventing near-duplicate ETFs (e.g. SPY+IVV, VCIT+LQD).",
    )
    vol_stress_threshold_z: float = Field(
        default=1.5,
        ge=0.5,
        le=5.0,
        description="Cross-asset vol-regime z-score above which gross exposure throttles down.",
    )
    min_stress_gross_scale: float = Field(
        default=0.50,
        gt=0.0,
        le=1.0,
        description="Floor gross-exposure multiplier under extreme volatility stress.",
    )


@dataclass(frozen=True)
class AssetCandidate:
    """Per-symbol guidance & risk inputs submitted to the portfolio allocator."""

    symbol: str
    raw_signal: float
    annual_vol: float
    is_shortable: bool = False
    current_weight: float = 0.0
    locked_in_cooldown: bool = False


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

    def _pair_corr(
        self,
        sym_a: str,
        sym_b: str,
        correlation_matrix: dict[tuple[str, str], float] | None,
    ) -> float:
        if not correlation_matrix or sym_a == sym_b:
            return 0.0
        val = correlation_matrix.get((sym_a, sym_b))
        if val is None:
            val = correlation_matrix.get((sym_b, sym_a), 0.0)
        return float(val) if np.isfinite(val) else 0.0

    def _select_diversified_top_k(
        self,
        pool: list[tuple[float, AssetCandidate, float]],
        max_positions: int,
        correlation_matrix: dict[tuple[str, str], float] | None,
        locked_selected: list[tuple[float, AssetCandidate, float]] | None = None,
    ) -> tuple[
        list[tuple[float, AssetCandidate, float]],
        list[tuple[float, AssetCandidate, float, str]],
    ]:
        """Greedily pick up to ``max_positions`` while honoring cooldown-locked holdings."""
        cfg = self.config
        selected: list[tuple[float, AssetCandidate, float]] = list(locked_selected or [])
        rejected: list[tuple[float, AssetCandidate, float, str]] = []

        for item in pool:
            score, cand, eff_vol = item
            if len(selected) >= max_positions:
                rejected.append((score, cand, eff_vol, "below_top_k"))
                continue

            sym = cand.symbol.strip().upper()
            if correlation_matrix:
                corrs = [
                    self._pair_corr(sym, sel_cand.symbol.strip().upper(), correlation_matrix)
                    for _, sel_cand, _ in selected
                ]
                if any(c >= cfg.near_duplicate_correlation for c in corrs):
                    rejected.append((score, cand, eff_vol, "correlation_diversification_cap"))
                    continue
                high_corr_count = sum(1 for c in corrs if c >= cfg.max_pair_correlation)
                if high_corr_count > cfg.max_correlated_peers:
                    rejected.append((score, cand, eff_vol, "correlation_diversification_cap"))
                    continue

            selected.append(item)

        return selected, rejected

    def effective_max_gross(self, market_vol_z: float | None = None) -> float:
        """Compute dynamic gross-exposure cap with protective cash cushion in vol spikes."""
        cfg = self.config
        if market_vol_z is None or not np.isfinite(market_vol_z):
            return cfg.max_gross_exposure
        excess = float(market_vol_z) - cfg.vol_stress_threshold_z
        if excess <= 0.0:
            return cfg.max_gross_exposure
        # Smooth linear throttle over +2.0 sigma above threshold down to min_stress_gross_scale
        frac = min(excess / 2.0, 1.0)
        mult = 1.0 - frac * (1.0 - cfg.min_stress_gross_scale)
        return float(cfg.max_gross_exposure * mult)

    def allocate(
        self,
        candidates: list[AssetCandidate],
        correlation_matrix: dict[tuple[str, str], float] | None = None,
        market_vol_z: float | None = None,
    ) -> dict[str, AssetDecision]:
        """Rank all candidates and return bounded portfolio weights with Long/Flat/Short calls."""
        if not candidates:
            return {}

        cfg = self.config
        locked_longs: list[tuple[float, AssetCandidate, float]] = []
        locked_shorts: list[tuple[float, AssetCandidate, float]] = []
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

            # Reserve slot & gross budget for open positions currently locked in hold cooldown
            if cand.locked_in_cooldown and abs(cand.current_weight) > 0.01:
                if cand.current_weight > 0.0:
                    locked_longs.append((score, cand, eff_vol))
                else:
                    locked_shorts.append((abs(score), cand, eff_vol))
                continue
            is_crypto = "/" in sym
            entry_thr = (
                max(cfg.entry_threshold, cfg.crypto_entry_threshold)
                if is_crypto
                else cfg.entry_threshold
            )
            exit_thr = min(
                entry_thr,
                cfg.crypto_exit_threshold if is_crypto else cfg.exit_threshold,
            )
            is_held_long = cand.current_weight > 0.01
            is_held_short = cand.current_weight < -0.01

            long_thr = exit_thr if is_held_long else entry_thr
            short_thr = exit_thr if is_held_short else entry_thr

            if sig >= long_thr:
                rank_score = score + (cfg.incumbent_score_bonus if is_held_long else 0.0)
                long_pool.append((rank_score, cand, eff_vol))
            elif sig <= -short_thr:
                if (
                    cand.is_shortable
                    and cfg.max_short_positions > 0
                    and cfg.max_short_exposure > 0.0
                ):
                    rank_score = abs(score) + (cfg.incumbent_score_bonus if is_held_short else 0.0)
                    short_pool.append((rank_score, cand, eff_vol))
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
                    reason="neutral_band_crypto" if is_crypto else "neutral_band",
                )

        # Rank long & short pools by risk-adjusted conviction
        long_pool.sort(key=lambda item: item[0], reverse=True)
        short_pool.sort(key=lambda item: item[0], reverse=True)

        selected_longs, rejected_longs = self._select_diversified_top_k(
            long_pool, cfg.max_long_positions, correlation_matrix, locked_selected=locked_longs
        )
        selected_shorts, rejected_shorts = self._select_diversified_top_k(
            short_pool, cfg.max_short_positions, correlation_matrix, locked_selected=locked_shorts
        )

        for score, cand, _, rej_reason in rejected_longs:
            sym = cand.symbol.strip().upper()
            decisions[sym] = AssetDecision(
                symbol=sym,
                direction="flat",
                raw_signal=float(cand.raw_signal),
                risk_adjusted_score=score,
                target_weight=0.0,
                reason="below_top_k_long" if rej_reason == "below_top_k" else rej_reason,
            )
        for abs_score, cand, _, rej_reason in rejected_shorts:
            sym = cand.symbol.strip().upper()
            decisions[sym] = AssetDecision(
                symbol=sym,
                direction="flat",
                raw_signal=float(cand.raw_signal),
                risk_adjusted_score=-abs_score,
                target_weight=0.0,
                reason="below_top_k_short" if rej_reason == "below_top_k" else rej_reason,
            )

        # Compute initial vol-targeted weights capped by max_position_weight
        locked_syms = {c.symbol.strip().upper() for _, c, _ in (*locked_longs, *locked_shorts)}
        long_weights: dict[str, tuple[float, float, float]] = {}
        for score, cand, eff_vol in selected_longs:
            sym = cand.symbol.strip().upper()
            if sym in locked_syms:
                wt = min(max(cand.current_weight, 0.0), cfg.max_position_weight)
                long_weights[sym] = (wt, float(cand.raw_signal), score)
            else:
                sig = float(np.clip(cand.raw_signal, 0.0, 1.0))
                wt = min(sig * (cfg.target_annual_vol / eff_vol), cfg.max_position_weight)
                long_weights[sym] = (wt, sig, score)

        short_weights: dict[str, tuple[float, float, float]] = {}
        for abs_score, cand, eff_vol in selected_shorts:
            sym = cand.symbol.strip().upper()
            if sym in locked_syms:
                wt = -min(abs(cand.current_weight), cfg.max_position_weight)
                short_weights[sym] = (wt, float(cand.raw_signal), -abs_score)
            else:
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

        # Enforce hard (and vol-stress-adjusted) portfolio gross exposure cap
        eff_max_gross = self.effective_max_gross(market_vol_z=market_vol_z)
        total_gross = sum(abs(v[0]) for v in long_weights.values()) + sum(
            abs(v[0]) for v in short_weights.values()
        )
        gross_scale = (
            eff_max_gross / total_gross
            if total_gross > eff_max_gross and total_gross > 0.0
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
