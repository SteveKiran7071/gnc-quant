"""Live Adaptive Meta-Controller: bounded online Hedge / Multiplicative Weights ensemble.

Evaluates multiple guidance experts (e.g. Kalman Control, Universal LightGBM,
Universal ONNX) in parallel, measures each expert's strictly out-of-sample realized
directional utility when the next market price arrives, and smoothly shifts ensemble
weights within hard safety bounds [min_weight, max_weight].
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class _ExpertPredictor(Protocol):
    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray: ...


class AdaptiveEnsembleConfig(BaseModel):
    """Hyperparameters for bounded online multiplicative-weights meta-control."""

    learning_rate: float = Field(
        default=0.12,
        gt=0.0,
        le=1.0,
        description="Hedge exponential weight update step size eta.",
    )
    score_ema_alpha: float = Field(
        default=0.10,
        gt=0.0,
        le=1.0,
        description="EWMA decay for tracking each expert's rolling realized score.",
    )
    min_weight: float = Field(
        default=0.10,
        ge=0.0,
        le=0.5,
        description="Hard minimum weight floor so no expert is permanently silenced.",
    )
    max_weight: float = Field(
        default=0.75,
        ge=0.25,
        le=1.0,
        description="Hard maximum weight cap so no single model takes 100% authority.",
    )
    utility_clip: float = Field(default=2.0, gt=0.0)
    state_path: Path | None = Field(
        default=None,
        description="Optional JSON path to persist online weights across pod restarts.",
    )


class AdaptiveEnsemblePredictor:
    """Bounded online Hedge meta-controller blending multiple guidance experts."""

    def __init__(
        self,
        experts: dict[str, _ExpertPredictor],
        config: AdaptiveEnsembleConfig | None = None,
        initial_weights: dict[str, float] | None = None,
    ) -> None:
        if not experts:
            raise ValueError("AdaptiveEnsemblePredictor requires at least one expert.")
        self.experts = dict(experts)
        self.config = config or AdaptiveEnsembleConfig()

        n = len(self.experts)
        if initial_weights:
            raw_w = {k: max(float(initial_weights.get(k, 1.0 / n)), 1e-6) for k in self.experts}
        else:
            raw_w = {k: 1.0 / n for k in self.experts}

        self._weights: dict[str, float] = self._project_weights(raw_w)
        self._scores: dict[str, float] = {k: 0.0 for k in self.experts}
        self._updates: int = 0

        # Strictly causal memory of previous cycle's shadow signals & price per symbol
        self._last_prices: dict[str, float] = {}
        self._last_vols: dict[str, float] = {}
        self._last_signals: dict[str, dict[str, float]] = {}

        if self.config.state_path is not None and self.config.state_path.exists():
            self._load_state(self.config.state_path)

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    @property
    def scores(self) -> dict[str, float]:
        return dict(self._scores)

    @property
    def update_count(self) -> int:
        return self._updates

    def _project_weights(self, raw: dict[str, float]) -> dict[str, float]:
        """Project positive weights onto [min_w, max_w] simplex via multiplicative bisection."""
        names = list(self.experts.keys())
        n = len(names)
        if n == 1:
            return {names[0]: 1.0}

        lo = min(self.config.min_weight, 1.0 / n)
        hi = max(self.config.max_weight, 1.0 / n)

        log_w = np.array(
            [np.log(max(float(raw.get(k, 1.0 / n)), 1e-30)) for k in names],
            dtype=np.float64,
        )
        log_w -= float(np.max(log_w))

        # Solve sum(clip(exp(log_w + shift), lo, hi)) == 1 via monotone bisection
        left = float(np.log(lo) - np.max(log_w) - 1.0)
        right = float(np.log(hi) - np.min(log_w) + 1.0)
        for _ in range(60):
            mid = 0.5 * (left + right)
            clipped = np.clip(np.exp(np.clip(log_w + mid, -60.0, 60.0)), lo, hi)
            if float(np.sum(clipped)) < 1.0:
                left = mid
            else:
                right = mid

        vec = np.clip(np.exp(np.clip(log_w + 0.5 * (left + right), -60.0, 60.0)), lo, hi)
        vec = vec / float(np.sum(vec))
        return {k: float(v) for k, v in zip(names, vec, strict=True)}

    def update_with_realized_outcomes(
        self,
        latest_prices: dict[str, float],
        latest_bar_vols: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Update expert weights strictly causally from realized returns since last cycle."""
        utilities_by_expert: dict[str, list[float]] = {k: [] for k in self.experts}

        for raw_sym, curr_price in latest_prices.items():
            sym = raw_sym.strip().upper()
            if not np.isfinite(curr_price) or curr_price <= 0.0:
                continue
            prev_price = self._last_prices.get(sym)
            prev_sigs = self._last_signals.get(sym)
            if prev_price is None or prev_sigs is None or prev_price <= 0.0:
                continue

            log_ret = float(np.log(curr_price / prev_price))
            # Skip identical unchanged prices (e.g., closed equity market between 5m polls)
            if abs(log_ret) < 1e-9:
                continue

            bar_vol = max(self._last_vols.get(sym, 0.01), 1e-3)
            norm_ret = float(np.clip(log_ret / bar_vol, -4.0, 4.0))

            for name, prev_sig in prev_sigs.items():
                if name in utilities_by_expert:
                    u = float(
                        np.clip(
                            prev_sig * norm_ret,
                            -self.config.utility_clip,
                            self.config.utility_clip,
                        )
                    )
                    utilities_by_expert[name].append(u)

        # Apply multiplicative-weights (Hedge) update if any symbols had realized price moves
        mean_utils: dict[str, float] = {}
        for name, vals in utilities_by_expert.items():
            if vals:
                mean_utils[name] = float(np.mean(vals))

        if mean_utils:
            eta = self.config.learning_rate
            alpha = self.config.score_ema_alpha
            updated_raw: dict[str, float] = {}
            for name in self.experts:
                u = mean_utils.get(name, 0.0)
                self._scores[name] = (1.0 - alpha) * self._scores[name] + alpha * u
                updated_raw[name] = self._weights[name] * float(np.exp(eta * u))

            self._weights = self._project_weights(updated_raw)
            self._updates += 1
            if self.config.state_path is not None:
                self._save_state(self.config.state_path)

        # Record latest prices/vols for next cycle's causal evaluation
        for raw_sym, curr_price in latest_prices.items():
            sym = raw_sym.strip().upper()
            if np.isfinite(curr_price) and curr_price > 0.0:
                self._last_prices[sym] = float(curr_price)
                if latest_bar_vols and sym in latest_bar_vols:
                    self._last_vols[sym] = max(float(latest_bar_vols[sym]), 1e-3)

        return self.weights

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Compute weighted blended conviction signal and cache shadow signals per symbol."""
        if test_df.empty:
            return np.empty(0, dtype=np.float64)

        blended = np.zeros(len(test_df), dtype=np.float64)
        latest_expert_sigs: dict[str, float] = {}

        for name, expert in self.experts.items():
            sigs = expert.predict_signals(test_df, context_df=context_df)
            sigs_arr = np.clip(np.nan_to_num(sigs, nan=0.0), -1.0, 1.0)
            blended += self._weights[name] * sigs_arr
            latest_expert_sigs[name] = float(sigs_arr[-1])

        if "symbol" in test_df.columns and not test_df["symbol"].empty:
            sym = str(test_df["symbol"].iloc[-1]).strip().upper()
            self._last_signals[sym] = latest_expert_sigs
            if "close" in test_df.columns:
                self._last_prices[sym] = float(test_df["close"].iloc[-1])
            if "kf_innovation_std" in test_df.columns:
                self._last_vols[sym] = max(float(test_df["kf_innovation_std"].iloc[-1]), 1e-3)

        return np.clip(blended, -1.0, 1.0).astype(np.float64)

    def _save_state(self, path: Path) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "weights": self._weights,
                "scores": self._scores,
                "updates": self._updates,
            }
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            logger.warning("Failed to persist adaptive ensemble state to %s", path)

    def _load_state(self, path: Path) -> None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload.get("weights"), dict):
                self._weights = self._project_weights(payload["weights"])
            if isinstance(payload.get("scores"), dict):
                for k in self.experts:
                    if k in payload["scores"]:
                        self._scores[k] = float(payload["scores"][k])
            self._updates = int(payload.get("updates", 0))
        except Exception:
            logger.warning("Could not load adaptive ensemble state from %s; using defaults.", path)
