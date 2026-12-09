"""Closed-loop position sizing, low-pass command filtering, turnover damping, and kill switch.

Implements the Control & Safety Envelope stage of the GNC loop:
1. First-order low-pass command pre-filter (EWMA) to reject high-frequency actuator chatter
2. Volatility-targeted position sizing with hard position caps
3. Slew-rate / turnover damping and hysteresis deadband suppression
4. Intraday daily drawdown kill switch (resets at UTC day boundary)
5. Position-level stop-loss protection
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from gnc_quant.config import RiskEnvelopeConfig


class ControllerConfig(BaseModel):
    """Configuration for the closed-loop portfolio risk controller."""

    max_position_weight: float = Field(default=0.25, gt=0.0, le=1.0)
    target_annual_vol: float = Field(default=0.15, gt=0.0, le=2.0)
    vol_floor: float = Field(
        default=0.05,
        gt=0.0,
        le=1.0,
        description="Minimum annualized vol floor to prevent excessive leverage in calm regimes.",
    )
    max_daily_drawdown: float = Field(default=0.03, gt=0.0, le=0.5)
    signal_ema_alpha: float = Field(
        default=0.25,
        gt=0.0,
        le=1.0,
        description="Low-pass filter smoothing factor alpha in (0, 1]; 1.0 disables filtering.",
    )
    max_turnover_per_step: float = Field(default=0.15, gt=0.0, le=2.0)
    min_rebalance_delta: float = Field(
        default=0.025,
        ge=0.0,
        le=0.5,
        description="Hysteresis deadband below which tiny rebalances are suppressed.",
    )
    stop_loss_pct: float = Field(default=0.04, gt=0.0, le=0.5)
    allow_short: bool = Field(
        default=False,
        description="If False, clamp conviction signals to [0, 1] (long/flat only).",
    )

    @classmethod
    def from_risk_envelope(
        cls,
        envelope: RiskEnvelopeConfig,
        allow_short: bool = False,
        signal_ema_alpha: float = 0.25,
        min_rebalance_delta: float = 0.025,
    ) -> ControllerConfig:
        """Build a ControllerConfig from global RiskEnvelopeConfig defaults."""
        return cls(
            max_position_weight=envelope.max_position_weight,
            target_annual_vol=envelope.target_annual_vol,
            max_daily_drawdown=envelope.max_daily_drawdown,
            max_turnover_per_step=envelope.max_turnover_per_step,
            stop_loss_pct=envelope.stop_loss_pct,
            allow_short=allow_short,
            signal_ema_alpha=signal_ema_alpha,
            min_rebalance_delta=min_rebalance_delta,
        )


@dataclass(frozen=True)
class ControlAction:
    """Telemetry snapshot for one closed-loop control step."""

    raw_signal: float
    filtered_signal: float
    vol_scaled_weight: float
    target_weight: float
    applied_delta: float
    daily_drawdown: float
    kill_switch_active: bool
    stop_loss_triggered: bool


class ClosedLoopRiskController:
    """Stateful closed-loop safety & sizing controller shared by backtest and live execution."""

    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config = config or ControllerConfig()
        self._current_weight: float = 0.0
        self._filtered_signal: float | None = None
        self._current_day: date | None = None
        self._day_peak_equity: float = 0.0
        self._kill_switch_latched: bool = False
        self._entry_price: float | None = None

    @property
    def current_weight(self) -> float:
        return self._current_weight

    @property
    def filtered_signal(self) -> float:
        return 0.0 if self._filtered_signal is None else self._filtered_signal

    @property
    def kill_switch_active(self) -> bool:
        return self._kill_switch_latched

    def reset(self) -> None:
        """Reset all controller feedback states."""
        self._current_weight = 0.0
        self._filtered_signal = None
        self._current_day = None
        self._day_peak_equity = 0.0
        self._kill_switch_latched = False
        self._entry_price = None

    def step(
        self,
        raw_signal: float,
        annual_vol: float,
        equity: float,
        price: float,
        timestamp: pd.Timestamp | None = None,
    ) -> ControlAction:
        """Compute low-pass filtered, bounded, rate-limited target weight."""
        if not np.isfinite(equity) or equity <= 0.0:
            raise ValueError(f"Equity must be positive and finite, got {equity}.")
        if not np.isfinite(price) or price <= 0.0:
            raise ValueError(f"Price must be positive and finite, got {price}.")

        # 1. Track UTC daily equity peak and drawdown kill switch
        step_day = (
            pd.Timestamp(timestamp).tz_convert("UTC").date() if timestamp is not None else None
        )
        if step_day != self._current_day or self._day_peak_equity <= 0.0:
            self._current_day = step_day
            self._day_peak_equity = equity
            self._kill_switch_latched = False
        else:
            self._day_peak_equity = max(self._day_peak_equity, equity)

        daily_dd = max(0.0, 1.0 - (equity / self._day_peak_equity))
        if daily_dd >= self.config.max_daily_drawdown:
            self._kill_switch_latched = True

        # 2. Check position-level stop-loss against tracked entry price
        stop_loss_triggered = False
        if abs(self._current_weight) > 1e-9 and self._entry_price is not None:
            if self._current_weight > 0.0:
                pos_ret = (price / self._entry_price) - 1.0
            else:
                pos_ret = 1.0 - (price / self._entry_price)
            if pos_ret <= -self.config.stop_loss_pct:
                stop_loss_triggered = True

        # 3. Low-pass command pre-filter (EWMA) to reject high-frequency signal chatter
        clipped_sig = float(np.clip(raw_signal, -1.0, 1.0)) if np.isfinite(raw_signal) else 0.0
        if not self.config.allow_short:
            clipped_sig = max(0.0, clipped_sig)

        alpha = self.config.signal_ema_alpha
        if self._filtered_signal is None or alpha >= 1.0:
            filtered_sig = clipped_sig
        else:
            filtered_sig = (alpha * clipped_sig) + ((1.0 - alpha) * self._filtered_signal)
        self._filtered_signal = float(filtered_sig)

        # 4. Volatility-targeted sizing + hard position cap
        eff_vol = max(
            float(annual_vol)
            if np.isfinite(annual_vol) and annual_vol > 0.0
            else self.config.vol_floor,
            self.config.vol_floor,
        )
        vol_scalar = self.config.target_annual_vol / eff_vol
        raw_vol_weight = filtered_sig * vol_scalar
        vol_scaled_weight = float(
            np.clip(
                raw_vol_weight,
                -self.config.max_position_weight if self.config.allow_short else 0.0,
                self.config.max_position_weight,
            )
        )

        # 5. Apply safety interlock overrides (kill switch / stop-loss bypass slew-rate limit!)
        if self._kill_switch_latched or stop_loss_triggered:
            target_weight = 0.0
            applied_delta = target_weight - self._current_weight
            self._filtered_signal = 0.0
        else:
            desired_delta = vol_scaled_weight - self._current_weight
            if abs(desired_delta) < self.config.min_rebalance_delta:
                applied_delta = 0.0
            else:
                applied_delta = float(
                    np.clip(
                        desired_delta,
                        -self.config.max_turnover_per_step,
                        self.config.max_turnover_per_step,
                    )
                )
            target_weight = self._current_weight + applied_delta

        # 6. Update tracked entry price & current weight
        prev_weight = self._current_weight
        self._current_weight = float(target_weight)

        if abs(self._current_weight) < 1e-9:
            self._entry_price = None
        elif abs(prev_weight) < 1e-9 or (np.sign(prev_weight) != np.sign(self._current_weight)):
            self._entry_price = float(price)
        elif abs(self._current_weight) > abs(prev_weight) and self._entry_price is not None:
            added = abs(self._current_weight) - abs(prev_weight)
            self._entry_price = (abs(prev_weight) * self._entry_price + added * float(price)) / abs(
                self._current_weight
            )

        return ControlAction(
            raw_signal=clipped_sig,
            filtered_signal=float(filtered_sig),
            vol_scaled_weight=vol_scaled_weight,
            target_weight=self._current_weight,
            applied_delta=float(applied_delta),
            daily_drawdown=float(daily_dd),
            kill_switch_active=self._kill_switch_latched,
            stop_loss_triggered=stop_loss_triggered,
        )
