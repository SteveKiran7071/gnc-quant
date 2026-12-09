"""Strategy 2: Classical Kalman Filter + Proportional-Derivative Control (zero ML)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from gnc_quant.models.base import BaseStrategy


class KalmanControlConfig(BaseModel):
    """Control gains for the pure state-estimation proportional-derivative baseline."""

    kp_trend: float = Field(
        default=0.85,
        gt=0.0,
        description="Proportional gain on Kalman velocity signal-to-noise ratio.",
    )
    kd_accel: float = Field(
        default=0.25,
        ge=0.0,
        description="Lead/derivative gain on normalized Kalman acceleration.",
    )
    overextension_damping: float = Field(
        default=0.15,
        ge=0.0,
        description="Attenuation against extreme price deviation from Kalman level.",
    )
    vol_regime_penalty: float = Field(
        default=0.35,
        ge=0.0,
        description="Gain reduction factor when volatility regime z-score is elevated.",
    )
    snr_deadzone: float = Field(
        default=0.15,
        ge=0.0,
        description="Minimum |trend SNR| required before commanding non-zero conviction.",
    )
    cross_asset_lead_gain: float = Field(
        default=0.35,
        ge=0.0,
        description="Gain applied to correlation-weighted cross-asset lead-lag spread.",
    )
    cross_asset_vol_penalty: float = Field(
        default=0.20,
        ge=0.0,
        description="Additional gain damping when cross-asset peer volatility regime spikes.",
    )


class KalmanProportionalStrategy(BaseStrategy):
    """Pure classical GNC control law operating directly on Kalman & cross-asset estimates."""

    name = "Kalman Control"

    def __init__(self, config: KalmanControlConfig | None = None) -> None:
        self.config = config or KalmanControlConfig()

    def fit(self, train_df: pd.DataFrame, target_horizon: int = 1) -> None:
        # Pure physics/control baseline requires zero statistical training.
        return None

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if test_df.empty:
            return np.empty(0, dtype=np.float64)

        eps = 1e-12
        trend_snr = test_df["kf_trend_snr"].to_numpy(dtype=np.float64)
        accel = test_df["kf_acceleration"].to_numpy(dtype=np.float64)
        std_vel = test_df["kf_std_velocity"].to_numpy(dtype=np.float64)
        price_z = test_df["kf_price_z"].to_numpy(dtype=np.float64)
        vol_z = test_df["vol_regime_z"].to_numpy(dtype=np.float64)

        accel_snr = accel / (std_vel + eps)

        # Apply soft deadzone around zero velocity SNR to suppress noise-driven whipsaws
        dz = self.config.snr_deadzone
        filtered_snr = np.where(
            np.abs(trend_snr) <= dz,
            0.0,
            trend_snr - np.sign(trend_snr) * dz,
        )

        raw_cmd = (
            self.config.kp_trend * filtered_snr
            + self.config.kd_accel * accel_snr
            - self.config.overextension_damping * price_z
        )

        if "xasset_lead_lag_spread" in test_df.columns:
            lead_lag = test_df["xasset_lead_lag_spread"].to_numpy(dtype=np.float64)
            raw_cmd = raw_cmd + self.config.cross_asset_lead_gain * lead_lag

        # Gain scheduling: damp control authority during local or cross-asset vol spikes
        vol_stress = np.maximum(0.0, vol_z)
        peer_stress = np.zeros_like(vol_stress)
        if "xasset_equity_vol_z" in test_df.columns:
            peer_stress = np.maximum(
                peer_stress,
                np.maximum(0.0, test_df["xasset_equity_vol_z"].to_numpy(dtype=np.float64)),
            )
        if "xasset_crypto_vol_z" in test_df.columns:
            peer_stress = np.maximum(
                peer_stress,
                np.maximum(0.0, test_df["xasset_crypto_vol_z"].to_numpy(dtype=np.float64)),
            )

        regime_gain = 1.0 / (
            1.0
            + self.config.vol_regime_penalty * vol_stress
            + self.config.cross_asset_vol_penalty * peer_stress
        )
        signals = np.tanh(raw_cmd * regime_gain)
        return np.clip(np.nan_to_num(signals, nan=0.0), -1.0, 1.0).astype(np.float64)
