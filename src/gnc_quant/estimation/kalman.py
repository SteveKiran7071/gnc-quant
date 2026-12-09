"""GNC Kalman Filter state estimator in log-price space.

Models noisy price observations as a kinematic tracking problem (constant
velocity or Singer-damped constant acceleration) with:
- Exact Joseph-form covariance updates for guaranteed PSD numerical stability
- Strictly causal adaptive measurement noise (Akhlaghi residual covariance matching)
- Innovation residuals & Normalized Innovation Squared (NIS) consistency diagnostics
- Identical online ``step()`` and batch ``filter_dataframe()`` execution
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class KalmanConfig(BaseModel):
    """Hyperparameters for the log-price kinematic Kalman Filter."""

    model: Literal["ca", "cv"] = Field(
        default="ca",
        description="'ca' = 3-state Singer-damped constant acceleration [p, v, a]; "
        "'cv' = 2-state constant velocity [p, v].",
    )
    process_noise_std: float = Field(
        default=1.2e-3,
        gt=0.0,
        description="Process noise intensity (jerk std for 'ca', accel std for 'cv').",
    )
    obs_noise_std: float = Field(
        default=5.0e-3,
        gt=0.0,
        description="Initial measurement noise standard deviation in log-price units.",
    )
    accel_damping: float = Field(
        default=0.85,
        gt=0.0,
        le=1.0,
        description="Per-bar Singer acceleration damping factor gamma in (0, 1] for 'ca' mode.",
    )
    adaptive_r: bool = Field(
        default=True,
        description="Enable strictly causal residual-based adaptive measurement variance R_t.",
    )
    adaptive_r_alpha: float = Field(
        default=0.05,
        gt=0.0,
        le=1.0,
        description="EWMA forgetting factor for adaptive R_t update.",
    )
    min_obs_noise_std: float = Field(default=5.0e-4, gt=0.0)
    max_obs_noise_std: float = Field(default=1.0e-1, gt=0.0)
    init_vel_std: float = Field(default=1.0e-2, gt=0.0)
    init_accel_std: float = Field(default=5.0e-3, gt=0.0)
    use_calendar_dt: bool = Field(
        default=False,
        description="If True, scale dt from actual timestamp gaps (capped at max_dt_bars). "
        "If False, use trading-time unit steps dt=1.0.",
    )
    max_dt_bars: float = Field(default=6.0, ge=1.0)


@dataclass(frozen=True)
class KalmanStateSnapshot:
    """Single-step posterior state estimate and filter telemetry."""

    log_price_meas: float
    level: float
    velocity: float
    acceleration: float
    price_est: float
    innovation: float
    innovation_std: float
    nis: float
    std_level: float
    std_velocity: float
    std_acceleration: float
    obs_noise_std: float
    kalman_gain_level: float
    kalman_gain_velocity: float


class KalmanStateEstimator:
    """Strictly causal 1D log-price kinematic Kalman Filter."""

    def __init__(self, config: KalmanConfig | None = None) -> None:
        self.config = config or KalmanConfig()
        self._dim = 3 if self.config.model == "ca" else 2
        self._h = np.zeros((1, self._dim), dtype=np.float64)
        self._h[0, 0] = 1.0
        self._eye = np.eye(self._dim, dtype=np.float64)

        self._x: np.ndarray | None = None
        self._p: np.ndarray | None = None
        self._r_var: float = self.config.obs_noise_std**2
        self._steps: int = 0

    @property
    def is_initialized(self) -> bool:
        return self._x is not None

    @property
    def state(self) -> np.ndarray | None:
        return None if self._x is None else self._x.copy()

    @property
    def covariance(self) -> np.ndarray | None:
        return None if self._p is None else self._p.copy()

    def reset(self) -> None:
        """Reset filter state, covariance, and adaptive noise variance."""
        self._x = None
        self._p = None
        self._r_var = self.config.obs_noise_std**2
        self._steps = 0

    def _transition_and_process_noise(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Build discrete-time state transition F(dt) and process covariance Q(dt)."""
        dt_clamped = float(np.clip(dt, 1e-3, self.config.max_dt_bars))
        q_intensity = self.config.process_noise_std**2

        if self._dim == 2:
            f_mat = np.array(
                [
                    [1.0, dt_clamped],
                    [0.0, 1.0],
                ],
                dtype=np.float64,
            )
            dt2 = dt_clamped * dt_clamped
            dt3 = dt2 * dt_clamped
            q_mat = q_intensity * np.array(
                [
                    [0.25 * dt2 * dt2, 0.5 * dt3],
                    [0.5 * dt3, dt2],
                ],
                dtype=np.float64,
            )
            return f_mat, q_mat

        # 3-state Singer-damped constant acceleration model: [level, velocity, acceleration]
        gamma = self.config.accel_damping**dt_clamped
        dt2 = dt_clamped * dt_clamped
        f_mat = np.array(
            [
                [1.0, dt_clamped, 0.5 * dt2],
                [0.0, 1.0, dt_clamped],
                [0.0, 0.0, gamma],
            ],
            dtype=np.float64,
        )
        # Discrete white-noise jerk input vector g = [dt^3/6, dt^2/2, dt]^T -> Q = g g^T * q
        # plus small diagonal regularization on level/velocity to prevent rank deficiency
        g_vec = np.array(
            [[(dt_clamped**3) / 6.0], [0.5 * dt2], [dt_clamped]],
            dtype=np.float64,
        )
        q_mat = q_intensity * (g_vec @ g_vec.T)
        q_mat[0, 0] += q_intensity * 0.25 * dt_clamped
        q_mat[1, 1] += q_intensity * 0.25 * dt_clamped
        return f_mat, q_mat

    def step(self, price: float, dt: float = 1.0) -> KalmanStateSnapshot:
        """Process one new positive price observation and return the posterior state."""
        if not np.isfinite(price) or price <= 0.0:
            raise ValueError(f"Price must be finite and strictly positive, got {price}.")

        y = float(np.log(price))

        if self._x is None or self._p is None:
            self._x = np.zeros(self._dim, dtype=np.float64)
            self._x[0] = y
            diag = [self._r_var, self.config.init_vel_std**2]
            if self._dim == 3:
                diag.append(self.config.init_accel_std**2)
            self._p = np.diag(diag).astype(np.float64)
            self._steps = 1

            std_p = float(np.sqrt(self._p[0, 0]))
            std_v = float(np.sqrt(self._p[1, 1]))
            std_a = float(np.sqrt(self._p[2, 2])) if self._dim == 3 else 0.0
            r_std = float(np.sqrt(self._r_var))
            return KalmanStateSnapshot(
                log_price_meas=y,
                level=y,
                velocity=0.0,
                acceleration=0.0,
                price_est=float(np.exp(y)),
                innovation=0.0,
                innovation_std=r_std,
                nis=0.0,
                std_level=std_p,
                std_velocity=std_v,
                std_acceleration=std_a,
                obs_noise_std=r_std,
                kalman_gain_level=1.0,
                kalman_gain_velocity=0.0,
            )

        # 1. Time update (Predict) using information strictly up to t-1
        f_mat, q_mat = self._transition_and_process_noise(dt)
        x_pred = f_mat @ self._x
        p_pred = f_mat @ self._p @ f_mat.T + q_mat

        # 2. Innovation (pre-fit residual) & NIS diagnostic
        innovation = float(y - x_pred[0])
        s_var = float(p_pred[0, 0] + self._r_var)
        s_var = max(s_var, 1e-18)
        nis = float((innovation * innovation) / s_var)

        # 3. Kalman gain & posterior state update
        k_vec = p_pred[:, 0] / s_var  # shape (dim,)
        x_post = x_pred + k_vec * innovation

        # 4. Joseph-form covariance update for guaranteed symmetry & positive definiteness
        i_minus_kh = self._eye - np.outer(k_vec, self._h[0])
        p_post = i_minus_kh @ p_pred @ i_minus_kh.T + self._r_var * np.outer(k_vec, k_vec)
        p_post = 0.5 * (p_post + p_post.T)

        self._x = x_post
        self._p = p_post
        self._steps += 1

        # 5. Strictly causal adaptive R_t update for next step (t+1) using post-fit residual
        r_std_used = float(np.sqrt(self._r_var))
        if self.config.adaptive_r:
            post_fit_resid = float(y - x_post[0])
            r_hat = post_fit_resid * post_fit_resid + float(p_post[0, 0])
            alpha = self.config.adaptive_r_alpha
            r_min = self.config.min_obs_noise_std**2
            r_max = self.config.max_obs_noise_std**2
            self._r_var = float(np.clip((1.0 - alpha) * self._r_var + alpha * r_hat, r_min, r_max))

        acc = float(x_post[2]) if self._dim == 3 else 0.0
        std_a = float(np.sqrt(max(p_post[2, 2], 0.0))) if self._dim == 3 else 0.0
        return KalmanStateSnapshot(
            log_price_meas=y,
            level=float(x_post[0]),
            velocity=float(x_post[1]),
            acceleration=acc,
            price_est=float(np.exp(x_post[0])),
            innovation=innovation,
            innovation_std=float(np.sqrt(s_var)),
            nis=nis,
            std_level=float(np.sqrt(max(p_post[0, 0], 0.0))),
            std_velocity=float(np.sqrt(max(p_post[1, 1], 0.0))),
            std_acceleration=std_a,
            obs_noise_std=r_std_used,
            kalman_gain_level=float(k_vec[0]),
            kalman_gain_velocity=float(k_vec[1]),
        )

    def filter_dataframe(
        self,
        df: pd.DataFrame,
        price_col: str = "close",
        nominal_bar_seconds: float | None = None,
    ) -> pd.DataFrame:
        """Run the causal filter across a bars DataFrame using the exact same ``step()`` loop."""
        if price_col not in df.columns:
            raise ValueError(f"Column '{price_col}' not found in DataFrame.")
        if df.empty:
            return pd.DataFrame(columns=list(KALMAN_OUTPUT_COLUMNS))

        self.reset()
        prices = df[price_col].to_numpy(dtype=np.float64)
        n = len(prices)

        dts = np.ones(n, dtype=np.float64)
        if self.config.use_calendar_dt and "timestamp" in df.columns and n > 1:
            ts = pd.to_datetime(df["timestamp"], utc=True)
            diffs_sec = ts.diff().dt.total_seconds().to_numpy(dtype=np.float64)
            positive_diffs = diffs_sec[1:][diffs_sec[1:] > 0.0]
            base_sec = (
                nominal_bar_seconds
                if nominal_bar_seconds is not None and nominal_bar_seconds > 0.0
                else (float(np.median(positive_diffs)) if len(positive_diffs) > 0 else 3600.0)
            )
            dts[1:] = np.clip(diffs_sec[1:] / base_sec, 1e-3, self.config.max_dt_bars)

        records: list[dict[str, float]] = []
        for idx in range(n):
            snap = self.step(float(prices[idx]), dt=float(dts[idx]))
            records.append(
                {
                    "log_close": snap.log_price_meas,
                    "kf_level": snap.level,
                    "kf_price": snap.price_est,
                    "kf_velocity": snap.velocity,
                    "kf_acceleration": snap.acceleration,
                    "kf_innovation": snap.innovation,
                    "kf_innovation_std": snap.innovation_std,
                    "kf_nis": snap.nis,
                    "kf_std_level": snap.std_level,
                    "kf_std_velocity": snap.std_velocity,
                    "kf_std_acceleration": snap.std_acceleration,
                    "kf_obs_noise_std": snap.obs_noise_std,
                    "kf_gain_level": snap.kalman_gain_level,
                    "kf_gain_velocity": snap.kalman_gain_velocity,
                }
            )

        out = pd.DataFrame.from_records(records, index=df.index)
        if "timestamp" in df.columns:
            out.insert(0, "timestamp", df["timestamp"].to_numpy())
        return out


KALMAN_OUTPUT_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "log_close",
    "kf_level",
    "kf_price",
    "kf_velocity",
    "kf_acceleration",
    "kf_innovation",
    "kf_innovation_std",
    "kf_nis",
    "kf_std_level",
    "kf_std_velocity",
    "kf_std_acceleration",
    "kf_obs_noise_std",
    "kf_gain_level",
    "kf_gain_velocity",
)
