"""Deterministic regime-switching synthetic market data generator.

Provides ground-truth latent log-price, velocity (drift), acceleration, and
volatility regimes so Kalman Filter tracking RMSE, filter consistency (NIS),
and walk-forward backtests can be verified reproducibly offline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gnc_quant.data.schema import AssetClass, infer_asset_class, normalize_bars_df


@dataclass(frozen=True)
class SyntheticRegime:
    """Parameters for one piecewise market regime in log-price space."""

    name: str
    n_bars: int
    drift_per_bar: float
    accel_per_bar: float
    obs_noise_std: float
    process_vol_per_bar: float


DEFAULT_REGIMES: tuple[SyntheticRegime, ...] = (
    SyntheticRegime(
        name="calm_uptrend",
        n_bars=180,
        drift_per_bar=0.0008,
        accel_per_bar=0.0,
        obs_noise_std=0.0025,
        process_vol_per_bar=0.0030,
    ),
    SyntheticRegime(
        name="high_vol_selloff",
        n_bars=140,
        drift_per_bar=-0.0014,
        accel_per_bar=-0.00001,
        obs_noise_std=0.0075,
        process_vol_per_bar=0.0090,
    ),
    SyntheticRegime(
        name="range_chop",
        n_bars=160,
        drift_per_bar=0.0001,
        accel_per_bar=0.0,
        obs_noise_std=0.0050,
        process_vol_per_bar=0.0045,
    ),
    SyntheticRegime(
        name="momentum_breakout",
        n_bars=180,
        drift_per_bar=0.0012,
        accel_per_bar=0.000008,
        obs_noise_std=0.0035,
        process_vol_per_bar=0.0040,
    ),
)


def generate_synthetic_bars(
    symbol: str = "SPY",
    start: str = "2025-01-02T14:30:00Z",
    freq: str = "1h",
    initial_price: float = 500.0,
    regimes: tuple[SyntheticRegime, ...] = DEFAULT_REGIMES,
    seed: int = 42,
    simulate_market_hours: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic OHLCV bars along with ground-truth latent kinematic states.

    Returns:
        Tuple of ``(bars_df, truth_df)`` aligned by ``timestamp``:
        - ``bars_df`` adheres strictly to the canonical OHLCV schema.
        - ``truth_df`` contains ``timestamp``, ``true_log_price``, ``true_price``,
          ``true_velocity``, ``true_acceleration``, ``true_obs_noise``, and ``regime``.
    """
    rng = np.random.default_rng(seed)
    asset_class: AssetClass = infer_asset_class(symbol)
    use_market_hours = (
        (asset_class == "equity") if simulate_market_hours is None else simulate_market_hours
    )

    total_bars = sum(r.n_bars for r in regimes)
    if total_bars <= 0:
        raise ValueError("Regimes must specify at least 1 bar in total.")

    timestamps = _build_timestamps(
        start=start, freq=freq, count=total_bars, equity=use_market_hours
    )

    true_log_p = np.empty(total_bars, dtype=np.float64)
    true_vel = np.empty(total_bars, dtype=np.float64)
    true_acc = np.empty(total_bars, dtype=np.float64)
    true_noise_std = np.empty(total_bars, dtype=np.float64)
    regime_names: list[str] = []

    obs_log_close = np.empty(total_bars, dtype=np.float64)
    obs_open = np.empty(total_bars, dtype=np.float64)
    obs_high = np.empty(total_bars, dtype=np.float64)
    obs_low = np.empty(total_bars, dtype=np.float64)
    obs_close = np.empty(total_bars, dtype=np.float64)
    volume = np.empty(total_bars, dtype=np.float64)

    log_p = float(np.log(initial_price))
    vel = regimes[0].drift_per_bar
    idx = 0

    for regime in regimes:
        target_vel = regime.drift_per_bar
        for _ in range(regime.n_bars):
            acc = regime.accel_per_bar
            target_vel = float(np.clip(target_vel + acc, -0.003, 0.003))
            # Mean-reverting velocity (Ornstein-Uhlenbeck) avoids runaway exponential drift
            vel = (
                0.92 * vel + 0.08 * target_vel + rng.normal(0.0, regime.process_vol_per_bar * 0.05)
            )
            vel = float(np.clip(vel, -0.005, 0.005))
            log_p = log_p + vel + rng.normal(0.0, regime.process_vol_per_bar)

            # Measured close includes microstructure observation noise around latent log-price
            meas_log_c = log_p + rng.normal(0.0, regime.obs_noise_std)
            close_p = float(np.exp(meas_log_c))
            prev_close = float(obs_close[idx - 1]) if idx > 0 else initial_price
            open_p = prev_close * float(np.exp(rng.normal(0.0, regime.obs_noise_std * 0.3)))

            intrabar_spread = abs(
                rng.normal(0.0, regime.process_vol_per_bar + regime.obs_noise_std)
            )
            high_p = max(open_p, close_p) * float(np.exp(intrabar_spread * 0.6))
            low_p = min(open_p, close_p) * float(np.exp(-intrabar_spread * 0.6))

            base_vol = 2.5e5 if asset_class == "equity" else 1.5e3
            vol_scale = 1.0 + 35.0 * (regime.process_vol_per_bar + abs(vel))
            bar_vol = base_vol * vol_scale * float(rng.lognormal(0.0, 0.25))

            true_log_p[idx] = log_p
            true_vel[idx] = vel
            true_acc[idx] = acc
            true_noise_std[idx] = regime.obs_noise_std
            regime_names.append(regime.name)

            obs_log_close[idx] = meas_log_c
            obs_open[idx] = open_p
            obs_high[idx] = high_p
            obs_low[idx] = low_p
            obs_close[idx] = close_p
            volume[idx] = bar_vol
            idx += 1

    raw_bars = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": obs_open,
            "high": obs_high,
            "low": obs_low,
            "close": obs_close,
            "volume": volume,
            "vwap": (obs_high + obs_low + obs_close) / 3.0,
            "trade_count": np.maximum(1.0, np.round(volume / 100.0)),
        }
    )
    bars_df = normalize_bars_df(raw_bars, symbol=symbol, asset_class=asset_class)

    truth_df = pd.DataFrame(
        {
            "timestamp": bars_df["timestamp"],
            "true_log_price": true_log_p,
            "true_price": np.exp(true_log_p),
            "true_velocity": true_vel,
            "true_acceleration": true_acc,
            "true_obs_noise": true_noise_std,
            "regime": regime_names,
        }
    )
    return bars_df, truth_df


def _build_timestamps(
    start: str,
    freq: str,
    count: int,
    equity: bool,
) -> pd.DatetimeIndex:
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")

    if not equity:
        return pd.date_range(start=start_ts, periods=count, freq=freq, tz="UTC")

    # Generate regular NYSE-like UTC trading hours (14:00-20:00 UTC Mon-Fri) for realistic gaps
    collected: list[pd.Timestamp] = []
    cursor = start_ts
    delta = pd.Timedelta(freq)
    while len(collected) < count:
        if cursor.weekday() < 5 and (delta >= pd.Timedelta("1D") or 14 <= cursor.hour <= 20):
            collected.append(cursor)
        cursor += delta
    return pd.DatetimeIndex(collected, tz="UTC")
