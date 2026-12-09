"""Unit tests for the GNC Kalman Filter state estimator and diagnostic plotting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gnc_quant.data import SyntheticRegime, generate_synthetic_bars
from gnc_quant.estimation import (
    ML_FEATURE_COLUMNS,
    KalmanConfig,
    KalmanStateEstimator,
    build_causal_features,
    plot_kalman_diagnostics,
)


@pytest.mark.parametrize("model", ["ca", "cv"])
def test_online_step_matches_batch_filter_exactly(model: str) -> None:
    bars, _ = generate_synthetic_bars(symbol="BTC/USD", seed=11)
    cfg = KalmanConfig(model=model, adaptive_r=True)  # type: ignore[arg-type]

    batch_est = KalmanStateEstimator(cfg)
    batch_df = batch_est.filter_dataframe(bars)

    online_est = KalmanStateEstimator(cfg)
    for idx, price in enumerate(bars["close"].to_numpy()):
        snap = online_est.step(float(price), dt=1.0)
        assert snap.level == pytest.approx(batch_df["kf_level"].iloc[idx], abs=0.0)
        assert snap.velocity == pytest.approx(batch_df["kf_velocity"].iloc[idx], abs=0.0)
        assert snap.acceleration == pytest.approx(batch_df["kf_acceleration"].iloc[idx], abs=0.0)
        assert snap.nis == pytest.approx(batch_df["kf_nis"].iloc[idx], abs=0.0)
        assert snap.obs_noise_std == pytest.approx(batch_df["kf_obs_noise_std"].iloc[idx], abs=0.0)

        cov = online_est.covariance
        assert cov is not None
        assert np.allclose(cov, cov.T, atol=1e-15)
        eigvals = np.linalg.eigvalsh(cov)
        assert np.all(eigvals > 0.0)


def test_kalman_filter_denoises_noisy_price_measurements() -> None:
    regimes = (
        SyntheticRegime(
            name="noisy_trend",
            n_bars=300,
            drift_per_bar=0.001,
            accel_per_bar=0.0,
            obs_noise_std=0.015,
            process_vol_per_bar=0.002,
        ),
    )
    bars, truth = generate_synthetic_bars(
        symbol="BTC/USD",
        regimes=regimes,
        seed=99,
    )
    cfg = KalmanConfig(model="ca", process_noise_std=1.0e-3, obs_noise_std=1.5e-2, adaptive_r=True)
    kf_df = KalmanStateEstimator(cfg).filter_dataframe(bars)

    # Evaluate after brief warm-up (20 bars)
    raw_err = (
        np.log(bars["close"].iloc[20:].to_numpy()) - truth["true_log_price"].iloc[20:].to_numpy()
    )
    kf_err = kf_df["kf_level"].iloc[20:].to_numpy() - truth["true_log_price"].iloc[20:].to_numpy()

    raw_rmse = float(np.sqrt(np.mean(raw_err**2)))
    kf_rmse = float(np.sqrt(np.mean(kf_err**2)))
    assert kf_rmse < raw_rmse * 0.75


def test_adaptive_r_tracks_volatility_regime_shift() -> None:
    regimes = (
        SyntheticRegime(
            name="calm",
            n_bars=180,
            drift_per_bar=0.0005,
            accel_per_bar=0.0,
            obs_noise_std=0.002,
            process_vol_per_bar=0.0015,
        ),
        SyntheticRegime(
            name="turbulent",
            n_bars=180,
            drift_per_bar=-0.0005,
            accel_per_bar=0.0,
            obs_noise_std=0.025,
            process_vol_per_bar=0.010,
        ),
    )
    bars, _ = generate_synthetic_bars(symbol="BTC/USD", regimes=regimes, seed=21)
    cfg = KalmanConfig(model="ca", adaptive_r=True, adaptive_r_alpha=0.08)
    kf_df = KalmanStateEstimator(cfg).filter_dataframe(bars)

    calm_vol = float(kf_df["kf_obs_noise_std"].iloc[80:175].mean())
    turb_vol = float(kf_df["kf_obs_noise_std"].iloc[240:355].mean())
    assert turb_vol > calm_vol * 2.5


def test_calendar_dt_mode_handles_equity_weekend_gaps() -> None:
    bars, _ = generate_synthetic_bars(symbol="SPY", freq="1h", seed=5)
    cfg = KalmanConfig(model="ca", use_calendar_dt=True, max_dt_bars=6.0)
    features = build_causal_features(bars, kalman_config=cfg, timeframe="1Hour")

    for col in ML_FEATURE_COLUMNS:
        vals = features[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals)), f"Non-finite values in feature column '{col}'"


def test_plot_kalman_diagnostics_writes_png(tmp_path: Path) -> None:
    bars, truth = generate_synthetic_bars(symbol="SPY", seed=42)
    features = build_causal_features(bars, timeframe="1Hour")
    out_png = tmp_path / "diag.png"
    saved = plot_kalman_diagnostics(features, out_png, symbol="SPY", truth_df=truth)
    assert saved.exists()
    assert saved.stat().st_size > 10_000
