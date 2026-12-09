"""Unit tests for the closed-loop risk controller, turnover damper, and safety interlocks."""

from __future__ import annotations

import pandas as pd
import pytest

from gnc_quant.control import ClosedLoopRiskController, ControllerConfig


def test_vol_targeting_cap_and_slew_rate_damping() -> None:
    cfg = ControllerConfig(
        max_position_weight=0.25,
        target_annual_vol=0.15,
        signal_ema_alpha=1.0,
        max_turnover_per_step=0.10,
        min_rebalance_delta=0.01,
        allow_short=False,
    )
    ctrl = ClosedLoopRiskController(cfg)
    t0 = pd.Timestamp("2025-03-01T14:00:00Z")

    # High conviction in low vol wants 0.25 (capped), but slew-rate limits step 1 to +0.10
    act1 = ctrl.step(raw_signal=1.0, annual_vol=0.15, equity=100_000.0, price=100.0, timestamp=t0)
    assert act1.vol_scaled_weight == pytest.approx(0.25)
    assert act1.target_weight == pytest.approx(0.10)
    assert act1.applied_delta == pytest.approx(0.10)

    # Step 2 ramps to 0.20; step 3 reaches 0.25
    act2 = ctrl.step(raw_signal=1.0, annual_vol=0.15, equity=100_000.0, price=100.5, timestamp=t0)
    act3 = ctrl.step(raw_signal=1.0, annual_vol=0.15, equity=100_000.0, price=101.0, timestamp=t0)
    assert act2.target_weight == pytest.approx(0.20)
    assert act3.target_weight == pytest.approx(0.25)

    # Tiny desired change below deadband (0.01) produces zero rebalance
    act4 = ctrl.step(raw_signal=0.99, annual_vol=0.60, equity=100_000.0, price=101.0, timestamp=t0)
    assert act4.vol_scaled_weight == pytest.approx(0.2475)
    assert act4.applied_delta == 0.0
    assert act4.target_weight == pytest.approx(0.25)


def test_daily_drawdown_kill_switch_latches_and_resets_next_utc_day() -> None:
    cfg = ControllerConfig(
        max_position_weight=0.50,
        target_annual_vol=0.50,
        max_turnover_per_step=0.50,
        max_daily_drawdown=0.03,
    )
    ctrl = ClosedLoopRiskController(cfg)

    day1_t1 = pd.Timestamp("2025-03-01T14:00:00Z")
    day1_t2 = pd.Timestamp("2025-03-01T15:00:00Z")
    day1_t3 = pd.Timestamp("2025-03-01T16:00:00Z")
    day2_t1 = pd.Timestamp("2025-03-02T14:00:00Z")

    a1 = ctrl.step(1.0, annual_vol=0.20, equity=100_000.0, price=100.0, timestamp=day1_t1)
    assert a1.target_weight == pytest.approx(0.50)
    assert not a1.kill_switch_active

    # 3.5% intraday drawdown triggers kill switch and immediately flattens
    a2 = ctrl.step(1.0, annual_vol=0.20, equity=96_500.0, price=99.0, timestamp=day1_t2)
    assert a2.kill_switch_active
    assert a2.target_weight == 0.0

    # Remains latched for the rest of the same UTC day even if equity bounces slightly
    a3 = ctrl.step(1.0, annual_vol=0.20, equity=98_500.0, price=100.0, timestamp=day1_t3)
    assert a3.kill_switch_active
    assert a3.target_weight == 0.0

    # Resets cleanly on the next UTC day
    a4 = ctrl.step(1.0, annual_vol=0.20, equity=98_500.0, price=100.0, timestamp=day2_t1)
    assert not a4.kill_switch_active
    assert a4.target_weight == pytest.approx(0.50)


def test_stop_loss_flattens_position_immediately() -> None:
    cfg = ControllerConfig(
        max_position_weight=0.40,
        target_annual_vol=0.40,
        max_turnover_per_step=0.40,
        stop_loss_pct=0.05,
        max_daily_drawdown=0.20,
    )
    ctrl = ClosedLoopRiskController(cfg)
    t0 = pd.Timestamp("2025-03-01T14:00:00Z")

    ctrl.step(1.0, annual_vol=0.20, equity=100_000.0, price=100.0, timestamp=t0)
    assert ctrl.current_weight == pytest.approx(0.40)

    # 6% adverse price move triggers stop-loss and bypasses slew-rate limit
    act = ctrl.step(1.0, annual_vol=0.20, equity=97_600.0, price=94.0, timestamp=t0)
    assert act.stop_loss_triggered
    assert act.target_weight == 0.0


def test_low_pass_filter_and_deadband_suppress_chatter_turnover() -> None:
    """First-order EMA pre-filter + deadband must sharply cut alternating-signal turnover."""
    raw_ctrl = ClosedLoopRiskController(
        ControllerConfig(
            max_position_weight=0.25,
            target_annual_vol=0.15,
            signal_ema_alpha=1.0,
            max_turnover_per_step=0.25,
            min_rebalance_delta=0.0,
        )
    )
    lpf_ctrl = ClosedLoopRiskController(
        ControllerConfig(
            max_position_weight=0.25,
            target_annual_vol=0.15,
            signal_ema_alpha=0.15,
            max_turnover_per_step=0.25,
            min_rebalance_delta=0.03,
        )
    )

    t0 = pd.Timestamp("2025-03-01T14:00:00Z")
    raw_turnover = 0.0
    lpf_turnover = 0.0
    for step_idx in range(40):
        sig = 1.0 if step_idx % 2 == 0 else 0.0
        ts = t0 + pd.Timedelta(hours=step_idx)
        a_raw = raw_ctrl.step(sig, annual_vol=0.15, equity=100_000.0, price=100.0, timestamp=ts)
        a_lpf = lpf_ctrl.step(sig, annual_vol=0.15, equity=100_000.0, price=100.0, timestamp=ts)
        raw_turnover += abs(a_raw.applied_delta)
        lpf_turnover += abs(a_lpf.applied_delta)

    assert lpf_turnover < raw_turnover * 0.25
