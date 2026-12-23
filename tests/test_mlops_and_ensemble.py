"""Unit tests for Adaptive Ensemble meta-controller, Universal LightGBM, and ModelRegistry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gnc_quant.data import ParquetBarStore, generate_synthetic_bars
from gnc_quant.estimation import build_multi_asset_features
from gnc_quant.mlops import (
    ModelRegistry,
    ModelScorecard,
    PromotionGateConfig,
    evaluate_promotion_gate,
)
from gnc_quant.mlops.retrain import _cached_history_span_days, _classify_symbols_for_refresh
from gnc_quant.models import (
    AdaptiveEnsembleConfig,
    AdaptiveEnsemblePredictor,
    UniversalLGBMConfig,
    UniversalLGBMPredictor,
    train_universal_lgbm_model,
)


class _ConstExpert:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        return np.full(len(test_df), self.value, dtype=np.float64)


def test_adaptive_ensemble_rewards_accurate_expert_and_enforces_bounds(tmp_path: Path) -> None:
    state_file = tmp_path / "ensemble_state.json"
    cfg = AdaptiveEnsembleConfig(
        learning_rate=0.40,
        min_weight=0.10,
        max_weight=0.75,
        state_path=state_file,
    )
    ens = AdaptiveEnsemblePredictor(
        experts={
            "bull_expert": _ConstExpert(1.0),
            "flat_expert": _ConstExpert(0.0),
            "bear_expert": _ConstExpert(-1.0),
        },
        config=cfg,
    )

    # Initial weights are uniform & sum to 1
    assert sum(ens.weights.values()) == pytest.approx(1.0)

    # Simulate 15 consecutive up-moves -> bull_expert should rise to ceiling, bear to floor
    price = 100.0
    for _ in range(15):
        row = pd.DataFrame({"symbol": ["SPY"], "close": [price], "kf_innovation_std": [0.01]})
        blended = ens.predict_signals(row)
        assert -1.0 <= blended[0] <= 1.0
        price *= 1.015
        ens.update_with_realized_outcomes({"SPY": price}, {"SPY": 0.01})

    w = ens.weights
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["bull_expert"] > w["flat_expert"] > w["bear_expert"]
    assert w["bull_expert"] <= 0.75 + 1e-9
    assert w["bear_expert"] >= 0.10 - 1e-9
    assert state_file.exists()

    # Reload persisted weights into a fresh instance (simulating k3s pod restart)
    reloaded = AdaptiveEnsemblePredictor(
        experts={
            "bull_expert": _ConstExpert(1.0),
            "flat_expert": _ConstExpert(0.0),
            "bear_expert": _ConstExpert(-1.0),
        },
        config=cfg,
    )
    assert reloaded.weights["bull_expert"] == pytest.approx(w["bull_expert"])
    assert reloaded.update_count == ens.update_count


def test_promotion_gate_rejects_bad_challengers_and_promotes_winner(tmp_path: Path) -> None:
    cfg = PromotionGateConfig(
        min_sharpe_improvement=0.05,
        max_allowed_drawdown=-0.15,
        max_parity_diff=1e-3,
        require_positive_ic=True,
    )
    champ = ModelScorecard(
        version=1,
        created_at_utc="2026-12-01T00:00:00Z",
        onnx_artifact="v1.onnx",
        n_symbols=50,
        train_windows=100000,
        val_ic=0.015,
        oos_sharpe=0.50,
        oos_calmar=0.40,
        oos_max_dd=-0.08,
        parity_max_abs_diff=1e-4,
        status="champion",
    )

    # 1. Parity violation -> REJECTED
    bad_parity = champ.model_copy(
        update={"version": 2, "oos_sharpe": 0.90, "parity_max_abs_diff": 0.02}
    )
    ok, reason = evaluate_promotion_gate(bad_parity, champ, cfg)
    assert not ok
    assert "parity" in reason.lower()

    # 2. Drawdown breach -> REJECTED
    bad_dd = champ.model_copy(update={"version": 2, "oos_sharpe": 0.90, "oos_max_dd": -0.22})
    ok, reason = evaluate_promotion_gate(bad_dd, champ, cfg)
    assert not ok
    assert "drawdown" in reason.lower()

    # 3. Insufficient Sharpe margin -> REJECTED
    weak = champ.model_copy(update={"version": 2, "oos_sharpe": 0.52})
    ok, reason = evaluate_promotion_gate(weak, champ, cfg)
    assert not ok
    assert "sharpe" in reason.lower()

    # 4. Strong Challenger beating all gates -> PROMOTED & version incremented in ModelRegistry
    winner = champ.model_copy(update={"version": 2, "oos_sharpe": 0.72, "val_ic": 0.022})
    ok, reason = evaluate_promotion_gate(winner, champ, cfg)
    assert ok
    assert "PROMOTED" in reason

    reg = ModelRegistry(
        registry_dir=tmp_path / "registry",
        live_models_dir=tmp_path / "models",
    )
    staged_onnx = tmp_path / "staged.onnx"
    staged_onnx.write_bytes(b"fake-onnx")
    staged_onnx.with_suffix(".meta.json").write_text("{}", encoding="utf-8")

    # Bootstrap v1 then promote v2
    card_v1 = reg.record_decision(
        challenger=champ,
        promoted=True,
        reason="bootstrap",
        staged_onnx=staged_onnx,
    )
    assert card_v1.status == "champion"
    assert reg.active_champion is not None and reg.active_champion.version == 1

    card_v2 = reg.record_decision(
        challenger=winner,
        promoted=True,
        reason=reason,
        staged_onnx=staged_onnx,
    )
    assert card_v2.status == "champion"
    assert reg.active_champion is not None and reg.active_champion.version == 2
    assert (tmp_path / "models" / "champion_version.json").exists()


def test_universal_lgbm_train_save_and_reload(tmp_path: Path) -> None:
    symbols = ("SPY", "QQQ", "BTC/USD")
    bars_map = {s: generate_synthetic_bars(symbol=s, seed=42 + i)[0] for i, s in enumerate(symbols)}
    fused = build_multi_asset_features(bars_map, timeframe="1Hour", anchor_symbols=symbols)

    model_path = tmp_path / "universal_gnc_lgbm.txt"
    summary = train_universal_lgbm_model(
        fused_features_by_symbol=fused,
        output_model_path=model_path,
        config=UniversalLGBMConfig(n_estimators=30, max_rows_per_symbol=300),
    )
    assert model_path.exists()
    assert summary["n_symbols"] == 3

    predictor = UniversalLGBMPredictor(model_path)
    sigs = predictor.predict_signals(fused["SPY"].iloc[-20:])
    assert sigs.shape == (20,)
    assert np.all(np.isfinite(sigs))
    assert np.all((sigs >= -1.0) & (sigs <= 1.0))


def test_retrain_cache_classifier_triggers_backfill_for_short_history(tmp_path: Path) -> None:
    store = ParquetBarStore(root_dir=tmp_path)

    def _make_span_df(sym: str, days: int) -> pd.DataFrame:
        ts = pd.date_range("2024-01-01", periods=2, freq=f"{days}D", tz="UTC")
        return pd.DataFrame(
            {
                "timestamp": ts,
                "symbol": [sym, sym],
                "open": [100.0, 101.0],
                "high": [101.0, 102.0],
                "low": [99.0, 100.0],
                "close": [100.5, 101.5],
                "volume": [1000.0, 1100.0],
            }
        )

    spy_path = store.save(_make_span_df("SPY", days=725), symbol="SPY", timeframe="1Hour")
    qqq_path = store.save(_make_span_df("QQQ", days=365), symbol="QQQ", timeframe="1Hour")
    assert _cached_history_span_days(spy_path) == pytest.approx(725.0)
    assert _cached_history_span_days(qqq_path) == pytest.approx(365.0)

    needs_boot, needs_refresh = _classify_symbols_for_refresh(
        store=store,
        symbols=("SPY", "QQQ", "NVDA"),
        timeframe="1Hour",
        bootstrap_days=730,
    )
    # SPY already has ~2 years (>= 700d) -> incremental refresh only
    # QQQ has only 1 year (365d < 700d) and NVDA is uncached -> full 730d backfill
    assert needs_refresh == ["SPY"]
    assert needs_boot == ["QQQ", "NVDA"]
