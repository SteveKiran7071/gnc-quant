"""Tests for all 4 strategies and automated PyTorch -> ONNX CPU/GPU inference parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gnc_quant.backtest import BacktestConfig, WalkForwardBacktester, format_markdown_table
from gnc_quant.control import ControllerConfig
from gnc_quant.data import generate_synthetic_bars
from gnc_quant.estimation import ML_FEATURE_COLUMNS, build_causal_features
from gnc_quant.models import (
    BuyHoldStrategy,
    KalmanProportionalStrategy,
    LightGBMConfig,
    LightGBMStrategy,
    PyTorchSequenceStrategy,
    TorchSequenceConfig,
)


def test_all_four_strategies_produce_valid_oos_backtests() -> None:
    bars, _ = generate_synthetic_bars(symbol="BTC/USD", seed=17)
    features = build_causal_features(bars, timeframe="1Hour")

    bt_cfg = BacktestConfig(train_bars=240, test_bars=100, purge_bars=2, timeframe="1Hour")
    ctrl_cfg = ControllerConfig(allow_short=False)
    engine = WalkForwardBacktester(bt_cfg, ctrl_cfg)

    factories = [
        lambda: BuyHoldStrategy(),
        lambda: KalmanProportionalStrategy(),
        lambda: LightGBMStrategy(LightGBMConfig(n_estimators=40)),
        lambda: PyTorchSequenceStrategy(TorchSequenceConfig(seq_len=16, epochs=4, hidden_size=16)),
    ]

    results = [engine.run(features, factory) for factory in factories]
    assert len(results) == 4
    for res in results:
        sigs = res.equity_df["raw_signal"].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(sigs))
        assert np.all((sigs >= -1.0) & (sigs <= 1.0))

    # LightGBM exposes normalized gain feature importances summing to ~1.0
    lgbm_imp = results[2].mean_feature_importances
    assert lgbm_imp is not None
    assert set(lgbm_imp.keys()) == set(ML_FEATURE_COLUMNS)
    assert sum(lgbm_imp.values()) == pytest.approx(1.0, abs=1e-5)

    md_table = format_markdown_table(results)
    assert "Buy & Hold" in md_table
    assert "Kalman Control" in md_table
    assert "LightGBM" in md_table
    assert "PyTorch LSTM→ONNX" in md_table


def test_pytorch_to_onnx_cpu_vs_gpu_inference_parity(tmp_path: Path) -> None:
    """Export trained PyTorch sequence model to ONNX and verify numerical parity on CPU."""
    bars, _ = generate_synthetic_bars(symbol="SPY", seed=99)
    features = build_causal_features(bars, timeframe="1Hour")

    train_df = features.iloc[:320]
    context_df = features.iloc[300:322]
    test_df = features.iloc[322:400]

    strategy = PyTorchSequenceStrategy(
        TorchSequenceConfig(
            seq_len=16,
            conv_channels=16,
            hidden_size=16,
            epochs=6,
            device="auto",
            seed=42,
        )
    )
    strategy.fit(train_df, target_horizon=1)

    onnx_path = tmp_path / "gnc_sequence.onnx"
    predictor = strategy.to_onnx_predictor(onnx_path)
    assert onnx_path.exists()
    assert onnx_path.with_suffix(".meta.json").exists()

    # Batch OOS parity check (PyTorch CUDA/CPU vs ONNX Runtime CPU)
    pt_signals = strategy.predict_signals(test_df, context_df=context_df)
    ort_signals = predictor.predict_signals(test_df, context_df=context_df)
    assert pt_signals.shape == ort_signals.shape == (len(test_df),)
    np.testing.assert_allclose(ort_signals, pt_signals, rtol=1e-4, atol=1e-4)

    # Single-bar live streaming parity check (simulating k3s live paper-trading pod)
    single_row = test_df.iloc[10:11]
    single_ctx = features.iloc[322 + 10 - 15 : 322 + 10]
    pt_single = strategy.predict_signals(single_row, context_df=single_ctx)
    ort_single = predictor.predict_signals(single_row, context_df=single_ctx)
    np.testing.assert_allclose(ort_single, pt_single, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ort_single[0], ort_signals[10], rtol=1e-5, atol=1e-5)
