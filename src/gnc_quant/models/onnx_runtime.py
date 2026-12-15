"""Lightweight CPU-only ONNX Runtime sequence predictor (zero PyTorch dependency).

Designed for low-RAM (~100-500 MB) production inference inside the k3s trading pod.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from pydantic import BaseModel, Field


class OnnxModelMetadata(BaseModel):
    """Serialization metadata saved alongside an exported .onnx artifact."""

    feature_columns: tuple[str, ...]
    seq_len: int = Field(ge=2)
    feature_mean: list[float]
    feature_std: list[float]
    pred_scale: float = Field(gt=0.0)
    signal_gain: float = Field(gt=0.0)
    input_name: str = "sequence"
    output_name: str = "prediction"


def build_causal_windows(
    scaled_matrix: np.ndarray,
    seq_len: int,
    output_count: int,
) -> np.ndarray:
    """Build strictly causal sliding windows of shape ``(output_count, seq_len, n_features)``.

    Each output row ``k`` ends at row ``offset + k`` of ``scaled_matrix`` (inclusive) and
    pads earlier positions with the first available row if insufficient history is present.
    """
    n_rows, n_feat = scaled_matrix.shape
    if output_count == 0:
        return np.empty((0, seq_len, n_feat), dtype=np.float32)

    start_offset = n_rows - output_count
    windows = np.empty((output_count, seq_len, n_feat), dtype=np.float32)
    for out_idx in range(output_count):
        end_pos = start_offset + out_idx + 1  # exclusive
        win_start = end_pos - seq_len
        if win_start >= 0:
            windows[out_idx] = scaled_matrix[win_start:end_pos]
        else:
            pad_count = -win_start
            windows[out_idx, :pad_count] = scaled_matrix[0]
            windows[out_idx, pad_count:] = scaled_matrix[0:end_pos]
    return windows


class OnnxSequencePredictor:
    """CPU-only ONNX Runtime predictor for exported GNC PyTorch sequence models."""

    def __init__(self, onnx_path: str | Path, metadata_path: str | Path | None = None) -> None:
        self.onnx_path = Path(onnx_path)
        self.metadata_path = (
            Path(metadata_path)
            if metadata_path is not None
            else self.onnx_path.with_suffix(".meta.json")
        )
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model artifact not found: {self.onnx_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"ONNX model metadata not found: {self.metadata_path}")

        self.metadata = OnnxModelMetadata.model_validate(
            json.loads(self.metadata_path.read_text(encoding="utf-8"))
        )
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._mean = np.asarray(self.metadata.feature_mean, dtype=np.float32)
        self._std = np.asarray(self.metadata.feature_std, dtype=np.float32)

    def predict_raw(self, windows: np.ndarray) -> np.ndarray:
        """Run CPU ONNX inference on pre-built standardized windows ``(N, seq_len, F)``."""
        if len(windows) == 0:
            return np.empty(0, dtype=np.float64)
        inputs = {self.metadata.input_name: np.ascontiguousarray(windows, dtype=np.float32)}
        outputs = self._session.run([self.metadata.output_name], inputs)
        return np.asarray(outputs[0], dtype=np.float64).reshape(-1)

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Predict bounded conviction signals in ``[-1.0, 1.0]`` strictly causally."""
        if test_df.empty:
            return np.empty(0, dtype=np.float64)

        cols = list(self.metadata.feature_columns)
        if context_df is not None and not context_df.empty:
            tail_ctx = context_df.iloc[-(self.metadata.seq_len - 1) :]
            combined = pd.concat([tail_ctx.loc[:, cols], test_df.loc[:, cols]], ignore_index=True)
        else:
            combined = test_df.loc[:, cols]

        raw_mat = combined.to_numpy(dtype=np.float32)
        scaled = np.clip((raw_mat - self._mean) / self._std, -8.0, 8.0)
        windows = build_causal_windows(
            scaled_matrix=scaled,
            seq_len=self.metadata.seq_len,
            output_count=len(test_df),
        )
        raw_preds = self.predict_raw(windows)
        signals = np.tanh(self.metadata.signal_gain * raw_preds / self.metadata.pred_scale)
        return np.clip(np.nan_to_num(signals, nan=0.0), -1.0, 1.0).astype(np.float64)


class MultiSymbolOnnxPredictor:
    """Routes each symbol to its dedicated exported ONNX artifact inside a model directory."""

    def __init__(self, models_dir: str | Path, fallback_model: str | Path | None = None) -> None:
        self.models_dir = Path(models_dir)
        if not self.models_dir.exists():
            raise FileNotFoundError(f"ONNX models directory not found: {self.models_dir}")

        self._predictors: dict[str, OnnxSequencePredictor] = {}
        for onnx_file in sorted(self.models_dir.glob("*_gnc_sequence.onnx")):
            slug = onnx_file.name.removesuffix("_gnc_sequence.onnx").upper()
            self._predictors[slug] = OnnxSequencePredictor(onnx_file)

        if not self._predictors and fallback_model is None:
            raise FileNotFoundError(f"No *_gnc_sequence.onnx artifacts found in {self.models_dir}")

        self._fallback = (
            OnnxSequencePredictor(fallback_model)
            if fallback_model is not None
            else next(iter(self._predictors.values()))
        )

    @property
    def loaded_slugs(self) -> list[str]:
        return sorted(self._predictors.keys())

    def predictor_for(self, symbol: str) -> OnnxSequencePredictor:
        slug = symbol.strip().upper().replace("/", "_").replace(" ", "_")
        if slug in self._predictors:
            return self._predictors[slug]
        # Fall back to same asset-class peer model if symbol-specific model isn't present
        if "/" in symbol and "BTC_USD" in self._predictors:
            return self._predictors["BTC_USD"]
        if "/" not in symbol and "SPY" in self._predictors:
            return self._predictors["SPY"]
        return self._fallback

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if test_df.empty:
            return np.empty(0, dtype=np.float64)
        sym = str(test_df["symbol"].iloc[0]) if "symbol" in test_df.columns else ""
        return self.predictor_for(sym).predict_signals(test_df, context_df=context_df)
