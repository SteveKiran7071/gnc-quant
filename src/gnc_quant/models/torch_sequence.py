"""Strategy 4: PyTorch Causal Temporal Conv + LSTM Sequence Model with ONNX export.

Trains on local NVIDIA RTX 3050 CUDA GPU when available (or CPU in CI) and exports
a deterministic .onnx + .meta.json bundle for millisecond CPU inference on k3s.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gnc_quant.estimation.cross_asset import ALL_ML_FEATURE_COLUMNS, CROSS_ASSET_FEATURE_COLUMNS
from gnc_quant.estimation.features import ML_FEATURE_COLUMNS
from gnc_quant.models.base import BaseStrategy, compute_training_targets
from gnc_quant.models.onnx_runtime import (
    OnnxModelMetadata,
    OnnxSequencePredictor,
    build_causal_windows,
)


class TorchSequenceConfig(BaseModel):
    """Hyperparameters for the PyTorch Causal Conv + LSTM sequence model."""

    feature_columns: tuple[str, ...] | None = None
    seq_len: int = Field(default=24, ge=4, le=128)
    conv_channels: int = Field(default=32, ge=8, le=128)
    hidden_size: int = Field(default=32, ge=8, le=256)
    dropout: float = Field(default=0.15, ge=0.0, le=0.5)
    epochs: int = Field(default=25, ge=1, le=200)
    batch_size: int = Field(default=64, ge=8, le=512)
    learning_rate: float = Field(default=1.5e-3, gt=0.0, le=0.1)
    weight_decay: float = Field(default=1e-3, ge=0.0)
    val_fraction: float = Field(default=0.15, ge=0.0, lt=0.4)
    patience: int = Field(default=6, ge=2)
    signal_gain: float = Field(default=1.25, gt=0.0)
    device: Literal["auto", "cuda", "cpu"] = "auto"
    seed: int = 42


class GNCSequenceNet(nn.Module):
    """Compact Causal Temporal 1D-CNN + LSTM head designed for clean ONNX export."""

    def __init__(
        self,
        n_features: int,
        conv_channels: int = 32,
        hidden_size: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(n_features)
        # Left-padded kernel=3 1D convolution is strictly causal across time steps
        self.causal_conv = nn.Conv1d(
            in_channels=n_features,
            out_channels=conv_channels,
            kernel_size=3,
            padding=0,
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        # sequence: (batch, seq_len, n_features)
        x = self.input_norm(sequence)
        x = x.transpose(1, 2)  # (batch, n_features, seq_len)
        x = nn.functional.pad(x, (2, 0))  # left-only padding -> strictly causal
        x = self.drop(self.act(self.causal_conv(x)))
        x = x.transpose(1, 2)  # (batch, seq_len, conv_channels)
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


class PyTorchSequenceStrategy(BaseStrategy):
    """Deep sequence strategy trained on CUDA/CPU and exportable to ONNX."""

    name = "PyTorch LSTM→ONNX"

    def __init__(self, config: TorchSequenceConfig | None = None) -> None:
        self.config = config or TorchSequenceConfig()
        self.warmup_bars = self.config.seq_len - 1
        self._device = self._resolve_device(self.config.device)
        self._model: GNCSequenceNet | None = None
        self._active_features: tuple[str, ...] = ML_FEATURE_COLUMNS
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._pred_scale: float = 1.0

    def _resolve_features(self, df: pd.DataFrame) -> tuple[str, ...]:
        if self.config.feature_columns is not None:
            return self.config.feature_columns
        if all(col in df.columns for col in CROSS_ASSET_FEATURE_COLUMNS):
            return ALL_ML_FEATURE_COLUMNS
        return ML_FEATURE_COLUMNS

    @property
    def device(self) -> torch.device:
        return self._device

    @staticmethod
    def _resolve_device(pref: Literal["auto", "cuda", "cpu"]) -> torch.device:
        if pref == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA device explicitly requested but not available.")
            return torch.device("cuda")
        if pref == "cpu":
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _standardize(self, raw_mat: np.ndarray) -> np.ndarray:
        assert self._mean is not None and self._std is not None
        return np.clip((raw_mat - self._mean) / self._std, -8.0, 8.0).astype(np.float32)

    def fit(self, train_df: pd.DataFrame, target_horizon: int = 1) -> None:
        torch.manual_seed(self.config.seed)
        if self._device.type == "cuda":
            torch.cuda.manual_seed_all(self.config.seed)

        feat_df, y_all = compute_training_targets(train_df, horizon=target_horizon)
        self._active_features = self._resolve_features(feat_df)
        cols = list(self._active_features)
        raw_x = feat_df.loc[:, cols].to_numpy(dtype=np.float32)

        n = len(raw_x)
        seq_len = self.config.seq_len
        if n <= seq_len + 10:
            raise ValueError(
                f"Need more than seq_len + 10 training rows ({seq_len + 10}), got {n}."
            )

        # Compute standardization strictly on the training split (never peeking into val/test)
        val_size = int(n * self.config.val_fraction)
        use_val = val_size >= 24 and (n - val_size - target_horizon) > seq_len + 16
        fit_end = (n - val_size - target_horizon) if use_val else n

        mean = np.mean(raw_x[:fit_end], axis=0, dtype=np.float64)
        std = np.std(raw_x[:fit_end], axis=0, dtype=np.float64)
        self._mean = mean.astype(np.float32)
        self._std = np.where(std > 1e-6, std, 1.0).astype(np.float32)

        scaled_all = self._standardize(raw_x)
        # Valid full windows start at index (seq_len - 1)
        win_all = build_causal_windows(
            scaled_matrix=scaled_all,
            seq_len=seq_len,
            output_count=n - seq_len + 1,
        )
        y_win = y_all[seq_len - 1 :].astype(np.float32)

        if use_val:
            tr_count = max(16, fit_end - (seq_len - 1))
            val_start = (n - val_size) - (seq_len - 1)
            x_tr, y_tr = win_all[:tr_count], y_win[:tr_count]
            x_val, y_val = win_all[val_start:], y_win[val_start:]
        else:
            x_tr, y_tr = win_all, y_win
            x_val, y_val = win_all, y_win

        model = GNCSequenceNet(
            n_features=len(cols),
            conv_channels=self.config.conv_channels,
            hidden_size=self.config.hidden_size,
            dropout=self.config.dropout,
        ).to(self._device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        criterion = nn.HuberLoss(delta=1.0)

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
            batch_size=self.config.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.config.seed),
        )
        x_val_t = torch.from_numpy(x_val).to(self._device)
        y_val_t = torch.from_numpy(y_val).to(self._device)

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for _ in range(self.config.epochs):
            model.train()
            for xb, yb in train_loader:
                xb = xb.to(self._device)
                yb = yb.to(self._device)
                optimizer.zero_grad(set_to_none=True)
                preds = model(xb)
                loss = criterion(preds, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_preds = model(x_val_t)
                val_loss = float(criterion(val_preds, y_val_t).item())

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.config.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.to(self._device).eval()
        self._model = model

        with torch.no_grad():
            cal_preds = model(x_val_t).detach().cpu().numpy().astype(np.float64)
        self._pred_scale = max(float(np.std(cal_preds)), 0.1)

    def predict_raw_windows(self, windows: np.ndarray) -> np.ndarray:
        """Run PyTorch inference on standardized windows ``(N, seq_len, F)``."""
        if self._model is None:
            raise RuntimeError("PyTorchSequenceStrategy must be fitted before prediction.")
        if len(windows) == 0:
            return np.empty(0, dtype=np.float64)

        self._model.eval()
        preds_list: list[np.ndarray] = []
        batch_sz = max(self.config.batch_size, 256)
        with torch.no_grad():
            for start in range(0, len(windows), batch_sz):
                xb = torch.from_numpy(windows[start : start + batch_sz]).to(self._device)
                out = self._model(xb).detach().cpu().numpy().astype(np.float64)
                preds_list.append(out)
        return np.concatenate(preds_list, axis=0)

    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if test_df.empty:
            return np.empty(0, dtype=np.float64)
        if self._model is None:
            raise RuntimeError(
                "PyTorchSequenceStrategy must be fitted before calling predict_signals()."
            )

        cols = list(self._active_features)
        if context_df is not None and not context_df.empty:
            tail_ctx = context_df.iloc[-(self.config.seq_len - 1) :]
            combined = pd.concat([tail_ctx.loc[:, cols], test_df.loc[:, cols]], ignore_index=True)
        else:
            combined = test_df.loc[:, cols]

        scaled = self._standardize(combined.to_numpy(dtype=np.float32))
        windows = build_causal_windows(
            scaled_matrix=scaled,
            seq_len=self.config.seq_len,
            output_count=len(test_df),
        )
        raw_preds = self.predict_raw_windows(windows)
        signals = np.tanh(self.config.signal_gain * raw_preds / self._pred_scale)
        return np.clip(np.nan_to_num(signals, nan=0.0), -1.0, 1.0).astype(np.float64)

    def export_onnx(self, onnx_path: str | Path) -> tuple[Path, Path]:
        """Export the trained network and standardization metadata to ONNX + JSON."""
        if self._model is None or self._mean is None or self._std is None:
            raise RuntimeError("Fit PyTorchSequenceStrategy before exporting to ONNX.")

        target_onnx = Path(onnx_path)
        target_onnx.parent.mkdir(parents=True, exist_ok=True)
        meta_path = target_onnx.with_suffix(".meta.json")

        # Export from CPU eval copy so graph has zero CUDA device nodes
        cpu_model = GNCSequenceNet(
            n_features=len(self._active_features),
            conv_channels=self.config.conv_channels,
            hidden_size=self.config.hidden_size,
            dropout=self.config.dropout,
        ).cpu()
        cpu_model.load_state_dict(
            {k: v.detach().cpu() for k, v in self._model.state_dict().items()}
        )
        cpu_model.eval()

        dummy_input = torch.zeros(
            (1, self.config.seq_len, len(self._active_features)),
            dtype=torch.float32,
        )
        torch.onnx.export(
            cpu_model,
            (dummy_input,),
            str(target_onnx),
            input_names=["sequence"],
            output_names=["prediction"],
            dynamic_axes={"sequence": {0: "batch_size"}, "prediction": {0: "batch_size"}},
            opset_version=17,
            dynamo=False,
        )

        meta = OnnxModelMetadata(
            feature_columns=self._active_features,
            seq_len=self.config.seq_len,
            feature_mean=[float(v) for v in self._mean],
            feature_std=[float(v) for v in self._std],
            pred_scale=float(self._pred_scale),
            signal_gain=float(self.config.signal_gain),
            input_name="sequence",
            output_name="prediction",
        )
        meta_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        return target_onnx, meta_path

    def to_onnx_predictor(self, onnx_path: str | Path) -> OnnxSequencePredictor:
        """Export model to ONNX and return a ready-to-use CPU OnnxSequencePredictor."""
        exported_onnx, meta_path = self.export_onnx(onnx_path)
        return OnnxSequencePredictor(exported_onnx, meta_path)
