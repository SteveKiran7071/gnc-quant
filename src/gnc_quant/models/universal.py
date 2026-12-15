"""Universal pooled cross-sectional PyTorch LSTM -> ONNX trainer.

Trains ONE scale-invariant 27-feature model pooled across multi-year history of
the entire screened Alpaca equity + crypto universe on local RTX 3050 CUDA GPU,
so it generalizes to any stock or crypto surfaced by the daily full-universe scan.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gnc_quant.config import Settings
from gnc_quant.data import (
    AlpacaHistoricalFetcher,
    AlpacaUniverseScreener,
    ParquetBarStore,
    UniverseScreenerConfig,
)
from gnc_quant.estimation import ALL_ML_FEATURE_COLUMNS, build_multi_asset_features
from gnc_quant.models.base import compute_training_targets
from gnc_quant.models.onnx_runtime import (
    OnnxModelMetadata,
    OnnxSequencePredictor,
    build_causal_windows,
)
from gnc_quant.models.torch_sequence import GNCSequenceNet

DEFAULT_ANCHORS: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "NVDA",
    "TLT",
    "GLD",
    "UUP",
    "BTC/USD",
    "ETH/USD",
)


class UniversalTrainConfig(BaseModel):
    """Hyperparameters for the universal pooled cross-asset sequence model."""

    feature_columns: tuple[str, ...] = ALL_ML_FEATURE_COLUMNS
    seq_len: int = Field(default=24, ge=8, le=128)
    conv_channels: int = Field(default=48, ge=8, le=128)
    hidden_size: int = Field(default=48, ge=8, le=256)
    dropout: float = Field(default=0.15, ge=0.0, le=0.5)
    epochs: int = Field(default=20, ge=1, le=100)
    batch_size: int = Field(default=256, ge=16, le=1024)
    learning_rate: float = Field(default=1.2e-3, gt=0.0, le=0.1)
    weight_decay: float = Field(default=1e-3, ge=0.0)
    val_fraction: float = Field(default=0.15, gt=0.05, lt=0.4)
    patience: int = Field(default=5, ge=2)
    target_horizon: int = Field(default=1, ge=1)
    max_windows_per_symbol: int = Field(
        default=6000,
        ge=200,
        description="Caps per-symbol windows so 24/7 crypto doesn't overwhelm equities.",
    )
    signal_gain: float = Field(default=1.25, gt=0.0)
    seed: int = 42


def train_universal_onnx_model(
    fused_features_by_symbol: dict[str, pd.DataFrame],
    output_onnx_path: str | Path,
    config: UniversalTrainConfig | None = None,
) -> dict[str, object]:
    """Train a universal pooled GNCSequenceNet on CUDA/CPU and export to ONNX."""
    cfg = config or UniversalTrainConfig()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = "cpu"
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = str(torch.cuda.get_device_name(device))

    cols = list(cfg.feature_columns)
    seq_len = cfg.seq_len
    horizon = cfg.target_horizon

    # 1. Collect per-symbol chronological train/val raw arrays (strict zero leakage!)
    tr_raw_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    val_raw_blocks: list[tuple[np.ndarray, np.ndarray]] = []

    for _sym, df in sorted(fused_features_by_symbol.items()):
        if len(df) < seq_len + horizon + 60:
            continue
        feat_df, y_all = compute_training_targets(df, horizon=horizon)
        raw_x = feat_df.loc[:, cols].to_numpy(dtype=np.float32)

        # Keep most recent max_windows_per_symbol rows to balance equities vs. 24/7 crypto
        if len(raw_x) > cfg.max_windows_per_symbol:
            raw_x = raw_x[-cfg.max_windows_per_symbol :]
            y_all = y_all[-cfg.max_windows_per_symbol :]

        n = len(raw_x)
        val_n = max(seq_len + 10, int(n * cfg.val_fraction))
        tr_end = n - val_n - horizon
        if tr_end <= seq_len + 10:
            continue

        tr_raw_blocks.append((raw_x[:tr_end], y_all[:tr_end].astype(np.float32)))
        val_raw_blocks.append((raw_x[n - val_n :], y_all[n - val_n :].astype(np.float32)))

    if not tr_raw_blocks:
        raise ValueError("No symbols had sufficient bars to train the universal model.")

    # 2. Compute global standardization strictly on pooled training rows only
    all_tr_rows = np.concatenate([blk[0] for blk in tr_raw_blocks], axis=0)
    mean = np.mean(all_tr_rows, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(all_tr_rows, axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std > 1e-6, std, 1.0).astype(np.float32)

    def _build_pooled_windows(
        blocks: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        x_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        for raw_x, y_arr in blocks:
            scaled = np.clip((raw_x - mean) / std, -8.0, 8.0).astype(np.float32)
            out_n = len(scaled) - seq_len + 1
            if out_n <= 0:
                continue
            wins = build_causal_windows(scaled, seq_len=seq_len, output_count=out_n)
            x_list.append(wins)
            y_list.append(y_arr[seq_len - 1 :])
        return np.concatenate(x_list, axis=0), np.concatenate(y_list, axis=0)

    x_tr, y_tr = _build_pooled_windows(tr_raw_blocks)
    x_val, y_val = _build_pooled_windows(val_raw_blocks)

    t0 = time.perf_counter()
    model = GNCSequenceNet(
        n_features=len(cols),
        conv_channels=cfg.conv_channels,
        hidden_size=cfg.hidden_size,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = nn.HuberLoss(delta=1.0)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=512,
        shuffle=False,
    )

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    epochs_run = 0

    for epoch in range(1, cfg.epochs + 1):
        epochs_run = epoch
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                val_losses.append(float(criterion(model(xb), yb).item()) * len(xb))
        val_loss = sum(val_losses) / max(len(x_val), 1)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device).eval()

    # Calibrate prediction scale & OOS validation metrics
    val_preds_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for xb, _ in val_loader:
            val_preds_chunks.append(model(xb.to(device)).detach().cpu().numpy().astype(np.float64))
    val_preds = np.concatenate(val_preds_chunks, axis=0)
    pred_scale = max(float(np.std(val_preds)), 0.05)

    y_val_f = y_val.astype(np.float64)
    val_ic = float(np.corrcoef(val_preds, y_val_f)[0, 1]) if np.std(val_preds) > 1e-9 else 0.0
    dir_acc = float(np.mean(np.sign(val_preds) == np.sign(y_val_f)))

    # 3. Export CPU ONNX artifact + metadata & verify parity
    target_onnx = Path(output_onnx_path)
    target_onnx.parent.mkdir(parents=True, exist_ok=True)
    meta_path = target_onnx.with_suffix(".meta.json")

    cpu_model = GNCSequenceNet(
        n_features=len(cols),
        conv_channels=cfg.conv_channels,
        hidden_size=cfg.hidden_size,
        dropout=cfg.dropout,
    ).cpu()
    cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    cpu_model.eval()

    dummy = torch.zeros((1, seq_len, len(cols)), dtype=torch.float32)
    torch.onnx.export(
        cpu_model,
        (dummy,),
        str(target_onnx),
        input_names=["sequence"],
        output_names=["prediction"],
        dynamic_axes={"sequence": {0: "batch_size"}, "prediction": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )

    meta = OnnxModelMetadata(
        feature_columns=cfg.feature_columns,
        seq_len=seq_len,
        feature_mean=[float(v) for v in mean],
        feature_std=[float(v) for v in std],
        pred_scale=pred_scale,
        signal_gain=cfg.signal_gain,
        input_name="sequence",
        output_name="prediction",
    )
    meta_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    # Verify CPU ONNX vs PyTorch GPU/CPU parity on a 256-window sample
    predictor = OnnxSequencePredictor(target_onnx, meta_path)
    sample_x = x_val[:256]
    t_inf = time.perf_counter()
    ort_raw = predictor.predict_raw(sample_x)
    ort_ms = (time.perf_counter() - t_inf) * 1000.0
    parity_diff = float(np.max(np.abs(ort_raw - val_preds[: len(ort_raw)])))

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "onnx_path": str(target_onnx),
        "device": str(device),
        "gpu_name": gpu_name,
        "peak_vram_mb": peak_vram_mb,
        "n_symbols": len(tr_raw_blocks),
        "n_features": len(cols),
        "train_windows": int(len(x_tr)),
        "val_windows": int(len(x_val)),
        "epochs_run": epochs_run,
        "best_val_huber": round(best_val_loss, 6),
        "val_ic": round(val_ic, 4),
        "val_dir_accuracy": round(dir_acc, 4),
        "pred_scale": round(pred_scale, 5),
        "parity_max_abs_diff": parity_diff,
        "onnx_256_batch_ms": round(ort_ms, 3),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan full Alpaca universe, fetch multi-year bars, and train universal ONNX."
    )
    parser.add_argument("--top-n-equities", type=int, default=50)
    parser.add_argument("--years", type=int, default=3, help="Years of hourly history per symbol.")
    parser.add_argument("--timeframe", default="1Hour")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/models/universal_gnc_sequence.onnx"),
    )
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args(argv)

    settings = Settings()
    screener = AlpacaUniverseScreener.from_settings(
        settings,
        config=UniverseScreenerConfig(top_n_equities=args.top_n_equities),
    )
    universe = screener.scan()
    print(
        f"Screened {universe.scanned_equities_count} equities + {universe.scanned_crypto_count} "
        f"crypto -> {len(universe.equities)} top equities + {len(universe.crypto)} crypto",
        flush=True,
    )

    store = ParquetBarStore(root_dir=args.data_dir)
    fetcher = AlpacaHistoricalFetcher.from_settings(settings)

    end_dt = datetime.now(tz=UTC)
    start_dt = end_dt - timedelta(days=365 * args.years)
    bars_by_sym: dict[str, pd.DataFrame] = {}

    # Load existing cached Parquet or batch-fetch missing symbols incrementally
    to_fetch: list[str] = []
    for sym in universe.all_symbols:
        try:
            df = store.load(sym, args.timeframe)
            if len(df) >= 1200:
                bars_by_sym[sym] = df
                continue
        except FileNotFoundError:
            pass
        to_fetch.append(sym)

    if to_fetch:
        print(
            f"Batch-fetching {args.years}y {args.timeframe} bars for {len(to_fetch)} symbols...",
            flush=True,
        )
        # Fetch in 180-day windows and upsert immediately to Parquet for resumability
        cursor = start_dt
        step = timedelta(days=180)
        chunk_idx = 0
        while cursor < end_dt:
            chunk_idx += 1
            chunk_end = min(cursor + step, end_dt)
            batch_map = fetcher.fetch_bars_batch(
                symbols=to_fetch,
                timeframe=args.timeframe,
                start=cursor,
                end=chunk_end,
                chunk_size=15,
            )
            for sym, part in batch_map.items():
                if not part.empty:
                    store.upsert(part, symbol=sym, timeframe=args.timeframe)
            c_start = cursor.strftime("%Y-%m-%d")
            c_end = chunk_end.strftime("%Y-%m-%d")
            print(
                f"  [chunk {chunk_idx}] {c_start}..{c_end}: saved {len(batch_map)} symbols",
                flush=True,
            )
            cursor = chunk_end

        for sym in to_fetch:
            try:
                bars_by_sym[sym] = store.load(sym, args.timeframe)
            except FileNotFoundError:
                continue

    print(f"Building 27-feature cross-asset tensors for {len(bars_by_sym)} symbols...", flush=True)
    fused = build_multi_asset_features(
        bars_by_symbol=bars_by_sym,
        timeframe=args.timeframe,
        anchor_symbols=DEFAULT_ANCHORS,
    )

    print("Starting RTX 3050 CUDA training...", flush=True)
    summary = train_universal_onnx_model(
        fused_features_by_symbol=fused,
        output_onnx_path=args.out,
        config=UniversalTrainConfig(epochs=args.epochs),
    )
    print("\n=== Universal Cross-Asset ONNX Training Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
