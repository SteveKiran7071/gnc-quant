"""Level 1 Closed-Loop Retraining: automated Champion vs. Challenger OOS lockbox pipeline."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from gnc_quant.backtest.metrics import compute_performance_metrics
from gnc_quant.config import Settings
from gnc_quant.control import ClosedLoopRiskController, ControllerConfig
from gnc_quant.data import (
    AlpacaHistoricalFetcher,
    AlpacaUniverseScreener,
    ParquetBarStore,
    UniverseScreenerConfig,
    infer_asset_class,
    is_crypto_symbol,
)
from gnc_quant.estimation import build_multi_asset_features, estimate_bars_per_year
from gnc_quant.mlops.registry import (
    ModelRegistry,
    ModelScorecard,
    PromotionGateConfig,
    evaluate_promotion_gate,
)
from gnc_quant.models import (
    AdaptiveEnsembleConfig,
    AdaptiveEnsemblePredictor,
    KalmanProportionalStrategy,
    OnnxSequencePredictor,
    UniversalLGBMConfig,
    UniversalLGBMPredictor,
    train_universal_lgbm_model,
)
from gnc_quant.models.universal import (
    DEFAULT_ANCHORS,
    UniversalTrainConfig,
    train_universal_onnx_model,
)
from gnc_quant.telemetry import NtfyConfig, NtfyNotifier


class _LockboxPredictor(Protocol):
    def predict_signals(
        self,
        test_df: pd.DataFrame,
        context_df: pd.DataFrame | None = None,
    ) -> np.ndarray: ...


def evaluate_predictor_on_lockbox(
    predictor: _LockboxPredictor,
    fused_by_symbol: dict[str, pd.DataFrame],
    lockbox_fraction: float = 0.15,
    timeframe: str = "1Hour",
    eval_symbols: tuple[str, ...] = DEFAULT_ANCHORS,
    seq_warmup: int = 32,
) -> dict[str, float]:
    """Evaluate a predictor head-to-head on the strictly out-of-sample chronological lockbox."""
    sharpes: list[float] = []
    calmars: list[float] = []
    max_dds: list[float] = []

    for sym in eval_symbols:
        df = fused_by_symbol.get(sym)
        if df is None or len(df) < 200:
            continue

        n = len(df)
        lock_n = max(80, int(n * lockbox_fraction))
        start_idx = n - lock_n
        ctx_start = max(0, start_idx - seq_warmup)

        test_df = df.iloc[start_idx:].reset_index(drop=True)
        ctx_df = df.iloc[ctx_start:start_idx].reset_index(drop=True)

        signals = predictor.predict_signals(test_df, context_df=ctx_df)
        is_crypto = is_crypto_symbol(sym)
        cost_rate = (15.0 if is_crypto else 5.0) / 1e4

        ctrl = ClosedLoopRiskController(
            ControllerConfig(
                max_position_weight=0.15,
                target_annual_vol=0.20,
                signal_ema_alpha=0.15,
                min_rebalance_delta=0.03,
                allow_short=not is_crypto,
            )
        )

        equity = 100_000.0
        held_weight = 0.0
        closes = test_df["close"].to_numpy(dtype=np.float64)
        vols = test_df["kf_annual_vol"].to_numpy(dtype=np.float64)
        timestamps = pd.to_datetime(test_df["timestamp"], utc=True)
        rows: list[dict[str, object]] = []

        for idx in range(len(test_df)):
            prev_eq = equity
            px = float(closes[idx])
            ret = 0.0 if idx == 0 else (px / float(closes[idx - 1])) - 1.0
            eq_pre = max(equity * (1.0 + held_weight * ret), 1e-6)
            act = ctrl.step(
                raw_signal=float(signals[idx]),
                annual_vol=float(vols[idx]),
                equity=eq_pre,
                price=px,
                timestamp=timestamps.iloc[idx],
            )
            cost_frac = abs(act.applied_delta) * cost_rate
            equity = max(eq_pre * (1.0 - cost_frac), 1e-6)
            rows.append(
                {
                    "equity": equity,
                    "net_return": (equity / prev_eq) - 1.0,
                    "applied_delta": act.applied_delta,
                    "cost_frac": cost_frac,
                    "held_weight": held_weight,
                    "kill_switch_active": act.kill_switch_active,
                }
            )
            held_weight = act.target_weight

        eq_df = pd.DataFrame.from_records(rows)
        bpy = estimate_bars_per_year(infer_asset_class(sym), timeframe=timeframe)
        metrics = compute_performance_metrics(sym, eq_df, bars_per_year=bpy)
        sharpes.append(metrics.sharpe_ratio)
        calmars.append(metrics.calmar_ratio)
        max_dds.append(metrics.max_drawdown)

    if not sharpes:
        raise ValueError("No benchmark symbols available for OOS lockbox evaluation.")

    return {
        "oos_sharpe": float(np.mean(sharpes)),
        "oos_calmar": float(np.mean(calmars)),
        "oos_max_dd": float(np.min(max_dds)),
        "n_eval_symbols": float(len(sharpes)),
    }


def _cached_history_span_days(pq_path: Path) -> float:
    """Return the UTC timestamp span (in days) of a cached Parquet file, or 0.0 if unreadable."""
    if not pq_path.exists():
        return 0.0
    try:
        ts_df = pd.read_parquet(pq_path, columns=["timestamp"], engine="pyarrow")
    except Exception:
        return 0.0
    if ts_df.empty or "timestamp" not in ts_df.columns:
        return 0.0
    ts = pd.to_datetime(ts_df["timestamp"], utc=True)
    return max(0.0, float((ts.max() - ts.min()).total_seconds() / 86_400.0))


def _classify_symbols_for_refresh(
    store: ParquetBarStore,
    symbols: Iterable[str],
    timeframe: str,
    bootstrap_days: int,
    min_span_tolerance_days: int = 30,
) -> tuple[list[str], list[str]]:
    """Split symbols into (needs_bootstrap_or_backfill, needs_incremental_refresh)."""
    min_required_days = max(0, bootstrap_days - min_span_tolerance_days)
    needs_bootstrap: list[str] = []
    needs_refresh: list[str] = []
    for sym in symbols:
        pq_path = store.path_for(sym, timeframe)
        if pq_path.exists() and (
            bootstrap_days <= 0 or _cached_history_span_days(pq_path) >= min_required_days
        ):
            needs_refresh.append(sym)
        else:
            needs_bootstrap.append(sym)
    return needs_bootstrap, needs_refresh


def _load_or_refresh_universe_bars(
    data_dir: Path,
    timeframe: str,
    refresh_days: int,
    bootstrap_days: int,
    skip_fetch: bool,
    top_n_equities: int,
) -> dict[str, pd.DataFrame]:
    store = ParquetBarStore(root_dir=data_dir)
    if not skip_fetch and refresh_days > 0:
        settings = Settings()
        screener = AlpacaUniverseScreener.from_settings(
            settings,
            config=UniverseScreenerConfig(top_n_equities=top_n_equities),
        )
        universe = screener.scan()
        fetcher = AlpacaHistoricalFetcher.from_settings(settings)
        end_dt = datetime.now(tz=UTC)

        missing_syms, existing_syms = _classify_symbols_for_refresh(
            store=store,
            symbols=universe.all_symbols,
            timeframe=timeframe,
            bootstrap_days=bootstrap_days,
        )
        print(
            f"   Cache check: {len(missing_syms)} symbols need {bootstrap_days}d backfill, "
            f"{len(existing_syms)} symbols need {refresh_days}d incremental refresh.",
            flush=True,
        )

        if missing_syms and bootstrap_days > 0:
            boot_start = end_dt - timedelta(days=bootstrap_days)
            step = timedelta(days=365)
            cursor = boot_start
            while cursor < end_dt:
                chunk_end = min(cursor + step, end_dt)
                boot_map = fetcher.fetch_bars_batch(
                    symbols=missing_syms,
                    timeframe=timeframe,
                    start=cursor,
                    end=chunk_end,
                    chunk_size=15,
                )
                for sym, part in boot_map.items():
                    if not part.empty:
                        store.upsert(part, symbol=sym, timeframe=timeframe)
                cursor = chunk_end

        if existing_syms:
            start_dt = end_dt - timedelta(days=refresh_days)
            batch_map = fetcher.fetch_bars_batch(
                symbols=existing_syms,
                timeframe=timeframe,
                start=start_dt,
                end=end_dt,
                chunk_size=20,
            )
            for sym, part in batch_map.items():
                if not part.empty:
                    store.upsert(part, symbol=sym, timeframe=timeframe)

    bars_by_sym: dict[str, pd.DataFrame] = {}
    tf_suffix = f"_{timeframe}.parquet"
    for pq in store.list_cached():
        if not pq.name.endswith(tf_suffix):
            continue
        df = pd.read_parquet(pq, engine="pyarrow")
        if df.empty or "symbol" not in df.columns:
            continue
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        sym = str(df["symbol"].iloc[0]).strip().upper()
        bars_by_sym[sym] = df
    return bars_by_sym


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run gated Champion vs. Challenger retraining for Universal ONNX + LightGBM."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--registry-dir", type=Path, default=Path("artifacts/registry"))
    parser.add_argument("--live-models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--timeframe", default="1Hour")
    parser.add_argument("--top-n-equities", type=int, default=50)
    parser.add_argument(
        "--refresh-days",
        type=int,
        default=7,
        help="Incremental days of fresh Alpaca bars to upsert before retraining (default: 7).",
    )
    parser.add_argument(
        "--bootstrap-days",
        type=int,
        default=730,
        help="History window fetched/backfilled for uncached or short caches (default: 730).",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip live Alpaca refresh and train directly on cached Parquet files.",
    )
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--target-horizon", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    print("1. Loading universe bars...", flush=True)
    bars_by_sym = _load_or_refresh_universe_bars(
        data_dir=args.data_dir,
        timeframe=args.timeframe,
        refresh_days=args.refresh_days,
        bootstrap_days=args.bootstrap_days,
        skip_fetch=args.skip_fetch,
        top_n_equities=args.top_n_equities,
    )
    print(f"   Loaded {len(bars_by_sym)} cached symbols.", flush=True)

    print("2. Building 30-feature cross-asset + macro tensors...", flush=True)
    fused = build_multi_asset_features(
        bars_by_symbol=bars_by_sym,
        timeframe=args.timeframe,
        anchor_symbols=DEFAULT_ANCHORS,
    )

    registry = ModelRegistry(
        registry_dir=args.registry_dir,
        live_models_dir=args.live_models_dir,
    )
    version = registry.allocate_version()
    staging_dir = args.registry_dir / "staging"
    staged_onnx = staging_dir / "universal_gnc_sequence.onnx"
    staged_lgbm = staging_dir / "universal_gnc_lgbm.txt"

    print(
        f"3. Training Challenger v{version} (Universal ONNX + Universal LightGBM)...",
        flush=True,
    )
    onnx_summary = train_universal_onnx_model(
        fused_features_by_symbol=fused,
        output_onnx_path=staged_onnx,
        config=UniversalTrainConfig(
            epochs=args.epochs,
            target_horizon=args.target_horizon,
            seed=args.seed,
        ),
    )
    lgbm_summary = train_universal_lgbm_model(
        fused_features_by_symbol=fused,
        output_model_path=staged_lgbm,
        config=UniversalLGBMConfig(
            target_horizon=args.target_horizon,
            seed=args.seed,
        ),
    )
    print(f"   ONNX summary: {json.dumps(onnx_summary)}", flush=True)
    print(f"   LGBM summary: {json.dumps(lgbm_summary)}", flush=True)

    print("4. Evaluating Challenger vs. Champion on untouched OOS lockbox...", flush=True)
    expert_map: dict[str, _LockboxPredictor] = {
        "kalman_control": KalmanProportionalStrategy(),
        "universal_lgbm": UniversalLGBMPredictor(staged_lgbm),
        "universal_onnx": OnnxSequencePredictor(staged_onnx),
    }
    for exp_name, exp_pred in expert_map.items():
        exp_res = evaluate_predictor_on_lockbox(
            predictor=exp_pred,
            fused_by_symbol=fused,
            timeframe=args.timeframe,
        )
        print(
            f"   [lockbox] {exp_name:<15s} | Sharpe={exp_res['oos_sharpe']:+.3f} "
            f"Calmar={exp_res['oos_calmar']:+.3f} MaxDD={exp_res['oos_max_dd']:.2%}",
            flush=True,
        )

    challenger_ensemble = AdaptiveEnsemblePredictor(
        experts=expert_map,
        config=AdaptiveEnsembleConfig(),
        initial_weights={
            "universal_lgbm": 0.45,
            "universal_onnx": 0.40,
            "kalman_control": 0.15,
        },
    )
    challenger_lockbox = evaluate_predictor_on_lockbox(
        predictor=challenger_ensemble,
        fused_by_symbol=fused,
        timeframe=args.timeframe,
    )
    print(
        f"   [lockbox] {'ensemble':<15s} | Sharpe={challenger_lockbox['oos_sharpe']:+.3f} "
        f"Calmar={challenger_lockbox['oos_calmar']:+.3f} "
        f"MaxDD={challenger_lockbox['oos_max_dd']:.2%}",
        flush=True,
    )

    champion_card = registry.active_champion
    champion_eval: ModelScorecard | None = None
    if champion_card is not None and Path(champion_card.onnx_artifact).exists():
        champ_experts: dict[str, _LockboxPredictor] = {
            "kalman_control": KalmanProportionalStrategy(),
            "universal_onnx": OnnxSequencePredictor(champion_card.onnx_artifact),
        }
        if champion_card.lgbm_artifact and Path(champion_card.lgbm_artifact).exists():
            champ_experts["universal_lgbm"] = UniversalLGBMPredictor(champion_card.lgbm_artifact)
        champ_ens = AdaptiveEnsemblePredictor(
            experts=champ_experts, config=AdaptiveEnsembleConfig()
        )
        champ_lockbox = evaluate_predictor_on_lockbox(
            predictor=champ_ens,
            fused_by_symbol=fused,
            timeframe=args.timeframe,
        )
        champion_eval = champion_card.model_copy(
            update={
                "oos_sharpe": champ_lockbox["oos_sharpe"],
                "oos_calmar": champ_lockbox["oos_calmar"],
                "oos_max_dd": champ_lockbox["oos_max_dd"],
            }
        )

    challenger_card = ModelScorecard(
        version=version,
        created_at_utc=datetime.now(tz=UTC).isoformat(),
        onnx_artifact=str(staged_onnx),
        lgbm_artifact=str(staged_lgbm),
        n_symbols=int(onnx_summary["n_symbols"]),
        train_windows=int(onnx_summary["train_windows"]),
        val_ic=float(onnx_summary["val_ic"]),
        oos_sharpe=challenger_lockbox["oos_sharpe"],
        oos_calmar=challenger_lockbox["oos_calmar"],
        oos_max_dd=challenger_lockbox["oos_max_dd"],
        parity_max_abs_diff=float(onnx_summary["parity_max_abs_diff"]),
    )

    promoted, reason = evaluate_promotion_gate(
        challenger=challenger_card,
        champion=champion_eval,
        config=PromotionGateConfig(),
    )
    final_card = registry.record_decision(
        challenger=challenger_card,
        promoted=promoted,
        reason=reason,
        staged_onnx=staged_onnx,
        staged_lgbm=staged_lgbm,
    )

    print("\n=== Champion vs. Challenger Gate Decision ===", flush=True)
    print(f"Decision : {final_card.decision_reason}", flush=True)
    print(f"Scorecard: {final_card.model_dump_json(indent=2)}", flush=True)

    retrain_settings = Settings()
    if retrain_settings.ntfy_topic.get_secret_value().strip():
        notifier = NtfyNotifier(
            NtfyConfig(
                topic=retrain_settings.ntfy_topic.get_secret_value(),
                server_url=retrain_settings.ntfy_server_url,
            )
        )
        notifier.notify_promotion(
            promoted=promoted,
            version=version,
            oos_sharpe=challenger_lockbox["oos_sharpe"],
            oos_max_dd=challenger_lockbox["oos_max_dd"],
            reason=final_card.decision_reason,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
