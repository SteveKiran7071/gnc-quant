# GNC-Quant: Closed-Loop ML Trading System

[![CI](https://github.com/SteveKiran7071/gnc-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/SteveKiran7071/gnc-quant/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/inference-ONNX%20Runtime-005CED)
![Kubernetes k3s](https://img.shields.io/badge/deploy-k3s%20%2B%20Prometheus%20%2B%20Grafana-326CE5?logo=kubernetes&logoColor=white)
![Paper Only](https://img.shields.io/badge/execution-PAPER%20ONLY-2ea043)

**GNC-Quant** is an end-to-end **Guidance, Navigation & Control (GNC)** machine-learning paper-trading system for **US Equities/ETFs and 24/7 Crypto**. Built to bridge **aerospace/robotics control engineering** with **quantitative ML and edge MLOps**, it treats noisy multi-asset market streams as a closed-loop estimation, guidance, actuation, and telemetry problem—running live 24/7 on a self-hosted Kubernetes (`k3s`) cluster.

> **Disclaimer:** This is an educational and **paper-trading engineering research project**. It is **not financial advice**, makes no guarantee of future performance, and is hard-locked to `TRADING_MODE=paper` at both the Pydantic config and broker client layers.

---

## System Architecture (Closed-Loop GNC Pipeline)

```mermaid
flowchart LR
    A["Market Sensors<br/>Alpaca Free Hybrid SIP + IEX<br/>13,000+ Equities -> Top 50 + 33 Crypto<br/>+ Alpaca News Sentiment"] --> B["Navigation (State Estimation)<br/>Causal 3-State Singer Kalman Filter<br/>Joseph Covariance + Akhlaghi Adaptive R_t<br/>+ 30-Feature Cross-Asset & Macro Fusion<br/>(SPY, QQQ, NVDA, TLT, GLD, UUP, BTC, ETH)"]
    B --> C["Guidance (Adaptive Meta-Controller)<br/>Bounded Online Hedge Ensemble<br/>Kalman Control + Universal LightGBM<br/>+ Universal PyTorch Conv1D+LSTM -> ONNX"]
    C --> D["Control & Safety Envelope<br/>Low-Pass EWMA + Hysteresis Deadband<br/>Correlation Guard + Vol Cash Cushion<br/>Long/Flat/Short Caps + Daily Kill Switch"]
    D --> E["Actuation (Two-Phase Execution)<br/>Phase A Exits/Trims -> Phase B Entries<br/>Market Clock Gate + In-Flight Dedup<br/>Broker OTO Stop-Losses + Fractional Fallback"]
    E --> F["Telemetry Ground Station<br/>Prometheus /metrics + /healthz Watchdog<br/>Grafana Live Dashboard + ntfy Push Alerts<br/>Persistent PVC Audit Ledger"]
    E -.->|"Closed-Loop Feedback<br/>(Positions, Equity, Realized Outcomes)"| C
    E -.->|"Drawdown & Exposure State"| D
    G["Autonomous Weekly Retrainer<br/>k3s CronJob (CPU) / RTX 3050 (CUDA)<br/>Champion vs. Challenger OOS Lockbox Gate"] -.->|"Zero-Downtime Hot-Reload<br/>(/data/models PVC)"| C
```

---

## Key Engineering Pillars

### 1. Navigation — Strictly Causal State Estimation & Multi-Sensor Fusion
- **3-State Singer-Damped Constant-Acceleration Kalman Filter** in log-price space (`[level, velocity, acceleration]`), with Joseph-form covariance updates (guaranteed positive semi-definiteness), irregular-timestamp $\Delta t$ handling across market closures, and **Akhlaghi adaptive measurement noise ($R_t$)**.
- **Filter Consistency Verified on Real Markets:** Normalized Innovation Squared (NIS, theoretically optimal $\approx 1.0$) measured **`0.98`** on `SPY` and **`1.05`** on `BTC/USD`.
- **30-Feature Cross-Asset & Macro Sensor Fusion:** Aligns asynchronous regular-hours US equities (`SPY`, `QQQ`, `NVDA`), macro regime ETFs (`TLT` 20Y Treasuries, `GLD` Gold, `UUP` US Dollar), and 24/7 crypto (`BTC/USD`, `ETH/USD`) using backward-only `pd.merge_asof(..., direction="backward")`.
- **Automated Zero-Leakage CI Suite (`tests/test_leakage.py`):** Corrupts all future prices/volumes/macro bars after cutoff $t_0$ and asserts bit-identical features (`atol=1e-12`) for every row $t \le t_0$.

<p align="center">
  <img src="docs/images/kalman_real_SPY.png" alt="Kalman Filter Navigation Diagnostics on Real SPY Data" width="49%" />
  <img src="docs/images/kalman_real_BTC_USD.png" alt="Kalman Filter Navigation Diagnostics on Real BTC/USD Data" width="49%" />
</p>

---

### 2. Guidance & Closed-Loop MLOps (`v1 → v2 → v3` Promotion Gate)
- **Level 1 — Champion vs. Challenger OOS Lockbox Gate (`gnc_quant.mlops.retrain`):** Every new candidate bundle (**Universal Pooled PyTorch Conv1D+LSTM → ONNX** + **Universal Native LightGBM**, zero `scikit-learn`) is trained across the full screened universe (`96` symbols, `394k+` windows) and evaluated on an untouched chronological out-of-sample lockbox net of fees & slippage. Candidates must beat the active Champion on OOS Sharpe, pass Max Drawdown and Validation IC floors, and pass automated **GPU-vs-CPU ONNX parity (`< 1e-3` max abs diff)** before promotion.
- **Level 2 — Live Online Adaptive Meta-Controller (`AdaptiveEnsemblePredictor`):** Continuously re-weights `kalman_control`, `universal_lgbm`, and `universal_onnx` via bounded multiplicative Hedge updates with exact KL-divergence bisection projection onto `[0.10, 0.75]`—persisted across pod restarts on a Kubernetes `PersistentVolumeClaim`.

#### Verified Model Registry Progression (`artifacts/registry/registry.json`)
| Version | Feature Set & Data Feed | Symbols / Windows | ONNX Val IC | LGBM Val IC | OOS Lockbox Sharpe | OOS Max DD | Parity Diff | Gate Decision |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v1`** | 27-feat IEX | 83 / 324,803 | `+0.0144` | `+0.0426` | `-0.404` | `-4.27%` | `6.21e-5` | **REJECTED** *(below safety floor)* |
| **`v2`** | 27-feat IEX (Ensemble prior tuned) | 83 / 324,803 | `+0.0144` | `+0.0426` | `-0.213` | `-5.07%` | `6.21e-5` | **PROMOTED** *(bootstrap champion)* |
| **`v3`** | **30-feat Free Hybrid SIP + `TLT`/`GLD`/`UUP`** | **96 / 394,292** | **`+0.0242`** | **`+0.0903`** | **`+0.388`** | **`-2.91%`** | **`1.27e-4`** | **PROMOTED (`+0.851` Sharpe vs `v2`)** |

---

### 3. Honest 6-Year 4-Way Walk-Forward Benchmarks
All four strategies run through the exact same purged chronological walk-forward folds, realistic fee + slippage model, and closed-loop risk controller (`max_position_weight=0.25`, `target_annual_vol=0.15`, low-pass EWMA + hysteresis deadband):

#### `NVDA` — 6 Years Hourly (`12,192` bars, `5` Purged OOS Folds, `7,310` OOS bars)
| Strategy | Ann. Return | Sharpe | Sortino | Max DD | Calmar | Turnover/yr | OOS Fold Consistency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold** *(same vol-ctrl)* | `+9.32%` | `1.00` | `1.48` | `-12.08%` | `0.77` | `0.4×` | `80%` |
| **Kalman Control** *(classical)* | `+2.74%` | `1.00` | `1.50` | **`-3.28%`** | `0.83` | `6.8×` | `60%` |
| **LightGBM** *(27-feat tabular)* | `+3.89%` | **`1.06`** | **`1.61`** | `-4.51%` | **`0.86`** | `1.6×` | **`80%`** |
| **PyTorch Conv1D+LSTM → ONNX** | `+5.14%` | `0.94` | `1.50` | `-7.58%` | `0.68` | `6.3×` | `60%` |

*(ONNX CPU inference measured **`0.016 ms/bar`** on `NVDA` with `6.99e-4` CUDA-vs-ONNX max abs diff.)*

<p align="center">
  <img src="docs/images/benchmark_NVDA.png" alt="NVDA 4-Way Purged Walk-Forward Benchmark" width="58%" />
  <img src="docs/images/feature_importance_NVDA.png" alt="NVDA LightGBM Feature Importance" width="40%" />
</p>

#### Honest Failure Analysis — `BTC/USD` & `15Min` vs. `1Hour` Control-Theory Ablation
Single-asset hourly trading on `BTC/USD` (`52,032` bars) showed negative net Sharpe (`-0.24` Kalman, `-0.02` LightGBM, `-0.08` ONNX vs. `+0.52` Buy & Hold) due to `15 bps` one-way crypto spread/slippage drag. We ran a controlled **`15Min` vs. `1Hour` oversampling ablation** across all 5 anchors (`2026-08-11` → `2026-12-09`, exact same 120-day OOS bear-market lockbox):

| Timeframe & Low-Pass Filter | Strategy | OOS Return | Sharpe | Max DD | Turnover/yr | Fee + Slippage Drag |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`1Hour`** *(default `alpha=0.15, db=0.03`)* | Buy & Hold | `-3.01%` | `-1.41` | `-6.36%` | `4.0×` | `0.14%` |
| **`1Hour`** *(default)* | Adaptive Ensemble | `-1.75%` | `-1.65` | `-3.32%` | `20.0×` | `0.78%` |
| **`15Min`** *(default `alpha=0.15, db=0.03`)* | Adaptive Ensemble | `-1.93%` | `-2.17` | `-3.34%` | `40.2×` | **`1.57%`** *(crypto `3.23%`!)* |
| **`15Min`** *(matched LPF `alpha=0.05, db=0.04`)* | **Adaptive Ensemble** | **`-1.11%`** | **`-1.22`** | **`-2.39%`** | **`8.0×`** | **`0.30%`** |

**Engineering Takeaway:** Unfiltered `15Min` doubled turnover and got eroded by crypto spreads, whereas stronger low-pass filtering + hysteresis deadband crushed actuator chatter (`0.78% → 0.30%` cost drag) and reduced drawdown (`-3.32% → -2.39%`). That directly drove three production upgrades in `v3`: tightened low-pass filtering (`--ema-alpha 0.12 --deadband 0.035`), a **cost-aware crypto entry threshold** (`0.26` vs. `0.18` equities), and the **correlation diversification guard**.

<p align="center">
  <img src="docs/images/timeframe_15m_vs_1h.png" alt="15Min vs 1Hour Oversampling and Low-Pass Ablation" width="90%" />
</p>

---

### 4. Control, Safety Envelope & Production Hardening
- **Automated Long / Flat / Short Cross-Sectional Allocator (`control/allocator.py`):** Scans all ~13,000+ tradable Alpaca US equities + 33 crypto pairs in ~6 seconds → Top 50 liquid equities + 33 crypto → selects up to **6 Longs** and **4 Shortable Equity Shorts** (crypto strictly Long/Flat).
- **Hard Immutable Risk Caps:** Single position `<= 15%`, short book `<= 40%`, gross exposure `<= 100%`, **correlation cluster guard** (blocks near-duplicate ETFs `>= 0.90` and limits correlated clusters `>= 0.78`), **dynamic volatility-regime cash cushion** (throttles gross down toward `50%` under high `vol_z`), and **UTC daily drawdown kill switch (`-3%`)**.
- **Two-Phase Execution & Small-Account Resilience (`execution/broker.py`, `execution/loop.py`):**
  - **Phase A (exits, flips, trims)** always executes before **Phase B (new entries, scale-ups)** with an intermediate buying-power refresh.
  - **Market Clock Gate & In-Flight Order Deduplication:** Prevents after-hours equity order stacking while keeping 24/7 crypto active; distinguishes working market/limit orders from protective child `STOP` legs.
  - **Automatic Small-Account (`$100+`) Fractional Fallback + FINRA `$2,000` Short Guard:** Whole shares use broker-side **OTO Stop-Losses**; accounts where 1 share exceeds budget fall back cleanly to fractional notional orders and automatically disable margin shorting below `$2,000`.
- **Self-Healing Runtime:** Global `30s` socket timeout, transient API error backoff, and a `/healthz` stall watchdog returning HTTP `503` if no cycle completes within 20 minutes so `k3s` auto-restarts any hung loop.

---

### 5. Edge MLOps & Kubernetes (`k3s`) Telemetry Ground Station
- **Hardware-Aware Container Split:**
  - `docker/Dockerfile` (`gnc-quant:latest`): Ultra-slim CPU-only inference pod (`onnxruntime` + native `lightgbm`, **zero PyTorch/CUDA/scikit-learn**, runs in `~215 MiB` RAM on a 2-core Intel `i3-6100` `k3s` node).
  - `docker/Dockerfile.trainer` (`gnc-quant-trainer:latest`): Autonomous Sunday 2:00 AM EST `k3s` `CronJob` (`k8s/retrain-cronjob.yaml`) sharing a `1Gi` `PersistentVolumeClaim` (`k8s/pvc.yaml`) with the live pod—promotes winning Challengers into `/data/models` where the trading pod **hot-reloads them live with zero restart** (and automatically uses CUDA if a compatible GPU is present).
- **Observability & Mobile Alerts:** Prometheus scrapes `/metrics` (`:8000`) into a 16-panel auto-provisioned **Grafana Ground Station** (`k8s/grafana.yaml`, `"liveNow": true`), paired with rate-limited **`ntfy` mobile push notifications** for Kill Switch trips, rebalances, errors, and weekly promotion scorecards, plus an append-only `/data/state/trade_audit.jsonl` ledger.

---

## Repository Layout

```text
gnc-quant/
├── .github/workflows/ci.yml        # Automated ruff lint/format + 49 pytest unit & leakage tests
├── docker/
│   ├── Dockerfile                  # Slim CPU-only live inference pod (zero PyTorch/CUDA)
│   └── Dockerfile.trainer          # Weekly autonomous retraining image (CPU PyTorch / auto-CUDA)
├── docs/images/                    # Curated dark-theme diagnostic & benchmark figures
├── k8s/
│   ├── namespace.yaml              # trading namespace
│   ├── pvc.yaml                    # 1Gi PersistentVolumeClaim (/data/state, /data/models, /data/raw)
│   ├── deployment.yaml             # Hardened live paper-trading pod + /healthz watchdog
│   ├── retrain-cronjob.yaml        # Weekly Sunday 07:00 UTC Champion vs. Challenger CronJob
│   ├── grafana.yaml                # Auto-provisioned 16-panel Grafana Ground Station
│   └── secret.example.yaml         # Template for Alpaca Paper + ntfy secrets (never commit real keys)
├── src/gnc_quant/
│   ├── config.py                   # Typed Pydantic settings locked to TRADING_MODE="paper"
│   ├── data/                       # Hybrid SIP/IEX fetcher, full-universe screener, news sentiment, Parquet store
│   ├── estimation/                 # Causal 3-state adaptive Kalman filter & 30-feature cross-asset/macro fusion
│   ├── models/                     # Buy&Hold, Kalman Control, LightGBM, PyTorch->ONNX, Adaptive Hedge Ensemble
│   ├── control/                    # Low-pass risk controller & correlation-aware Long/Flat/Short allocator
│   ├── backtest/                   # Purged walk-forward engine, metrics, 4-way benchmark CLI & plots
│   ├── mlops/                      # Model registry & OOS lockbox Champion vs. Challenger promotion gate
│   ├── execution/                  # Alpaca Paper & Simulated brokers, two-phase closed-loop runner
│   └── telemetry/                  # Prometheus metrics, /healthz watchdog server, ntfy alerts, JSONL audit log
└── tests/                          # 49 automated tests (zero-leakage, ONNX parity, risk caps, execution, alerts)
```

---

## Quickstart

```powershell
# 1. Install Python 3.12 + dependencies (CUDA PyTorch on Windows, CPU PyTorch on Linux)
uv sync

# 2. Configure paper-only credentials (never commit .env)
Copy-Item .env.example .env

# 3. Run linting, formatting, and all 49 unit / leakage / ONNX parity tests
uv run ruff check .
uv run ruff format --check .
uv run pytest -v

# 4. Run an offline closed-loop simulation cycle with Prometheus telemetry on :8000
uv run python -m gnc_quant --simulate --strategy kalman --max-cycles 3 --poll-seconds 0.2

# 5. Train & evaluate a Challenger bundle through the OOS lockbox promotion gate
uv run python -m gnc_quant.mlops.retrain --refresh-days 7 --epochs 20
```
