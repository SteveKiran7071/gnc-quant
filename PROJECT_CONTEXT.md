# Project Context: GNC-Quant (Closed-Loop ML Trading System)

> **Purpose of this file:** Resume this project in any fresh Antigravity workspace/conversation with full architectural, model registry, hardware, Kubernetes (`k3s`), and portfolio context.  
> **Last Updated:** 2026-12-22  
> **Security Note:** No passwords, SSH passphrases, `ntfy` topics, or API keys are stored here. All credentials live strictly in local gitignored `.env` and Kubernetes `Secret` objects (`trading/alpaca-paper-credentials`, `trading/gnc-quant-alerts`).

---

## 1. Project Goal, Repository & Career Positioning

- **Repository (Local):** `C:\Users\steve\Projects\gnc-quant`
- **Repository (GitHub):** `https://github.com/SteveKiran7071/gnc-quant` (branch: `main`, latest verified commit: `3d628f8`)
- **CI Status:** GitHub Actions (`.github/workflows/ci.yml`) — **solid green** (`ruff check`, `ruff format --check`, and **61/61 `pytest` tests**, including strict zero-leakage, ONNX CPU/GPU parity, and live-money compliance safeguard tests).
- **Target Roles:** **Aerospace / Robotics / Control Systems (GNC) + ML / MLOps crossover** (Guidance, Navigation & Control, Autonomous Systems, Time-Series ML, Edge MLOps).
- **Signature Framing (Closed-Loop GNC Pipeline):**
  - **Navigation (State Estimation & Multi-Sensor Fusion):** Strictly causal 3-state Singer-damped constant-acceleration Kalman Filter in log-price space (Joseph-form covariance, irregular-$\Delta t$ handling, Akhlaghi adaptive $R_t$; real-market NIS `0.98` on `SPY`, `1.05` on `BTC/USD`) + 30-feature backward-only `merge_asof` cross-asset & macro fusion (`SPY`, `QQQ`, `NVDA`, `TLT`, `GLD`, `UUP`, `BTC/USD`, `ETH/USD`) + free Alpaca News Sentiment tilt (`±0.10` bounded).
  - **Guidance & Closed-Loop MLOps:** Universal pooled **PyTorch Conv1D+LSTM → ONNX** + native **LightGBM** (zero `scikit-learn`) gated by an automated **Champion vs. Challenger OOS Lockbox Promotion Gate**, blended live via a **bounded online Hedge meta-controller** (KL bisection projection onto `[0.10, 0.75]`) persisted across pod restarts.
  - **Control & Safety Envelope:** Low-pass EWMA command filter (`--ema-alpha 0.12`), hysteresis deadband (`--deadband 0.035`), Schmitt-trigger entry/exit hysteresis (`0.18`/`0.10` equities, `0.26`/`0.14` crypto), 55-minute minimum hold cooldown with cooldown-aware slot reservation, pairwise correlation diversification guard (`0.78` cluster / `0.90` near-duplicate cap), volatility-regime cash cushion, Kalman volatility-adaptive OTO stop-losses (`2.5 × daily_vol`, `[2.0%, 6.5%]`), completed-bar gating (`--completed-bars-only`), market clock gate, in-flight working-order deduplication, two-phase execution (Phase A exits/trims before Phase B entries), and `-3%` UTC daily drawdown kill switch.
  - **Telemetry Ground Station:** Prometheus `/metrics`, `/healthz` stall watchdog (`503` after 20 min without cycle heartbeat), 16-panel auto-provisioned live Grafana dashboard (`liveNow: true`, browser timezone, PromQL pod-deduplicated), persistent JSONL trade audit ledger, and rate-limited `ntfy` mobile push alerts (`low`/silent for routine rebalances, `high` for promotions/errors, `urgent` for kill switch).
- **Safety Lock & Live Readiness:** Defaults strictly to `TRADING_MODE=paper`. Optional real-money live mode requires dual-key confirmation (`TRADING_MODE=live` + `CONFIRM_LIVE_TRADING=I_UNDERSTAND_REAL_MONEY` + `AK...` key prefix verification), plus Cash-account settled-cash GFV protection (`--cash-settlement-guard`), sub-`\$25k` Margin PDT next-day hold lock (`--pdt-guard`), and hard all-time equity floor kill switch (`--min-equity-floor`). Dry-run-first template lives in `k8s/deployment.live.example.yaml`.

---

## 2. Current Live Production State (Verified 2026-12-22)

- **Active Alpaca Paper Account:** Dedicated **`$100` Small-Account Paper Profile** (created Dec 16, 2026; credentials synced to local `.env` and `k8s` Secret `trading/alpaca-paper-credentials`).
  - Current live equity (Dec 22): **`$101.14` (`+1.14%`)**, `$11.86` cash, `6` diversified fractional Longs (`+90.0%` gross).
  - Automatically runs **Long / Flat** with **fractional notional orders** (`~$15` each) and **1× Inverse Bear-Hedge ETFs (`SH`, `PSQ`, `TBF`)** in the monitored universe so it can hedge/profit in bear markets with zero margin (FINRA `$2,000` short floor auto-disables direct shorting below `$2,000`).
- **Active Universe Screener (`AlpacaUniverseScreener`):** Scans all ~13,060 active US equities + 33 crypto every 6 hours → Top 50 liquid US equities (excluding ultra-short T-bill/cash-parking ETFs like `BIL`/`SGOV`/`SHV`, always including anchors `SPY`, `QQQ`, `NVDA`, `TLT`, `GLD`, `UUP` and inverse hedges `SH`, `PSQ`, `TBF`) + Top 8 liquid crypto filtered by live spread (`<= 0.40%`) and daily Alpaca dollar volume (`>= $1,000`, blocking zero-volume traps like `YFI/USD`, `WIF/USD`, `PEPE/USD`).
- **Active Champion Model (`v4`):**
  - Baked into `gnc-quant:latest` (`/app/models/`), with live zero-downtime hot-reload watching `/data/models/` on the shared PVC.
  - Online Hedge meta-controller state on PVC (`/data/state/ensemble_state.json`, **`1,852` live updates**): `universal_lgbm=57.4%` (score `+0.0308`), `universal_onnx=28.3%` (score `-0.0028`), `kalman_control=14.4%` (score `+0.0081`).
- **Live Kubernetes (`k3s`) Workloads on `kiran`:**
  - `trading/gnc-quant-trader` (`gnc-quant-trader-6ff5944c9c-plwz7`): `1/1 Running`, `5d 21h` uptime (`0` restarts in last `3d 2h`), `~215–255 MiB` RAM (limit `512 MiB`).
  - `trading/pvc/gnc-quant-data`: `1Gi` `local-path` `Bound` (`/data/state`, `/data/models`, `/data/raw`, `/data/registry`).
  - `trading/cronjob/gnc-quant-weekly-retrain`: Runs every Sunday `07:00 UTC` (`2:00 AM EST`) using `gnc-quant-trainer:latest` (`--target-horizon 4 --bootstrap-days 730`, with automatic 2-year PVC Parquet backfill). **First autonomous CPU run on Sunday Dec 20 completed cleanly (`1/1 Complete` in `7m 49s`)** and retained Champion `v4`.
  - `monitoring/grafana`: `1/1 Running`, LoadBalancer `http://192.168.2.252:3000/d/gnc-quant-telemetry/gnc-quant-telemetry-ground-station?timezone=browser`.
  - `monitoring/prometheus-server`: LoadBalancer `http://192.168.2.252:9090` (auto-scraping pod annotations on `:8000/metrics`).

---

## 3. Verified Model Registry & Benchmark Results

### A. Champion vs. Challenger MLOps Progression (`artifacts/registry/registry.json`)
| Version | Features & Data Feed | Horizon | Symbols / Windows | ONNX Val IC | LGBM Val IC | OOS Sharpe | OOS Max DD | Gate Decision |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v1` | 27-feat IEX | `1h` | 83 / 324,803 | `+0.0144` | `+0.0426` | `-0.404` | `-4.27%` | **REJECTED** *(below floor)* |
| `v2` | 27-feat IEX | `1h` | 83 / 324,803 | `+0.0144` | `+0.0426` | `-0.213` | `-5.07%` | **PROMOTED** *(bootstrap)* |
| `v3` | 30-feat Free Hybrid SIP + `TLT`/`GLD`/`UUP` | `1h` | 96 / 394,292 | `+0.0242` | `+0.0903` | `+0.388` | `-2.91%` | **PROMOTED (`+0.851` vs `v2`)** |
| **`v4`** | **30-feat Free Hybrid SIP + `TLT`/`GLD`/`UUP`** | **`4h`** | **101 / 411,442** | **`+0.0417`** *(52.4% dir acc)* | **`+0.0765`** | **`+0.772`** *(ONNX `+1.533`, Calmar `+1.167`)* | **`-3.86%`** | **PROMOTED (`+0.442` vs `v3`)** |

### B. Key Offline Research Findings (Tracked in `README.md` & `docs/images/`)
- **6-Year 4-Way Walk-Forward Benchmark (`NVDA`, `12,192` hourly bars, 5 purged folds):** `LightGBM` (`Sharpe 1.06`, `Calmar 0.86`, `Max DD -4.51%`) beat `Buy & Hold` (`Sharpe 1.00`, `Max DD -12.08%`) with ~3× smaller drawdown; `Kalman Control` cut drawdown nearly 4× (`-3.28%`); `PyTorch→ONNX` ran CPU inference at `0.016 ms/bar` (`6.99e-4` parity diff).
- **`15Min` vs. `1Hour` Control-Theory Oversampling Ablation (`docs/images/timeframe_15m_vs_1h.png`):** Unfiltered `15Min` doubled turnover (`40.2×`) and burned `3.64%` cost drag on `BTC/USD`; heavy low-pass damping (`alpha=0.05`, `deadband=0.04`) cut cost drag `0.78% → 0.30%` and Max DD `-3.32% → -2.39%`.

---

## 4. Hardware & Infrastructure Inventory

### A. Development & GPU Training Workstation (Windows Laptop)
- **Model:** HP Victus (`15-fa0xxx`) · Intel Core `i5-12500H` (12C/16T) · 16 GB RAM
- **GPU:** **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB VRAM, Ampere `sm_86`, CUDA 12.8 via `torch+cu128` in Windows `.venv`; trains 411k windows in `~57s` using `84 MiB` peak VRAM).
- **Toolchain:** `uv 0.11.26`, Python `3.12.13`, `git`, **Docker Desktop `29.10.1`** (start Docker Desktop before `docker build`).
- **Platform-Aware `pyproject.toml`:** Installs `torch+cu128` on Windows, `torch+cpu` on Linux CI & `Dockerfile.trainer`, and excludes PyTorch/dev entirely in slim runtime `docker/Dockerfile` (`uv sync --frozen --no-default-groups`, 37 slim packages).

### B. Production Server & Kubernetes Cluster (`kiran`)
- **Access:** Always connect remotely via **`ssh -p 7071 kookie@7071.duckdns.org`** (Windows `ssh-agent` has `id_ed25519` unlocked; `~/.ssh/config`'s `Host kiran` has an outdated WAN IP—prefer `7071.duckdns.org:7071`). `sudo` requires interactive password (user runs `sudo k3s ctr images import` in PowerShell; `kubectl` needs no `sudo`).
- **Hardware:** **Lenovo ThinkCentre M700 SFF (`10GT002DUS`)** · Ubuntu 24.04.5 LTS (`Linux 6.8`) · Intel Core `i3-6100` (2C/4T @ 3.7 GHz) · 7.7 GiB DDR4 (`~5.2 GiB` free) · 3.6 TB WD Red · 210W PSU (SFF low-profile slot).
  - **Installed GPU Note:** Contains an `NVIDIA GF108 [GeForce GT 730]` (`[10de:0f02]`, Fermi `sm_21`, running `nouveau`)—**incompatible with modern CUDA/PyTorch 2.x**. Leave untouched for display; `kiran`'s CPU handles live inference (`~1–2m` CPU idle) and Sunday weekly retraining (`~8 min`). If ever upgrading `kiran` for on-box CUDA later, a single-slot low-profile Turing/Ampere card (`<=75W`, e.g. `NVIDIA T400/T600/T1000` or 1-slot `RTX 3050 6GB LP`) fits the M700 SFF + 210W PSU.
- **Kubernetes (`k3s v1.37.3+k3s1`):** Namespaces `trading`, `monitoring`, `nextcloud`, `cert-manager`. Manifests staged in `~/k8s/trading/` on `kiran`.

---

## 5. Actual Repository Layout

```text
gnc-quant/
├── PROJECT_CONTEXT.md              # This handoff document
├── README.md                       # Showcase README (CI badge, Mermaid diagram, charts, verified tables)
├── pyproject.toml / uv.lock        # Platform-aware uv dependencies, ruff, pytest
├── .env.example / .gitignore       # Anchored /data/ and /artifacts/ (src/gnc_quant/data/ tracked!)
├── .github/workflows/ci.yml        # Automated ruff lint/format + 53 pytest tests on ubuntu-latest
├── docs/images/                    # 6 curated dark-theme diagnostic & benchmark PNGs (tracked)
├── docker/
│   ├── Dockerfile                  # Slim CPU-only live pod (gnc-quant:latest, zero PyTorch/CUDA)
│   └── Dockerfile.trainer          # Weekly CPU retraining pod (gnc-quant-trainer:latest, auto-CUDA ready)
├── k8s/
│   ├── namespace.yaml              # trading namespace
│   ├── pvc.yaml                    # 1Gi local-path PVC (gnc-quant-data -> /data)
│   ├── deployment.yaml             # Hardened live paper-trading pod (Recreate strategy, /healthz watchdog)
│   ├── retrain-cronjob.yaml        # Sunday 07:00 UTC autonomous Champion vs. Challenger CronJob
│   ├── grafana.yaml                # 16-panel live Grafana Ground Station (monitoring namespace)
│   └── secret.example.yaml         # Template for alpaca-paper-credentials & gnc-quant-alerts (ntfy)
├── src/gnc_quant/
│   ├── __main__.py                 # Runtime CLI entrypoint, 30s socket timeout, hot-reload hook
│   ├── config.py                   # Typed Pydantic settings (hard-locked trading_mode="paper")
│   ├── data/                       # Hybrid SIP/IEX fetcher, full-universe & crypto spread screener, Alpaca News sentiment, Parquet store, synthetic generator
│   ├── estimation/                 # Causal 3-state adaptive Kalman filter, 30-feature cross-asset/macro fusion, plots
│   ├── models/                     # BuyHold, KalmanControl, native LightGBM, PyTorch->ONNX, universal trainers, online Hedge AdaptiveEnsemblePredictor
│   ├── control/                    # ClosedLoopRiskController & correlation/hysteresis/cooldown-aware CrossSectionalPortfolioAllocator
│   ├── backtest/                   # Purged walk-forward engine, metrics, 4-way benchmark CLI & plots
│   ├── mlops/                      # ModelRegistry, OOS lockbox promotion gate, retrain CLI
│   ├── execution/                  # AlpacaPaperBroker, SimulatedPaperBroker, adaptive stops, fractional fallback, two-phase PaperTradingLoop
│   └── telemetry/                  # Prometheus metrics, /healthz watchdog HTTP server, rate-limited ntfy alerts, JSONL TradeAuditLogger
└── tests/                          # 53 automated tests across 10 test modules
```

---

## 6. Completed Roadmap & Suggested Next Directions

- **Steps 1–7:** **100% Complete** (env, Hybrid SIP + macro/news data, Kalman + 30-feature fusion, 4-way benchmarks, RTX 3050 → ONNX parity, Champion `v4` MLOps promotion gate, live `k3s` + Grafana + `ntfy` deployment, anti-chatter & small-account `$100` hardening, GitHub push with green CI, and 4-part LinkedIn portfolio series drafted).
- **Ideas for Future Sessions:**
  1. **Multi-Week `$100` Live Paper Audit:** Analyze `/data/state/trade_audit.jsonl` and Alpaca equity history after 4–8 weeks of live `$100` trading (evaluating `SH`/`PSQ`/`TBF` bear hedges, Champion `v4+` Sunday promotions, and net return vs. `SPY`/`QQQ`/`BTC/USD`).
  2. **README Update for `v4`:** Add the `v4` (`4-hour` horizon, `+0.772` OOS Sharpe / ONNX `+1.533` Sharpe) row and `53` tests count to `README.md` if desired.
  3. **Grafana Alert Rules:** Optionally wire Grafana-side pod-down alerting to `ntfy` (so even a full container outage triggers a phone alert).
  4. **LinkedIn Series Posting:** Publish Parts 1–4 (with a live Grafana screenshot for Part 4) and feature the repo on LinkedIn.

---

## 7. Unrelated Ongoing Server Note (Outside This Repo)
- Whenever the **Google Photos Takeout** export (`Add to Drive`, 50 GB `.zip`) completes on Google Drive, `rclone` and `exiftool` are already installed on `kiran` to import it into Nextcloud's Kubernetes PV (`nextcloud` namespace).
