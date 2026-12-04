# Project Context: GNC-Quant (Closed-Loop ML Trading System)

> **Purpose of this file:** Resume this project in a fresh Antigravity workspace/conversation with full architectural, hardware, Kubernetes, and portfolio context.  
> **Security note:** No passwords, SSH passphrases, or API keys are stored here. Keep all credentials in `.env` (gitignored) and Kubernetes `Secret` manifests.

---

## 1. Project Goal & Career Positioning

- **Primary Goal:** Build, benchmark, containerize, and deploy a live **paper-trading ML system** for **US Stocks/ETFs and 24/7 Crypto**, designed to showcase engineering rigor on **GitHub** and **LinkedIn**.
- **Target Roles:** **Aerospace / Robotics / Control Systems + ML crossover** (Guidance, Navigation & Control, Autonomous Systems, Time-Series ML, MLOps/Edge Deployment).
- **Signature Framing (GNC Control Loop):**
  - **Navigation (State Estimation):** Kalman Filter denoising raw price/volume sensor streams into latent trend, velocity, acceleration, innovation residuals, and volatility regimes.
  - **Guidance (Predictive Modeling):** Pluggable strategy engine comparing classical control vs. tabular ML vs. deep learning.
  - **Control & Safety Envelope:** Closed-loop position sizing (volatility targeting), turnover/rate-of-change damping, hard position caps, daily drawdown kill switch, and broker-side stop-losses/bracket orders.
  - **Telemetry Ground Station:** Real-time Prometheus metrics + Grafana dashboards exported from a self-hosted Kubernetes (`k3s`) cluster.
- **Portfolio Differentiators:**
  - Honest scientific rigor (strict **walk-forward validation**, zero look-ahead bias, realistic fees & slippage, automated leakage unit tests in GitHub Actions).
  - Real end-to-end MLOps: train on local CUDA GPU → export deterministic **ONNX** artifact → containerize with Docker → deploy to self-hosted **k3s Kubernetes** → stream live telemetry to **Prometheus/Grafana**.
  - Clear disclaimer in `README.md`: educational & paper-trading research project, not financial advice.

---

## 2. The 4-Way Head-to-Head Benchmark

All four strategies must run through the **exact same walk-forward backtester, transaction cost/slippage model, and closed-loop risk controller** on identical US Stock/ETF + Crypto datasets (fetched via **Alpaca Market Data API**):

1. **Buy & Hold** — Passive market benchmark.
2. **Classical Kalman Filter + Proportional Control** — Pure state-estimation & control-theory baseline (no ML).
3. **LightGBM (Tabular ML)** — Gradient-boosted trees trained on Kalman state estimates & rolling market features, with feature-importance analysis.
4. **PyTorch Sequence Model (LSTM / Temporal CNN → ONNX)** — Deep sequence model trained on local **RTX 3050 CUDA GPU**, exported to **ONNX** for fast millisecond CPU inference on the server.

**Key Evaluation Metrics:** Annualized Return, Sharpe Ratio, Sortino Ratio, Max Drawdown, Calmar Ratio, Profit Factor, Turnover, Win Rate, and Out-of-Sample Walk-Forward Consistency.

---

## 3. Broker & Market Scope

- **API:** **Alpaca Paper Trading API** (free tier; single unified API supporting both **US Stocks/ETFs** and **24/7 Crypto**).
- **Execution Mode:** Strictly **Paper Trading** with hard safety interlocks (max position %, max daily drawdown kill switch, rate limiter, broker-side stop-loss orders).

---

## 4. Hardware & Infrastructure Inventory

### A. Development & Training Workstation (This Windows PC)
- **Model:** HP Victus Gaming Laptop (`15-fa0xxx`)
- **CPU:** 12th Gen Intel Core i5-12500H (12 cores / 16 threads)
- **GPU:** **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB VRAM, CUDA-capable, driver `621.47`)
- **RAM:** 16 GB (`15.68 GiB`)
- **Storage:** `C:` ~272 GB free · `G:` ~258 GB free
- **Installed Tools:** **Docker `29.9.2`** installed. **Python (`uv`)** is not yet installed on `PATH` and should be installed as Step 1.

### B. Production Server & Kubernetes Cluster (`kiran`)
- **Access:** LAN `192.168.2.252` (user: `kookie`, SSH key auth) · Public DDNS: `7071.duckdns.org` (router forwards external TCP `7071 → 22`, `80 → 80`, `443 → 443`)
- **Hardware:** Ubuntu 24.04.5 LTS · 4 CPUs · 7.7 GiB RAM (**~5.3 GiB free**) · 3.6 TB WD Red `/` (~3.3 TB free) · 465 GB `/backups`
- **Network Note:** `kiran` is currently on Wi-Fi (`wlxe0ad47324800`); suitable for hourly/daily/swing paper-trading loops.
- **Kubernetes (`k3s`):**
  - Version: **`k3s v1.37.3+k3s1`** (control-plane node `kiran`, pinned to `192.168.2.252`, ready for future LAN worker nodes via `6443/tcp`, `10250/tcp`, `8472/udp`)
  - Tools: `kubectl` and `helm v3.22.1` configured for `kookie`
  - Storage: `local-path` StorageClass on the 3.6 TB drive
  - Ingress & TLS: Traefik + `cert-manager` (`ClusterIssuer: letsencrypt-prod`)
  - Existing namespaces on `kiran`:
    - `nextcloud` — Nextcloud 35 + Cron + MariaDB + Redis (`https://7071.duckdns.org`)
    - `monitoring` — Prometheus (`prometheus-server`, `node-exporter` DaemonSet, `kube-state-metrics`) accessible LAN-only at `http://192.168.2.252:9090`
    - `cert-manager` — Automated Let's Encrypt certificates
  - Server manifests stored in `~/k8s/` on `kiran`.
- **Deployment Target & Constraints on `kiran`:**
  - Deploy this project into a dedicated Kubernetes namespace: **`trading`**.
  - Keep runtime pod lightweight (**~100–500 MB RAM**, CPU-only `onnxruntime` + `lightgbm`, no heavy CUDA dependencies in the runtime Docker image).
  - Expose Prometheus `/metrics` endpoint with Kubernetes pod scrape annotations (`prometheus.io/scrape: "true"`, `prometheus.io/port: "8000"`, `prometheus.io/path: "/metrics"`) so existing Prometheus auto-discovers it.
  - Optionally deploy **Grafana** into `monitoring` (LAN-only) for live telemetry dashboards & LinkedIn visuals.

---

## 5. Planned Repository Structure

```text
gnc-quant/
├── PROJECT_CONTEXT.md          # This handoff document
├── README.md                   # Architecture diagram, benchmark results, telemetry screenshots
├── pyproject.toml              # uv / Python dependencies, ruff, pytest config
├── .env.example                # ALPACA_API_KEY, ALPACA_SECRET_KEY, MODE=paper
├── .gitignore
├── .github/workflows/ci.yml    # Lint (ruff) + unit tests + look-ahead leakage tests
├── src/gnc_quant/
│   ├── config.py               # Typed settings & strategy configs
│   ├── data/                   # Alpaca historical & live bar ingestion (Parquet/SQLite)
│   ├── estimation/             # Kalman Filter state estimator (trend, velocity, volatility)
│   ├── models/                 # BaseStrategy + BuyHold, KalmanControl, LightGBM, PyTorch/ONNX
│   ├── control/                # Closed-loop position sizer, turnover damper, kill switch
│   ├── backtest/               # Walk-forward engine, fees/slippage, metrics & plots
│   ├── execution/              # Alpaca Paper Trading loop & bracket order manager
│   └── telemetry/              # Prometheus metrics exporter (/metrics)
├── tests/                      # Unit tests, Kalman tests, strict look-ahead leakage tests
├── docker/
│   └── Dockerfile              # Slim CPU-only inference & trading runtime image
└── k8s/
    ├── namespace.yaml          # trading namespace
    ├── deployment.yaml         # Paper-trading bot + Prometheus scrape annotations
    └── secret.example.yaml     # Template for Alpaca paper API credentials
```

---

## 6. Suggested Step-by-Step Roadmap for Next Session

1. **Local Environment & Repo Init:** Install `uv` (Python 3.12), initialize git & project structure, verify PyTorch CUDA on the RTX 3050.
2. **Data Pipeline + Kalman State Estimator:** Fetch clean historical US Stock/ETF (e.g., `SPY`, `QQQ`, `NVDA`) & Crypto (e.g., `BTC/USD`, `ETH/USD`) bars via Alpaca; implement & test the Kalman Filter state estimator with visualization plots.
3. **Walk-Forward Backtester & 4-Way Benchmark:** Implement realistic fees/slippage, closed-loop risk controller, and run all 4 models head-to-head; generate comparison tables & equity/drawdown charts for the README.
4. **ONNX Export & Parity Test:** Export trained PyTorch model to `.onnx` and add an automated test verifying identical CPU vs. GPU inference outputs.
5. **Paper-Trading Execution + Prometheus Telemetry:** Wire Alpaca Paper API + safety interlocks + `/metrics` endpoint.
6. **Containerize & Deploy to `kiran` (`k3s`):** Build slim Docker image, deploy to `trading` namespace on `kiran`, verify Prometheus scraping, optionally deploy Grafana in `monitoring`.
7. **GitHub & LinkedIn Polish:** Push to GitHub with CI badge, Mermaid architecture diagram, benchmark plots, live dashboard screenshots, and draft a concise LinkedIn showcase post.

---

## 7. Unrelated Ongoing Server Note (Outside This Repo)
- Whenever the **Google Photos Takeout** export (`Add to Drive`, 50 GB `.zip`) completes on Google Drive, `rclone` and `exiftool` are already installed on `kiran` to import it into Nextcloud's Kubernetes PV (`nextcloud` namespace).
