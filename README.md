# GNC-Quant: Closed-Loop ML Trading System

> **Disclaimer:** This is an educational and **paper-trading research project** designed to explore state estimation, time-series machine learning, closed-loop risk control, and end-to-end MLOps. It is **not financial advice** and is strictly locked to paper trading by default.

## Architecture (Guidance, Navigation & Control Loop)

```mermaid
flowchart LR
    A["Market Data Stream<br/>(Alpaca Stocks/ETFs + Crypto)"] --> B["Navigation<br/>(Kalman Filter State Estimator)"]
    B --> C["Guidance<br/>(Buy&Hold / Kalman Control / LightGBM / PyTorch->ONNX)"]
    C --> D["Control & Safety Envelope<br/>(Vol Targeting, Turnover Damping, Kill Switch)"]
    D --> E["Actuation<br/>(Alpaca Paper API + Bracket Orders)"]
    E --> F["Telemetry Ground Station<br/>(Prometheus /metrics + Grafana on k3s)"]
    E -.->|Closed-Loop State Feedback| D
```

## 4-Way Head-to-Head Benchmark

All strategies run through the same strict walk-forward backtester, transaction cost/slippage model, and closed-loop risk controller:

1. **Buy & Hold** — Passive market baseline.
2. **Classical Kalman Filter + Proportional Control** — Pure state-estimation & control-theory baseline (no ML).
3. **LightGBM** — Tabular gradient-boosted trees on Kalman state estimates & rolling market features.
4. **PyTorch Sequence Model (LSTM / TCN → ONNX)** — Trained on local RTX 3050 CUDA GPU, exported to ONNX for millisecond CPU inference in Kubernetes (`k3s`).

## Quickstart

```powershell
# Install Python 3.12 + dependencies (includes CUDA PyTorch on Windows)
uv sync

# Run linting & tests
uv run ruff check .
uv run pytest
```
