"""Prometheus telemetry registry for the GNC-Quant ground station."""

from __future__ import annotations

import time

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class TelemetryMetrics:
    """Typed wrapper around GNC-Quant Prometheus metrics.

    Each instance owns a dedicated ``CollectorRegistry`` by default so unit tests
    and multiple runners never collide on global metric names.
    """

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        # Account & safety envelope gauges
        self.account_equity_usd = Gauge(
            "gnc_quant_account_equity_usd",
            "Current paper-trading account equity in USD.",
            registry=self.registry,
        )
        self.account_cash_usd = Gauge(
            "gnc_quant_account_cash_usd",
            "Available paper-trading cash in USD.",
            registry=self.registry,
        )
        self.daily_drawdown_ratio = Gauge(
            "gnc_quant_daily_drawdown_ratio",
            "Current intraday peak-to-trough drawdown fraction [0, 1].",
            ["symbol"],
            registry=self.registry,
        )
        self.kill_switch_active = Gauge(
            "gnc_quant_kill_switch_active",
            "1 if the daily drawdown kill switch is currently latched, else 0.",
            ["symbol"],
            registry=self.registry,
        )

        # Navigation (Kalman Filter) state telemetry
        self.market_price_usd = Gauge(
            "gnc_quant_market_price_usd",
            "Latest measured market close price in USD.",
            ["symbol"],
            registry=self.registry,
        )
        self.kalman_price_est_usd = Gauge(
            "gnc_quant_kalman_price_est_usd",
            "Kalman Filter posterior denoised price estimate in USD.",
            ["symbol"],
            registry=self.registry,
        )
        self.kalman_velocity_bps = Gauge(
            "gnc_quant_kalman_velocity_bps",
            "Kalman Filter latent velocity estimate in basis points per bar.",
            ["symbol"],
            registry=self.registry,
        )
        self.kalman_trend_snr = Gauge(
            "gnc_quant_kalman_trend_snr",
            "Kalman velocity signal-to-noise ratio (velocity / std_velocity).",
            ["symbol"],
            registry=self.registry,
        )
        self.kalman_nis = Gauge(
            "gnc_quant_kalman_nis",
            "Normalized Innovation Squared (NIS) filter consistency metric.",
            ["symbol"],
            registry=self.registry,
        )
        self.kalman_annual_vol = Gauge(
            "gnc_quant_kalman_annual_vol",
            "Adaptive annualized Kalman innovation volatility.",
            ["symbol"],
            registry=self.registry,
        )

        # Guidance & Control gauges
        self.strategy_signal = Gauge(
            "gnc_quant_strategy_signal",
            "Raw bounded guidance conviction signal in [-1, 1].",
            ["symbol", "strategy"],
            registry=self.registry,
        )
        self.position_weight = Gauge(
            "gnc_quant_position_weight",
            "Actual current portfolio weight for symbol.",
            ["symbol"],
            registry=self.registry,
        )
        self.target_weight = Gauge(
            "gnc_quant_target_weight",
            "Closed-loop controller commanded target weight for symbol.",
            ["symbol"],
            registry=self.registry,
        )

        # Actuation & runtime health counters/histograms
        self.orders_submitted_total = Counter(
            "gnc_quant_orders_submitted_total",
            "Total paper orders attempted or submitted.",
            ["symbol", "side", "order_class", "status"],
            registry=self.registry,
        )
        self.loop_cycles_total = Counter(
            "gnc_quant_loop_cycles_total",
            "Total GNC trading loop cycles completed.",
            ["status"],
            registry=self.registry,
        )
        self.inference_latency_ms = Histogram(
            "gnc_quant_inference_latency_ms",
            "Strategy signal inference latency in milliseconds.",
            ["strategy"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0),
            registry=self.registry,
        )
        self.last_heartbeat_timestamp = Gauge(
            "gnc_quant_last_heartbeat_timestamp_seconds",
            "Unix timestamp of the most recent completed GNC loop heartbeat.",
            registry=self.registry,
        )
        self.portfolio_long_exposure = Gauge(
            "gnc_quant_portfolio_long_exposure",
            "Total portfolio long weight exposure.",
            registry=self.registry,
        )
        self.portfolio_short_exposure = Gauge(
            "gnc_quant_portfolio_short_exposure",
            "Total portfolio short weight exposure (positive magnitude).",
            registry=self.registry,
        )
        self.portfolio_gross_exposure = Gauge(
            "gnc_quant_portfolio_gross_exposure",
            "Total portfolio gross weight exposure (long + short).",
            registry=self.registry,
        )
        self.active_positions_count = Gauge(
            "gnc_quant_active_positions_count",
            "Number of active non-flat positions (long + short).",
            ["side"],
            registry=self.registry,
        )
        self.universe_monitored_symbols = Gauge(
            "gnc_quant_universe_monitored_symbols",
            "Number of screened symbols monitored in the current cycle.",
            registry=self.registry,
        )
        self.model_version = Gauge(
            "gnc_quant_model_version",
            "Active promoted Champion model version from ModelRegistry.",
            registry=self.registry,
        )
        self.ensemble_weight = Gauge(
            "gnc_quant_ensemble_weight",
            "Live online Hedge meta-controller weight per guidance expert.",
            ["model"],
            registry=self.registry,
        )
        self.ensemble_score = Gauge(
            "gnc_quant_ensemble_score",
            "Live EWMA realized directional utility score per guidance expert.",
            ["model"],
            registry=self.registry,
        )

    def record_account(self, equity: float, cash: float) -> None:
        self.account_equity_usd.set(equity)
        self.account_cash_usd.set(cash)

    def record_navigation(
        self,
        symbol: str,
        price: float,
        kf_price: float,
        kf_velocity: float,
        kf_trend_snr: float,
        kf_nis: float,
        kf_annual_vol: float,
    ) -> None:
        self.market_price_usd.labels(symbol=symbol).set(price)
        self.kalman_price_est_usd.labels(symbol=symbol).set(kf_price)
        self.kalman_velocity_bps.labels(symbol=symbol).set(kf_velocity * 1e4)
        self.kalman_trend_snr.labels(symbol=symbol).set(kf_trend_snr)
        self.kalman_nis.labels(symbol=symbol).set(kf_nis)
        self.kalman_annual_vol.labels(symbol=symbol).set(kf_annual_vol)

    def record_control(
        self,
        symbol: str,
        strategy: str,
        raw_signal: float,
        current_weight: float,
        target_weight: float,
        daily_drawdown: float,
        kill_switch_active: bool,
    ) -> None:
        self.strategy_signal.labels(symbol=symbol, strategy=strategy).set(raw_signal)
        self.position_weight.labels(symbol=symbol).set(current_weight)
        self.target_weight.labels(symbol=symbol).set(target_weight)
        self.daily_drawdown_ratio.labels(symbol=symbol).set(daily_drawdown)
        self.kill_switch_active.labels(symbol=symbol).set(1.0 if kill_switch_active else 0.0)

    def record_order(self, symbol: str, side: str, order_class: str, status: str) -> None:
        self.orders_submitted_total.labels(
            symbol=symbol,
            side=side,
            order_class=order_class,
            status=status,
        ).inc()

    def record_cycle(self, status: str = "ok") -> None:
        self.loop_cycles_total.labels(status=status).inc()
        self.last_heartbeat_timestamp.set(time.time())

    def record_portfolio_exposure(
        self,
        long_exposure: float,
        short_exposure: float,
        n_longs: int,
        n_shorts: int,
        monitored_symbols: int,
    ) -> None:
        self.portfolio_long_exposure.set(long_exposure)
        self.portfolio_short_exposure.set(short_exposure)
        self.portfolio_gross_exposure.set(long_exposure + short_exposure)
        self.active_positions_count.labels(side="long").set(float(n_longs))
        self.active_positions_count.labels(side="short").set(float(n_shorts))
        self.universe_monitored_symbols.set(float(monitored_symbols))

    def record_model_version(self, version: int) -> None:
        self.model_version.set(float(version))

    def record_ensemble(self, weights: dict[str, float], scores: dict[str, float]) -> None:
        for name, wt in weights.items():
            self.ensemble_weight.labels(model=name).set(float(wt))
        for name, sc in scores.items():
            self.ensemble_score.labels(model=name).set(float(sc))
