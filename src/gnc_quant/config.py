"""Typed application settings and closed-loop risk envelope configuration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class RiskEnvelopeConfig(BaseModel):
    """Hard closed-loop safety constraints for position sizing and drawdown protection."""

    max_position_weight: float = Field(default=0.25, gt=0.0, le=1.0)
    target_annual_vol: float = Field(default=0.15, gt=0.0, le=2.0)
    max_daily_drawdown: float = Field(default=0.03, gt=0.0, le=0.5)
    max_turnover_per_step: float = Field(default=0.20, gt=0.0, le=2.0)
    stop_loss_pct: float = Field(default=0.04, gt=0.0, le=0.5)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    alpaca_api_key: SecretStr = Field(default=SecretStr(""))
    alpaca_secret_key: SecretStr = Field(default=SecretStr(""))

    # Hard safety interlock: strictly paper trading only.
    trading_mode: Literal["paper"] = "paper"

    # Default multi-asset research universe
    equity_symbols: tuple[str, ...] = ("SPY", "QQQ", "NVDA")
    crypto_symbols: tuple[str, ...] = ("BTC/USD", "ETH/USD")

    # Closed-loop risk parameters
    max_position_weight: float = Field(default=0.25, gt=0.0, le=1.0)
    target_annual_vol: float = Field(default=0.15, gt=0.0, le=2.0)
    max_daily_drawdown: float = Field(default=0.03, gt=0.0, le=0.5)

    # Telemetry ground station endpoint & optional ntfy mobile alerts
    metrics_host: str = "0.0.0.0"
    metrics_port: int = Field(default=8000, ge=1024, le=65535)
    ntfy_topic: SecretStr = Field(default=SecretStr(""))
    ntfy_server_url: str = "https://ntfy.sh"
    ntfy_rebalance_priority: Literal["min", "low", "default", "high", "urgent"] = "low"

    def risk_envelope(self) -> RiskEnvelopeConfig:
        """Build a RiskEnvelopeConfig from active runtime settings."""
        return RiskEnvelopeConfig(
            max_position_weight=self.max_position_weight,
            target_annual_vol=self.target_annual_vol,
            max_daily_drawdown=self.max_daily_drawdown,
        )
