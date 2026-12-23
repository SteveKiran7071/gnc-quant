"""Typed application settings and closed-loop risk envelope configuration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Exact phrase required alongside TRADING_MODE=live to unlock real-money execution.
LIVE_TRADING_CONFIRMATION_PHRASE = "I_UNDERSTAND_REAL_MONEY"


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

    # Dual-key safety interlock: defaults strictly to paper trading.
    # Live real-money mode requires BOTH trading_mode="live" AND exact confirm_live_trading phrase.
    trading_mode: Literal["paper", "live"] = "paper"
    confirm_live_trading: str = ""

    # Brokerage account compliance mode ("auto" detects Cash vs. Margin via Alpaca multiplier)
    account_type: Literal["auto", "cash", "margin"] = "auto"

    # Optional hard all-time equity floor in USD (0.0 disables; e.g. 85.0 on a $100 live account)
    min_equity_floor_usd: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_trading_mode_interlock(self) -> Settings:
        api_key = self.alpaca_api_key.get_secret_value().strip()
        if self.trading_mode == "live":
            if self.confirm_live_trading.strip() != LIVE_TRADING_CONFIRMATION_PHRASE:
                raise ValueError(
                    "Refusing to enable live trading without explicit confirmation. "
                    f"Set CONFIRM_LIVE_TRADING={LIVE_TRADING_CONFIRMATION_PHRASE} "
                    "alongside TRADING_MODE=live."
                )
            if api_key.startswith("PK"):
                raise ValueError(
                    "API key mismatch: refusing to run TRADING_MODE=live with an Alpaca "
                    "Paper API key (PK...)."
                )
        elif api_key.startswith("AK"):
            raise ValueError(
                "API key mismatch: refusing to run TRADING_MODE=paper with an Alpaca "
                "Live API key (AK...)."
            )
        return self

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
