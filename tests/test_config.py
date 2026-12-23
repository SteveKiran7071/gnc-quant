"""Baseline tests for configuration and dual-key paper/live safety interlocks."""

import pytest
from pydantic import SecretStr, ValidationError

from gnc_quant import __version__
from gnc_quant.config import LIVE_TRADING_CONFIRMATION_PHRASE, Settings


def test_version_defined() -> None:
    assert __version__ == "0.1.0"


def test_default_settings_enforce_paper_mode() -> None:
    settings = Settings(_env_file=None)
    assert settings.trading_mode == "paper"
    assert settings.confirm_live_trading == ""
    assert settings.account_type == "auto"
    assert settings.min_equity_floor_usd == 0.0
    envelope = settings.risk_envelope()
    assert 0.0 < envelope.max_position_weight <= 1.0
    assert 0.0 < envelope.max_daily_drawdown <= 0.5


def test_live_trading_mode_rejected_without_confirmation() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, trading_mode="live")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, trading_mode="live", confirm_live_trading="wrong_phrase")


def test_api_key_prefix_mismatch_rejected() -> None:
    # Paper key (PK...) must never be allowed in live mode
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            trading_mode="live",
            confirm_live_trading=LIVE_TRADING_CONFIRMATION_PHRASE,
            alpaca_api_key=SecretStr("PK_TEST_PAPER_KEY"),
        )
    # Live key (AK...) must never be allowed in paper mode
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            trading_mode="paper",
            alpaca_api_key=SecretStr("AK_TEST_LIVE_KEY"),
        )


def test_live_trading_mode_succeeds_with_exact_dual_key_interlock() -> None:
    settings = Settings(
        _env_file=None,
        trading_mode="live",
        confirm_live_trading=LIVE_TRADING_CONFIRMATION_PHRASE,
        alpaca_api_key=SecretStr("AK_TEST_LIVE_KEY"),
        alpaca_secret_key=SecretStr("live_secret"),
        account_type="cash",
        min_equity_floor_usd=85.0,
    )
    assert settings.trading_mode == "live"
    assert settings.account_type == "cash"
    assert settings.min_equity_floor_usd == 85.0
