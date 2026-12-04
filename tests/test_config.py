"""Baseline tests for configuration and paper-trading safety interlocks."""

import pytest
from pydantic import ValidationError

from gnc_quant import __version__
from gnc_quant.config import Settings


def test_version_defined() -> None:
    assert __version__ == "0.1.0"


def test_default_settings_enforce_paper_mode() -> None:
    settings = Settings(_env_file=None)
    assert settings.trading_mode == "paper"
    envelope = settings.risk_envelope()
    assert 0.0 < envelope.max_position_weight <= 1.0
    assert 0.0 < envelope.max_daily_drawdown <= 0.5


def test_live_trading_mode_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, trading_mode="live")  # type: ignore[arg-type]
