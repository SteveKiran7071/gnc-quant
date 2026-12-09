"""Execution layer: Alpaca Paper Trading broker, safety interlocks, and closed-loop runner."""

from gnc_quant.execution.broker import (
    AccountSnapshot,
    AlpacaPaperBroker,
    BrokerSafetyConfig,
    OrderReceipt,
    PaperBroker,
    PositionSnapshot,
    SimulatedPaperBroker,
    SlidingWindowRateLimiter,
)
from gnc_quant.execution.loop import (
    LoopConfig,
    PaperTradingLoop,
    SignalPredictor,
    SymbolCycleResult,
)

__all__ = [
    "AccountSnapshot",
    "AlpacaPaperBroker",
    "BrokerSafetyConfig",
    "LoopConfig",
    "OrderReceipt",
    "PaperBroker",
    "PaperTradingLoop",
    "PositionSnapshot",
    "SignalPredictor",
    "SimulatedPaperBroker",
    "SlidingWindowRateLimiter",
    "SymbolCycleResult",
]
