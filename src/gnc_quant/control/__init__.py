"""Control & Safety Envelope: closed-loop position sizing, turnover damping, and kill switch."""

from gnc_quant.control.controller import (
    ClosedLoopRiskController,
    ControlAction,
    ControllerConfig,
)

__all__ = [
    "ClosedLoopRiskController",
    "ControlAction",
    "ControllerConfig",
]
