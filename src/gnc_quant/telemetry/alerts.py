"""Zero-dependency ntfy mobile push notification client for GNC-Quant alerts."""

from __future__ import annotations

import logging
import time
import urllib.error
import urllib.request
from typing import Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

NtfyPriority = Literal["min", "low", "default", "high", "urgent"]


class NtfyConfig(BaseModel):
    """Configuration for rate-limited ntfy push alerts."""

    topic: str = Field(
        default="",
        description="Secret ntfy topic name (empty disables notifications safely).",
    )
    server_url: str = Field(
        default="https://ntfy.sh",
        description="Base ntfy server URL (public ntfy.sh or self-hosted).",
    )
    timeout_seconds: float = Field(default=5.0, gt=0.1, le=30.0)
    min_interval_seconds: float = Field(
        default=60.0,
        ge=0.0,
        description="Minimum seconds between duplicate notifications with the same dedup_key.",
    )
    rebalance_priority: NtfyPriority = Field(
        default="low",
        description="ntfy priority for routine buy/sell rebalances ('low' = silent).",
    )


class NtfyNotifier:
    """Best-effort, rate-limited mobile push notifier via HTTP POST to ntfy."""

    def __init__(self, config: NtfyConfig | None = None) -> None:
        self.config = config or NtfyConfig()
        self._last_sent: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.config.topic.strip())

    def send(
        self,
        title: str,
        message: str,
        priority: NtfyPriority = "default",
        tags: tuple[str, ...] = (),
        dedup_key: str | None = None,
        min_interval_seconds: float | None = None,
    ) -> bool:
        """Send one push notification; returns True on HTTP 2xx, False if skipped/failed."""
        if not self.enabled:
            return False

        now = time.monotonic()
        cooldown = (
            self.config.min_interval_seconds
            if min_interval_seconds is None
            else max(0.0, float(min_interval_seconds))
        )
        if dedup_key is not None and cooldown > 0.0:
            prev = self._last_sent.get(dedup_key)
            if prev is not None and (now - prev) < cooldown:
                return False

        base = self.config.server_url.rstrip("/")
        topic = self.config.topic.strip().lstrip("/")
        url = f"{base}/{topic}"
        headers = {
            "Title": title,
            "Priority": priority,
            "Content-Type": "text/plain; charset=utf-8",
        }
        if tags:
            headers["Tags"] = ",".join(tags)

        req = urllib.request.Request(
            url=url,
            data=message.encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                ok = 200 <= int(getattr(resp, "status", 200)) < 300
            if ok and dedup_key is not None:
                self._last_sent[dedup_key] = now
            return ok
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("ntfy push alert failed (%s); continuing trading loop.", exc)
            return False

    def notify_startup(self, mode: str, monitored: int, model_version: int) -> bool:
        return self.send(
            title="GNC-Quant Pod Online",
            message=(
                f"Mode: {mode} | Monitored: {monitored} symbols | Champion v{model_version}\n"
                "Paper-trading safety interlock active."
            ),
            priority="low",
            tags=("rocket", "chart_with_upwards_trend"),
            dedup_key="startup",
            min_interval_seconds=300.0,
        )

    def notify_kill_switch(self, equity: float, drawdown_pct: float) -> bool:
        return self.send(
            title="GNC-Quant KILL SWITCH TRIPPED",
            message=(
                f"Daily drawdown limit breached ({drawdown_pct:+.2f}%).\n"
                f"Current paper equity: ${equity:,.2f}. All positions commanded flat."
            ),
            priority="urgent",
            tags=("rotating_light", "warning"),
            dedup_key="kill_switch",
            min_interval_seconds=1800.0,
        )

    def notify_rebalance(
        self,
        order_summaries: list[str],
        equity: float,
        gross_exposure: float,
        market_vol_z: float,
    ) -> bool:
        if not order_summaries:
            return False
        lines = "\n".join(f"- {line}" for line in order_summaries[:10])
        if len(order_summaries) > 10:
            lines += f"\n... (+{len(order_summaries) - 10} more)"
        return self.send(
            title=f"GNC-Quant Rebalance ({len(order_summaries)} orders)",
            message=(
                f"Equity: ${equity:,.2f} | Gross: {gross_exposure * 100:.1f}% | "
                f"VolZ: {market_vol_z:+.2f}\n{lines}"
            ),
            priority=self.config.rebalance_priority,
            tags=("money_with_wings",),
            dedup_key="rebalance",
            min_interval_seconds=120.0,
        )

    def notify_promotion(
        self,
        promoted: bool,
        version: int,
        oos_sharpe: float,
        oos_max_dd: float,
        reason: str,
    ) -> bool:
        status = f"PROMOTED Champion v{version}" if promoted else "Challenger Rejected"
        return self.send(
            title=f"GNC-Quant Weekly Retrain: {status}",
            message=(
                f"OOS Lockbox Sharpe: {oos_sharpe:+.3f} | Max DD: {oos_max_dd * 100:+.2f}%\n"
                f"Gate decision: {reason}"
            ),
            priority="high" if promoted else "low",
            tags=("trophy",) if promoted else ("shield",),
            dedup_key="retrain_promotion",
            min_interval_seconds=60.0,
        )

    def notify_error(self, context: str, detail: str) -> bool:
        return self.send(
            title="GNC-Quant Runtime Warning",
            message=f"{context}: {detail}",
            priority="high",
            tags=("warning",),
            dedup_key=f"err:{context}",
            min_interval_seconds=1800.0,
        )
