"""Zero-cost Alpaca News Sentiment sensor for orthogonal live guidance tilting.

Uses ``alpaca-py``'s built-in ``NewsClient`` (included with free Alpaca paper accounts)
and a deterministic, recency-weighted financial lexicon to score headlines in ``[-1, +1]``
without requiring heavy transformer models inside the slim k3s runtime pod.
"""

from __future__ import annotations

import logging
import math
import re
import time
from datetime import UTC, datetime, timedelta

from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest
from pydantic import BaseModel, Field

from gnc_quant.config import Settings

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z]+")

_POSITIVE_LEXICON: frozenset[str] = frozenset(
    {
        "beat",
        "beats",
        "beating",
        "bullish",
        "surge",
        "surges",
        "surging",
        "rally",
        "rallies",
        "rallying",
        "upgrade",
        "upgraded",
        "upgrades",
        "outperform",
        "outperforms",
        "record",
        "strong",
        "stronger",
        "growth",
        "gain",
        "gains",
        "profit",
        "profits",
        "profitable",
        "soar",
        "soars",
        "soaring",
        "breakout",
        "positive",
        "optimistic",
        "raise",
        "raises",
        "raised",
        "buyback",
        "dividend",
        "approved",
        "approval",
        "partnership",
        "expansion",
        "rebound",
        "recovery",
        "momentum",
        "upside",
    }
)

_NEGATIVE_LEXICON: frozenset[str] = frozenset(
    {
        "miss",
        "misses",
        "missed",
        "bearish",
        "plunge",
        "plunges",
        "plunging",
        "crash",
        "crashes",
        "slump",
        "slumps",
        "downgrade",
        "downgraded",
        "downgrades",
        "underperform",
        "weak",
        "weaker",
        "loss",
        "losses",
        "decline",
        "declines",
        "drop",
        "drops",
        "fall",
        "falls",
        "falling",
        "selloff",
        "warning",
        "warns",
        "cut",
        "cuts",
        "cutting",
        "layoff",
        "layoffs",
        "lawsuit",
        "probe",
        "investigation",
        "fraud",
        "bankruptcy",
        "default",
        "recall",
        "risk",
        "tariff",
        "tariffs",
        "inflation",
        "recession",
        "downside",
        "halt",
        "halted",
        "hack",
        "breach",
    }
)


def score_headline_text(text: str) -> float:
    """Return a deterministic financial sentiment polarity score in ``[-1.0, +1.0]``."""
    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return 0.0
    pos = sum(1 for tok in tokens if tok in _POSITIVE_LEXICON)
    neg = sum(1 for tok in tokens if tok in _NEGATIVE_LEXICON)
    total = pos + neg
    if total == 0:
        return 0.0
    # Smoothly saturate with tanh so single-word matches don't max out at +/-1.0
    return float(math.tanh((pos - neg) / max(2.0, math.sqrt(float(total)))))


class NewsSentimentConfig(BaseModel):
    """Configuration for causal recency-weighted Alpaca news sentiment tilting."""

    lookback_hours: float = Field(default=24.0, ge=1.0, le=168.0)
    half_life_hours: float = Field(default=6.0, ge=0.5, le=72.0)
    cache_ttl_seconds: float = Field(default=900.0, ge=30.0)
    max_tilt: float = Field(
        default=0.10,
        ge=0.0,
        le=0.35,
        description="Hard bound on how much news sentiment can nudge the ML ensemble signal.",
    )
    max_articles_per_batch: int = Field(default=50, ge=5, le=50)
    symbol_batch_size: int = Field(default=25, ge=5, le=50)


class AlpacaNewsSentimentSensor:
    """Fetches and scores recent Alpaca news headlines with caching and bounded tilt."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        config: NewsSentimentConfig | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._secret_key = secret_key.strip()
        self.config = config or NewsSentimentConfig()
        self._client: NewsClient | None = None
        self._cached_scores: dict[str, float] = {}
        self._cached_at: float = 0.0

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        config: NewsSentimentConfig | None = None,
    ) -> AlpacaNewsSentimentSensor:
        return cls(
            api_key=settings.alpaca_api_key.get_secret_value(),
            secret_key=settings.alpaca_secret_key.get_secret_value(),
            config=config,
        )

    def _get_client(self) -> NewsClient:
        if self._client is None:
            if not self._api_key or not self._secret_key:
                raise RuntimeError("Alpaca API credentials are required for NewsClient.")
            self._client = NewsClient(api_key=self._api_key, secret_key=self._secret_key)
        return self._client

    @staticmethod
    def _normalize_news_symbol(symbol: str) -> str:
        """Map Alpaca crypto tickers (BTC/USD -> BTCUSD) for the News API."""
        return symbol.strip().upper().replace("/", "")

    def get_scores(
        self,
        symbols: tuple[str, ...],
        force_refresh: bool = False,
    ) -> dict[str, float]:
        """Return cached or freshly scored recency-weighted news sentiment per symbol."""
        now_mono = time.monotonic()
        if (
            not force_refresh
            and self._cached_scores
            and (now_mono - self._cached_at) < self.config.cache_ttl_seconds
        ):
            return {s: self._cached_scores.get(s, 0.0) for s in symbols}

        now_utc = datetime.now(tz=UTC)
        start_utc = now_utc - timedelta(hours=self.config.lookback_hours)
        decay_lambda = math.log(2.0) / max(self.config.half_life_hours, 0.5)

        norm_to_orig: dict[str, str] = {
            self._normalize_news_symbol(s): s.strip().upper() for s in symbols
        }
        api_syms = list(norm_to_orig.keys())

        weighted_sums: dict[str, float] = {}
        weight_totals: dict[str, float] = {}

        try:
            client = self._get_client()
        except Exception as exc:
            logger.warning("NewsClient unavailable (%s); returning neutral sentiment.", exc)
            return {s.strip().upper(): 0.0 for s in symbols}

        for i in range(0, len(api_syms), self.config.symbol_batch_size):
            batch = api_syms[i : i + self.config.symbol_batch_size]
            try:
                req = NewsRequest(
                    symbols=",".join(batch),
                    start=start_utc,
                    end=now_utc,
                    limit=self.config.max_articles_per_batch,
                    include_content=False,
                )
                news_set = client.get_news(req)
                articles = list(getattr(news_set, "data", {}).get("news", []))
                if not articles and hasattr(news_set, "news"):
                    articles = list(news_set.news)
            except Exception as exc:
                logger.warning("Alpaca news batch fetch failed (%s); skipping batch.", exc)
                continue

            for art in articles:
                headline = str(getattr(art, "headline", "") or "")
                summary = str(getattr(art, "summary", "") or "")
                polarity = score_headline_text(f"{headline} {summary}")
                if abs(polarity) < 1e-9:
                    continue

                created = getattr(art, "created_at", None)
                if isinstance(created, datetime):
                    created_utc = created if created.tzinfo else created.replace(tzinfo=UTC)
                    age_hours = max(0.0, (now_utc - created_utc).total_seconds() / 3600.0)
                else:
                    age_hours = self.config.half_life_hours
                w = math.exp(-decay_lambda * age_hours)

                art_syms = getattr(art, "symbols", []) or []
                for raw_s in art_syms:
                    orig = norm_to_orig.get(str(raw_s).strip().upper())
                    if orig is None:
                        continue
                    weighted_sums[orig] = weighted_sums.get(orig, 0.0) + (w * polarity)
                    weight_totals[orig] = weight_totals.get(orig, 0.0) + w

        scores: dict[str, float] = {}
        for orig in norm_to_orig.values():
            denom = weight_totals.get(orig, 0.0)
            scores[orig] = (
                float(max(-1.0, min(1.0, weighted_sums[orig] / denom))) if denom > 0 else 0.0
            )

        self._cached_scores = scores
        self._cached_at = now_mono
        return scores

    def apply_tilt(self, raw_signal: float, sentiment_score: float) -> float:
        """Apply bounded additive news tilt without ever overriding the [-1, +1] envelope."""
        tilt = max(-1.0, min(1.0, float(sentiment_score))) * self.config.max_tilt
        return float(max(-1.0, min(1.0, raw_signal + tilt)))
