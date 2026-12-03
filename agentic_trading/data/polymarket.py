"""Keyless Polymarket prediction-market signal provider.

Polymarket exposes two public, keyless REST APIs that fit AgenticTrading's
strict causality model:

1. **Gamma API** (``https://gamma-api.polymarket.com/markets``):
   Market metadata — question, tags, volume, liquidity, resolution date,
   ``clobTokenIds`` (YES/NO token IDs), and creation timestamp.
2. **CLOB API** (``https://clob.polymarket.com/prices-history``):
   Historical probability time series ``[{"t": epoch, "p": prob}, ...]`` for
   any CLOB token ID.  This lets backtests replay prediction-market odds
   causally with ``t <= asof`` rather than leaking current probabilities.

Three orthogonal, deterministic signals are emitted per timestamp:

* ``directional_score`` (in ``[-1, 1]``): liquidity-weighted directional
  expectation across markets relevant to the symbol (bullish catalysts add
  ``+(2*p - 1)``, bearish catalysts add ``-(2*p - 1)``), with ``delta_24h``
  and ``delta_7d`` repricing momentum.
* ``tail_risk`` (in ``[0, 1]``): highest / liquidity-weighted probability of
  macro or crypto systemic stress events (recession, stablecoin depeg, rate
  hike shock, major regulatory ban / insolvency).
* ``catalyst_uncertainty`` (in ``[0, 1]``): binary Shannon entropy
  ``H(p)`` weighted toward markets resolving within 72 hours.  High values
  warn the pipeline of imminent binary event volatility.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Sequence

import requests

from ..config import SignalsConfig
from ..contracts import ExternalSignal
from .base import ensure_utc

__all__ = [
    "GAMMA_MARKETS_URL",
    "CLOB_HISTORY_URL",
    "PolymarketMarket",
    "PolymarketProvider",
    "binary_entropy",
    "classify_market",
]

GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
CLOB_HISTORY_URL = "https://clob.polymarket.com/prices-history"

HttpGet = Callable[[str, Mapping[str, Any] | None, float], Any]

# Keyword mappings for asset relevance and directional polarity.
_SYMBOL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "BTC": ("bitcoin", "btc", "spot bitcoin", "bitcoin etf"),
    "ETH": ("ethereum", "eth", "ether", "ethereum etf"),
    "SOL": ("solana", "sol"),
    "MACRO": ("fed", "fomc", "recession", "cpi", "inflation", "interest rate", "tariff"),
}

_TAIL_RISK_KEYWORDS: tuple[str, ...] = (
    "recession",
    "depeg",
    "de-peg",
    "bankrupt",
    "insolvent",
    "default",
    "crash",
    "ban crypto",
    "sec sue",
    "shutdown",
    "rate hike",
    "hike rates",
    "emergency hike",
)

_BULLISH_KEYWORDS: tuple[str, ...] = (
    "above",
    "reach",
    "hit",
    "all-time high",
    "ath",
    "approve",
    "approval",
    "etf approved",
    "rate cut",
    "cut rates",
    "strategic reserve",
    "adopt",
)

_BEARISH_KEYWORDS: tuple[str, ...] = (
    "below",
    "drop",
    "fall",
    "under",
    "crash",
    "recession",
    "depeg",
    "de-peg",
    "ban",
    "rate hike",
    "hike rates",
    "reject",
    "denied",
    "delay",
)


def binary_entropy(prob: float) -> float:
    """Normalised Shannon entropy in ``[0, 1]`` for a binary probability ``p``."""
    p = max(0.0, min(1.0, float(prob)))
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _base_asset(symbol: str) -> str:
    sym = str(symbol or "").strip().upper()
    if "-" in sym:
        return sym.split("-", 1)[0]
    return sym


def classify_market(question: str, symbol: str) -> tuple[bool, str, float]:
    """Classify a Polymarket question for ``symbol``.

    Returns ``(is_relevant, category, polarity)`` where:
      * ``category`` is ``"tail_risk"``, ``"directional"``, or ``"macro"``;
      * ``polarity`` is ``+1.0`` (YES is bullish for ``symbol``), ``-1.0``
        (YES is bearish), or ``0.0`` (volatility/uncertainty catalyst only).
    """
    text = str(question or "").lower()
    base = _base_asset(symbol)
    asset_kws = _SYMBOL_KEYWORDS.get(base, (base.lower(),))
    macro_kws = _SYMBOL_KEYWORDS["MACRO"]

    matches_asset = any(kw in text for kw in asset_kws)
    matches_macro = any(kw in text for kw in macro_kws)
    is_tail = any(kw in text for kw in _TAIL_RISK_KEYWORDS)

    if not (matches_asset or matches_macro or is_tail):
        return False, "irrelevant", 0.0

    if is_tail:
        return True, "tail_risk", -1.0

    has_bull = any(kw in text for kw in _BULLISH_KEYWORDS)
    has_bear = any(kw in text for kw in _BEARISH_KEYWORDS)
    if has_bull and not has_bear:
        return True, "directional", 1.0
    if has_bear and not has_bull:
        return True, "directional", -1.0
    return True, "macro" if matches_macro and not matches_asset else "directional", 0.0


@dataclass(frozen=True)
class PolymarketMarket:
    """Normalised metadata for one Polymarket binary market."""

    market_id: str
    question: str
    yes_token_id: str
    liquidity: float
    volume: float
    created_at: datetime | None
    end_date: datetime | None
    last_prob: float | None = None
    category: str = "directional"
    polarity: float = 0.0


def _default_http_get(url: str, params: Mapping[str, Any] | None, timeout_s: float) -> Any:
    resp = requests.get(
        url,
        params=dict(params or {}),
        headers={"User-Agent": "agentic-trading/0.1 (research)"},
        timeout=float(timeout_s),
    )
    resp.raise_for_status()
    return resp.json()


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return ensure_utc(value)
    except Exception:
        return None


def _parse_token_ids(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed if x]
            except ValueError:
                return []
        elif text:
            return [text]
    return []


def _parse_outcome_prices(raw: Any) -> list[float]:
    items: Any = raw
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("["):
            try:
                items = json.loads(text)
            except ValueError:
                return []
        else:
            return []
    if not isinstance(items, list):
        return []
    out: list[float] = []
    for x in items:
        try:
            out.append(float(x))
        except (TypeError, ValueError):
            continue
    return out


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


class PolymarketProvider:
    """Keyless Polymarket ``SignalProvider`` with point-in-time history replay.

    Parameters
    ----------
    cfg:
        ``SignalsConfig`` controlling liquidity floor, market cap and timeout.
    allow_network:
        When ``False`` and no custom ``http_get`` is provided, returns ``[]``
        without touching a socket.
    http_get:
        Optional transport callable ``(url, params, timeout_s) -> decoded JSON``
        injected by tests for 100% offline deterministic verification.
    """

    name = "polymarket"

    def __init__(
        self,
        cfg: SignalsConfig | None = None,
        *,
        allow_network: bool = True,
        http_get: HttpGet | None = None,
    ) -> None:
        self.cfg = cfg or SignalsConfig()
        self.allow_network = bool(allow_network)
        self._http_get: HttpGet = http_get or _default_http_get
        self._custom_transport = http_get is not None

    def discover_markets(
        self,
        symbol: str,
        *,
        asof_end: datetime | None = None,
        limit: int = 100,
    ) -> list[PolymarketMarket]:
        """Fetch liquid Polymarket contracts relevant to ``symbol``."""
        if not self.allow_network and not self._custom_transport:
            return []
        raw = self._http_get(
            GAMMA_MARKETS_URL,
            {"limit": int(limit), "closed": "false", "order": "liquidityNum", "ascending": "false"},
            self.cfg.timeout_s,
        )
        if not isinstance(raw, list):
            return []

        min_liq = float(self.cfg.polymarket_min_liquidity)
        end_utc = ensure_utc(asof_end) if asof_end is not None else None
        markets: list[PolymarketMarket] = []

        for item in raw:
            if not isinstance(item, Mapping):
                continue
            question = str(item.get("question") or "").strip()
            if not question:
                continue
            relevant, category, polarity = classify_market(question, symbol)
            if not relevant:
                continue
            liquidity = _to_float(item.get("liquidityNum", item.get("liquidity", 0.0)))
            volume = _to_float(item.get("volumeNum", item.get("volume", 0.0)))
            if liquidity < min_liq:
                continue
            token_ids = _parse_token_ids(item.get("clobTokenIds"))
            if not token_ids:
                continue
            created_at = _parse_dt(item.get("createdAt") or item.get("startDate"))
            end_date = _parse_dt(item.get("endDate") or item.get("endDateIso"))
            # Point-in-time guard: never use a market created after the query window.
            if end_utc is not None and created_at is not None and created_at > end_utc:
                continue
            prices = _parse_outcome_prices(item.get("outcomePrices"))
            last_prob = prices[0] if prices and 0.0 <= prices[0] <= 1.0 else None

            markets.append(
                PolymarketMarket(
                    market_id=str(item.get("id") or token_ids[0]),
                    question=question,
                    yes_token_id=token_ids[0],
                    liquidity=liquidity,
                    volume=volume,
                    created_at=created_at,
                    end_date=end_date,
                    last_prob=last_prob,
                    category=category,
                    polarity=polarity,
                )
            )

        markets.sort(key=lambda m: (m.liquidity, m.volume), reverse=True)
        return markets[: max(1, int(self.cfg.polymarket_max_markets))]

    def fetch_price_history(
        self,
        token_id: str,
        start: datetime,
        end: datetime,
        *,
        fidelity_minutes: int = 60,
    ) -> list[tuple[datetime, float]]:
        """Fetch historical YES probability series strictly inside ``[start, end]``."""
        if not self.allow_network and not self._custom_transport:
            return []
        start_utc = ensure_utc(start)
        end_utc = ensure_utc(end)
        raw = self._http_get(
            CLOB_HISTORY_URL,
            {
                "market": str(token_id),
                "startTs": int(start_utc.timestamp()),
                "endTs": int(end_utc.timestamp()),
                "fidelity": int(fidelity_minutes),
            },
            self.cfg.timeout_s,
        )
        history = raw.get("history") if isinstance(raw, Mapping) else raw
        if not isinstance(history, list):
            return []

        points: list[tuple[datetime, float]] = []
        for row in history:
            if not isinstance(row, Mapping):
                continue
            t_raw = row.get("t")
            p_raw = row.get("p")
            if t_raw is None or p_raw is None:
                continue
            try:
                ts = datetime.fromtimestamp(int(float(t_raw)), tz=timezone.utc)
                prob = float(p_raw)
            except (TypeError, ValueError, OverflowError, OSError):
                continue
            if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
                continue
            if start_utc <= ts <= end_utc:
                points.append((ts, prob))

        points.sort(key=lambda pair: pair[0])
        return points

    def fetch_signals(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
    ) -> list[ExternalSignal]:
        """Fetch and aggregate point-in-time Polymarket signals for ``symbol``."""
        if not self.allow_network and not self._custom_transport:
            return []
        sym = str(symbol).strip().upper()
        start_utc = ensure_utc(start)
        end_utc = ensure_utc(end)
        # Fetch 7 extra days prior to start so 24h/7d deltas are defined at start.
        fetch_start = start_utc - timedelta(days=7)

        markets = self.discover_markets(sym, asof_end=end_utc)
        if not markets:
            return []

        series_by_market: list[tuple[PolymarketMarket, list[tuple[datetime, float]]]] = []
        all_timestamps: set[datetime] = set()

        for market in markets:
            pts = self.fetch_price_history(market.yes_token_id, fetch_start, end_utc)
            if not pts and market.last_prob is not None:
                pts = [(end_utc, market.last_prob)]
            if not pts:
                continue
            series_by_market.append((market, pts))
            for ts, _ in pts:
                if start_utc <= ts <= end_utc:
                    all_timestamps.add(ts)

        if not all_timestamps:
            return []

        sorted_ts = sorted(all_timestamps)
        signals: list[ExternalSignal] = []

        for ts in sorted_ts:
            dir_num = 0.0
            dir_den = 0.0
            dir_d24_num = 0.0
            dir_d7_num = 0.0
            dir_d24_den = 0.0
            dir_d7_den = 0.0

            tail_vals: list[tuple[float, float, float | None]] = []
            uncertainty_vals: list[tuple[float, float]] = []
            active_meta: list[dict[str, Any]] = []
            total_liq = 0.0

            for market, pts in series_by_market:
                if market.created_at is not None and market.created_at > ts:
                    continue
                if market.end_date is not None and market.end_date < ts:
                    continue

                p_now = _latest_value_at(pts, ts)
                if p_now is None:
                    continue
                p_24h = _latest_value_at(pts, ts - timedelta(hours=24))
                p_7d = _latest_value_at(pts, ts - timedelta(days=7))
                d24 = None if p_24h is None else (p_now - p_24h)
                d7 = None if p_7d is None else (p_now - p_7d)
                liq = max(market.liquidity, 1.0)
                total_liq += liq

                active_meta.append({
                    "id": market.market_id,
                    "question": market.question[:120],
                    "prob": round(p_now, 4),
                    "delta_24h": None if d24 is None else round(d24, 4),
                    "category": market.category,
                    "polarity": market.polarity,
                    "liquidity": round(liq, 2),
                })

                if market.category == "tail_risk":
                    tail_vals.append((p_now, liq, d24))

                if market.polarity != 0.0:
                    # Map prob in [0, 1] -> signed view in [-1, 1] via polarity * (2*p - 1)
                    signed = market.polarity * (2.0 * p_now - 1.0)
                    dir_num += liq * signed
                    dir_den += liq
                    if d24 is not None:
                        dir_d24_num += liq * (market.polarity * d24)
                        dir_d24_den += liq
                    if d7 is not None:
                        dir_d7_num += liq * (market.polarity * d7)
                        dir_d7_den += liq

                ent = binary_entropy(p_now)
                proximity = 0.35
                if market.end_date is not None:
                    hours_left = (market.end_date - ts).total_seconds() / 3600.0
                    if 0.0 <= hours_left <= 72.0:
                        proximity = 1.0
                    elif hours_left <= 168.0:
                        proximity = 0.65
                uncertainty_vals.append((ent * proximity, liq))

            if dir_den > 0.0:
                signals.append(
                    ExternalSignal(
                        source=self.name,
                        symbol=sym,
                        metric="directional_score",
                        value=max(-1.0, min(1.0, dir_num / dir_den)),
                        asof=ts,
                        delta_24h=None if dir_d24_den <= 0 else dir_d24_num / dir_d24_den,
                        delta_7d=None if dir_d7_den <= 0 else dir_d7_num / dir_d7_den,
                        liquidity=total_liq,
                        meta={"markets": active_meta[:5]},
                    )
                )

            if tail_vals:
                max_tail = max(v for v, _, _ in tail_vals)
                tail_d24s = [d for _, _, d in tail_vals if d is not None]
                signals.append(
                    ExternalSignal(
                        source=self.name,
                        symbol=sym,
                        metric="tail_risk",
                        value=max(0.0, min(1.0, max_tail)),
                        asof=ts,
                        delta_24h=max(tail_d24s) if tail_d24s else None,
                        liquidity=sum(liq for _, liq, _ in tail_vals),
                        meta={"tail_markets": [m for m in active_meta if m["category"] == "tail_risk"][:5]},
                    )
                )

            if uncertainty_vals:
                u_den = sum(liq for _, liq in uncertainty_vals)
                u_val = sum(u * liq for u, liq in uncertainty_vals) / u_den if u_den > 0 else 0.0
                signals.append(
                    ExternalSignal(
                        source=self.name,
                        symbol=sym,
                        metric="catalyst_uncertainty",
                        value=max(0.0, min(1.0, u_val)),
                        asof=ts,
                        liquidity=u_den,
                        meta={"num_markets": len(uncertainty_vals)},
                    )
                )

        return signals


def _latest_value_at(points: Sequence[tuple[datetime, float]], target: datetime) -> float | None:
    """Binary-search latest probability strictly ``<= target``."""
    lo, hi = 0, len(points) - 1
    best: int | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if points[mid][0] <= target:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return points[best][1] if best is not None else None
