"""Keyless live L2 market-data collectors, JSONL recorder, and async fast loop.

* :class:`CoinbaseL2Feed` — public keyless Coinbase Exchange L2 book & trades.
* :class:`HyperliquidL2Feed` — public keyless Hyperliquid L2 perp book, trades,
  and live funding rate (``metaAndAssetCtxs``).
* :class:`L2Recorder` — append-only JSONL capture & replay loader for recording
  real L2 snapshots and trade prints under ``data_cache/l2/``.
* :class:`FastExecutionLoop` — asynchronous (``asyncio``) fast-plane loop with
  **Dead-Man's Switch** (auto-pulls all resting quotes if the feed goes stale
  past ``stale_feed_s`` or a ``STOP_TRADING`` kill-switch file appears).
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence

import requests

from .orderbook import MicrostructureFeatureEngine, OrderBookSnapshot, PriceLevel, TradePrint
from .quoter import AvellanedaStoikovQuoter, QuoteIntent, SlowPlaneEnvelope
from .simulator import L2Event

__all__ = [
    "L2Recorder",
    "CoinbaseL2Feed",
    "HyperliquidL2Feed",
    "FastExecutionLoop",
]

HttpCall = Callable[..., Any]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# L2 Recorder (capture live ticks -> replay deterministically in L2ReplayEngine)
# --------------------------------------------------------------------------- #
class L2Recorder:
    """Append-only JSONL recorder & loader for L2 snapshots and trade prints."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def record_snapshot(self, snap: OrderBookSnapshot) -> None:
        self._append({
            "kind": "book",
            "ts": snap.ts.isoformat(),
            "symbol": snap.symbol,
            "venue": snap.venue,
            "sequence": snap.sequence,
            "bids": [[lvl.price, lvl.size] for lvl in snap.bids],
            "asks": [[lvl.price, lvl.size] for lvl in snap.asks],
        })

    def record_trade(self, trade: TradePrint) -> None:
        self._append({
            "kind": "trade",
            "ts": trade.ts.isoformat(),
            "symbol": trade.symbol,
            "venue": trade.venue,
            "price": trade.price,
            "size": trade.size,
            "side": trade.side,
        })

    def _append(self, row: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    def load_events(self) -> list[L2Event]:
        """Load recorded JSONL rows back into chronological :class:`L2Event`s."""
        if not self.path.exists():
            return []
        events: list[L2Event] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                ts = _parse_iso(raw["ts"])
                kind = raw["kind"]
                if kind == "book":
                    snap = OrderBookSnapshot(
                        symbol=str(raw["symbol"]),
                        ts=ts,
                        bids=tuple(PriceLevel(float(p), float(s)) for p, s in raw.get("bids", [])),
                        asks=tuple(PriceLevel(float(p), float(s)) for p, s in raw.get("asks", [])),
                        sequence=int(raw.get("sequence", 0)),
                        venue=str(raw.get("venue", "recorded")),
                    )
                    events.append(L2Event(ts=ts, kind="book", book=snap))
                elif kind == "trade":
                    tr = TradePrint(
                        symbol=str(raw["symbol"]),
                        ts=ts,
                        price=float(raw["price"]),
                        size=float(raw["size"]),
                        side=str(raw["side"]),
                        venue=str(raw.get("venue", "recorded")),
                    )
                    events.append(L2Event(ts=ts, kind="trade", trade=tr))
            except (KeyError, TypeError, ValueError):
                continue
        events.sort(key=lambda e: e.ts)
        return events


# --------------------------------------------------------------------------- #
# Keyless L2 Feeds (Coinbase Exchange + Hyperliquid Perps)
# --------------------------------------------------------------------------- #
class CoinbaseL2Feed:
    """Public keyless Coinbase Exchange L2 book & recent trades adapter."""

    name = "coinbase_l2"
    BOOK_URL = "https://api.exchange.coinbase.com/products/{symbol}/book"
    TRADES_URL = "https://api.exchange.coinbase.com/products/{symbol}/trades"

    def __init__(self, *, timeout_s: float = 10.0, http_get: HttpCall | None = None) -> None:
        self.timeout_s = float(timeout_s)
        self._http_get = http_get

    def _get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        if self._http_get is not None:
            return self._http_get(url, params, self.timeout_s)
        resp = requests.get(
            url,
            params=params,
            headers={"User-Agent": "agentic-trading/0.1"},
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return resp.json()

    def fetch_snapshot(self, symbol: str, *, depth: int = 20) -> OrderBookSnapshot:
        sym = str(symbol).strip().upper()
        data = self._get(self.BOOK_URL.format(symbol=sym), {"level": 2})
        bids = tuple(
            PriceLevel(float(row[0]), float(row[1]))
            for row in (data.get("bids") or [])[:depth]
            if len(row) >= 2 and float(row[1]) > 0
        )
        asks = tuple(
            PriceLevel(float(row[0]), float(row[1]))
            for row in (data.get("asks") or [])[:depth]
            if len(row) >= 2 and float(row[1]) > 0
        )
        return OrderBookSnapshot(
            symbol=sym,
            ts=_utcnow(),
            bids=bids,
            asks=asks,
            sequence=int(data.get("sequence", 0) or 0),
            venue=self.name,
        )

    def fetch_trades(self, symbol: str, *, limit: int = 50) -> list[TradePrint]:
        sym = str(symbol).strip().upper()
        rows = self._get(self.TRADES_URL.format(symbol=sym), {"limit": int(limit)})
        out: list[TradePrint] = []
        for row in rows if isinstance(rows, list) else []:
            try:
                # Coinbase trade `side` is the maker side; aggressor is the opposite!
                maker_side = str(row.get("side", "buy")).lower()
                aggressor = "sell" if maker_side == "buy" else "buy"
                out.append(
                    TradePrint(
                        symbol=sym,
                        ts=_parse_iso(row["time"]),
                        price=float(row["price"]),
                        size=float(row["size"]),
                        side=aggressor,
                        venue=self.name,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        out.sort(key=lambda t: t.ts)
        return out


class HyperliquidL2Feed:
    """Public keyless Hyperliquid L2 perp book & live funding rate adapter."""

    name = "hyperliquid_l2"
    INFO_URL = "https://api.hyperliquid.xyz/info"

    def __init__(self, *, timeout_s: float = 10.0, http_post: HttpCall | None = None) -> None:
        self.timeout_s = float(timeout_s)
        self._http_post = http_post

    @staticmethod
    def _coin(symbol: str) -> str:
        s = str(symbol).strip().upper()
        return s.split("-", 1)[0] if "-" in s else s

    def _post(self, payload: dict[str, Any]) -> Any:
        if self._http_post is not None:
            return self._http_post(self.INFO_URL, payload, self.timeout_s)
        resp = requests.post(
            self.INFO_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return resp.json()

    def fetch_snapshot(self, symbol: str, *, depth: int = 20) -> OrderBookSnapshot:
        sym = str(symbol).strip().upper()
        coin = self._coin(sym)
        data = self._post({"type": "l2Book", "coin": coin})
        levels = data.get("levels") or [[], []]
        raw_bids = levels[0] if len(levels) > 0 else []
        raw_asks = levels[1] if len(levels) > 1 else []
        ts_ms = data.get("time")
        ts = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc) if ts_ms else _utcnow()
        bids = tuple(
            PriceLevel(float(row["px"]), float(row["sz"]))
            for row in raw_bids[:depth]
            if float(row.get("sz", 0)) > 0
        )
        asks = tuple(
            PriceLevel(float(row["px"]), float(row["sz"]))
            for row in raw_asks[:depth]
            if float(row.get("sz", 0)) > 0
        )
        return OrderBookSnapshot(symbol=sym, ts=ts, bids=bids, asks=asks, venue=self.name)

    def fetch_funding_rate(self, symbol: str) -> dict[str, float] | None:
        """Fetch live hourly perp funding rate, open interest, and mark price."""
        coin = self._coin(symbol)
        data = self._post({"type": "metaAndAssetCtxs"})
        if not isinstance(data, list) or len(data) < 2:
            return None
        universe = (data[0] or {}).get("universe") or []
        ctxs = data[1] or []
        for meta, ctx in zip(universe, ctxs):
            if str(meta.get("name", "")).upper() == coin:
                try:
                    funding_1h = float(ctx.get("funding", 0.0))
                    return {
                        "funding_1h": funding_1h,
                        "funding_annualised": funding_1h * 24.0 * 365.0,
                        "open_interest": float(ctx.get("openInterest", 0.0)),
                        "mark_px": float(ctx.get("markPx", 0.0)),
                    }
                except (TypeError, ValueError):
                    return None
        return None


# --------------------------------------------------------------------------- #
# Async Fast Execution Loop with Dead-Man's Switch
# --------------------------------------------------------------------------- #
class FastExecutionLoop:
    """Event-driven ``asyncio`` quoting loop with Dead-Man's Switch safety.

    On every book update:
      1. Checks the filesystem kill switch (``STOP_TRADING``).
      2. Checks feed staleness (``now - snap.ts > stale_feed_s``).
      3. If either triggers, immediately invokes ``cancel_all_cb()`` (Dead-Man's
         Switch) and suppresses all quoting.
      4. Otherwise computes causal microstructure features, runs
         :class:`AvellanedaStoikovQuoter`, and invokes ``quote_cb(intent)`` only
         when the cancel-replace dead-band is exceeded.
    """

    def __init__(
        self,
        quoter: AvellanedaStoikovQuoter,
        *,
        quote_cb: Callable[[QuoteIntent], Awaitable[None]],
        cancel_all_cb: Callable[[str], Awaitable[None]],
        kill_switch_file: str | Path = "STOP_TRADING",
        stale_feed_s: float = 5.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.quoter = quoter
        self._quote_cb = quote_cb
        self._cancel_all_cb = cancel_all_cb
        self.kill_switch_path = Path(kill_switch_file)
        self.stale_feed_s = float(stale_feed_s)
        self._clock = clock or _utcnow

        self.features_engine = MicrostructureFeatureEngine()
        self.active_quote: QuoteIntent | None = None
        self.envelope: SlowPlaneEnvelope | None = None
        self.inventory_qty: float = 0.0
        self.quotes_sent: int = 0
        self.dead_man_triggers: int = 0

    def update_envelope(self, envelope: SlowPlaneEnvelope) -> None:
        """Asynchronously receive an updated Slow-Plane risk/alpha envelope."""
        self.envelope = envelope

    def set_inventory(self, qty: float) -> None:
        self.inventory_qty = float(qty)

    async def handle_event(self, event: L2Event) -> QuoteIntent | None:
        """Process one L2 event with deterministic Dead-Man's Switch checks."""
        if self.kill_switch_path.exists():
            self.dead_man_triggers += 1
            self.active_quote = None
            await self._cancel_all_cb(f"kill switch engaged: {self.kill_switch_path}")
            return None

        if event.kind == "envelope" and event.envelope is not None:
            self.envelope = event.envelope
            return None

        if event.kind == "leader" and event.leader_mid is not None:
            self.features_engine.update_leader_mid(event.leader_mid, event.ts)
            return None

        if event.kind == "trade" and event.trade is not None:
            self.features_engine.on_trade(event.trade)
            return None

        if event.kind != "book" or event.book is None:
            return None

        now = self._clock()
        age_s = (now - event.book.ts).total_seconds()
        if age_s > self.stale_feed_s:
            self.dead_man_triggers += 1
            self.active_quote = None
            await self._cancel_all_cb(f"stale L2 feed ({age_s:.2f}s > {self.stale_feed_s:.2f}s)")
            return None

        feats = self.features_engine.on_book(event.book)
        if feats is None:
            return None

        desired = self.quoter.quote(feats, self.inventory_qty, self.envelope)
        if self.quoter.should_refresh(self.active_quote, desired):
            self.active_quote = desired
            self.quotes_sent += 1
            await self._quote_cb(desired)
            return desired
        return None

    async def run_stream(self, events: Sequence[L2Event]) -> None:
        for ev in events:
            await self.handle_event(ev)
            await asyncio.sleep(0)
