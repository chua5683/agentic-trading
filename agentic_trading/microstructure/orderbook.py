"""L2 order-book state machine and causal microstructure feature engine.

Everything here is pure deterministic arithmetic over L2 order-book updates and
trade prints (stdlib + math only — no pandas overhead on the hot path):

* :class:`L2OrderBook` maintains bid/ask depth, applies full snapshots or
  incremental deltas, and computes exact **book-walk VWAP & market impact**.
* :class:`MicrostructureFeatureEngine` computes strictly causal short-horizon
  features on every event:
    - **Microprice** (size-weighted top-of-book fair value) and bias vs mid;
    - **L1 & L5 order-book imbalance** in ``[-1, 1]``;
    - **Order-Flow Imbalance (OFI)** (Cont, Kukanov & Stoikov, 2014) over
      rolling ``1s`` and ``10s`` windows;
    - **Signed trade-flow imbalance** (buyer vs seller aggressor volume);
    - **Cross-venue lead-lag basis** (leader venue mid vs local mid, in bps);
    - **Short-horizon realized volatility** (per-second & annualised).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Sequence

__all__ = [
    "PriceLevel",
    "OrderBookSnapshot",
    "TradePrint",
    "MicrostructureFeatures",
    "L2OrderBook",
    "MicrostructureFeatureEngine",
]


def _ensure_ts(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class PriceLevel:
    """Single aggregated price level on an L2 order book."""

    price: float
    size: float


@dataclass(frozen=True, slots=True)
class OrderBookSnapshot:
    """Immutable point-in-time L2 book state (bids descending, asks ascending)."""

    symbol: str
    ts: datetime
    bids: tuple[PriceLevel, ...]
    asks: tuple[PriceLevel, ...]
    sequence: int = 0
    venue: str = "unknown"

    @property
    def best_bid(self) -> PriceLevel | None:
        return self.bids[0] if self.bids else None

    @property
    def best_ask(self) -> PriceLevel | None:
        return self.asks[0] if self.asks else None

    @property
    def mid_price(self) -> float | None:
        if not self.bids or not self.asks:
            return None
        return 0.5 * (self.bids[0].price + self.asks[0].price)

    @property
    def spread_bps(self) -> float | None:
        mid = self.mid_price
        if mid is None or mid <= 0:
            return None
        return (self.asks[0].price - self.bids[0].price) / mid * 10_000.0


@dataclass(frozen=True, slots=True)
class TradePrint:
    """Single executed market trade print (aggressor-signed)."""

    symbol: str
    ts: datetime
    price: float
    size: float
    side: str               # "buy" (buyer-initiated) | "sell" (seller-initiated)
    venue: str = "unknown"


@dataclass(frozen=True, slots=True)
class MicrostructureFeatures:
    """Causal millisecond-scale microstructure state emitted on each update."""

    ts: datetime
    symbol: str
    best_bid: float
    best_ask: float
    mid_price: float
    spread_bps: float
    microprice: float
    microprice_bias_bps: float
    book_imbalance_l1: float          # in [-1, 1]
    book_imbalance_l5: float          # in [-1, 1]
    ofi_1s: float                     # normalised OFI in [-1, 1] over 1s
    ofi_10s: float                    # normalised OFI in [-1, 1] over 10s
    trade_flow_imbalance: float       # signed trade flow in [-1, 1] over 10s
    realized_vol_annual: float        # short-horizon EWMA annualised vol
    lead_lag_bps: float = 0.0         # (leader_mid - local_mid) / local_mid * 1e4

    def to_dict(self) -> dict[str, float | str]:
        return {
            "ts": self.ts.isoformat(),
            "symbol": self.symbol,
            "best_bid": round(self.best_bid, 6),
            "best_ask": round(self.best_ask, 6),
            "mid_price": round(self.mid_price, 6),
            "spread_bps": round(self.spread_bps, 4),
            "microprice": round(self.microprice, 6),
            "microprice_bias_bps": round(self.microprice_bias_bps, 4),
            "book_imbalance_l1": round(self.book_imbalance_l1, 4),
            "book_imbalance_l5": round(self.book_imbalance_l5, 4),
            "ofi_1s": round(self.ofi_1s, 4),
            "ofi_10s": round(self.ofi_10s, 4),
            "trade_flow_imbalance": round(self.trade_flow_imbalance, 4),
            "realized_vol_annual": round(self.realized_vol_annual, 4),
            "lead_lag_bps": round(self.lead_lag_bps, 4),
        }


class L2OrderBook:
    """Mutable L2 order-book state machine with exact book-walk execution math."""

    def __init__(self, symbol: str, *, venue: str = "unknown", max_depth: int = 50) -> None:
        self.symbol = str(symbol).strip().upper()
        self.venue = str(venue)
        self.max_depth = max(1, int(max_depth))
        self._bids: dict[float, float] = {}
        self._asks: dict[float, float] = {}
        self.sequence: int = 0
        self.last_ts: datetime | None = None

    def apply_snapshot(
        self,
        bids: Iterable[tuple[float, float] | PriceLevel],
        asks: Iterable[tuple[float, float] | PriceLevel],
        *,
        ts: datetime,
        sequence: int = 0,
    ) -> OrderBookSnapshot:
        """Replace full book depth atomically from a snapshot."""
        self._bids.clear()
        self._asks.clear()
        for item in bids:
            px, sz = (item.price, item.size) if isinstance(item, PriceLevel) else (float(item[0]), float(item[1]))
            if math.isfinite(px) and px > 0 and math.isfinite(sz) and sz > 0:
                self._bids[px] = sz
        for item in asks:
            px, sz = (item.price, item.size) if isinstance(item, PriceLevel) else (float(item[0]), float(item[1]))
            if math.isfinite(px) and px > 0 and math.isfinite(sz) and sz > 0:
                self._asks[px] = sz
        self.sequence = int(sequence)
        self.last_ts = _ensure_ts(ts)
        return self.snapshot()

    def apply_delta(
        self,
        side: str,
        price: float,
        size: float,
        *,
        ts: datetime,
        sequence: int | None = None,
    ) -> OrderBookSnapshot:
        """Apply one incremental L2 update (``size <= 0`` removes the level)."""
        side_l = str(side).strip().lower()
        px = float(price)
        sz = float(size)
        if not (math.isfinite(px) and px > 0 and math.isfinite(sz)):
            return self.snapshot()
        book = self._bids if side_l in ("bid", "bids", "buy") else self._asks
        if sz <= 1e-12:
            book.pop(px, None)
        else:
            book[px] = sz
        if sequence is not None:
            self.sequence = int(sequence)
        else:
            self.sequence += 1
        self.last_ts = _ensure_ts(ts)
        return self.snapshot()

    def snapshot(self, depth: int | None = None) -> OrderBookSnapshot:
        """Export an immutable sorted :class:`OrderBookSnapshot`."""
        lim = self.max_depth if depth is None else max(1, int(depth))
        sorted_bids = tuple(
            PriceLevel(px, sz)
            for px, sz in sorted(self._bids.items(), key=lambda kv: kv[0], reverse=True)[:lim]
        )
        sorted_asks = tuple(
            PriceLevel(px, sz)
            for px, sz in sorted(self._asks.items(), key=lambda kv: kv[0])[:lim]
        )
        return OrderBookSnapshot(
            symbol=self.symbol,
            ts=self.last_ts or datetime.now(timezone.utc),
            bids=sorted_bids,
            asks=sorted_asks,
            sequence=self.sequence,
            venue=self.venue,
        )

    def walk_book(self, side: str, qty: float) -> tuple[float, float, float]:
        """Simulate walking resting liquidity for an aggressive order of ``qty``.

        Returns ``(vwap_fill_price, filled_qty, impact_bps_vs_mid)``.
        """
        want = float(qty)
        if not math.isfinite(want) or want <= 0:
            return 0.0, 0.0, 0.0
        snap = self.snapshot()
        mid = snap.mid_price
        if mid is None or mid <= 0:
            return 0.0, 0.0, 0.0
        levels = snap.asks if str(side).lower() == "buy" else snap.bids
        remaining = want
        notional = 0.0
        filled = 0.0
        for lvl in levels:
            take = min(remaining, lvl.size)
            notional += take * lvl.price
            filled += take
            remaining -= take
            if remaining <= 1e-12:
                break
        if filled <= 0:
            return 0.0, 0.0, 0.0
        vwap = notional / filled
        if str(side).lower() == "buy":
            impact_bps = (vwap - mid) / mid * 10_000.0
        else:
            impact_bps = (mid - vwap) / mid * 10_000.0
        return vwap, filled, impact_bps


class MicrostructureFeatureEngine:
    """Strictly causal streaming microstructure feature calculator."""

    def __init__(
        self,
        *,
        ofi_short_s: float = 1.0,
        ofi_long_s: float = 10.0,
        trade_window_s: float = 10.0,
        vol_alpha: float = 0.05,
        default_vol_annual: float = 0.50,
    ) -> None:
        self.ofi_short_s = float(ofi_short_s)
        self.ofi_long_s = float(ofi_long_s)
        self.trade_window_s = float(trade_window_s)
        self.vol_alpha = float(vol_alpha)
        self.default_vol_annual = float(default_vol_annual)

        self._prev_snap: OrderBookSnapshot | None = None
        self._ofi_events: deque[tuple[float, float, float]] = deque()   # (epoch, raw_ofi, scale)
        self._trades: deque[tuple[float, float, float]] = deque()       # (epoch, signed_vol, abs_vol)
        self._ewma_var_per_s: float | None = None
        self._last_mid: float | None = None
        self._last_mid_epoch: float | None = None
        self._leader_mid: float | None = None
        self._leader_epoch: float | None = None

    def update_leader_mid(self, price: float, ts: datetime) -> None:
        """Record a reference/leader venue mid-price (e.g., Binance perp)."""
        px = float(price)
        if math.isfinite(px) and px > 0:
            self._leader_mid = px
            self._leader_epoch = _ensure_ts(ts).timestamp()

    def on_trade(self, trade: TradePrint) -> None:
        """Ingest an aggressor-signed trade print into the rolling flow window."""
        if not (math.isfinite(trade.size) and trade.size > 0):
            return
        epoch = _ensure_ts(trade.ts).timestamp()
        sign = 1.0 if str(trade.side).lower() == "buy" else -1.0
        self._trades.append((epoch, sign * float(trade.size), float(trade.size)))
        self._prune_trades(epoch)

    def on_book(self, snap: OrderBookSnapshot) -> MicrostructureFeatures | None:
        """Process an L2 book snapshot and return causal :class:`MicrostructureFeatures`."""
        if not snap.bids or not snap.asks:
            return None
        bid = snap.bids[0]
        ask = snap.asks[0]
        if bid.price <= 0 or ask.price <= 0 or ask.price < bid.price:
            return None

        ts = _ensure_ts(snap.ts)
        epoch = ts.timestamp()
        mid = 0.5 * (bid.price + ask.price)
        spread_bps = (ask.price - bid.price) / mid * 10_000.0

        # 1) Microprice & L1/L5 book imbalance
        l1_total = bid.size + ask.size
        if l1_total > 1e-12:
            microprice = (bid.price * ask.size + ask.price * bid.size) / l1_total
            imb_l1 = (bid.size - ask.size) / l1_total
        else:
            microprice = mid
            imb_l1 = 0.0
        mp_bias_bps = (microprice - mid) / mid * 10_000.0

        bid_l5 = sum(lvl.size for lvl in snap.bids[:5])
        ask_l5 = sum(lvl.size for lvl in snap.asks[:5])
        l5_total = bid_l5 + ask_l5
        imb_l5 = (bid_l5 - ask_l5) / l5_total if l5_total > 1e-12 else 0.0

        # 2) Cont-Kukanov-Stoikov Order-Flow Imbalance (OFI)
        if self._prev_snap is not None and self._prev_snap.bids and self._prev_snap.asks:
            pb = self._prev_snap.bids[0]
            pa = self._prev_snap.asks[0]
            if bid.price > pb.price:
                e_bid = bid.size
            elif bid.price == pb.price:
                e_bid = bid.size - pb.size
            else:
                e_bid = -pb.size

            if ask.price < pa.price:
                e_ask = ask.size
            elif ask.price == pa.price:
                e_ask = ask.size - pa.size
            else:
                e_ask = -pa.size

            raw_ofi = e_bid - e_ask
            scale = max(abs(e_bid) + abs(e_ask), 1e-9)
            self._ofi_events.append((epoch, raw_ofi, scale))
        self._prev_snap = snap
        self._prune_ofi(epoch)

        ofi_1s = self._window_ofi(epoch, self.ofi_short_s)
        ofi_10s = self._window_ofi(epoch, self.ofi_long_s)

        # 3) Signed trade-flow imbalance
        self._prune_trades(epoch)
        t_signed = sum(ev[1] for ev in self._trades)
        t_abs = sum(ev[2] for ev in self._trades)
        tfi = max(-1.0, min(1.0, t_signed / t_abs)) if t_abs > 1e-12 else 0.0

        # 4) Short-horizon EWMA realized volatility (annualised over 365*86400 s)
        if self._last_mid is not None and self._last_mid > 0 and self._last_mid_epoch is not None:
            dt = epoch - self._last_mid_epoch
            if dt > 1e-4:
                log_ret = math.log(mid / self._last_mid)
                inst_var_per_s = (log_ret * log_ret) / dt
                if self._ewma_var_per_s is None:
                    self._ewma_var_per_s = inst_var_per_s
                else:
                    self._ewma_var_per_s = (
                        self.vol_alpha * inst_var_per_s
                        + (1.0 - self.vol_alpha) * self._ewma_var_per_s
                    )
        self._last_mid = mid
        self._last_mid_epoch = epoch

        if self._ewma_var_per_s is not None and self._ewma_var_per_s > 0:
            vol_ann = math.sqrt(self._ewma_var_per_s * 365.0 * 86400.0)
            vol_ann = max(0.05, min(5.0, vol_ann))
        else:
            vol_ann = self.default_vol_annual

        # 5) Cross-venue lead-lag basis (stale leader > 15s ignored)
        lead_lag_bps = 0.0
        if (
            self._leader_mid is not None
            and self._leader_epoch is not None
            and (epoch - self._leader_epoch) <= 15.0
        ):
            lead_lag_bps = (self._leader_mid - mid) / mid * 10_000.0

        return MicrostructureFeatures(
            ts=ts,
            symbol=snap.symbol,
            best_bid=bid.price,
            best_ask=ask.price,
            mid_price=mid,
            spread_bps=spread_bps,
            microprice=microprice,
            microprice_bias_bps=mp_bias_bps,
            book_imbalance_l1=imb_l1,
            book_imbalance_l5=imb_l5,
            ofi_1s=ofi_1s,
            ofi_10s=ofi_10s,
            trade_flow_imbalance=tfi,
            realized_vol_annual=vol_ann,
            lead_lag_bps=lead_lag_bps,
        )

    def _prune_ofi(self, now_epoch: float) -> None:
        cutoff = now_epoch - max(self.ofi_long_s, self.ofi_short_s)
        while self._ofi_events and self._ofi_events[0][0] < cutoff:
            self._ofi_events.popleft()

    def _prune_trades(self, now_epoch: float) -> None:
        cutoff = now_epoch - self.trade_window_s
        while self._trades and self._trades[0][0] < cutoff:
            self._trades.popleft()

    def _window_ofi(self, now_epoch: float, window_s: float) -> float:
        cutoff = now_epoch - window_s
        num = 0.0
        den = 0.0
        for ep, raw, scale in self._ofi_events:
            if ep >= cutoff:
                num += raw
                den += scale
        if den <= 1e-12:
            return 0.0
        return max(-1.0, min(1.0, num / den))
