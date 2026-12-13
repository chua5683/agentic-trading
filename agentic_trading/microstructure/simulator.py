"""Event-driven L2 latency-aware replay simulator, markout telemetry & synthetic generator.

Unlike a bar-level backtester (which assumes flat bps slippage at close/open),
:class:`L2ReplayEngine` models the real mechanics of high-turnover passive
execution:

1. **Latency queue**: a quote emitted at timestamp ``t`` does not become active
   on the exchange until ``t + latency_ms``.  Fast informed price jumps during
   that latency window can pick off your *previous* stale quote — directly
   reproducing real adverse selection!
2. **Conservative passive fills**: a resting bid fills only when a market trade
   prints at or below ``bid_price`` (with strict price improvement or queue
   fraction), or when the exchange best ask drops strictly below ``bid_price``.
   Resting orders earn ``maker_fee_bps`` (negative = rebate!).
3. **Adverse-selection markout telemetry**: every fill is marked against the
   mid-price at ``+1s``, ``+10s``, and ``+60s`` post-fill:
       ``markout_bps = side_sign * (mid_{t + h} - fill_price) / fill_price * 1e4``
   Negative markouts tell you immediately that informed flow is picking you off.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import numpy as np

from .orderbook import (
    MicrostructureFeatureEngine,
    OrderBookSnapshot,
    PriceLevel,
    TradePrint,
)
from .quoter import AvellanedaStoikovQuoter, QuoteConfig, QuoteIntent, SlowPlaneEnvelope

__all__ = [
    "L2SimConfig",
    "L2Event",
    "L2Fill",
    "MicrostructureBacktestResult",
    "L2ReplayEngine",
    "SyntheticL2Generator",
]


@dataclass(frozen=True)
class L2SimConfig:
    initial_cash: float = 10_000.0
    maker_fee_bps: float = -0.5       # negative = maker rebate! (e.g. -0.5 bps)
    taker_fee_bps: float = 5.0
    latency_ms: float = 25.0          # round-trip wire + cancel-replace latency
    queue_fill_fraction: float = 0.5  # fraction of trade size at touch that fills us
    max_drawdown_halt: float = 0.10   # emergency halt on 10% intraday drawdown


@dataclass(frozen=True, slots=True)
class L2Event:
    """Chronological market or slow-plane event consumed by :class:`L2ReplayEngine`."""

    ts: datetime
    kind: str                         # "book" | "trade" | "envelope" | "leader"
    book: OrderBookSnapshot | None = None
    trade: TradePrint | None = None
    envelope: SlowPlaneEnvelope | None = None
    leader_mid: float | None = None


@dataclass(frozen=True, slots=True)
class L2Fill:
    """One passive (or unwind) execution inside the L2 simulator."""

    ts: datetime
    symbol: str
    side: str                         # "buy" | "sell"
    price: float
    qty: float
    fee: float                        # negative == rebate earned
    mid_at_fill: float
    spread_capture_bps: float
    inventory_after: float
    is_maker: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts.isoformat(),
            "symbol": self.symbol,
            "side": self.side,
            "price": round(self.price, 6),
            "qty": round(self.qty, 8),
            "notional": round(self.price * self.qty, 2),
            "fee": round(self.fee, 4),
            "mid_at_fill": round(self.mid_at_fill, 6),
            "spread_capture_bps": round(self.spread_capture_bps, 3),
            "inventory_after": round(self.inventory_after, 6),
            "is_maker": self.is_maker,
        }


@dataclass
class MicrostructureBacktestResult:
    """Full PnL, spread capture, inventory, and adverse-selection markout report."""

    symbol: str
    initial_cash: float
    ending_equity: float
    total_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    total_fees: float                  # negative means net maker rebates earned
    volume_traded: float
    num_fills: int
    quote_updates: int
    avg_spread_capture_bps: float
    markout_1s_bps: float
    markout_10s_bps: float
    markout_60s_bps: float
    max_inventory_notional: float
    max_drawdown: float
    sharpe_like: float
    fills: list[L2Fill] = field(default_factory=list)
    equity_curve: list[tuple[datetime, float]] = field(default_factory=list)
    inventory_curve: list[tuple[datetime, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "initial_cash": round(self.initial_cash, 2),
            "ending_equity": round(self.ending_equity, 2),
            "total_pnl": round(self.total_pnl, 4),
            "total_return": round(self.total_pnl / self.initial_cash, 6) if self.initial_cash > 0 else 0.0,
            "realized_pnl": round(self.realized_pnl, 4),
            "unrealized_pnl": round(self.unrealized_pnl, 4),
            "total_fees": round(self.total_fees, 4),
            "volume_traded": round(self.volume_traded, 2),
            "num_fills": self.num_fills,
            "quote_updates": self.quote_updates,
            "avg_spread_capture_bps": round(self.avg_spread_capture_bps, 3),
            "markout_1s_bps": round(self.markout_1s_bps, 3),
            "markout_10s_bps": round(self.markout_10s_bps, 3),
            "markout_60s_bps": round(self.markout_60s_bps, 3),
            "max_inventory_notional": round(self.max_inventory_notional, 2),
            "max_drawdown": round(self.max_drawdown, 6),
            "sharpe_like": round(self.sharpe_like, 3),
        }


class L2ReplayEngine:
    """Chronological L2 order-book + trade replay engine with latency and markouts."""

    def __init__(
        self,
        sim_cfg: L2SimConfig | None = None,
        quote_cfg: QuoteConfig | None = None,
    ) -> None:
        self.sim_cfg = sim_cfg or L2SimConfig()
        self.quote_cfg = quote_cfg or QuoteConfig()

    def run(
        self,
        events: Sequence[L2Event],
        *,
        symbol: str = "BTC-USD",
        quoter: AvellanedaStoikovQuoter | None = None,
        initial_envelope: SlowPlaneEnvelope | None = None,
    ) -> MicrostructureBacktestResult:
        """Replay ``events`` in strict chronological order (zero lookahead)."""
        sim = self.sim_cfg
        qtr = quoter or AvellanedaStoikovQuoter(self.quote_cfg)
        feat_eng = MicrostructureFeatureEngine()

        ordered = sorted(events, key=lambda e: e.ts)
        latency = timedelta(milliseconds=max(0.0, float(sim.latency_ms)))
        maker_fee_rate = float(sim.maker_fee_bps) / 10_000.0

        cash = float(sim.initial_cash)
        inventory = 0.0
        avg_cost = 0.0
        realized_pnl = 0.0
        total_fees = 0.0
        volume_traded = 0.0
        max_inv_notional = 0.0
        peak_equity = cash
        max_dd = 0.0
        quote_updates = 0

        active_quote: QuoteIntent | None = None
        # Pending in-flight cancel-replace messages: (arrival_ts, QuoteIntent)
        inflight: deque[tuple[datetime, QuoteIntent]] = deque()
        envelope = initial_envelope

        last_mid = 0.0
        fills: list[L2Fill] = []
        mid_series: list[tuple[float, float]] = []      # (epoch, mid) for markout calculation
        equity_curve: list[tuple[datetime, float]] = []
        inventory_curve: list[tuple[datetime, float]] = []

        def apply_fill(ts: datetime, side: str, price: float, qty: float, mid: float) -> None:
            nonlocal cash, inventory, avg_cost, realized_pnl, total_fees, volume_traded
            notional = price * qty
            fee = notional * maker_fee_rate
            total_fees += fee
            volume_traded += notional

            if side == "buy":
                cash -= notional + fee
                if inventory >= 0:
                    new_inv = inventory + qty
                    avg_cost = (inventory * avg_cost + qty * price) / new_inv if new_inv > 1e-12 else 0.0
                else:
                    closed = min(qty, abs(inventory))
                    realized_pnl += closed * (avg_cost - price)
                    new_inv = inventory + qty
                    if new_inv > 1e-12:
                        avg_cost = price
                    elif abs(new_inv) <= 1e-12:
                        avg_cost = 0.0
                realized_pnl -= fee
                spread_cap = (mid - price) / mid * 10_000.0 if mid > 0 else 0.0
            else:
                cash += notional - fee
                if inventory <= 0:
                    new_inv = inventory - qty
                    avg_cost = (abs(inventory) * avg_cost + qty * price) / abs(new_inv) if abs(new_inv) > 1e-12 else 0.0
                else:
                    closed = min(qty, inventory)
                    realized_pnl += closed * (price - avg_cost)
                    new_inv = inventory - qty
                    if new_inv < -1e-12:
                        avg_cost = price
                    elif abs(new_inv) <= 1e-12:
                        avg_cost = 0.0
                realized_pnl -= fee
                spread_cap = (price - mid) / mid * 10_000.0 if mid > 0 else 0.0

            inventory = 0.0 if abs(new_inv) <= 1e-12 else new_inv
            fills.append(
                L2Fill(
                    ts=ts,
                    symbol=symbol,
                    side=side,
                    price=price,
                    qty=qty,
                    fee=fee,
                    mid_at_fill=mid,
                    spread_capture_bps=spread_cap,
                    inventory_after=inventory,
                    is_maker=True,
                )
            )

        for ev in ordered:
            # 1) Deliver any in-flight quote updates that have arrived on the exchange by ev.ts
            while inflight and inflight[0][0] <= ev.ts:
                _, arrived_q = inflight.popleft()
                active_quote = arrived_q

            if ev.kind == "envelope" and ev.envelope is not None:
                envelope = ev.envelope
                continue

            if ev.kind == "leader" and ev.leader_mid is not None:
                feat_eng.update_leader_mid(ev.leader_mid, ev.ts)
                continue

            if ev.kind == "trade" and ev.trade is not None:
                tr = ev.trade
                feat_eng.on_trade(tr)
                if active_quote is not None and last_mid > 0:
                    # Passive bid fills if a trade prints at or below our bid price
                    if (
                        active_quote.bid_price is not None
                        and active_quote.bid_qty > 1e-12
                        and tr.price <= active_quote.bid_price + 1e-12
                    ):
                        # Price strictly through our bid fills full qty; touch fills queue_fill_fraction
                        fill_ratio = 1.0 if tr.price < active_quote.bid_price - 1e-12 else sim.queue_fill_fraction
                        fill_qty = min(active_quote.bid_qty, tr.size * fill_ratio)
                        if fill_qty > 1e-12:
                            apply_fill(ev.ts, "buy", active_quote.bid_price, fill_qty, last_mid)
                            # Consume filled portion of resting quote until refreshed
                            rem = active_quote.bid_qty - fill_qty
                            active_quote = QuoteIntent(
                                ts=active_quote.ts, symbol=active_quote.symbol,
                                bid_price=active_quote.bid_price if rem > 1e-12 else None,
                                bid_qty=max(0.0, rem),
                                ask_price=active_quote.ask_price, ask_qty=active_quote.ask_qty,
                                fair_value=active_quote.fair_value,
                                reservation_price=active_quote.reservation_price,
                                half_spread_bps=active_quote.half_spread_bps,
                                inventory_skew_bps=active_quote.inventory_skew_bps,
                                post_only=active_quote.post_only, halted=active_quote.halted,
                                reason=active_quote.reason,
                            )
                    # Passive ask fills if a trade prints at or above our ask price
                    elif (
                        active_quote.ask_price is not None
                        and active_quote.ask_qty > 1e-12
                        and tr.price >= active_quote.ask_price - 1e-12
                    ):
                        fill_ratio = 1.0 if tr.price > active_quote.ask_price + 1e-12 else sim.queue_fill_fraction
                        fill_qty = min(active_quote.ask_qty, tr.size * fill_ratio)
                        if fill_qty > 1e-12:
                            apply_fill(ev.ts, "sell", active_quote.ask_price, fill_qty, last_mid)
                            rem = active_quote.ask_qty - fill_qty
                            active_quote = QuoteIntent(
                                ts=active_quote.ts, symbol=active_quote.symbol,
                                bid_price=active_quote.bid_price, bid_qty=active_quote.bid_qty,
                                ask_price=active_quote.ask_price if rem > 1e-12 else None,
                                ask_qty=max(0.0, rem),
                                fair_value=active_quote.fair_value,
                                reservation_price=active_quote.reservation_price,
                                half_spread_bps=active_quote.half_spread_bps,
                                inventory_skew_bps=active_quote.inventory_skew_bps,
                                post_only=active_quote.post_only, halted=active_quote.halted,
                                reason=active_quote.reason,
                            )
                continue

            if ev.kind == "book" and ev.book is not None:
                snap = ev.book
                feats = feat_eng.on_book(snap)
                if feats is None:
                    continue
                last_mid = feats.mid_price
                mid_series.append((ev.ts.timestamp(), last_mid))

                # Check if book crossed our stale resting quote during latency!
                if active_quote is not None:
                    if (
                        active_quote.bid_price is not None
                        and active_quote.bid_qty > 1e-12
                        and feats.best_ask < active_quote.bid_price - 1e-12
                    ):
                        apply_fill(ev.ts, "buy", active_quote.bid_price, active_quote.bid_qty, last_mid)
                        active_quote = None
                    elif (
                        active_quote.ask_price is not None
                        and active_quote.ask_qty > 1e-12
                        and feats.best_bid > active_quote.ask_price + 1e-12
                    ):
                        apply_fill(ev.ts, "sell", active_quote.ask_price, active_quote.ask_qty, last_mid)
                        active_quote = None

                # Mark-to-market & drawdown check
                equity = cash + inventory * last_mid
                peak_equity = max(peak_equity, equity)
                dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0.0
                max_dd = max(max_dd, dd)
                max_inv_notional = max(max_inv_notional, abs(inventory * last_mid))
                equity_curve.append((ev.ts, equity))
                inventory_curve.append((ev.ts, inventory * last_mid))

                # Emergency intraday drawdown halt
                eff_env = envelope
                if sim.max_drawdown_halt > 0 and dd >= sim.max_drawdown_halt:
                    eff_env = SlowPlaneEnvelope(
                        symbol=symbol,
                        asof=ev.ts,
                        alpha_bias_bps=0.0,
                        spread_multiplier=3.0,
                        max_inventory_notional=qtr.cfg.max_inventory_notional,
                        halt_new_risk=True,
                        reason=f"intraday drawdown {dd:.1%} >= {sim.max_drawdown_halt:.1%}",
                    )

                desired = qtr.quote(feats, inventory, eff_env)
                latest_sent = inflight[-1][1] if inflight else active_quote
                if qtr.should_refresh(latest_sent, desired):
                    quote_updates += 1
                    if latency.total_seconds() <= 0:
                        active_quote = desired
                    else:
                        inflight.append((ev.ts + latency, desired))

        ending_equity = cash + inventory * last_mid if last_mid > 0 else cash
        unrealized_pnl = (
            inventory * (last_mid - avg_cost)
            if abs(inventory) > 1e-12 and last_mid > 0 and avg_cost > 0
            else 0.0
        )
        total_pnl = ending_equity - sim.initial_cash

        avg_spread_cap = (
            sum(f.spread_capture_bps for f in fills) / len(fills)
            if fills else 0.0
        )

        # Adverse-selection markout computation at +1s, +10s, +60s
        m1 = _mean_markout_bps(fills, mid_series, horizon_s=1.0)
        m10 = _mean_markout_bps(fills, mid_series, horizon_s=10.0)
        m60 = _mean_markout_bps(fills, mid_series, horizon_s=60.0)

        # Simple step-return Sharpe-like ratio
        sharpe_like = _equity_sharpe(equity_curve)

        return MicrostructureBacktestResult(
            symbol=symbol,
            initial_cash=sim.initial_cash,
            ending_equity=ending_equity,
            total_pnl=total_pnl,
            realized_pnl=realized_pnl,
            unrealized_pnl=unrealized_pnl,
            total_fees=total_fees,
            volume_traded=volume_traded,
            num_fills=len(fills),
            quote_updates=quote_updates,
            avg_spread_capture_bps=avg_spread_cap,
            markout_1s_bps=m1,
            markout_10s_bps=m10,
            markout_60s_bps=m60,
            max_inventory_notional=max_inv_notional,
            max_drawdown=max_dd,
            sharpe_like=sharpe_like,
            fills=fills,
            equity_curve=equity_curve,
            inventory_curve=inventory_curve,
        )


def _mid_at_or_after(mid_series: Sequence[tuple[float, float]], target_epoch: float) -> float | None:
    if not mid_series:
        return None
    lo, hi = 0, len(mid_series) - 1
    best: int | None = None
    while lo <= hi:
        mid_i = (lo + hi) // 2
        if mid_series[mid_i][0] >= target_epoch:
            best = mid_i
            hi = mid_i - 1
        else:
            lo = mid_i + 1
    return mid_series[best][1] if best is not None else mid_series[-1][1]


def _mean_markout_bps(
    fills: Sequence[L2Fill],
    mid_series: Sequence[tuple[float, float]],
    *,
    horizon_s: float,
) -> float:
    if not fills or not mid_series:
        return 0.0
    vals: list[float] = []
    for f in fills:
        future_mid = _mid_at_or_after(mid_series, f.ts.timestamp() + horizon_s)
        if future_mid is None or f.price <= 0:
            continue
        sign = 1.0 if f.side == "buy" else -1.0
        vals.append(sign * (future_mid - f.price) / f.price * 10_000.0)
    return sum(vals) / len(vals) if vals else 0.0


def _equity_sharpe(curve: Sequence[tuple[datetime, float]]) -> float:
    if len(curve) < 5:
        return 0.0
    rets: list[float] = []
    for i in range(1, len(curve)):
        prev, cur = curve[i - 1][1], curve[i][1]
        if prev > 0:
            rets.append(cur / prev - 1.0)
    if len(rets) < 2:
        return 0.0
    mu = sum(rets) / len(rets)
    var = sum((r - mu) ** 2 for r in rets) / (len(rets) - 1)
    sd = math.sqrt(max(var, 0.0))
    if sd <= 1e-12:
        return 0.0
    return (mu / sd) * math.sqrt(len(rets))


class SyntheticL2Generator:
    """Deterministic, seeded L2 order-book + trade stream generator for offline testing.

    Generates realistic order-book depth, bid-ask spreads, noise trades, and
    configurable **informed-flow / toxic jump shocks** so users can stress-test
    latency, spreads, inventory aversion, and Polymarket halts offline.
    """

    def __init__(
        self,
        *,
        symbol: str = "BTC-USD",
        start_price: float = 90_000.0,
        vol_annual: float = 0.55,
        half_spread_bps: float = 2.0,
        step_ms: int = 500,
        informed_jump_prob: float = 0.015,
        seed: int = 42,
    ) -> None:
        self.symbol = symbol
        self.start_price = float(start_price)
        self.vol_annual = float(vol_annual)
        self.half_spread_bps = float(half_spread_bps)
        self.step_ms = max(50, int(step_ms))
        self.informed_jump_prob = float(informed_jump_prob)
        self.seed = int(seed)

    def generate(self, n_steps: int = 600, *, start_ts: datetime | None = None) -> list[L2Event]:
        rng = np.random.default_rng(self.seed)
        t0 = start_ts or datetime(2026, 6, 1, 14, 0, 0, tzinfo=timezone.utc)
        dt_s = self.step_ms / 1000.0
        step_vol = self.vol_annual * math.sqrt(dt_s / (365.0 * 86400.0))

        mid = self.start_price
        events: list[L2Event] = []

        for step in range(max(1, int(n_steps))):
            ts = t0 + timedelta(milliseconds=step * self.step_ms)
            # Small mean-reverting drift + Gaussian noise + occasional informed flow jump
            shock = float(rng.standard_normal()) * step_vol
            jump = 0.0
            if rng.random() < self.informed_jump_prob:
                jump = float(rng.choice([-1.0, 1.0])) * (4.0 * step_vol + 0.0005)
            mid = max(1.0, mid * math.exp(shock + jump))

            # Slight order-book imbalance correlated with next micro-move (creates real OFI)
            imb = float(np.clip(rng.normal(0.0, 0.35) + (150.0 * jump), -0.85, 0.85))
            base_sz = 2500.0 / mid
            bids: list[PriceLevel] = []
            asks: list[PriceLevel] = []
            for lvl in range(5):
                lvl_bps = self.half_spread_bps + lvl * 1.5
                b_px = round(mid * (1.0 - lvl_bps / 10_000.0), 2)
                a_px = round(mid * (1.0 + lvl_bps / 10_000.0), 2)
                b_sz = max(1e-4, base_sz * (1.0 + imb * 0.6) * (1.0 + 0.3 * lvl))
                a_sz = max(1e-4, base_sz * (1.0 - imb * 0.6) * (1.0 + 0.3 * lvl))
                bids.append(PriceLevel(b_px, b_sz))
                asks.append(PriceLevel(a_px, a_sz))

            snap = OrderBookSnapshot(
                symbol=self.symbol,
                ts=ts,
                bids=tuple(bids),
                asks=tuple(asks),
                sequence=step + 1,
                venue="synthetic_l2",
            )
            events.append(L2Event(ts=ts, kind="book", book=snap))

            # Emit 0-2 market trade prints between book updates
            n_trades = int(rng.poisson(0.75))
            for k in range(n_trades):
                tr_ts = ts + timedelta(milliseconds=int((k + 1) * self.step_ms / (n_trades + 2)))
                buy_prob = 0.5 + 0.25 * imb
                side = "buy" if rng.random() < buy_prob else "sell"
                # Aggressive noise trades occasionally sweep 2-6 bps into passive quotes
                sweep_bps = float(rng.exponential(3.5))
                if side == "buy":
                    tr_px = round(asks[0].price * (1.0 + sweep_bps / 10_000.0), 2)
                else:
                    tr_px = round(bids[0].price * (1.0 - sweep_bps / 10_000.0), 2)
                tr_sz = float(rng.uniform(0.3, 1.8) * base_sz)
                events.append(
                    L2Event(
                        ts=tr_ts,
                        kind="trade",
                        trade=TradePrint(
                            symbol=self.symbol,
                            ts=tr_ts,
                            price=tr_px,
                            size=tr_sz,
                            side=side,
                            venue="synthetic_l2",
                        ),
                    )
                )

        return events
