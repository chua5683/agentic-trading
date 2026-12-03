"""Leakage-free, bar-by-bar backtest replay.

Design rules, in priority order:

1. **No lookahead, structurally.**  The feature frame is computed exactly once
   for the whole series with the causal implementation in
   :mod:`agentic_trading.data.indicators`.  At bar ``i`` the strategy receives
   ``MarketContext(asof=bars[i].ts, bars=bars[: i + 1],
   features=latest_features(frame, i))`` -- a growing prefix whose newest bar is
   the decision bar.  There is no code path that hands the strategy a bar,
   feature or price from index ``> i``.  ``tests/test_backtest.py`` proves this
   with a recording strategy at every decision step.

2. **Explicit, boring execution.**  A decision made at bar ``i`` is filled at
   that bar's close, moved against us by ``slippage_bps``, with a
   ``fee_bps``-of-notional fee charged to cash.  Buys that cannot be funded are
   scaled down to available cash and the fill reason says so.  Positions are
   marked to market at every bar close, including during warm-up (flat cash),
   and the buy-and-hold benchmark pays the same costs.

3. **The strategy is a black box.**  The engine knows only
   :class:`agentic_trading.contracts.DecisionStrategy`, never mutates it, and
   executes ``decision.target_weight`` (the post-risk weight) as a target
   fraction of *pre-trade* equity.  It never interprets ``action`` or
   ``risk.vetoes``: the pipeline has already composed those into
   ``target_weight``.

Conventions worth knowing when reading a result:

* ``equity_curve`` and ``benchmark_curve`` have one point per input bar, in
  order.  During warm-up the book is flat, so those points equal
  ``initial_cash``.  The curve is marked *after* the bar's decision is filled,
  which means the first fill's costs are visible in the equity path.
* A trade is recorded only when a fill happens; ``|delta notional|`` below
  ``0.5%`` of equity is treated as HOLD to avoid churning on tiny weight
  changes.  One ``PortfolioDecision`` is recorded for every decided bar,
  whether or not it traded.
* ``started_at`` / ``finished_at`` are wall-clock UTC timestamps of the run,
  not market times; the traded period comes from the curves.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Sequence

from ..contracts import (
    BacktestConfig,
    BacktestResult,
    Bar,
    DecisionStrategy,
    ExternalSignal,
    MarketContext,
    PortfolioDecision,
    PortfolioState,
    Position,
    Trade,
)
from ..data.indicators import FeatureFrameAccessor, feature_frame
from .metrics import compute_metrics

__all__ = [
    "BacktestEngine",
    "SUPPORTED_BENCHMARKS",
    "SUPPORTED_TRADE_AT",
    "REBALANCE_EPSILON",
]

#: Treat |delta notional| below this fraction of equity as HOLD (0.5%).
REBALANCE_EPSILON = 0.005

#: Benchmark modes accepted by :meth:`BacktestEngine.run`.
SUPPORTED_BENCHMARKS = ("buy_and_hold", "cash")
SUPPORTED_TRADE_AT = ("close", "next_open")


def _signals_at_bar(
    sorted_signals: Sequence[ExternalSignal],
    asof: datetime,
    cursor: int,
    latest_by_key: dict[tuple[str, str, str], ExternalSignal],
) -> tuple[int, tuple[ExternalSignal, ...]]:
    """Advance causal signal pointer to ``asof`` (strictly ``sig.asof <= asof``)."""
    n = len(sorted_signals)
    while cursor < n and sorted_signals[cursor].asof <= asof:
        sig = sorted_signals[cursor]
        latest_by_key[(sig.source, sig.symbol, sig.metric)] = sig
        cursor += 1
    if not latest_by_key:
        return cursor, ()
    return cursor, tuple(latest_by_key.values())

#: Supported fill timing modes.
#: * ``"close"`` -- decision at bar ``i`` close fills at bar ``i`` close.
#: * ``"next_open"`` -- decision at bar ``i`` close fills at bar ``i + 1`` open.
SUPPORTED_TRADE_AT = ("close", "next_open")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _normalise_bars(bars: Sequence[Bar]) -> list[Bar]:
    """Validate, sort ascending by ts and dedupe (keeping the last duplicate).

    The engine dedupes itself *before* building the feature frame so that row
    ``i`` of the frame always corresponds to ``bars[i]``.  A silently misaligned
    frame would be a lookahead bug hiding as a data-cleaning detail.
    """
    items = list(bars)
    for index, bar in enumerate(items):
        if not isinstance(bar, Bar):
            raise TypeError(f"bars[{index}] is {type(bar).__name__}, expected contracts.Bar")
        if not (math.isfinite(bar.close) and bar.close > 0):
            raise ValueError(
                f"bars[{index}] has non-finite or non-positive close {bar.close!r}; "
                "clean the data before backtesting"
            )
    if len(items) < 2:
        return items
    ordered = sorted(items, key=lambda bar: bar.ts)
    deduped: list[Bar] = []
    for bar in ordered:
        if deduped and deduped[-1].ts == bar.ts:
            deduped[-1] = bar
        else:
            deduped.append(bar)
    return deduped


def _update_avg_price(
    side: str,
    avg_price: float,
    old_qty: float,
    new_qty: float,
    filled_qty: float,
    fill_price: float,
) -> float:
    """Position cost basis after a fill (long supported fully; short best-effort)."""
    if abs(new_qty) <= 1e-12:
        return 0.0
    if abs(old_qty) <= 1e-12:
        return fill_price
    if (old_qty > 0) != (new_qty > 0):      # flipped through zero
        return fill_price
    adding = abs(new_qty) > abs(old_qty)
    if not adding:                           # reducing an existing position
        return avg_price
    return (avg_price * abs(old_qty) + filled_qty * fill_price) / abs(new_qty)


def _update_bars_held(old_qty: float, new_qty: float, bars_held: int) -> int:
    """Reset holding counter on close, fresh open, or direction flip."""
    if abs(new_qty) <= 1e-12:
        return 0
    if abs(old_qty) <= 1e-12:
        return 0
    if (old_qty > 0) != (new_qty > 0):
        return 0
    return bars_held


def _open_price_for(bar: Bar) -> float:
    px = float(bar.open)
    if math.isfinite(px) and px > 0:
        return px
    return float(bar.close)


def _benchmark_mode(benchmark: str) -> str:
    name = (benchmark or "buy_and_hold").strip().lower().replace("-", "_")
    aliases = {"buy_and_hold": "buy_and_hold", "buyhold": "buy_and_hold",
               "bh": "buy_and_hold", "cash": "cash", "flat": "cash",
               "none": "cash", "no_benchmark": "cash"}
    if name not in aliases:
        raise ValueError(
            f"unknown benchmark {benchmark!r}; supported: {', '.join(SUPPORTED_BENCHMARKS)}"
        )
    return aliases[name]


def _buy_and_hold_curve(
    bars: Sequence[Bar],
    warmup_bars: int,
    initial_cash: float,
    fee_rate: float,
    slippage_rate: float,
    trade_at: str = "close",
) -> list[tuple[datetime, float]]:
    """Buy once at the first bar/price where the strategy can fill, then hold.

    * ``trade_at="close"``: buys at bar ``warmup_bars`` close.
    * ``trade_at="next_open"``: buys at bar ``warmup_bars + 1`` open (matching
      the first bar where a decision made at ``warmup_bars`` can actually fill).
    """
    curve: list[tuple[datetime, float]] = []
    cash = float(initial_cash)
    qty = 0.0
    bought = False
    entry_index = warmup_bars + 1 if trade_at == "next_open" else warmup_bars
    for i, bar in enumerate(bars):
        if i < entry_index:
            curve.append((bar.ts, cash))
            continue
        if not bought:
            ref_price = _open_price_for(bar) if trade_at == "next_open" else float(bar.close)
            price = ref_price * (1.0 + slippage_rate)
            if price > 0 and cash > 0:
                notional = cash / (1.0 + fee_rate)
                qty = notional / price
                cash -= notional * (1.0 + fee_rate)
                if abs(cash) < 1e-9:
                    cash = 0.0
                bought = True
        curve.append((bar.ts, cash + qty * bar.close))
    return curve


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class BacktestEngine:
    """Replay bars through any :class:`~agentic_trading.contracts.DecisionStrategy`."""

    #: Overridable class attribute so callers can tune the HOLD dead-band.
    rebalance_epsilon = REBALANCE_EPSILON

    def __init__(self, cfg: BacktestConfig):
        if not isinstance(cfg, BacktestConfig):
            raise TypeError(f"cfg must be contracts.BacktestConfig, got {type(cfg).__name__}")
        self.cfg = cfg

    # -- public API --------------------------------------------------------- #
    def run(
        self,
        bars: Sequence[Bar],
        strategy: DecisionStrategy,
        symbol: str,
        timeframe: str = "1d",
        periods_per_year: float = 365.0,
        risk_free_rate: float = 0.04,
        benchmark: str = "buy_and_hold",
        signals: Sequence[ExternalSignal] | None = None,
    ) -> BacktestResult:
        """Run the replay and return a fully populated :class:`BacktestResult`.

        Raises ``ValueError`` for an unsupported ``trade_at``/``benchmark`` or
        malformed bars; strategy exceptions propagate unchanged.
        """
        cfg = self.cfg
        if cfg.trade_at not in SUPPORTED_TRADE_AT:
            raise ValueError(
                f"unsupported trade_at={cfg.trade_at!r}; supported: {', '.join(SUPPORTED_TRADE_AT)}"
            )
        if not symbol:
            raise ValueError("symbol must be a non-empty string")
        benchmark_mode = _benchmark_mode(benchmark)

        started_at = datetime.now(timezone.utc)
        norm = _normalise_bars(bars)
        norm_tuple = tuple(norm)
        fee_rate = cfg.fee_bps / 1e4
        slippage_rate = cfg.slippage_bps / 1e4
        context_window = None if cfg.context_bars is None else int(cfg.context_bars)

        # Computed ONCE for the whole series.  FeatureFrameAccessor extracts a
        # single NumPy matrix so row lookups are O(1) without pandas iloc cost.
        frame = feature_frame(norm, timeframe=timeframe) if norm else None
        if norm and (frame is None or len(frame) != len(norm)):
            # Row i of the frame must correspond to bars[i]; a length mismatch
            # would silently shift features across bars (a lookahead bug).  Fail
            # loudly instead of producing a backtest that cannot be trusted.
            raise ValueError(
                "feature frame length "
                f"({0 if frame is None else len(frame)}) does not match bar count "
                f"({len(norm)}); refusing to run a potentially misaligned backtest"
            )
        features_accessor = FeatureFrameAccessor(frame)

        sorted_signals = sorted(signals or (), key=lambda s: s.asof)
        signal_cursor = 0
        latest_signals: dict[tuple[str, str, str], ExternalSignal] = {}

        equity_curve: list[tuple[datetime, float]] = []
        trades: list[Trade] = []
        decisions: list[PortfolioDecision] = []

        cash = float(cfg.initial_cash)
        qty = 0.0
        avg_price = 0.0
        bars_held = 0
        peak_equity = cash

        # Deferred order state (used when trade_at="next_open") and active
        # protective levels (used when intrabar_stops=True).
        pending_target: float | None = None
        pending_stops: tuple[float | None, float | None] | None = None
        active_stop_loss: float | None = None
        active_take_profit: float | None = None

        for i, bar in enumerate(norm_tuple):
            close = float(bar.close)
            open_px = _open_price_for(bar)
            stopped_out_this_bar = False

            # Advance causal signal cursor strictly <= bar.ts
            signal_cursor, bar_signals = _signals_at_bar(
                sorted_signals, bar.ts, signal_cursor, latest_signals
            )

            # --- 1. Fill any pending next_open order from bar i - 1 --------- #
            if pending_target is not None:
                equity_open = cash + qty * open_px
                peak_equity = max(peak_equity, equity_open)
                old_qty = qty
                cash, qty, avg_price, trade = self._fill(
                    symbol=symbol,
                    ts=bar.ts,
                    close=open_px,
                    cash=cash,
                    qty=qty,
                    avg_price=avg_price,
                    equity=equity_open,
                    target_weight=pending_target,
                    fee_rate=fee_rate,
                    slippage_rate=slippage_rate,
                )
                bars_held = _update_bars_held(old_qty, qty, bars_held)
                if trade is not None:
                    trades.append(trade)
                if abs(qty) > 1e-12 and pending_stops is not None:
                    active_stop_loss, active_take_profit = pending_stops
                elif abs(qty) <= 1e-12:
                    active_stop_loss, active_take_profit = None, None
                pending_target = None
                pending_stops = None

            # --- 2. Optional intrabar stop-loss / take-profit simulation ---- #
            if (
                cfg.intrabar_stops
                and abs(qty) > 1e-12
                and (active_stop_loss is not None or active_take_profit is not None)
            ):
                stop_trade = self._check_intrabar_stop(
                    symbol=symbol,
                    bar=bar,
                    open_px=open_px,
                    cash=cash,
                    qty=qty,
                    avg_price=avg_price,
                    stop_loss=active_stop_loss,
                    take_profit=active_take_profit,
                    fee_rate=fee_rate,
                    slippage_rate=slippage_rate,
                )
                if stop_trade is not None:
                    cash, qty, avg_price, trade = stop_trade
                    trades.append(trade)
                    bars_held = 0
                    active_stop_loss = None
                    active_take_profit = None
                    stopped_out_this_bar = True

            # --- 3. Warm-up: no context is built, no decision is taken. ----- #
            if i < cfg.warmup_bars:
                equity_curve.append((bar.ts, cash))
                continue

            if abs(qty) > 1e-12:
                bars_held += 1
            else:
                bars_held = 0

            equity_before = cash + qty * close
            peak_equity = max(peak_equity, equity_before)

            positions = (
                {symbol: Position(symbol=symbol, qty=qty, avg_price=avg_price, bars_held=bars_held)}
                if abs(qty) > 1e-12
                else {}
            )
            portfolio = PortfolioState(
                cash=cash,
                positions=positions,
                equity=equity_before,
                peak_equity=peak_equity,
                bar_index=i,
                last_prices={symbol: close},
            )

            # THE leakage boundary: immutable tuple slice ending strictly at bar i,
            # features are row i of the causal frame.  Nothing newer exists here.
            if context_window is None:
                visible_bars = norm_tuple[: i + 1]
            else:
                start_idx = max(0, i + 1 - context_window)
                visible_bars = norm_tuple[start_idx : i + 1]

            meta: dict[str, object] = {"bar_index": i}
            if stopped_out_this_bar:
                meta["stopped_out"] = True
            if abs(qty) > 1e-12:
                meta["bars_held"] = bars_held

            ctx = MarketContext(
                symbol=symbol,
                asof=bar.ts,
                bars=visible_bars,
                features=features_accessor.row(i),
                timeframe=timeframe,
                provider="backtest",
                meta=meta,
                signals=bar_signals,
            )

            decision = strategy.decide(ctx, portfolio)
            if not isinstance(decision, PortfolioDecision):
                raise TypeError(
                    f"strategy {getattr(strategy, 'name', strategy)!r} returned "
                    f"{type(decision).__name__}, expected contracts.PortfolioDecision"
                )
            decisions.append(decision)

            target_weight = self._target_weight(decision)
            decision_stops = self._extract_stops(decision)

            if cfg.trade_at == "close":
                old_qty = qty
                cash, qty, avg_price, trade = self._fill(
                    symbol=symbol,
                    ts=bar.ts,
                    close=close,
                    cash=cash,
                    qty=qty,
                    avg_price=avg_price,
                    equity=equity_before,
                    target_weight=target_weight,
                    fee_rate=fee_rate,
                    slippage_rate=slippage_rate,
                )
                bars_held = _update_bars_held(old_qty, qty, bars_held)
                if trade is not None:
                    trades.append(trade)
                if abs(qty) > 1e-12:
                    if decision_stops is not None:
                        active_stop_loss, active_take_profit = decision_stops
                else:
                    active_stop_loss, active_take_profit = None, None
                equity_after = cash + qty * close
                peak_equity = max(peak_equity, equity_after)
                equity_curve.append((bar.ts, equity_after))
            else:
                # next_open: defer fill to bar i + 1 open; mark bar i at close.
                pending_target = target_weight
                pending_stops = decision_stops
                equity_curve.append((bar.ts, equity_before))

        if benchmark_mode == "buy_and_hold":
            benchmark_curve = _buy_and_hold_curve(
                norm_tuple,
                cfg.warmup_bars,
                cfg.initial_cash,
                fee_rate,
                slippage_rate,
                trade_at=cfg.trade_at,
            )
        else:  # "cash": the strategy is measured against holding no risk at all.
            benchmark_curve = [(bar.ts, float(cfg.initial_cash)) for bar in norm_tuple]

        metric_eq = equity_curve[cfg.warmup_bars:] if cfg.exclude_warmup_from_metrics else equity_curve
        metric_bm = benchmark_curve[cfg.warmup_bars:] if cfg.exclude_warmup_from_metrics else benchmark_curve
        metrics = compute_metrics(
            equity_curve=metric_eq,
            benchmark_curve=metric_bm,
            trades=trades,
            decisions=decisions,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
        )

        return BacktestResult(
            symbol=symbol,
            timeframe=timeframe,
            initial_cash=cfg.initial_cash,
            equity_curve=equity_curve,
            benchmark_curve=benchmark_curve,
            trades=trades,
            decisions=decisions,
            metrics=metrics,
            config=cfg,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
        )

    # -- internals ---------------------------------------------------------- #
    @staticmethod
    def _extract_stops(decision: PortfolioDecision) -> tuple[float | None, float | None] | None:
        risk = decision.risk
        if risk is None:
            return None
        if not risk.approved:
            return None
        return (risk.stop_loss, risk.take_profit)

    def _check_intrabar_stop(
        self,
        *,
        symbol: str,
        bar: Bar,
        open_px: float,
        cash: float,
        qty: float,
        avg_price: float,
        stop_loss: float | None,
        take_profit: float | None,
        fee_rate: float,
        slippage_rate: float,
    ) -> tuple[float, float, float, Trade] | None:
        """Check bar high/low against active protective levels (conservative order).

        Stop-loss is checked before take-profit when both fall inside a single
        bar's range, and gap-through opens fill at ``open_px`` rather than an
        unreachable limit/stop price.
        """
        low = float(bar.low)
        high = float(bar.high)
        if not (math.isfinite(low) and math.isfinite(high)):
            return None

        trigger_price: float | None = None
        reason = ""
        if qty > 0:
            if stop_loss is not None and math.isfinite(stop_loss) and low <= stop_loss:
                trigger_price = min(open_px, float(stop_loss))
                reason = f"intrabar stop-loss @ {stop_loss:.4f}"
            elif take_profit is not None and math.isfinite(take_profit) and high >= take_profit:
                trigger_price = max(open_px, float(take_profit))
                reason = f"intrabar take-profit @ {take_profit:.4f}"
        else:
            if stop_loss is not None and math.isfinite(stop_loss) and high >= stop_loss:
                trigger_price = max(open_px, float(stop_loss))
                reason = f"intrabar stop-loss @ {stop_loss:.4f}"
            elif take_profit is not None and math.isfinite(take_profit) and low <= take_profit:
                trigger_price = min(open_px, float(take_profit))
                reason = f"intrabar take-profit @ {take_profit:.4f}"

        if trigger_price is None or not math.isfinite(trigger_price) or trigger_price <= 0:
            return None

        if qty > 0:
            side = "sell"
            fill_price = trigger_price * (1.0 - slippage_rate)
            filled_qty = qty
            notional = filled_qty * fill_price
            fee = notional * fee_rate
            new_cash = cash + notional - fee
        else:
            side = "buy"
            fill_price = trigger_price * (1.0 + slippage_rate)
            filled_qty = abs(qty)
            notional = filled_qty * fill_price
            fee = notional * fee_rate
            new_cash = cash - notional - fee

        trade = Trade(
            asof=bar.ts,
            symbol=symbol,
            side=side,
            qty=filled_qty,
            price=fill_price,
            fee=fee,
            equity_after=new_cash,
            target_weight=0.0,
            reason=reason,
        )
        return new_cash, 0.0, 0.0, trade

    def _target_weight(self, decision: PortfolioDecision) -> float:
        """Final target weight, clamped to what the config allows."""
        try:
            weight = float(decision.target_weight)
        except (TypeError, ValueError):
            weight = 0.0
        if not math.isfinite(weight):
            weight = 0.0
        if self.cfg.allow_short:
            return max(-1.0, min(1.0, weight))
        return max(0.0, min(1.0, weight))

    def _fill(
        self,
        *,
        symbol: str,
        ts: datetime,
        close: float,
        cash: float,
        qty: float,
        avg_price: float,
        equity: float,
        target_weight: float,
        fee_rate: float,
        slippage_rate: float,
        reason_prefix: str = "rebalance",
    ) -> tuple[float, float, float, Trade | None]:
        """Apply the target weight at ``close`` (close or next_open); return book + fill.

        Returns ``(cash, qty, avg_price, trade_or_None)``.  ``equity`` is the
        pre-trade mark used to size the order.
        """
        epsilon = max(self.rebalance_epsilon * max(equity, 0.0), 1e-9)
        target_notional = target_weight * max(equity, 0.0)
        delta = target_notional - qty * close
        if not math.isfinite(delta) or abs(delta) <= epsilon:
            return cash, qty, avg_price, None   # HOLD: too small to be worth costs

        side = "buy" if delta > 0 else "sell"
        fill_price = close * (1.0 + slippage_rate) if side == "buy" else close * (1.0 - slippage_rate)
        if not math.isfinite(fill_price) or fill_price <= 0:
            return cash, qty, avg_price, None
        reason = f"{reason_prefix} to {target_weight:.2%}"

        if side == "buy":
            filled_qty = delta / fill_price
            notional = filled_qty * fill_price
            max_notional = cash / (1.0 + fee_rate) if cash > 0 else 0.0
            if notional > max_notional:
                # Not enough cash for the full target: scale down and say so.
                notional = max(max_notional, 0.0)
                filled_qty = notional / fill_price
                reason += " (scaled to available cash)"
            if filled_qty <= 1e-12:
                return cash, qty, avg_price, None
            fee = notional * fee_rate
            cash -= notional + fee
            if -1e-6 < cash < 0.0:
                cash = 0.0
            new_qty = qty + filled_qty
        else:
            filled_qty = -delta / fill_price
            if not self.cfg.allow_short:
                filled_qty = min(filled_qty, max(qty, 0.0))
            if filled_qty <= 1e-12:
                return cash, qty, avg_price, None
            notional = filled_qty * fill_price
            fee = notional * fee_rate
            cash += notional - fee
            new_qty = qty - filled_qty
            if -1e-9 < new_qty <= 0.0:
                new_qty = 0.0
        if not math.isfinite(new_qty):
            return cash, qty, avg_price, None

        avg_price = _update_avg_price(side, avg_price, qty, new_qty, filled_qty, fill_price)
        equity_after = cash + new_qty * close
        trade = Trade(
            asof=ts,
            symbol=symbol,
            side=side,
            qty=filled_qty,
            price=fill_price,
            fee=fee,
            equity_after=equity_after,
            target_weight=target_weight,
            reason=reason,
        )
        return cash, new_qty, avg_price, trade
