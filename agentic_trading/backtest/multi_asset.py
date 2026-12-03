"""Leakage-free, multi-asset portfolio backtest engine.

Extends the single-asset engine's structural no-lookahead guarantees to a
universe of symbols:

* Each symbol's causal ``feature_frame`` is computed once; at timestamp ``t``,
  a symbol only enters :class:`UniverseContext` once it has at least one bar
  at or before ``t`` (point-in-time listing behaviour — future assets are
  invisible).
* Every symbol's ``MarketContext.bars`` is an immutable prefix strictly
  ``<= t``, and external signals are filtered strictly ``<= t``.
* On every rebalance timestamp, **sells execute before buys** so freed cash
  accurately funds new entries without phantom leverage.
* Supports both ``trade_at="close"`` and ``trade_at="next_open"``, explicit
  per-side fees + slippage, and an equal-weight universe benchmark paying the
  same costs.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Mapping, Sequence

from ..contracts import (
    BacktestConfig,
    Bar,
    ExternalSignal,
    MarketContext,
    MultiAssetBacktestResult,
    PortfolioState,
    PortfolioStrategy,
    Position,
    Trade,
    UniverseContext,
    UniverseDecision,
)
from ..data.indicators import feature_frame, latest_features, periods_per_year_for_symbol
from .engine import REBALANCE_EPSILON, SUPPORTED_TRADE_AT, _normalise_bars, _update_avg_price
from .metrics import compute_metrics

__all__ = ["MultiAssetBacktestEngine"]


class MultiAssetBacktestEngine:
    """Replay a universe of symbols through any :class:`PortfolioStrategy`."""

    rebalance_epsilon = REBALANCE_EPSILON

    def __init__(self, cfg: BacktestConfig, *, max_gross_exposure: float = 1.0) -> None:
        if not isinstance(cfg, BacktestConfig):
            raise TypeError(f"cfg must be contracts.BacktestConfig, got {type(cfg).__name__}")
        if max_gross_exposure <= 0:
            raise ValueError("max_gross_exposure must be > 0")
        self.cfg = cfg
        self.max_gross_exposure = float(max_gross_exposure)

    def run(
        self,
        bars_by_symbol: Mapping[str, Sequence[Bar]],
        strategy: PortfolioStrategy,
        timeframe: str = "1d",
        periods_per_year: float = 365.0,
        risk_free_rate: float = 0.04,
        signals: Sequence[ExternalSignal] | None = None,
    ) -> MultiAssetBacktestResult:
        """Run a multi-asset replay and return a :class:`MultiAssetBacktestResult`."""
        cfg = self.cfg
        if cfg.trade_at not in SUPPORTED_TRADE_AT:
            raise ValueError(
                f"unsupported trade_at={cfg.trade_at!r}; supported: {', '.join(SUPPORTED_TRADE_AT)}"
            )

        started_at = datetime.now(timezone.utc)
        norm_by_sym: dict[str, list[Bar]] = {}
        frames_by_sym: dict[str, object] = {}
        ts_to_idx: dict[str, dict[datetime, int]] = {}
        all_ts_set: set[datetime] = set()

        for raw_sym, raw_bars in (bars_by_symbol or {}).items():
            sym = str(raw_sym).strip().upper()
            if not sym:
                continue
            norm = _normalise_bars(raw_bars)
            if not norm:
                continue
            norm_by_sym[sym] = norm
            ppy = periods_per_year_for_symbol(sym, timeframe)
            frames_by_sym[sym] = feature_frame(norm, timeframe=timeframe, periods_per_year=ppy)
            ts_to_idx[sym] = {bar.ts: idx for idx, bar in enumerate(norm)}
            all_ts_set.update(bar.ts for bar in norm)

        symbols = sorted(norm_by_sym.keys())
        timeline = sorted(all_ts_set)
        fee_rate = cfg.fee_bps / 1e4
        slippage_rate = cfg.slippage_bps / 1e4

        if not timeline:
            empty_metrics = compute_metrics([], [], [], [], periods_per_year, risk_free_rate)
            return MultiAssetBacktestResult(
                symbols=symbols,
                timeframe=timeframe,
                initial_cash=cfg.initial_cash,
                equity_curve=[],
                benchmark_curve=[],
                trades=[],
                decisions=[],
                metrics=empty_metrics,
                config=cfg,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
            )

        sorted_signals = sorted(signals or (), key=lambda s: s.asof)
        sig_cursor = 0
        latest_signals: dict[tuple[str, str, str], ExternalSignal] = {}

        cash = float(cfg.initial_cash)
        qtys: dict[str, float] = {sym: 0.0 for sym in symbols}
        avg_prices: dict[str, float] = {sym: 0.0 for sym in symbols}
        symbol_cashflow: dict[str, float] = {sym: 0.0 for sym in symbols}
        last_close: dict[str, float] = {}
        visible_bars: dict[str, list[Bar]] = {sym: [] for sym in symbols}
        last_idx: dict[str, int] = {}

        peak_equity = cash
        equity_curve: list[tuple[datetime, float]] = []
        trades: list[Trade] = []
        decisions: list[UniverseDecision] = []
        weights_history: list[tuple[datetime, dict[str, float]]] = []
        pending_targets: dict[str, float] | None = None

        # Equal-weight benchmark state (rebalanced once on first post-warmup bar of each active set).
        bm_cash = float(cfg.initial_cash)
        bm_qtys: dict[str, float] = {}
        bm_initialised = False
        benchmark_curve: list[tuple[datetime, float]] = []

        for step_i, ts in enumerate(timeline):
            # Advance bars strictly at timestamp `ts`.
            open_prices_now: dict[str, float] = {}
            active_today: list[str] = []
            for sym in symbols:
                idx = ts_to_idx[sym].get(ts)
                if idx is not None:
                    bar = norm_by_sym[sym][idx]
                    visible_bars[sym].append(bar)
                    last_idx[sym] = idx
                    last_close[sym] = float(bar.close)
                    open_prices_now[sym] = (
                        float(bar.open) if math.isfinite(bar.open) and bar.open > 0 else float(bar.close)
                    )
                    active_today.append(sym)

            # Advance causal signal pointer strictly <= ts.
            while sig_cursor < len(sorted_signals) and sorted_signals[sig_cursor].asof <= ts:
                sig = sorted_signals[sig_cursor]
                latest_signals[(sig.source, sig.symbol, sig.metric)] = sig
                sig_cursor += 1
            step_signals = tuple(latest_signals.values())

            if step_i < cfg.warmup_bars:
                equity_curve.append((ts, cash))
                benchmark_curve.append((ts, bm_cash))
                continue

            # Equal-weight buy-and-hold benchmark across symbols available at first active bar.
            if not bm_initialised and active_today:
                per_sym_cash = bm_cash / len(active_today)
                spent = 0.0
                for sym in active_today:
                    px = last_close[sym] * (1.0 + slippage_rate)
                    if px > 0 and per_sym_cash > 0:
                        notional = per_sym_cash / (1.0 + fee_rate)
                        bm_qtys[sym] = notional / px
                        spent += notional * (1.0 + fee_rate)
                bm_cash = max(0.0, bm_cash - spent)
                bm_initialised = True

            # 1) Execute pending next_open orders if trade_at == "next_open".
            if cfg.trade_at == "next_open" and pending_targets is not None:
                mark_open = {
                    sym: open_prices_now.get(sym, last_close.get(sym, 0.0))
                    for sym in symbols if sym in last_close
                }
                eq_open = cash + sum(qtys[s] * mark_open.get(s, 0.0) for s in symbols)
                peak_equity = max(peak_equity, eq_open)
                cash, step_trades = self._rebalance(
                    ts=ts,
                    target_weights=pending_targets,
                    prices=mark_open,
                    tradable=set(active_today),
                    cash=cash,
                    qtys=qtys,
                    avg_prices=avg_prices,
                    symbol_cashflow=symbol_cashflow,
                    equity=eq_open,
                    fee_rate=fee_rate,
                    slippage_rate=slippage_rate,
                    reason_prefix="next_open rebalance",
                )
                trades.extend(step_trades)
                pending_targets = None

            # 2) Build point-in-time PortfolioState & UniverseContext at bar close.
            equity_before = cash + sum(qtys[s] * last_close.get(s, 0.0) for s in symbols)
            peak_equity = max(peak_equity, equity_before)

            positions = {
                sym: Position(symbol=sym, qty=qtys[sym], avg_price=avg_prices[sym])
                for sym in symbols
                if abs(qtys[sym]) > 1e-12
            }
            portfolio = PortfolioState(
                cash=cash,
                positions=positions,
                equity=equity_before,
                peak_equity=peak_equity,
                bar_index=step_i,
                last_prices=dict(last_close),
            )

            contexts: dict[str, MarketContext] = {}
            for sym in active_today:
                idx = last_idx[sym]
                sym_sigs = tuple(
                    s for s in step_signals if s.symbol in (sym, "MACRO")
                )
                contexts[sym] = MarketContext(
                    symbol=sym,
                    asof=ts,
                    bars=tuple(visible_bars[sym]),
                    features=latest_features(frames_by_sym[sym], idx),
                    timeframe=timeframe,
                    provider="backtest",
                    meta={"bar_index": step_i, "symbol_bar_index": idx},
                    signals=sym_sigs,
                )

            u_ctx = UniverseContext(
                asof=ts,
                contexts=contexts,
                timeframe=timeframe,
                signals=step_signals,
                meta={"bar_index": step_i, "active_symbols": len(contexts)},
            )

            u_decision = strategy.decide_universe(u_ctx, portfolio)
            if not isinstance(u_decision, UniverseDecision):
                raise TypeError(
                    f"strategy {getattr(strategy, 'name', strategy)!r} returned "
                    f"{type(u_decision).__name__}, expected contracts.UniverseDecision"
                )
            decisions.append(u_decision)

            clamped_targets = self._normalise_targets(u_decision.target_weights, symbols)

            if cfg.trade_at == "close":
                cash, step_trades = self._rebalance(
                    ts=ts,
                    target_weights=clamped_targets,
                    prices=last_close,
                    tradable=set(active_today),
                    cash=cash,
                    qtys=qtys,
                    avg_prices=avg_prices,
                    symbol_cashflow=symbol_cashflow,
                    equity=equity_before,
                    fee_rate=fee_rate,
                    slippage_rate=slippage_rate,
                )
                trades.extend(step_trades)
            else:
                pending_targets = clamped_targets

            equity_after = cash + sum(qtys[s] * last_close.get(s, 0.0) for s in symbols)
            peak_equity = max(peak_equity, equity_after)
            equity_curve.append((ts, equity_after))
            weights_history.append((
                ts,
                {
                    s: (qtys[s] * last_close.get(s, 0.0) / equity_after) if equity_after > 0 else 0.0
                    for s in symbols
                    if abs(qtys[s]) > 1e-12
                },
            ))

            bm_equity = bm_cash + sum(q * last_close.get(s, 0.0) for s, q in bm_qtys.items())
            benchmark_curve.append((ts, bm_equity))

        # Per-symbol exact total PnL: net cashflow + ending mark-to-market value.
        # Identity: sum(symbol_pnl.values()) == equity_curve[-1][1] - initial_cash.
        symbol_pnl = {
            sym: symbol_cashflow[sym] + qtys[sym] * last_close.get(sym, 0.0)
            for sym in symbols
        }

        flat_decisions = [
            d for ud in decisions for d in ud.decisions.values()
        ]
        metric_eq = equity_curve[cfg.warmup_bars:] if cfg.exclude_warmup_from_metrics else equity_curve
        metric_bm = benchmark_curve[cfg.warmup_bars:] if cfg.exclude_warmup_from_metrics else benchmark_curve
        metrics = compute_metrics(
            equity_curve=metric_eq,
            benchmark_curve=metric_bm,
            trades=trades,
            decisions=flat_decisions,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
        )
        # Override exposure with true multi-asset gross exposure (>0 when any symbol held).
        if weights_history:
            active_hist = (
                weights_history[cfg.warmup_bars:]
                if cfg.exclude_warmup_from_metrics and len(weights_history) > cfg.warmup_bars
                else weights_history
            )
            if active_hist:
                metrics["exposure"] = float(
                    sum(1 for _, wmap in active_hist if sum(abs(v) for v in wmap.values()) > 1e-6)
                    / len(active_hist)
                )
        metrics["num_decisions"] = float(len(decisions))

        return MultiAssetBacktestResult(
            symbols=symbols,
            timeframe=timeframe,
            initial_cash=cfg.initial_cash,
            equity_curve=equity_curve,
            benchmark_curve=benchmark_curve,
            trades=trades,
            decisions=decisions,
            metrics=metrics,
            weights_history=weights_history,
            symbol_pnl=symbol_pnl,
            config=cfg,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
        )

    def _normalise_targets(
        self,
        raw_targets: Mapping[str, float],
        symbols: Sequence[str],
    ) -> dict[str, float]:
        targets: dict[str, float] = {sym: 0.0 for sym in symbols}
        for sym, raw_w in (raw_targets or {}).items():
            key = str(sym).strip().upper()
            if key not in targets:
                continue
            try:
                w = float(raw_w)
            except (TypeError, ValueError):
                w = 0.0
            if not math.isfinite(w):
                w = 0.0
            if not self.cfg.allow_short:
                w = max(0.0, w)
            targets[key] = max(-1.0, min(1.0, w))

        gross = sum(abs(w) for w in targets.values())
        if gross > self.max_gross_exposure + 1e-12:
            scale = self.max_gross_exposure / gross
            targets = {sym: w * scale for sym, w in targets.items()}
        return targets

    def _rebalance(
        self,
        *,
        ts: datetime,
        target_weights: Mapping[str, float],
        prices: Mapping[str, float],
        tradable: set[str],
        cash: float,
        qtys: dict[str, float],
        avg_prices: dict[str, float],
        symbol_cashflow: dict[str, float],
        equity: float,
        fee_rate: float,
        slippage_rate: float,
        reason_prefix: str = "rebalance",
    ) -> tuple[float, list[Trade]]:
        """Execute sells first, then buys, so freed cash funds new entries."""
        epsilon = max(self.rebalance_epsilon * max(equity, 0.0), 1e-9)
        orders: list[tuple[str, float, float]] = []  # (symbol, delta_notional, target_weight)

        for sym, target_w in target_weights.items():
            if sym not in tradable:
                continue
            px = float(prices.get(sym, 0.0) or 0.0)
            if not math.isfinite(px) or px <= 0:
                continue
            cur_val = qtys[sym] * px
            desired_val = target_w * max(equity, 0.0)
            delta = desired_val - cur_val
            if math.isfinite(delta) and abs(delta) > epsilon:
                orders.append((sym, delta, target_w))

        # Sells first (delta < 0), then buys (delta > 0), deterministic symbol tie-break.
        orders.sort(key=lambda item: (0 if item[1] < 0 else 1, item[0]))

        step_trades: list[Trade] = []
        for sym, delta, target_w in orders:
            px = float(prices[sym])
            side = "buy" if delta > 0 else "sell"
            fill_price = px * (1.0 + slippage_rate) if side == "buy" else px * (1.0 - slippage_rate)
            if not math.isfinite(fill_price) or fill_price <= 0:
                continue
            reason = f"{reason_prefix} to {target_w:.2%}"
            old_qty = qtys[sym]

            if side == "buy":
                filled_qty = delta / fill_price
                notional = filled_qty * fill_price
                max_notional = cash / (1.0 + fee_rate) if cash > 0 else 0.0
                if notional > max_notional:
                    notional = max(max_notional, 0.0)
                    filled_qty = notional / fill_price
                    reason += " (scaled to available cash)"
                if filled_qty <= 1e-12:
                    continue
                fee = notional * fee_rate
                cash -= notional + fee
                symbol_cashflow[sym] -= notional + fee
                if -1e-6 < cash < 0.0:
                    cash = 0.0
                new_qty = old_qty + filled_qty
            else:
                filled_qty = -delta / fill_price
                if not self.cfg.allow_short:
                    filled_qty = min(filled_qty, max(old_qty, 0.0))
                if filled_qty <= 1e-12:
                    continue
                notional = filled_qty * fill_price
                fee = notional * fee_rate
                cash += notional - fee
                symbol_cashflow[sym] += notional - fee
                new_qty = old_qty - filled_qty
                if -1e-9 < new_qty <= 0.0:
                    new_qty = 0.0

            avg_prices[sym] = _update_avg_price(
                side, avg_prices[sym], old_qty, new_qty, filled_qty, fill_price
            )
            qtys[sym] = new_qty
            eq_now = cash + sum(qtys[s] * prices.get(s, 0.0) for s in qtys)
            step_trades.append(
                Trade(
                    asof=ts,
                    symbol=sym,
                    side=side,
                    qty=filled_qty,
                    price=fill_price,
                    fee=fee,
                    equity_after=eq_now,
                    target_weight=target_w,
                    reason=reason,
                )
            )
        return cash, step_trades
