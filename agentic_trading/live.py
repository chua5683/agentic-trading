"""Stateful live / paper trading loop runner.

Fixes the failure modes of a naive stateless loop:

1. **Fresh account state**: syncs from the broker before every symbol decision
   and after fills, so multi-symbol and multi-iteration loops never trade off
   stale cash or positions.
2. **True high-water mark**: tracks and persists ``peak_equity`` across
   iterations and process restarts so ``RiskConfig.max_drawdown_stop`` stays
   armed instead of silently resetting to current equity every bar.
3. **Strategy & holding-period persistence**: saves and restores
   ``AgentStrategy`` state (``SmoothedConsensusPolicy`` EMA + hysteresis +
   stop cooldowns) and per-symbol ``bars_held`` atomically on disk, so
   cron-style ``--once`` invocations and crash restarts match backtest state.
4. **Paper-broker mark-to-market**: feeds ``ctx.last_close`` into
   ``PaperBroker.set_price`` so paper quotes and account valuations work out
   of the box.
5. **Order reconciliation**: calls ``ExecutionEngine.reconcile_orders`` at the
   start of each iteration to settle ``UNKNOWN`` / ``PENDING`` orders.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .brokers.execution import ExecutionEngine
from .config import AppConfig
from .contracts import (
    AccountSnapshot,
    DecisionStrategy,
    OrderResult,
    OrderStatus,
    PortfolioDecision,
    PortfolioState,
    Position,
)

__all__ = ["LiveStateStore", "LiveStepResult", "LiveRunner"]

log = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _finite_pos(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) and num > 0 else None


@dataclass(frozen=True)
class LiveStepResult:
    """Outcome for one symbol inside a live-loop iteration."""

    symbol: str
    decision: PortfolioDecision | None
    order_result: OrderResult | None
    skipped: bool = False
    error: str | None = None


class LiveStateStore:
    """Atomic JSON persistence for live/paper loop state."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.peak_equity: float = 0.0
        self.bars_held: dict[str, int] = {}
        self.last_bar_ts: dict[str, str] = {}
        self.strategy_state: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("could not read live state %s: %s", self.path, exc)
            return
        if not isinstance(raw, dict):
            return
        peak = _finite_pos(raw.get("peak_equity"))
        if peak is not None:
            self.peak_equity = peak
        raw_held = raw.get("bars_held")
        if isinstance(raw_held, dict):
            self.bars_held = {
                str(k).upper(): max(0, int(v))
                for k, v in raw_held.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
        raw_ts = raw.get("last_bar_ts")
        if isinstance(raw_ts, dict):
            self.last_bar_ts = {
                str(k).upper(): str(v)
                for k, v in raw_ts.items()
                if isinstance(v, str) and v.strip()
            }
        raw_strategy = raw.get("strategy")
        if isinstance(raw_strategy, dict):
            self.strategy_state = dict(raw_strategy)

    def save(self) -> None:
        if self.path is None:
            return
        payload = {
            "peak_equity": float(self.peak_equity),
            "bars_held": dict(self.bars_held),
            "last_bar_ts": dict(self.last_bar_ts),
            "strategy": dict(self.strategy_state),
            "updated_at": _utcnow().isoformat(),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=self.path.name + ".",
                suffix=".tmp",
                dir=str(self.path.parent),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2, sort_keys=True)
                    handle.write("\n")
                os.replace(tmp_name, self.path)
            finally:
                if os.path.exists(tmp_name):
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        except OSError as exc:
            log.warning("could not persist live state %s: %s", self.path, exc)


class LiveRunner:
    """Coordinates market data, stateful strategy, and guarded execution."""

    def __init__(
        self,
        cfg: AppConfig,
        strategy: DecisionStrategy,
        engine: ExecutionEngine,
        data_service: Any,
        *,
        state_store: LiveStateStore | None = None,
        clock: Callable[[], datetime] | None = None,
        skip_duplicate_bars: bool = False,
    ) -> None:
        self.cfg = cfg
        self.strategy = strategy
        self.engine = engine
        self.data_service = data_service
        self._clock = clock
        self.skip_duplicate_bars = bool(skip_duplicate_bars)
        self.state = (
            state_store
            if state_store is not None
            else LiveStateStore(cfg.execution.live_state_path)
        )
        load_state = getattr(self.strategy, "load_state", None)
        if callable(load_state) and self.state.strategy_state:
            load_state(self.state.strategy_state)

    def _now(self) -> datetime:
        now = self._clock() if self._clock is not None else _utcnow()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return now

    def _update_paper_price(self, symbol: str, price: float) -> None:
        set_price = getattr(self.engine.broker, "set_price", None)
        if callable(set_price) and math.isfinite(price) and price > 0:
            try:
                set_price(symbol, price)
            except Exception as exc:  # noqa: BLE001
                log.debug("could not update paper price for %s: %s", symbol, exc)

    def _sync_account_and_peak(self) -> AccountSnapshot:
        account = self.engine.sync_from_broker()
        if math.isfinite(account.equity) and account.equity > self.state.peak_equity:
            self.state.peak_equity = float(account.equity)
        return account

    def run_once(self, symbols: Sequence[str] | None = None) -> list[LiveStepResult]:
        """Run one reconciled, state-persisted decision pass across ``symbols``."""
        targets = list(symbols or self.cfg.data.universe)
        asof = self._now()

        # Reconcile any PENDING/UNKNOWN broker orders before sizing new trades.
        self.engine.reconcile_orders()

        results: list[LiveStepResult] = []
        for raw_symbol in targets:
            symbol = str(raw_symbol).strip()
            sym_key = symbol.upper()
            try:
                ctx = self.data_service.context(
                    symbol, asof, timeframe=self.cfg.data.timeframe
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    LiveStepResult(
                        symbol=symbol,
                        decision=None,
                        order_result=None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue

            bar_ts_iso = ctx.last_bar.ts.isoformat() if ctx.bars else ctx.asof.isoformat()
            is_new_bar = self.state.last_bar_ts.get(sym_key) != bar_ts_iso
            if self.skip_duplicate_bars and not is_new_bar:
                results.append(
                    LiveStepResult(
                        symbol=symbol,
                        decision=None,
                        order_result=None,
                        skipped=True,
                    )
                )
                continue

            # Keep PaperBroker mark-to-market aligned with latest closed bar.
            self._update_paper_price(symbol, ctx.last_close)

            # Refresh account before EVERY symbol decision (never use stale book).
            account = self._sync_account_and_peak()

            # Update per-symbol bars_held for time-stop support.
            existing_pos = account.positions.get(symbol) or account.positions.get(sym_key)
            held_qty = float(existing_pos.qty) if existing_pos is not None else 0.0
            if abs(held_qty) > 1e-12:
                if is_new_bar:
                    self.state.bars_held[sym_key] = self.state.bars_held.get(sym_key, 0) + 1
            else:
                self.state.bars_held[sym_key] = 0

            positions_with_age: dict[str, Position] = {}
            for pos_sym, pos in account.positions.items():
                age = self.state.bars_held.get(pos_sym.upper(), pos.bars_held)
                positions_with_age[pos_sym] = replace(pos, bars_held=age)

            peak = max(self.state.peak_equity, float(account.equity))
            self.state.peak_equity = peak

            portfolio = PortfolioState(
                cash=float(account.cash),
                positions=positions_with_age,
                equity=float(account.equity),
                peak_equity=peak,
                last_prices={symbol: float(ctx.last_close)},
            )

            decision = self.strategy.decide(ctx, portfolio)
            order_result = self.engine.execute(decision)

            # Refresh account & holding state after any executed order so the
            # next symbol in this iteration sees updated cash/positions/peak.
            if order_result is not None and order_result.status in (
                OrderStatus.FILLED,
                OrderStatus.PARTIALLY_FILLED,
                OrderStatus.SUBMITTED,
            ):
                post_account = self._sync_account_and_peak()
                post_pos = post_account.positions.get(symbol) or post_account.positions.get(sym_key)
                post_qty = float(post_pos.qty) if post_pos is not None else 0.0
                if abs(post_qty) <= 1e-12 or abs(held_qty) <= 1e-12:
                    self.state.bars_held[sym_key] = 0

            self.state.last_bar_ts[sym_key] = bar_ts_iso
            export_state = getattr(self.strategy, "export_state", None)
            if callable(export_state):
                self.state.strategy_state = export_state()
            self.state.save()

            results.append(
                LiveStepResult(
                    symbol=symbol,
                    decision=decision,
                    order_result=order_result,
                )
            )
        return results
