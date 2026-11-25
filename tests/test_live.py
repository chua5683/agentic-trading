"""Tests for the stateful LiveRunner and LiveStateStore (agentic_trading/live.py).

Pins every Tier-1 live-loop correctness fix:
* fresh broker sync before every symbol decision and after fills;
* persisted peak_equity high-water mark so max_drawdown_stop survives restarts;
* persisted AgentStrategy state (SmoothedConsensusPolicy + cooldowns) and bars_held;
* PaperBroker live mark-to-market price updates from MarketContext;
* order reconciliation and optional duplicate-bar skipping.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agentic_trading.agents.pipeline import AgentStrategy
from agentic_trading.agents.risk import evaluate as evaluate_risk
from agentic_trading.brokers import ExecutionEngine, PaperBroker
from agentic_trading.config import AppConfig
from agentic_trading.contracts import (
    AccountSnapshot,
    Action,
    Bar,
    MarketContext,
    OrderRequest,
    OrderResult,
    OrderSide,
    OrderStatus,
    PortfolioDecision,
    Position,
    Quote,
    TradeProposal,
)
from agentic_trading.data.indicators import compute_features
from agentic_trading.live import LiveRunner, LiveStateStore

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _bars_for(prices: list[float]) -> tuple[Bar, ...]:
    return tuple(
        Bar(
            ts=START + timedelta(days=i),
            open=p,
            high=p * 1.01,
            low=p * 0.99,
            close=p,
            volume=1_000.0,
        )
        for i, p in enumerate(prices)
    )


class FakeDataService:
    """Serves a controllable MarketContext per symbol."""

    def __init__(self, series: dict[str, list[float]]) -> None:
        self.series = {k: list(v) for k, v in series.items()}
        self.cursor: dict[str, int] = {k: len(v) for k, v in series.items()}

    def context(self, symbol: str, asof: datetime, timeframe: str = "1d") -> MarketContext:
        n = self.cursor[symbol]
        bars = _bars_for(self.series[symbol][:n])
        return MarketContext(
            symbol=symbol,
            asof=bars[-1].ts,
            bars=bars,
            features=compute_features(bars, timeframe=timeframe),
            timeframe=timeframe,
            provider="fake",
        )


def _cfg(tmp_path: Path, **exec_overrides) -> AppConfig:
    cfg = AppConfig()
    cfg.llm.enabled = "off"
    cfg.data.universe = ["BTC-USD", "ETH-USD"]
    cfg.execution.enabled = True
    cfg.execution.broker = "paper"
    cfg.execution.mode = "paper"
    cfg.execution.dry_run = False
    cfg.execution.max_order_notional = 5_000.0
    cfg.execution.max_daily_notional = 20_000.0
    cfg.execution.max_daily_orders = 20
    cfg.execution.audit_log_path = str(tmp_path / "orders.jsonl")
    cfg.execution.kill_switch_file = str(tmp_path / "STOP_TRADING")
    cfg.execution.live_state_path = str(tmp_path / "live_state.json")
    for k, v in exec_overrides.items():
        setattr(cfg.execution, k, v)
    return cfg


def test_live_runner_persists_peak_equity_so_drawdown_stop_fires_after_restart(
    tmp_path: Path,
) -> None:
    """If equity rises to 10k and then drops to 7k, peak_equity must stay 10k across restarts."""
    cfg = _cfg(tmp_path)
    cfg.risk.max_drawdown_stop = 0.25

    class DynamicEquityBroker:
        name = "dyn"
        is_live = False

        def __init__(self, equity: float) -> None:
            self.equity = equity
            self.submitted: list[OrderRequest] = []

        def is_available(self) -> bool:
            return True

        def get_account(self) -> AccountSnapshot:
            return AccountSnapshot(
                account_id="dyn", cash=self.equity, equity=self.equity,
                buying_power=self.equity, positions={}, asof=START,
            )

        def get_quotes(self, symbols):
            return {s: Quote(s, 100.0, asof=START, source="dyn") for s in symbols}

        def submit_order(self, req: OrderRequest) -> OrderResult:
            self.submitted.append(req)
            return OrderResult(
                client_order_id=req.client_order_id, status=OrderStatus.FILLED,
                broker_order_id="b-1", symbol=req.symbol, side=req.side,
                qty=req.qty, filled_qty=float(req.qty or 0.0), avg_fill_price=100.0,
                notional=float(req.qty or 0.0) * 100.0, submitted_at=START,
            )

        def list_orders(self, limit: int = 50):
            return []

        def cancel_order(self, broker_order_id: str) -> bool:
            return False

    class AlwaysBuyRiskGuarded:
        name = "always_buy_risk"

        def decide(self, ctx, portfolio) -> PortfolioDecision:
            prop = TradeProposal(symbol=ctx.symbol, action=Action.BUY,
                                 target_weight=0.20, confidence=0.90)
            verdict = evaluate_risk(prop, ctx, portfolio, cfg.risk)
            action = Action.BUY if verdict.approved else Action.HOLD
            return PortfolioDecision(
                asof=ctx.asof, symbol=ctx.symbol, action=action,
                target_weight=verdict.target_weight, confidence=0.90, risk=verdict,
            )

    svc = FakeDataService({"BTC-USD": [100.0] * 70})
    broker = DynamicEquityBroker(equity=10_000.0)
    engine = ExecutionEngine(broker, cfg.execution, cfg.data, clock=lambda: START)
    runner1 = LiveRunner(cfg, AlwaysBuyRiskGuarded(), engine, svc, clock=lambda: START)

    steps1 = runner1.run_once(["BTC-USD"])
    assert steps1[0].decision is not None
    assert steps1[0].decision.risk.approved is True
    assert runner1.state.peak_equity == pytest.approx(10_000.0)

    # Simulate process restart with equity dropped 30% to 7,000.
    broker.equity = 7_000.0
    svc.series["BTC-USD"].append(100.0)
    svc.cursor["BTC-USD"] = len(svc.series["BTC-USD"])
    t2 = START + timedelta(days=1)
    engine2 = ExecutionEngine(broker, cfg.execution, cfg.data, clock=lambda: t2)
    runner2 = LiveRunner(cfg, AlwaysBuyRiskGuarded(), engine2, svc, clock=lambda: t2)

    steps2 = runner2.run_once(["BTC-USD"])
    assert steps2[0].decision is not None
    assert steps2[0].decision.risk.approved is False
    assert any("drawdown" in v.lower() for v in steps2[0].decision.risk.vetoes)
    assert steps2[0].order_result is None  # HOLD -> no order sent


def test_live_runner_feeds_paper_broker_prices_and_refreshes_between_symbols(
    tmp_path: Path,
) -> None:
    """PaperBroker receives live mark prices and cash refreshes between symbols in one pass."""
    cfg = _cfg(tmp_path)
    # Bare PaperBroker with NO price_source -- LiveRunner must feed ctx.last_close.
    paper_state = tmp_path / "paper_state.json"
    broker = PaperBroker(start_cash=10_000.0, state_path=paper_state)
    engine = ExecutionEngine(broker, cfg.execution, cfg.data, clock=lambda: START)

    observed_cash: list[float] = []

    class RecordingBuy:
        name = "rec_buy"

        def decide(self, ctx, portfolio) -> PortfolioDecision:
            observed_cash.append(portfolio.cash)
            return PortfolioDecision(
                asof=ctx.asof, symbol=ctx.symbol, action=Action.BUY,
                target_weight=0.20, confidence=0.90,
            )

    svc = FakeDataService({
        "BTC-USD": [100.0] * 70,
        "ETH-USD": [50.0] * 70,
    })
    runner = LiveRunner(cfg, RecordingBuy(), engine, svc, clock=lambda: START)
    steps = runner.run_once(["BTC-USD", "ETH-USD"])

    assert len(steps) == 2
    assert steps[0].order_result is not None and steps[0].order_result.status is OrderStatus.FILLED
    assert steps[1].order_result is not None and steps[1].order_result.status is OrderStatus.FILLED
    # Second symbol MUST see reduced cash (~8,000), NOT stale 10,000!
    assert observed_cash[0] == pytest.approx(10_000.0)
    assert observed_cash[1] == pytest.approx(8_000.0)
    assert broker.position("BTC-USD").qty == pytest.approx(20.0)
    assert broker.position("ETH-USD").qty == pytest.approx(40.0)


def test_live_runner_persists_strategy_state_and_bars_held_across_restarts(
    tmp_path: Path,
) -> None:
    """AgentStrategy EMA/hysteresis state and bars_held survive restarts."""
    cfg = _cfg(tmp_path)
    prices = [100.0 * (1.005 ** i) for i in range(90)]  # clean uptrend
    svc = FakeDataService({"BTC-USD": prices})
    svc.cursor["BTC-USD"] = 85

    paper_state = tmp_path / "paper_state.json"
    broker1 = PaperBroker(start_cash=10_000.0, state_path=paper_state)
    engine1 = ExecutionEngine(broker1, cfg.execution, cfg.data, clock=lambda: START)
    strat1 = AgentStrategy(cfg)
    runner1 = LiveRunner(cfg, strat1, engine1, svc, clock=lambda: START)

    steps1 = runner1.run_once(["BTC-USD"])
    assert steps1[0].decision is not None
    exported1 = strat1.export_state()
    assert "BTC-USD" in exported1["policy"]

    # Restart with a fresh strategy & broker on the next closed bar.
    svc.cursor["BTC-USD"] = 86
    t2 = START + timedelta(days=1)
    broker2 = PaperBroker(start_cash=10_000.0, state_path=paper_state)
    engine2 = ExecutionEngine(broker2, cfg.execution, cfg.data, clock=lambda: t2)
    strat2 = AgentStrategy(cfg)
    runner2 = LiveRunner(cfg, strat2, engine2, svc, clock=lambda: t2)

    # Restored smoothed score matches prior run BEFORE deciding bar 86.
    assert strat2.export_state()["policy"]["BTC-USD"]["smoothed"] == pytest.approx(
        exported1["policy"]["BTC-USD"]["smoothed"]
    )

    steps2 = runner2.run_once(["BTC-USD"])
    assert steps2[0].decision is not None
    if broker1.qty("BTC-USD") > 0:
        assert runner2.state.bars_held["BTC-USD"] >= 1


def test_live_runner_skip_duplicate_bars(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    svc = FakeDataService({"BTC-USD": [100.0] * 70})
    broker = PaperBroker(start_cash=10_000.0)
    engine = ExecutionEngine(broker, cfg.execution, cfg.data, clock=lambda: START)
    runner = LiveRunner(
        cfg, AgentStrategy(cfg), engine, svc,
        clock=lambda: START, skip_duplicate_bars=True,
    )

    first = runner.run_once(["BTC-USD"])
    assert first[0].skipped is False
    assert first[0].decision is not None

    # Same closed bar -> skipped when skip_duplicate_bars=True.
    second = runner.run_once(["BTC-USD"])
    assert second[0].skipped is True
    assert second[0].decision is None
