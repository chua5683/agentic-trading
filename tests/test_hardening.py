"""Tests for Pillar 1 hardening: state persistence, live loop fixes,
next_open & intrabar-stop backtesting, ATR stops, execution idempotency &
buying-power checks, Robinhood multi-asset/account fixes, and split adjustment.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agentic_trading.agents.pipeline import AgentStrategy, build_strategy
from agentic_trading.agents.risk import evaluate as evaluate_risk
from agentic_trading.backtest.engine import BacktestEngine
from agentic_trading.brokers.execution import ExecutionEngine
from agentic_trading.brokers.mcp_client import MCPClient
from agentic_trading.brokers.paper import PaperBroker
from agentic_trading.brokers.robinhood_mcp import RobinhoodMCPBroker, _parse_account
from agentic_trading.cli import main as cli_main
from agentic_trading.config import AppConfig, DataConfig, ExecutionConfig, RiskConfig
from agentic_trading.contracts import (
    AccountSnapshot,
    Action,
    BacktestConfig,
    Bar,
    ExternalSignal,
    MarketContext,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    PortfolioDecision,
    PortfolioState,
    Position,
    Quote,
    RiskDecision,
    TradeProposal,
)
from agentic_trading.data.indicators import periods_per_year_for_symbol
from agentic_trading.data.yahoo import YahooProvider
from agentic_trading.state import RuntimeStateStore

UTC = timezone.utc
T0 = datetime(2025, 1, 1, tzinfo=UTC)


def _bars(specs: list[tuple[float, float, float, float]]) -> list[Bar]:
    """Create daily bars from ``(open, high, low, close)`` tuples."""
    return [
        Bar(ts=T0 + timedelta(days=i), open=o, high=h, low=lo, close=c, volume=10_000.0)
        for i, (o, h, lo, c) in enumerate(specs)
    ]


# --------------------------------------------------------------------------- #
# 1. RuntimeStateStore & strategy state persistence
# --------------------------------------------------------------------------- #
def test_runtime_state_store_persists_peak_equity_watermarks_and_strategy(tmp_path: Path) -> None:
    db = tmp_path / "runtime.sqlite3"
    store1 = RuntimeStateStore(db)
    assert store1.get_peak_equity("acct-1") is None
    assert store1.update_peak_equity(10_000.0, "acct-1") == pytest.approx(10_000.0)
    assert store1.update_peak_equity(8_000.0, "acct-1") == pytest.approx(10_000.0)
    assert store1.update_peak_equity(12_500.0, "acct-1") == pytest.approx(12_500.0)

    store1.mark_bar_processed("BTC-USD", "1d", T0)
    store1.save_strategy_state("agentic_multi_agent", {"bars_held": {"BTC-USD": 4}})

    # Fresh instance simulating process restart.
    store2 = RuntimeStateStore(db)
    assert store2.get_peak_equity("acct-1") == pytest.approx(12_500.0)
    assert store2.get_last_bar_ts("BTC-USD", "1d") == T0.isoformat()
    assert store2.load_strategy_state("agentic_multi_agent")["bars_held"]["BTC-USD"] == 4


def test_strategy_export_load_state_and_bars_held_time_stop() -> None:
    cfg = AppConfig()
    cfg.llm.enabled = "off"
    cfg.risk.max_bars_hold = 3
    cfg.agents.min_bars_for_signals = 1

    strat = build_strategy(cfg)
    bars = _bars([(100, 101, 99, 100)] * 5)
    ctx = MarketContext(
        symbol="BTC-USD",
        asof=bars[-1].ts,
        bars=tuple(bars),
        features={"close": 100.0, "trend_up": 1.0, "above_sma50": 1.0, "above_sma200": 1.0,
                  "vol_20": 0.30, "atr_pct": 0.01},
    )
    held_portfolio = PortfolioState(
        cash=7_000.0,
        positions={"BTC-USD": Position("BTC-USD", 30.0, 100.0)},
        equity=10_000.0,
        peak_equity=10_000.0,
        last_prices={"BTC-USD": 100.0},
    )

    strat.decide(ctx, held_portfolio)
    strat.decide(ctx, held_portfolio)
    exported = strat.export_state()
    assert exported["bars_held"]["BTC-USD"] == 2

    # Simulate restart by loading state into a brand-new strategy instance.
    restored = build_strategy(cfg)
    restored.load_state(exported)
    dec3 = restored.decide(ctx, held_portfolio)
    # 3rd held bar hits max_bars_hold=3 -> risk forces exit to 0.
    assert dec3.target_weight == pytest.approx(0.0)
    assert dec3.risk is not None
    assert any("time stop" in a.lower() for a in dec3.risk.adjustments)


# --------------------------------------------------------------------------- #
# 2. ATR volatility-scaled stops & Polymarket tail-risk gate
# --------------------------------------------------------------------------- #
def test_atr_scaled_stop_loss_triggers_and_attaches_dynamic_level() -> None:
    bars = _bars([(100, 101, 99, 100)])
    # atr_14 = 2.0, atr_stop_mult = 2.5 -> 5.0% stop instead of 8.0%.
    ctx = MarketContext(symbol="BTC-USD", asof=bars[-1].ts, bars=tuple(bars),
                        features={"close": 100.0, "atr_14": 2.0})
    cfg = RiskConfig(stop_loss_pct=0.08, atr_stop_mult=2.5)

    # New entry gets stop at 95.0 (100 * (1 - 0.05)).
    entry = evaluate_risk(
        TradeProposal("BTC-USD", Action.BUY, 0.20, 0.90),
        ctx,
        PortfolioState(cash=10_000.0, positions={}, equity=10_000.0, peak_equity=10_000.0),
        cfg,
    )
    assert entry.approved is True
    assert entry.stop_loss == pytest.approx(95.0)

    # Existing long down -6% breaches 5% ATR stop even though fixed 8% wouldn't!
    down_bars = _bars([(94.0, 95.0, 93.0, 94.0)])
    down_ctx = MarketContext(symbol="BTC-USD", asof=down_bars[-1].ts, bars=tuple(down_bars),
                             features={"close": 94.0, "atr_14": 2.0})
    held = PortfolioState(
        cash=8_000.0,
        positions={"BTC-USD": Position("BTC-USD", 20.0, 100.0)},
        equity=9_880.0,
        peak_equity=10_000.0,
        last_prices={"BTC-USD": 94.0},
    )
    stopped = evaluate_risk(TradeProposal("BTC-USD", Action.HOLD, 0.20, 0.90), down_ctx, held, cfg)
    assert stopped.approved is True
    assert stopped.target_weight == pytest.approx(0.0)
    assert any("stop-loss" in a.lower() for a in stopped.adjustments)


def test_tail_risk_gate_blocks_new_exposure_but_allows_derisking() -> None:
    bars = _bars([(100, 101, 99, 100)])
    sig = ExternalSignal(source="polymarket", symbol="BTC-USD", metric="tail_risk",
                         value=0.45, asof=bars[-1].ts)
    ctx = MarketContext(symbol="BTC-USD", asof=bars[-1].ts, bars=tuple(bars),
                        features={"close": 100.0}, signals=(sig,))
    cfg = RiskConfig(max_tail_risk_prob=0.35)

    flat = PortfolioState(cash=10_000.0, positions={}, equity=10_000.0, peak_equity=10_000.0)
    blocked = evaluate_risk(TradeProposal("BTC-USD", Action.BUY, 0.25, 0.90), ctx, flat, cfg)
    assert blocked.approved is False
    assert blocked.target_weight == pytest.approx(0.0)
    assert any("tail-risk" in v.lower() for v in blocked.vetoes)

    held = PortfolioState(
        cash=7_500.0,
        positions={"BTC-USD": Position("BTC-USD", 25.0, 100.0)},
        equity=10_000.0,
        peak_equity=10_000.0,
        last_prices={"BTC-USD": 100.0},
    )
    derisk = evaluate_risk(TradeProposal("BTC-USD", Action.SELL, 0.0, 0.90), ctx, held, cfg)
    assert derisk.approved is True
    assert derisk.target_weight == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# 3. BacktestEngine: next_open, intrabar stops, warmup-excluded metrics
# --------------------------------------------------------------------------- #
def test_backtest_next_open_fills_at_next_bars_open() -> None:
    class BuyOnce:
        name = "buy_once"

        def decide(self, ctx, portfolio) -> PortfolioDecision:
            return PortfolioDecision(ctx.asof, ctx.symbol, Action.BUY, 1.0, 0.9)

    bars = _bars([
        (100.0, 102.0, 99.0, 100.0),   # bar 0: decide buy 100%
        (110.0, 112.0, 108.0, 110.0),  # bar 1: fills at open=110.0!
        (110.0, 122.0, 110.0, 121.0),  # bar 2: +10% from 110 -> 121
    ])
    cfg = BacktestConfig(initial_cash=1_000.0, fee_bps=0.0, slippage_bps=0.0,
                         warmup_bars=0, trade_at="next_open")
    res = BacktestEngine(cfg).run(bars, BuyOnce(), "TEST")
    assert len(res.trades) == 1
    assert res.trades[0].asof == bars[1].ts
    assert res.trades[0].price == pytest.approx(110.0)
    assert res.equity_curve[-1][1] == pytest.approx(1_000.0 * (121.0 / 110.0))


def test_backtest_intrabar_stop_loss_handles_gap_through() -> None:
    class LongWithStop:
        name = "long_with_stop"

        def decide(self, ctx, portfolio) -> PortfolioDecision:
            if len(ctx.bars) == 1:
                return PortfolioDecision(
                    ctx.asof, ctx.symbol, Action.BUY, 1.0, 0.9,
                    risk=RiskDecision(approved=True, target_weight=1.0, stop_loss=92.0),
                )
            return PortfolioDecision(
                ctx.asof, ctx.symbol, Action.HOLD, portfolio.weight(ctx.symbol), 0.9,
                risk=RiskDecision(approved=True, target_weight=portfolio.weight(ctx.symbol),
                                  stop_loss=92.0),
            )

    bars = _bars([
        (100.0, 101.0, 99.0, 100.0),  # enter @ 100, stop @ 92
        (88.0, 96.0, 87.0, 95.0),     # gaps down to open=88 below stop 92, recovers to close=95
    ])
    cfg = BacktestConfig(initial_cash=1_000.0, fee_bps=0.0, slippage_bps=0.0,
                         warmup_bars=0, intrabar_stops=True)
    res = BacktestEngine(cfg).run(bars, LongWithStop(), "GAP")
    assert len(res.trades) == 2
    assert res.trades[1].side == "sell"
    # Gap-through fill must happen at min(open=88, stop=92) == 88, NOT 92 or 95!
    assert res.trades[1].price == pytest.approx(88.0)
    assert "intrabar stop-loss" in res.trades[1].reason


def test_backtest_exclude_warmup_from_metrics_removes_flat_dilution() -> None:
    class AlwaysLong:
        name = "always_long"

        def decide(self, ctx, portfolio) -> PortfolioDecision:
            return PortfolioDecision(ctx.asof, ctx.symbol, Action.BUY, 1.0, 0.9)

    bars = _bars([(100.0 + i, 101.0 + i, 99.0 + i, 100.0 + i) for i in range(40)])
    with_warmup = BacktestEngine(
        BacktestConfig(warmup_bars=20, fee_bps=0.0, slippage_bps=0.0,
                       exclude_warmup_from_metrics=False)
    ).run(bars, AlwaysLong(), "W")
    without_warmup = BacktestEngine(
        BacktestConfig(warmup_bars=20, fee_bps=0.0, slippage_bps=0.0,
                       exclude_warmup_from_metrics=True)
    ).run(bars, AlwaysLong(), "W")

    assert with_warmup.metrics["num_bars"] == 40.0
    assert without_warmup.metrics["num_bars"] == 20.0
    assert without_warmup.metrics["exposure"] > with_warmup.metrics["exposure"]
    assert without_warmup.metrics["cagr"] > with_warmup.metrics["cagr"]


# --------------------------------------------------------------------------- #
# 4. ExecutionEngine: restart hydration, idempotency, buying power, limit collar
# --------------------------------------------------------------------------- #
def test_execution_engine_hydrates_daily_caps_and_blocks_duplicate_live_cid(tmp_path: Path) -> None:
    broker = PaperBroker(start_cash=10_000.0, price_source={"AAA": 100.0})
    cfg = ExecutionConfig(
        enabled=True, broker="paper", mode="paper", dry_run=False,
        symbol_allowlist=["AAA"], max_order_notional=500.0,
        max_daily_orders=2, max_daily_notional=1_000.0,
        audit_log_path=str(tmp_path / "orders.jsonl"),
        kill_switch_file=str(tmp_path / "STOP"),
    )
    dec1 = PortfolioDecision(T0, "AAA", Action.BUY, 0.05, 0.9, thesis="first")
    eng1 = ExecutionEngine(broker, cfg, clock=lambda: T0)
    r1 = eng1.execute(dec1)
    assert r1 is not None and r1.status is OrderStatus.FILLED

    # Simulate process restart with a fresh ExecutionEngine reading the same journal.
    eng2 = ExecutionEngine(broker, cfg, clock=lambda: T0)
    # 1) Retrying the exact same decision must be blocked by idempotency!
    dup = eng2.execute(dec1)
    assert dup is not None and dup.status is OrderStatus.REJECTED
    assert "duplicate client_order_id" in dup.message

    # 2) Hydrated orders_today=1 means only 1 more order is allowed today.
    dec2 = PortfolioDecision(T0 + timedelta(hours=1), "AAA", Action.BUY, 0.10, 0.9)
    r2 = eng2.execute(dec2)
    assert r2 is not None and r2.status is OrderStatus.FILLED
    dec3 = PortfolioDecision(T0 + timedelta(hours=2), "AAA", Action.BUY, 0.15, 0.9)
    r3 = eng2.execute(dec3)
    assert r3 is not None and r3.status is OrderStatus.REJECTED
    assert "max_daily_orders" in r3.message


def test_execution_engine_buying_power_check_and_limit_collar(tmp_path: Path) -> None:
    broker = PaperBroker(start_cash=200.0, price_source={"AAA": 100.0})
    cfg = ExecutionConfig(
        enabled=True, broker="paper", mode="paper", dry_run=False,
        symbol_allowlist=["AAA"], max_order_notional=500.0,
        max_daily_orders=5, max_daily_notional=2_000.0,
        limit_collar_bps=50.0,  # 0.5% marketable limit collar
        audit_log_path=str(tmp_path / "orders.jsonl"),
        kill_switch_file=str(tmp_path / "STOP"),
    )
    engine = ExecutionEngine(broker, cfg, clock=lambda: T0)
    # 100% of $200 equity -> $200 buy, collared at $100.50 LIMIT -> fills cleanly.
    res = engine.execute(PortfolioDecision(T0, "AAA", Action.BUY, 1.0, 0.9))
    assert res is not None and res.status is OrderStatus.FILLED
    ev = engine.journal.replay()[-1]
    assert ev["order"]["order_type"] == "limit"
    assert ev["order"]["limit_price"] == pytest.approx(100.5)

    # Now cash == 0; attempting another buy must be blocked BEFORE consuming quota!
    orders_before = engine.orders_today
    blocked = engine.execute(PortfolioDecision(T0 + timedelta(hours=1), "AAA", Action.BUY, 1.0, 0.9))
    # Since already at 100% weight, ask for a different symbol BBB with zero cash:
    cfg2 = ExecutionConfig(
        enabled=True, broker="paper", mode="paper", dry_run=False,
        symbol_allowlist=["AAA", "BBB"], max_order_notional=500.0,
        max_daily_orders=5, max_daily_notional=2_000.0,
        audit_log_path=str(tmp_path / "orders.jsonl"),
        kill_switch_file=str(tmp_path / "STOP"),
    )
    broker.set_price("BBB", 100.0)
    eng2 = ExecutionEngine(broker, cfg2, clock=lambda: T0)
    orders_before = eng2.orders_today
    res_bp = eng2.execute(PortfolioDecision(T0 + timedelta(hours=2), "BBB", Action.BUY, 0.5, 0.9))
    assert res_bp is not None and res_bp.status is OrderStatus.REJECTED
    assert "buying power" in res_bp.message.lower()
    assert eng2.orders_today == orders_before


# --------------------------------------------------------------------------- #
# 5. Robinhood multi-asset routing & multi-account parsing
# --------------------------------------------------------------------------- #
def test_robinhood_multi_account_selection_and_crypto_vs_equity_routing(monkeypatch) -> None:
    payload = {
        "accounts": [
            {"account_number": "INDIVIDUAL-1", "cash": 99_999.0, "equity": 99_999.0},
            {"account_number": "AGENTIC-2", "cash": 1_250.0, "equity": 2_500.0, "buying_power": 1_250.0},
        ]
    }
    snap = _parse_account(payload, account_id="AGENTIC-2")
    assert snap.account_id == "AGENTIC-2"
    assert snap.cash == pytest.approx(1_250.0)
    assert snap.equity == pytest.approx(2_500.0)

    called_tools: list[str] = []

    def transport(url, headers, req):
        method = req["method"]
        rid = req.get("id")
        if method == "initialize":
            return 200, {"Content-Type": "application/json"}, json.dumps({
                "jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2025-06-18"},
            })
        if method == "notifications/initialized":
            return 202, {}, ""
        if method == "tools/list":
            schema = {
                "type": "object",
                "properties": {"symbol": {"type": "string"}, "side": {"type": "string"},
                               "quantity": {"type": "number"}},
                "required": ["symbol", "side", "quantity"],
            }
            return 200, {"Content-Type": "application/json"}, json.dumps({
                "jsonrpc": "2.0", "id": rid,
                "result": {"tools": [
                    {"name": "place_equity_order", "description": "Place equity order", "inputSchema": schema},
                    {"name": "place_crypto_order", "description": "Place crypto order", "inputSchema": schema},
                ]},
            })
        if method == "tools/call":
            tname = req["params"]["name"]
            called_tools.append(tname)
            return 200, {"Content-Type": "application/json"}, json.dumps({
                "jsonrpc": "2.0", "id": rid,
                "result": {"content": [{"type": "text", "text": json.dumps({
                    "id": "ord-1", "status": "filled",
                })}]},
            })
        return 404, {}, ""

    monkeypatch.setenv("ROBINHOOD_MCP_ACCESS_TOKEN", "tok")
    cfg = ExecutionConfig(broker="robinhood")
    client = MCPClient(cfg.mcp_url, "tok", transport=transport)
    broker = RobinhoodMCPBroker(cfg, client=client, live=True)

    broker.submit_order(OrderRequest(symbol="AAPL", side=OrderSide.BUY, qty=1.0))
    broker.submit_order(OrderRequest(symbol="BTC-USD", side=OrderSide.BUY, qty=0.01))
    assert called_tools == ["place_equity_order", "place_crypto_order"]


# --------------------------------------------------------------------------- #
# 6. Yahoo split adjustment & asset-class annualisation
# --------------------------------------------------------------------------- #
def test_yahoo_split_adjustment_and_symbol_annualisation(monkeypatch) -> None:
    assert periods_per_year_for_symbol("BTC-USD", "1d") == 365.0
    assert periods_per_year_for_symbol("AAPL", "1d") == 252.0

    # Simulate a 10:1 stock split between day 0 (raw 1000, adj 100) and day 1 (raw 102, adj 102).
    fake_payload = {
        "chart": {
            "result": [{
                "timestamp": [int(T0.timestamp()), int((T0 + timedelta(days=1)).timestamp())],
                "indicators": {
                    "quote": [{
                        "open": [990.0, 100.0],
                        "high": [1010.0, 104.0],
                        "low": [980.0, 99.0],
                        "close": [1000.0, 102.0],
                        "volume": [100.0, 1000.0],
                    }],
                    "adjclose": [{"adjclose": [100.0, 102.0]}],
                },
            }]
        }
    }
    monkeypatch.setattr("agentic_trading.data.yahoo.request_json", lambda *a, **kw: fake_payload)
    bars = YahooProvider(DataConfig()).fetch_ohlcv("NVDA", T0, T0 + timedelta(days=3), "1d")
    assert len(bars) == 2
    assert bars[0].close == pytest.approx(100.0)
    assert bars[0].open == pytest.approx(99.0)
    assert bars[1].close == pytest.approx(102.0)


# --------------------------------------------------------------------------- #
# 7. CLI live loop: paper fill + bar deduplication across runs
# --------------------------------------------------------------------------- #
def test_cli_live_paper_dedupes_same_bar_and_persists_state(tmp_path: Path, capsys) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"""
data:
  allow_network: false
  provider_order: ["synthetic"]
  universe: ["BTC-USD"]
llm:
  enabled: "off"
execution:
  audit_log_path: "{tmp_path / 'orders.jsonl'}"
  kill_switch_file: "{tmp_path / 'STOP_TRADING'}"
  live_state_path: "{tmp_path / 'live_state.json'}"
  paper_state_path: "{tmp_path / 'paper_state.json'}"
""",
        encoding="utf-8",
    )
    rc1 = cli_main(["live", "--config", str(cfg_path), "--offline", "--paper", "--fill", "--once"])
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "BTC-USD" in out1
    assert "skipped" not in out1
    assert (tmp_path / "live_state.json").exists()

    # Second run on the exact same closed bar must skip re-evaluating strategy state.
    rc2 = cli_main(["live", "--config", str(cfg_path), "--offline", "--paper", "--fill", "--once"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "skipped" in out2
