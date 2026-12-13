"""Offline unit & integration tests for the Fast Execution & Microstructure Engine."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agentic_trading.cli import main as cli_main
from agentic_trading.config import AppConfig
from agentic_trading.contracts import Action, DebateResult, ExternalSignal, PortfolioDecision, RiskDecision, Stance
from agentic_trading.microstructure import (
    AvellanedaStoikovQuoter,
    CoinbaseL2Feed,
    FastExecutionLoop,
    HyperliquidL2Feed,
    L2Event,
    L2OrderBook,
    L2Recorder,
    L2ReplayEngine,
    L2SimConfig,
    MicrostructureFeatureEngine,
    OrderBookSnapshot,
    PriceLevel,
    QuoteConfig,
    SlowPlaneEnvelope,
    SyntheticL2Generator,
    TradePrint,
)
from agentic_trading.ui.server import TradingUIApp

UTC = timezone.utc
T0 = datetime(2026, 6, 1, 14, 0, 0, tzinfo=UTC)


# --------------------------------------------------------------------------- #
# 1. L2OrderBook & exact book-walk slippage
# --------------------------------------------------------------------------- #
def test_l2_orderbook_snapshot_deltas_and_walk_book() -> None:
    ob = L2OrderBook("BTC-USD", venue="test")
    snap = ob.apply_snapshot(
        bids=[(100.0, 2.0), (99.0, 5.0)],
        asks=[(101.0, 1.0), (102.0, 3.0)],
        ts=T0,
        sequence=1,
    )
    assert snap.best_bid == PriceLevel(100.0, 2.0)
    assert snap.best_ask == PriceLevel(101.0, 1.0)
    assert snap.mid_price == pytest.approx(100.5)

    # Aggressive buy of 3.0 walks 1.0 @ 101.0 + 2.0 @ 102.0 -> VWAP = 305 / 3 = 101.6667
    vwap, filled, impact_bps = ob.walk_book("buy", 3.0)
    assert filled == pytest.approx(3.0)
    assert vwap == pytest.approx((101.0 * 1.0 + 102.0 * 2.0) / 3.0)
    assert impact_bps == pytest.approx((vwap - 100.5) / 100.5 * 10_000.0)

    # Incremental delta deletes top ask -> new best ask is 102.0
    snap2 = ob.apply_delta("ask", 101.0, 0.0, ts=T0 + timedelta(seconds=1))
    assert snap2.best_ask == PriceLevel(102.0, 3.0)


# --------------------------------------------------------------------------- #
# 2. MicrostructureFeatureEngine: microprice, OFI, TFI, lead-lag
# --------------------------------------------------------------------------- #
def test_microstructure_features_microprice_ofi_and_lead_lag() -> None:
    eng = MicrostructureFeatureEngine()
    # Heavy bid size (9.0) vs light ask size (1.0) -> microprice skewed strongly toward ask!
    s1 = OrderBookSnapshot(
        symbol="BTC-USD", ts=T0,
        bids=(PriceLevel(100.0, 9.0), PriceLevel(99.5, 5.0)),
        asks=(PriceLevel(101.0, 1.0), PriceLevel(101.5, 5.0)),
    )
    f1 = eng.on_book(s1)
    assert f1 is not None
    # microprice = (100*1 + 101*9) / 10 = 100.9 (mid = 100.5)
    assert f1.microprice == pytest.approx(100.9)
    assert f1.microprice_bias_bps > 0
    assert f1.book_imbalance_l1 == pytest.approx(0.8)

    # Next tick: bid steps up & ask size shrinks -> strongly positive OFI!
    eng.update_leader_mid(101.5, T0 + timedelta(milliseconds=200))
    eng.on_trade(TradePrint("BTC-USD", T0 + timedelta(milliseconds=150), 101.0, 2.0, "buy"))
    s2 = OrderBookSnapshot(
        symbol="BTC-USD", ts=T0 + timedelta(milliseconds=300),
        bids=(PriceLevel(100.2, 10.0),),
        asks=(PriceLevel(101.0, 0.5),),
    )
    f2 = eng.on_book(s2)
    assert f2 is not None
    assert f2.ofi_1s > 0.8
    assert f2.trade_flow_imbalance == pytest.approx(1.0)
    assert f2.lead_lag_bps > 0


# --------------------------------------------------------------------------- #
# 3. Two-Plane Bridge (SlowPlaneEnvelope) & Avellaneda-Stoikov Quoter
# --------------------------------------------------------------------------- #
def test_slow_plane_envelope_bridges_polymarket_uncertainty_and_tail_risk() -> None:
    debate = DebateResult(
        bull=Stance("bull", "bullish", 0.8, "up"),
        bear=Stance("bear", "bearish", 0.1, "down"),
        consensus="bullish",
        net_score=0.60,
    )
    dec = PortfolioDecision(
        asof=T0, symbol="BTC-USD", action=Action.BUY, target_weight=0.25,
        confidence=0.80, debate=debate, risk=RiskDecision(approved=True, target_weight=0.25),
    )
    sigs = [
        ExternalSignal("polymarket", "BTC-USD", "catalyst_uncertainty", 0.80, T0),
        ExternalSignal("polymarket", "BTC-USD", "tail_risk", 0.50, T0),
    ]
    env = SlowPlaneEnvelope.from_decision(dec, sigs, tail_risk_halt_threshold=0.35)
    assert env.alpha_bias_bps > 0
    assert env.spread_multiplier >= 2.0
    assert env.halt_new_risk is True


def test_quoter_inventory_skew_post_only_and_halt_gates() -> None:
    eng = MicrostructureFeatureEngine()
    snap = OrderBookSnapshot(
        symbol="BTC-USD", ts=T0,
        bids=(PriceLevel(10_000.0, 5.0),),
        asks=(PriceLevel(10_002.0, 5.0),),
    )
    feats = eng.on_book(snap)
    assert feats is not None

    qtr = AvellanedaStoikovQuoter(QuoteConfig(
        base_half_spread_bps=4.0,
        order_size_notional=500.0,
        max_inventory_notional=2_000.0,
        tick_size=0.01,
        post_only=True,
    ))

    flat_q = qtr.quote(feats, inventory_qty=0.0)
    long_q = qtr.quote(feats, inventory_qty=0.15)   # +$1,500 long
    short_q = qtr.quote(feats, inventory_qty=-0.15) # -$1,500 short
    assert flat_q.bid_price is not None and flat_q.ask_price is not None
    # Post-only invariant: bid < best_ask and ask > best_bid
    assert flat_q.bid_price < feats.best_ask
    assert flat_q.ask_price > feats.best_bid
    # Inventory skew: long lowers reservation/quotes, short raises reservation/quotes
    assert long_q.reservation_price < flat_q.reservation_price < short_q.reservation_price

    # Max long inventory -> bid pulled (ask-only unwind)
    max_long = qtr.quote(feats, inventory_qty=0.25)  # $2,500 > $2,000 cap
    assert max_long.bid_price is None and max_long.ask_price is not None

    # Slow-plane halt on flat inventory -> both sides pulled!
    halt_env = SlowPlaneEnvelope(symbol="BTC-USD", asof=T0, halt_new_risk=True, reason="tail risk")
    halted_flat = qtr.quote(feats, inventory_qty=0.0, envelope=halt_env)
    assert halted_flat.bid_price is None and halted_flat.ask_price is None
    assert halted_flat.halted is True

    # Slow-plane halt on long inventory -> ask-only unwind!
    halted_long = qtr.quote(feats, inventory_qty=0.10, envelope=halt_env)
    assert halted_long.bid_price is None and halted_long.ask_price is not None
    assert halted_long.ask_qty <= 0.10 + 1e-9


# --------------------------------------------------------------------------- #
# 4. Latency-Aware L2ReplayEngine + Markouts + SyntheticL2Generator
# --------------------------------------------------------------------------- #
def test_l2_replay_engine_latency_pickoff_and_markouts() -> None:
    events = SyntheticL2Generator(
        symbol="BTC-USD", start_price=90_000.0, step_ms=500, seed=7
    ).generate(n_steps=250)

    res = L2ReplayEngine(
        L2SimConfig(initial_cash=10_000.0, maker_fee_bps=-0.5, latency_ms=25.0),
        QuoteConfig(base_half_spread_bps=3.5, order_size_notional=500.0, max_inventory_notional=3_000.0),
    ).run(events, symbol="BTC-USD")

    assert res.num_fills > 0
    assert res.quote_updates > 0
    # Negative maker fee earns net rebates!
    assert res.total_fees < 0.0
    assert res.max_inventory_notional <= 3_600.0  # bounded near cap
    assert len(res.equity_curve) == 250

    # Halted envelope from t=0 with flat book -> zero fills!
    halted = L2ReplayEngine().run(
        events,
        symbol="BTC-USD",
        initial_envelope=SlowPlaneEnvelope("BTC-USD", events[0].ts, halt_new_risk=True),
    )
    assert halted.num_fills == 0
    assert halted.ending_equity == pytest.approx(10_000.0)


def test_latency_causes_stale_quote_adverse_pickoff() -> None:
    # Quote at t=0 around $100; at t=50ms price jumps to $105 while cancel-replace
    # with 200ms latency is still in flight -> stale ask gets picked off!
    s0 = OrderBookSnapshot("BTC-USD", T0, (PriceLevel(99.9, 5.0),), (PriceLevel(100.1, 5.0),))
    # First book arrives at t=0, quote activates at t=200ms.
    # At t=300ms book is still ~$100; at t=350ms price jumps to $105 -> stale ask picked off!
    s1 = OrderBookSnapshot("BTC-USD", T0 + timedelta(milliseconds=300),
                           (PriceLevel(99.9, 5.0),), (PriceLevel(100.1, 5.0),))
    s2 = OrderBookSnapshot("BTC-USD", T0 + timedelta(milliseconds=350),
                           (PriceLevel(104.9, 5.0),), (PriceLevel(105.1, 5.0),))
    s3 = OrderBookSnapshot("BTC-USD", T0 + timedelta(seconds=2),
                           (PriceLevel(104.9, 5.0),), (PriceLevel(105.1, 5.0),))
    events = [
        L2Event(s0.ts, "book", book=s0),
        L2Event(s1.ts, "book", book=s1),
        L2Event(s2.ts, "book", book=s2),
        L2Event(s3.ts, "book", book=s3),
    ]
    res = L2ReplayEngine(
        L2SimConfig(initial_cash=10_000.0, maker_fee_bps=0.0, latency_ms=200.0),
        QuoteConfig(base_half_spread_bps=5.0, order_size_notional=1_000.0, tick_size=0.01),
    ).run(events, symbol="BTC-USD")
    assert res.num_fills == 1
    assert res.fills[0].side == "sell"
    # Sold stale ask near $100 while market jumped to $105 -> deeply negative +1s markout!
    assert res.markout_1s_bps < -400.0


# --------------------------------------------------------------------------- #
# 5. L2Recorder, Coinbase/Hyperliquid Feeds & Async Dead-Man's Switch
# --------------------------------------------------------------------------- #
def test_l2_recorder_roundtrip_and_feeds(tmp_path: Path) -> None:
    rec_path = tmp_path / "l2.jsonl"
    rec = L2Recorder(rec_path)
    snap = OrderBookSnapshot("BTC-USD", T0, (PriceLevel(100.0, 2.0),), (PriceLevel(100.5, 3.0),))
    tr = TradePrint("BTC-USD", T0 + timedelta(milliseconds=100), 100.5, 0.5, "buy")
    rec.record_snapshot(snap)
    rec.record_trade(tr)
    loaded = rec.load_events()
    assert len(loaded) == 2
    assert loaded[0].kind == "book" and loaded[1].kind == "trade"

    # Coinbase fake transport (verifies maker side -> aggressor inversion)
    def fake_cb(url, params, timeout):
        if "/book" in url:
            return {"sequence": 10, "bids": [["90000", "1.2", 1]], "asks": [["90010", "0.8", 1]]}
        return [{"time": T0.isoformat(), "price": "90010", "size": "0.2", "side": "sell"}]

    cb = CoinbaseL2Feed(http_get=fake_cb)
    cb_snap = cb.fetch_snapshot("BTC-USD")
    cb_trades = cb.fetch_trades("BTC-USD")
    assert cb_snap.best_bid == PriceLevel(90000.0, 1.2)
    assert cb_trades[0].side == "buy"  # maker was sell -> aggressor was buy!

    # Hyperliquid fake transport (L2 + funding rate)
    def fake_hl(url, payload, timeout):
        if payload["type"] == "l2Book":
            return {"time": int(T0.timestamp() * 1000), "levels": [
                [{"px": "90000", "sz": "2.0"}], [{"px": "90005", "sz": "1.5"}],
            ]}
        return [
            {"universe": [{"name": "BTC"}]},
            [{"funding": "0.00001", "openInterest": "12345.0", "markPx": "90002.5"}],
        ]

    hl = HyperliquidL2Feed(http_post=fake_hl)
    hl_snap = hl.fetch_snapshot("BTC-USD")
    funding = hl.fetch_funding_rate("BTC-USD")
    assert hl_snap.best_ask == PriceLevel(90005.0, 1.5)
    assert funding is not None and funding["funding_1h"] == pytest.approx(0.00001)


def test_async_fast_loop_dead_man_switch_on_stale_feed_and_kill_switch(tmp_path: Path) -> None:
    sent: list = []
    cancels: list[str] = []
    kill = tmp_path / "STOP_TRADING"

    async def on_quote(q):
        sent.append(q)

    async def on_cancel(reason: str):
        cancels.append(reason)

    now = T0 + timedelta(seconds=10)
    loop = FastExecutionLoop(
        AvellanedaStoikovQuoter(),
        quote_cb=on_quote,
        cancel_all_cb=on_cancel,
        kill_switch_file=kill,
        stale_feed_s=2.0,
        clock=lambda: now,
    )

    fresh_snap = OrderBookSnapshot("BTC-USD", now - timedelta(milliseconds=100),
                                   (PriceLevel(100.0, 5.0),), (PriceLevel(100.2, 5.0),))
    stale_snap = OrderBookSnapshot("BTC-USD", now - timedelta(seconds=8),
                                   (PriceLevel(100.0, 5.0),), (PriceLevel(100.2, 5.0),))

    async def scenario():
        # 1) Fresh tick quotes normally
        q = await loop.handle_event(L2Event(fresh_snap.ts, "book", book=fresh_snap))
        assert q is not None and len(sent) == 1
        # 2) Stale tick triggers Dead-Man's Switch cancel_all
        q_stale = await loop.handle_event(L2Event(stale_snap.ts, "book", book=stale_snap))
        assert q_stale is None and any("stale" in c for c in cancels)
        # 3) Kill switch file triggers immediate cancel_all even on fresh tick
        kill.write_text("STOP", encoding="utf-8")
        q_killed = await loop.handle_event(L2Event(fresh_snap.ts, "book", book=fresh_snap))
        assert q_killed is None and any("kill switch" in c for c in cancels)

    asyncio.run(scenario())
    assert loop.dead_man_triggers == 2


# --------------------------------------------------------------------------- #
# 6. CLI & UI endpoint smoke checks
# --------------------------------------------------------------------------- #
def test_fast_sim_cli_and_ui_endpoint(tmp_path: Path, capsys) -> None:
    rc = cli_main(["fast-sim", "--symbol", "BTC-USD", "--steps", "150"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Fast Microstructure Replay" in out
    assert "markout +1s / +10s / +60s" in out

    cfg = AppConfig()
    cfg.data.allow_network = False
    cfg.execution.audit_log_path = str(tmp_path / "orders.jsonl")
    app = TradingUIApp(cfg, default_offline=True)
    status, data = app.dispatch("POST", "/api/fast-sim", {
        "symbol": "BTC-USD",
        "steps": 150,
        "latency_ms": 25.0,
        "maker_fee_bps": -0.5,
    })
    assert status == 200
    assert "markout_1s_bps" in data["summary"]
    assert len(data["equity_curve"]) >= 50
