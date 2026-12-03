"""Offline tests for Pillar 2: SignalProvider seam, SignalStore,
PolymarketProvider, PredictionMarketAnalyst, and zero-lookahead signal replay.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agentic_trading.agents.analysts import (
    ANALYSTS,
    PredictionMarketAnalyst,
    run_analysts,
)
from agentic_trading.agents.debate import run_debate, stance_weights
from agentic_trading.agents.pipeline import build_strategy
from agentic_trading.backtest.engine import BacktestEngine
from agentic_trading.config import AppConfig, SignalsConfig
from agentic_trading.contracts import (
    BacktestConfig,
    Bar,
    ExternalSignal,
    MarketContext,
    PortfolioDecision,
    SignalProvider,
)
from agentic_trading.data.polymarket import (
    CLOB_HISTORY_URL,
    GAMMA_MARKETS_URL,
    PolymarketProvider,
    binary_entropy,
    classify_market,
)
from agentic_trading.data.signals import SignalService, SignalStore

UTC = timezone.utc
T0 = datetime(2025, 6, 1, tzinfo=UTC)


def _fake_polymarket_transport(url: str, params, timeout_s: float):
    if url == GAMMA_MARKETS_URL:
        return [
            {
                "id": "m-btc-etf",
                "question": "Will Bitcoin reach above $120k this year?",
                "clobTokenIds": '["tok-btc-yes", "tok-btc-no"]',
                "liquidityNum": 250_000.0,
                "volumeNum": 1_500_000.0,
                "createdAt": (T0 - timedelta(days=30)).isoformat(),
                "endDate": (T0 + timedelta(days=60)).isoformat(),
                "outcomePrices": '["0.75", "0.25"]',
            },
            {
                "id": "m-recession",
                "question": "US recession in 2025?",
                "clobTokenIds": '["tok-rec-yes", "tok-rec-no"]',
                "liquidityNum": 500_000.0,
                "volumeNum": 3_000_000.0,
                "createdAt": (T0 - timedelta(days=30)).isoformat(),
                "endDate": (T0 + timedelta(days=90)).isoformat(),
                "outcomePrices": '["0.20", "0.80"]',
            },
            {
                "id": "m-fomc-soon",
                "question": "Fed FOMC decision next meeting?",
                "clobTokenIds": '["tok-fomc-yes", "tok-fomc-no"]',
                "liquidityNum": 300_000.0,
                "volumeNum": 1_200_000.0,
                "createdAt": (T0 - timedelta(days=10)).isoformat(),
                "endDate": (T0 + timedelta(days=2, hours=12)).isoformat(),
                "outcomePrices": '["0.50", "0.50"]',
            },
            {
                "id": "m-thin",
                "question": "Will Bitcoin reach $1M tomorrow?",
                "clobTokenIds": '["tok-thin"]',
                "liquidityNum": 50.0,  # below min_liquidity -> must be filtered out
                "createdAt": (T0 - timedelta(days=5)).isoformat(),
            },
            {
                "id": "m-future",
                "question": "Will Bitcoin reach $200k?",
                "clobTokenIds": '["tok-future"]',
                "liquidityNum": 500_000.0,
                "createdAt": (T0 + timedelta(days=30)).isoformat(),  # future market -> excluded
            },
        ]

    if url == CLOB_HISTORY_URL:
        tok = (params or {}).get("market")
        day_m1 = int((T0 - timedelta(days=1)).timestamp())
        day_0 = int(T0.timestamp())
        day_1 = int((T0 + timedelta(days=1)).timestamp())
        day_2 = int((T0 + timedelta(days=2)).timestamp())
        if tok == "tok-btc-yes":
            return {"history": [
                {"t": day_m1, "p": 0.55},
                {"t": day_0, "p": 0.65},
                {"t": day_1, "p": 0.78},
                {"t": day_2, "p": 0.80},
            ]}
        if tok == "tok-rec-yes":
            return {"history": [
                {"t": day_m1, "p": 0.15},
                {"t": day_0, "p": 0.18},
                {"t": day_1, "p": 0.20},
                {"t": day_2, "p": 0.52},  # tail-risk spike on day 2
            ]}
        if tok == "tok-fomc-yes":
            return {"history": [
                {"t": day_0, "p": 0.50},
                {"t": day_1, "p": 0.50},
                {"t": day_2, "p": 0.50},
            ]}
    return {}


def test_polymarket_helpers_and_classification() -> None:
    assert binary_entropy(0.5) == pytest.approx(1.0)
    assert binary_entropy(0.0) == pytest.approx(0.0)
    assert binary_entropy(1.0) == pytest.approx(0.0)

    rel, cat, pol = classify_market("Will Bitcoin reach above $150k?", "BTC-USD")
    assert rel is True and cat == "directional" and pol == 1.0

    rel2, cat2, pol2 = classify_market("Will USDT depeg before December?", "BTC-USD")
    assert rel2 is True and cat2 == "tail_risk" and pol2 == -1.0

    rel3, _, _ = classify_market("Who will win the World Cup?", "BTC-USD")
    assert rel3 is False


def test_polymarket_provider_discovers_filters_and_emits_causal_signals() -> None:
    cfg = SignalsConfig(enabled=True, polymarket_min_liquidity=10_000.0)
    provider = PolymarketProvider(cfg, http_get=_fake_polymarket_transport)
    assert isinstance(provider, SignalProvider)

    markets = provider.discover_markets("BTC-USD", asof_end=T0 + timedelta(days=2))
    ids = {m.market_id for m in markets}
    assert {"m-btc-etf", "m-recession", "m-fomc-soon"} == ids
    assert "m-thin" not in ids
    assert "m-future" not in ids

    signals = provider.fetch_signals("BTC-USD", T0, T0 + timedelta(days=2))
    assert signals
    metrics_seen = {s.metric for s in signals}
    assert {"directional_score", "tail_risk", "catalyst_uncertainty"} <= metrics_seen

    # Day 2 tail-risk spike must show up with value ~0.52 and positive delta_24h (+0.32).
    day2_tail = [s for s in signals if s.metric == "tail_risk" and s.asof == T0 + timedelta(days=2)]
    assert len(day2_tail) == 1
    assert day2_tail[0].value == pytest.approx(0.52)
    assert day2_tail[0].delta_24h == pytest.approx(0.32)


def test_signal_store_and_service_enforce_strict_causality(tmp_path: Path) -> None:
    cfg = SignalsConfig(enabled=True, cache_dir=str(tmp_path / "sig_cache"))
    provider = PolymarketProvider(cfg, http_get=_fake_polymarket_transport)
    svc = SignalService(cfg, providers=[provider], allow_network=True)

    # Fetch full window (persists to cache)
    all_sigs = svc.history("BTC-USD", T0, T0 + timedelta(days=2))
    assert len(all_sigs) >= 6

    # Offline query at T0 + 1d MUST NOT see the T0 + 2d tail-risk spike (0.52)!
    offline_svc = SignalService(cfg, providers=[PolymarketProvider(cfg, allow_network=False)],
                                allow_network=False)
    at_day1 = offline_svc.latest_at("BTC-USD", T0 + timedelta(days=1))
    tail_day1 = [s for s in at_day1 if s.metric == "tail_risk"]
    assert len(tail_day1) == 1
    assert tail_day1[0].value == pytest.approx(0.20)
    assert all(s.asof <= T0 + timedelta(days=1) for s in at_day1)


def test_prediction_market_analyst_and_debate_zero_weight_when_absent() -> None:
    assert "prediction_market" in ANALYSTS
    bars = tuple(
        Bar(ts=T0 + timedelta(days=i), open=100.0, high=101.0, low=99.0, close=100.0, volume=1000.0)
        for i in range(70)
    )
    analyst = PredictionMarketAnalyst()

    # 1) Bullish Polymarket directional odds + positive shock -> bullish stance.
    bull_ctx = MarketContext(
        symbol="BTC-USD",
        asof=bars[-1].ts,
        bars=bars,
        features={"close": 100.0},
        signals=(
            ExternalSignal("polymarket", "BTC-USD", "directional_score", 0.70, bars[-1].ts, delta_24h=0.12),
            ExternalSignal("polymarket", "BTC-USD", "tail_risk", 0.10, bars[-1].ts, delta_24h=0.0),
            ExternalSignal("polymarket", "BTC-USD", "catalyst_uncertainty", 0.25, bars[-1].ts),
        ),
    )
    bull_stance = analyst.assess(bull_ctx)
    assert bull_stance.label == "bullish"
    assert bull_stance.confidence > 0.5

    # 2) High tail risk + bearish shock -> bearish stance.
    bear_ctx = MarketContext(
        symbol="BTC-USD",
        asof=bars[-1].ts,
        bars=bars,
        features={"close": 100.0},
        signals=(
            ExternalSignal("polymarket", "BTC-USD", "directional_score", -0.50, bars[-1].ts, delta_24h=-0.15),
            ExternalSignal("polymarket", "BTC-USD", "tail_risk", 0.65, bars[-1].ts, delta_24h=0.20),
        ),
    )
    bear_stance = analyst.assess(bear_ctx)
    assert bear_stance.label == "bearish"

    # 3) Absent signals -> neutral AND debate assigns 0.0 weight so OHLCV isn't diluted.
    empty_ctx = MarketContext(symbol="BTC-USD", asof=bars[-1].ts, bars=bars, features={"close": 100.0})
    empty_stance = analyst.assess(empty_ctx)
    assert empty_stance.label == "neutral"
    weights = stance_weights([empty_stance], empty_ctx)
    assert weights == [0.0]


def test_backtest_engine_slices_polymarket_signals_causally() -> None:
    seen_tail_by_day: list[tuple[datetime, float | None]] = []

    class SignalSpy:
        name = "signal_spy"

        def decide(self, ctx, portfolio) -> PortfolioDecision:
            tails = ctx.signals_for(source="polymarket", metric="tail_risk")
            seen_tail_by_day.append((ctx.asof, tails[-1].value if tails else None))
            assert all(s.asof <= ctx.asof for s in ctx.signals), "future signal leaked!"
            return PortfolioDecision(ctx.asof, ctx.symbol, "hold", 0.0, 0.5)

    bars = [
        Bar(ts=T0 + timedelta(days=i), open=100.0, high=101.0, low=99.0, close=100.0 + i, volume=1000.0)
        for i in range(4)
    ]
    sigs = [
        ExternalSignal("polymarket", "BTC-USD", "tail_risk", 0.15, T0 + timedelta(days=1)),
        ExternalSignal("polymarket", "BTC-USD", "tail_risk", 0.60, T0 + timedelta(days=3)),
    ]
    BacktestEngine(BacktestConfig(warmup_bars=0)).run(bars, SignalSpy(), "BTC-USD", signals=sigs)
    assert [v for _, v in seen_tail_by_day] == [None, 0.15, 0.15, 0.60]
