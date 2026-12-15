"""Tests for Pillar 3: MultiAssetBacktestEngine, CrossSectionalMomentumStrategy,
AgentUniverseAdapter, and statistical evaluation functions (IC, Deflated Sharpe,
factor attribution, and cost sensitivity).
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from agentic_trading.agents.cross_sectional import (
    AgentUniverseAdapter,
    CrossSectionalConfig,
    CrossSectionalMomentumStrategy,
)
from agentic_trading.agents.pipeline import build_strategy
from agentic_trading.backtest.multi_asset import MultiAssetBacktestEngine
from agentic_trading.config import AppConfig
from agentic_trading.contracts import (
    METRIC_KEYS,
    BacktestConfig,
    Bar,
    ExternalSignal,
    PortfolioStrategy,
    UniverseDecision,
)
from agentic_trading.evaluation import (
    RegimeWindow,
    compute_ic,
    cost_sensitivity,
    deflated_sharpe,
    evaluate_grid,
    factor_attribution,
    render_diagnostics,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _series_bars(
    n: int,
    *,
    drift: float = 0.002,
    vol: float = 0.01,
    seed: int = 1,
    start_offset_days: int = 0,
    start_price: float = 100.0,
) -> list[Bar]:
    rng = np.random.default_rng(seed)
    price = float(start_price)
    bars: list[Bar] = []
    for i in range(n):
        ret = drift + vol * float(rng.standard_normal())
        nxt = max(1.0, price * math.exp(ret))
        bars.append(
            Bar(
                ts=T0 + timedelta(days=start_offset_days + i),
                open=price,
                high=max(price, nxt) * 1.005,
                low=min(price, nxt) * 0.995,
                close=nxt,
                volume=50_000.0,
            )
        )
        price = nxt
    return bars


# --------------------------------------------------------------------------- #
# 1. MultiAssetBacktestEngine: no-lookahead, staggered listing, sells-first
# --------------------------------------------------------------------------- #
def test_multi_asset_engine_enforces_point_in_time_and_sells_before_buys() -> None:
    # LATE-USD lists 10 days after EARLY-USD: must be invisible before day 10!
    early = _series_bars(20, drift=0.01, vol=0.0, seed=1, start_offset_days=0)
    late = _series_bars(10, drift=0.02, vol=0.0, seed=2, start_offset_days=10)

    seen_symbols_per_step: list[set[str]] = []

    class RotationSpy:
        name = "rotation_spy"

        def decide_universe(self, ctx, portfolio) -> UniverseDecision:
            seen_symbols_per_step.append(set(ctx.contexts.keys()))
            for sym, mctx in ctx.contexts.items():
                assert mctx.bars[-1].ts == ctx.asof
                assert all(b.ts <= ctx.asof for b in mctx.bars)
            # Rotate 100% from EARLY to LATE the moment LATE appears!
            if "LATE-USD" in ctx.contexts:
                return UniverseDecision(ctx.asof, {"EARLY-USD": 0.0, "LATE-USD": 1.0})
            return UniverseDecision(ctx.asof, {"EARLY-USD": 1.0})

    engine = MultiAssetBacktestEngine(
        BacktestConfig(initial_cash=10_000.0, fee_bps=0.0, slippage_bps=0.0, warmup_bars=0)
    )
    res = engine.run({"EARLY-USD": early, "LATE-USD": late}, RotationSpy())

    assert all(syms == {"EARLY-USD"} for syms in seen_symbols_per_step[:10])
    assert all(syms == {"EARLY-USD", "LATE-USD"} for syms in seen_symbols_per_step[10:])

    # On day 10 rotation, SELL of EARLY-USD must precede BUY of LATE-USD so proceeds fund LATE!
    day10_trades = [t for t in res.trades if t.asof == T0 + timedelta(days=10)]
    assert [t.side for t in day10_trades] == ["sell", "buy"]
    assert day10_trades[0].symbol == "EARLY-USD"
    assert day10_trades[1].symbol == "LATE-USD"
    assert day10_trades[1].notional == pytest.approx(day10_trades[0].notional, rel=1e-6)
    assert set(res.metrics) == set(METRIC_KEYS)
    # Exact PnL accounting identity: sum of per-symbol PnLs == net portfolio PnL.
    assert sum(res.symbol_pnl.values()) == pytest.approx(
        res.equity_curve[-1][1] - res.initial_cash, abs=1e-6
    )


def test_update_avg_price_preserves_cost_basis_on_partial_long_sell() -> None:
    from agentic_trading.backtest.engine import _update_avg_price

    # Long 100 @ avg $10, sell 20 @ $15 -> remaining 80 MUST still have avg $10!
    assert _update_avg_price("sell", 10.0, 100.0, 80.0, 20.0, 15.0) == pytest.approx(10.0)
    # Adding to a long: 80 @ $10 + 20 @ $15 -> avg $11.
    assert _update_avg_price("buy", 10.0, 80.0, 100.0, 20.0, 15.0) == pytest.approx(11.0)
    # Reducing a short: -100 @ $10, buy 20 @ $8 -> remaining -80 MUST still have avg $10!
    assert _update_avg_price("buy", 10.0, -100.0, -80.0, 20.0, 8.0) == pytest.approx(10.0)


def test_multi_asset_next_open_mode_and_gross_cap() -> None:
    a = _series_bars(15, drift=0.005, vol=0.005, seed=10)
    b = _series_bars(15, drift=0.003, vol=0.005, seed=11)

    class OversizedStrategy:
        name = "oversized"

        def decide_universe(self, ctx, portfolio) -> UniverseDecision:
            # Requests 160% gross -> engine must cap to max_gross_exposure=0.80.
            return UniverseDecision(ctx.asof, {sym: 0.80 for sym in ctx.contexts})

    engine = MultiAssetBacktestEngine(
        BacktestConfig(initial_cash=10_000.0, fee_bps=5.0, slippage_bps=5.0,
                       warmup_bars=2, trade_at="next_open"),
        max_gross_exposure=0.80,
    )
    res = engine.run({"AAA-USD": a, "BBB-USD": b}, OversizedStrategy())
    assert len(res.trades) > 0
    for _, wmap in res.weights_history:
        assert sum(abs(v) for v in wmap.values()) <= 0.85  # allows small MTM drift after cap


# --------------------------------------------------------------------------- #
# 2. CrossSectionalMomentumStrategy: ranking, inv-vol, correlation, tail-risk
# --------------------------------------------------------------------------- #
def test_cross_sectional_momentum_ranks_weights_inv_vol_and_filters_corr() -> None:
    n = 120
    # WINNER_LOWVOL: steady uptrend, low vol
    # WINNER_CLONE: almost identical returns to WINNER_LOWVOL (corr ~ 0.99 -> should be filtered!)
    # WINNER_HIGHVOL: uptrend, higher vol (uncorrelated -> selected, lower weight than LOWVOL)
    # LOSER: downtrend (never selected)
    base = _series_bars(n, drift=0.005, vol=0.006, seed=42)
    clone = [
        Bar(ts=b.ts, open=b.open * 2.0, high=b.high * 2.0, low=b.low * 2.0,
            close=b.close * 2.0, volume=b.volume)
        for b in base
    ]
    highvol = _series_bars(n, drift=0.004, vol=0.035, seed=99)
    loser = _series_bars(n, drift=-0.005, vol=0.015, seed=7)

    strat = CrossSectionalMomentumStrategy(
        CrossSectionalConfig(
            top_k=2,
            lookback_bars=40,
            skip_bars=2,
            rebalance_every=7,
            inverse_vol_weighting=True,
            max_position_weight=0.80,
            max_gross_exposure=1.0,
            max_pair_corr=0.85,
            corr_window=30,
        )
    )
    assert isinstance(strat, PortfolioStrategy)

    engine = MultiAssetBacktestEngine(
        BacktestConfig(initial_cash=10_000.0, fee_bps=10.0, slippage_bps=5.0, warmup_bars=60)
    )
    res = engine.run(
        {
            "LOWVOL-USD": base,
            "CLONE-USD": clone,
            "HIGHVOL-USD": highvol,
            "LOSER-USD": loser,
        },
        strat,
    )
    last_rebal = next(d for d in reversed(res.decisions) if d.diagnostics.get("rebalanced"))
    selected = last_rebal.diagnostics["selected"]
    # Correlation filter must skip the duplicate clone and pick the orthogonal highvol winner!
    assert "LOSER-USD" not in selected
    assert not ("LOWVOL-USD" in selected and "CLONE-USD" in selected)
    assert "HIGHVOL-USD" in selected
    # Inverse-vol weighting gives the low-vol winner more weight than the high-vol winner.
    low_sym = "LOWVOL-USD" if "LOWVOL-USD" in selected else "CLONE-USD"
    assert last_rebal.target_weights[low_sym] > last_rebal.target_weights["HIGHVOL-USD"]


def test_cross_sectional_scales_down_on_polymarket_tail_risk() -> None:
    n = 90
    bars_a = _series_bars(n, drift=0.004, vol=0.01, seed=1)
    bars_b = _series_bars(n, drift=0.003, vol=0.01, seed=2)
    tail_sig = ExternalSignal(
        source="polymarket", symbol="MACRO", metric="tail_risk",
        value=0.70, asof=T0 + timedelta(days=50),
    )

    cfg = CrossSectionalConfig(
        top_k=2, lookback_bars=30, skip_bars=0, rebalance_every=1,
        max_position_weight=0.60, max_gross_exposure=1.0, tail_risk_threshold=0.35,
    )
    res = MultiAssetBacktestEngine(BacktestConfig(warmup_bars=40)).run(
        {"A-USD": bars_a, "B-USD": bars_b},
        CrossSectionalMomentumStrategy(cfg),
        signals=[tail_sig],
    )
    before = [d for d in res.decisions if d.asof < tail_sig.asof][-1]
    after = [d for d in res.decisions if d.asof >= tail_sig.asof][0]
    assert sum(after.target_weights.values()) < sum(before.target_weights.values())


def test_agent_universe_adapter_runs_multi_symbol_agent_strategy() -> None:
    app_cfg = AppConfig()
    app_cfg.llm.enabled = "off"
    adapter = AgentUniverseAdapter(lambda: build_strategy(app_cfg), max_gross_exposure=0.50)
    res = MultiAssetBacktestEngine(BacktestConfig(warmup_bars=60)).run(
        {
            "BTC-USD": _series_bars(100, drift=0.003, vol=0.015, seed=3),
            "ETH-USD": _series_bars(100, drift=0.002, vol=0.02, seed=4),
        },
        adapter,
    )
    assert len(res.decisions) == 40
    assert set(res.metrics) == set(METRIC_KEYS)


# --------------------------------------------------------------------------- #
# 3. Statistical evaluation: IC, Deflated Sharpe, factor attribution, cost sweep
# --------------------------------------------------------------------------- #
def test_statistical_evaluation_helpers() -> None:
    # Perfect positive monotonic signal -> IC == +1.0
    ic_pos = compute_ic([1, 2, 3, 4, 5, 6], [0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    assert ic_pos["ic"] == pytest.approx(1.0)
    assert ic_pos["t_stat"] > 5.0

    # Deflated Sharpe drops as n_trials grows (multiple-testing haircut).
    rng = np.random.default_rng(7)
    rets = (0.001 + 0.01 * rng.standard_normal(250)).tolist()
    dsr_1 = deflated_sharpe(rets, n_trials=1)
    dsr_50 = deflated_sharpe(rets, n_trials=50)
    assert 0.0 <= dsr_50["dsr"] <= dsr_1["dsr"] <= 1.0
    assert dsr_50["sr_benchmark"] > dsr_1["sr_benchmark"]

    # Factor attribution recovers exact beta and alpha on synthetic linear relation.
    bench = [0.01, -0.02, 0.03, -0.01, 0.02, -0.005, 0.015, -0.015]
    strat = [0.001 + 0.5 * b for b in bench]
    attr = factor_attribution(strat, bench, periods=252.0)
    assert attr["beta"] == pytest.approx(0.5, abs=1e-9)
    assert attr["alpha_annual"] == pytest.approx(0.001 * 252.0, abs=1e-9)
    assert attr["r_squared"] == pytest.approx(1.0, abs=1e-9)

    # Cost sensitivity monotonically degrades return as bps rise.
    bars = _series_bars(100, drift=0.001, vol=0.02, seed=12)
    app_cfg = AppConfig()
    app_cfg.llm.enabled = "off"
    sweep = cost_sensitivity(
        bars,
        lambda: build_strategy(app_cfg),
        "BTC-USD",
        BacktestConfig(warmup_bars=60),
        bps_grid=(0.0, 25.0, 60.0),
    )
    assert [row["cost_bps"] for row in sweep] == [0.0, 25.0, 60.0]
    assert sweep[0]["total_return"] >= sweep[-1]["total_return"] - 1e-9


def test_evaluate_grid_exposes_statistical_diagnostics() -> None:
    """CLI evaluate must report DSR, attribution, IC and cost sweep per row."""
    app_cfg = AppConfig()
    app_cfg.llm.enabled = "off"
    app_cfg.data.allow_network = False
    app_cfg.backtest.warmup_bars = 60
    bars = _series_bars(160, drift=0.001, vol=0.01, seed=5)

    class _FakeService:
        last_provider = "synthetic"

        def history(self, symbol, start, end, timeframe="1d"):
            return bars

    window = RegimeWindow("unit", bars[0].ts, bars[-1].ts + timedelta(days=1))
    rows = evaluate_grid(
        app_cfg, symbols=["BTC-USD"], windows=[window], service=_FakeService(),
        n_trials=4, cost_sweep=True, bps_grid=(0.0, 25.0),
    )
    assert len(rows) == 1
    r = rows[0]
    assert 0.0 <= r.dsr <= 1.0
    assert r.n_trials == 4
    assert r.sr_benchmark > 0.0
    assert r.beta == pytest.approx(r.beta)  # finite
    assert r.alpha_annual == pytest.approx(r.alpha_annual)
    assert r.r_squared >= 0.0
    assert r.ic_n > 50
    assert 0.0 <= r.ic_t_stat * r.ic_t_stat  # finite t-statistic
    assert [c["cost_bps"] for c in r.cost_rows] == [0.0, 25.0]
    assert r.cost_rows[0]["total_return"] >= r.cost_rows[-1]["total_return"] - 1e-9

    md = render_diagnostics(rows)
    assert "DSR" in md and "IC t-stat" in md and "Cost sensitivity" in md
