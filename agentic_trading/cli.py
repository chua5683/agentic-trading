"""Command-line interface for AgenticTrading.

Subcommands
-----------
    doctor    check environment, config, data vendors and LLM availability
    backtest  run a leakage-free historical backtest and write reports
    analyze   produce one auditable decision for the latest bar
    broker    inspect the execution broker (paper or Robinhood MCP)
    live      run the decision -> risk -> execution loop (paper by default)

Safety: nothing here can place a real order unless ``execution.live_enabled()``
is true, which itself requires an explicit opt-in in both the config file and the
environment, plus the absence of a kill-switch file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import __version__
from .config import AppConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _parse_date(text: str | None) -> datetime | None:
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise SystemExit(f"error: cannot parse date {text!r} (expected YYYY-MM-DD)")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _load(args) -> AppConfig:
    cfg = AppConfig.load(args.config)
    if getattr(args, "offline", False):
        cfg.data.allow_network = False
        # Force the synthetic provider first: deterministic and network-free.
        order = [p for p in cfg.data.provider_order if p == "synthetic"] + \
                [p for p in cfg.data.provider_order if p != "synthetic"]
        cfg.data.provider_order = order
    if getattr(args, "timeframe", None):
        cfg.data.timeframe = args.timeframe
    return cfg


def _section(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m")


def _kv(key: str, value) -> None:
    print(f"  {key:<26} {value}")


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #
def cmd_doctor(args) -> int:
    cfg = _load(args)
    _section("AgenticTrading doctor")
    _kv("version", __version__)
    _kv("python", sys.version.split()[0])
    _kv("config", args.config or "(defaults)")
    _kv("repo", REPO_ROOT)

    ok = True

    _section("Data")
    _kv("allow_network", cfg.data.allow_network)
    _kv("provider_order", " -> ".join(cfg.data.provider_order))
    _kv("timeframe", cfg.data.timeframe)
    _kv("cache_dir", cfg.data.cache_dir)
    try:
        from .data.service import make_service
        svc = make_service(cfg)
        bars = svc.history(cfg.data.universe[0],
                           _utcnow() - timedelta(days=400), _utcnow())
        _kv("probe", f"{cfg.data.universe[0]}: {len(bars)} bars via {svc.last_provider}")
        if not bars:
            ok = False
    except Exception as exc:  # noqa: BLE001 - doctor must not crash
        _kv("probe", f"FAILED: {type(exc).__name__}: {exc}")
        ok = False

    _section("LLM")
    _kv("mode", cfg.llm.enabled)
    _kv("resolved", "enabled" if cfg.llm.resolved_enabled() else "disabled (deterministic mode)")
    _kv("model", cfg.llm.model)
    _kv("api_key_env", f"{cfg.llm.api_key_env}: {'set' if cfg.llm.api_key else 'not set'}")

    _section("Execution")
    _kv("enabled", cfg.execution.enabled)
    _kv("broker", cfg.execution.broker)
    _kv("mode", cfg.execution.mode)
    _kv("dry_run", cfg.execution.dry_run)
    _kv("live", "YES" if cfg.execution.live_enabled() else "no")
    for reason in cfg.execution.why_not_live():
        _kv("  gate", reason)
    _kv("max_order_notional", cfg.execution.max_order_notional)
    _kv("kill_switch", "ENGAGED" if cfg.execution.kill_switch_engaged() else "clear")

    _section("Robinhood MCP")
    _kv("url", cfg.execution.mcp_url)
    token = cfg.execution.mcp_access_token
    _kv("token_env", f"{cfg.execution.mcp_access_token_env}: {'set' if token else 'not set'}")
    if token:
        try:
            from .brokers import RobinhoodMCPBroker
            broker = RobinhoodMCPBroker(cfg.execution)
            _kv("available", broker.is_available())
            if getattr(broker, "tool_map", None):
                _kv("tool_map", json.dumps(broker.tool_map, indent=None))
        except Exception as exc:  # noqa: BLE001
            _kv("available", f"FAILED: {type(exc).__name__}: {exc}")

    _section("Verdict")
    print("  ready" if ok else "  degraded - see failures above")
    return 0 if ok else 1


def _fetch_optional_signals(cfg: AppConfig, symbol: str, start: datetime, end: datetime):
    if not getattr(cfg.signals, "enabled", False):
        return []
    from .data.signals import make_signal_service

    svc = make_signal_service(cfg.signals, allow_network=cfg.data.allow_network)
    return svc.history(symbol, start, end)


# --------------------------------------------------------------------------- #
# backtest
# --------------------------------------------------------------------------- #
def cmd_backtest(args) -> int:
    from .backtest.engine import BacktestEngine
    from .backtest.report import print_summary, save_report
    from .agents.pipeline import build_strategy

    cfg = _load(args)
    if getattr(args, "trade_at", None):
        cfg.backtest.trade_at = args.trade_at
    if getattr(args, "context_bars", None):
        cfg.backtest.context_bars = args.context_bars
    if getattr(args, "intrabar_stops", False):
        cfg.backtest.intrabar_stops = True
    if getattr(args, "exclude_warmup", False):
        cfg.backtest.exclude_warmup_from_metrics = True
    if getattr(args, "polymarket", False):
        cfg.signals.enabled = True
        if "prediction_market" not in cfg.agents.analyst_names:
            cfg.agents.analyst_names.append("prediction_market")
    start = _parse_date(args.start) or (_utcnow() - timedelta(days=730))
    end = _parse_date(args.end) or _utcnow()

    _section(f"Data: {args.symbol} {start.date()} -> {end.date()}")
    from .data.service import make_service
    svc = make_service(cfg)
    bars = svc.history(args.symbol, start, end, timeframe=cfg.data.timeframe)
    print(f"  {len(bars)} bars via {svc.last_provider}")
    if len(bars) < cfg.backtest.warmup_bars + 5:
        print(f"  error: need > {cfg.backtest.warmup_bars + 5} bars for warmup, got {len(bars)}")
        return 2

    signals = _fetch_optional_signals(cfg, args.symbol, start, end)
    if signals:
        print(f"  {len(signals)} causal external signal points loaded")

    strategy = build_strategy(cfg)
    engine = BacktestEngine(cfg.backtest.to_contract())
    _section(
        f"Backtest: strategy={strategy.name} mode={getattr(strategy, 'mode', '?')} "
        f"trade_at={cfg.backtest.trade_at}"
    )
    result = engine.run(
        bars, strategy, symbol=args.symbol, timeframe=cfg.data.timeframe,
        periods_per_year=cfg.backtest.periods_per_year,
        risk_free_rate=cfg.backtest.risk_free_rate,
        signals=signals,
    )
    print_summary(result)

    if args.out:
        paths = save_report(result, args.out)
        _section("Reports")
        for kind, path in paths.items():
            _kv(kind, path)
    return 0


# --------------------------------------------------------------------------- #
# analyze
# --------------------------------------------------------------------------- #
def cmd_analyze(args) -> int:
    from .agents.pipeline import build_strategy
    from .data.service import make_service
    from .contracts import PortfolioState

    cfg = _load(args)
    if getattr(args, "polymarket", False):
        cfg.signals.enabled = True
        if "prediction_market" not in cfg.agents.analyst_names:
            cfg.agents.analyst_names.append("prediction_market")
    asof = _parse_date(args.asof) or _utcnow()
    svc = make_service(cfg)
    signals = _fetch_optional_signals(cfg, args.symbol, asof - timedelta(days=14), asof)
    ctx = svc.context(args.symbol, asof, timeframe=cfg.data.timeframe, signals=signals)

    # Flat book: this is a research question, not a portfolio action.
    portfolio = PortfolioState(
        cash=cfg.backtest.initial_cash,
        positions={},
        equity=cfg.backtest.initial_cash,
        peak_equity=cfg.backtest.initial_cash,
        last_prices={args.symbol: ctx.last_close},
    )
    strategy = build_strategy(cfg)
    decision = strategy.decide(ctx, portfolio)

    if args.json:
        print(json.dumps(decision.to_dict(), indent=2))
        return 0

    _section(f"Decision: {decision.symbol} as of {decision.asof.date()}")
    _kv("mode", decision.mode)
    _kv("action", decision.action.value)
    _kv("target_weight", f"{decision.target_weight:.2%}")
    _kv("confidence", f"{decision.confidence:.2f}")
    _kv("data provider", ctx.provider)
    _kv("last close", ctx.last_close)

    if decision.analysis:
        _section("Analysts")
        for stance in decision.analysis:
            _kv(stance.agent, f"{stance.label:<8} {stance.confidence:.2f}  [{stance.source}]")
            if args.verbose:
                print(f"      {stance.rationale}")

    if decision.debate:
        _section("Research debate")
        _kv("consensus", decision.debate.consensus)
        _kv("net_score", f"{decision.debate.net_score:+.3f}")

    if decision.proposal:
        _section("Trader proposal")
        _kv("action", decision.proposal.action.value)
        _kv("target_weight", f"{decision.proposal.target_weight:.2%}")
        _kv("thesis", decision.proposal.thesis[:300])

    if decision.risk:
        _section("Deterministic risk gate")
        _kv("approved", decision.risk.approved)
        _kv("final_weight", f"{decision.risk.target_weight:.2%}")
        for v in decision.risk.vetoes:
            _kv("VETO", v)
        for a in decision.risk.adjustments:
            _kv("adjusted", a)
        if decision.risk.stop_loss:
            _kv("stop_loss", decision.risk.stop_loss)
        if decision.risk.take_profit:
            _kv("take_profit", decision.risk.take_profit)
    return 0


# --------------------------------------------------------------------------- #
# broker
# --------------------------------------------------------------------------- #
def cmd_broker(args) -> int:
    cfg = _load(args)
    from .brokers import build_broker
    broker = build_broker(cfg.execution, cfg.data)
    _section(f"Broker: {broker.name} (live={broker.is_live})")
    _kv("available", broker.is_available())
    if not broker.is_available():
        print("  hint: paper is always available; robinhood needs "
              f"{cfg.execution.mcp_access_token_env} and a connected MCP client")
        return 1
    try:
        account = broker.get_account()
        _section("Account")
        _kv("account_id", account.account_id)
        _kv("cash", f"{account.cash:,.2f}")
        _kv("equity", f"{account.equity:,.2f}")
        _kv("buying_power", f"{account.buying_power:,.2f}")
        if account.positions:
            _section("Positions")
            for sym, pos in account.positions.items():
                _kv(sym, f"qty={pos.qty:g} avg={pos.avg_price:,.2f}")
        quotes = broker.get_quotes(list(cfg.data.universe))
        _section("Quotes")
        for sym, q in quotes.items():
            _kv(sym, f"{q.price:,.2f} ({q.source})")
    except Exception as exc:  # noqa: BLE001
        print(f"  error: {type(exc).__name__}: {exc}")
        return 1
    finally:
        close = getattr(broker, "close", None)
        if callable(close):
            close()
    return 0


# --------------------------------------------------------------------------- #
# live (paper by default)
# --------------------------------------------------------------------------- #
def cmd_live(args) -> int:
    from .agents.pipeline import build_strategy
    from .brokers import ExecutionEngine, PaperBroker, build_broker
    from .data.service import make_service
    from .live import LiveRunner

    cfg = _load(args)
    if args.paper:
        cfg.execution.broker = "paper"
        cfg.execution.mode = "paper"
        cfg.execution.dry_run = not bool(getattr(args, "fill", False))
        cfg.execution.enabled = True
    if getattr(args, "polymarket", False):
        cfg.signals.enabled = True
        if "prediction_market" not in cfg.agents.analyst_names:
            cfg.agents.analyst_names.append("prediction_market")

    if cfg.execution.live_enabled():
        print("\033[31mLIVE TRADING ENABLED\033[0m - real orders can be placed.")
    else:
        _section("Live trading is NOT enabled; running in paper/preview")
        for reason in cfg.execution.why_not_live():
            _kv("gate", reason)
        effect = (
            "paper fills simulated and persisted"
            if (cfg.execution.broker == "paper" and not cfg.execution.dry_run)
            else "decisions and orders are journaled but never sent"
        )
        _kv("effect", effect)

    strategy = build_strategy(cfg)
    if (cfg.execution.broker or "paper").strip().lower() in ("paper", "sim", "simulated", ""):
        broker = PaperBroker(
            cfg=cfg.backtest.to_contract(),
            state_path=cfg.execution.paper_state_path or None,
        )
    else:
        broker = build_broker(cfg.execution, cfg.data)
    if not broker.is_available():
        print(f"error: broker {broker.name!r} unavailable")
        return 2
    engine = ExecutionEngine(broker, cfg.execution, cfg.data)
    svc = make_service(cfg)
    skip_dups = not bool(getattr(args, "force", False))
    runner = LiveRunner(
        cfg,
        strategy,
        engine,
        svc,
        skip_duplicate_bars=skip_dups,
    )

    iterations = 1 if args.once else args.max_iterations
    symbols = args.symbols or cfg.data.universe
    _section(f"Loop: {iterations} iteration(s), symbols={symbols}, broker={broker.name}")

    for i in range(iterations):
        steps = runner.run_once(symbols)
        for step in steps:
            if step.error:
                print(f"  [{step.symbol}] data error: {step.error}")
            elif step.skipped:
                print(f"  [{step.symbol}] skipped (already processed latest closed bar)")
            elif step.decision is not None:
                status = step.order_result.status.value if step.order_result else "no-op"
                print(f"  [{step.symbol}] {step.decision.action.value:<4} "
                      f"w={step.decision.target_weight:6.2%} "
                      f"conf={step.decision.confidence:.2f} -> {status}")
        if i + 1 < iterations:
            time.sleep(max(1, args.interval))
    return 0


# --------------------------------------------------------------------------- #
# portfolio-backtest (multi-asset)
# --------------------------------------------------------------------------- #
def cmd_portfolio_backtest(args) -> int:
    from .agents.cross_sectional import (
        AgentUniverseAdapter,
        CrossSectionalConfig,
        CrossSectionalMomentumStrategy,
    )
    from .agents.pipeline import build_strategy
    from .backtest.multi_asset import MultiAssetBacktestEngine
    from .data.service import make_service

    cfg = _load(args)
    if getattr(args, "trade_at", None):
        cfg.backtest.trade_at = args.trade_at
    if getattr(args, "exclude_warmup", False):
        cfg.backtest.exclude_warmup_from_metrics = True

    start = _parse_date(args.start) or (_utcnow() - timedelta(days=730))
    end = _parse_date(args.end) or _utcnow()
    symbols = args.symbols or cfg.data.universe

    svc = make_service(cfg)
    bars_by_sym = {}
    _section(f"Multi-asset data: {len(symbols)} symbol(s) {start.date()} -> {end.date()}")
    for sym in symbols:
        try:
            bars = svc.history(sym, start, end, timeframe=cfg.data.timeframe)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {sym}: {type(exc).__name__}: {exc}")
            continue
        if bars:
            bars_by_sym[sym] = bars
            print(f"  {sym:<10} {len(bars):>5} bars via {svc.last_provider}")

    if not bars_by_sym:
        print("  error: no symbols loaded")
        return 2

    if args.strategy == "agent":
        strategy = AgentUniverseAdapter(
            lambda: build_strategy(cfg),
            max_gross_exposure=args.max_gross,
        )
    else:
        strategy = CrossSectionalMomentumStrategy(
            CrossSectionalConfig(
                top_k=args.top_k,
                lookback_bars=args.lookback,
                skip_bars=args.skip,
                rebalance_every=args.rebalance_every,
                max_gross_exposure=args.max_gross,
            )
        )

    engine = MultiAssetBacktestEngine(
        cfg.backtest.to_contract(),
        max_gross_exposure=args.max_gross,
    )
    result = engine.run(
        bars_by_sym,
        strategy,
        timeframe=cfg.data.timeframe,
        periods_per_year=cfg.backtest.periods_per_year,
        risk_free_rate=cfg.backtest.risk_free_rate,
    )
    m = result.metrics
    _section(f"Portfolio backtest: {strategy.name} ({len(result.symbols)} symbols)")
    _kv("total_return", f"{m['total_return']:+.2%}  (equal-weight b&h {m['benchmark_total_return']:+.2%})")
    _kv("cagr", f"{m['cagr']:+.2%}  (excess {m['excess_return']:+.2%})")
    _kv("sharpe / sortino", f"{m['sharpe']:+.2f} / {m['sortino']:+.2f}")
    _kv("max_drawdown", f"{m['max_drawdown']:.2%}  (b&h {m['benchmark_max_drawdown']:.2%})")
    _kv("trades / exposure", f"{int(m['num_trades'])} / {m['exposure']:.1%}")
    if result.symbol_pnl:
        _section("Symbol PnL attribution")
        for sym, pnl in sorted(result.symbol_pnl.items(), key=lambda kv: kv[1], reverse=True):
            _kv(sym, f"{pnl:+,.2f}")
    return 0


# --------------------------------------------------------------------------- #
# evaluate (multi-regime)
# --------------------------------------------------------------------------- #
def cmd_evaluate(args) -> int:
    from .evaluation import (
        DEFAULT_WINDOWS, evaluate_grid, render_diagnostics, render_table,
    )

    cfg = _load(args)
    if getattr(args, "trade_at", None):
        cfg.backtest.trade_at = args.trade_at
    if getattr(args, "context_bars", None):
        cfg.backtest.context_bars = args.context_bars
    if getattr(args, "intrabar_stops", False):
        cfg.backtest.intrabar_stops = True
    symbols = args.symbols or cfg.data.universe
    n_trials = max(1, int(getattr(args, "n_trials", 1) or 1))
    cost_sweep = bool(getattr(args, "cost_sweep", False))
    bps_grid = tuple(getattr(args, "cost_bps", None) or (0.0, 10.0, 30.0, 60.0))
    _section(f"Multi-regime evaluation: {len(symbols)} symbol(s) x "
             f"{len(DEFAULT_WINDOWS)} windows (trade_at={cfg.backtest.trade_at}, "
             f"n_trials={n_trials}{', cost_sweep' if cost_sweep else ''})")
    rows = evaluate_grid(
        cfg, symbols=symbols, n_trials=n_trials,
        cost_sweep=cost_sweep, bps_grid=bps_grid,
    )
    title = f"{cfg.data.timeframe} bars ({cfg.backtest.trade_at})"
    report = (render_table(rows, title=title) + "\n"
              + render_diagnostics(rows, title=f"{title} — statistical diagnostics"))
    print()
    print(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        _section("Written")
        _kv("markdown", str(out))
    return 0


# --------------------------------------------------------------------------- #
# fast-sim (L2 microstructure & passive market-making replay)
# --------------------------------------------------------------------------- #
def cmd_fast_sim(args) -> int:
    from .microstructure import (
        L2Recorder,
        L2ReplayEngine,
        L2SimConfig,
        QuoteConfig,
        SlowPlaneEnvelope,
        SyntheticL2Generator,
    )

    symbol = str(args.symbol or "BTC-USD").strip().upper()
    if args.l2_file:
        events = L2Recorder(args.l2_file).load_events()
        source = args.l2_file
    else:
        events = SyntheticL2Generator(
            symbol=symbol,
            vol_annual=args.vol,
            half_spread_bps=args.book_spread,
            informed_jump_prob=args.jump_prob,
            seed=args.seed,
        ).generate(n_steps=args.steps)
        source = f"synthetic_l2 ({args.steps} ticks)"

    if not events:
        print("error: no L2 events loaded")
        return 2

    sim_cfg = L2SimConfig(
        initial_cash=args.cash,
        maker_fee_bps=args.maker_fee_bps,
        latency_ms=args.latency_ms,
    )
    quote_cfg = QuoteConfig(
        base_half_spread_bps=args.half_spread,
        risk_aversion_gamma=args.gamma,
        ofi_alpha_bps=args.ofi_bps,
        order_size_notional=args.order_size,
        max_inventory_notional=args.max_inventory,
    )
    envelope = SlowPlaneEnvelope(
        symbol=symbol,
        asof=events[0].ts,
        alpha_bias_bps=args.alpha_bias,
        spread_multiplier=args.spread_mult,
        max_inventory_notional=args.max_inventory,
        halt_new_risk=bool(args.halt),
        reason="cli fast-sim envelope",
    )
    res = L2ReplayEngine(sim_cfg, quote_cfg).run(
        events, symbol=symbol, initial_envelope=envelope
    )
    _section(f"Fast Microstructure Replay: {symbol} ({source})")
    _kv("ending_equity", f"${res.ending_equity:,.2f}  (PnL {res.total_pnl:+,.2f})")
    _kv("realised / unrealised", f"${res.realized_pnl:+,.2f} / ${res.unrealized_pnl:+,.2f}")
    _kv("fees (+cost / -rebate)", f"${res.total_fees:+,.2f}  (volume ${res.volume_traded:,.0f})")
    _kv("fills / quote_updates", f"{res.num_fills} / {res.quote_updates}")
    _kv("avg_spread_capture", f"{res.avg_spread_capture_bps:+.2f} bps")
    _kv("markout +1s / +10s / +60s",
        f"{res.markout_1s_bps:+.2f} / {res.markout_10s_bps:+.2f} / {res.markout_60s_bps:+.2f} bps")
    _kv("max_inventory / maxDD", f"${res.max_inventory_notional:,.0f} / {res.max_drawdown:.2%}")
    return 0


# --------------------------------------------------------------------------- #
# ui (interactive local workbench)
# --------------------------------------------------------------------------- #
def cmd_ui(args) -> int:
    from .ui.server import serve_ui

    cfg = _load(args)
    return serve_ui(
        cfg,
        host=args.host,
        port=args.port,
        offline=bool(getattr(args, "offline", False)),
        open_browser=not bool(getattr(args, "no_browser", False)),
    )


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agentic-trading",
        description="AgenticTrading - multi-agent trading with deterministic risk gates.",
    )
    p.add_argument("--version", action="version", version=f"agentic-trading {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"),
                        help="path to YAML config")
        sp.add_argument("--offline", action="store_true",
                        help="never touch the network; use the synthetic provider")
        sp.add_argument("--timeframe", choices=["15m", "1h", "1d"], default=None)

    sp = sub.add_parser("doctor", help="check environment and connectivity")
    common(sp)
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("backtest", help="run a leakage-free backtest")
    common(sp)
    sp.add_argument("--symbol", required=True)
    sp.add_argument("--start", default=None)
    sp.add_argument("--end", default=None)
    sp.add_argument("--out", default=None, help="report output directory")
    sp.add_argument("--trade-at", choices=["close", "next_open"], default=None,
                    help="fill timing: decision bar close or next bar open")
    sp.add_argument("--context-bars", type=int, default=None,
                    help="cap bars passed in MarketContext to a sliding window")
    sp.add_argument("--intrabar-stops", action="store_true",
                    help="simulate intrabar stop-loss / take-profit against bar low/high")
    sp.add_argument("--exclude-warmup", action="store_true",
                    help="exclude flat warmup bars from reported metrics")
    sp.add_argument("--polymarket", action="store_true",
                    help="attach causal Polymarket prediction-market signals")
    sp.set_defaults(func=cmd_backtest)

    sp = sub.add_parser("portfolio-backtest", help="run a multi-asset portfolio backtest")
    common(sp)
    sp.add_argument("--symbols", nargs="+", default=None)
    sp.add_argument("--start", default=None)
    sp.add_argument("--end", default=None)
    sp.add_argument("--strategy", choices=["xsec", "agent"], default="xsec")
    sp.add_argument("--top-k", type=int, default=3)
    sp.add_argument("--lookback", type=int, default=180)
    sp.add_argument("--skip", type=int, default=7)
    sp.add_argument("--rebalance-every", type=int, default=7)
    sp.add_argument("--max-gross", type=float, default=1.0)
    sp.add_argument("--trade-at", choices=["close", "next_open"], default=None)
    sp.add_argument("--exclude-warmup", action="store_true")
    sp.set_defaults(func=cmd_portfolio_backtest)

    sp = sub.add_parser("analyze", help="one auditable decision for the latest bar")
    common(sp)
    sp.add_argument("--symbol", required=True)
    sp.add_argument("--asof", default=None)
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--verbose", action="store_true")
    sp.add_argument("--polymarket", action="store_true",
                    help="attach live/cached Polymarket signals")
    sp.set_defaults(func=cmd_analyze)

    sp = sub.add_parser("broker", help="inspect the execution broker")
    common(sp)
    sp.set_defaults(func=cmd_broker)

    sp = sub.add_parser("evaluate", help="multi-regime evaluation vs buy & hold")
    common(sp)
    sp.add_argument("--symbols", nargs="*", default=None)
    sp.add_argument("--out", default=None, help="write the markdown report here")
    sp.add_argument("--trade-at", choices=["close", "next_open"], default=None)
    sp.add_argument("--context-bars", type=int, default=None)
    sp.add_argument("--intrabar-stops", action="store_true")
    sp.add_argument("--n-trials", type=int, default=1,
                    help="trials for the Deflated Sharpe multiple-testing haircut")
    sp.add_argument("--cost-sweep", action="store_true",
                    help="run a per-side cost sensitivity sweep for every row")
    sp.add_argument("--cost-bps", nargs="+", type=float, default=None,
                    help="cost grid in bps for --cost-sweep (default: 0 10 30 60)")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("live", help="decision -> risk -> execution loop (paper by default)")
    common(sp)
    sp.add_argument("--symbols", nargs="*", default=None)
    sp.add_argument("--paper", action="store_true", help="force paper broker")
    sp.add_argument("--fill", action="store_true",
                    help="with --paper, simulate persistent fills instead of preview-only")
    sp.add_argument("--force", action="store_true",
                    help="re-evaluate even if the latest closed bar was already processed")
    sp.add_argument("--polymarket", action="store_true",
                    help="attach live Polymarket signals")
    sp.add_argument("--once", action="store_true", help="single iteration")
    sp.add_argument("--max-iterations", type=int, default=1)
    sp.add_argument("--interval", type=int, default=60, help="seconds between iterations")
    sp.add_argument("--skip-duplicate-bars", action="store_true",
                    help="skip re-deciding when the latest closed bar was already processed")
    sp.set_defaults(func=cmd_live)

    sp = sub.add_parser("fast-sim", help="run L2 microstructure & passive market-making replay")
    sp.add_argument("--symbol", default="BTC-USD")
    sp.add_argument("--l2-file", default=None, help="optional recorded JSONL L2 file")
    sp.add_argument("--steps", type=int, default=600)
    sp.add_argument("--cash", type=float, default=10_000.0)
    sp.add_argument("--latency-ms", type=float, default=25.0)
    sp.add_argument("--maker-fee-bps", type=float, default=-0.5)
    sp.add_argument("--half-spread", type=float, default=4.0)
    sp.add_argument("--gamma", type=float, default=0.50)
    sp.add_argument("--ofi-bps", type=float, default=3.0)
    sp.add_argument("--order-size", type=float, default=500.0)
    sp.add_argument("--max-inventory", type=float, default=3_000.0)
    sp.add_argument("--book-spread", type=float, default=2.0)
    sp.add_argument("--vol", type=float, default=0.55)
    sp.add_argument("--jump-prob", type=float, default=0.015)
    sp.add_argument("--alpha-bias", type=float, default=0.0)
    sp.add_argument("--spread-mult", type=float, default=1.0)
    sp.add_argument("--halt", action="store_true")
    sp.add_argument("--seed", type=int, default=42)
    sp.set_defaults(func=cmd_fast_sim)

    sp = sub.add_parser("ui", help="launch the interactive local web workbench")
    common(sp)
    sp.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    sp.add_argument("--port", type=int, default=8765, help="HTTP port (default 8765)")
    sp.add_argument("--no-browser", action="store_true", help="do not auto-open browser")
    sp.set_defaults(func=cmd_ui)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
