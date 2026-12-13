"""Zero-dependency local HTTP server & JSON API for the AgenticTrading UI.

Endpoints
---------
    GET  /                       self-contained interactive HTML workbench
    GET  /api/health             config defaults, safety gates, paper account
    POST /api/backtest           single-asset backtest + statistical diagnostics
    POST /api/portfolio          multi-asset portfolio backtest (xsec or agent)
    POST /api/analyze            single-bar decision anatomy (+ live or simulated Polymarket)
    POST /api/paper/step         run one safe PaperBroker step and inspect updated book
    POST /api/paper/reset        reset the UI paper account to initial cash
    GET  /api/audit              tail of the JSONL execution audit journal

Safety invariant
----------------
The UI can *never* submit live orders to a real brokerage.  Paper trading in
the playground always binds strictly to an isolated ``PaperBroker`` instance;
live-trading gates are displayed read-only for visibility.
"""

from __future__ import annotations

import json
import math
import threading
import webbrowser
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .. import __version__
from ..agents.cross_sectional import (
    AgentUniverseAdapter,
    CrossSectionalConfig,
    CrossSectionalMomentumStrategy,
)
from ..agents.pipeline import build_strategy
from ..backtest.engine import BacktestEngine
from ..backtest.metrics import period_returns
from ..backtest.multi_asset import MultiAssetBacktestEngine
from ..brokers.execution import ExecutionEngine
from ..brokers.paper import PaperBroker
from ..config import AppConfig
from ..contracts import (
    Action,
    ExternalSignal,
    PortfolioState,
)
from ..data.service import make_service
from ..data.signals import make_signal_service
from ..evaluation import deflated_sharpe, factor_attribution

__all__ = ["TradingUIApp", "create_server", "serve_ui"]

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(value: str | None, fallback: datetime) -> datetime:
    if not value:
        return fallback
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return fallback


def _safe_float(val: Any, default: float) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _json_clean(obj: Any) -> Any:
    """Recursively replace NaN/inf with None so JSON encoding never fails."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    return obj


def _downsample_curve(curve: list[tuple[datetime, float]], max_points: int = 360) -> list[list[Any]]:
    if not curve:
        return []
    n = len(curve)
    if n <= max_points:
        return [[ts.isoformat(), round(val, 2)] for ts, val in curve]
    step = (n - 1) / (max_points - 1)
    idxs = sorted({min(n - 1, int(round(i * step))) for i in range(max_points)} | {0, n - 1})
    return [[curve[i][0].isoformat(), round(curve[i][1], 2)] for i in idxs]


class TradingUIApp:
    """Stateful application controller backing the local HTTP UI."""

    def __init__(self, base_cfg: AppConfig, *, default_offline: bool = False) -> None:
        self.base_cfg = base_cfg
        self.default_offline = bool(default_offline)
        self._lock = threading.Lock()
        self._paper_broker = PaperBroker(cfg=base_cfg.backtest.to_contract())
        self._paper_peak_equity = float(base_cfg.backtest.initial_cash)
        self._paper_strategy = build_strategy(self._clone_cfg(offline=default_offline))
        self._paper_cfg = deepcopy(base_cfg.execution)
        self._paper_cfg.enabled = True
        self._paper_cfg.broker = "paper"
        self._paper_cfg.mode = "paper"
        self._paper_cfg.dry_run = False
        self._paper_cfg.max_order_notional = max(5_000.0, float(base_cfg.backtest.initial_cash))
        self._paper_cfg.max_daily_orders = 100
        self._paper_cfg.max_daily_notional = max(25_000.0, float(base_cfg.backtest.initial_cash) * 5)
        self._paper_cfg.symbol_allowlist = []
        self._paper_engine = ExecutionEngine(self._paper_broker, self._paper_cfg)

    def _clone_cfg(
        self,
        *,
        offline: bool | None = None,
        timeframe: str | None = None,
        risk_overrides: dict[str, Any] | None = None,
        backtest_overrides: dict[str, Any] | None = None,
        polymarket: bool = False,
    ) -> AppConfig:
        cfg = deepcopy(self.base_cfg)
        use_offline = self.default_offline if offline is None else bool(offline)
        if use_offline:
            cfg.data.allow_network = False
            order = [p for p in cfg.data.provider_order if p == "synthetic"] + [
                p for p in cfg.data.provider_order if p != "synthetic"
            ]
            cfg.data.provider_order = order
        if timeframe in ("15m", "1h", "1d"):
            cfg.data.timeframe = timeframe
        if risk_overrides:
            for key in (
                "max_position_weight",
                "min_confidence",
                "stop_loss_pct",
                "take_profit_pct",
                "max_drawdown_stop",
                "vol_target_annual",
                "atr_stop_mult",
                "max_tail_risk_prob",
            ):
                if key in risk_overrides and risk_overrides[key] is not None:
                    setattr(cfg.risk, key, _safe_float(risk_overrides[key], getattr(cfg.risk, key)))
            if "max_bars_hold" in risk_overrides:
                cfg.risk.max_bars_hold = max(0, _safe_int(risk_overrides["max_bars_hold"], 0))
            cfg.risk.validate()
        if backtest_overrides:
            for key in ("initial_cash", "fee_bps", "slippage_bps"):
                if key in backtest_overrides and backtest_overrides[key] is not None:
                    setattr(cfg.backtest, key, _safe_float(backtest_overrides[key], getattr(cfg.backtest, key)))
            if "warmup_bars" in backtest_overrides:
                cfg.backtest.warmup_bars = max(0, _safe_int(backtest_overrides["warmup_bars"], 60))
            if backtest_overrides.get("trade_at") in ("close", "next_open"):
                cfg.backtest.trade_at = str(backtest_overrides["trade_at"])
            if "intrabar_stops" in backtest_overrides:
                cfg.backtest.intrabar_stops = bool(backtest_overrides["intrabar_stops"])
            if "exclude_warmup_from_metrics" in backtest_overrides:
                cfg.backtest.exclude_warmup_from_metrics = bool(
                    backtest_overrides["exclude_warmup_from_metrics"]
                )
        if polymarket:
            cfg.signals.enabled = True
            if "prediction_market" not in cfg.agents.analyst_names:
                cfg.agents.analyst_names.append("prediction_market")
        return cfg

    # -- GET /api/health ---------------------------------------------------- #
    def health(self) -> dict[str, Any]:
        cfg = self.base_cfg
        with self._lock:
            acct = self._paper_broker.get_account()
            paper_snapshot = self._account_dict(acct)
        return _json_clean({
            "version": __version__,
            "default_offline": self.default_offline,
            "universe": list(cfg.data.universe),
            "llm": {
                "mode": cfg.llm.enabled,
                "resolved_enabled": cfg.llm.resolved_enabled(),
                "model": cfg.llm.model,
            },
            "risk_defaults": {
                "max_position_weight": cfg.risk.max_position_weight,
                "min_confidence": cfg.risk.min_confidence,
                "stop_loss_pct": cfg.risk.stop_loss_pct,
                "take_profit_pct": cfg.risk.take_profit_pct,
                "max_drawdown_stop": cfg.risk.max_drawdown_stop,
                "vol_target_annual": cfg.risk.vol_target_annual,
                "atr_stop_mult": cfg.risk.atr_stop_mult,
                "max_tail_risk_prob": cfg.risk.max_tail_risk_prob,
            },
            "backtest_defaults": {
                "initial_cash": cfg.backtest.initial_cash,
                "fee_bps": cfg.backtest.fee_bps,
                "slippage_bps": cfg.backtest.slippage_bps,
                "warmup_bars": cfg.backtest.warmup_bars,
                "trade_at": cfg.backtest.trade_at,
                "intrabar_stops": cfg.backtest.intrabar_stops,
                "exclude_warmup_from_metrics": cfg.backtest.exclude_warmup_from_metrics,
            },
            "execution_safety": {
                "live_enabled": cfg.execution.live_enabled(),
                "kill_switch_engaged": cfg.execution.kill_switch_engaged(),
                "why_not_live": cfg.execution.why_not_live(),
                "broker": cfg.execution.broker,
                "mode": cfg.execution.mode,
                "dry_run": cfg.execution.dry_run,
                "max_order_notional": cfg.execution.max_order_notional,
                "max_daily_orders": cfg.execution.max_daily_orders,
                "max_daily_notional": cfg.execution.max_daily_notional,
            },
            "paper_account": paper_snapshot,
        })

    # -- POST /api/backtest ------------------------------------------------- #
    def run_backtest(self, payload: dict[str, Any]) -> dict[str, Any]:
        symbol = str(payload.get("symbol") or "BTC-USD").strip().upper()
        offline = bool(payload.get("offline", self.default_offline))
        timeframe = str(payload.get("timeframe") or "1d")
        polymarket = bool(payload.get("polymarket", False))

        now = _utcnow()
        start = _parse_dt(payload.get("start"), now - timedelta(days=540))
        end = _parse_dt(payload.get("end"), now)

        cfg = self._clone_cfg(
            offline=offline,
            timeframe=timeframe,
            risk_overrides=payload.get("risk") or {},
            backtest_overrides=payload.get("backtest") or {},
            polymarket=polymarket,
        )
        svc = make_service(cfg)
        bars = svc.history(symbol, start, end, timeframe=cfg.data.timeframe)
        if len(bars) < cfg.backtest.warmup_bars + 5:
            raise ValueError(
                f"Need at least {cfg.backtest.warmup_bars + 5} bars for warmup, got {len(bars)}"
            )

        signals: list[ExternalSignal] = []
        if polymarket and not offline:
            sig_svc = make_signal_service(cfg.signals, allow_network=cfg.data.allow_network)
            signals = sig_svc.history(symbol, start, end)

        strategy = build_strategy(cfg)
        engine = BacktestEngine(cfg.backtest.to_contract())
        result = engine.run(
            bars,
            strategy,
            symbol=symbol,
            timeframe=cfg.data.timeframe,
            periods_per_year=cfg.backtest.periods_per_year,
            risk_free_rate=cfg.backtest.risk_free_rate,
            signals=signals,
        )

        # Extra statistical rigor metrics
        eq_slice = (
            result.equity_curve[cfg.backtest.warmup_bars:]
            if cfg.backtest.exclude_warmup_from_metrics
            else result.equity_curve
        )
        bm_slice = (
            result.benchmark_curve[cfg.backtest.warmup_bars:]
            if cfg.backtest.exclude_warmup_from_metrics
            else result.benchmark_curve
        )
        strat_rets = period_returns([v for _, v in eq_slice])
        bm_rets = period_returns([v for _, v in bm_slice])
        dsr = deflated_sharpe(
            strat_rets, n_trials=1, rf=cfg.backtest.risk_free_rate,
            periods=cfg.backtest.periods_per_year,
        )
        attr = factor_attribution(
            strat_rets, bm_rets, periods=cfg.backtest.periods_per_year
        )

        # Return up to 80 recent/notable decisions for interactive inspection.
        recent_decisions = [d.to_dict() for d in result.decisions[-80:]]
        trades = [
            {
                "asof": t.asof.isoformat(),
                "symbol": t.symbol,
                "side": t.side,
                "qty": round(t.qty, 6),
                "price": round(t.price, 4),
                "fee": round(t.fee, 4),
                "notional": round(t.notional, 2),
                "equity_after": round(t.equity_after, 2),
                "target_weight": round(t.target_weight, 4),
                "reason": t.reason,
            }
            for t in result.trades[-150:]
        ]

        return _json_clean({
            "symbol": symbol,
            "provider": svc.last_provider,
            "timeframe": cfg.data.timeframe,
            "bars_count": len(bars),
            "signals_count": len(signals),
            "mode": getattr(strategy, "mode", "deterministic"),
            "trade_at": cfg.backtest.trade_at,
            "metrics": result.metrics,
            "stats": {
                "dsr": dsr["dsr"],
                "beta": attr["beta"],
                "alpha_annual": attr["alpha_annual"],
                "r_squared": attr["r_squared"],
                "correlation": attr["correlation"],
            },
            "equity_curve": _downsample_curve(result.equity_curve),
            "benchmark_curve": _downsample_curve(result.benchmark_curve),
            "trades": trades,
            "decisions": recent_decisions,
        })

    # -- POST /api/portfolio ------------------------------------------------ #
    def run_portfolio(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_syms = payload.get("symbols") or ["BTC-USD", "ETH-USD", "SOL-USD", "AVAX-USD", "LINK-USD"]
        symbols = [str(s).strip().upper() for s in raw_syms if str(s).strip()]
        if len(symbols) < 2:
            raise ValueError("Provide at least 2 symbols for a multi-asset portfolio backtest")

        offline = bool(payload.get("offline", self.default_offline))
        timeframe = str(payload.get("timeframe") or "1d")
        strat_kind = str(payload.get("strategy") or "xsec").lower()

        now = _utcnow()
        start = _parse_dt(payload.get("start"), now - timedelta(days=540))
        end = _parse_dt(payload.get("end"), now)

        cfg = self._clone_cfg(
            offline=offline,
            timeframe=timeframe,
            backtest_overrides=payload.get("backtest") or {},
        )
        svc = make_service(cfg)
        bars_by_sym: dict[str, list[Any]] = {}
        providers_used: dict[str, str] = {}
        for sym in symbols:
            try:
                bars = svc.history(sym, start, end, timeframe=cfg.data.timeframe)
                if bars:
                    bars_by_sym[sym] = bars
                    providers_used[sym] = svc.last_provider
            except Exception:
                continue

        if len(bars_by_sym) < 2:
            raise ValueError("Could not load enough symbols with historical bars")

        max_gross = _safe_float(payload.get("max_gross_exposure"), 1.0)
        if strat_kind == "agent":
            strategy = AgentUniverseAdapter(
                lambda: build_strategy(cfg),
                max_gross_exposure=max_gross,
            )
        else:
            xsec_cfg = CrossSectionalConfig(
                top_k=max(1, _safe_int(payload.get("top_k"), 2)),
                lookback_bars=max(10, _safe_int(payload.get("lookback_bars"), 90)),
                skip_bars=max(0, _safe_int(payload.get("skip_bars"), 5)),
                rebalance_every=max(1, _safe_int(payload.get("rebalance_every"), 7)),
                inverse_vol_weighting=bool(payload.get("inverse_vol_weighting", True)),
                max_position_weight=_safe_float(payload.get("max_position_weight"), 0.50),
                max_gross_exposure=max_gross,
                max_pair_corr=_safe_float(payload.get("max_pair_corr"), 0.85),
                trend_filter_sma200=bool(payload.get("trend_filter_sma200", False)),
            )
            strategy = CrossSectionalMomentumStrategy(xsec_cfg)

        engine = MultiAssetBacktestEngine(
            cfg.backtest.to_contract(),
            max_gross_exposure=max_gross,
        )
        result = engine.run(
            bars_by_sym,
            strategy,
            timeframe=cfg.data.timeframe,
            periods_per_year=cfg.backtest.periods_per_year,
            risk_free_rate=cfg.backtest.risk_free_rate,
        )

        latest_weights = result.weights_history[-1][1] if result.weights_history else {}
        return _json_clean({
            "strategy": strategy.name,
            "symbols": result.symbols,
            "providers": providers_used,
            "metrics": result.metrics,
            "symbol_pnl": {k: round(v, 2) for k, v in result.symbol_pnl.items()},
            "latest_weights": {k: round(v, 4) for k, v in latest_weights.items()},
            "equity_curve": _downsample_curve(result.equity_curve),
            "benchmark_curve": _downsample_curve(result.benchmark_curve),
            "trades": [
                {
                    "asof": t.asof.isoformat(),
                    "symbol": t.symbol,
                    "side": t.side,
                    "qty": round(t.qty, 6),
                    "price": round(t.price, 4),
                    "fee": round(t.fee, 4),
                    "notional": round(t.notional, 2),
                    "reason": t.reason,
                }
                for t in result.trades[-120:]
            ],
        })

    # -- POST /api/analyze -------------------------------------------------- #
    def run_analyze(self, payload: dict[str, Any]) -> dict[str, Any]:
        symbol = str(payload.get("symbol") or "BTC-USD").strip().upper()
        offline = bool(payload.get("offline", self.default_offline))
        timeframe = str(payload.get("timeframe") or "1d")
        asof = _parse_dt(payload.get("asof"), _utcnow())
        polymarket_mode = str(payload.get("polymarket_mode") or "off").lower()
        use_pm = polymarket_mode in ("live", "simulated")

        cfg = self._clone_cfg(
            offline=offline,
            timeframe=timeframe,
            risk_overrides=payload.get("risk") or {},
            polymarket=use_pm,
        )
        svc = make_service(cfg)

        signals: list[ExternalSignal] = []
        if polymarket_mode == "simulated":
            sim = payload.get("simulated_polymarket") or {}
            signals = [
                ExternalSignal(
                    source="polymarket",
                    symbol=symbol,
                    metric="directional_score",
                    value=_safe_float(sim.get("directional_score"), 0.0),
                    asof=asof,
                    delta_24h=_safe_float(sim.get("delta_24h"), 0.0),
                    liquidity=250_000.0,
                    meta={"simulated": True},
                ),
                ExternalSignal(
                    source="polymarket",
                    symbol=symbol,
                    metric="tail_risk",
                    value=_safe_float(sim.get("tail_risk"), 0.15),
                    asof=asof,
                    delta_24h=_safe_float(sim.get("tail_delta_24h"), 0.0),
                    liquidity=400_000.0,
                    meta={"simulated": True},
                ),
                ExternalSignal(
                    source="polymarket",
                    symbol=symbol,
                    metric="catalyst_uncertainty",
                    value=_safe_float(sim.get("catalyst_uncertainty"), 0.25),
                    asof=asof,
                    liquidity=200_000.0,
                    meta={"simulated": True},
                ),
            ]
        elif polymarket_mode == "live" and not offline:
            sig_svc = make_signal_service(cfg.signals, allow_network=cfg.data.allow_network)
            signals = list(sig_svc.latest_at(symbol, asof))

        ctx = svc.context(symbol, asof, timeframe=cfg.data.timeframe, signals=signals)
        portfolio = PortfolioState(
            cash=cfg.backtest.initial_cash,
            positions={},
            equity=cfg.backtest.initial_cash,
            peak_equity=cfg.backtest.initial_cash,
            last_prices={symbol: ctx.last_close},
        )
        strategy = build_strategy(cfg)
        decision = strategy.decide(ctx, portfolio)

        key_features = {
            k: ctx.features.get(k)
            for k in (
                "close", "ret_1", "ret_5", "ret_20", "ret_60",
                "rsi_14", "macd_hist", "atr_pct", "vol_20", "vol_60",
                "price_vs_sma50", "price_vs_sma200", "trend_up", "bb_pctb",
            )
        }
        return _json_clean({
            "symbol": symbol,
            "provider": ctx.provider,
            "last_close": ctx.last_close,
            "asof": ctx.asof.isoformat(),
            "features": key_features,
            "signals": [s.to_dict() for s in ctx.signals],
            "decision": decision.to_dict(),
        })

    # -- POST /api/paper/step & /api/paper/reset ---------------------------- #
    def paper_step(self, payload: dict[str, Any]) -> dict[str, Any]:
        symbol = str(payload.get("symbol") or "BTC-USD").strip().upper()
        offline = bool(payload.get("offline", self.default_offline))
        asof = _parse_dt(payload.get("asof"), _utcnow())
        override_weight = payload.get("manual_target_weight")

        cfg = self._clone_cfg(
            offline=offline,
            timeframe="1d",
            risk_overrides=payload.get("risk") or {},
        )
        svc = make_service(cfg)
        ctx = svc.context(symbol, asof, timeframe="1d")

        with self._lock:
            self._paper_broker.set_price(symbol, ctx.last_close)
            acct = self._paper_broker.get_account()
            self._paper_peak_equity = max(self._paper_peak_equity, acct.equity)
            portfolio = PortfolioState(
                cash=acct.cash,
                positions=dict(acct.positions),
                equity=acct.equity,
                peak_equity=self._paper_peak_equity,
                last_prices={symbol: ctx.last_close},
            )
            decision = self._paper_strategy.decide(ctx, portfolio)
            if override_weight is not None:
                from dataclasses import replace

                w = max(0.0, min(cfg.risk.max_position_weight, _safe_float(override_weight, 0.0)))
                cur_w = portfolio.weight(symbol)
                act = Action.BUY if w > cur_w + 1e-4 else (Action.SELL if w < cur_w - 1e-4 else Action.HOLD)
                decision = replace(
                    decision,
                    action=act,
                    target_weight=w,
                    thesis=f"UI manual paper target {w:.1%} (clamped to max_position_weight)",
                )
            order_res = self._paper_engine.execute(decision)
            updated_acct = self._paper_broker.get_account()
            self._paper_peak_equity = max(self._paper_peak_equity, updated_acct.equity)

            return _json_clean({
                "symbol": symbol,
                "price": ctx.last_close,
                "decision": decision.to_dict(),
                "order_result": None if order_res is None else {
                    "client_order_id": order_res.client_order_id,
                    "status": order_res.status.value,
                    "side": order_res.side.value,
                    "qty": order_res.qty,
                    "filled_qty": order_res.filled_qty,
                    "avg_fill_price": order_res.avg_fill_price,
                    "notional": order_res.notional,
                    "message": order_res.message,
                },
                "paper_account": self._account_dict(updated_acct),
            })

    def paper_reset(self) -> dict[str, Any]:
        with self._lock:
            self._paper_broker.reset()
            self._paper_peak_equity = float(self.base_cfg.backtest.initial_cash)
            self._paper_strategy = build_strategy(self._clone_cfg(offline=self.default_offline))
            acct = self._paper_broker.get_account()
            return _json_clean({"paper_account": self._account_dict(acct)})

    def audit_tail(self, limit: int = 30) -> dict[str, Any]:
        with self._lock:
            events = self._paper_engine.journal.tail(max(1, min(200, int(limit))))
        return _json_clean({"events": events})

    # -- POST /api/fast-sim ------------------------------------------------- #
    def run_fast_sim(self, payload: dict[str, Any]) -> dict[str, Any]:
        from ..microstructure import (
            L2ReplayEngine,
            L2SimConfig,
            QuoteConfig,
            SlowPlaneEnvelope,
            SyntheticL2Generator,
        )

        symbol = str(payload.get("symbol") or "BTC-USD").strip().upper()
        n_steps = max(50, min(3000, _safe_int(payload.get("steps"), 600)))
        events = SyntheticL2Generator(
            symbol=symbol,
            start_price=_safe_float(payload.get("start_price"), 90_000.0),
            vol_annual=_safe_float(payload.get("vol_annual"), 0.55),
            half_spread_bps=_safe_float(payload.get("book_half_spread_bps"), 2.0),
            informed_jump_prob=_safe_float(payload.get("informed_jump_prob"), 0.015),
            seed=_safe_int(payload.get("seed"), 42),
        ).generate(n_steps=n_steps)

        sim_cfg = L2SimConfig(
            initial_cash=_safe_float(payload.get("initial_cash"), 10_000.0),
            maker_fee_bps=_safe_float(payload.get("maker_fee_bps"), -0.5),
            latency_ms=max(0.0, _safe_float(payload.get("latency_ms"), 25.0)),
            queue_fill_fraction=max(0.05, min(1.0, _safe_float(payload.get("queue_fill_fraction"), 0.5))),
        )
        max_inv = max(100.0, _safe_float(payload.get("max_inventory_notional"), 3_000.0))
        quote_cfg = QuoteConfig(
            base_half_spread_bps=max(0.5, _safe_float(payload.get("base_half_spread_bps"), 4.0)),
            risk_aversion_gamma=max(0.0, _safe_float(payload.get("risk_aversion_gamma"), 0.50)),
            ofi_alpha_bps=_safe_float(payload.get("ofi_alpha_bps"), 3.0),
            order_size_notional=max(50.0, _safe_float(payload.get("order_size_notional"), 500.0)),
            max_inventory_notional=max_inv,
        )
        envelope = SlowPlaneEnvelope(
            symbol=symbol,
            asof=events[0].ts,
            alpha_bias_bps=_safe_float(payload.get("alpha_bias_bps"), 0.0),
            spread_multiplier=max(0.5, _safe_float(payload.get("spread_multiplier"), 1.0)),
            max_inventory_notional=max_inv,
            halt_new_risk=bool(payload.get("halt_new_risk", False)),
            reason="UI SlowPlaneEnvelope",
        )

        res = L2ReplayEngine(sim_cfg, quote_cfg).run(
            events, symbol=symbol, initial_envelope=envelope
        )
        return _json_clean({
            "summary": res.to_dict(),
            "equity_curve": _downsample_curve(res.equity_curve, max_points=300),
            "inventory_curve": _downsample_curve(res.inventory_curve, max_points=300),
            "fills": [f.to_dict() for f in res.fills[-120:]],
        })

    def _account_dict(self, acct: Any) -> dict[str, Any]:
        dd = 0.0 if self._paper_peak_equity <= 0 else max(0.0, 1.0 - acct.equity / self._paper_peak_equity)
        return {
            "account_id": acct.account_id,
            "cash": round(float(acct.cash), 2),
            "equity": round(float(acct.equity), 2),
            "peak_equity": round(float(self._paper_peak_equity), 2),
            "drawdown": round(dd, 4),
            "buying_power": round(float(acct.buying_power), 2),
            "positions": [
                {
                    "symbol": sym,
                    "qty": round(float(pos.qty), 6),
                    "avg_price": round(float(pos.avg_price), 4),
                    "last_price": round(float(self._paper_broker.last_prices.get(sym, pos.avg_price)), 4),
                    "market_value": round(
                        float(pos.qty) * float(self._paper_broker.last_prices.get(sym, pos.avg_price)), 2
                    ),
                }
                for sym, pos in acct.positions.items()
            ],
            "orders_count": len(self._paper_broker.orders),
        }

    # -- Unified dispatcher (easy to test without sockets) ------------------ #
    def dispatch(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        route = path.split("?", 1)[0].rstrip("/") or "/"
        payload = body or {}
        try:
            if method == "GET" and route == "/api/health":
                return 200, self.health()
            if method == "GET" and route == "/api/audit":
                return 200, self.audit_tail()
            if method == "POST" and route == "/api/backtest":
                return 200, self.run_backtest(payload)
            if method == "POST" and route == "/api/portfolio":
                return 200, self.run_portfolio(payload)
            if method == "POST" and route == "/api/analyze":
                return 200, self.run_analyze(payload)
            if method == "POST" and route == "/api/paper/step":
                return 200, self.paper_step(payload)
            if method == "POST" and route == "/api/paper/reset":
                return 200, self.paper_reset()
            if method == "POST" and route == "/api/fast-sim":
                return 200, self.run_fast_sim(payload)
            return 404, {"error": f"Unknown endpoint: {method} {route}"}
        except Exception as exc:  # noqa: BLE001
            return 400, {"error": f"{type(exc).__name__}: {exc}"}


def _make_handler(app: TradingUIApp):
    index_path = _STATIC_DIR / "index.html"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # quiet console output

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(_json_clean(obj), separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def do_GET(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route in ("/", "/index.html"):
                if not index_path.exists():
                    self._send_bytes(500, "text/plain; charset=utf-8", b"UI asset missing")
                    return
                self._send_bytes(200, "text/html; charset=utf-8", index_path.read_bytes())
                return
            if route.startswith("/api/"):
                status, data = app.dispatch("GET", self.path)
                self._send_json(status, data)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 2_000_000:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload too large"})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
                if not isinstance(body, dict):
                    body = {}
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return
            status, data = app.dispatch("POST", self.path, body)
            self._send_json(status, data)

    return Handler


def create_server(
    cfg: AppConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    offline: bool = False,
) -> tuple[ThreadingHTTPServer, TradingUIApp]:
    """Create a configured ``ThreadingHTTPServer`` without blocking."""
    app = TradingUIApp(cfg, default_offline=offline)
    server = ThreadingHTTPServer((host, int(port)), _make_handler(app))
    return server, app


def serve_ui(
    cfg: AppConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    offline: bool = False,
    open_browser: bool = True,
) -> int:
    """Start the local workbench UI and serve until Ctrl-C."""
    server, _ = create_server(cfg, host=host, port=port, offline=offline)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"\n\033[1mAgenticTrading Workbench\033[0m  v{__version__}")
    print(f"  URL    : {url}")
    print(f"  Mode   : {'offline synthetic' if offline else 'live/cached data + paper-only execution'}")
    print("  Press Ctrl+C to stop.\n")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping AgenticTrading Workbench...")
    finally:
        server.server_close()
    return 0
