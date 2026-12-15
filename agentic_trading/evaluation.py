"""Multi-regime evaluation harness.

A single backtest over a single window proves nothing: any parameter set can be
made to look good on a bull run, and defensive strategies look terrible there.
This module runs the same strategy over several pre-declared regime windows and
several symbols, and reports strategy vs buy-and-hold side by side.

Windows are fixed calendar periods chosen *before* looking at results, so the
table cannot be assembled by cherry-picking. Anything the strategy loses is
printed just as prominently as anything it wins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Sequence

from .backtest.metrics import period_returns
from .config import AppConfig

__all__ = [
    "RegimeWindow",
    "DEFAULT_WINDOWS",
    "EvalRow",
    "evaluate_grid",
    "render_table",
    "render_diagnostics",
    "compute_ic",
    "deflated_sharpe",
    "factor_attribution",
    "cost_sensitivity",
]


@dataclass(frozen=True)
class RegimeWindow:
    name: str
    start: datetime
    end: datetime
    note: str = ""


def _utc(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, tzinfo=timezone.utc)


def _default_windows() -> list[RegimeWindow]:
    now = datetime.now(timezone.utc)
    return [
        RegimeWindow("bear-2022", _utc(2022, 1, 1), _utc(2023, 1, 1),
                     "BTC/ETH drawdown year"),
        RegimeWindow("recovery-2023", _utc(2023, 1, 1), _utc(2024, 1, 1),
                     "choppy recovery"),
        RegimeWindow("bull-2024-25", _utc(2024, 1, 1), _utc(2025, 11, 1),
                     "strong sustained uptrend"),
        RegimeWindow("cycle-2024-now", _utc(2024, 1, 1), now.replace(hour=0, minute=0, second=0),
                     "full cycle including the later correction"),
        RegimeWindow("last-12m", now - timedelta(days=365), now.replace(hour=0, minute=0, second=0),
                     "most recent twelve months"),
    ]


DEFAULT_WINDOWS: list[RegimeWindow] = _default_windows()


@dataclass
class EvalRow:
    symbol: str
    window: str
    note: str
    bars: int
    provider: str
    total_return: float
    benchmark_total_return: float
    excess_return: float
    cagr: float
    sharpe: float
    benchmark_sharpe: float
    max_drawdown: float
    benchmark_max_drawdown: float
    exposure: float
    num_trades: float
    risk_vetoes: float
    # Statistical diagnostics computed per row (see evaluate_grid).
    dsr: float = 0.0
    sr_benchmark: float = 0.0
    n_trials: int = 1
    beta: float = 0.0
    alpha_annual: float = 0.0
    r_squared: float = 0.0
    correlation: float = 0.0
    ic: float = 0.0
    ic_t_stat: float = 0.0
    ic_n: float = 0.0
    cost_rows: list[dict[str, float]] = field(default_factory=list)

    @property
    def beats(self) -> bool:
        return self.excess_return > 0


def evaluate_grid(
    cfg: AppConfig,
    symbols: Sequence[str] | None = None,
    windows: Sequence[RegimeWindow] | None = None,
    service=None,
    *,
    n_trials: int = 1,
    cost_sweep: bool = False,
    bps_grid: Sequence[float] = (0.0, 10.0, 30.0, 60.0),
) -> list[EvalRow]:
    """Run the configured strategy across every (symbol, window) pair.

    Every row also carries the statistical diagnostics that used to be
    UI-only (Deflated Sharpe, factor attribution, signal IC), and optionally
    the full per-row cost-sensitivity sweep.
    """
    from .agents.pipeline import build_strategy
    from .backtest.engine import BacktestEngine
    from .data.service import make_service

    symbols = list(symbols or cfg.data.universe)
    windows = list(windows or DEFAULT_WINDOWS)
    svc = service or make_service(cfg)
    engine = BacktestEngine(cfg.backtest.to_contract())

    rows: list[EvalRow] = []
    for symbol in symbols:
        for w in windows:
            try:
                bars = svc.history(symbol, w.start, w.end, timeframe=cfg.data.timeframe)
            except Exception as exc:  # noqa: BLE001 - evaluation must not die on one vendor
                print(f"  skip {symbol} {w.name}: {type(exc).__name__}: {exc}")
                continue
            if len(bars) < cfg.backtest.warmup_bars + 10:
                print(f"  skip {symbol} {w.name}: only {len(bars)} bars")
                continue
            # A fresh strategy per row: no state carried between windows, so every
            # row is an independent backtest (and reproduces standalone runs).
            strategy = build_strategy(cfg)
            result = engine.run(
                bars, strategy, symbol=symbol, timeframe=cfg.data.timeframe,
                periods_per_year=cfg.backtest.periods_per_year,
                risk_free_rate=cfg.backtest.risk_free_rate,
            )
            m = result.metrics

            # --- Statistical diagnostics (mirrors ui/server.py's backtest) --- #
            eq_curve = result.equity_curve
            bm_curve = result.benchmark_curve
            if cfg.backtest.exclude_warmup_from_metrics:
                eq_curve = eq_curve[cfg.backtest.warmup_bars:]
                bm_curve = bm_curve[cfg.backtest.warmup_bars:]
            strat_rets = period_returns([v for _, v in eq_curve])
            bm_rets = period_returns([v for _, v in bm_curve])
            dsr = deflated_sharpe(
                strat_rets, n_trials=n_trials,
                rf=cfg.backtest.risk_free_rate,
                periods=cfg.backtest.periods_per_year,
            )
            attr = factor_attribution(
                strat_rets, bm_rets, periods=cfg.backtest.periods_per_year,
            )
            # Time-series signal IC: consensus net_score vs next-bar return.
            ic_signals: list[float] = []
            ic_fwd: list[float] = []
            for j, d in enumerate(result.decisions):
                i = cfg.backtest.warmup_bars + j
                if i + 1 >= len(bars):
                    break
                prev_close = float(bars[i].close)
                next_close = float(bars[i + 1].close)
                if prev_close <= 0:
                    continue
                ns = getattr(d.debate, "net_score", None) if d.debate is not None else None
                if ns is None:
                    ns = d.target_weight
                ic_signals.append(float(ns))
                ic_fwd.append(next_close / prev_close - 1.0)
            ic_stats = compute_ic(ic_signals, ic_fwd)

            cost_rows: list[dict[str, float]] = []
            if cost_sweep:
                cost_rows = cost_sensitivity(
                    bars, lambda: build_strategy(cfg), symbol,
                    cfg.backtest.to_contract(), bps_grid=bps_grid,
                    timeframe=cfg.data.timeframe,
                    periods_per_year=cfg.backtest.periods_per_year,
                    risk_free_rate=cfg.backtest.risk_free_rate,
                )

            rows.append(EvalRow(
                symbol=symbol, window=w.name, note=w.note, bars=len(bars),
                provider=getattr(svc, "last_provider", "?"),
                total_return=m["total_return"],
                benchmark_total_return=m["benchmark_total_return"],
                excess_return=m["excess_return"],
                cagr=m["cagr"], sharpe=m["sharpe"],
                benchmark_sharpe=m["benchmark_sharpe"],
                max_drawdown=m["max_drawdown"],
                benchmark_max_drawdown=m["benchmark_max_drawdown"],
                exposure=m["exposure"], num_trades=m["num_trades"],
                risk_vetoes=m["risk_vetoes"],
                dsr=dsr["dsr"], sr_benchmark=dsr["sr_benchmark"],
                n_trials=max(1, int(n_trials)),
                beta=attr["beta"], alpha_annual=attr["alpha_annual"],
                r_squared=attr["r_squared"], correlation=attr["correlation"],
                ic=ic_stats["ic"], ic_t_stat=ic_stats["t_stat"],
                ic_n=ic_stats["n"], cost_rows=cost_rows,
            ))
    return rows


def render_table(rows: Sequence[EvalRow], title: str = "Multi-regime evaluation") -> str:
    """Markdown table plus a win/loss ledger that cannot hide the losses."""
    if not rows:
        return f"## {title}\n\n_no results_\n"

    out: list[str] = [f"## {title}", ""]
    out.append("| symbol | window | regime | return | buy&hold | excess | sharpe | b&h sharpe "
               "| maxDD | b&h maxDD | exposure | trades |")
    out.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        sign = "+" if r.excess_return >= 0 else ""
        out.append(
            f"| {r.symbol} | {r.window} | {r.note} "
            f"| {r.total_return:+.1%} | {r.benchmark_total_return:+.1%} "
            f"| {sign}{r.excess_return:.1%} "
            f"| {r.sharpe:+.2f} | {r.benchmark_sharpe:+.2f} "
            f"| {r.max_drawdown:.1%} | {r.benchmark_max_drawdown:.1%} "
            f"| {r.exposure:.0%} | {r.num_trades:.0f} |"
        )

    wins = [r for r in rows if r.beats]
    losses = [r for r in rows if not r.beats]
    mean_excess = sum(r.excess_return for r in rows) / len(rows)

    out += ["", "### Ledger", ""]
    out.append(f"- windows evaluated: **{len(rows)}**")
    out.append(f"- beat buy & hold: **{len(wins)}** · lost to buy & hold: **{len(losses)}**")
    out.append(f"- mean excess return: **{mean_excess:+.2%}**")
    out.append(f"- mean strategy max drawdown: "
               f"**{sum(r.max_drawdown for r in rows)/len(rows):.1%}** vs buy & hold "
               f"**{sum(r.benchmark_max_drawdown for r in rows)/len(rows):.1%}**")

    # Aggregate character of the strategy across regimes.
    avg_exposure = sum(r.exposure for r in rows) / len(rows)
    out += ["", "### Reading", ""]
    out.append(
        f"Average exposure is **{avg_exposure:.0%}** of equity. The strategy is "
        "structurally defensive: it holds a fraction of the asset, so it captures "
        "less of a rally and loses less in a drawdown. That trade-off is the "
        "design, not an excuse — the drawdown columns are the evidence."
    )
    if losses:
        worst = min(losses, key=lambda r: r.excess_return)
        out.append(
            f"\nWorst relative window: **{worst.symbol} {worst.window}** "
            f"({worst.excess_return:+.1%} vs buy & hold) — reported, not hidden."
        )
    best = max(rows, key=lambda r: r.excess_return)
    out.append(
        f"Best relative window: **{best.symbol} {best.window}** "
        f"({best.excess_return:+.1%} vs buy & hold)."
    )
    out.append("")
    out.append("> Single-window results are not evidence. Read the spread across "
               "regimes, and note that none of this is investment advice.")
    return "\n".join(out) + "\n"


def render_diagnostics(
    rows: Sequence[EvalRow], title: str = "Statistical diagnostics"
) -> str:
    """Markdown diagnostics table: DSR, factor attribution, signal IC, cost sweep."""
    if not rows:
        return f"## {title}\n\n_no results_\n"

    out: list[str] = [f"## {title}", ""]
    out.append("| symbol | window | sharpe | DSR | SR(null) | beta | alpha ann | R² | "
               "IC | IC t-stat | IC n |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        out.append(
            f"| {r.symbol} | {r.window} | {r.sharpe:+.2f} | {r.dsr:.0%} "
            f"| {r.sr_benchmark:+.2f} | {r.beta:+.2f} | {r.alpha_annual:+.1%} "
            f"| {r.r_squared:.2f} | {r.ic:+.3f} | {r.ic_t_stat:+.2f} "
            f"| {r.ic_n:.0f} |"
        )
    out += ["", (
        "> DSR = probability the observed Sharpe exceeds the expected maximum "
        f"from {rows[0].n_trials} trial(s) of pure noise. IC = Spearman rank "
        "correlation between consensus net_score and the next bar's close-to-close "
        "return. Alpha/beta are OLS against the same buy-and-hold benchmark."
    )]

    if any(r.cost_rows for r in rows):
        out += ["", "### Cost sensitivity (per-side total cost, bps)", "",
                "| symbol | window | cost bps | return | cagr | sharpe | maxDD | trades |",
                "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            for c in r.cost_rows:
                out.append(
                    f"| {r.symbol} | {r.window} | {c['cost_bps']:.0f} "
                    f"| {c['total_return']:+.1%} | {c['cagr']:+.1%} "
                    f"| {c['sharpe']:+.2f} | {c['max_drawdown']:.1%} "
                    f"| {c['num_trades']:.0f} |"
                )

    out.append("")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# Statistical rigor: IC, Deflated Sharpe, factor attribution, cost sweep
# --------------------------------------------------------------------------- #
def _ranks(values: Sequence[float]) -> list[float]:
    """Average-tie ranks for Spearman correlation (pure stdlib)."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def compute_ic(
    signals: Sequence[float],
    forward_returns: Sequence[float],
) -> dict[str, float]:
    """Spearman rank Information Coefficient (IC) and t-statistic.

    Pairs with non-finite values are dropped.  Returns ``{"ic", "t_stat", "n"}``.
    """
    pairs = [
        (float(s), float(r))
        for s, r in zip(signals, forward_returns)
        if math.isfinite(float(s)) and math.isfinite(float(r))
    ]
    n = len(pairs)
    if n < 3:
        return {"ic": 0.0, "t_stat": 0.0, "n": float(n)}
    rx = _ranks([p[0] for p in pairs])
    ry = _ranks([p[1] for p in pairs])
    mx = sum(rx) / n
    my = sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx <= 1e-12 or vy <= 1e-12:
        return {"ic": 0.0, "t_stat": 0.0, "n": float(n)}
    ic = max(-1.0, min(1.0, cov / math.sqrt(vx * vy)))
    denom = max(1e-12, 1.0 - ic * ic)
    t_stat = ic * math.sqrt((n - 2) / denom)
    return {"ic": ic, "t_stat": t_stat, "n": float(n)}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf_approx(p: float) -> float:
    """Acklam-style inverse normal CDF approximation (good to ~1e-6)."""
    p = max(1e-12, min(1.0 - 1e-12, float(p)))
    # Rational approximation by Peter J. Acklam
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
    )


def deflated_sharpe(
    returns: Sequence[float],
    *,
    n_trials: int = 1,
    rf: float = 0.0,
    periods: float = 365.0,
) -> dict[str, float]:
    """Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

    Returns the probability in ``[0, 1]`` that the observed Sharpe ratio
    exceeds the expected maximum Sharpe from ``n_trials`` independent noise
    strategies, accounting for return skewness and kurtosis.
    """
    rets = [float(r) for r in returns if math.isfinite(float(r))]
    n = len(rets)
    if n < 5:
        return {"sharpe": 0.0, "sr_benchmark": 0.0, "dsr": 0.0, "n": float(n)}
    rf_p = float(rf) / max(float(periods), 1.0)
    excess = [r - rf_p for r in rets]
    mu = sum(excess) / n
    var = sum((x - mu) ** 2 for x in excess) / (n - 1)
    sd = math.sqrt(max(var, 0.0))
    if sd <= 1e-12:
        return {"sharpe": 0.0, "sr_benchmark": 0.0, "dsr": 0.0, "n": float(n)}

    sr_non_ann = mu / sd
    sr_ann = sr_non_ann * math.sqrt(max(float(periods), 1.0))

    m3 = sum(((x - mu) / sd) ** 3 for x in excess) / n
    m4 = sum(((x - mu) / sd) ** 4 for x in excess) / n

    trials = max(1, int(n_trials))
    if trials == 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = _norm_ppf_approx(1.0 - 1.0 / trials)
        z2 = _norm_ppf_approx(1.0 - 1.0 / (trials * math.e))
        # Expected maximum standard normal across `trials`, scaled by 1/sqrt(n-1)
        sr_star = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(max(n - 1, 1))

    denom_sq = 1.0 - m3 * sr_non_ann + ((m4 - 1.0) / 4.0) * (sr_non_ann ** 2)
    if denom_sq <= 1e-12:
        dsr = 1.0 if sr_non_ann > sr_star else 0.0
    else:
        z = (sr_non_ann - sr_star) * math.sqrt(n - 1) / math.sqrt(denom_sq)
        dsr = _norm_cdf(z)
    return {
        "sharpe": sr_ann,
        "sr_benchmark": sr_star * math.sqrt(max(float(periods), 1.0)),
        "dsr": max(0.0, min(1.0, dsr)),
        "n": float(n),
    }


def factor_attribution(
    strategy_returns: Sequence[float],
    benchmark_returns: Sequence[float],
    *,
    periods: float = 365.0,
) -> dict[str, float]:
    """OLS decomposition ``r_strat = alpha + beta * r_bench``."""
    pairs = [
        (float(s), float(b))
        for s, b in zip(strategy_returns, benchmark_returns)
        if math.isfinite(float(s)) and math.isfinite(float(b))
    ]
    n = len(pairs)
    if n < 3:
        return {"alpha_annual": 0.0, "beta": 0.0, "r_squared": 0.0, "correlation": 0.0}
    xs = [p[1] for p in pairs]
    ys = [p[0] for p in pairs]
    mx = sum(xs) / n
    my = sum(ys) / n
    vxx = sum((x - mx) ** 2 for x in xs)
    vyy = sum((y - my) ** 2 for y in ys)
    vxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if vxx <= 1e-18:
        return {"alpha_annual": my * periods, "beta": 0.0, "r_squared": 0.0, "correlation": 0.0}
    beta = vxy / vxx
    alpha_per_bar = my - beta * mx
    corr = vxy / math.sqrt(vxx * vyy) if vyy > 1e-18 else 0.0
    corr = max(-1.0, min(1.0, corr))
    return {
        "alpha_annual": alpha_per_bar * float(periods),
        "beta": beta,
        "r_squared": corr * corr,
        "correlation": corr,
    }


def cost_sensitivity(
    bars: Sequence[Any],
    strategy_factory: Callable[[], Any],
    symbol: str,
    base_cfg: Any,
    *,
    bps_grid: Sequence[float] = (0.0, 10.0, 30.0, 60.0),
    timeframe: str = "1d",
    periods_per_year: float = 365.0,
    risk_free_rate: float = 0.04,
) -> list[dict[str, float]]:
    """Run identical backtest across a grid of per-side transaction cost assumptions."""
    from dataclasses import replace

    from .backtest.engine import BacktestEngine

    rows: list[dict[str, float]] = []
    for bps in bps_grid:
        cfg = replace(base_cfg, fee_bps=float(bps), slippage_bps=0.0)
        res = BacktestEngine(cfg).run(
            bars,
            strategy_factory(),
            symbol=symbol,
            timeframe=timeframe,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
        )
        rows.append({
            "cost_bps": float(bps),
            "total_return": res.metrics["total_return"],
            "cagr": res.metrics["cagr"],
            "sharpe": res.metrics["sharpe"],
            "max_drawdown": res.metrics["max_drawdown"],
            "num_trades": res.metrics["num_trades"],
        })
    return rows
