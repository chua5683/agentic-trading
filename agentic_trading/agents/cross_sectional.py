"""Multi-asset portfolio strategies: cross-sectional momentum + universe adapter.

Brings the empirically validated cross-sectional signal from
``research/cross_sectional_momentum.py`` into the production package with
proper deterministic portfolio construction:

* **Slow cross-sectional momentum** (default 180-bar lookback with 7-bar skip)
  ranked across eligible liquid symbols;
* **Inverse-volatility weighting** using causal ``vol_60`` / ``vol_20`` so high-
  vol microcaps do not dominate portfolio risk;
* **Correlation / cluster diversification** — causally measures trailing return
  correlations among top-ranked candidates and skips or caps redundant bets
  above ``max_pair_corr``;
* **Deterministic risk overlays** — per-asset ``max_position_weight``, portfolio
  ``max_gross_exposure``, ``max_drawdown_stop``, and optional Polymarket
  ``tail_risk`` exposure scaling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

from ..config import RiskConfig
from ..contracts import (
    Action,
    DecisionStrategy,
    MarketContext,
    PortfolioDecision,
    PortfolioState,
    RiskDecision,
    UniverseContext,
    UniverseDecision,
)

__all__ = [
    "CrossSectionalConfig",
    "CrossSectionalMomentumStrategy",
    "AgentUniverseAdapter",
]


@dataclass(frozen=True)
class CrossSectionalConfig:
    top_k: int = 3
    lookback_bars: int = 180
    skip_bars: int = 7
    rebalance_every: int = 7              # bars between full rebalances
    min_dollar_volume: float = 0.0        # median trailing 30-bar dollar volume floor
    inverse_vol_weighting: bool = True
    max_position_weight: float = 0.40
    max_gross_exposure: float = 1.0
    max_pair_corr: float = 0.85           # greedy correlation filter (1.0 disables)
    corr_window: int = 60
    trend_filter_sma200: bool = False     # if True, require close > sma_200 to enter
    tail_risk_threshold: float = 0.35     # Polymarket tail_risk prob above which exposure scales down
    max_drawdown_stop: float = 0.35       # portfolio-level drawdown stop


def _finite(val: object) -> float | None:
    try:
        f = float(val)  # type: ignore[arg-type]
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _trailing_returns(ctx: MarketContext, window: int) -> np.ndarray | None:
    bars = ctx.bars
    if len(bars) < window + 1:
        return None
    closes = np.array([b.close for b in bars[-(window + 1):]], dtype=float)
    if np.any(closes <= 0) or not np.all(np.isfinite(closes)):
        return None
    return np.diff(closes) / closes[:-1]


def _pair_correlation(r1: np.ndarray | None, r2: np.ndarray | None) -> float | None:
    if r1 is None or r2 is None:
        return None
    n = min(len(r1), len(r2))
    if n < 15:
        return None
    a, b = r1[-n:], r2[-n:]
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa <= 1e-12 or sb <= 1e-12:
        return None
    corr = float(np.corrcoef(a, b)[0, 1])
    return corr if math.isfinite(corr) else None


class CrossSectionalMomentumStrategy:
    """Inverse-vol, correlation-filtered slow cross-sectional momentum strategy."""

    name = "cross_sectional_momentum"

    def __init__(self, cfg: CrossSectionalConfig | None = None) -> None:
        self.cfg = cfg or CrossSectionalConfig()
        self._last_rebalance_idx: int | None = None
        self._cached_weights: dict[str, float] = {}

    def decide_universe(
        self,
        ctx: UniverseContext,
        portfolio: PortfolioState,
    ) -> UniverseDecision:
        cfg = self.cfg
        bar_idx = int(ctx.meta.get("bar_index", portfolio.bar_index))

        # Check portfolio-level drawdown stop (always deterministic).
        if cfg.max_drawdown_stop > 0 and portfolio.drawdown >= cfg.max_drawdown_stop:
            # De-risk to flat if drawdown breached.
            self._cached_weights = {}
            return UniverseDecision(
                asof=ctx.asof,
                target_weights={sym: 0.0 for sym in ctx.contexts},
                diagnostics={
                    "rebalanced": True,
                    "veto": f"portfolio drawdown {portfolio.drawdown:.1%} >= {cfg.max_drawdown_stop:.1%}",
                },
            )

        # Hold current positions between rebalance dates without daily drift churn.
        if (
            self._last_rebalance_idx is not None
            and cfg.rebalance_every > 1
            and (bar_idx - self._last_rebalance_idx) < cfg.rebalance_every
        ):
            held = {sym: portfolio.weight(sym) for sym in ctx.contexts}
            return UniverseDecision(
                asof=ctx.asof,
                target_weights=held,
                diagnostics={"rebalanced": False, "reason": "between rebalance intervals"},
            )

        # 1) Rank eligible symbols causally by slow trailing return.
        min_bars = cfg.lookback_bars + cfg.skip_bars + 1
        scores: list[tuple[float, str, MarketContext]] = []
        for sym, mctx in ctx.contexts.items():
            bars = mctx.bars
            if len(bars) < min_bars:
                continue
            if cfg.min_dollar_volume > 0:
                recent = bars[-min(30, len(bars)):]
                dvs = sorted(b.close * b.volume for b in recent)
                med_dv = dvs[len(dvs) // 2] if dvs else 0.0
                if med_dv < cfg.min_dollar_volume:
                    continue
            if cfg.trend_filter_sma200:
                above200 = _finite(mctx.features.get("above_sma200"))
                if above200 is not None and above200 < 0.5:
                    continue
            end_px = bars[-1 - cfg.skip_bars].close
            start_px = bars[-1 - cfg.skip_bars - cfg.lookback_bars].close
            if start_px <= 0 or not math.isfinite(end_px / start_px):
                continue
            mom = end_px / start_px - 1.0
            scores.append((mom, sym, mctx))

        scores.sort(key=lambda item: item[0], reverse=True)

        # 2) Greedy selection with causal correlation diversification filter.
        selected: list[tuple[float, str, MarketContext]] = []
        ret_cache: dict[str, np.ndarray | None] = {}
        skipped_corr: list[str] = []

        for mom, sym, mctx in scores:
            if len(selected) >= max(1, int(cfg.top_k)):
                break
            if cfg.max_pair_corr < 1.0 and selected:
                r_cand = ret_cache.setdefault(sym, _trailing_returns(mctx, cfg.corr_window))
                too_correlated = False
                for _, chosen_sym, chosen_ctx in selected:
                    r_chosen = ret_cache.setdefault(
                        chosen_sym, _trailing_returns(chosen_ctx, cfg.corr_window)
                    )
                    corr = _pair_correlation(r_cand, r_chosen)
                    if corr is not None and corr > cfg.max_pair_corr:
                        too_correlated = True
                        break
                if too_correlated:
                    skipped_corr.append(sym)
                    continue
            selected.append((mom, sym, mctx))

        # Fallback if correlation filter rejected everything beyond #1: keep top_k winners.
        if not selected and scores:
            selected = scores[: max(1, int(cfg.top_k))]

        # 3) Inverse-volatility weighting (or equal weight).
        raw_weights: dict[str, float] = {}
        for _, sym, mctx in selected:
            if cfg.inverse_vol_weighting:
                vol = _finite(mctx.features.get("vol_60")) or _finite(mctx.features.get("vol_20"))
                inv_vol = 1.0 / max(vol, 0.10) if (vol is not None and vol > 0) else 1.0
                raw_weights[sym] = inv_vol
            else:
                raw_weights[sym] = 1.0

        # 4) Optional Polymarket tail-risk exposure scaler.
        gross_budget = float(cfg.max_gross_exposure)
        tail_probs = [
            float(sig.value) for sig in (ctx.signals or ())
            if sig.metric == "tail_risk" and _finite(sig.value) is not None
        ]
        max_tail = max(tail_probs) if tail_probs else 0.0
        if cfg.tail_risk_threshold > 0 and max_tail > cfg.tail_risk_threshold:
            # Linearly scale gross exposure down to 25% as tail_risk goes from threshold -> 0.80.
            excess = (max_tail - cfg.tail_risk_threshold) / max(0.80 - cfg.tail_risk_threshold, 0.05)
            scale = max(0.25, 1.0 - 0.75 * min(1.0, excess))
            gross_budget *= scale

        # 5) Normalise and iteratively enforce per-symbol max_position_weight.
        final_weights = {sym: 0.0 for sym in ctx.contexts}
        total_raw = sum(raw_weights.values())
        if total_raw > 0 and gross_budget > 0:
            for sym, val in raw_weights.items():
                final_weights[sym] = min(cfg.max_position_weight, gross_budget * (val / total_raw))

        self._last_rebalance_idx = bar_idx
        self._cached_weights = dict(final_weights)

        decisions_map: dict[str, PortfolioDecision] = {}
        for sym, target_w in final_weights.items():
            cur_w = portfolio.weight(sym)
            action = (
                Action.BUY if target_w > cur_w + 1e-6
                else (Action.SELL if target_w < cur_w - 1e-6 else Action.HOLD)
            )
            decisions_map[sym] = PortfolioDecision(
                asof=ctx.asof,
                symbol=sym,
                action=action,
                target_weight=target_w,
                confidence=0.75 if target_w > 0 else 0.5,
                thesis=f"xsec top-{cfg.top_k} ({cfg.lookback_bars}d mom, inv-vol weighted)",
                risk=RiskDecision(approved=True, target_weight=target_w),
                mode="deterministic",
            )

        return UniverseDecision(
            asof=ctx.asof,
            target_weights=final_weights,
            decisions=decisions_map,
            diagnostics={
                "rebalanced": True,
                "eligible": len(scores),
                "selected": [sym for _, sym, _ in selected],
                "skipped_for_corr": skipped_corr,
                "max_tail_risk": round(max_tail, 4),
                "gross_budget": round(gross_budget, 4),
            },
        )


class AgentUniverseAdapter:
    """Adapt any single-asset :class:`DecisionStrategy` to :class:`PortfolioStrategy`.

    Runs one strategy instance per symbol and enforces a deterministic
    portfolio-level ``max_gross_exposure`` cap across all positions.
    """

    name = "agent_universe_adapter"

    def __init__(
        self,
        strategy_factory: Callable[[], DecisionStrategy],
        *,
        max_gross_exposure: float = 1.0,
        risk_cfg: RiskConfig | None = None,
    ) -> None:
        self._factory = strategy_factory
        self._strategies: dict[str, DecisionStrategy] = {}
        self.max_gross_exposure = float(max_gross_exposure)
        self.risk_cfg = risk_cfg

    def decide_universe(
        self,
        ctx: UniverseContext,
        portfolio: PortfolioState,
    ) -> UniverseDecision:
        decisions: dict[str, PortfolioDecision] = {}
        raw_weights: dict[str, float] = {}
        for sym, mctx in ctx.contexts.items():
            strat = self._strategies.get(sym)
            if strat is None:
                strat = self._factory()
                self._strategies[sym] = strat
            dec = strat.decide(mctx, portfolio)
            decisions[sym] = dec
            raw_weights[sym] = max(0.0, float(dec.target_weight))

        gross = sum(abs(w) for w in raw_weights.values())
        if gross > self.max_gross_exposure + 1e-12:
            scale = self.max_gross_exposure / gross
            raw_weights = {sym: w * scale for sym, w in raw_weights.items()}

        return UniverseDecision(
            asof=ctx.asof,
            target_weights=raw_weights,
            decisions=decisions,
            diagnostics={"gross_before_cap": round(gross, 4)},
        )
