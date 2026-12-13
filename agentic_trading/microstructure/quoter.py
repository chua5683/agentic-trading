"""Two-plane bridge + Avellaneda–Stoikov passive market-making quoter.

Architectural split
-------------------
The Slow Plane (``AgentStrategy`` + ``CrossSectionalMomentumStrategy`` +
Polymarket signals) never sends fast-plane orders directly; instead it
publishes a bounded :class:`SlowPlaneEnvelope` containing:

* ``alpha_bias_bps`` — mild directional fair-value tilt (capped in code);
* ``spread_multiplier`` — widens quoted spreads ahead of binary catalysts
  (e.g., Polymarket ``catalyst_uncertainty`` near FOMC/CPI/ETF rulings);
* ``max_inventory_notional`` — hard dollar cap on net inventory;
* ``halt_new_risk`` — triggered by Polymarket ``tail_risk``, drawdown stop, or
  operator kill switch; forces the fast plane into unwind-only / flat mode.

The Fast Plane (:class:`AvellanedaStoikovQuoter`) runs pure deterministic math
in microseconds per tick:

1. **Microstructure Fair Value** combines mid-price, microprice bias, rolling
   OFI, signed trade flow, cross-venue lead-lag basis, and slow-plane tilt.
2. **Reservation Price** skews quotes against current inventory so long
   inventory lowers both bid & ask (attracting sells, repelling buys) and
   short inventory raises both bid & ask.
3. **Optimal Half-Spread** expands dynamically with short-horizon volatility
   and the slow-plane ``spread_multiplier``.
4. **Hard Deterministic Gates** enforce ``post_only`` (never crossing the top
   of book), ``max_inventory_notional`` (one-sided unwind when maxed out), and
   ``halt_new_risk`` (pull risk-increasing side immediately).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from ..contracts import Action, ExternalSignal, PortfolioDecision
from .orderbook import MicrostructureFeatures

__all__ = [
    "SlowPlaneEnvelope",
    "QuoteConfig",
    "QuoteIntent",
    "AvellanedaStoikovQuoter",
]


@dataclass(frozen=True, slots=True)
class SlowPlaneEnvelope:
    """Bounded parameter envelope pushed asynchronously from Slow Plane -> Fast Plane."""

    symbol: str
    asof: datetime
    alpha_bias_bps: float = 0.0
    spread_multiplier: float = 1.0
    max_inventory_notional: float = 5_000.0
    halt_new_risk: bool = False
    reason: str = "default"

    @classmethod
    def from_decision(
        cls,
        decision: PortfolioDecision,
        signals: Sequence[ExternalSignal] = (),
        *,
        max_inventory_notional: float = 5_000.0,
        max_alpha_tilt_bps: float = 4.0,
        tail_risk_halt_threshold: float = 0.35,
    ) -> "SlowPlaneEnvelope":
        """Translate a Slow-Plane ``PortfolioDecision`` + Polymarket signals into an envelope."""
        net_score = 0.0
        if decision.debate is not None and math.isfinite(decision.debate.net_score):
            net_score = max(-1.0, min(1.0, float(decision.debate.net_score)))
        elif decision.action is Action.BUY:
            net_score = float(decision.confidence)
        elif decision.action is Action.SELL:
            net_score = -float(decision.confidence)

        alpha_tilt = max(-max_alpha_tilt_bps, min(max_alpha_tilt_bps, net_score * max_alpha_tilt_bps))
        spread_mult = 1.0
        halt = False
        reasons: list[str] = []

        if decision.risk is not None and not decision.risk.approved and decision.risk.vetoes:
            halt = True
            reasons.append("slow-plane risk veto")

        for sig in signals:
            if sig.metric == "catalyst_uncertainty" and math.isfinite(sig.value) and sig.value > 0.40:
                # High binary uncertainty (up to 1.0) widens spreads up to 2.5x.
                boost = 1.0 + 1.5 * min(1.0, (sig.value - 0.40) / 0.60)
                spread_mult = max(spread_mult, boost)
                reasons.append(f"catalyst uncertainty {sig.value:.2f} -> spread x{spread_mult:.2f}")
            if (
                sig.metric == "tail_risk"
                and tail_risk_halt_threshold > 0
                and math.isfinite(sig.value)
                and sig.value >= tail_risk_halt_threshold
            ):
                halt = True
                spread_mult = max(spread_mult, 2.0)
                reasons.append(f"tail_risk {sig.value:.1%} >= {tail_risk_halt_threshold:.1%}")

        return cls(
            symbol=decision.symbol,
            asof=decision.asof,
            alpha_bias_bps=alpha_tilt,
            spread_multiplier=spread_mult,
            max_inventory_notional=max(0.0, float(max_inventory_notional)),
            halt_new_risk=halt,
            reason="; ".join(reasons) if reasons else f"slow-plane {decision.action.value} ({net_score:+.2f})",
        )


@dataclass(frozen=True, slots=True)
class QuoteConfig:
    """Deterministic quoting & microstructure alpha parameters."""

    base_half_spread_bps: float = 4.0       # baseline half-spread around reservation price
    min_half_spread_bps: float = 1.5        # never quote tighter than this
    max_half_spread_bps: float = 60.0       # cap spread expansion
    risk_aversion_gamma: float = 0.50       # inventory risk aversion (Avellaneda-Stoikov gamma)
    horizon_seconds: float = 30.0           # effective inventory holding horizon (tau)
    microprice_weight: float = 0.65         # weight on microprice bias (bps)
    ofi_alpha_bps: float = 3.0              # max fair-value shift from OFI in [-1, 1]
    trade_flow_alpha_bps: float = 1.5       # max fair-value shift from signed trade flow
    lead_lag_weight: float = 0.50           # fraction of leader-venue basis incorporated
    order_size_notional: float = 500.0      # per-side passive quote size ($)
    max_inventory_notional: float = 3_000.0 # hard inventory cap ($)
    quote_refresh_bps: float = 0.75         # cancel-replace hysteresis dead-band
    tick_size: float = 0.01                 # price rounding increment
    allow_short_inventory: bool = True      # market-making requires two-sided inventory
    post_only: bool = True                  # strictly passive: never cross best bid/ask


@dataclass(frozen=True, slots=True)
class QuoteIntent:
    """Desired resting two-sided passive quotes emitted on a microstructure tick."""

    ts: datetime
    symbol: str
    bid_price: float | None
    bid_qty: float
    ask_price: float | None
    ask_qty: float
    fair_value: float
    reservation_price: float
    half_spread_bps: float
    inventory_skew_bps: float
    post_only: bool = True
    halted: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "ts": self.ts.isoformat(),
            "symbol": self.symbol,
            "bid_price": self.bid_price,
            "bid_qty": round(self.bid_qty, 8),
            "ask_price": self.ask_price,
            "ask_qty": round(self.ask_qty, 8),
            "fair_value": round(self.fair_value, 6),
            "reservation_price": round(self.reservation_price, 6),
            "half_spread_bps": round(self.half_spread_bps, 4),
            "inventory_skew_bps": round(self.inventory_skew_bps, 4),
            "post_only": self.post_only,
            "halted": self.halted,
            "reason": self.reason,
        }


def _round_down_tick(price: float, tick: float) -> float:
    if tick <= 0:
        return price
    return math.floor(price / tick + 1e-12) * tick


def _round_up_tick(price: float, tick: float) -> float:
    if tick <= 0:
        return price
    return math.ceil(price / tick - 1e-12) * tick


class AvellanedaStoikovQuoter:
    """Deterministic inventory-skewed passive quoter with microstructure alpha."""

    def __init__(self, cfg: QuoteConfig | None = None) -> None:
        self.cfg = cfg or QuoteConfig()

    def quote(
        self,
        features: MicrostructureFeatures,
        inventory_qty: float,
        envelope: SlowPlaneEnvelope | None = None,
    ) -> QuoteIntent:
        """Compute passive bid/ask quotes given live microstructure + inventory + slow envelope."""
        cfg = self.cfg
        mid = float(features.mid_price)
        if not (math.isfinite(mid) and mid > 0):
            return QuoteIntent(
                ts=features.ts, symbol=features.symbol,
                bid_price=None, bid_qty=0.0, ask_price=None, ask_qty=0.0,
                fair_value=0.0, reservation_price=0.0, half_spread_bps=0.0,
                inventory_skew_bps=0.0, post_only=cfg.post_only, halted=True,
                reason="invalid mid price",
            )

        env = envelope or SlowPlaneEnvelope(
            symbol=features.symbol,
            asof=features.ts,
            max_inventory_notional=cfg.max_inventory_notional,
        )
        max_inv = min(float(cfg.max_inventory_notional), float(env.max_inventory_notional))
        inv_notional = float(inventory_qty) * mid
        inv_ratio = max(-2.0, min(2.0, inv_notional / max(max_inv, 1.0)))

        # 1) Microstructure-adjusted fair value (all terms in bps around mid)
        ofi_blend = 0.65 * features.ofi_1s + 0.35 * features.ofi_10s
        alpha_bps = (
            cfg.microprice_weight * features.microprice_bias_bps
            + cfg.ofi_alpha_bps * ofi_blend
            + cfg.trade_flow_alpha_bps * features.trade_flow_imbalance
            + cfg.lead_lag_weight * features.lead_lag_bps
            + max(-15.0, min(15.0, float(env.alpha_bias_bps)))
        )
        fair_value = mid * (1.0 + alpha_bps / 10_000.0)

        # 2) Avellaneda-Stoikov variance scaling over holding horizon tau
        sigma_ann = max(0.05, float(features.realized_vol_annual))
        sigma_per_s = sigma_ann / math.sqrt(365.0 * 86400.0)
        var_tau = (sigma_per_s ** 2) * max(1.0, float(cfg.horizon_seconds))
        # Reservation skew in bps: gamma * q_norm * sigma^2 * tau * 1e4 (amplified gently for practical crypto bps)
        vol_component_bps = cfg.risk_aversion_gamma * var_tau * 10_000.0 * 100.0
        inv_skew_bps = inv_ratio * max(2.0, vol_component_bps)
        reservation_price = fair_value * (1.0 - inv_skew_bps / 10_000.0)

        # 3) Optimal half-spread (widened by vol + slow-plane Polymarket catalyst multiplier)
        spread_mult = max(0.5, min(5.0, float(env.spread_multiplier)))
        raw_half_spread = cfg.base_half_spread_bps * spread_mult + 0.5 * vol_component_bps
        half_spread_bps = max(cfg.min_half_spread_bps, min(cfg.max_half_spread_bps, raw_half_spread))

        raw_bid = reservation_price * (1.0 - half_spread_bps / 10_000.0)
        raw_ask = reservation_price * (1.0 + half_spread_bps / 10_000.0)

        # 4) Post-only clamp: never cross top-of-book
        tick = float(cfg.tick_size)
        if cfg.post_only:
            max_passive_bid = features.best_ask - tick if tick > 0 else features.best_ask * (1.0 - 1e-6)
            min_passive_ask = features.best_bid + tick if tick > 0 else features.best_bid * (1.0 + 1e-6)
            raw_bid = min(raw_bid, max_passive_bid)
            raw_ask = max(raw_ask, min_passive_ask)

        bid_px: float | None = _round_down_tick(raw_bid, tick) if raw_bid > 0 else None
        ask_px: float | None = _round_up_tick(raw_ask, tick) if raw_ask > 0 else None
        if bid_px is not None and ask_px is not None and bid_px >= ask_px:
            # Ensure bid strictly below ask
            if tick > 0:
                bid_px = _round_down_tick(features.best_bid, tick)
                ask_px = _round_up_tick(max(features.best_ask, bid_px + tick), tick)

        base_qty = float(cfg.order_size_notional) / mid if mid > 0 else 0.0
        bid_qty = base_qty
        ask_qty = base_qty
        reasons: list[str] = []

        # 5) Hard deterministic inventory & slow-plane halt gates
        if env.halt_new_risk:
            reasons.append(f"HALT_NEW_RISK ({env.reason})")
            # Allow only risk-reducing unwind side
            if inventory_qty > 1e-12:
                bid_px, bid_qty = None, 0.0
                ask_qty = min(ask_qty, inventory_qty)
            elif inventory_qty < -1e-12:
                ask_px, ask_qty = None, 0.0
                bid_qty = min(bid_qty, abs(inventory_qty))
            else:
                bid_px, bid_qty = None, 0.0
                ask_px, ask_qty = None, 0.0
        else:
            if inv_notional >= max_inv - 1e-6:
                bid_px, bid_qty = None, 0.0
                reasons.append("max long inventory reached (ask-only unwind)")
            elif not cfg.allow_short_inventory and inventory_qty <= 1e-12:
                ask_px, ask_qty = None, 0.0
                reasons.append("short inventory disabled (bid-only)")
            elif inv_notional <= -max_inv + 1e-6:
                ask_px, ask_qty = None, 0.0
                reasons.append("max short inventory reached (bid-only unwind)")

            if not cfg.allow_short_inventory and ask_qty > max(0.0, inventory_qty):
                ask_qty = max(0.0, inventory_qty)
                if ask_qty <= 1e-12:
                    ask_px = None

        return QuoteIntent(
            ts=features.ts,
            symbol=features.symbol,
            bid_price=bid_px,
            bid_qty=bid_qty if bid_px is not None else 0.0,
            ask_price=ask_px,
            ask_qty=ask_qty if ask_px is not None else 0.0,
            fair_value=fair_value,
            reservation_price=reservation_price,
            half_spread_bps=half_spread_bps,
            inventory_skew_bps=inv_skew_bps,
            post_only=cfg.post_only,
            halted=env.halt_new_risk,
            reason="; ".join(reasons) if reasons else "quoting two-sided",
        )

    def should_refresh(self, active: QuoteIntent | None, desired: QuoteIntent) -> bool:
        """Cancel-replace hysteresis dead-band to prevent exchange rate-limit spam."""
        if active is None:
            return True
        if active.halted != desired.halted:
            return True
        if (active.bid_price is None) != (desired.bid_price is None):
            return True
        if (active.ask_price is None) != (desired.ask_price is None):
            return True
        deadband = float(self.cfg.quote_refresh_bps)
        if active.bid_price and desired.bid_price:
            if abs(desired.bid_price - active.bid_price) / active.bid_price * 10_000.0 >= deadband:
                return True
        if active.ask_price and desired.ask_price:
            if abs(desired.ask_price - active.ask_price) / active.ask_price * 10_000.0 >= deadband:
                return True
        return False
