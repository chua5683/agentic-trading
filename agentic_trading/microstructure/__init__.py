"""Fast Execution & Microstructure Engine for AgenticTrading.

Implements the deterministic millisecond-scale "Fast Plane" designed to sit
underneath AgenticTrading's slower multi-agent / Polymarket "Slow Plane":

* ``orderbook`` — L2 order-book state machine, exact book-walk slippage,
  microprice, book imbalance, Cont–Kukanov–Stoikov OFI, and lead-lag basis.
* ``quoter`` — Two-plane bridge (``SlowPlaneEnvelope``) + Avellaneda–Stoikov
  inventory-skewed passive quoter with post-only and tail-risk safety gates.
* ``simulator`` — Latency-aware event-driven L2 fill simulator with adverse-
  selection markouts (+1s/+10s/+60s) and deterministic synthetic L2 generator.
* ``feeds`` — Keyless L2 snapshot/trade collectors (Coinbase, Hyperliquid),
  JSONL recorder, and async fast-execution loop with dead-man's switch.
"""

from .feeds import CoinbaseL2Feed, FastExecutionLoop, HyperliquidL2Feed, L2Recorder
from .orderbook import (
    L2OrderBook,
    MicrostructureFeatureEngine,
    MicrostructureFeatures,
    OrderBookSnapshot,
    PriceLevel,
    TradePrint,
)
from .quoter import AvellanedaStoikovQuoter, QuoteConfig, QuoteIntent, SlowPlaneEnvelope
from .simulator import (
    L2Event,
    L2Fill,
    L2ReplayEngine,
    L2SimConfig,
    MicrostructureBacktestResult,
    SyntheticL2Generator,
)

__all__ = [
    "PriceLevel",
    "OrderBookSnapshot",
    "TradePrint",
    "MicrostructureFeatures",
    "L2OrderBook",
    "MicrostructureFeatureEngine",
    "SlowPlaneEnvelope",
    "QuoteConfig",
    "QuoteIntent",
    "AvellanedaStoikovQuoter",
    "L2SimConfig",
    "L2Event",
    "L2Fill",
    "MicrostructureBacktestResult",
    "L2ReplayEngine",
    "SyntheticL2Generator",
    "L2Recorder",
    "CoinbaseL2Feed",
    "HyperliquidL2Feed",
    "FastExecutionLoop",
]
