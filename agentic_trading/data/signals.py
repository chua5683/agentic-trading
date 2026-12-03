"""Point-in-time external signal storage and causal lookup service.

This module implements the ``SignalProvider`` orchestration layer alongside
``MarketDataService``.  Every signal stored or served here carries a
timezone-aware UTC ``asof`` timestamp and is filtered strictly by
``signal.asof <= query_asof`` so historical backtests can incorporate
non-OHLCV data (Polymarket probabilities, funding rates, macro releases)
without lookahead bias.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from ..config import SignalsConfig
from ..contracts import ExternalSignal, SignalProvider
from .base import ensure_utc

__all__ = ["SignalStore", "SignalService", "make_signal_service"]

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_token(value: str) -> str:
    cleaned = _SAFE.sub("_", str(value or "")).strip("._-")
    return cleaned or "unnamed"


def _signal_from_dict(raw: dict[str, Any]) -> ExternalSignal | None:
    try:
        return ExternalSignal(
            source=str(raw["source"]),
            symbol=str(raw["symbol"]).upper(),
            metric=str(raw["metric"]),
            value=float(raw["value"]),
            asof=ensure_utc(raw["asof"]),
            delta_24h=None if raw.get("delta_24h") is None else float(raw["delta_24h"]),
            delta_7d=None if raw.get("delta_7d") is None else float(raw["delta_7d"]),
            liquidity=None if raw.get("liquidity") is None else float(raw["liquidity"]),
            meta=dict(raw.get("meta") or {}),
        )
    except (KeyError, TypeError, ValueError):
        return None


class SignalStore:
    """Disk-backed JSON cache of point-in-time :class:`ExternalSignal` series."""

    def __init__(self, cache_dir: str | os.PathLike[str], enabled: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.enabled = bool(enabled)

    def path_for(self, source: str, symbol: str) -> Path:
        return self.cache_dir / f"{_safe_token(source.lower())}__{_safe_token(symbol.upper())}.json"

    def read(self, source: str, symbol: str) -> list[ExternalSignal]:
        if not self.enabled:
            return []
        path = self.path_for(source, symbol)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return []
        items = raw.get("signals") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []
        out: list[ExternalSignal] = []
        for item in items:
            if isinstance(item, dict):
                sig = _signal_from_dict(item)
                if sig is not None:
                    out.append(sig)
        out.sort(key=lambda s: (s.asof, s.metric))
        return out

    def write(self, source: str, symbol: str, signals: Sequence[ExternalSignal]) -> None:
        if not self.enabled:
            return
        ordered = sorted(signals, key=lambda s: (ensure_utc(s.asof), s.metric))
        payload = {
            "source": str(source),
            "symbol": str(symbol).upper(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "signals": [s.to_dict() for s in ordered],
        }
        path = self.path_for(source, symbol)
        tmp_name: str | None = None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=self.cache_dir,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_name = handle.name
                json.dump(payload, handle, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
            tmp_name = None
        except OSError:
            return
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def merge(self, source: str, symbol: str, signals: Sequence[ExternalSignal]) -> list[ExternalSignal]:
        """Deduplicate by ``(source, symbol, metric, asof)`` and persist."""
        by_key: dict[tuple[str, str, str, datetime], ExternalSignal] = {}
        for sig in self.read(source, symbol):
            by_key[(sig.source, sig.symbol, sig.metric, ensure_utc(sig.asof))] = sig
        for sig in signals:
            by_key[(sig.source, sig.symbol, sig.metric, ensure_utc(sig.asof))] = sig
        ordered = sorted(by_key.values(), key=lambda s: (s.asof, s.metric))
        if ordered:
            self.write(source, symbol, ordered)
        return ordered


class SignalService:
    """Fetches, caches, and causally slices external signals across providers."""

    def __init__(
        self,
        cfg: SignalsConfig | None = None,
        providers: Sequence[SignalProvider] | None = None,
        *,
        allow_network: bool = True,
    ) -> None:
        self.cfg = cfg or SignalsConfig()
        self.allow_network = bool(allow_network)
        self.store = SignalStore(self.cfg.cache_dir, enabled=True)
        self.providers: list[SignalProvider] = list(providers) if providers is not None else []
        self.last_errors: list[str] = []

    def history(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
    ) -> list[ExternalSignal]:
        """Return all signals for ``symbol`` in ``[start, end]``, strictly causal."""
        start_utc = ensure_utc(start)
        end_utc = ensure_utc(end)
        sym = str(symbol).strip().upper()
        collected: list[ExternalSignal] = []
        errors: list[str] = []

        for provider in self.providers:
            pname = str(getattr(provider, "name", type(provider).__name__))
            fetched: list[ExternalSignal] = []
            if self.allow_network:
                try:
                    fetched = list(provider.fetch_signals(sym, start_utc, end_utc) or [])
                except Exception as exc:  # noqa: BLE001 - external signal failure is non-fatal
                    errors.append(f"{pname}: {type(exc).__name__}: {exc}")
                    fetched = []
            if fetched:
                merged = self.store.merge(pname, sym, fetched)
            else:
                merged = self.store.read(pname, sym)
            for sig in merged:
                ts = ensure_utc(sig.asof)
                if start_utc <= ts <= end_utc:
                    collected.append(sig)

        self.last_errors = errors
        collected.sort(key=lambda s: (s.asof, s.source, s.metric))
        return collected

    def latest_at(
        self,
        symbol: str,
        asof: datetime,
        *,
        lookback_days: int = 14,
    ) -> tuple[ExternalSignal, ...]:
        """Latest signal per ``(source, symbol, metric)`` with ``sig.asof <= asof``."""
        from datetime import timedelta

        asof_utc = ensure_utc(asof)
        start_utc = asof_utc - timedelta(days=max(1, int(lookback_days)))
        all_sigs = self.history(symbol, start_utc, asof_utc)
        latest: dict[tuple[str, str, str], ExternalSignal] = {}
        for sig in all_sigs:
            if ensure_utc(sig.asof) <= asof_utc:
                latest[(sig.source, sig.symbol, sig.metric)] = sig
        return tuple(latest.values())


def make_signal_service(
    cfg: SignalsConfig | None = None,
    *,
    allow_network: bool = True,
) -> SignalService:
    """Build default :class:`SignalService` with configured providers."""
    scfg = cfg or SignalsConfig()
    providers: list[SignalProvider] = []
    if scfg.enabled and scfg.polymarket_enabled:
        from .polymarket import PolymarketProvider

        providers.append(PolymarketProvider(scfg, allow_network=allow_network))
    return SignalService(scfg, providers=providers, allow_network=allow_network)
