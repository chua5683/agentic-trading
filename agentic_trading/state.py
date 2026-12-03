"""Persistent SQLite operational state store for live & paper trading loops.

Why this exists
---------------
In-memory-only state in ``AgentStrategy`` (EMA smoothing, hysteresis hold bars,
stop-out cooldowns), ``cli.cmd_live`` (``peak_equity``, last processed bar
timestamp), and ``ExecutionEngine`` (daily order/notional caps, idempotency
ledger) used to evaporate on every process restart or crash.

This module uses Python's standard-library ``sqlite3`` with WAL mode so a
crashed or cron-restarted trading loop resumes with exact continuity and zero
external dependencies.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["RuntimeStateStore"]


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RuntimeStateStore:
    """Small, atomic SQLite key-value + bar-watermark store."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bar_watermarks (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    last_bar_ts TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, timeframe)
                )
                """
            )

    # -- generic JSON KV ---------------------------------------------------- #
    def get_json(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM kv_state WHERE key = ?",
                (str(key),),
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row[0])
        except (TypeError, ValueError):
            return default

    def set_json(self, key: str, value: Any) -> None:
        payload = json.dumps(value, separators=(",", ":"), sort_keys=True)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_state (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (str(key), payload, _utcnow_iso()),
            )

    # -- peak equity tracking ----------------------------------------------- #
    def get_peak_equity(self, account_id: str = "default") -> float | None:
        raw = self.get_json(f"peak_equity:{account_id}")
        if raw is None:
            return None
        try:
            val = float(raw)
            return val if val > 0 else None
        except (TypeError, ValueError):
            return None

    def update_peak_equity(self, equity: float, account_id: str = "default") -> float:
        current_equity = float(equity)
        prev = self.get_peak_equity(account_id)
        peak = current_equity if prev is None else max(prev, current_equity)
        self.set_json(f"peak_equity:{account_id}", peak)
        return peak

    # -- bar deduplication watermarks --------------------------------------- #
    def get_last_bar_ts(self, symbol: str, timeframe: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT last_bar_ts FROM bar_watermarks
                WHERE symbol = ? AND timeframe = ?
                """,
                (str(symbol).upper(), str(timeframe)),
            ).fetchone()
        return str(row[0]) if row else None

    def mark_bar_processed(self, symbol: str, timeframe: str, bar_ts: datetime | str) -> None:
        ts_str = bar_ts.isoformat() if isinstance(bar_ts, datetime) else str(bar_ts)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bar_watermarks (symbol, timeframe, last_bar_ts, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe) DO UPDATE SET
                    last_bar_ts = excluded.last_bar_ts,
                    updated_at = excluded.updated_at
                """,
                (str(symbol).upper(), str(timeframe), ts_str, _utcnow_iso()),
            )

    # -- strategy state persistence ----------------------------------------- #
    def load_strategy_state(self, strategy_name: str) -> dict[str, Any]:
        data = self.get_json(f"strategy_state:{strategy_name}", default={})
        return data if isinstance(data, dict) else {}

    def save_strategy_state(self, strategy_name: str, state: dict[str, Any]) -> None:
        self.set_json(f"strategy_state:{strategy_name}", state)
