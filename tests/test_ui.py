"""Offline tests for the AgenticTrading interactive local web UI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_trading.config import AppConfig
from agentic_trading.ui.server import TradingUIApp, _STATIC_DIR


def _offline_app(tmp_path: Path) -> TradingUIApp:
    cfg = AppConfig()
    cfg.data.allow_network = False
    cfg.data.provider_order = ["synthetic"]
    cfg.data.cache_dir = str(tmp_path / "cache")
    cfg.llm.enabled = "off"
    cfg.execution.audit_log_path = str(tmp_path / "ui_orders.jsonl")
    cfg.execution.kill_switch_file = str(tmp_path / "STOP_TRADING")
    return TradingUIApp(cfg, default_offline=True)


def test_ui_html_asset_is_self_contained_with_no_cdn() -> None:
    index = _STATIC_DIR / "index.html"
    assert index.is_file()
    html = index.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html
    assert "AgenticTrading Workbench" in html
    assert "https://" not in html
    assert "http://" not in html


def test_ui_health_endpoint_reports_safe_defaults(tmp_path: Path) -> None:
    app = _offline_app(tmp_path)
    status, data = app.dispatch("GET", "/api/health")
    assert status == 200
    assert data["default_offline"] is True
    assert data["execution_safety"]["live_enabled"] is False
    assert data["paper_account"]["equity"] == pytest.approx(10_000.0)
    json.dumps(data)


def test_ui_backtest_endpoint_runs_honest_backtest(tmp_path: Path) -> None:
    app = _offline_app(tmp_path)
    status, data = app.dispatch("POST", "/api/backtest", {
        "symbol": "BTC-USD",
        "start": "2024-01-01",
        "end": "2025-01-01",
        "offline": True,
        "backtest": {
            "trade_at": "next_open",
            "intrabar_stops": True,
            "exclude_warmup_from_metrics": True,
        },
        "risk": {
            "max_position_weight": 0.40,
            "atr_stop_mult": 2.5,
        },
    })
    assert status == 200
    assert data["provider"] == "synthetic"
    assert data["trade_at"] == "next_open"
    assert len(data["equity_curve"]) >= 50
    assert len(data["benchmark_curve"]) == len(data["equity_curve"])
    assert "dsr" in data["stats"] and "beta" in data["stats"]
    json.dumps(data)


def test_ui_portfolio_endpoint_runs_xsec_and_attribution(tmp_path: Path) -> None:
    app = _offline_app(tmp_path)
    status, data = app.dispatch("POST", "/api/portfolio", {
        "symbols": ["BTC-USD", "ETH-USD", "SOL-USD", "AVAX-USD"],
        "strategy": "xsec",
        "start": "2024-01-01",
        "end": "2025-01-01",
        "offline": True,
        "top_k": 2,
        "lookback_bars": 60,
        "rebalance_every": 7,
    })
    assert status == 200
    assert data["strategy"] == "cross_sectional_momentum"
    assert len(data["symbols"]) == 4
    assert set(data["symbol_pnl"]) == set(data["symbols"])
    json.dumps(data)


def test_ui_analyze_endpoint_with_simulated_polymarket_tail_risk(tmp_path: Path) -> None:
    app = _offline_app(tmp_path)
    status, data = app.dispatch("POST", "/api/analyze", {
        "symbol": "BTC-USD",
        "offline": True,
        "polymarket_mode": "simulated",
        "risk": {"max_tail_risk_prob": 0.35},
        "simulated_polymarket": {
            "directional_score": 0.70,
            "delta_24h": 0.10,
            "tail_risk": 0.60,
            "catalyst_uncertainty": 0.30,
        },
    })
    assert status == 200
    analysts = {a["agent"] for a in data["decision"]["analysis"]}
    assert "prediction_market" in analysts
    assert len(data["signals"]) == 3
    # Because simulated tail_risk=60% >= cap=35%, any buy exposure must be blocked/flat.
    assert data["decision"]["target_weight"] == pytest.approx(0.0)


def test_ui_paper_playground_step_audit_and_reset(tmp_path: Path) -> None:
    app = _offline_app(tmp_path)
    status, step = app.dispatch("POST", "/api/paper/step", {
        "symbol": "BTC-USD",
        "offline": True,
        "manual_target_weight": 0.25,
    })
    assert status == 200
    assert step["order_result"] is not None
    assert step["order_result"]["status"] == "filled"
    assert len(step["paper_account"]["positions"]) == 1
    assert step["paper_account"]["cash"] < 10_000.0

    # Audit endpoint reflects the paper order.
    a_status, audit = app.dispatch("GET", "/api/audit")
    assert a_status == 200
    assert len(audit["events"]) >= 1

    # Reset restores 100% cash.
    r_status, reset = app.dispatch("POST", "/api/paper/reset", {})
    assert r_status == 200
    assert reset["paper_account"]["positions"] == []
    assert reset["paper_account"]["cash"] == pytest.approx(10_000.0)


def test_ui_unknown_route_returns_404(tmp_path: Path) -> None:
    app = _offline_app(tmp_path)
    status, data = app.dispatch("GET", "/api/does_not_exist")
    assert status == 404
    assert "error" in data
