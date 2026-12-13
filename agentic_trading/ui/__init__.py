"""Interactive local web UI for AgenticTrading (stdlib only, zero extra deps)."""

from .server import TradingUIApp, create_server, serve_ui

__all__ = ["TradingUIApp", "create_server", "serve_ui"]
