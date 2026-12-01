"""Chapter 8, helper for ex02: the chapter's financial tool catalog (Financial Tool Architecture) as registry data.

Not a runnable example. Parameters follow the printed signatures; the descriptions are written for search, as
the Tool Discovery Pattern recommends, and the permission levels are illustrative.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import Field, PositiveFloat, PositiveInt

PARAM_TYPES: dict[str, Any] = {"n": PositiveInt, "strike": PositiveFloat, "qty": PositiveFloat, "price": PositiveFloat,
                               "sources": list[str], "side": Literal["BUY", "SELL"], "method": Literal["monte_carlo"],
                               "alpha": Annotated[float, Field(gt=0.0, lt=1.0)]}  # any other parameter is a string


@dataclass(frozen=True)
class Tool:
    """One registry entry: name, parameters as printed, search description, required permission."""
    name: str
    params: tuple[str, ...]
    description: str
    permission: str = "read-only"


CATALOG = [  # the chapter's Financial Tool Architecture, with descriptions written for search
    Tool("get_orderbook", ("symbol",), "Level 2 order book depth and queue sizes; top of book, spread, liquidity."),
    Tool("get_ohlcv", ("symbol", "start", "end", "freq"), "Historical OHLCV price bars; price history, returns."),
    Tool("get_trades", ("symbol", "n"), "Recent trade-and-quote tape; last prints, intraday volume."),
    Tool("get_implied_vol", ("symbol", "expiry", "strike"), "Option implied volatility surface and greeks."),
    Tool("submit_order", ("symbol", "side", "qty", "type", "price", "TIF"), "Submit a new buy or sell order.", "read-write"),
    Tool("cancel_order", ("OrderID",), "Cancel a live order by order id.", "read-write"),
    Tool("get_fills", ("OrderID",), "Execution fills of an order with prices, times and venues."),
    Tool("get_positions", (), "Current portfolio positions, cash, wealth and margin used."),
    Tool("search_sec_filings", ("company", "form_type", "date_range"), "Search 10-K, 10-Q, 8-K, 13-F filings."),
    Tool("parse_earnings_transcript", ("filing_id",), "Earnings call summary, surprises, guidance, sentiment."),
    Tool("search_news", ("query", "sources", "recency"), "News retrieval with source quality scoring."),
    Tool("get_analyst_estimates", ("symbol",), "Consensus analyst estimates, range and revisions."),
    Tool("compute_var", ("portfolio", "alpha", "method"), "Value-at-risk and CVaR of a portfolio; tail loss."),
    Tool("compute_greeks", ("portfolio",), "Portfolio option sensitivities delta, gamma, vega, theta, rho."),
    Tool("run_stress_test", ("portfolio", "scenario"), "Apply a historical or hypothetical stress scenario."),
    Tool("compute_transaction_cost", ("order", "model"), "Pre-trade spread, market impact, timing risk cost."),
]
