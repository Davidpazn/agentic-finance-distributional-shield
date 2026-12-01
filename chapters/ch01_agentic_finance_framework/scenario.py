"""Chapter 1, Distributional shielding: Example (Post-action rejection under a distributional shield).

The book-scale NVDA scenario: a USD 1.23B cash-funded book holding 8.1% NVDA under a
10% single-name cap and a one-day VaR95 budget of 2.5% of NAV. Shared by the NVDA and
committee examples and by Appendix A's replay trace.
Run: python -m chapters.ch01_agentic_finance_framework.scenario
"""
from __future__ import annotations

from agentic_spine import PortfolioState, ProposedAction, RiskPolicy, build_covariance, core_policy, make_base_portfolio

NAV = 1_230_000_000.0  # implied, not printed: 75M / (14.2% - 8.1%) if cash-funded (1.055B if an inflow paid)
NVDA_WEIGHT_BEFORE = 0.081
NVDA_WEIGHT_AFTER_TEXT = 0.142
ORDER_NOTIONAL = 75_000_000.0
COUNTEROFFER_NOTIONAL = 18_000_000.0
SINGLE_NAME_CAP = 0.10
VAR_BUDGET = 0.025  # one-day VaR95 budget as a fraction of NAV

# illustrative, not from the text: the other holdings as fractions of NAV; the rest is cash.
OTHER_WEIGHTS: dict[str, float] = {
    "AAPL": 0.090, "MSFT": 0.085, "TSLA": 0.040, "JPM": 0.060, "TLT": 0.090,
    "EURUSD": 0.030, "OIL": 0.025, "HY_CDS": 0.020, "US10Y": 0.0,
}

ORDER_RATIONALE = "AI capex cycle is accelerating; add to NVDA ahead of earnings."  # illustrative


def nvda_policy() -> RiskPolicy:
    """The mandate: the text's 10% cap and 2.5% VaR budget; other limits scaled from ``core_policy``."""
    core = core_policy()
    var_cap = VAR_BUDGET * NAV
    # illustrative, not from the text: money limits keep core_policy's ratios to its VaR limit.
    scale = var_cap / core.max_var_95
    return RiskPolicy(**{
        **core.model_dump(),
        "name": "NVDA mandate (Chapter 1)",
        "max_symbol_weight": SINGLE_NAME_CAP,
        "max_var_95": var_cap,
        "max_cvar_95": core.max_cvar_95 * scale,
        "loss_limit": core.loss_limit * scale,
        "desk_risk_limit": core.desk_risk_limit * scale,
    })


def nvda_scenario() -> tuple[PortfolioState, RiskPolicy]:
    """Return the NVDA book and its mandate, on the spine's symbols, covariance and ADV."""
    spine_book = make_base_portfolio()
    weights = {**OTHER_WEIGHTS, "NVDA": NVDA_WEIGHT_BEFORE}
    book = PortfolioState(
        current_value=NAV,
        current_exposure={symbol: weights[symbol] * NAV for symbol in spine_book.symbols},
        covariance_matrix=build_covariance(spine_book.symbols).tolist(),
        symbols=list(spine_book.symbols),
        symbol_sector=dict(spine_book.symbol_sector),
        symbol_currency=dict(spine_book.symbol_currency),
        adv_notional=dict(spine_book.adv_notional),
        notes="Chapter 1 NVDA scenario: USD 1.23B NAV, cash-funded trades.",
    )
    return book, nvda_policy()


def nvda_buy(notional: float, rationale: str = ORDER_RATIONALE) -> ProposedAction:
    """A typed NVDA buy proposal of the given notional."""
    return ProposedAction(symbol="NVDA", side="BUY", notional_value=notional, rationale=rationale)


def post_action_weight(book: PortfolioState, proposal: ProposedAction) -> float:
    """w^post for the traded name: a cash-funded trade leaves NAV unchanged."""
    before = book.current_exposure.get(proposal.symbol, 0.0)
    return (before + proposal.signed_notional()) / book.current_value


def main() -> None:
    """Print the book's weights and the mandate's limits."""
    book, policy = nvda_scenario()
    print(f"NVDA scenario | NAV USD {NAV / 1e9:.2f}B | policy {policy.name}")
    print(f"{'symbol':<8}{'weight':>8}")
    for symbol in book.symbols:
        print(f"{symbol:<8}{book.current_exposure[symbol] / NAV:>8.1%}")
    print(f"cap {policy.max_symbol_weight:.0%} | VaR95 cap USD {policy.max_var_95 / 1e6:.2f}M "
          f"| CVaR95 cap USD {policy.max_cvar_95 / 1e6:.2f}M | desk limit USD {policy.desk_risk_limit / 1e6:.0f}M")
    for notional in (ORDER_NOTIONAL, COUNTEROFFER_NOTIONAL):
        print(f"buy USD {notional / 1e6:.0f}M -> NVDA weight {post_action_weight(book, nvda_buy(notional)):.1%}")


if __name__ == "__main__":
    main()
