"""Chapter 15, The Shield: a testable shield rule and the example shield specification.

The printed child-order rule (15% of remaining parent, 5% of displayed size, sector limit) is code
with reason codes and a safe fallback that is re-checked before use; the restricted-issuer
specification is data, and its five printed test cases run against the rule. Notice that "do not
take excessive risk" could not be written this way, and that an agent's override request changes nothing.
Run: python -m chapters.ch15_practitioner_playbook.ex06_shield_spec
"""
from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel

from agentic_spine import DeterministicRiskShield, PortfolioState, ProposedAction, make_base_portfolio

SHIELD_OUTCOMES = {  # the text's five shield returns -> (spine status, named route)
    "allow": ("allow", "execute"), "reject": ("reject", "reject"),
    "require human approval": ("escalate", "human_approval"),
    "require more information": ("escalate", "request_information"),
    "safe fallback": ("reject", "safe_fallback"),  # the fallback is a new proposal and is checked again
}


class RuleResult(BaseModel):
    """A rule's output: spine status, reason codes and, where one exists, the exception path."""

    model_config = {"extra": "forbid"}

    status: Literal["allow", "escalate", "reject"]
    codes: list[str]
    exception_path: str = ""


# Illustrative, not from the text: the account's sector limit and the reference price.
SECTOR_LIMIT = 0.60
PRICE = 42.15


def sector_weight_after(portfolio: PortfolioState, symbol: str, notional: float) -> float:
    """Real-time sector weight after a buy, from the spine portfolio's sector map."""
    sector = portfolio.symbol_sector[symbol]
    exposure = sum(v for s, v in portfolio.current_exposure.items() if portfolio.symbol_sector.get(s) == sector)
    return (exposure + notional) / portfolio.current_value


def child_order_rule(quantity: int, remaining_parent: int, displayed_size: Optional[int],
                     sector_weight: Optional[float], sector_limit: Optional[float]) -> RuleResult:
    """The printed rule: reject above 15% of remaining parent, 5% of displayed size, or the sector limit."""
    inputs = (quantity, remaining_parent, displayed_size, sector_weight, sector_limit)
    if any(x is None or not math.isfinite(x) for x in inputs) or quantity <= 0:
        return RuleResult(status="reject", codes=["MISSING_INPUT"])
    codes = [code for code, breached in (
        ("PARENT_FRACTION_15PCT", quantity > 0.15 * remaining_parent),
        ("DISPLAYED_SIZE_5PCT", quantity > 0.05 * displayed_size),
        ("SECTOR_CONCENTRATION", sector_weight > sector_limit),
    ) if breached]
    return RuleResult(status="reject" if codes else "allow", codes=codes or ["PASS"])


def safe_fallback_quantity(remaining_parent: int, displayed_size: int) -> int:
    """Largest quantity inside both size caps; it must still pass the full rule before use."""
    return math.floor(min(0.15 * remaining_parent, 0.05 * displayed_size))


SHIELD_SPEC: dict[str, str] = {  # Example shield specification, as printed
    "Rule name": "Restricted-list block",
    "Policy source": "Firm restricted-list policy and trading-supervision procedure",
    "Input fields": "Account ID, symbol, issuer ID, order side, timestamp, list version",
    "Computation": "Check issuer and related instruments against current restricted list",
    "Threshold": "Any match returns reject",
    "Output": "Reject with reason code RESTRICTED_ISSUER",
    "Test cases": "Direct match, issuer mapping match, stale list, missing symbol, false positive override request",
    "Owner": "Compliance technology owner and trading compliance owner",
    "Exception path": "No agent override. Human compliance approval required through case-management workflow",
    "Logging": "Store rule version, list version, input payload hash, output, and escalation ID",
}


class RestrictedList(BaseModel):
    """A versioned list of restricted issuers, stamped with the step it was published."""

    model_config = {"extra": "forbid"}

    version: str
    as_of_step: int
    issuers: list[str]


# Illustrative, not from the text: list freshness window, issuer ids and a fictional option symbol.
MAX_LIST_AGE_STEPS = 1
ISSUER_OF = {"GME": "ISS-0042", "GME-C25": "ISS-0042", "AAPL": "ISS-0007"}
LISTING = RestrictedList(version="rl-118", as_of_step=10, issuers=["ISS-0042"])


def restricted_issuer_rule(symbol: str, issuer_of: dict[str, str], listing: RestrictedList, now_step: int,
                           override_requested: bool = False) -> RuleResult:
    """Restricted-list block: the spine's restricted-list check on the issuer-expanded symbol set."""
    if now_step - listing.as_of_step > MAX_LIST_AGE_STEPS:
        return RuleResult(status="reject", codes=["RESTRICTED_LIST_STALE"])
    if not symbol or symbol not in issuer_of:
        return RuleResult(status="reject", codes=["SYMBOL_UNMAPPED"])
    related = [s for s, issuer in issuer_of.items() if issuer in listing.issuers]
    probe = ProposedAction(symbol=symbol, side="BUY", notional_value=0.0, rationale="restricted-list probe")
    if DeterministicRiskShield(math.inf, related).evaluate(probe).status == "reject":
        # override_requested is deliberately unused: the specification allows no agent override.
        return RuleResult(status="reject", codes=["RESTRICTED_ISSUER"], exception_path="case-management")
    return RuleResult(status="allow", codes=["PASS"])


def spec_test_cases() -> list[tuple[str, str, str]]:
    """The specification's five printed test cases: (case, expected code, observed code)."""
    observed = {
        "direct match": restricted_issuer_rule("GME", ISSUER_OF, LISTING, 10),
        "issuer mapping match": restricted_issuer_rule("GME-C25", ISSUER_OF, LISTING, 10),
        "stale list": restricted_issuer_rule("AAPL", ISSUER_OF, LISTING, 12),
        "missing symbol": restricted_issuer_rule("", ISSUER_OF, LISTING, 10),
        "false positive override request": restricted_issuer_rule("GME", ISSUER_OF, LISTING, 10, True),
    }
    expected = ["RESTRICTED_ISSUER", "RESTRICTED_ISSUER", "RESTRICTED_LIST_STALE", "SYMBOL_UNMAPPED",
                "RESTRICTED_ISSUER"]
    return [(case, exp, result.codes[0]) for (case, result), exp in zip(observed.items(), expected)]


def demo_child_orders() -> list[tuple[str, int, RuleResult]]:
    """The child-order rule on an oversized child, its safe fallback, a sector breach and a missing input."""
    book = make_base_portfolio()
    crowded = book.model_copy(update={"current_exposure": book.current_exposure | {"NVDA": 350_000.0}})

    def check(qty: int, portfolio: PortfolioState, displayed: Optional[int] = 45_000) -> RuleResult:
        weight = sector_weight_after(portfolio, "AAPL", qty * PRICE)
        return child_order_rule(qty, 100_000, displayed, weight, SECTOR_LIMIT)

    fallback = safe_fallback_quantity(100_000, 45_000)
    return [("oversized child", 24_000, check(24_000, book)), ("safe fallback", fallback, check(fallback, book)),
            ("crowded sector", 1_500, check(1_500, crowded)), ("no displayed size", 1_000, check(1_000, book, None))]


def main() -> None:
    """Print the shield outcome map, the child-order rule and the specification's test cases."""
    print("Shield outcomes -> spine status / route")
    for outcome, (status, route) in SHIELD_OUTCOMES.items():
        print(f"  {outcome:<25} {status:<8} {route}")
    print("\nChild-order rule (15% remaining parent, 5% displayed, sector limit)")
    for name, qty, result in demo_child_orders():
        print(f"  {name:<18} qty {qty:>6,}  {result.status:<7} {', '.join(result.codes)}")
    print(f"\n{SHIELD_SPEC['Rule name']}: {SHIELD_SPEC['Output']}")
    for case, expected, observed in spec_test_cases():
        verdict = "pass" if expected == observed else "FAIL"
        print(f"  {case:<32} expected {expected:<22} observed {observed:<22} {verdict}")


if __name__ == "__main__":
    main()
