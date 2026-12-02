"""What a shield decision says about itself: its rules, its reason and the limits it records.

A decision is the audit record, so it claims the checks that ran and no others. The records and the verdicts in
the first half were written down before the record could say that the tail-probability limit is not enforced.
With `reject_on_tail_probability` on, its default, the whole record stays as it was; on or off, so do the verdicts.
"""
from __future__ import annotations

from typing import Any, NamedTuple, Optional

import pytest

from agentic_spine import (DistributionalRiskShield, DistributionalShieldDecision, PortfolioState, ProposedAction,
                           core_policy, make_base_portfolio)

SEED, N_SIMS = 20260131, 20_000
BOOK = make_base_portfolio()
NO_ADV = BOOK.model_copy(update={"adv_notional": {}})
THIN = BOOK.model_copy(update={"adv_notional": {**BOOK.adv_notional, "NVDA": 500_000.0}})
BROKEN = BOOK.model_copy(update={"current_exposure": {**BOOK.current_exposure, "OIL": float("nan")}})

RULES = ["RESTRICTED_LIST_CHECK", "NOTIONAL_LIMIT_CHECK", "RISK_UNIVERSE_CHECK", "LONG_ONLY_CHECK",
         "GROSS_EXPOSURE_CHECK", "CONCENTRATION_CHECK", "LIQUIDITY_ADV_CHECK", "DISTRIBUTIONAL_VAR_CHECK",
         "DISTRIBUTIONAL_CVAR_CHECK", "TAIL_PROBABILITY_CHECK", "METRIC_SANITY_CHECK"]
FIELDS = ["audit_id", "status", "reason", "deterministic_rules", "distributional_report", "proposal_payload"]
DIAGNOSTICS = {"distribution": "normal", "student_t_df": None, "stress_multiplier": 1.0,
               "policy_name": "Core teaching policy", "loss_limit": 80_000.0, "max_var_95": 75_000.0,
               "max_cvar_95": 95_000.0, "max_symbol_weight": 0.45, "max_gross_exposure_multiple": 1.6,
               "max_adv_fraction": 0.15}


def decide(order: str, book: PortfolioState = BOOK, settings: Optional[dict[str, Any]] = None,
           **policy_changes: Any) -> DistributionalShieldDecision:
    """The decision on an order such as "BUY NVDA 500,000" under the teaching policy with some of its fields changed."""
    side, symbol, notional = order.split()
    proposal = ProposedAction(symbol=symbol, side=side, notional_value=float(notional.replace(",", "")), rationale="r")
    policy = core_policy().model_copy(update=policy_changes)
    settings = {"n_simulations": N_SIMS, "random_seed": SEED, **(settings or {})}
    return DistributionalRiskShield(policy, **settings).evaluate(proposal, book)


class Case(NamedTuple):
    """One way through the gates and the record it leaves; `n_rules` counts from the start of RULES."""

    order: str
    status: str
    n_rules: int
    reason: str
    figures: Optional[tuple[float, float, float]] = None      # VaR, CVaR, probability; None before the simulation
    inputs: dict[str, Any] = {}                               # further arguments of `decide`
    diagnostics: dict[str, Any] = {}                          # where they differ from DIAGNOSTICS


CASES = {
    "restricted": Case("BUY GME 250,000", "reject", 1, "Symbol GME is restricted."),
    "notional": Case("BUY AAPL 1,200,000", "reject", 2, "Notional $1,200,000.00 exceeds desk limit $1,000,000.00."),
    "universe": Case("BUY ZZZZ 10,000", "reject", 3, "Symbol ZZZZ is outside the approved risk universe."),
    "long only": Case("SELL JPM 300,000", "reject", 4,
                      "SELL JPM would take JPM exposure to $-100,000 under a long-only policy."),
    "gross": Case("BUY EURUSD 500,000", "reject", 5, "Gross exposure multiple 1.13 exceeds limit 1.00.",
                  inputs={"max_gross_exposure_multiple": 1.0}),
    "concentration": Case("BUY AAPL 800,000", "reject", 6, "Single-symbol exposure 58.00% exceeds limit 45.00%."),
    "liquidity rejects": Case("BUY NVDA 100,000", "reject", 7, "Trade consumes 20.00% of ADV, above limit 15.00%.",
                              inputs={"book": THIN, "escalate_on_liquidity": False}),
    "simulation fails": Case("BUY AAPL 100,000", "reject", 10, "Shield failed closed on ValueError: student_t_df must "
                             "be greater than 2 for a finite covariance.",
                             inputs={"settings": {"distribution": "student_t", "student_t_df": 2}}),
    "not finite": Case("BUY AAPL 100,000", "reject", 11, "Distributional risk metrics are not finite; failing closed.",
                       (float("nan"), float("nan"), 0.0), {"book": BROKEN}),
    "tail probability": Case("BUY TSLA 800,000", "reject", 11, "Tail-loss probability 8.85% exceeds limit 5.00%.",
                             (98_317.0371, 123_551.9750, 0.0885)),
    "fat tails": Case("BUY NVDA 500,000", "reject", 11, "Tail-loss probability 6.67% exceeds limit 5.00%.",
                      (90_782.6521, 130_013.4451, 0.06665),
                      {"settings": {"distribution": "student_t", "stress_multiplier": 1.5}},
                      {"distribution": "student_t", "student_t_df": 5, "stress_multiplier": 1.5}),
    "liquidity": Case("BUY NVDA 100,000", "escalate", 11, "Trade consumes 20.00% of ADV, above limit 15.00%.",
                      (58_426.6980, 74_265.5665, 0.01305), {"book": THIN}),
    "no volume": Case("BUY NVDA 100,000", "escalate", 11,
                      "No usable ADV estimate for NVDA; liquidity cannot be verified.",
                      (58_426.6980, 74_265.5665, 0.01305), {"book": NO_ADV}),
    "cvar": Case("BUY NVDA 500,000", "escalate", 11, "CVaR 95% $98,245.88 exceeds limit $95,000.00.",
                 (77_932.0575, 98_245.8780, 0.0455)),
    "var": Case("BUY NVDA 500,000", "escalate", 11, "VaR 95% $77,932.06 exceeds limit $75,000.00.",
                (77_932.0575, 98_245.8780, 0.0455), {"max_cvar_95": 200_000.0}, {"max_cvar_95": 200_000.0}),
    "allowed": Case("BUY AAPL 100,000", "allow", 11, "All deterministic and distributional checks passed.",
                    (57_211.9221, 72_226.5350, 0.011)),
}

# The verdicts on 100,000, 400,000, 600,000 and 800,000 with a probability limit of 2.7%: the first letter with the
# switch on, the second with it off; a is allow, e is escalate and r is reject.
VERDICTS = {
    "BUY AAPL": "aa aa rr rr", "SELL AAPL": "aa aa aa rr",
    "BUY MSFT": "aa aa ra rr", "SELL MSFT": "aa aa rr rr",
    "BUY TSLA": "aa re re re", "SELL TSLA": "aa rr rr rr",
    "BUY NVDA": "aa ra re re", "SELL NVDA": "aa rr rr rr",
    "BUY JPM": "aa aa ra re", "SELL JPM": "aa rr rr rr",
    "BUY TLT": "aa aa aa aa", "SELL TLT": "aa rr rr rr",
    "BUY EURUSD": "aa aa aa aa", "SELL EURUSD": "aa rr rr rr",
    "BUY OIL": "aa aa aa ra", "SELL OIL": "rr rr rr rr",
    "BUY HY_CDS": "aa aa aa aa", "SELL HY_CDS": "rr rr rr rr",
    "BUY US10Y": "aa aa aa aa", "SELL US10Y": "rr rr rr rr",
}


@pytest.mark.parametrize("case", CASES.values(), ids=list(CASES))
def test_with_the_switch_on_the_whole_record_is_the_one_written_down(case: Case) -> None:
    decision = decide(case.order, **case.inputs)
    assert list(decision.model_dump()) == FIELDS
    assert (decision.status, decision.reason) == (case.status, case.reason)
    assert decision.deterministic_rules == RULES[:case.n_rules]
    report = decision.distributional_report
    assert (report is None) == (case.figures is None)
    if report is not None:
        assert (report.var_95, report.cvar_95, report.probability_loss_exceeds_limit) == pytest.approx(
            case.figures, rel=1e-6, nan_ok=True)
        assert list(report.diagnostics.items()) == list({**DIAGNOSTICS, **case.diagnostics}.items())


@pytest.mark.parametrize("trade", VERDICTS)
def test_the_verdicts_are_the_ones_written_down_with_the_switch_on_and_off(trade: str) -> None:
    found = ["".join(decide(f"{trade} {notional}", max_probability_loss_exceeds_limit=0.027,
                            reject_on_tail_probability=switch).status[0] for switch in (True, False))
             for notional in ("100,000", "400,000", "600,000", "800,000")]
    assert " ".join(found) == VERDICTS[trade]
