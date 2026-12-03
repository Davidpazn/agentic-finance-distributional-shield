"""What a shield decision says about itself: its rules, its reason and the limits it records.

With the tail-probability limit switched off, a decision must not claim that the limit was checked. The records and
the verdicts in the first half were written down before the record could say that the limit is not enforced. With
`reject_on_tail_probability` on, its default, the whole record stays as it was; on or off, so do the verdicts.

The last part is about a policy or a shield that is not valid: every order is refused, and the record says which field
is the cause.
"""
from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction
from importlib import import_module
from types import SimpleNamespace
from typing import Any, NamedTuple, Optional

import numpy as np
import pytest
from pydantic import BaseModel, Field, field_validator, model_validator

from agentic_spine import (DeterministicRiskShield, DistributionalRiskShield, DistributionalShieldDecision,
                           PortfolioState, ProposedAction, RiskPolicy, core_policy, make_base_portfolio)
from experiments.execution_spine import b3_audit_rows, build_packet, run_b3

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


# --------------------------------------------------------------------------- #
# Valid in other forms: the shield reads a policy as it is, and records it so
# --------------------------------------------------------------------------- #
LIMITS = ["desk_risk_limit", "max_gross_exposure_multiple", "max_symbol_weight", "max_adv_fraction", "max_var_95",
          "max_cvar_95", "loss_limit"]                                # and the probability, which cannot be above one


def as_json(decision: DistributionalShieldDecision) -> str:
    return decision.model_dump_json(exclude={"audit_id"})


@pytest.mark.parametrize("order, inputs, status, reason, recorded", [
    # `model_copy` leaves a whole number a whole number, and so does the record.
    ("BUY NVDA 500,000", {"max_cvar_95": 95_000}, "escalate", "CVaR 95% $98,245.88 exceeds limit $95,000.00.",
     '"max_cvar_95":95000,'),
    # Infinity is how a policy says that there is no limit. JSON has no word for it.
    ("BUY NVDA 500,000", {"max_var_95": float("inf"), "max_cvar_95": float("inf")}, "allow",
     "All deterministic and distributional checks passed.", '"max_var_95":null,"max_cvar_95":null,'),
    ("BUY TSLA 800,000", {"book": THIN, **dict.fromkeys(LIMITS, float("inf"))}, "allow",
     "All deterministic and distributional checks passed.", '"loss_limit":null,'),
    ("BUY AAPL 1,200,000", {"desk_risk_limit": Decimal(1_000_000)}, "reject",
     "Notional $1,200,000.00 exceeds desk limit $1,000,000.00.", '"distributional_report":null'),
    ("BUY NVDA 400,000", {"max_probability_loss_exceeds_limit": np.float32(0.03)}, "reject",
     "Tail-loss probability 3.58% exceeds limit 3.00%.", '"loss_limit":80000.0,'),
    ("BUY GME 250,000", {"restricted_list": (" gme ", "AMC")}, "reject", "Symbol GME is restricted.",
     '"deterministic_rules":["RESTRICTED_LIST_CHECK"]'),
    ("BUY GME 250,000", {"restricted_list": {"GME"}}, "reject", "Symbol GME is restricted.",
     '"deterministic_rules":["RESTRICTED_LIST_CHECK"]'),
    # A text counts as on, so these two are stricter than validation, which reads "false" as off.
    ("SELL JPM 300,000", {"long_only": "false"}, "reject", CASES["long only"].reason, '"LONG_ONLY_CHECK"]'),
    ("BUY TSLA 800,000", {"reject_on_tail_probability": "false"}, "reject", CASES["tail probability"].reason,
     '"TAIL_PROBABILITY_CHECK"'),
], ids=["whole number", "no VaR and CVaR limit", "no limit but the probability", "Decimal", "float32", "tuple", "set",
        "long_only as text", "reject_on_tail_probability as text"])
def test_a_valid_policy_is_read_as_it_is(order: str, inputs: dict[str, Any], status: str, reason: str,
                                         recorded: str) -> None:
    decision = decide(order, **inputs)
    assert (decision.status, decision.reason) == (status, reason)
    assert recorded in as_json(decision)


@pytest.mark.parametrize("switch, plain", [(1, True), (np.True_, True), (0, False), (np.False_, False)],
                         ids=["1", "np.True_", "0", "np.False_"])
@pytest.mark.parametrize("name", ["long_only", "reject_on_tail_probability", "escalate_on_liquidity"])
def test_a_switch_may_be_a_number(name: str, switch: Any, plain: bool) -> None:
    for order in ("SELL JPM 300,000", "BUY NVDA 100,000", "BUY NVDA 400,000"):
        inputs = {"book": THIN, "max_probability_loss_exceeds_limit": 0.01}
        decision = decide(order, **inputs, **{name: switch})
        assert as_json(decision) == as_json(decide(order, **inputs, **{name: plain}))
        assert decision.deterministic_rules[0] == "RESTRICTED_LIST_CHECK"


@pytest.mark.parametrize("settings, plain", [
    ({"n_simulations": np.int64(N_SIMS)}, {}),
    ({"random_seed": np.int64(SEED)}, {}),
    ({"random_seed": [SEED, 1]}, {"random_seed": np.random.SeedSequence([SEED, 1])}),
    ({"student_t_df": 2}, {}),                                                   # normal returns have no use for it
    ({"student_t_df": None}, {}),
    ({"stress_label": np.str_("base")}, {}),
], ids=["n_simulations", "random_seed", "two seeds", "a df that is not used", "no df", "stress_label"])
def test_a_shield_takes_numpy_numbers_and_seeds(settings: dict[str, Any], plain: dict[str, Any]) -> None:
    verdicts = {"BUY AAPL 100,000": "allow", "BUY NVDA 500,000": "escalate", "BUY TSLA 800,000": "reject"}
    for order, status in verdicts.items():
        decision = decide(order, settings=settings)
        assert as_json(decision) == as_json(decide(order, settings=plain))
        assert (decision.status, decision.deterministic_rules) == (status, RULES)


@pytest.mark.parametrize("df", [2, 0, float("nan"), None, "5"])
def test_student_t_returns_need_a_df_above_two(df: Any) -> None:
    decision = decide("BUY AAPL 100,000", settings={"distribution": "student_t", "student_t_df": df})
    assert decision.status == "reject" and "fail" in decision.reason and "closed" in decision.reason


def test_a_stress_multiplier_below_one_is_taken_as_it_is() -> None:
    """Calmer markets are a setting like any other, and the record says so."""
    decision = decide("BUY NVDA 500,000", settings={"stress_multiplier": 0.25})
    plain = decide("BUY NVDA 500,000").distributional_report
    assert (decision.status, decision.distributional_report.diagnostics["stress_multiplier"]) == ("allow", 0.25)
    assert decision.distributional_report.var_95 == pytest.approx(plain.var_95 / 2, rel=0.02)


def test_a_liquidity_switch_may_be_a_text_that_means_on() -> None:
    inputs = {"book": THIN, "max_probability_loss_exceeds_limit": 0.05}
    decision = decide("BUY NVDA 100,000", **inputs, escalate_on_liquidity="true")
    assert as_json(decision) == as_json(decide("BUY NVDA 100,000", **inputs)) and decision.status == "escalate"


def test_twenty_simulations_are_the_fewest() -> None:
    """Enough for one loss in the worst 5%. The record says how many there were."""
    decision = decide("BUY AAPL 100,000", settings={"n_simulations": 20})
    assert decision.status in ("allow", "escalate", "reject") and decision.deterministic_rules == RULES
    assert decision.distributional_report.simulated_losses == 20


@pytest.mark.parametrize("limit, restricted, order, status, rules, reason", [
    (1_000_000.0, ["GME"], "BUY AAPL 1,000,000", "allow", 2, "All deterministic checks passed."),
    (1_000_000, ["GME"], "BUY AAPL 1,200,000", "reject", 2,
     "Notional $1,200,000.00 exceeds desk limit $1,000,000.00."),
    (Decimal(1_000_000), [], "BUY AAPL 1,200,000", "reject", 2,
     "Notional $1,200,000.00 exceeds desk limit $1,000,000.00."),
    (float("inf"), [], "BUY AAPL 1,000,000,000", "allow", 2, "All deterministic checks passed."),
    (0, [], "BUY AAPL 1", "reject", 2, "Notional $1.00 exceeds desk limit $0.00."),
    (1_000_000.0, [" gme "], "BUY GME 1", "reject", 1, "Symbol GME is restricted."),
    (1_000_000.0, ("GME",), "BUY GME 1", "reject", 1, "Symbol GME is restricted."),
    (1_000_000.0, (name for name in ["GME"]), "BUY GME 1", "reject", 1, "Symbol GME is restricted."),
], ids=["allowed", "whole number", "Decimal", "no limit", "no trade", "restricted", "tuple", "generator"])
def test_the_minimal_gate_decides_as_written_down(limit: Any, restricted: Any, order: str, status: str, rules: int,
                                                  reason: str) -> None:
    side, symbol, notional = order.split()
    proposal = ProposedAction(symbol=symbol, side=side, notional_value=float(notional.replace(",", "")), rationale="r")
    shield, names = DeterministicRiskShield(limit, restricted), ["RESTRICTED_LIST_CHECK", "NOTIONAL_LIMIT_CHECK"]
    for _ in range(2):
        assert list(shield.evaluate(proposal).model_dump().values()) == [status, reason, names[:rules]]


# --------------------------------------------------------------------------- #
# With the switch off: the record says that the limit is not enforced
# --------------------------------------------------------------------------- #
OFF = {"reject_on_tail_probability": False}
RULES_OFF = [rule if rule != "TAIL_PROBABILITY_CHECK" else "TAIL_PROBABILITY_NOT_ENFORCED" for rule in RULES]
NOT_ENFORCED = "which the policy does not enforce (reject_on_tail_probability is off)."
NO_BREACH = ("All enforced checks passed. "
             "The tail-loss probability limit is not enforced (reject_on_tail_probability is off).")


@pytest.mark.parametrize("case", CASES.values(), ids=list(CASES))
def test_with_the_switch_off_no_record_claims_the_check(case: Case) -> None:
    decision = decide(case.order, **{**case.inputs, **OFF})
    assert decision.deterministic_rules == RULES_OFF[:case.n_rules]
    assert "TAIL_PROBABILITY_CHECK" not in " | ".join(decision.deterministic_rules)      # as the audit log joins them
    assert decision.reason != "All deterministic and distributional checks passed."
    report = decision.distributional_report
    if report is not None:                                     # the switch and the limit, after what is always there
        recorded = {**DIAGNOSTICS, **case.diagnostics, "reject_on_tail_probability": False,
                    "max_probability_loss_exceeds_limit": 0.05}
        assert list(report.diagnostics.items()) == list(recorded.items())


@pytest.mark.parametrize("order, inputs, status, reason", [
    ("BUY NVDA 400,000", {}, "allow",
     f"All enforced checks passed. Tail-loss probability 3.58% exceeds limit 3.00%, {NOT_ENFORCED}"),
    ("BUY NVDA 600,000", {}, "escalate",
     "CVaR 95% $104,542.81 exceeds limit $95,000.00. "
     f"Tail-loss probability 5.54% exceeds limit 3.00%, {NOT_ENFORCED}"),
    ("BUY NVDA 500,000", {"max_cvar_95": 200_000.0}, "escalate",
     "VaR 95% $77,932.06 exceeds limit $75,000.00. "
     f"Tail-loss probability 4.55% exceeds limit 3.00%, {NOT_ENFORCED}"),
    ("BUY NVDA 400,000", {"book": THIN}, "escalate",
     "Trade consumes 80.00% of ADV, above limit 15.00%. "
     f"Tail-loss probability 3.58% exceeds limit 3.00%, {NOT_ENFORCED}"),
])
def test_a_breach_that_is_let_through_is_in_the_reason(order: str, inputs: dict[str, Any], status: str,
                                                       reason: str) -> None:
    inputs = {**inputs, "max_probability_loss_exceeds_limit": 0.03}
    assert decide(order, **inputs).status == "reject"          # so this decision depends on the switch
    decision = decide(order, **{**inputs, **OFF})
    assert (decision.status, decision.reason) == (status, reason)
    assert decision.distributional_report.diagnostics["max_probability_loss_exceeds_limit"] == 0.03


def test_a_probability_equal_to_the_limit_is_not_a_breach() -> None:
    at_the_limit = decide("BUY NVDA 400,000", **OFF).distributional_report.probability_loss_exceeds_limit
    assert decide("BUY NVDA 400,000", max_probability_loss_exceeds_limit=at_the_limit).status == "allow"
    assert decide("BUY NVDA 400,000", max_probability_loss_exceeds_limit=at_the_limit, **OFF).reason == NO_BREACH


def test_an_allow_without_a_breach_does_not_say_that_all_checks_passed() -> None:
    assert decide("BUY AAPL 100,000", **OFF).reason == NO_BREACH


@pytest.mark.parametrize("name", ["liquidity", "no volume", "cvar", "var"])
def test_an_escalation_without_a_breach_gives_the_reason_it_always_gave(name: str) -> None:
    case = CASES[name]
    assert decide(case.order, **{**case.inputs, **OFF}).reason == case.reason


# The policy's own validation takes more than floats for a limit, and the shield reads the limit as the policy holds it.
def recorded_limit(decision: DistributionalShieldDecision) -> Any:
    """The limit as a reader of the decision's JSON finds it, which must be JSON for everyone: no NaN, no Infinity."""
    json.dumps(decision.model_dump(mode="json"), allow_nan=False)
    return json.loads(decision.model_dump_json())["distributional_report"]["diagnostics"][
        "max_probability_loss_exceeds_limit"]


@pytest.mark.parametrize("limit, recorded, finding", [
    ("0.03", "'0.03'", "cannot be compared with limit '0.03'"),
    (np.array("0.03"), "array('0.03', dtype='<U4')", "cannot be compared with limit array('0.03', dtype='<U4')"),
    (Fraction(3, 100), 0.03, "exceeds limit 3.00%"),
    (Decimal("0.03"), 0.03, "exceeds limit 3.00%"),
    (np.float32(0.03), float(np.float32(0.03)), "exceeds limit 3.00%"),
    (0, 0.0, "exceeds limit 0.00%"),
], ids=["text", "text array", "Fraction", "Decimal", "float32", "int"])
def test_the_reason_says_so_when_the_limit_is_broken_or_cannot_be_compared(limit: Any, recorded: Any,
                                                                           finding: str) -> None:
    for order, status, reason, probability in (
        ("BUY NVDA 400,000", "allow", "All enforced checks passed.", "3.58%"),
        ("BUY NVDA 600,000", "escalate", "CVaR 95% $104,542.81 exceeds limit $95,000.00.", "5.54%"),
    ):
        decision = decide(order, max_probability_loss_exceeds_limit=limit, **OFF)
        assert decision.status == status
        assert decision.reason == f"{reason} Tail-loss probability {probability} {finding}, {NOT_ENFORCED}"
        assert recorded_limit(decision) == recorded


def test_an_array_of_one_number_is_recorded_as_one_if_the_policy_takes_it() -> None:
    """It depends on numpy: an older one turns such an array into a number, and so validation accepts it."""
    limit = np.array([0.03])
    decision = decide("BUY NVDA 400,000", max_probability_loss_exceeds_limit=limit, **OFF)
    try:
        float(limit)
    except TypeError:
        assert_refused(decision, "max_probability_loss_exceeds_limit")
    else:
        assert (decision.status, recorded_limit(decision)) == ("allow", "array([0.03])")


def test_the_reason_names_no_breach_when_the_limit_is_kept() -> None:
    decision = decide("BUY NVDA 600,000", max_probability_loss_exceeds_limit=Fraction(1, 2), **OFF)
    assert (decision.status, decision.reason) == ("escalate", "CVaR 95% $104,542.81 exceeds limit $95,000.00.")
    assert recorded_limit(decision) == 0.5


def test_a_decision_does_not_change_after_it_is_issued(monkeypatch: pytest.MonkeyPatch) -> None:
    """A subclass may keep the report of a simulation and hand it out again, to a shield with another policy too."""
    proposal = ProposedAction(symbol="NVDA", side="BUY", notional_value=400_000.0, rationale="r")
    on, off = (DistributionalRiskShield(core_policy().model_copy(update=switch), N_SIMS, SEED) for switch in ({}, OFF))
    report = on._simulate_loss_distribution(proposal, BOOK)
    for shield in (on, off):
        monkeypatch.setattr(shield, "_simulate_loss_distribution", lambda **_: report)
    issued = on.evaluate(proposal, BOOK)
    as_issued = issued.model_dump_json()
    assert off.evaluate(proposal, BOOK).distributional_report.diagnostics["reject_on_tail_probability"] is False
    assert issued.model_dump_json() == as_issued
    again = on.evaluate(proposal, BOOK)
    assert again.model_dump_json(exclude={"audit_id"}) == issued.model_dump_json(exclude={"audit_id"})


def test_a_row_of_the_audit_log_says_it_too() -> None:
    """The log of the execution spine has the reason and the rules of a decision, and not its recorded limits."""
    policy = core_policy().model_copy(update=OFF)
    shield, packet = DistributionalRiskShield(policy, n_simulations=2_000, random_seed=SEED), build_packet()
    rows = b3_audit_rows(packet, run_b3(packet, shield, BOOK), BOOK, policy, SEED, 2_000, "run")
    assert [row["status"] for row in rows] == ["allow"] * 4 + ["reject"] * 3 + ["schema_reject"]
    for row in rows:
        assert "TAIL_PROBABILITY_CHECK" not in row["rules"]
        assert ("TAIL_PROBABILITY_NOT_ENFORCED" in row["rules"]) == row["distributional_evaluated"]
        assert ("reject_on_tail_probability is off" in row["reason"]) == (row["status"] == "allow")


# --------------------------------------------------------------------------- #
# A policy or a shield that is not valid is refused
# --------------------------------------------------------------------------- #
NAN, INF = float("nan"), float("inf")
LEVERED = BOOK.model_copy(update={"current_exposure": {
    **dict.fromkeys(BOOK.symbols, 0.0), "US10Y": 600_000.0, "EURUSD": 1_100_000.0, "HY_CDS": -1_100_000.0,
    "TLT": 800_000.0}})
# For each limit an order that this limit stops, and no other: with the limit out of the way the order is allowed.
STOPPED_BY = {
    "desk_risk_limit": ("BUY US10Y 1,100,000", {}, "reject"),
    "max_gross_exposure_multiple": ("BUY US10Y 500,000", {"book": LEVERED}, "reject"),
    "max_symbol_weight": ("BUY TLT 1,000,000", {}, "reject"),
    "max_adv_fraction": ("BUY NVDA 100,000", {"book": THIN}, "escalate"),
    "max_var_95": ("BUY NVDA 500,000", {"max_cvar_95": 200_000.0}, "escalate"),
    "max_cvar_95": ("BUY NVDA 500,000", {"max_var_95": 200_000.0}, "escalate"),
    "loss_limit": ("BUY NVDA 400,000", {"max_probability_loss_exceeds_limit": 0.03}, "reject"),
    "max_probability_loss_exceeds_limit": ("BUY NVDA 400,000", {"max_probability_loss_exceeds_limit": 0.03}, "reject"),
}


def assert_refused(decision: DistributionalShieldDecision, *names: str, what: str = "risk policy is",
                   rule: str = "POLICY_VALIDITY_CHECK") -> None:
    """A reject before any gate, under a rule of its own, with the fields in the reason, in JSON that everyone reads."""
    assert decision.status == "reject"
    assert decision.reason == f"The {what} not valid ({', '.join(names)}); failing closed."
    assert (decision.deterministic_rules, decision.distributional_report) == ([rule], None)
    json.dumps(decision.model_dump(mode="json"), allow_nan=False)


@pytest.mark.parametrize("limit", STOPPED_BY)
def test_each_limit_has_an_order_that_it_alone_stops(limit: str) -> None:
    order, inputs, status = STOPPED_BY[limit]
    assert decide(order, **inputs).status == status
    out_of_the_way = 1.0 if limit == "max_probability_loss_exceeds_limit" else INF
    assert decide(order, **{**inputs, limit: out_of_the_way}).status == "allow"


@pytest.mark.parametrize("value", [NAN, None, -INF, -1.0, "unlimited"], ids=["nan", "None", "-inf", "negative", "text"])
@pytest.mark.parametrize("limit", STOPPED_BY)
def test_a_limit_that_fails_the_policys_validation_is_refused(limit: str, value: Any) -> None:
    """Nothing is greater than NaN, so a limit of NaN used to let the order through."""
    order, inputs, _ = STOPPED_BY[limit]
    assert_refused(decide(order, **{**inputs, limit: value}), limit)


@pytest.mark.parametrize("limit", [None, "3%", NAN, INF, np.array([0.03, 0.04]), Decimal("NaN"), Decimal("1e400")],
                         ids=["None", "text", "nan", "inf", "two numbers", "Decimal NaN", "Decimal too large"])
def test_a_limit_that_is_not_enforced_has_to_be_valid_too(limit: Any) -> None:
    for switch in (True, False):
        assert_refused(decide("BUY AAPL 100,000", max_probability_loss_exceeds_limit=limit,
                              reject_on_tail_probability=switch), "max_probability_loss_exceeds_limit")


@pytest.mark.parametrize("field, make, order, inputs", [
    ("restricted_list", lambda: "AAPL", "BUY AAPL 100,000", {}),                         # read letter by letter
    ("restricted_list", lambda: None, "BUY AAPL 100,000", {}),
    ("restricted_list", lambda: ["GME", None], "BUY AAPL 100,000", {}),
    ("restricted_list", lambda: [b"AAPL"], "BUY AAPL 100,000", {}),                      # equal to no symbol
    ("restricted_list", lambda: iter(["AAPL"]), "BUY AAPL 100,000", {}),                 # empty the second time
    ("restricted_list", lambda: (name for name in ["AAPL"]), "BUY AAPL 100,000", {}),
    ("long_only", lambda: None, "SELL JPM 300,000", {}),
    ("long_only", lambda: "", "SELL JPM 300,000", {}),
    ("reject_on_tail_probability", lambda: None, "BUY TSLA 800,000", {}),
    ("reject_on_tail_probability", lambda: np.array([True, False]), "BUY TSLA 800,000", {}),
    ("escalate_on_liquidity", lambda: None, "BUY NVDA 100,000", {"book": THIN}),
    ("escalate_on_liquidity", lambda: "false", "BUY NVDA 100,000", {"book": THIN}),      # off, and a text counts as on
    ("escalate_on_liquidity", lambda: b"off", "BUY NVDA 100,000", {"book": THIN}),
    ("name", lambda: None, "BUY AAPL 100,000", {}),
    ("max_var", lambda: 50_000.0, "BUY AAPL 100,000", {}),                               # no such field
], ids=["one text", "no list", "an entry that is None", "bytes", "iterator", "generator", "long_only None",
        "long_only empty", "tail switch None", "tail switch twice", "liquidity switch None", "liquidity switch as text",
        "liquidity switch as bytes", "name", "misspelt field"])
def test_a_field_that_is_not_a_number_is_held_to_its_validation_too(field: str, make: Any, order: str,
                                                                   inputs: dict[str, Any]) -> None:
    policy = core_policy().model_copy(update={field: make()})
    shield, (side, symbol, notional) = DistributionalRiskShield(policy, N_SIMS, SEED), order.split()
    proposal = ProposedAction(symbol=symbol, side=side, notional_value=float(notional.replace(",", "")), rationale="r")
    for _ in range(2):
        assert_refused(shield.evaluate(proposal, inputs.get("book", BOOK)), field)


def test_the_reason_names_every_field_once_in_the_order_of_the_policy() -> None:
    assert_refused(decide("BUY GME 1", loss_limit=NAN, max_var_95=None, restricted_list=[None, 1]),
                   "restricted_list", "max_var_95", "loss_limit")


def test_a_policy_without_one_of_its_limits_is_refused() -> None:
    policy = RiskPolicy.model_construct(**core_policy().model_dump(exclude={"max_probability_loss_exceeds_limit"}))
    for switch in (True, False):
        policy.reject_on_tail_probability = switch
        shield = DistributionalRiskShield(policy, N_SIMS, SEED)
        proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
        assert_refused(shield.evaluate(proposal, BOOK), "max_probability_loss_exceeds_limit")


def test_a_policy_that_is_changed_after_the_shield_was_built_is_checked_again() -> None:
    policy, proposal = core_policy(), ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    shield = DistributionalRiskShield(policy, N_SIMS, SEED)
    valid = as_json(shield.evaluate(proposal, BOOK))
    policy.max_var_95 = NAN
    assert_refused(shield.evaluate(proposal, BOOK), "max_var_95")
    policy.max_var_95 = 75_000.0
    assert as_json(shield.evaluate(proposal, BOOK)) == valid
    shield.policy = policy.model_copy(update={"loss_limit": NAN})
    assert_refused(shield.evaluate(proposal, BOOK), "loss_limit")


@pytest.mark.parametrize("policy, name", [
    (None, "NoneType"), ({}, "dict"), (core_policy, "function"),
    (SimpleNamespace(**core_policy().model_dump()), "SimpleNamespace"),
], ids=["None", "dict", "function", "namespace"])
def test_what_is_not_a_model_is_no_policy(policy: Any, name: str) -> None:
    proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    assert_refused(DistributionalRiskShield(policy, N_SIMS, SEED).evaluate(proposal, BOOK), name)


class StricterPolicy(RiskPolicy):
    """A policy with a tighter limit and a check that looks at two fields together."""

    max_var_95: float = Field(gt=0.0, le=80_000.0)

    @model_validator(mode="after")
    def cvar_is_beyond_var(self) -> StricterPolicy:
        if self.max_cvar_95 < self.max_var_95:
            raise ValueError("CVaR is never below VaR.")
        return self


def test_a_subclass_is_held_to_its_own_validation() -> None:
    proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    policy = StricterPolicy(**core_policy().model_dump())
    shield = DistributionalRiskShield(policy, N_SIMS, SEED)
    assert as_json(shield.evaluate(proposal, BOOK)) == as_json(decide("BUY AAPL 100,000"))
    policy.max_var_95 = 90_000.0
    assert_refused(shield.evaluate(proposal, BOOK), "max_var_95")
    policy.max_var_95, policy.max_cvar_95 = 75_000.0, 70_000.0
    assert_refused(shield.evaluate(proposal, BOOK), "CVaR is never below VaR")           # no single field is the cause


class Desk(RiskPolicy):
    """A desk's own limits. A field that is declared again without its bound has none, and takes NaN."""

    desk_risk_limit: float = 1_000_000.0
    max_gross_exposure_multiple: float = 1.6
    max_symbol_weight: float = 0.45
    max_adv_fraction: float = 0.15
    max_var_95: float = 75_000.0
    max_cvar_95: float = 95_000.0
    loss_limit: float = 80_000.0
    max_probability_loss_exceeds_limit: float = 0.05
    watched: Any = None                                                  # a field that cannot be compared is not NaN


class Untyped(BaseModel):
    """A model that is not a RiskPolicy and takes anything."""

    model_config = {"extra": "allow"}


class Repairing(RiskPolicy):
    """Its validation passes, and the gate still reads the NaN."""

    @field_validator("*", mode="before")
    @classmethod
    def repair(cls, value: Any) -> Any:
        return 1.0 if value != value else value


@pytest.mark.parametrize("limit", STOPPED_BY)
def test_a_limit_of_nan_is_refused_whatever_the_class_accepts(limit: str) -> None:
    order, inputs, status = STOPPED_BY[limit]
    settings = {key: value for key, value in inputs.items() if key in RiskPolicy.model_fields}
    side, symbol, notional = order.split()
    proposal = ProposedAction(symbol=symbol, side=side, notional_value=float(notional.replace(",", "")), rationale="r")
    fields = {**core_policy().model_dump(), **settings}

    def ask(policy: Any) -> DistributionalShieldDecision:
        return DistributionalRiskShield(policy, N_SIMS, SEED).evaluate(proposal, inputs.get("book", BOOK))

    for policy in (Desk(**fields), Desk(**fields, watched=np.array([NAN, 1.0])), Untyped(**fields)):
        assert as_json(ask(policy)) == as_json(decide(order, **inputs)) and ask(policy).status == status
    for policy in (Desk(**{**fields, limit: NAN}), Desk(**{**fields, limit: "nan"}), Untyped(**{**fields, limit: NAN}),
                   Untyped(**{**fields, limit: np.float32("nan")}), Untyped(**{**fields, limit: np.array([NAN])}),
                   Untyped(**{**fields, limit: Decimal("NaN")}), Repairing(**fields).model_copy(update={limit: NAN}),
                   Desk(**fields).model_copy(update={limit: "nan", "reject_on_tail_probability": False})):
        assert_refused(ask(policy), limit)


PARAMETERS = {"what": "shield's parameters are", "rule": "PARAMETER_VALIDITY_CHECK"}


@pytest.mark.parametrize("name, value", [
    ("n_simulations", 0), ("n_simulations", 1), ("n_simulations", 19), ("n_simulations", NAN), ("n_simulations", None),
    ("random_seed", None), ("random_seed", np.random.default_rng(SEED)), ("random_seed", np.random.PCG64(SEED)),
    ("random_seed", np.random.RandomState(SEED)),
    ("distribution", "Normal"), ("distribution", "student-t"), ("distribution", None),
    ("stress_multiplier", 0.0), ("stress_multiplier", -1.0), ("stress_multiplier", NAN), ("stress_multiplier", INF),
    ("stress_multiplier", None), ("stress_multiplier", "2"),
    ("n_simulations", 1e5), ("n_simulations", "100"), ("stress_label", None), ("stress_label", 5),
], ids=["no simulation", "one simulation", "19 simulations", "n_simulations nan", "n_simulations None", "no seed",
        "generator", "bit generator", "old generator", "Normal", "student-t", "no distribution", "stress 0",
        "stress -1", "stress nan", "stress inf", "stress None", "stress as text", "1e5 simulations",
        "n_simulations as text", "no label", "a number as label"])
def test_a_parameter_that_makes_the_losses_meaningless_is_refused(name: str, value: Any) -> None:
    assert_refused(decide("BUY AAPL 100,000", settings={name: value}), name, **PARAMETERS)
    proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    shield = DistributionalRiskShield(core_policy(), N_SIMS, SEED)
    assert shield.evaluate(proposal, BOOK).status == "allow"
    setattr(shield, name, value)                                                         # after it was built
    assert_refused(shield.evaluate(proposal, BOOK), name, **PARAMETERS)


@pytest.mark.parametrize("df", [None, NAN, INF, "5"], ids=["None", "nan", "inf", "text"])
def test_a_df_that_student_t_returns_cannot_have_is_named(df: Any) -> None:
    settings = {"distribution": "student_t", "student_t_df": df}
    assert_refused(decide("BUY AAPL 100,000", settings=settings), "student_t_df", **PARAMETERS)
    assert decide("BUY AAPL 100,000", settings={"student_t_df": df}).status == "allow"   # normal returns do not use it


def test_the_policy_is_looked_at_before_the_parameters() -> None:
    settings = {"stress_multiplier": 0.0, "n_simulations": 0}
    assert_refused(decide("BUY GME 1", settings=settings), "n_simulations", "stress_multiplier", **PARAMETERS)
    assert_refused(decide("BUY GME 1", settings=settings, max_var_95=NAN), "max_var_95")


@pytest.mark.parametrize("name, value", [
    ("desk_risk_limit", NAN), ("desk_risk_limit", None), ("desk_risk_limit", "1000000"),
    ("desk_risk_limit", Decimal("NaN")), ("desk_risk_limit", np.array([1.0, 2.0])),
    ("restricted_list", "AAPL"), ("restricted_list", None), ("restricted_list", [b"AAPL"]),
    ("restricted_list", iter(["AAPL"])),
], ids=["nan", "None", "text", "Decimal NaN", "two numbers", "one text", "no list", "bytes", "iterator"])
def test_the_minimal_gate_refuses_parameters_that_it_cannot_read(name: str, value: Any) -> None:
    proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    shield = DeterministicRiskShield(1_000_000.0, ["GME"])
    assert shield.evaluate(proposal).status == "allow"
    setattr(shield, name, value)
    for _ in range(2):
        decision = shield.evaluate(proposal)
        assert (decision.status, decision.checked_rules) == ("reject", ["PARAMETER_VALIDITY_CHECK"])
        assert decision.reason == f"The shield's parameters are not valid ({name}); failing closed."


def test_the_minimal_gate_is_not_built_on_one_text() -> None:
    """Its list is read when it is built, and a text would be read letter by letter."""
    with pytest.raises(TypeError, match="has to be a list of symbols"):
        DeterministicRiskShield(1_000_000.0, "AAPL")


def test_the_minimal_gate_names_both_parameters() -> None:
    proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    assert DeterministicRiskShield(NAN, [b"AAPL"]).evaluate(proposal).reason == (
        "The shield's parameters are not valid (desk_risk_limit, restricted_list); failing closed.")


def test_a_symbol_that_is_restricted_later_is_normalized_too() -> None:
    proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    added, replaced = (DeterministicRiskShield(1_000_000.0, ["GME"]) for _ in range(2))
    added.restricted_list.add(" aapl")
    replaced.restricted_list = ["aapl "]
    for shield in (added, replaced):
        assert shield.evaluate(proposal).reason == "Symbol AAPL is restricted."


def test_the_readers_of_a_record_can_read_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """The log of the execution spine, Chapter 13's four questions, and Chapter 15's handoff packet and replay."""
    policy = core_policy().model_copy(update={"max_var_95": NAN})
    shield, packet = DistributionalRiskShield(policy, n_simulations=2_000, random_seed=SEED), build_packet()
    rows = b3_audit_rows(packet, run_b3(packet, shield, BOOK), BOOK, policy, SEED, 2_000, "run")
    assert [row["status"] for row in rows] == ["reject"] * 7 + ["schema_reject"]
    challenge_row = import_module("chapters.ch13_model_risk_sr26.ex03_validator_packet").challenge_row
    for row in rows[:7]:
        assert (row["rules"], row["committed"], row["VaR_95"]) == ("POLICY_VALIDITY_CHECK", False, None)
        answers = challenge_row(row)
        assert answers["Why did it happen?"] == "The risk policy is not valid (max_var_95); failing closed."
        assert answers["What stops it next time?"] == "POLICY_VALIDITY_CHECK"

    handoff = import_module("chapters.ch15_practitioner_playbook.ex02_handoff_protocol")
    proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    handed_over = handoff.build_packet(proposal, shield.evaluate(proposal, BOOK), BOOK,
                                       handoff.TimeSensitivity(deadline_step=3, default="abort"), [], "exception")
    assert handoff.missing_fields(handed_over) == [] and handed_over.constraint_status["rules_evaluated"] == "1"

    replay = import_module("chapters.ch15_practitioner_playbook.ex07_replay_audit")
    monkeypatch.setattr(replay, "core_policy", lambda: policy)
    stores = replay.make_stores()
    record = replay.decide("rq-1", replay.DEMO_DOCUMENTS, replay.MockSamplingLLM(), stores)
    assert record.shield_decision["deterministic_rules"] == ["POLICY_VALIDITY_CHECK"]
    assert record.final_action == {"action": "none"}
    assert replay.verify_replay(record.decision_id, stores) == "reproduced"
