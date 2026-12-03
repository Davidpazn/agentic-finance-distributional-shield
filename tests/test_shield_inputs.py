"""What the shields are given: the proposal and the portfolio state.

Their contracts accept more than one form of a number or a list, and `model_copy` keeps the form. The shield reads what
it is given as it is. These records were written down before an invalid proposal or portfolio was refused.
"""
from __future__ import annotations

from collections import deque
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Callable

import numpy as np
import pytest

from agentic_spine import (DeterministicRiskShield, DistributionalRiskShield, DistributionalShieldDecision,
                           ProposedAction, core_policy, make_base_portfolio)

# Pydantic warns when it writes a value that is not of the type of its field.
pytestmark = pytest.mark.filterwarnings("ignore:Pydantic serializer warnings")

BOOK = make_base_portfolio()
COVARIANCE = np.array(BOOK.covariance_matrix)
FULL = DistributionalRiskShield(core_policy(), n_simulations=20_000, random_seed=20260131)
GATES = 11                                                             # the rules of a decision that got to the last one
# The verdicts of the full shield, and how many rules each of them took.
VERDICTS = {("BUY", "AAPL", 100_000.0): ("allow", GATES), ("BUY", "NVDA", 500_000.0): ("escalate", GATES),
            ("BUY", "TSLA", 800_000.0): ("reject", GATES), ("SELL", "JPM", 300_000.0): ("reject", 4),
            ("BUY", "GME", 250_000.0): ("reject", 1)}


def order(side: str = "BUY", symbol: str = "AAPL", notional: float = 100_000.0, **fields: Any) -> ProposedAction:
    return ProposedAction(side=side, symbol=symbol, notional_value=notional, rationale="Test.", **fields)


def as_json(decision: DistributionalShieldDecision) -> str:
    return decision.model_dump_json(exclude={"audit_id"})


# --------------------------------------------------------------------------- #
# Valid in other forms
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("field, form", [
    ("notional_value", int), ("notional_value", np.float64), ("asset_class", lambda value: value.value),
    ("symbol", np.str_), ("quantity", lambda value: None),
], ids=["whole number", "np.float64", "asset class as text", "np.str_", "None"])
def test_another_form_of_a_proposal_leaves_the_same_record(field: str, form: Callable) -> None:
    for (side, symbol, notional), verdict in VERDICTS.items():
        plain = order(side, symbol, notional)
        decision = FULL.evaluate(plain.model_copy(update={field: form(getattr(plain, field))}), BOOK)
        assert (decision.status, len(decision.deterministic_rules)) == verdict
        assert as_json(decision) == as_json(FULL.evaluate(plain, BOOK))


@pytest.mark.parametrize("field, value", [
    ("symbols", tuple(BOOK.symbols)), ("symbols", deque(BOOK.symbols)), ("symbols", [np.str_(s) for s in BOOK.symbols]),
    ("covariance_matrix", COVARIANCE), ("covariance_matrix", tuple(map(tuple, COVARIANCE.tolist()))),
    ("covariance_matrix", [[str(entry) for entry in row] for row in COVARIANCE.tolist()]),
    ("current_exposure", {symbol: str(exposure) for symbol, exposure in BOOK.current_exposure.items()}),
    ("current_exposure", MappingProxyType({s: Decimal(int(amount)) for s, amount in BOOK.current_exposure.items()})),
    ("current_exposure", {s: exposure for s, exposure in BOOK.current_exposure.items() if exposure}),
    ("current_value", 2_500_000), ("adv_notional", MappingProxyType(BOOK.adv_notional)),
], ids=["symbols in a tuple", "in a deque", "np.str_", "covariance as an array", "in tuples", "as texts",
        "exposures as texts", "as Decimals in a mapping", "without the zero", "value as a whole number",
        "volumes in a mapping"])
def test_another_form_of_a_portfolio_leaves_the_same_record(field: str, value: Any) -> None:
    for (side, symbol, notional), verdict in VERDICTS.items():
        decision = FULL.evaluate(order(side, symbol, notional), BOOK.model_copy(update={field: value}))
        assert (decision.status, len(decision.deterministic_rules)) == verdict
        assert as_json(decision) == as_json(FULL.evaluate(order(side, symbol, notional), BOOK))


@pytest.mark.parametrize("proposal, change, status, rules, reason", [
    # An option counts with its delta: 300,000 of TLT and half of the order are 32% of the book, and all of it 52%.
    (order("BUY", "TLT", 1e6, asset_class="option", delta=0.5), {}, "allow", GATES,
     "All deterministic and distributional checks passed."),
    (order("BUY", "TLT", 1e6, asset_class="option"), {}, "reject", 6,
     "Single-symbol exposure 52.00% exceeds limit 45.00%."),
    (order("SELL", "AAPL", 650_000.0, asset_class="option", delta=-0.9), {}, "reject", 6,
     "Single-symbol exposure 49.40% exceeds limit 45.00%."),
    # The contract takes these numbers, and the arithmetic of the gates does not.
    (order().model_copy(update={"notional_value": "100000"}), {}, "reject", 2,
     "Shield failed closed on TypeError: '>' not supported between instances of 'str' and 'float'"),
    (order().model_copy(update={"notional_value": Decimal(100_000)}), {}, "reject", 3,
     "Shield failed closed on TypeError: unsupported operand type(s) for *: 'float' and 'decimal.Decimal'"),
    (order(), {"current_value": Decimal(2_500_000)}, "reject", 4,
     "Shield failed closed on TypeError: unsupported operand type(s) for /: 'float' and 'decimal.Decimal'"),
    (order(), {"adv_notional": {"AAPL": "8e9"}}, "reject", 3,
     "Shield failed closed on TypeError: '>' not supported between instances of 'str' and 'int'"),
    # A volume that cannot be used is no volume.
    (order(), {"adv_notional": {b"AAPL": 8e9}}, "escalate", GATES,
     "No usable ADV estimate for AAPL; liquidity cannot be verified."),
    (order(), {"adv_notional": {"AAPL": float("nan")}}, "escalate", GATES,
     "No usable ADV estimate for AAPL; liquidity cannot be verified."),
    (order(), {"current_exposure": {**BOOK.current_exposure, "TLT": float("nan")}}, "reject", GATES,
     "Distributional risk metrics are not finite; failing closed."),
    # What the contract of the portfolio accepts is taken as it is.
    (order("BUY", "TLT", 1e6), {"current_value": float("inf")}, "allow", GATES,
     "All deterministic and distributional checks passed."),
    (order("BUY", "TSLA", 800_000.0), {"covariance_matrix": (COVARIANCE * 0).tolist()}, "allow", GATES,
     "All deterministic and distributional checks passed."),
], ids=["option with a delta", "option without one", "sold put", "notional as text", "notional as Decimal",
        "value as Decimal", "volume as text", "volume under bytes", "volume nan", "exposure nan", "value inf",
        "covariance of zeros"])
def test_what_a_contract_accepts_is_decided_as_written_down(proposal: ProposedAction, change: dict[str, Any],
                                                            status: str, rules: int, reason: str) -> None:
    decision = FULL.evaluate(proposal, BOOK.model_copy(update=change))
    assert (decision.status, len(decision.deterministic_rules), decision.reason) == (status, rules, reason)
    assert decision.proposal_payload == proposal.model_dump(mode="json")


@pytest.mark.parametrize("notional", [
    100_000, np.float32(100_000), Decimal(100_000), Fraction(100_000), np.int64(100_000),
], ids=["whole number", "float32", "Decimal", "Fraction", "int64"])
def test_the_minimal_gate_takes_every_number_that_the_contract_takes(notional: Any) -> None:
    proposal = order().model_copy(update={"notional_value": notional})
    for limit in (100_000.0, float("inf")):
        assert list(DeterministicRiskShield(limit, ["GME"]).evaluate(proposal).model_dump().values()) == [
            "allow", "All deterministic checks passed.", ["RESTRICTED_LIST_CHECK", "NOTIONAL_LIMIT_CHECK"]]
