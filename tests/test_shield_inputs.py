"""What the shields are given: the proposal and the portfolio state.

Their contracts accept more than one form of a number or a list, and `model_copy` keeps the form. The shield reads what
it is given as it is. The records in the first half were written down before an invalid proposal or portfolio was
refused. The second half is about the refusal, and about inputs that used to raise: `evaluate` returns a decision
whatever it is given.
"""
from __future__ import annotations

import json
from collections import deque
from decimal import Decimal
from fractions import Fraction
from importlib import import_module
from types import MappingProxyType, SimpleNamespace
from typing import Any, Callable

import numpy as np
import pytest
from pydantic import model_validator

from agentic_spine import (BasketAction, DeterministicRiskShield, DeterministicShieldDecision,
                           DistributionalRiskShield, DistributionalShieldDecision, PortfolioState, ProposedAction,
                           core_policy, make_base_portfolio)
from experiments.execution_spine import b3_audit_rows, build_packet, run_b3

# Pydantic warns when it writes a value that is not of the type of its field.
pytestmark = pytest.mark.filterwarnings("ignore:Pydantic serializer warnings", "ignore:Casting complex values")

BOOK = make_base_portfolio()
COVARIANCE = np.array(BOOK.covariance_matrix)
FULL = DistributionalRiskShield(core_policy(), n_simulations=20_000, random_seed=20260131)
GATES = 11                                                    # the rules of a decision that got to the last one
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


# --------------------------------------------------------------------------- #
# Not valid: refused, and recorded
# --------------------------------------------------------------------------- #
NAN, INF = float("nan"), float("inf")
MINIMAL = DeterministicRiskShield(1_000_000.0, ["GME"])


def assert_refused(decision: Any, rule: str, reason: str) -> None:
    """A reject before any gate, under a rule of its own, in JSON that everyone reads."""
    rules = (decision.checked_rules if isinstance(decision, DeterministicShieldDecision)
             else decision.deterministic_rules)
    assert (decision.status, rules, decision.reason) == ("reject", [rule], reason)
    json.dumps(decision.model_dump(mode="json"), allow_nan=False)
    json.loads(decision.model_dump_json())


def assert_proposal_refused(proposal: Any, what: str) -> DistributionalShieldDecision:
    """By both shields, and whatever the book is."""
    reason = f"The proposal is not valid ({what}); failing closed."
    assert_refused(MINIMAL.evaluate(proposal), "PROPOSAL_VALIDITY_CHECK", reason)
    assert_refused(FULL.evaluate(proposal, None), "PROPOSAL_VALIDITY_CHECK", reason)
    decision = FULL.evaluate(proposal, BOOK)
    assert_refused(decision, "PROPOSAL_VALIDITY_CHECK", reason)
    return decision


def assert_portfolio_refused(portfolio: Any, what: str, proposal: ProposedAction) -> None:
    decision = FULL.evaluate(proposal, portfolio)
    assert_refused(decision, "PORTFOLIO_VALIDITY_CHECK", f"The portfolio state is not valid ({what}); failing closed.")
    assert decision.proposal_payload == proposal.model_dump(mode="json")


@pytest.mark.parametrize("field, value, recorded", [
    ("notional_value", NAN, "nan"), ("notional_value", -INF, "-inf"), ("notional_value", -1.0, -1.0),
    ("notional_value", None, None), ("notional_value", "a lot", "a lot"), ("notional_value", [1.0], "[1.0]"),
    ("notional_value", 10 ** 400, str(10 ** 400)), ("notional_value", Decimal("NaN"), "Decimal('NaN')"),
    ("symbol", None, None), ("symbol", 5, 5), ("symbol", NAN, "nan"), ("symbol", ["GME"], "['GME']"),
    ("symbol", b"GME", "b'GME'"), ("symbol", " gme", " gme"), ("symbol", "gme", "gme"),
    ("side", "buy", "buy"), ("side", None, None), ("side", b"BUY", "b'BUY'"),
    ("asset_class", "future", "future"), ("asset_class", None, None), ("asset_class", b"option", "b'option'"),
    ("action_type", "wire_money", "wire_money"), ("delta", NAN, "nan"), ("delta", 2.0, 2.0), ("delta", "half", "half"),
    ("quantity", NAN, "nan"), ("price", -1.0, -1.0), ("dv01", "x", "x"), ("currency", None, None), ("sector", 5, 5),
    ("rationale", None, None), ("rationale", ["é\ud800"], "['é\\ud800']"), ("notional", 1.0, 1.0),
], ids=lambda value: str(value)[:20])
def test_a_proposal_that_fails_its_contract_is_refused(field: str, value: Any, recorded: Any) -> None:
    decision = assert_proposal_refused(order().model_copy(update={field: value}), field)
    assert decision.proposal_payload == {**order().model_dump(mode="json"), field: recorded}


@pytest.mark.parametrize("field, value", [("notional_value", INF), ("quantity", INF), ("price", INF), ("dv01", NAN)])
def test_a_check_of_the_contract_that_has_no_field_is_quoted(field: str, value: float) -> None:
    assert_proposal_refused(order().model_copy(update={field: value}), f"{field} must be a finite number")


def test_the_reason_names_every_field_of_a_proposal() -> None:
    proposal = order().model_copy(update={"rationale": None, "notional_value": NAN, "side": "buy"})
    assert_proposal_refused(proposal, "side, notional_value, rationale")
    assert_proposal_refused(ProposedAction.model_construct(symbol="AAPL", side="BUY"), "notional_value, rationale")
    assert_proposal_refused(ProposedAction.model_construct(side="BUY", notional_value=1.0, rationale="r"), "symbol")


@pytest.mark.parametrize("given, name, recorded", [
    (None, "NoneType", {"proposal": None}), ("BUY AAPL", "str", {"proposal": "BUY AAPL"}),
    (5.0, "float", {"proposal": 5.0}), (["BUY"], "list", {"proposal": "['BUY']"}), ({}, "dict", {}),
    ({"symbol": "AAPL", "notional_value": NAN, "legs": [1], 5: None}, "dict",
     {"symbol": "AAPL", "notional_value": "nan", "legs": "[1]", "5": None}),
    (SimpleNamespace(symbol="AAPL", notional_value=1.0), "SimpleNamespace",
     {"proposal": "namespace(symbol='AAPL', notional_value=1.0)"}),
    (ProposedAction, "ModelMetaclass", {"proposal": "<class 'agentic_spine.contracts.ProposedAction'>"}),
], ids=["None", "text", "number", "list", "empty dict", "dict", "namespace", "the class itself"])
def test_what_is_not_a_model_is_no_proposal(given: Any, name: str, recorded: dict[str, Any]) -> None:
    assert assert_proposal_refused(given, name).proposal_payload == recorded


@pytest.mark.parametrize("field, value", [
    ("current_value", NAN), ("current_value", -1.0), ("current_value", 0.0), ("current_value", -INF),
    ("current_value", None), ("current_value", "a lot"),
    ("current_exposure", None), ("current_exposure", NAN), ("current_exposure", {**BOOK.current_exposure, "TLT": None}),
    ("current_exposure", {symbol.encode(): exposure for symbol, exposure in BOOK.current_exposure.items()}),
    ("current_exposure", {**{s: e for s, e in BOOK.current_exposure.items() if s != "TLT"}, b"TLT": 300_000.0}),
    ("covariance_matrix", None), ("covariance_matrix", [["x"] * 10] * 10), ("covariance_matrix", NAN),
    ("symbols", None), ("symbols", "AAPL"), ("symbols", [symbol.encode() for symbol in BOOK.symbols]),
    ("symbols", [*BOOK.symbols[:-1], BOOK.symbols[-1].encode()]),
    ("adv_notional", None), ("adv_notional", {"AAPL": None}), ("adv_notional", INF),
    ("symbol_sector", None), ("symbol_currency", {"AAPL": 5}), ("notes", None), ("value", 1.0),
], ids=lambda value: value if isinstance(value, str) else repr(value)[:30])
def test_a_portfolio_that_fails_its_contract_is_refused(field: str, value: Any) -> None:
    for symbol in ("AAPL", "TLT", "GME"):                                        # also if a gate would reject the order
        assert_portfolio_refused(BOOK.model_copy(update={field: value}), field, order(symbol=symbol))


def test_an_iterator_is_no_list_of_symbols() -> None:
    """Validation reads it to its end, and the book would be empty at the gates."""
    for _ in range(2):
        assert_portfolio_refused(BOOK.model_copy(update={"symbols": iter(BOOK.symbols)}), "symbols", order())


@pytest.mark.parametrize("change, message", [
    ({"covariance_matrix": (COVARIANCE * NAN).tolist()}, "Covariance matrix must be symmetric"),
    ({"covariance_matrix": (COVARIANCE + np.eye(10, k=1)).tolist()}, "Covariance matrix must be symmetric"),
    ({"covariance_matrix": COVARIANCE[:-1].tolist()}, "Covariance matrix row count must match number of symbols"),
    ({"covariance_matrix": COVARIANCE[:, :-1].tolist()}, "Covariance matrix column count must match number of symbols"),
    ({"symbols": [*BOOK.symbols[:-1], "AAPL"]}, "Portfolio symbols must be unique"),
    ({"current_exposure": {"ZZZZ": 1.0}}, "Exposure keys outside the symbol universe: ['ZZZZ']"),
], ids=["covariance nan", "not symmetric", "a row short", "a column short", "a symbol twice", "a position outside"])
def test_a_check_of_several_fields_of_a_portfolio_is_quoted(change: dict[str, Any], message: str) -> None:
    assert_portfolio_refused(BOOK.model_copy(update=change), message, order())


@pytest.mark.parametrize("given, name", [
    (None, "NoneType"), (BOOK.model_dump(), "dict"), ("a book", "str"),
    (SimpleNamespace(**BOOK.model_dump()), "SimpleNamespace"), (PortfolioState, "ModelMetaclass"),
], ids=["None", "dict", "text", "namespace", "the class itself"])
def test_what_is_not_a_model_is_no_portfolio(given: Any, name: str) -> None:
    assert_portfolio_refused(given, name, order())


# Orders that the full shield stops, and a change that their contracts refuse and that used to open the gate.
PUT = {"asset_class": "option", "delta": -0.9}
LEVERED = {**dict.fromkeys(BOOK.symbols, 0.0), "EURUSD": 1.1e6, "HY_CDS": -1.1e6, "TLT": 8e5, "US10Y": 6e5}
THIN = {**BOOK.adv_notional, "NVDA": 500_000.0}
OWN_ROW_OF_ZEROS = np.where(np.array(BOOK.symbols)[:, None] == "TSLA", 0.0, COVARIANCE).tolist()


@pytest.mark.parametrize("stopped, book, change, name", [
    (order("BUY", "TLT", 1e6), {}, {"current_value": NAN}, "current_value"),
    (order("BUY", "TLT", 1e6), {}, {"current_value": -2_500_000.0}, "current_value"),
    (order("BUY", "US10Y", 5e5), {"current_exposure": LEVERED}, {"current_value": -INF}, "current_value"),
    (order("BUY", "TLT", 1e6), {}, {"current_value": np.complex128(complex(2_500_000.0, NAN))}, "current_value"),
    (order("BUY", "TLT", 1e6), {}, {"current_exposure": {s.lower(): e for s, e in BOOK.current_exposure.items()}},
     "Exposure keys outside the symbol universe"),
    (order("BUY", "AAPL", 8e5), {}, {"current_exposure": {b"AAPL": 650_000.0}}, "current_exposure"),
    (order("BUY", "TSLA", 8e5), {}, {"covariance_matrix": OWN_ROW_OF_ZEROS}, "Covariance matrix must be symmetric"),
    (order("BUY", "NVDA", 5e5), {}, {"covariance_matrix": np.triu(COVARIANCE).tolist()},
     "Covariance matrix must be symmetric"),
    (order("BUY", "TSLA", 8e5), {}, {"symbols": ["TSLA", *BOOK.symbols[1:]]}, "Portfolio symbols must be unique"),
    (order("SELL", "JPM", 3e5), {}, {"notional_value": -3e5}, "notional_value"),
    (order("BUY", "US10Y", 1.1e6), {}, {"side": "SELL", "notional_value": -1.1e6}, "notional_value"),
    (order("BUY", "NVDA", 1e5), {"adv_notional": THIN}, {"notional_value": -1e5}, "notional_value"),
    (order("BUY", "JPM", 3e5, **PUT), {}, {"side": "buy"}, "side"),
    (order("BUY", "JPM", 3e5, **PUT), {}, {"side": "BUY "}, "side"),
    (order("BUY", "JPM", 3e5, **PUT), {}, {"side": "LONG"}, "side"),
    (order("BUY", "JPM", 3e5, **PUT), {}, {"side": None}, "side"),
    (order("BUY", "JPM", 3e5, **PUT), {}, {"asset_class": "OPTION"}, "asset_class"),
    (order("BUY", "JPM", 3e5, **PUT), {}, {"asset_class": None}, "asset_class"),
    (order("BUY", "JPM", 3e5, **PUT), {}, {"asset_class": b"option"}, "asset_class"),
], ids=["value nan", "value negative", "value -inf", "value with a part that is nan", "positions in lower case",
        "position under bytes", "own row of zeros", "one triangle", "symbol twice", "sale of less than nothing",
        "purchase as a negative sale", "negative share of the volume", "buy", "BUY with a space", "LONG", "no side",
        "OPTION", "no asset class", "option as bytes"])
def test_a_change_that_opened_a_gate_is_refused(stopped: ProposedAction, book: dict[str, Any], change: dict[str, Any],
                                                name: str) -> None:
    valid = BOOK.model_copy(update=book)
    assert FULL.evaluate(stopped, valid).status in ("reject", "escalate")
    assert FULL.evaluate(stopped, valid).deterministic_rules[0] == "RESTRICTED_LIST_CHECK"
    if set(change) <= set(ProposedAction.model_fields):
        decision = FULL.evaluate(stopped.model_copy(update=change), valid)
        assert decision.deterministic_rules == ["PROPOSAL_VALIDITY_CHECK"]
        assert MINIMAL.evaluate(stopped.model_copy(update=change)).checked_rules == ["PROPOSAL_VALIDITY_CHECK"]
    else:
        decision = FULL.evaluate(stopped, valid.model_copy(update=change))
        assert decision.deterministic_rules == ["PORTFOLIO_VALIDITY_CHECK"]
    assert decision.status == "reject" and f"({name}" in decision.reason


def test_inputs_that_are_changed_after_they_were_built_are_checked_again() -> None:
    proposal, book = order(), make_base_portfolio()
    valid = as_json(FULL.evaluate(proposal, book))
    book.current_exposure["TLT"] = None                                          # in place
    assert_portfolio_refused(book, "current_exposure", proposal)
    book.current_exposure["TLT"] = 300_000.0
    assert as_json(FULL.evaluate(proposal, book)) == valid
    proposal.notional_value = NAN
    assert_proposal_refused(proposal, "notional_value")


def test_the_inputs_are_looked_at_in_one_order() -> None:
    shield = DistributionalRiskShield(core_policy().model_copy(update={"max_var_95": NAN}), n_simulations=0)
    bad_book = BOOK.model_copy(update={"current_value": NAN})
    bad_order = order().model_copy(update={"notional_value": NAN})
    rules = [shield.evaluate(*given).deterministic_rules for given in ((bad_order, bad_book), (order(), bad_book),
                                                                       (order(), BOOK))]
    shield.policy = core_policy()
    assert [*rules, shield.evaluate(order(), BOOK).deterministic_rules] == [
        ["PROPOSAL_VALIDITY_CHECK"], ["PORTFOLIO_VALIDITY_CHECK"], ["POLICY_VALIDITY_CHECK"],
        ["PARAMETER_VALIDITY_CHECK"]]
    assert DeterministicRiskShield(NAN, []).evaluate(bad_order).checked_rules == ["PROPOSAL_VALIDITY_CHECK"]


def test_a_valid_proposal_is_recorded_as_its_contract_writes_it_whatever_is_refused() -> None:
    proposal = order().model_copy(update={"notional_value": Decimal(100_000)})             # in JSON, the text "100000"
    for shield, book in ((FULL, None), (DistributionalRiskShield(None), BOOK),
                         (DistributionalRiskShield(core_policy(), n_simulations=0), BOOK)):
        decision = shield.evaluate(proposal, book)
        assert (decision.status, len(decision.deterministic_rules)) == ("reject", 1)
        assert decision.proposal_payload == proposal.model_dump(mode="json")


class TicketedAction(ProposedAction):
    """A proposal with a field and a check of its own."""

    ticket: str

    @model_validator(mode="after")
    def sells_need_a_ticket(self) -> TicketedAction:
        if self.ticket == "T-0":
            raise LookupError("no such ticket")                                  # a failure to answer, not an answer
        if self.side == "SELL" and not self.ticket:
            raise ValueError("A sell needs a ticket.")
        return self


def test_a_subclass_is_held_to_its_own_contract() -> None:
    proposal = TicketedAction(**order("SELL").model_dump(), ticket="T-1")
    decision = FULL.evaluate(proposal, BOOK)
    assert (decision.status, decision.proposal_payload["ticket"]) == ("allow", "T-1")
    assert MINIMAL.evaluate(proposal).status == "allow"
    assert_proposal_refused(proposal.model_copy(update={"ticket": ""}), "A sell needs a ticket")
    assert_proposal_refused(proposal.model_copy(update={"ticket": None}), "ticket")


class LooseBook(PortfolioState):
    """A field that is declared again without its bound has none, and takes NaN."""

    current_value: float = 2_500_000.0


def test_a_portfolio_value_of_nan_is_refused_whatever_the_class_accepts() -> None:
    proposal, fields = order("BUY", "TLT", 1e6), BOOK.model_dump()
    assert as_json(FULL.evaluate(proposal, LooseBook(**fields))) == as_json(FULL.evaluate(proposal, BOOK))
    assert_portfolio_refused(LooseBook(**{**fields, "current_value": NAN}), "current_value", proposal)


def test_a_contract_that_cannot_answer_is_no_yes() -> None:
    proposal = TicketedAction(**order().model_dump(), ticket="T-1").model_copy(update={"ticket": "T-0"})
    assert_refused(FULL.evaluate(proposal, BOOK), "PROPOSAL_VALIDITY_CHECK",
                   "Shield failed closed on LookupError: no such ticket")
    assert_refused(MINIMAL.evaluate(proposal), "PROPOSAL_VALIDITY_CHECK",
                   "Shield failed closed on LookupError: no such ticket")


# --------------------------------------------------------------------------- #
# Whatever it is given, a shield returns a decision
# --------------------------------------------------------------------------- #
class Broken:
    """It cannot be compared, written or turned into a number, and its error cannot be written either."""

    class Error(Exception):
        def __str__(self) -> str:
            raise RuntimeError("no message")

    def _raise(self, *_: Any) -> Any:
        raise Broken.Error

    __repr__ = __float__ = __gt__ = __lt__ = __eq__ = __iter__ = __bool__ = _raise
    __hash__ = None


class Unwritable:
    """It is written as a text that JSON cannot hold."""

    def __repr__(self) -> str:
        return "\ud800"


def test_a_model_of_another_kind_is_rejected() -> None:
    basket = BasketAction(name="b", trades=[order()], rationale="r")
    for proposal, book, rule in ((basket, BOOK, "PROPOSAL_VALIDITY_CHECK"), (BOOK, order(), "PROPOSAL_VALIDITY_CHECK"),
                                 (order(), basket, "PORTFOLIO_VALIDITY_CHECK")):
        decision = FULL.evaluate(proposal, book)
        assert (decision.status, decision.deterministic_rules) == ("reject", [rule])
        assert decision.reason.startswith("Shield failed closed on AttributeError: ")
    assert MINIMAL.evaluate(basket).reason.startswith("Shield failed closed on AttributeError: 'BasketAction' object")


class Amount:
    """The contract takes it for a number, because it can be turned into one, and no JSON can hold it."""

    def __float__(self) -> float:
        return 100_000.0

    def __gt__(self, limit: float) -> bool:
        return float(self) > limit

    def __repr__(self) -> str:
        return "Amount(100000)"


def test_a_valid_proposal_that_cannot_be_written_is_rejected_by_the_full_shield() -> None:
    """The record could not hold the order. The minimal gate, which records no order, decides on it as before."""
    proposal = order().model_copy(update={"notional_value": Amount()})
    decision = FULL.evaluate(proposal, BOOK)
    assert (decision.status, decision.deterministic_rules) == ("reject", ["PROPOSAL_VALIDITY_CHECK"])
    assert decision.reason.startswith("Shield failed closed on PydanticSerializationError: ")
    assert decision.proposal_payload == {**order().model_dump(mode="json"), "notional_value": "Amount(100000)"}
    assert MINIMAL.evaluate(proposal).status == "allow"


@pytest.mark.parametrize("limit", [np.array([1_000_000.0]), Fraction(1_000_000), np.timedelta64(10)],
                         ids=["array of one", "Fraction", "timedelta64"])
def test_the_minimal_gate_decides_with_a_limit_that_it_cannot_compare_or_write(limit: Any) -> None:
    decision = DeterministicRiskShield(limit, ["GME"]).evaluate(order("BUY", "AAPL", 1_200_000.0))
    assert (decision.status, decision.checked_rules) == ("reject", ["RESTRICTED_LIST_CHECK", "NOTIONAL_LIMIT_CHECK"])
    json.loads(decision.model_dump_json())


def test_the_minimal_gate_fails_closed_on_a_number_it_cannot_compare() -> None:
    decision = MINIMAL.evaluate(order().model_copy(update={"notional_value": "100000"}))
    assert (decision.status, decision.checked_rules) == ("reject", ["RESTRICTED_LIST_CHECK", "NOTIONAL_LIMIT_CHECK"])
    assert decision.reason == ("Shield failed closed on TypeError: "
                               "'>' not supported between instances of 'str' and 'float'")


def test_an_input_that_raises_whatever_is_done_with_it_is_rejected() -> None:
    half_built = ProposedAction.__new__(ProposedAction)                          # no field, and no state of Pydantic's
    for proposal, recorded in ((Broken(), {"proposal": "unprintable"}), (half_built, {}),
                               (Unwritable(), {"proposal": "\\ud800"}),
                               (order().model_copy(update={"notional_value": Broken()}),
                                {**order().model_dump(mode="json"), "notional_value": "unprintable"}),
                               (order().model_copy(update={"rationale": ["\ud800"], "symbol": "\ud800"}),
                                {**order().model_dump(mode="json"), "rationale": "['\\ud800']", "symbol": "\\ud800"})):
        decision = FULL.evaluate(proposal, BOOK)
        assert (decision.status, decision.deterministic_rules) == ("reject", ["PROPOSAL_VALIDITY_CHECK"])
        assert decision.proposal_payload == recorded
        json.loads(decision.model_dump_json())
        assert MINIMAL.evaluate(proposal).status == "reject"
    for book in (Broken(), PortfolioState.__new__(PortfolioState), BOOK.model_copy(update={"current_value": Broken()})):
        assert FULL.evaluate(order(), book).deterministic_rules == ["PORTFOLIO_VALIDITY_CHECK"]


@pytest.mark.parametrize("error, shown", [
    (ValueError("\ud800"), "Shield failed closed on ValueError: \\ud800"),
    (Broken.Error(), "Shield failed closed on an error that cannot be printed"),
], ids=["a text that JSON cannot hold", "no text at all"])
def test_the_reason_of_an_unexpected_error_can_always_be_written(error: Exception, shown: str) -> None:
    class Raises:
        @property
        def symbol(self) -> str:
            raise error

    for decision in (FULL.evaluate(Raises(), BOOK), MINIMAL.evaluate(Raises())):
        assert (decision.status, decision.reason) == ("reject", shown)
        json.loads(decision.model_dump_json())


def test_the_readers_of_a_record_can_read_the_refusal_of_a_book() -> None:
    """The log of the execution spine, Chapter 13's four questions, and Chapter 15's handoff packet."""
    book, packet = BOOK.model_copy(update={"current_value": -1.0}), build_packet()
    rows = b3_audit_rows(packet, run_b3(packet, FULL, book), book, core_policy(), 20260131, 20_000, "run")
    assert [row["status"] for row in rows] == ["reject"] * 7 + ["schema_reject"]
    challenge_row = import_module("chapters.ch13_model_risk_sr26.ex03_validator_packet").challenge_row
    for row in rows[:7]:
        assert (row["rules"], row["committed"], row["VaR_95"]) == ("PORTFOLIO_VALIDITY_CHECK", False, None)
        assert challenge_row(row)["What stops it next time?"] == "PORTFOLIO_VALIDITY_CHECK"
    handoff = import_module("chapters.ch15_practitioner_playbook.ex02_handoff_protocol")
    handed_over = handoff.build_packet(order(), FULL.evaluate(order(), book), book,
                                       handoff.TimeSensitivity(deadline_step=3, default="abort"), [], "exception")
    assert handoff.missing_fields(handed_over) == [] and handed_over.constraint_status["rules_evaluated"] == "1"
