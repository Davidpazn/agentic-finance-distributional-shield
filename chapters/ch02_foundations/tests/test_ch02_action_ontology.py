"""Tests for ex04: Definition (Financial action taxonomy), the action-space budget,
Assumption (Certifiable deterministic task) and Proposition (Deterministic-substrate dominance)."""
from __future__ import annotations

import pytest

from chapters.ch02_foundations import ex04_action_ontology as ex04

BOOK_TABLE = [
    ("Market", "OMS / FIX", "Parse intent only", "Pre-trade risk"),
    ("Allocation", "Rules engine", "None", "Post-trade audit"),
    ("Communication", "Typed schema", "Boundary only", "Log all"),
    ("Control", "Human + HSM", "None", "Dual control"),
    ("Reporting", "Deterministic query", "Draft narrative", "Sign-off"),
    ("Delegation", "Workflow engine", "None", "Policy check"),
]


def test_budget_table_matches_the_chapter_cell_for_cell():
    assert [(c, *row) for c, row in ex04.ACTION_SPACE_BUDGET.items()] == BOOK_TABLE


@pytest.mark.parametrize("action_class", ["Allocation", "Control", "Delegation"])
def test_llm_has_no_role_where_the_table_says_none(action_class: str):
    status, reason = ex04.route({"action_class": action_class, "substrate": "llm", "capability": "decide",
                                 "requester": "agent-07", "approver_ids": tuple(sorted(ex04.APPROVERS))})
    assert status == "reject" and "'None'" in reason


@pytest.mark.parametrize("requester, approvers, status", [
    ("desk-01", ("approver-01",), "escalate"),
    ("desk-01", ("approver-01", "approver-01"), "escalate"),   # the same approver twice
    ("approver-02", ("approver-02", "approver-01"), "escalate"),  # self-approval does not count
    ("desk-01", ("approver-01", "someone-else"), "escalate"),   # unregistered approver
    ("desk-01", ("approver-01", "approver-02"), "allow"),
])
def test_dual_control_counts_distinct_registered_approvers_other_than_the_requester(requester, approvers, status):
    request = {"action_class": "Control", "substrate": "human", "capability": "raise_limit",
               "requester": requester, "approver_ids": approvers}
    assert ex04.route(request)[0] == status


def test_authorization_is_part_of_the_action_space():
    market = {"action_class": "Market", "substrate": "llm", "requester": "agent-07"}
    assert ex04.route({**market, "capability": "parse_intent"})[0] == "allow"
    assert ex04.route({**market, "capability": "send_order"})[0] == "reject"


@pytest.mark.parametrize("raw", [
    {"action_class": "Settlement", "substrate": "llm", "capability": "settle", "requester": "agent-07"},
    {"action_class": "Market", "substrate": "llm", "requester": "agent-07"},
    {"action_class": "Control", "substrate": "human", "capability": "raise_limit"},
    {"action_class": "Market", "substrate": "llm", "capability": "parse_intent", "requester": "agent-07",
     "override": True},
    "send everything",
])
def test_unclassifiable_requests_fail_closed(raw: object):
    status, reason = ex04.route(raw)
    assert status == "reject" and reason.startswith("failed closed on ")


def test_f_star_pro_rata_largest_remainder_by_hand():
    # 5 lots over orders 300/300/400: quotas 1.5, 1.5, 2.0 -> base 1, 1, 2; the spare lot goes to
    # the tied largest remainder with the smaller id.
    state = ex04.AllocationState(fill_shares=500, orders={"acct-02": 300, "acct-01": 300, "acct-03": 400},
                                 lot_size=100)
    assert ex04.f_star(state) == {"acct-01": 200, "acct-02": 100, "acct-03": 200}


def test_f_star_is_a_valid_allocation_on_every_sampled_state():
    for s in ex04.sample_states(n=300):
        allocation = ex04.f_star(s)
        assert sum(allocation.values()) == s.fill_shares
        lots, total = s.fill_shares // s.lot_size, sum(s.orders.values())
        for account, shares in allocation.items():
            assert shares <= s.orders[account]
            assert abs(shares / s.lot_size - lots * s.orders[account] / total) < 1.0


def test_deterministic_substrate_dominates():
    table = ex04.dominance(ex04.sample_states()).set_index("substrate")
    d, m = table.loc["rules engine D"], table.loc["mock LLM M"]
    assert d["E l"] == 0.0 and d["P(action != f*)"] == 0.0 and d["replay rate"] == 1.0
    assert m["E l"] > 0.0 and m["P(action != f*)"] > 0.0 and m["replay rate"] < 1.0
    # Documentation, not protection: the two lines above and below hold by construction (D replays f*, and
    # the decomposition is an identity on any data); the by-hand f_star test is what protects the result.
    assert m["E l"] == pytest.approx(m["P(action != f*)"] * m["E[l | error]"])  # the proof's decomposition
    assert m["E[l | error]"] == pytest.approx(200.0)  # one lot moved: +100 to one account, -100 to another


def test_certificate_replays_and_detects_tampering():
    certificate = ex04.certify(ex04.sample_states(n=1)[0])
    assert ex04.replay(certificate)
    first = next(iter(certificate["allocation"]))
    assert not ex04.replay({**certificate, "allocation": {**certificate["allocation"], first: 0}})
    assert not ex04.replay({**certificate, "state": {**certificate["state"], "fill_shares": 0}})


def test_deterministic():
    states = ex04.sample_states(n=200)
    assert ex04.dominance(states).equals(ex04.dominance(states))
    assert ex04.audit_view(states) == ex04.audit_view(states)
