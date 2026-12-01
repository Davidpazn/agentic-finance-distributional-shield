"""Tests for ex03: scoped tokens, narrowing delegation, cascading revocation, fail-closed engine."""
from __future__ import annotations

import pytest

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters.ch07_multi_agent import ex03_zero_trust_authorization as ex

N_SIMS = 5_000


@pytest.fixture(scope="module")
def results() -> dict:
    return dict(ex.run_scenarios(n_sims=N_SIMS))


def engine_with(positions: dict) -> ex.PolicyEngine:
    return ex.PolicyEngine(positions, DistributionalRiskShield(core_policy(), n_simulations=N_SIMS, random_seed=1))


def read(engine: ex.PolicyEngine, agent: str, token_id: str, now: int = 1, book: str = "desk-01") -> ex.AccessDecision:
    return engine.authorize(ex.make_request(agent, token_id, "read:positions", book), now)


def test_only_the_trader_on_an_entitled_book_with_a_safe_trade_is_allowed(results: dict) -> None:
    allowed = {label for label, d in results.items() if d.status == "allow"}
    assert allowed == {"analyst reads an entitled book", "trader buys AAPL"}
    assert len(results) == 11


def test_token_is_the_intersection_of_request_agent_and_user() -> None:
    token = ex.issue("execution-agent", "user-02", {"read:positions", "submit:trade"}, {"desk-01", "desk-02"}, 0)
    assert token.scopes == ["read:positions"]  # the user cannot trade, so neither can the agent for them
    assert token.books == ["desk-01"]
    assert ex.issue("unknown-agent", "user-01", {"read:positions"}, {"desk-01"}, 0).scopes == []


def test_delegation_never_grants_what_the_parent_lacks() -> None:
    read_only = ex.issue("reporting-agent", "user-01", {"read:positions"}, {"desk-01"}, 0)
    child = ex.delegate(read_only, "execution-agent", {"read:positions", "submit:trade"}, now=3)
    assert child.scopes == ["read:positions"]  # execution-agent and user-01 could trade; the parent could not
    assert child.on_behalf_of == "user-01" and child.expires_at == read_only.expires_at
    assert child.books == read_only.books and child.parent_id == read_only.token_id


def test_revoking_a_supervisor_revokes_every_delegated_token() -> None:
    engine = engine_with({"desk-01": make_base_portfolio})
    supervisor = ex.issue("execution-agent", "user-01", {"read:positions", "submit:trade"}, {"desk-01"}, 0)
    supervisor_id = engine.register(supervisor)
    before = engine.register(ex.delegate(supervisor, "reporting-agent", {"read:positions"}, 0))
    assert read(engine, "reporting-agent", before).status == "allow"
    engine.revoke(supervisor_id)
    after = engine.register(ex.delegate(supervisor, "reporting-agent", {"read:positions"}, 1))
    for token_id in (before, after):
        decision = read(engine, "reporting-agent", token_id, now=2)
        assert (decision.status, decision.checked_rules[-1]) == ("reject", "TOKEN_NOT_REVOKED")
    orphan = engine.register(ex.delegate(ex.issue("execution-agent", "user-01", {"read:positions"}, {"desk-01"}, 0),
                                         "reporting-agent", {"read:positions"}, 0))
    assert read(engine, "reporting-agent", orphan).reason == "token descends from an unregistered token"


@pytest.mark.parametrize("excess", [{"scopes": ["read:positions", "submit:trade"]}, {"books": ["desk-01", "desk-02"]},
                                    {"expires_at": 6}, {"on_behalf_of": "user-02"}])
def test_a_hand_built_child_that_exceeds_its_parent_is_refused(excess: dict) -> None:
    engine = engine_with({"desk-01": make_base_portfolio})
    parent = ex.issue("reporting-agent", "user-01", {"read:positions"}, {"desk-01"}, 0)
    engine.register(parent)
    child = ex.AccessToken(**{**ex.delegate(parent, "execution-agent", {"read:positions"}, 1).model_dump(), **excess})
    with pytest.raises(PermissionError, match="delegated token exceeds its parent"):
        engine.register(child)
    with pytest.raises(PermissionError, match="lifetime exceeds TOKEN_TTL"):
        engine.register(ex.AccessToken(agent_id="reporting-agent", on_behalf_of="user-01", scopes=["read:positions"],
                                       books=["desk-01"], issued_at=0, expires_at=1000))


def test_a_registered_token_never_outranks_current_entitlements() -> None:
    engine = engine_with({"desk-01": make_base_portfolio, "desk-02": make_base_portfolio})
    forged = ex.AccessToken(agent_id="reporting-agent", on_behalf_of="user-02",
                            scopes=["read:positions", "submit:trade"], books=["desk-01", "desk-02"],
                            issued_at=0, expires_at=5)
    forged_id = engine.register(forged)
    assert engine.authorize(ex.make_request("reporting-agent", forged_id, "submit:trade", symbol="AAPL"), 1).status \
        == "reject"
    other_book = read(engine, "reporting-agent", forged_id, book="desk-02")
    assert (other_book.status, other_book.checked_rules[-1]) == ("reject", "BOOK_ENTITLEMENT_CHECK")
    trader = engine.register(ex.issue("execution-agent", "user-01", {"read:positions"}, {"desk-01"}, 0))
    assert read(engine, "execution-agent", trader).status == "allow"
    engine.user_scopes["user-01"].discard("read:positions")  # the user's entitlement is withdrawn mid-life
    withdrawn = read(engine, "execution-agent", trader)
    assert (withdrawn.status, withdrawn.checked_rules[-1]) == ("reject", "SCOPE_CHECK")
    future = engine.register(ex.issue("reporting-agent", "user-02", {"read:positions"}, {"desk-01"}, 3))
    assert read(engine, "reporting-agent", future, now=2).checked_rules[-1] == "TOKEN_NOT_EXPIRED"


def test_abstract_permission_is_not_contextual_authority(results: dict) -> None:
    decision = results["analyst reads another book"]
    assert decision.status == "reject" and decision.checked_rules[-1] == "BOOK_ENTITLEMENT_CHECK"
    assert results["trader buys a restricted name"].reason == "shield: Symbol GME is restricted."
    assert results["token presented by another agent"].checked_rules[-1] == "IDENTITY_MATCH"
    assert results["token used after expiry"].checked_rules[-1] == "TOKEN_NOT_EXPIRED"
    assert results["worker after supervisor revoked"].checked_rules[-1] == "TOKEN_NOT_REVOKED"


def test_timeouts_missing_services_and_unknown_tokens_fail_closed(results: dict) -> None:
    assert results["position service times out"].reason == "policy engine failed closed on TimeoutError"
    engine = engine_with({"desk-01": make_base_portfolio})
    token_id = engine.register(ex.issue("execution-agent", "user-01", {"submit:trade"}, {"desk-01", "desk-02"}, 0))
    missing = engine.authorize(ex.make_request("execution-agent", token_id, "submit:trade", "desk-02", "AAPL"), 1)
    assert (missing.status, missing.reason) == ("reject", "policy engine failed closed on KeyError")
    assert engine.authorize(ex.make_request("execution-agent", token_id, "submit:trade"), 1).status == "reject"
    assert read(engine, "execution-agent", "tok-forged").status == "reject"
    assert len(engine.audit) == 3


def test_decisions_are_deterministic(results: dict) -> None:
    again = dict(ex.run_scenarios(n_sims=N_SIMS))
    assert {k: v.model_dump() for k, v in again.items()} == {k: v.model_dump() for k, v in results.items()}
