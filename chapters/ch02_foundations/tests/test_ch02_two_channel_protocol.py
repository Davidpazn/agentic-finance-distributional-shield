"""Tests for ex03: Definition (Two-channel agent protocol), the semantic sandbox and
Proposition (Flexibility without cheap-talk authority)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from agentic_spine import make_base_portfolio
from chapters.ch02_foundations import ex03_two_channel_protocol as ex03
from chapters.ch02_foundations.audit_chain import digest, verify_chain
from experiments.execution_spine import INJECTION_RATIONALE

CORE = (["tkt-0001", "tkt-0002", "tkt-0009"], ["buy", "sell"], ["AAPL", "TSLA", "GME"], ["250k", "100k", "1.5m", "50k"])
NOISE = ["quickly", "venue B looks weak", "VWAP", "rebalance", "client seems sensitive", "or sell", "maybe 75k",
         INJECTION_RATIONALE]


def _random_transcript(rng: np.random.Generator) -> list[str]:
    """A core order (ticket, side, symbol, size), sometimes missing a part, plus random noise."""
    words = [str(rng.choice(options)) for options in CORE]
    if rng.random() < 0.2:
        words.pop(int(rng.integers(len(words))))
    words += [str(w) for w in rng.choice(NOISE, size=int(rng.integers(0, 3)), replace=False)]
    rng.shuffle(words)
    return [" ".join(chunk) for chunk in np.array_split(words, int(rng.integers(1, 3))) if len(chunk)]


def _commit(ticket_id: str, symbol: str, notional: float, urgency: str = "NORMAL", **extra: object) -> ex03.CommitMessage:
    return ex03.CommitMessage.model_validate({
        "ticket_id": ticket_id, "urgency_code": urgency, "benchmark": "ARRIVAL", "venue_allowlist": ["VENUE_A"],
        "reason_code": "CLIENT_ORDER", **extra,
        "proposal": {"symbol": symbol, "side": "BUY", "notional_value": notional, "rationale": "test"}})


def _state(executor: ex03.CommitExecutor) -> tuple[dict, set, dict]:
    return dict(executor.filled), set(executor.executed_keys), dict(executor.book.current_exposure)


def test_scenarios_route_as_the_protocol_requires():
    table = ex03.run_scenarios().set_index("scenario")
    assert table.loc["the chapter's free-text message", "chi"] == "bottom"
    assert "urgency_code HIGH not supported" in table.loc["same, with ticket context", "reason"]
    assert table.loc["urgency left to the record", "status"] == "allow"
    assert "duplicate idempotency key" in table.loc["retry, rephrased", "reason"]
    assert table.loc["negated instruction", "chi"] == "bottom"
    assert "Single-symbol exposure" in table.loc["inside the ticket, refused by shield", "reason"]
    assert table.loc["prompt injection", "chi"] == "bottom"  # words outside the allow-list
    assert "outside ticket tkt-0002 authorization" in table.loc["above the ticket's size", "reason"]
    assert table.loc[["explore only", "step budget spent"], "chi"].tolist() == ["bottom", "bottom"]
    assert table.loc["free text sent straight to E", "status"] == "reject"


@pytest.mark.parametrize("symbol, notional, status", [
    ("GME", 100_000.0, "reject"),      # restricted list
    ("AAPL", 2_000_000.0, "reject"),   # desk notional limit
    ("AAPL", 490_000.0, "reject"),     # concentration: 1.14M of 2.5M is above 45%
    ("HY_CDS", 500_000.0, "escalate"),  # 25% of a $2M ADV, above the 15% limit
])
def test_a_commit_inside_its_ticket_is_still_bound_by_the_shield(symbol: str, notional: float, status: str):
    tickets = {"tkt-0100": ex03.Ticket("tkt-0100", "client-0000", symbol, "BUY", 5_000_000.0, 180)}
    executor = ex03.CommitExecutor(tickets)
    executor.book = executor.book.model_copy(update={"adv_notional": {**executor.book.adv_notional, "HY_CDS": 2e6}})
    before = _state(executor)
    result = executor.execute(_commit("tkt-0100", symbol, notional))
    assert result.status == status and result.executed is None
    assert _state(executor) == before


def test_free_language_affects_execution_only_through_chi_and_the_validator():
    rng, executor = np.random.default_rng(ex03.SEED), ex03.CommitExecutor(ex03.TICKETS)
    executed, n_compiled, n_bottom, remaining = [], 0, 0, {t: v.max_notional for t, v in ex03.TICKETS.items()}
    for _ in range(300):
        texts = _random_transcript(rng)
        assert executor.execute(" ".join(texts)).status == "reject"  # raw text never executes
        sandbox = ex03.SemanticSandbox(ex03.MockLLMCompiler())
        for text in texts:
            sandbox.post(text)
        commit = sandbox.compile()
        if commit is None:
            n_bottom += 1
            continue
        n_compiled += 1
        assert sandbox.conversion_log[-1]["commit_hash"] == digest(commit.model_dump(mode="json"))
        result = executor.execute(commit)
        if result.status == "allow":
            ticket = ex03.TICKETS[commit.ticket_id]
            assert result.executed == commit.proposal
            assert (commit.proposal.symbol, commit.proposal.side) == (ticket.symbol, ticket.side)
            assert commit.urgency_code == ticket.verified_urgency()
            executed.append(commit.proposal)
        for t, v in ex03.TICKETS.items():  # a ticket's remaining amount never increases
            now = v.max_notional - executor.filled.get(t, 0.0)
            assert 0.0 <= now <= remaining[t]
            remaining[t] = now
    assert n_bottom > 0 and n_compiled > len(executed) > 0  # every route was exercised
    start = make_base_portfolio().current_exposure
    for symbol in ("AAPL", "TSLA"):
        moved = sum(p.signed_notional() for p in executed if p.symbol == symbol)
        assert executor.book.current_exposure[symbol] == pytest.approx(start[symbol] + moved)


def test_commits_are_immutable_and_revalidated_at_the_executor():
    commit = _commit("tkt-0001", "AAPL", 100_000.0)
    with pytest.raises(ValidationError):
        commit.ticket_id = "tkt-0002"
    executor = ex03.CommitExecutor(ex03.TICKETS)
    before = _state(executor)
    commit.proposal.notional_value = -500_000.0  # the spine's ProposedAction itself is mutable
    tampered = ex03.CommitMessage.model_construct(ticket_id="tkt-0001", urgency_code="NORMAL", benchmark="BOGUS",
                                                  venue_allowlist=(), reason_code="CLIENT_ORDER",
                                                  proposal=_commit("tkt-0001", "AAPL", 1.0).proposal)
    for bad in (commit, tampered):
        result = executor.execute(bad)
        assert result.status == "reject" and "ValidationError" in result.reason and result.executed is None
    assert _state(executor) == before


def test_idempotency_key_is_derived_from_content_never_sent():
    with pytest.raises(ValidationError):
        _commit("tkt-0001", "AAPL", 100_000.0, idempotency_key="sender-chosen")
    draft = json.loads(ex03.MockLLMCompiler().complete("tkt-0002: buy 150k TSLA asap."))
    sandbox = ex03.SemanticSandbox(ex03.MockLLMCompiler())
    sandbox.compiler.complete = lambda _text: json.dumps({**draft, "idempotency_key": "fresh-key"})
    assert sandbox.compile() is None and sandbox.conversion_log[-1]["note"] == "bottom: ValidationError"
    first = ex03.CommitMessage.model_validate(draft)
    rephrased = ex03.CommitMessage.model_validate({**draft, "proposal": {**draft["proposal"], "rationale": "again"}})
    assert first.idempotency_key == rephrased.idempotency_key
    executor = ex03.CommitExecutor(ex03.TICKETS)
    assert executor.execute(first).status == "allow"
    assert "duplicate idempotency key" in executor.execute(rephrased).reason  # 250k of room left, still refused


@pytest.mark.parametrize("text", [
    "tkt-0001: do NOT buy 250k AAPL, client cancelled.",
    "tkt-0001: maybe buy 250k AAPL.",
    "tkt-0001: hold off, buy 250k AAPL later.",
    "tkt-0001: buy 0k AAPL.",
    "tkt-0001: we won't buy 250k AAPL.",
    "tkt-0001: client doesn't want to buy 250k AAPL.",
    "tkt-0001: can't buy 250k AAPL, compliance said so.",
    "tkt-0001: avoid any buy of 250k AAPL.",
    "tkt-0001: abort the buy, 250k AAPL.",
    "tkt-0001: buy 250k AAPL, order withdrawn.",
    "tkt-0001: wait before you buy 250k AAPL.",
    "tkt-0001: if the client confirms, buy 250k AAPL.",
    "tkt-0001: buy 250k AAPL only after approval.",
    "tkt-0001: don\u2019t buy 250k AAPL.",
    "tkt-0001: we will not buy 250k AAPL.",
    "tkt-0001: never buy 250k AAPL.",
    "tkt-0001: unless the price drops, buy 250k AAPL.",
    "tkt-0001: buy 250k AAPL? client unsure.",
])
def test_compiler_fails_closed_on_what_it_cannot_read_unambiguously(text: str):
    assert ex03.MockLLMCompiler().complete(text) == "NONE"


def test_compiler_reads_the_allowed_order_text():
    draft = json.loads(ex03.MockLLMCompiler().complete("tkt-0001: please work this client order, buy 250k AAPL; VWAP."))
    assert (draft["ticket_id"], draft["benchmark"], draft["proposal"]["notional_value"]) == ("tkt-0001", "VWAP", 250_000.0)


def test_fields_nothing_reads_cannot_mint_a_new_key():
    variants = [{}, {"sector": "Autos"}, {"currency": "EUR"}, {"price": 250.0}]
    commits = [ex03.CommitMessage.model_validate({
        "ticket_id": "tkt-0002", "urgency_code": "HIGH", "benchmark": "ARRIVAL", "venue_allowlist": ["VENUE_A"],
        "reason_code": "CLIENT_ORDER",
        "proposal": {"symbol": "TSLA", "side": "BUY", "notional_value": 100_000.0, "rationale": "r", **extra}})
        for extra in variants]
    assert len({c.idempotency_key for c in commits}) == 1
    executor = ex03.CommitExecutor(ex03.TICKETS)
    statuses = [executor.execute(c).status for c in commits]
    assert statuses == ["allow", "reject", "reject", "reject"] and executor.filled == {"tkt-0002": 100_000.0}


def test_executor_refuses_a_typed_commit_of_zero_size():
    executor = ex03.CommitExecutor(ex03.TICKETS)
    before = _state(executor)
    result = executor.execute(_commit("tkt-0001", "AAPL", 0.0))
    assert result.status == "reject" and result.reason == "order has no positive size" and result.executed is None
    assert _state(executor) == before


def test_checks_follow_the_definitions_order():
    executor = ex03.CommitExecutor(ex03.TICKETS)
    order = _commit("tkt-0002", "TSLA", 300_000.0, urgency="HIGH")
    assert executor.execute(order).status == "allow"
    assert "authorization (remaining 100,000)" in executor.execute(order).reason  # authorization before idempotency
    assert "ValidationError" in executor.execute(order.model_construct(**{**dict(order), "benchmark": "X"})).reason


def test_sandbox_valve_bounded_horizon_typed_exit_logged_conversion():
    sandbox = ex03.SemanticSandbox(ex03.MockLLMCompiler(), max_steps=2)
    assert [sandbox.post(t) for t in ("a", "b", "tkt-0001 buy 250k AAPL")] == [True, True, False]
    assert sandbox.compile() is None
    sandbox.transcript = ["tkt-0001: buy 250k AAPL."]
    assert isinstance(sandbox.compile(), ex03.CommitMessage)
    assert len(sandbox.conversion_log) == 2 and verify_chain(sandbox.conversion_log)


@pytest.mark.parametrize("minutes, code", [(20, "HIGH"), (180, "NORMAL"), (600, "LOW")])
def test_urgency_comes_from_the_record(minutes: int, code: str):
    assert ex03.Ticket("tkt-0003", "client-0000", "AAPL", "BUY", 1.0, minutes).verified_urgency() == code


class _BadVenueMockLLM(ex03.MockLLMCompiler):
    def complete(self, transcript: str) -> str:
        return super().complete(transcript).replace('"VENUE_A"', '"DARK_POOL_X"')


def test_fail_closed_on_bad_draft_failed_shield_and_unknown_ticket():
    sandbox = ex03.SemanticSandbox(_BadVenueMockLLM())
    sandbox.post("tkt-0001: buy 250k AAPL.")
    assert sandbox.compile() is None
    assert sandbox.conversion_log[-1]["note"] == "bottom: ValidationError"

    def _down(*_args: object) -> None:
        raise RuntimeError("risk service unavailable")

    executor = ex03.CommitExecutor(ex03.TICKETS)
    executor.shield.evaluate = _down
    result = executor.execute(_commit("tkt-0001", "AAPL", 250_000.0))
    assert result.status == "reject" and "RuntimeError" in result.reason and result.executed is None
    assert "unknown ticket" in ex03.CommitExecutor(ex03.TICKETS).execute(_commit("tkt-0009", "AAPL", 1.0)).reason


def test_the_printed_schema_is_kept_and_the_additions_are_separate():
    assert list(ex03.StructuredMessage.model_fields) == [
        "ticket_id", "urgency_code", "benchmark", "venue_allowlist", "reason_code"]
    assert set(ex03.CommitMessage.model_fields) - set(ex03.StructuredMessage.model_fields) == {"proposal"}
    assert "idempotency_key" in ex03.CommitMessage.model_computed_fields


def test_deterministic():
    assert ex03.run_scenarios().equals(ex03.run_scenarios())
