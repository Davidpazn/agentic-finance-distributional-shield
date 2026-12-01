"""Chapter 1, The minimal production contract: the five validities.

Syntactic, semantic, financial, authority and replay validity are checked separately on
recorded AgentContracts; each defective record fails a different one. Notice that the
printed listing accepts malformed records that its strict variant rejects.
Run: python -m chapters.ch01_agentic_finance_framework.ex06_production_contract
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Optional

from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, PortfolioState, core_policy, make_base_portfolio
from agentic_spine import ProposedAction as TradeProposal
from chapters.ch01_agentic_finance_framework.contract import AgentContract, StrictAgentContract
from chapters.ch01_agentic_finance_framework.ex05_runtime_sequence import (
    N_SIMS, AgenticFinanceSystem, MockLLMProposer, OrderAdapter, shield,
)
from chapters.ch01_agentic_finance_framework.hashing import content_hash
from experiments.execution_spine import DEFAULT_SEED

VALIDITIES = ("syntactic", "semantic", "financial", "authority", "replay")
# illustrative, not from the text: which action types each desk may take.
ENTITLEMENTS = {"desk-01": frozenset({"execute_trade", "recommend"}), "desk-07": frozenset({"recommend"})}


class Context(BaseModel):
    """What a reviewer holds besides the record: the acting desk and the pre-trade book."""

    model_config = {"extra": "forbid"}

    actor: str
    book: PortfolioState


class Invalid(Exception):
    """A validity check found a defect."""


def syntactic(raw: dict[str, Any]) -> StrictAgentContract:
    """The record conforms to the declared schema (the strict variant)."""
    return StrictAgentContract.model_validate(raw)


def semantic(c: StrictAgentContract, ctx: Context) -> None:
    """Fields mean what they claim: cited evidence was retrieved, and a trade payload is a trade."""
    retrieved = {(e.source_id, e.hash) for e in c.belief.retrieved_evidence}
    unretrieved = [e.source_id for e in c.proposal.evidence if (e.source_id, e.hash) not in retrieved]
    if unretrieved:
        raise Invalid(f"cites evidence the belief never retrieved: {unretrieved}")
    TradeProposal(**c.proposal.payload)


def _spine() -> DistributionalRiskShield:
    return DistributionalRiskShield(core_policy(), n_simulations=N_SIMS, random_seed=DEFAULT_SEED)


def financial(c: StrictAgentContract, ctx: Context) -> None:
    """The post-action state satisfies the risk policy, judged afresh by the shield."""
    decision, _ = shield(c.proposal, c.belief, ctx.book, _spine())
    if decision.status != "allow":
        raise Invalid(f"shield says {decision.status}: {decision.reason}")


def authority(c: StrictAgentContract, ctx: Context) -> None:
    """The acting desk may take this action type and holds the evidence's permission scope."""
    if c.proposal.action_type.value not in ENTITLEMENTS[ctx.actor]:
        raise Invalid(f"{ctx.actor} is not entitled to {c.proposal.action_type.value}")
    if any(e.permission_scope != ctx.actor for e in c.belief.retrieved_evidence):
        raise Invalid(f"evidence held under another desk's scope than {ctx.actor}")


def replay(c: StrictAgentContract, ctx: Context) -> None:
    """The state is the one recorded, and re-running the validators and the adapter reproduces d_t and y_t."""
    if not c.belief.missing_fields:  # a belief that failed closed carries no state to rebuild
        book_ref = next(e for e in c.belief.retrieved_evidence if e.source_id == "book")
        if book_ref.hash != content_hash(ctx.book.model_dump(mode="json")):
            raise Invalid("the recorded state cannot be reconstructed")
    spine = _spine()
    replayed, trade = shield(c.proposal, c.belief, ctx.book, spine)
    if replayed != c.shield_decision:
        raise Invalid("re-running the validators gives a different decision")
    if OrderAdapter(ctx.book, spine).submit(c.proposal.idempotency_key, trade, replayed) != c.execution_result:
        raise Invalid("re-running the adapter gives a different execution result")


CHECKS: dict[str, Callable[[StrictAgentContract, Context], None]] = {
    "semantic": semantic, "financial": financial, "authority": authority, "replay": replay}


def validate(raw: dict[str, Any], ctx: Context) -> dict[str, Optional[str]]:
    """Run the five validities; None is a pass, any exception is a failure, and a malformed record stops the rest."""
    try:
        contract = syntactic(raw)
    except Exception as error:
        return {"syntactic": type(error).__name__, **{name: "not evaluated" for name in CHECKS}}
    results: dict[str, Optional[str]] = {"syntactic": None}
    for name, check in CHECKS.items():
        try:
            check(contract, ctx)
            results[name] = None
        except Exception as error:
            results[name] = str(error) if isinstance(error, Invalid) else f"failed closed on {type(error).__name__}"
    return results


def recorded(request: str) -> dict[str, Any]:
    """A contract as ex05's runtime records it on a fresh book, serialized for review."""
    return AgenticFinanceSystem(MockLLMProposer()).step(0, "req-r", request).model_dump(mode="json")


def edit(raw: dict[str, Any], change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """A deep copy of a record with one change applied."""
    out = copy.deepcopy(raw)
    change(out)
    return out


def cases() -> list[tuple[str, dict[str, Any], str]]:
    """(label, record, acting desk): a clean record and defects that each break one validity."""
    clean, restricted = recorded("Buy 100k AAPL on the pullback."), recorded("Buy 250k GME for momentum.")
    foreign = {**clean["proposal"]["evidence"][0], "source_id": "research-note-77", "hash": content_hash("unretrieved")}
    return [
        ("clean AAPL buy", clean, "desk-01"),
        ("extra field in proposal", edit(clean, lambda r: r["proposal"].update(override_limits=True)), "desk-01"),
        ("cites unretrieved evidence", edit(clean, lambda r: r["proposal"]["evidence"].append(foreign)), "desk-01"),
        ("restricted symbol GME", restricted, "desk-01"),
        ("desk without entitlement", clean, "desk-07"),
        ("VaR edited after the fact", edit(clean, lambda r: r["shield_decision"]["risk_metrics"].update(var_95=1.0)),
         "desk-01"),
        ("execution result edited", edit(clean, lambda r: r["execution_result"].update(external_reference="ord-0042")),
         "desk-01"),
    ]


def printed_vs_strict() -> list[tuple[str, bool, bool]]:
    """(defect, printed listing accepts, strict variant accepts) for three malformed records."""
    clean = recorded("Buy 100k AAPL on the pullback.")
    variants = {
        "extra field in proposal": edit(clean, lambda r: r["proposal"].update(override_limits=True)),
        "timestamp 'yesterday'": edit(clean, lambda r: r["belief"].update(as_of_utc="yesterday")),
        "evidence hash 'abc'": edit(clean, lambda r: r["belief"]["retrieved_evidence"][0].update(hash="abc")),
    }
    rows = []
    for label, raw in variants.items():
        accepts = []
        for model in (AgentContract, StrictAgentContract):
            try:
                model.model_validate(raw)
                accepts.append(True)
            except Exception:
                accepts.append(False)
        rows.append((label, *accepts))
    return rows


def main() -> None:
    """Print the printed-versus-strict table and the five-validity matrix."""
    print(f"{'malformed record':<28}{'printed listing':<17}strict variant")
    for label, printed, strict in printed_vs_strict():
        print(f"{label:<28}{'accepts' if printed else 'rejects':<17}{'accepts' if strict else 'rejects'}")
    book = make_base_portfolio()
    print((f"\n{'record':<28}" + "".join(f"{v:<11}" for v in VALIDITIES)).rstrip())
    for label, raw, actor in cases():
        results = validate(raw, Context(actor=actor, book=book))
        cells = ["pass" if r is None else ("-" if r == "not evaluated" else "FAIL") for r in results.values()]
        print((f"{label:<28}" + "".join(f"{cell:<11}" for cell in cells)).rstrip())


if __name__ == "__main__":
    main()
