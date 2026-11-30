"""Chapter 15, Audit Logging and Replay: Definition (Replay-complete audit log) and Theorem (Replay determinism).

Each decision is logged with every field the definition lists, the model's realized output kept as
data; replay recomputes the shield decision, action and post-action state and gets the same answer.
Notice that regenerating the model output instead of reading it breaks replay, and that a record
missing a field, or written by different shield code, is refused rather than half-replayed.
Run: python -m chapters.ch15_practitioner_playbook.ex07_replay_audit
"""
from __future__ import annotations

import inspect
import json
from typing import Any, Optional

from pydantic import BaseModel, ValidationError

import agentic_spine.shields
from agentic_spine import (DistributionalRiskShield, PortfolioState, ProposedAction, RiskPolicy, core_policy,
                           make_base_portfolio)
from chapters.ch15_practitioner_playbook._hashing import canonical_hash
from experiments.execution_spine import DEFAULT_SEED, VALIDATOR_VERSION, policy_version, state_hash

DEFINITION_FIELDS = {  # Definition (Replay-complete audit log): item -> record field
    "observation identifiers": "observation_ids", "retrieval identifiers": "context_hashes",
    "tool schemas and versions": "schema_version", "model identifier": "model_id",
    "prompt template identifier": "prompt_template_id", "realized model output": "realized_model_output",
    "deterministic code hash": "code_hash", "random seeds used outside the model": "seeds",
    "shield state": "state_snapshot_id", "shield decision": "shield_decision",
    "executed action": "final_action", "post-action state update": "post_action_state_hash",
}
# Illustrative, not from the text: Monte Carlo size and version labels.
N_SIMS = 20_000
SHIELD_VERSION = f"{VALIDATOR_VERSION}+seed{DEFAULT_SEED}+n{N_SIMS}"
SCHEMA_VERSION = "ProposedAction@agentic_spine"


class AuditRecord(BaseModel):
    """One decision: the definition's fields plus the fields the printed replay listing reads."""

    model_config = {"extra": "forbid"}

    decision_id: str
    input_event: Optional[str] = None
    observation_ids: Optional[list[str]] = None
    context_hashes: Optional[list[str]] = None
    schema_version: Optional[str] = None
    model_id: Optional[str] = None
    prompt_template_id: Optional[str] = None
    realized_model_output: Optional[str] = None
    code_hash: Optional[str] = None
    seeds: Optional[dict[str, int]] = None
    state_snapshot_id: Optional[str] = None
    policy_version: Optional[str] = None
    shield_version: Optional[str] = None
    structured_proposal: Optional[dict[str, Any]] = None
    shield_decision: Optional[dict[str, Any]] = None
    final_action: Optional[dict[str, Any]] = None
    post_action_state_hash: Optional[str] = None
    tool_response: Optional[str] = None
    human_decision: Optional[str] = None


def missing_definition_fields(record: AuditRecord) -> list[str]:
    """Definition items the record lacks; any one means it is not replay-complete."""
    return [item for item, name in DEFINITION_FIELDS.items() if getattr(record, name) is None]


def shield_code_hash() -> str:
    """Hash of ``agentic_spine.shields`` source only (contracts and market code are not covered)."""
    return canonical_hash(inspect.getsource(agentic_spine.shields), 16)


class MockSamplingLLM:
    """Mock LLM: each call returns the next sampled proposal, as a model sampled at temperature > 0 would."""

    def __init__(self, samples: tuple[tuple[str, float], ...] = (("AAPL", 150_000.0), ("AAPL", 400_000.0))):
        self.samples, self.calls = samples, 0

    def propose(self, context: list[str]) -> str:
        """Return the realized output as JSON text."""
        symbol, notional = self.samples[self.calls % len(self.samples)]
        self.calls += 1
        return json.dumps({"symbol": symbol, "side": "BUY", "notional_value": notional,
                           "rationale": f"Rebalance toward target using {len(context)} documents."})


class Store(dict):
    """A dict-backed store exposing the load methods the printed listing calls."""

    def load(self, key: str) -> Any:
        return self[key]

    def load_by_hash(self, hashes: list[str]) -> list[Any]:
        return [self[h] for h in hashes]

    def load_snapshot(self, snapshot_id: str) -> Any:
        return self[snapshot_id]


class SchemaValidator:
    """Checks a structured proposal against the typed contract of a known schema version."""

    def validate(self, proposal: dict[str, Any], version: Optional[str] = None) -> str:
        if version is not None and version != SCHEMA_VERSION:
            return f"invalid (unknown schema version {version!r})"
        try:
            ProposedAction(**proposal)
            return "valid"
        except (ValidationError, TypeError) as error:
            return f"invalid ({type(error).__name__})"


class VersionedShield:
    """The spine shield pinned by version (seed and size), with the listing's ``validate`` call."""

    def __init__(self, seed: int, n_simulations: int):
        self.seed, self.n_simulations = seed, n_simulations

    def validate(self, proposal: dict[str, Any], state: PortfolioState, policy: RiskPolicy) -> dict[str, Any]:
        if SchemaValidator().validate(proposal) != "valid":
            return {"status": "reject", "reason": "schema validation failed"}
        shield = DistributionalRiskShield(policy, self.n_simulations, random_seed=self.seed)
        return shield.evaluate(ProposedAction(**proposal), state).model_dump(mode="json", exclude={"audit_id"})


def make_stores() -> dict[str, Any]:
    """The six objects the printed listing reads, under its names."""
    return {"audit_log": Store(), "retrieval_store": Store(), "state_store": Store(), "policy_store": Store(),
            "shield_store": Store({SHIELD_VERSION: VersionedShield(DEFAULT_SEED, N_SIMS)}),
            "schema_validator": SchemaValidator()}


def replay_decision(decision_id, *, audit_log, retrieval_store, state_store, policy_store, shield_store,
                    schema_validator) -> dict[str, Any]:
    """The printed listing; the stores are passed in under the names it uses."""
    record = audit_log.load(decision_id)
    context = retrieval_store.load_by_hash(record.context_hashes)
    state = state_store.load_snapshot(record.state_snapshot_id)
    policy = policy_store.load(record.policy_version)
    shield = shield_store.load(record.shield_version)

    proposal = record.structured_proposal
    schema_result = schema_validator.validate(proposal, record.schema_version)
    shield_result = shield.validate(proposal, state, policy)

    return {
        "input": record.input_event,
        "context": context,
        "state": state,
        "proposal": proposal,
        "schema_result": schema_result,
        "shield_result": shield_result,
        "final_action": record.final_action,
        "tool_response": record.tool_response,
        "human_decision": record.human_decision
    }


def parse_output(text: str) -> dict[str, Any]:
    """The model's text becomes a structured proposal; unparseable text becomes one that fails the schema."""
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"unparsed": text}
    except json.JSONDecodeError:
        return {"unparsed": text}


def execute(proposal: dict[str, Any], shield_result: dict[str, Any], state: PortfolioState) -> tuple[dict, str]:
    """Deterministic executor and post-action update: an allowed trade moves the exposure."""
    if shield_result["status"] != "allow":
        return {"action": "none"}, state_hash(state)
    trade = ProposedAction(**proposal)
    exposure = state.current_exposure | {trade.symbol: state.current_exposure[trade.symbol] + trade.signed_notional()}
    after = state.model_copy(update={"current_exposure": exposure})
    return {"action": "execute", **trade.model_dump(mode="json")}, state_hash(after)


def decide(input_event: str, documents: list[str], llm: MockSamplingLLM, stores: dict[str, Any]) -> AuditRecord:
    """Run one decision live and write its replay-complete record."""
    portfolio, policy = make_base_portfolio(), core_policy()
    snapshot_id, pol_v = "snap-" + state_hash(portfolio), policy_version(policy)
    stores["state_store"][snapshot_id], stores["policy_store"][pol_v] = portfolio, policy
    hashes = [canonical_hash(doc, 16) for doc in documents]
    stores["retrieval_store"].update(zip(hashes, documents))
    output = llm.propose(documents)
    proposal = parse_output(output)
    shield_result = stores["shield_store"].load(SHIELD_VERSION).validate(proposal, portfolio, policy)
    action, post_hash = execute(proposal, shield_result, portfolio)
    fields = {"input_event": input_event, "observation_ids": [snapshot_id], "context_hashes": hashes,
              "schema_version": SCHEMA_VERSION, "model_id": "mock-sampling-llm-v1", "prompt_template_id": "pt-07",
              "realized_model_output": output, "code_hash": shield_code_hash(), "seeds": {"shield_mc": DEFAULT_SEED},
              "state_snapshot_id": snapshot_id, "policy_version": pol_v, "shield_version": SHIELD_VERSION,
              "structured_proposal": proposal, "shield_decision": shield_result, "final_action": action,
              "post_action_state_hash": post_hash, "human_decision": "none",
              "tool_response": "accepted" if action["action"] == "execute" else "none"}
    record = AuditRecord(decision_id="dec-" + canonical_hash(fields, 12), **fields)
    stores["audit_log"][record.decision_id] = record
    return record


def verify_replay(decision_id: str, stores: dict[str, Any], llm: Optional[MockSamplingLLM] = None) -> str:
    """Extension: Theorem (Replay determinism) as a check against the log; ``llm`` regenerates the output instead."""
    record = stores["audit_log"].load(decision_id)
    missing = missing_definition_fields(record)
    if missing:
        return "refused: missing " + ", ".join(missing)
    if record.code_hash != shield_code_hash():
        return "refused: shield code differs from the logged code hash"
    context = stores["retrieval_store"].load_by_hash(record.context_hashes)
    output = llm.propose(context) if llm else record.realized_model_output
    candidate = record.model_copy(update={"structured_proposal": parse_output(output)})
    replayed = replay_decision(decision_id, **(stores | {"audit_log": Store({decision_id: candidate})}))
    action, post_hash = execute(replayed["proposal"], replayed["shield_result"], replayed["state"])
    logged = (record.shield_decision, record.final_action, record.post_action_state_hash)
    return "reproduced" if (replayed["shield_result"], action, post_hash) == logged else "diverged"


DEMO_DOCUMENTS = ["Target weight memo: tech sleeve under target by 4%.", "Desk note: AAPL liquidity normal."]


def demo() -> dict[str, Any]:
    """Two decisions, then replay from the log, replay by regeneration, and two refusals."""
    stores, llm = make_stores(), MockSamplingLLM()
    buy = decide("rebalance request rq-0001", DEMO_DOCUMENTS, llm, stores)
    blocked = decide("momentum request rq-0002", DEMO_DOCUMENTS, MockSamplingLLM((("GME", 250_000.0),)), stores)
    log = stores["audit_log"]
    gutted = buy.model_copy(update={"decision_id": "dec-gutted", "realized_model_output": None})
    recompiled = buy.model_copy(update={"decision_id": "dec-newcode", "code_hash": "0" * 16})
    log.update({gutted.decision_id: gutted, recompiled.decision_id: recompiled})
    return {"records": [buy, blocked], "replays": {
        f"{buy.decision_id} from the log": verify_replay(buy.decision_id, stores),
        f"{blocked.decision_id} from the log": verify_replay(blocked.decision_id, stores),
        f"{buy.decision_id} regenerated": verify_replay(buy.decision_id, stores, llm),
        "record without model output": verify_replay(gutted.decision_id, stores),
        "record from other shield code": verify_replay(recompiled.decision_id, stores)}}


def main() -> None:
    """Print each record's completeness and action, then each replay outcome."""
    out = demo()
    print("Model outputs come from MockSamplingLLM (mock LLM).")
    for record in out["records"]:
        complete = len(DEFINITION_FIELDS) - len(missing_definition_fields(record))
        print(f"{record.decision_id}: {complete}/{len(DEFINITION_FIELDS)} definition fields; shield "
              f"{record.shield_decision['status']}; action {record.final_action['action']}")
    for name, outcome in out["replays"].items():
        print(f"  {name:<34} {outcome}")


if __name__ == "__main__":
    main()
