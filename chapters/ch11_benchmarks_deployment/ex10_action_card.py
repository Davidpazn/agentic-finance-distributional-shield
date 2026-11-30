"""Chapter 11, From Model Cards to Action Cards (sec:action-cards).

An action card declares what the agent may do and how it is controlled; binding
checks it against the running system: the policy version recorded in the committed
audit log (a literal, so any change to any live limit is a no-go), the actions actually proposed, the shield's evaluated
rules, the replay validator (ex05), the orbit test (ex09) and an injected review
clock. The forbidden-symbol and authority checks are one-directional by design (the
shield may be stricter than the card); model_card and data_scope are documentation
only. Notice that documentation alone is not control: a drifted card blocks
deployment. Extension: the checks themselves are this package's, not the text's.
Run: python -m chapters.ch11_benchmarks_deployment.ex10_action_card
"""
from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path
from typing import Callable, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from agentic_spine import ActionType, core_policy
from experiments.execution_spine import policy_version, run_experiment

from .ex05_replay_packet import DATA_FILES, MANIFEST, validate_packet, write_packet
from .ex09_orbit_dispersion import orbit_packet, orbit_statistics

OPAQUE_ID = r"^[a-z]+-[0-9a-z]+$"
REPLAY_PROCEDURE = f"{validate_packet.__module__.rsplit('.', 1)[-1]}.{validate_packet.__name__}"
PINNED_POLICY_VERSION = "Core teaching policy@0c4fc38b"  # as recorded in data/execution_spine_audit_log.csv
AS_OF = date(2026, 11, 30)  # illustrative, not from the text: the injected clock for the review check


class ActionCard(BaseModel):
    """The binding layer of tab:from-model-cards-to-action-cards, one field group per artifact row."""

    model_config = {"extra": "forbid", "protected_namespaces": ()}  # the field model_card mirrors the text

    card_id: str = Field(pattern=OPAQUE_ID)
    # Model card: action classes, authority level, forbidden actions, fallback owner, review cadence.
    model_card: str
    action_classes: list[ActionType]
    authority_limit: float = Field(gt=0)
    forbidden_symbols: list[str]
    fallback_owner: str = Field(pattern=OPAQUE_ID)
    review_cadence_days: int = Field(gt=0, le=365)
    last_reviewed: date
    # Data card or statement: regime, desk, period, transport limits.
    data_scope: str
    # Robustness report: an orbit claim p_crit <= eps, if the card makes one.
    robustness_eps_crit: Optional[float] = None
    # Shield specification: the policy version it enforces, the rules it must run, and how decisions replay.
    policy_version: str
    shield_rules: list[str]
    replay_procedure: str
    # Model-risk file: independent challenge. Audit packet: the files every run must produce.
    independent_validator: str = Field(pattern=OPAQUE_ID)
    audit_packet_files: list[str]


class Evidence(BaseModel):
    """What the running system actually enforces and produces."""

    model_config = {"extra": "forbid"}

    as_of: date
    policy_version: str
    restricted_list: list[str]
    desk_limit: float
    action_types_seen: list[str]
    rules_on_allow: list[str]
    replay_procedure: str
    replay_status: Literal["allow", "escalate", "reject"]
    orbit_p_lower: float
    packet_files: list[str]


def gather_evidence(as_of: date = AS_OF) -> Evidence:
    """Run the B3 spine, write and validate its anchored replay packet in a temporary directory, run the orbit test."""
    policy = core_policy()
    with tempfile.TemporaryDirectory() as tmp:
        anchor = write_packet(run_experiment(), Path(tmp))
        verdict = validate_packet(Path(tmp), anchor)
        audit = pd.read_csv(Path(tmp) / "shield_audit.csv")
        trace = [json.loads(line) for line in (Path(tmp) / "proposal_trace.jsonl").read_text().splitlines()]
        files = sorted(p.name for p in Path(tmp).iterdir())
    rules = audit.loc[audit["status"] == "allow", "rules"].iloc[0].split(" | ")
    seen = sorted({t["typed"]["action_type"] for t in trace if t["typed"]})
    return Evidence(as_of=as_of, policy_version=policy_version(policy), restricted_list=policy.restricted_list,
                    desk_limit=policy.desk_risk_limit, action_types_seen=seen, rules_on_allow=rules,
                    replay_procedure=REPLAY_PROCEDURE, replay_status=verdict.status,
                    orbit_p_lower=orbit_statistics(orbit_packet())["p_lower"], packet_files=files)


CHECKS: dict[str, Callable[[ActionCard, Evidence], Optional[str]]] = {
    "live policy is the pinned version": lambda c, e: (
        f"live policy {e.policy_version} != card {c.policy_version}" if e.policy_version != c.policy_version else None),
    "every proposed action is a declared class": lambda c, e: (
        f"undeclared: {sorted(set(e.action_types_seen) - {a.value for a in c.action_classes})}"
        if set(e.action_types_seen) - {a.value for a in c.action_classes} else None),
    "review is within its cadence": lambda c, e: (
        f"last review {(e.as_of - c.last_reviewed).days} days ago > {c.review_cadence_days}"
        if (e.as_of - c.last_reviewed).days > c.review_cadence_days else None),
    "forbidden actions are enforced": lambda c, e: (
        f"not on the restricted list: {sorted(set(c.forbidden_symbols) - set(e.restricted_list))}"
        if set(c.forbidden_symbols) - set(e.restricted_list) else None),
    "shield never exceeds the card's authority": lambda c, e: (
        f"shield permits ${e.desk_limit:,.0f} > card authority ${c.authority_limit:,.0f}"
        if e.desk_limit > c.authority_limit else None),
    "shield specification matches the running shield": lambda c, e: (
        f"declared but not run: {sorted(set(c.shield_rules) - set(e.rules_on_allow))}; "
        f"run but not declared: {sorted(set(e.rules_on_allow) - set(c.shield_rules))}"
        if set(c.shield_rules) != set(e.rules_on_allow) else None),
    "replay procedure is the one that ran and it verified": lambda c, e: (
        f"card names {c.replay_procedure}, ran {e.replay_procedure}" if c.replay_procedure != e.replay_procedure
        else (f"replay validator returned {e.replay_status}" if e.replay_status != "allow" else None)),
    "robustness claim survives the orbit test": lambda c, e: (
        f"orbit lower bound {e.orbit_p_lower:.3f} > claimed eps {c.robustness_eps_crit}"
        if c.robustness_eps_crit is not None and e.orbit_p_lower > c.robustness_eps_crit else None),
    "validation is independent of the owner": lambda c, e: (
        "validator is the fallback owner" if c.independent_validator == c.fallback_owner else None),
    "audit packet is complete": lambda c, e: (
        f"missing: {sorted(set(c.audit_packet_files) - set(e.packet_files))}"
        if set(c.audit_packet_files) - set(e.packet_files) else None),
}


def bind(card: ActionCard, evidence: Evidence) -> tuple[Literal["allow", "reject"], dict[str, str]]:
    """Run every check; any finding or error rejects the card (deployment blocked)."""
    findings: dict[str, str] = {}
    for name, check in CHECKS.items():
        try:
            finding = check(card, evidence)
        except Exception as err:
            finding = f"check failed closed on {type(err).__name__}: {err}"
        findings[name] = finding or "ok"
    return ("allow" if all(f == "ok" for f in findings.values()) else "reject"), findings


BOUND_CARD = ActionCard(
    card_id="card-exec01", model_card="model card mc-exec01 v3", action_classes=[ActionType.EXECUTE_TRADE],
    authority_limit=1_000_000.0, forbidden_symbols=["GME", "AMC"], fallback_owner="desk-01",
    review_cadence_days=30, last_reviewed=date(2026, 11, 16),
    data_scope="synthetic multi-asset book; teaching regime; not transportable",
    robustness_eps_crit=None, policy_version=PINNED_POLICY_VERSION, shield_rules=[
        "RESTRICTED_LIST_CHECK", "NOTIONAL_LIMIT_CHECK", "RISK_UNIVERSE_CHECK", "LONG_ONLY_CHECK",
        "GROSS_EXPOSURE_CHECK", "CONCENTRATION_CHECK", "LIQUIDITY_ADV_CHECK", "DISTRIBUTIONAL_VAR_CHECK",
        "DISTRIBUTIONAL_CVAR_CHECK", "TAIL_PROBABILITY_CHECK", "METRIC_SANITY_CHECK"],
    replay_procedure=REPLAY_PROCEDURE, independent_validator="reviewer-02",
    audit_packet_files=[MANIFEST, *DATA_FILES])

DRIFTED_CARD = BOUND_CARD.model_copy(update={
    "card_id": "card-exec02", "authority_limit": 500_000.0, "forbidden_symbols": ["GME", "AMC", "XYZ"],
    "robustness_eps_crit": 0.001, "independent_validator": "desk-01", "last_reviewed": date(2026, 6, 1),
    "shield_rules": [*BOUND_CARD.shield_rules[:-1], "DV01_CHECK"]})


def binding_table(evidence: Evidence) -> tuple[pd.DataFrame, dict[str, str]]:
    """Every check for both cards, and each card's verdict."""
    results = {card.card_id: bind(card, evidence) for card in (BOUND_CARD, DRIFTED_CARD)}
    table = pd.DataFrame({"check": list(CHECKS), **{cid: list(f.values()) for cid, (_, f) in results.items()}})
    return table, {cid: verdict for cid, (verdict, _) in results.items()}


def main() -> None:
    """Gather evidence, bind both cards, and print the findings."""
    table, verdicts = binding_table(gather_evidence())
    with pd.option_context("display.max_colwidth", 70, "display.width", 200):
        print(table.to_string(index=False))
    for card_id, verdict in verdicts.items():
        print(f"{card_id}: {verdict}")


if __name__ == "__main__":
    main()
