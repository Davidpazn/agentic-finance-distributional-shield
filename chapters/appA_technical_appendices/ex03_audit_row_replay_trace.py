"""Appendix A, Self-Contained Empirical Spine for the Distributional-Shield Companion: minimal audit row and toy replay trace.

The seven-step trace runs on Chapter 1's NVDA book: the USD 75M buy is rejected on concentration,
rewritten to a smaller staged order the shield allows, escalated by a stated mandate rule (every
counteroffer needs a named human approver), persisted, and replayed. The negotiator and the mandate
gate are an extension: the book's shield rewrites and escalates itself, the companion's shield only
says allow, escalate or reject.
Run: python -m chapters.appA_technical_appendices.ex03_audit_row_replay_trace
"""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, RiskPolicy
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, VALIDATOR_VERSION, policy_version, state_hash
from chapters.appA_technical_appendices.audit_contracts import (
    AuditPacket, AuditRow, MandateRules, ProposalEnvelope, TraceStep, content_hash, row_digest)
from chapters.appA_technical_appendices.negotiation import (
    NegotiationOffer, post_action_metrics, resized, staged_counteroffer)
from chapters.appA_technical_appendices.nvda_scenario import (
    COUNTEROFFER_NOTIONAL, NVDA_WEIGHT_AFTER_TEXT, ORDER_NOTIONAL, ORDER_RATIONALE, nvda_scenario, post_action_weight)

VAR95_POST_TEXT, CVAR95_POST_TEXT = 0.034, 0.059  # Chapter 1's printed post-action figures, fractions of NAV
GATE_VERSION = "appA-mandate-gate/v2"
MANDATE_RULES = MandateRules()  # illustrative policy data
CLOCK_START = datetime(2026, 1, 31, 14, 30, tzinfo=timezone.utc)
CLOCK_TICK = timedelta(milliseconds=250)  # illustrative, not from the text
PERMISSIONS: dict[str, frozenset] = {"proposer": frozenset({"propose"}), "execution": frozenset({"propose", "execute"})}
# Each step's trace object and the agent_role recorded when that step issues a verdict.
STEPS: dict[int, tuple[str, str]] = {
    1: ("Raw proposal", "compliance"), 2: ("Schema validator", "compliance"), 3: ("Permission check", "compliance"),
    4: ("Distributional shield", "risk"), 5: ("Negotiator", "execution"), 6: ("Shield re-check", "compliance"),
    7: ("Audit packet", "compliance")}


class _Stop(Exception):
    """A failed check: the step number and the exception that failed it closed."""

    def __init__(self, step: int, error: Exception):
        super().__init__(f"{type(error).__name__}: {(str(error).splitlines() or [''])[0]}")
        self.step = step


def _usd(value: Any) -> str:
    return f"USD {value / 1e6:.2f}M" if isinstance(value, (int, float)) else repr(value)


def raw_nvda_proposal(notional: float = ORDER_NOTIONAL) -> str:
    """Step 1's input: the raw JSON a proposer emits (synthetic, no LLM call)."""
    return json.dumps({"idempotency_key": "idem-nvda-0001", "evidence_refs": ["note-17", "calendar-q1"],
                       "proposal": {"symbol": "NVDA", "side": "BUY", "notional_value": notional,
                                    "rationale": ORDER_RATIONALE}})


def mandate_gate(shield_status: str, is_counteroffer: bool, rules: MandateRules = MANDATE_RULES) -> str:
    """After the shield: under the stated rule, every counteroffer the shield allows needs a named approver."""
    needs_approver = is_counteroffer and rules.counteroffer_needs_named_approver
    return "escalate" if shield_status == "allow" and needs_approver else shield_status


def run_trace(raw: str, book: PortfolioState, policy: RiskPolicy, store_dir: Path, caller_role: str = "proposer",
              n_simulations: int = DEFAULT_N_SIMS, seed: int = DEFAULT_SEED, rules: MandateRules = MANDATE_RULES,
              recheck_shield: Optional[DistributionalRiskShield] = None) -> tuple[list[TraceStep], AuditPacket]:
    """Run the seven steps, persist the packet as JSON in store_dir, and return the trace and the packet."""
    shield = DistributionalRiskShield(policy, n_simulations=n_simulations, random_seed=seed)
    recheck_shield = recheck_shield or shield  # the same shield by default; injectable so a test can disagree
    recheck_status: Optional[str] = None
    pre_state = content_hash({"portfolio": state_hash(book), "policy": policy_version(policy)})
    case_id = "case-" + content_hash(raw)[:12]
    steps: list[TraceStep] = []
    rows: list[AuditRow] = []
    base_rules: list[str] = []
    proposal: Optional[ProposedAction] = None
    offer: Optional[NegotiationOffer] = None

    def log(step: int, status: str, evidence: str) -> None:
        steps.append(TraceStep(step=step, object=STEPS[step][0], status=status, evidence=evidence))

    def var_text() -> str:
        var_95 = rows[-1].VaR95
        return "VaR95 unavailable" if var_95 is None else f"VaR95 {var_95 / book.current_value:.2%} of NAV"

    def record(step: int, action: Optional[ProposedAction], rules: list[str], verdict: str) -> None:
        metrics: dict[str, float] = {}
        if step >= 4 and action:
            try:
                metrics = post_action_metrics(shield, action, book)
            except Exception as error:  # fail closed: the row says why the metrics are missing
                rules = rules + [f"METRICS_UNAVAILABLE: {type(error).__name__}"]
        fields = {"action_type": action.action_type, "symbol": action.symbol, "side": action.side,
                  "notional": action.notional_value} if action else {}
        rows.append(AuditRow(  # post_state_hash = pre_state_hash: nothing commits before an approver signs
            timestamp=(CLOCK_START + len(steps) * CLOCK_TICK).isoformat(), case_id=case_id, agent_role=STEPS[step][1],
            pre_state_hash=pre_state, rules_fired=base_rules + rules, verdict=verdict, post_state_hash=pre_state,
            **fields, **metrics))

    nav = book.current_value
    try:
        try:
            payload = json.loads(raw)
            body = payload["proposal"]
            log(1, "Parsed", f"{body.get('side')} {body.get('symbol')}, {_usd(body.get('notional_value'))}, "
                             f"rationale, {len(payload.get('evidence_refs', []))} evidence references")
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise _Stop(1, error) from error
        try:
            envelope = ProposalEnvelope.model_validate(payload)
        except ValidationError as error:
            raise _Stop(2, error) from error
        proposal, base_rules = envelope.proposal, ["SCHEMA_VALID", "IDEMPOTENCY_KEY_PRESENT"]
        log(2, "Pass", f"required fields present; idempotency key {envelope.idempotency_key}")
        grants = PERMISSIONS.get(caller_role, frozenset())
        if "propose" not in grants:
            raise _Stop(3, PermissionError(f"role {caller_role!r} has no propose grant"))
        base_rules = base_rules + ["PERMISSION_PROPOSE"]
        log(3, "Pass", f"role {caller_role} may propose" + ("" if "execute" in grants else " but not execute"))

        decision = shield.evaluate(proposal, book)
        record(4, proposal, decision.deterministic_rules, decision.status)
        log(4, decision.status.capitalize(), f"{decision.reason} {var_text()} (budget {policy.max_var_95 / nav:.1%})")
        if decision.status == "reject":
            try:
                offer = staged_counteroffer(shield, proposal, book)
            except ValueError as error:  # an enlarged or redirected rewrite fails closed
                raise _Stop(5, error) from error
            if offer is None:
                raise _Stop(5, ValueError("no admissible size"))
            rewritten = resized(proposal, offer.proposed_notional_value)
            record(5, rewritten, ["LARGEST_ADMISSIBLE_SIZE"], "rewrite")  # staging terms live in the offer
            log(5, "Rewrite", f"USD {rewritten.notional_value / 1e6:.2f}M, staged VWAP, "
                              f"{offer.binding_terms['child_order_count']} child orders, participation <= "
                              f"{offer.binding_terms['max_participation_rate']:.0%}")
            recheck = recheck_shield.evaluate(rewritten, book)  # a rewrite goes back through the shield
            recheck_status = recheck.status
            route = mandate_gate(recheck.status, is_counteroffer=offer is not None, rules=rules)
            mandate = ["COUNTEROFFER_NEEDS_NAMED_APPROVER"] if rules.counteroffer_needs_named_approver else []
            record(6, rewritten, recheck.deterministic_rules + mandate, route)
            log(6, route.capitalize(), f"shield {recheck.status} ({var_text()})"
                + ("; counteroffer needs a named approver" if route != recheck.status else ""))
    except _Stop as stop:
        record(stop.step, proposal, [f"FAILED_CLOSED: {stop}"], "reject")
        log(stop.step, "Reject", str(stop))

    packet = AuditPacket(case_id=case_id, raw_proposal=raw, caller_role=caller_role, rewrite=offer,
                         rule_versions={"policy": policy_version(policy), "validator": VALIDATOR_VERSION,
                                        "gate": GATE_VERSION, "mandate": content_hash(rules.model_dump())[:12]},
                         mandate_rules=rules, n_simulations=n_simulations, seed=seed, rows=rows,
                         shield_recheck=recheck_status)
    path = store_dir / f"{case_id}.json"
    path.write_text(packet.model_dump_json(indent=2))
    log(7, "Persisted", f"{path.name}: {len(rows)} rows, original and rewrite, rule versions, approver: pending")
    return steps, packet


def replay_packet(path: Path, book: PortfolioState, policy: RiskPolicy) -> tuple[int, int]:
    """Re-run a persisted packet with its own mandate rules and the same shield for the re-check.

    Returns (rows reproduced, rows recorded).
    """
    packet = AuditPacket.model_validate_json(path.read_text())
    with tempfile.TemporaryDirectory() as scratch:
        _, fresh = run_trace(packet.raw_proposal, book, policy, Path(scratch), packet.caller_role,
                             packet.n_simulations, packet.seed, packet.mandate_rules)
    if len(fresh.rows) != len(packet.rows):
        return 0, len(packet.rows)
    return sum(row_digest(a) == row_digest(b) for a, b in zip(packet.rows, fresh.rows)), len(packet.rows)


def may_execute(packet: AuditPacket, rules: MandateRules = MANDATE_RULES) -> bool:
    """Fail closed: an allow, or an escalation approved by a registered human who neither proposed nor negotiated."""
    final = packet.rows[-1].verdict
    conflicted = {packet.caller_role} | ({packet.rewrite.agent_name} if packet.rewrite else set())
    approved = packet.approver in rules.human_approvers and packet.approver not in conflicted
    return final == "allow" or (final == "escalate" and approved)


def step4_text_vs_computed(packet: AuditPacket, book: PortfolioState) -> dict[str, tuple[float, float]]:
    """Chapter 1's printed post-action figures beside the companion's (illustrative holdings, normal model)."""
    order = ProposedAction(**json.loads(packet.raw_proposal)["proposal"])
    row, nav = packet.rows[0], book.current_value
    return {"NVDA weight": (NVDA_WEIGHT_AFTER_TEXT, post_action_weight(book, order)),
            "VaR95 / NAV": (VAR95_POST_TEXT, row.VaR95 / nav), "CVaR95 / NAV": (CVAR95_POST_TEXT, row.CVaR95 / nav)}


def main() -> None:
    book, policy = nvda_scenario()
    nav = book.current_value
    with tempfile.TemporaryDirectory() as store:
        steps, packet = run_trace(raw_nvda_proposal(), book, policy, Path(store))
        reproduced, recorded = replay_packet(Path(store) / f"{packet.case_id}.json", book, policy)
    print(f"Toy replay trace, Chapter 1's NVDA book (NAV USD {nav / 1e9:.2f}B), {packet.n_simulations:,} scenarios")
    for s in steps:
        print(f"{s.step}  {s.object:<22}{s.status:<10}{s.evidence}")
    print(f"\nStep 4, post-action  {'text (Ch. 1)':>12}{'computed':>10}   limits: single name "
          f"{policy.max_symbol_weight:.0%}, VaR95 {policy.max_var_95 / nav:.1%} of NAV")
    for metric, (text, computed) in step4_text_vs_computed(packet, book).items():
        print(f"  {metric:<18}{text:>12.2%}{computed:>10.2%}")
    print("  Computed values use the companion's illustrative holdings and normal covariance model.")
    counter = resized(ProposedAction(**json.loads(packet.raw_proposal)["proposal"]), COUNTEROFFER_NOTIONAL)
    shield = DistributionalRiskShield(policy, n_simulations=packet.n_simulations, random_seed=packet.seed)
    print(f"Text's counteroffer (Chapter 1): USD {COUNTEROFFER_NOTIONAL / 1e6:.0f}M staged VWAP -> shield "
          f"{shield.evaluate(counter, book).status}, NVDA weight {post_action_weight(book, counter):.2%}")
    print(f"Verdicts {[r.verdict for r in packet.rows]} | may execute: {may_execute(packet)} | "
          f"replay: {reproduced}/{recorded} rows reproduced")


if __name__ == "__main__":
    main()
