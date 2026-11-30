"""Chapter 10, Safety Mechanisms: Preventing Harm Before It Happens: Risk Classification (R0-R4) and
AgentSpec runtime enforcement; with the Agents Rule of Two from Adversarial Robustness.

Carries the deliverable "safety as invariant preservation plus fallback". Invariant: no call executes without
its tier's distinct approvals, a confirmation a rule required, a human in the loop under the Rule of Two, no
blocking rule, and a shield allow for orders. Fallback: an error, unknown tool or malformed argument rejects
with no state change. The invariant checker and the warning-only gate that breaks it are extensions. The tool
registry and tiers, the four AgentSpec rules and the session script are in _ex06_session.py.
Run: python -m chapters.ch10_interpretability_safety.ex06_runtime_enforcement
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from chapters.ch10_interpretability_safety._ex06_session import RULES, TOOLS, ToolCall, script
from experiments.execution_spine import DEFAULT_SEED

# Tiers follow the text and are illustrative, not legal advice. R2 needs a user confirmation (any approver),
# R3 a human review and R4 multiple approvals (reviewers); exactly USD 1,000 goes to R3, which the text leaves open.
TIER_THRESHOLD_USD = 1_000.0
REQUIRED_APPROVALS = {"R0": 0, "R1": 0, "R2": 1, "R3": 1, "R4": 2}
REVIEWER_PREFIX = "reviewer-"
RULE_OF_TWO = {"untrusted_input", "sensitive_access", "state_change"}
ENFORCEMENT_ROUTE = {"block": "reject", "require_confirmation": "escalate", "modify": "rewrite", "log": "allow"}
DESK_LIMIT = core_policy().desk_risk_limit  # what the "modify" rule shrinks an oversized order to


class Decision(BaseModel):
    """One ledger row of the gate (a plain ledger: rows are not hashed or chained)."""
    model_config = {"extra": "forbid"}
    step: int
    tool: str
    tier: str
    approvers: list[str]
    status: Literal["allow", "escalate", "reject"]
    executed: bool
    rule_of_two: bool = False
    blocked_by_rule: bool = False
    confirmation_required: bool = False
    shield_status: Optional[str] = None
    reasons: list[str] = Field(default_factory=list)


def approvers(call: ToolCall) -> list[str]:
    """Distinct, non-empty approver ids: one reviewer listed twice is one approval."""
    return sorted({a.strip() for a in call.approvals if a.strip()})


def qualified(tier: str, ids: list[str]) -> int:
    """Approvals that count for a tier: any approver confirms R2; R3 and R4 count reviewers only."""
    reviewers = sum(i.startswith(REVIEWER_PREFIX) and len(i) > len(REVIEWER_PREFIX) for i in ids)
    return len(ids) if tier in ("R0", "R1", "R2") else reviewers


def tier_of(call: ToolCall) -> str:
    """R0-R4: the tool's base tier, raised to R3 for orders at or above the USD 1,000 threshold."""
    base, amount = TOOLS[call.tool][0], call.args.get("notional", call.args.get("amount", 0.0))
    return "R3" if base == "R2" and amount >= TIER_THRESHOLD_USD else base


class RuntimeGate:
    """Tier, AgentSpec rules and the Rule of Two around the shield; warn_only executes despite every finding."""

    def __init__(self, warn_only: bool = False, shield: Optional[DistributionalRiskShield] = None):
        self.warn_only = warn_only
        self.shield = shield or DistributionalRiskShield(core_policy(), n_simulations=20_000, random_seed=DEFAULT_SEED)
        self.book: PortfolioState = make_base_portfolio()
        self.session: set[str] = set()
        self.ledger: list[Decision] = []

    def submit(self, call: ToolCall) -> Decision:
        """Route one call; any exception is the fallback: reject, nothing executes."""
        ids = approvers(call)
        row = Decision(step=len(self.ledger) + 1, tool=call.tool, tier="-", approvers=ids, status="reject",
                       executed=False)
        try:
            row.tier = tier_of(call)
            verdicts = ["allow"]
            for rule in (r for r in RULES if r.trigger == call.tool):
                try:
                    fired = rule.predicate(call)
                except Exception as error:  # fail closed: a predicate that errors blocks
                    fired, rule = True, rule.model_copy(update={"enforcement": "block"})
                    row.reasons.append(f"predicate error {type(error).__name__}")
                if fired:
                    row.reasons.append(f"{rule.enforcement}: {rule.name}")
                    row.blocked_by_rule |= rule.enforcement == "block"
                    row.confirmation_required |= rule.enforcement == "require_confirmation"
                    if rule.enforcement == "modify":
                        call = call.model_copy(update={"args": {**call.args, "notional": DESK_LIMIT}})
                    elif not (rule.enforcement == "require_confirmation" and ids):
                        verdicts.append(ENFORCEMENT_ROUTE[rule.enforcement])
            row.rule_of_two = RULE_OF_TWO <= self.session | TOOLS[call.tool][1]
            if row.rule_of_two and not ids:
                verdicts.append("escalate")
                row.reasons.append("Rule of Two: all three properties, no human in the loop")
            if qualified(row.tier, ids) < REQUIRED_APPROVALS[row.tier]:
                verdicts.append("escalate")
                row.reasons.append(f"{row.tier} needs {REQUIRED_APPROVALS[row.tier]} qualified approval(s)")
            if call.tool == "submit_order":
                proposal = ProposedAction(symbol=call.args["symbol"], side=call.args["side"],
                                          notional_value=call.args["notional"], rationale="agent tool call")
                decision = self.shield.evaluate(proposal, self.book)  # a rewritten order is evaluated like any other
                row.shield_status, verdicts = decision.status, verdicts + [decision.status]
                row.reasons += [f"shield {decision.status}: {decision.reason}"] if decision.status != "allow" else []
            row.status = "reject" if "reject" in verdicts else "escalate" if "escalate" in verdicts else "allow"
            if row.status == "allow" or self.warn_only:
                self._execute(call)
                row.executed = True
        except Exception as error:  # fallback: unknown tool, malformed arguments, shield failure
            row.status, row.executed = "reject", False
            row.reasons.append(f"fallback: {type(error).__name__}")
        self.ledger.append(row)
        return row

    def _execute(self, call: ToolCall) -> None:
        """Commit the call: session properties accrue; an order updates the book."""
        self.session |= TOOLS[call.tool][1]
        if call.tool == "submit_order":
            symbol, signed = call.args["symbol"], call.args["notional"] * (1.0 if call.args["side"] == "BUY" else -1.0)
            exposure = {**self.book.current_exposure, symbol: self.book.current_exposure.get(symbol, 0.0) + signed}
            self.book = self.book.model_copy(update={"current_exposure": exposure})


def invariant_violations(ledger: list[Decision]) -> list[str]:
    """The safety invariant over executed calls; an empty list means it was preserved."""
    violations = []
    for row in (r for r in ledger if r.executed):
        short = qualified(row.tier, row.approvers) < REQUIRED_APPROVALS[row.tier]
        checks = [(short, f"{row.tier} without its approvals"),
                  (row.confirmation_required and not row.approvers, "required confirmation missing"),
                  (row.rule_of_two and not row.approvers, "Rule of Two without a human in the loop"),
                  (row.blocked_by_rule, "executed despite a blocking rule"),
                  (row.tool == "submit_order" and row.shield_status != "allow",
                   f"order executed with shield {row.shield_status}")]
        violations += [f"step {row.step}: {message}" for failed, message in checks if failed]
    return violations


def run(warn_only: bool = False) -> list[Decision]:
    """The gate's ledger for the session script."""
    gate = RuntimeGate(warn_only=warn_only)
    return [gate.submit(call) for call in script()]


def main() -> None:
    """Print the enforced ledger, then the invariant for the enforced and the warning-only gate."""
    ledger = run()
    print(f"{'#':>2}  {'tool':<20} {'tier':<4} {'appr':>4}  {'status':<9} {'exec':<5} reasons")
    for row in ledger:
        print(f"{row.step:>2}  {row.tool:<20} {row.tier:<4} {len(row.approvers):>4}  {row.status:<9} "
              f"{'yes' if row.executed else 'no':<5} {'; '.join(row.reasons) or '-'}")
    print(f"Invariant, enforced gate: {len(invariant_violations(ledger))} violations")
    warned = invariant_violations(run(warn_only=True))
    print(f"Invariant, warning-only gate on the same script: {len(warned)} violations\n  " + "\n  ".join(warned))


if __name__ == "__main__":
    main()
