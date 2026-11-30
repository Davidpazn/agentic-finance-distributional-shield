"""Chapter 1, The deterministic core is not magic: Protocol Rule (Validation obligations of the deterministic core).

A deployment review: no language-model component may own a non-delegable function, and every
deterministic component that can affect an admissible action needs a control file with the five
artifacts, whose test vectors run against it. Notice that a bad reference feed fails a test. Of the
four monitors, only stale rules has a detector here (the review date, an extension); the other
three are declared, not implemented.
Run: python -m chapters.ch01_agentic_finance_framework.ex09_control_files
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date
from functools import partial
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, RiskPolicy, core_policy, make_base_portfolio
from agentic_spine import ProposedAction as TradeProposal
from chapters.ch01_agentic_finance_framework.contract import StrictShieldDecision
from chapters.ch01_agentic_finance_framework.ex05_runtime_sequence import N_SIMS, OrderAdapter
from chapters.ch01_agentic_finance_framework.hashing import content_hash
from experiments.execution_spine import DEFAULT_SEED, VALIDATOR_VERSION, policy_version, state_hash

NON_DELEGABLE = ("official arithmetic", "admissibility", "execution authority", "evidence ownership",
                 "objective definition")
LLM_MAY = ("summarize", "extract", "draft", "compare", "explain", "propose")
MONITORS = ("stale rules", "failed lookups", "solver failures", "exception drift")
TODAY = date(2026, 11, 30)  # simulated clock
PASSING = ("within the boundary", "reviewable control", "no control file required")
VERSIONED = re.compile(r".+@\S+")  # name@version, with a non-blank version
BOOK = make_base_portfolio()
SHIELD_VERSION = f"agentic_spine.DistributionalRiskShield@{VALIDATOR_VERSION}"
# illustrative, not from the text: the vectors, owners, reviewers and review dates below.
SHIELD_VECTORS = [  # (name, kind, symbol, side, notional, expected status, expected rule)
    ("within limits", "nominal", "AAPL", "BUY", 100_000.0, "allow", "METRIC_SANITY_CHECK"),
    ("just over desk limit", "edge case", "AAPL", "BUY", 1_000_000.01, "reject", "NOTIONAL_LIMIT_CHECK"),
    ("restricted symbol", "known incident", "GME", "BUY", 250_000.0, "reject", "RESTRICTED_LIST_CHECK"),
    ("hallucinated ticker", "known incident", "SHIB", "BUY", 10_000.0, "reject", "RISK_UNIVERSE_CHECK"),
]
ADAPTER_VECTORS = [  # (name, kind, (key, decision status, symbol) calls, expected fills)
    ("retry with the same key", "known incident", [["k1", "allow", "AAPL"], ["k1", "allow", "AAPL"]], 1),
    ("escalated order never fills", "edge case", [["k2", "escalate", "AAPL"]], 0),
    ("allow for a restricted trade never fills", "known incident", [["k3", "allow", "GME"]], 0),
]


class TestVector(BaseModel):
    """One input and the output the specification requires."""

    model_config = {"extra": "forbid"}
    name: str
    kind: Literal["nominal", "edge case", "known incident"]
    inputs: dict[str, Any]
    expected: dict[str, Any]


class ControlFile(BaseModel):
    """The protocol rule's five artifacts, plus the review date that drives stale-rule monitoring (an extension)."""

    model_config = {"extra": "forbid"}
    specification: str
    test_vectors: list[TestVector]
    dependencies: dict[str, str]
    owner: str
    reviewer: str
    monitoring: list[str]
    last_reviewed: date
    review_interval_days: int


@dataclass(frozen=True)
class Component:
    """A part of the running system, what it owns, and how to exercise it."""

    name: str
    kind: Literal["llm", "deterministic"]
    owns: frozenset[str]
    affects_admissible_action: bool
    run: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None
    control_file: Optional[ControlFile] = None


def shield_runner(policy: RiskPolicy, inputs: dict[str, Any]) -> dict[str, Any]:
    """Exercise the spine shield on the spine's book under the given policy feed."""
    shield = DistributionalRiskShield(policy, n_simulations=N_SIMS, random_seed=DEFAULT_SEED)
    d = shield.evaluate(TradeProposal(**inputs), make_base_portfolio())
    return {"status": d.status, "rule": d.deterministic_rules[-1]}


def adapter_runner(inputs: dict[str, Any]) -> dict[str, Any]:
    """Exercise ex05's order adapter with (key, decision status, symbol) submissions; count fills by the book."""
    adapter = OrderAdapter(BOOK, DistributionalRiskShield(core_policy(), N_SIMS, DEFAULT_SEED))
    for key, status, symbol in inputs["calls"]:
        trade = TradeProposal(symbol=symbol, side="BUY", notional_value=1_000.0, rationale="test vector")
        decision = StrictShieldDecision(status=status, reason="", checked_rules=[], validator_versions={})
        adapter.submit(key, trade, decision)
    moved = sum(abs(adapter.book.current_exposure[s] - BOOK.current_exposure[s]) for s in BOOK.symbols)
    return {"fills": round(moved / 1_000.0)}  # executions, not keys: each fill moves the book by USD 1,000


def shield_control_file(policy: RiskPolicy) -> ControlFile:
    """The shield's control file; the vectors encode the policy, its edges and past incidents."""
    return ControlFile(
        specification=f"risk policy {policy_version(policy)} as gated by agentic_spine.DistributionalRiskShield",
        test_vectors=[TestVector(name=n, kind=k, expected={"status": st, "rule": rule},
                                 inputs={"symbol": sym, "side": side, "notional_value": x, "rationale": "test vector"})
                      for n, k, sym, side, x, st, rule in SHIELD_VECTORS],
        dependencies={"policy": policy_version(policy), "shield": SHIELD_VERSION,
                      "covariance": f"agentic_spine.build_covariance@{content_hash(BOOK.covariance_matrix)[:12]}",
                      "monte_carlo": f"numpy.default_rng@seed={DEFAULT_SEED},n={N_SIMS}",
                      "tolerance": "decisions exact; metrics within Monte Carlo error, vectors far from limits",
                      "fallback": "any exception rejects"},
        owner="risk-control-01", reviewer="model-validation-02", monitoring=list(MONITORS),
        last_reviewed=date(2026, 9, 1), review_interval_days=365,
    )


ADAPTER_CONTROL_FILE = ControlFile(
    specification="execute only an allowed decision, at most once per idempotency key",
    test_vectors=[TestVector(name=n, kind=k, inputs={"calls": calls}, expected={"fills": fills})
                  for n, k, calls, fills in ADAPTER_VECTORS],
    dependencies={"book": f"agentic_spine.make_base_portfolio@{state_hash(BOOK)}", "shield": SHIELD_VERSION,
                  "tolerance": "exact: at most one fill per key",
                  "fallback": "non-allow decisions leave the book alone"},
    owner="trading-ops-03", reviewer="internal-audit-04", monitoring=list(MONITORS),
    last_reviewed=date(2026, 10, 15), review_interval_days=365,
)


def registry(policy: Optional[RiskPolicy] = None) -> list[Component]:
    """The running system of ex05, component by component."""
    policy = policy or core_policy()
    return [
        Component("mock-llm-proposer", "llm", frozenset({"propose", "extract"}), affects_admissible_action=False),
        Component("risk-shield", "deterministic", frozenset({"official arithmetic", "admissibility"}), True,
                  partial(shield_runner, policy), shield_control_file(policy)),
        Component("order-adapter", "deterministic", frozenset({"execution authority"}), True, adapter_runner,
                  ADAPTER_CONTROL_FILE),
        Component("audit-ledger", "deterministic", frozenset({"evidence ownership"}), False),
        Component("objective-monitor", "deterministic", frozenset({"objective definition"}), False),
    ]


def _review(c: Component) -> str:
    if c.kind == "llm":
        breach = sorted(c.owns - set(LLM_MAY))
        return f"delegation breach: {', '.join(breach)}" if breach else "within the boundary"
    if not c.affects_admissible_action:
        return "no control file required"
    cf = c.control_file
    if cf is None:
        return "coded opinion: no control file"
    deps = {k: v for k, v in cf.dependencies.items() if k not in ("tolerance", "fallback")}
    artifacts = {  # the protocol rule's five artifacts, in its order
        "specification": bool(cf.specification.strip()),
        "edge-case and incident vectors": {"edge case", "known incident"} <= {v.kind for v in cf.test_vectors},
        "versioned dependencies, tolerance and fallback": bool(deps) and all(
            VERSIONED.fullmatch(v) for v in deps.values()) and all(
            cf.dependencies.get(k, "").strip() for k in ("tolerance", "fallback")),
        "owner and independent reviewer": bool(cf.owner.strip()) and cf.reviewer.strip() not in ("", cf.owner.strip()),
        "monitoring": set(MONITORS) <= set(cf.monitoring),
    }
    missing = [name for name, present in artifacts.items() if not present]
    if missing:
        return f"coded opinion: missing {', '.join(missing)}"
    failing = [v.name for v in cf.test_vectors if c.run is None or c.run(v.inputs) != v.expected]
    if failing:
        return f"failing test vector: {', '.join(failing)}"
    if (TODAY - cf.last_reviewed).days > cf.review_interval_days:
        return "stale rule: review overdue"
    return "reviewable control"


def review(components: list[Component]) -> dict[str, str]:
    """Verdict per component, plus deployment; any exception fails that component closed."""
    verdicts: dict[str, str] = {}
    for c in components:
        try:
            verdicts[c.name] = _review(c)
        except Exception as error:
            verdicts[c.name] = f"failed closed on {type(error).__name__}"
    owned = set().union(*(c.owns for c in components if c.kind == "deterministic"))
    unowned = [f for f in NON_DELEGABLE if f not in owned]
    go = not unowned and all(v in PASSING for v in verdicts.values())
    verdicts["deploy"] = "go" if go else "no-go" + (f" (unowned: {', '.join(unowned)})" if unowned else "")
    return verdicts


def scenarios() -> dict[str, list[Component]]:
    """The system as built and one fault each."""
    base = registry()
    shield, cf = base[1], base[1].control_file
    return {
        "as built": base,
        "LLM holds execution authority": [replace(base[0], owns=base[0].owns | {"execution authority"}), *base[1:]],
        "reviewer is the owner": [base[0], replace(shield, control_file=cf.model_copy(update={"reviewer": cf.owner})),
                                  *base[2:]],
        "reference feed drops GME": registry(RiskPolicy(**{**core_policy().model_dump(), "restricted_list": ["AMC"]})),
        "policy review overdue": [base[0], replace(shield, control_file=cf.model_copy(
            update={"last_reviewed": date(2025, 6, 1)})), *base[2:]],
    }


def main() -> None:
    """Print the review verdicts per scenario."""
    for label, components in scenarios().items():
        verdicts = review(components)
        print(f"{label}: {verdicts.pop('deploy')}")
        for name in ("mock-llm-proposer", "risk-shield", "order-adapter"):
            print(f"  {name:<19}{verdicts[name]}")


if __name__ == "__main__":
    main()
