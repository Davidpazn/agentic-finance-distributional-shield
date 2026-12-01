"""Chapter 2, The Ontology of Financial Actions: Proposition (Deterministic-substrate dominance) (prop:det-dominance).

The action-space budget table as a router: each request is checked against its action class
(Definition, Financial action taxonomy), and authorization is part of the action space. The router
enforces the "LLM role" and "Approval" columns; approvals count only distinct registered approvers
other than the requester. "Default substrate" is shown, not enforced (the text calls it a default),
and the substrate is the requester's declaration, which production would take from authentication.
Then a pro-rata fill allocator that certifies f* (Assumption, Certifiable deterministic task) against
a mock LLM allocator: zero expected loss and full replay versus positive loss that reads as bias.
Run: python -m chapters.ch02_foundations.ex04_action_ontology
"""
from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .audit_chain import digest

SEED, N_STATES = 20260131, 2_000
RULE_VERSION = "pro-rata-largest-remainder/v1"


# Definition (Financial action taxonomy): every action belongs to exactly one of six classes.
ActionClass = Literal["Market", "Allocation", "Communication", "Control", "Reporting", "Delegation"]

# The chapter's action-space budget table, cell for cell: (default substrate, LLM role, approval).
ACTION_SPACE_BUDGET: dict[str, tuple[str, str, str]] = {
    "Market": ("OMS / FIX", "Parse intent only", "Pre-trade risk"),
    "Allocation": ("Rules engine", "None", "Post-trade audit"),
    "Communication": ("Typed schema", "Boundary only", "Log all"),
    "Control": ("Human + HSM", "None", "Dual control"),
    "Reporting": ("Deterministic query", "Draft narrative", "Sign-off"),
    "Delegation": ("Workflow engine", "None", "Policy check"),
}

# illustrative, not from the text: the capability each "LLM role" cell grants, the approvals
# counted before a request may proceed (dual control = 2, sign-off = 1), the registered approvers,
# and the chance that the mock LLM allocator moves a lot
LLM_CAPABILITIES = {"Parse intent only": {"parse_intent"}, "Boundary only": {"draft_at_boundary"},
                    "Draft narrative": {"draft_narrative"}, "None": set()}
REQUIRED_APPROVALS = {"Dual control": 2, "Sign-off": 1}
APPROVERS = frozenset({"approver-01", "approver-02", "approver-03"})
ERROR_RATE = 0.03


class ActionRequest(BaseModel):
    """A substrate asking to perform a capability within one action class."""

    model_config = {"extra": "forbid"}

    action_class: ActionClass
    substrate: Literal["llm", "deterministic", "human"]
    capability: str
    requester: str
    approver_ids: tuple[str, ...] = ()


def route(raw: dict[str, Any]) -> tuple[str, str]:
    """Route a request through the budget: allow, escalate (request approval) or reject."""
    try:
        request = ActionRequest.model_validate(raw)
        _, llm_role, approval = ACTION_SPACE_BUDGET[request.action_class]
        if request.substrate == "llm" and request.capability not in LLM_CAPABILITIES[llm_role]:
            return "reject", f"LLM role for {request.action_class} is '{llm_role}'"
        needed = REQUIRED_APPROVALS.get(approval, 0)
        valid = set(request.approver_ids) & APPROVERS - {request.requester}
        if len(valid) < needed:
            return "escalate", f"request approval: {approval} needs {needed} distinct approvers, has {len(valid)}"
        return "allow", f"proceeds to: {approval}"
    except Exception as error:  # fail closed: an unclassifiable request is not an action
        return "reject", f"failed closed on {type(error).__name__}"


class AllocationState(BaseModel):
    """s = (state, queue, policy): a block fill, the account queue, and the lot size."""

    model_config = {"extra": "forbid"}

    fill_shares: int = Field(ge=0)
    orders: dict[str, int]
    lot_size: int = Field(gt=0)


def f_star(s: AllocationState) -> dict[str, int]:
    """The institutionally correct rule: pro-rata in whole lots, largest remainder, ties by id."""
    lots, total = s.fill_shares // s.lot_size, sum(s.orders.values())
    base = {a: lots * q // total for a, q in s.orders.items()}
    remainder = {a: lots * q % total for a, q in s.orders.items()}
    for account in sorted(s.orders, key=lambda a: (-remainder[a], a))[: lots - sum(base.values())]:
        base[account] += 1
    return {a: n * s.lot_size for a, n in sorted(base.items())}


def certify(s: AllocationState) -> dict[str, Any]:
    """D(s) with an audit certificate from which D(s) = f*(s) can be replayed."""
    body = {"rule_version": RULE_VERSION, "state": s.model_dump(), "allocation": f_star(s)}
    return {**body, "certificate_id": digest(body)}


def replay(certificate: dict[str, Any]) -> bool:
    """Independent replay: recompute f* from the recorded state and recheck the certificate id."""
    body = {k: v for k, v in certificate.items() if k != "certificate_id"}
    state = AllocationState.model_validate(certificate["state"])
    return f_star(state) == certificate["allocation"] and digest(body) == certificate["certificate_id"]


class MockLLMAllocator:
    """Mock LLM substrate M: allocates pro-rata 'by judgment', occasionally moving one lot."""

    def __init__(self, seed: int = SEED) -> None:
        self._rng = np.random.default_rng(seed)

    def allocate(self, s: AllocationState) -> dict[str, int]:
        """A stochastic model-induced action M(s)."""
        allocation = f_star(s)
        holders = [a for a, q in allocation.items() if q > 0]
        if holders and self._rng.random() < ERROR_RATE:
            giver = str(self._rng.choice(holders))
            taker = str(self._rng.choice([a for a in allocation if a != giver]))
            allocation[giver] -= s.lot_size
            allocation[taker] += s.lot_size
        return allocation


def loss(a: dict[str, int], b: dict[str, int]) -> int:
    """l(a, b): shares misallocated; l(a, a) = 0."""
    return sum(abs(a[k] - b[k]) for k in a)


def sample_states(n: int = N_STATES, seed: int = SEED) -> list[AllocationState]:
    """S ~ P: synthetic block fills over 3 to 6 accounts with opaque ids."""
    rng, states = np.random.default_rng(seed), []
    for _ in range(n):
        orders = {f"acct-{i:02d}": int(rng.integers(1, 51)) * 100 for i in range(1, int(rng.integers(3, 7)) + 1)}
        states.append(AllocationState(fill_shares=int(rng.integers(1, sum(orders.values()) // 100 + 1)) * 100,
                                      orders=orders, lot_size=100))
    return states


def dominance(states: list[AllocationState], seed: int = SEED) -> pd.DataFrame:
    """Expected loss, error probability and replay rate for D (rules engine) and M (mock LLM)."""
    truth, certificates = [f_star(s) for s in states], [certify(s) for s in states]
    model, replayed = MockLLMAllocator(seed), MockLLMAllocator(seed + 1)
    recorded = [model.allocate(s) for s in states]
    rows = []
    for name, outputs, replays in (
        ("rules engine D", [c["allocation"] for c in certificates], [replay(c) for c in certificates]),
        ("mock LLM M", recorded, [replayed.allocate(s) == r for s, r in zip(states, recorded)]),
    ):
        losses = np.array([loss(o, t) for o, t in zip(outputs, truth)])
        errors = losses > 0  # l(a, a) = 0, so positive loss is exactly the error event E
        rows.append({"substrate": name, "P(action != f*)": errors.mean(),
                     "E[l | error]": losses[errors].mean() if errors.any() else float("nan"),
                     "E l": losses.mean(), "replay rate": float(np.mean(replays))})
    return pd.DataFrame(rows)


def audit_view(states: list[AllocationState], seed: int = SEED) -> dict[str, int]:
    """Net shares each account received from M beyond f*: pure noise that reads as favouritism."""
    model, net = MockLLMAllocator(seed), {}
    for s in states:
        for account, shares in model.allocate(s).items():
            net[account] = net.get(account, 0) + shares - f_star(s)[account]
    return dict(sorted(net.items()))


REQUESTS = [
    {"action_class": "Market", "substrate": "llm", "capability": "parse_intent", "requester": "agent-07"},
    {"action_class": "Market", "substrate": "llm", "capability": "send_order", "requester": "agent-07"},
    {"action_class": "Allocation", "substrate": "llm", "capability": "allocate_fill", "requester": "agent-07"},
    {"action_class": "Control", "substrate": "llm", "capability": "raise_own_limit", "requester": "agent-07"},
    {"action_class": "Control", "substrate": "human", "capability": "raise_limit", "requester": "desk-01",
     "approver_ids": ("approver-01",)},
    {"action_class": "Control", "substrate": "human", "capability": "raise_limit", "requester": "approver-02",
     "approver_ids": ("approver-02", "approver-01")},
    {"action_class": "Control", "substrate": "human", "capability": "raise_limit", "requester": "desk-01",
     "approver_ids": ("approver-01", "approver-02")},
    {"action_class": "Reporting", "substrate": "llm", "capability": "draft_narrative", "requester": "agent-07",
     "approver_ids": ("approver-03",)},
    {"action_class": "Settlement", "substrate": "llm", "capability": "settle", "requester": "agent-07"},
]


def main() -> None:
    print("Action-space budget (the chapter's table)")
    print(pd.DataFrame([(c, *row) for c, row in ACTION_SPACE_BUDGET.items()],
                       columns=["Class", "Default substrate", "LLM role", "Approval"]).to_string(index=False))
    print("\nRequests routed through the budget")
    for raw in REQUESTS:
        label = (f"{raw['requester']}: {raw['substrate']} {raw['capability']} ({raw['action_class']}) "
                 f"approvers={','.join(raw.get('approver_ids', ())) or '-'}")
        print("  {:<76} {:<9} {}".format(label, *route(raw)))
    states = sample_states()
    table = dominance(states)
    print(f"\nDeterministic-substrate dominance over {len(states):,} allocation states")
    print(table.to_string(index=False, float_format="{:.4f}".format))
    m = table.set_index("substrate").loc["mock LLM M"]
    print(f"text: E l(D, f*) = 0 and E l(M, f*) > 0; computed: {table['E l'].iloc[0]:.4f} and {m['E l']:.4f}"
          f" = P(error) x E[l | error] = {m['P(action != f*)'] * m['E[l | error]']:.4f}")
    print(f"Audit view of the mock LLM, net shares vs f*: {audit_view(states)}")


if __name__ == "__main__":
    main()
