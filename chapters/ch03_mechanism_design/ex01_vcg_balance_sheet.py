"""Chapter 3, Core Implementation Concepts: Theorem (VCG truthfulness, informal).

Three desks report values for two units of scarce balance sheet through a direct
mechanism M = (Messages, g). Under VCG with the Clarke pivot no misreport ever pays and
every desk keeps a non-negative surplus, but the charges do not balance the budget;
under pay-as-bid a desk gains by shading. The allocation then becomes each desk's
notional limit, which the shield enforces (the pay-as-bid contrast and the shield link are extensions).
Run: python -m chapters.ch03_mechanism_design.ex01_vcg_balance_sheet
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations_with_replacement, product
from typing import Any, Callable, NamedTuple

from agentic_spine import (
    DistributionalRiskShield,
    ProposedAction,
    RiskPolicy,
    core_policy,
    make_base_portfolio,
)
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

DESKS = ("desk-01", "desk-02", "desk-03")

# Illustrative, not from the text: capacity, unit size, value grid, true types, proposals.
UNITS = 2
UNIT_NOTIONAL = 250_000.0
VALUE_GRID = (0, 1, 2, 3, 4, 5, 6)
TRUE_TYPES = ((6, 4), (5, 1), (3, 2))  # theta_i: marginal value of unit 1, unit 2
PROPOSALS = (
    dict(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="Add to core tech."),
    dict(symbol="TLT", side="BUY", notional_value=300_000.0, rationale="Add duration."),
    dict(symbol="JPM", side="BUY", notional_value=100_000.0, rationale="Add financials."),
)

Message = tuple[int, ...]  # a reported type theta_hat_i
Profile = tuple[Message, ...]  # one message per desk


class Outcome(NamedTuple):
    """g's output: units allocated to each desk and each desk's transfer (charge)."""

    units: tuple[int, ...]
    transfers: tuple[int, ...]


class Mechanism(NamedTuple):
    """Definition (Mechanism): M = (Messages, g), with g: Messages^n -> Outcomes."""

    name: str
    messages: tuple[Message, ...]
    g: Callable[[Profile], Outcome]


def message_space(grid: tuple[int, ...] = VALUE_GRID, units: int = UNITS) -> tuple[Message, ...]:
    """Messages_i: every non-increasing schedule of marginal values on the grid."""
    return tuple(tuple(sorted(c, reverse=True)) for c in combinations_with_replacement(grid, units))


ALLOCATIONS = tuple(a for a in product(range(UNITS + 1), repeat=len(DESKS)) if sum(a) <= UNITS)
WITHOUT = tuple(tuple(a for a in ALLOCATIONS if a[i] == 0) for i in range(len(DESKS)))


def value(message: Message, k: int) -> int:
    """Quasilinear value of k units under a reported or true schedule."""
    return sum(message[:k])


def welfare(profile: Profile, alloc: tuple[int, ...], skip: int = -1) -> int:
    """Reported welfare of an allocation, optionally excluding desk `skip`."""
    return sum(value(m, k) for j, (m, k) in enumerate(zip(profile, alloc)) if j != skip)


def efficient(profile: Profile, allowed: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
    """Welfare-maximising allocation; `max` keeps the first maximiser, a fixed tie-break."""
    return max(allowed, key=lambda a: welfare(profile, a))


@lru_cache(maxsize=None)
def g_vcg(profile: Profile) -> Outcome:
    """Clarke pivot: each desk pays the welfare its presence costs the other desks."""
    chosen = efficient(profile, ALLOCATIONS)
    transfers = tuple(
        welfare(profile, efficient(profile, WITHOUT[i]), skip=i) - welfare(profile, chosen, skip=i)
        for i in range(len(profile))
    )
    return Outcome(chosen, transfers)


@lru_cache(maxsize=None)
def g_pay_as_bid(profile: Profile) -> Outcome:
    """Same allocation, but each desk pays its own reported value for what it wins."""
    chosen = efficient(profile, ALLOCATIONS)
    return Outcome(chosen, tuple(value(m, k) for m, k in zip(profile, chosen)))


VCG = Mechanism("VCG (Clarke pivot)", message_space(), g_vcg)
PAY_AS_BID = Mechanism("pay-as-bid", message_space(), g_pay_as_bid)


def utility(true_type: Message, outcome: Outcome, i: int) -> int:
    """Quasilinear utility: true value of the units received minus the transfer paid."""
    return value(true_type, outcome.units[i]) - outcome.transfers[i]


def with_report(others: Profile, i: int, report: Message) -> Profile:
    """Insert desk i's message into the other desks' messages."""
    return others[:i] + (report,) + others[i:]


def incentive_check(mech: Mechanism, i: int, true_type: Message) -> tuple[int, int]:
    """(largest gain from any misreport, smallest truthful utility) over every profile of others."""
    max_gain, min_truthful = 0, 10**9
    for others in product(mech.messages, repeat=len(DESKS) - 1):
        truthful = utility(true_type, mech.g(with_report(others, i, true_type)), i)
        best = max(utility(true_type, mech.g(with_report(others, i, m)), i) for m in mech.messages)
        max_gain, min_truthful = max(max_gain, best - truthful), min(min_truthful, truthful)
    return max_gain, min_truthful


def best_response(mech: Mechanism, i: int, profile: Profile) -> tuple[Message, int]:
    """Desk i's most profitable message against the others' truthful messages, and its gain;
    the truthful message when nothing beats it."""
    others = profile[:i] + profile[i + 1:]
    u = {m: utility(profile[i], mech.g(with_report(others, i, m)), i) for m in mech.messages}
    best = max(u.values())
    report = profile[i] if u[profile[i]] == best else next(m for m in mech.messages if u[m] == best)
    return report, best - u[profile[i]]


def desk_policy(units: int) -> RiskPolicy:
    """The allocation becomes the desk's notional limit; model_validate refuses a non-positive one."""
    return RiskPolicy.model_validate({**core_policy().model_dump(), "desk_risk_limit": units * UNIT_NOTIONAL})


def enforce(units: int, raw: dict[str, Any]) -> tuple[str, str]:
    """The mechanism sets the limit, the shield decides; no allocation, or any failure on the way, rejects."""
    if units == 0:
        return "reject", "no balance-sheet allocation"
    try:
        shield = DistributionalRiskShield(desk_policy(units), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
        decision = shield.evaluate(ProposedAction(**raw), make_base_portfolio())
        return decision.status, decision.reason
    except Exception as error:
        return "reject", f"failed closed on {type(error).__name__}"


def summary() -> list[dict[str, Any]]:
    """One row per desk: VCG outcome, incentive checks, pay-as-bid deviation, shield verdict."""
    vcg_out = g_vcg(TRUE_TYPES)
    rows = []
    for i, desk in enumerate(DESKS):
        gain, min_u = incentive_check(VCG, i, TRUE_TYPES[i])
        pab_report, pab_gain = best_response(PAY_AS_BID, i, TRUE_TYPES)
        status, reason = enforce(vcg_out.units[i], PROPOSALS[i])
        rows.append(dict(
            desk=desk, theta=TRUE_TYPES[i], units=vcg_out.units[i], charge=vcg_out.transfers[i],
            surplus=utility(TRUE_TYPES[i], vcg_out, i), vcg_max_gain=gain, vcg_min_surplus=min_u,
            pab_report=pab_report, pab_gain=pab_gain,
            limit=vcg_out.units[i] * UNIT_NOTIONAL, proposal=PROPOSALS[i]["notional_value"],
            status=status, reason=reason,
        ))
    return rows


def main() -> None:
    """Print the allocation, the incentive checks and the shield verdicts."""
    rows = summary()
    n_profiles = len(VCG.messages) ** (len(DESKS) - 1)
    print(f"{len(VCG.messages)} messages per desk, {n_profiles} profiles of the other desks checked\n")
    print(f"{'desk':8} {'theta':7} {'units':>5} {'charge':>6} {'surplus':>7} "
          f"{'VCG max gain':>12} {'pay-as-bid report':>17} {'gain':>4}")
    for r in rows:
        print(f"{r['desk']:8} {str(r['theta']):7} {r['units']:>5} {r['charge']:>6} {r['surplus']:>7} "
              f"{r['vcg_max_gain']:>12} {str(r['pab_report']):>17} {r['pab_gain']:>4}")
    print(f"VCG revenue {sum(r['charge'] for r in rows)}: a surplus, so not budget balanced; "
          f"min truthful surplus {min(r['vcg_min_surplus'] for r in rows)} (ex post IR)\n")
    print(f"{'desk':8} {'limit':>9} {'proposal':>9}  status  reason")
    for r in rows:
        print(f"{r['desk']:8} {r['limit']:>9,.0f} {r['proposal']:>9,.0f}  {r['status']:7} {r['reason']}")


if __name__ == "__main__":
    main()
