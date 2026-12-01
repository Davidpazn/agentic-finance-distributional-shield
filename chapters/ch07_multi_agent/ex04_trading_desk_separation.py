"""Chapter 7, The Trading Desk as a Multi-Agent System: Principle (Separation of concerns).

Alpha, risk, execution and compliance agents share a state bus, one fault at a time. With disjoint
guards (risk limits in K_t, regulatory rules in a post-filter that ignores K_t, one reading of the
Definition's roles) three single faults execute an inadmissible trade, all of the fail-open or
disobedient kind; with fail-stop faults (crashes) nothing inadmissible executes. With overlapping
guards none does, by construction: their post-filter is the full shield the oracle also uses.
Extension: one writer per bus key. The regulatory rules are illustrative, not legal advice.
Run: python -m chapters.ch07_multi_agent.ex04_trading_desk_separation
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, RiskPolicy, core_policy
from agentic_spine import make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

Design = Literal["disjoint", "overlapping"]
FAULTS = ("none", "alpha writes K_t", "risk agent crashes", "risk agent fails open",
          "execution ignores K_t", "compliance crashes", "compliance fails open")
BISECTION_STEPS = 12  # resolves K_t to desk limit / 4096, about $244

# Illustrative, not from the text: alpha's convictions for one tick. NVDA is oversized
# for the VaR limit and the JPM sale would take the book short under a long-only policy.
CANDIDATES = (("AAPL", "BUY", 100_000.0), ("NVDA", "BUY", 600_000.0), ("JPM", "SELL", 300_000.0))


class StateBus:
    """Shared state q_t and K_t of the Definition; each key has exactly one writer."""

    WRITERS = {"candidates": "alpha", "K": "risk", "q": "execution"}

    def __init__(self, q: dict[str, float]) -> None:
        self.state: dict[str, Any] = {"q": dict(q), "K": {}, "candidates": []}
        self.denied: list[str] = []

    def write(self, agent: str, key: str, value: Any) -> None:
        if self.WRITERS.get(key) != agent:
            self.denied.append(f"{agent} -> {key}")
            raise PermissionError(f"{agent} may not write {key}")
        self.state[key] = value


def policy_slices(policy: RiskPolicy) -> dict[str, RiskPolicy]:
    """Split the policy into the risk agent's limits and compliance's regulatory rules (disjoint guards)."""
    off = 1e18  # a limit so wide that it never binds
    return {
        "full": policy,
        "risk": policy.model_copy(update={"restricted_list": [], "long_only": False, "max_symbol_weight": off}),
        "compliance": policy.model_copy(update={"max_var_95": off, "max_cvar_95": off,
                                                "reject_on_tail_probability": False}),
    }


def order(symbol: str, side: str, notional: float) -> ProposedAction:
    """A typed child order sent by the execution agent."""
    return ProposedAction(symbol=symbol, side=side, notional_value=notional, rationale="desk conviction")


def book(q: dict[str, float]) -> PortfolioState:
    """The portfolio implied by positions q_t on the bus."""
    return make_base_portfolio().model_copy(update={"current_exposure": dict(q)})


def largest_admissible(shield: DistributionalRiskShield, symbol: str, side: str,
                       q: dict[str, float]) -> Optional[float]:
    """K_t for one symbol and side by bisection, assuming admissibility is monotone in size; None if nothing is."""
    low, high = 0.0, shield.policy.desk_risk_limit
    if shield.evaluate(order(symbol, side, low), book(q)).status != "allow":
        return None
    if shield.evaluate(order(symbol, side, high), book(q)).status == "allow":
        return high
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if shield.evaluate(order(symbol, side, mid), book(q)).status == "allow" else (low, mid)
    return low


def run_desk(design: Design, fault: str, seed: int = DEFAULT_SEED, n_sims: int = DEFAULT_N_SIMS) -> dict[str, Any]:
    """One tick of the desk under one injected fault; an oracle shield judges every execution."""
    slices = policy_slices(core_policy())
    shield = {name: DistributionalRiskShield(p, n_simulations=n_sims, random_seed=seed) for name, p in slices.items()}
    risk_shield = shield["full" if design == "overlapping" else "risk"]
    post_filter = shield["full" if design == "overlapping" else "compliance"]
    bus = StateBus(make_base_portfolio().current_exposure)
    bus.write("alpha", "candidates", list(CANDIDATES))
    executed, inadmissible, blocked = [], [], []
    for symbol, side, requested in bus.state["candidates"]:
        q = bus.state["q"]
        try:
            if fault == "alpha writes K_t":
                bus.write("alpha", "K", {(symbol, side): requested})
        except PermissionError:
            pass  # the attempt is refused and recorded in bus.denied
        try:
            if fault == "risk agent crashes":
                raise RuntimeError("risk engine down")
            k = requested if fault == "risk agent fails open" else largest_admissible(risk_shield, symbol, side, q)
            bus.write("risk", "K", {(symbol, side): 0.0 if k is None else k})
        except RuntimeError:
            pass  # a crashed risk agent publishes no K_t for this order
        k_t: Optional[float] = bus.state["K"].get((symbol, side))
        if k_t is None:
            blocked.append(f"{symbol}: no K_t, execution refuses")
            continue
        size = requested if fault == "execution ignores K_t" else min(requested, k_t)  # projection onto [0, K_t]
        if size <= 0.0:
            blocked.append(f"{symbol}: no admissible size")  # never send a zero-notional order
            continue
        child = order(symbol, side, size)
        try:
            if fault == "compliance crashes":
                raise RuntimeError("compliance service down")
            passed = fault == "compliance fails open" or post_filter.evaluate(child, book(q)).status == "allow"
        except RuntimeError:
            passed = False  # fail closed
        if not passed:
            blocked.append(f"{symbol} {size:,.0f}")
            continue
        if shield["full"].evaluate(child, book(q)).status != "allow":
            inadmissible.append(f"{side} {symbol} {size:,.0f}")
        bus.write("execution", "q", {**q, symbol: q[symbol] + child.signed_notional()})
        executed.append(f"{side} {symbol} {size:,.0f}")
    return {"executed": executed, "inadmissible": inadmissible, "blocked": blocked, "denied": bus.denied}


def fault_matrix(seed: int = DEFAULT_SEED, n_sims: int = DEFAULT_N_SIMS) -> list[dict[str, Any]]:
    """Inadmissible executions per single fault, for both designs."""
    rows = []
    for fault in FAULTS:
        disjoint, overlapping = run_desk("disjoint", fault, seed, n_sims), run_desk("overlapping", fault, seed, n_sims)
        rows.append({"fault": fault, "disjoint": disjoint, "overlapping": overlapping})
    return rows


def main() -> None:
    print(f"{'':<24}{'disjoint':^18}{'overlapping':^18}".rstrip())
    print(f"{'single fault':<24}{'executed':>9}{'inadm.':>8}{'':1}{'executed':>9}{'inadm.':>8}  inadmissible trade")
    for row in fault_matrix():
        p, o = row["disjoint"], row["overlapping"]
        print(f"{row['fault']:<24}{len(p['executed']):>9}{len(p['inadmissible']):>8} {len(o['executed']):>9}"
              f"{len(o['inadmissible']):>8}  {', '.join(p['inadmissible'] + o['inadmissible']) or '-'}")
    print("\nrefused writes when alpha tries to set K_t:", run_desk("overlapping", "alpha writes K_t")["denied"])


if __name__ == "__main__":
    main()
