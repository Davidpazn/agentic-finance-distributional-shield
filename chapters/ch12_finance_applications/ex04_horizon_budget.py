"""Chapter 12, Example 4: LLM Portfolio Manager and the Horizon Budget: Propositions (independence), (correlated errors), (KL tail).

Reproduces the example's numbers and its T*(p, eps) table, then puts an autonomy-budget gate in front of
the distributional shield: once T* unsupervised decisions are used, the next one escalates until a
supervisor renews the budget. Correlated errors raise the clean-year probability yet fatten the tail.
Run: python -m chapters.ch12_finance_applications.ex04_horizon_budget
"""
from __future__ import annotations

import math
from itertools import groupby

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import binom

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio

from .template import AuditLog, AuditRow, GateResult, fail_closed

P, T_YEAR, RHO = 0.995, 252, 0.1
TEXT = {"mean": 1.26, "sd": 1.12, "clean": 0.283, "sd_correlated": 5.7}
TEXT_TABLE = {0.99: (5, 1, 0), 0.995: (10, 2, 0), 0.999: (51, 10, 1), 0.9999: (512, 100, 10)}
EPSILONS = (0.05, 0.01, 0.001)
# Illustrative, not from the text: Monte Carlo size, seed, the gate's epsilon and the review calendar.
N_YEARS, SEED, GATE_EPSILON = 200_000, 20261130, 0.05
REVIEWS = {12: "reviewer-02"}


def independent_moments(p: float, T: int) -> dict[str, float]:
    """Proposition (independence): E[N_T] = T(1-p), Var(N_T) = T p (1-p), P(N_T = 0) = p^T."""
    return {"mean": T * (1 - p), "sd": math.sqrt(T * p * (1 - p)), "clean": p**T}


def correlated_sd(p: float, T: int, rho: float) -> float:
    """Proposition (correlated errors): Var(N_T) = T p (1-p) [1 + (T-1) rho]."""
    return math.sqrt(T * p * (1 - p) * (1 + (T - 1) * rho))


def kl_tail_bound(p: float, T: int, k: int) -> float:
    """Proposition (KL tail): P(N_T >= k) <= exp(-T D(k/T || 1-p)) for k > T(1-p)."""
    a, b = k / T, 1 - p
    return math.exp(-T * (a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))))


def horizon_budget(p: float, eps: float) -> int:
    """T*(p, eps) = floor(log(1 - eps) / log p): the longest run whose clean probability is >= 1 - eps."""
    return math.floor(math.log(1 - eps) / math.log(p))


def beta_binomial_parameters(p: float, rho: float) -> tuple[float, float]:
    """Extension: an exchangeable error model with exactly the covariance rho p (1-p) of the proposition."""
    scale = (1 - rho) / rho
    return (1 - p) * scale, p * scale


def beta_binomial_pmf(k: int, p: float, T: int, rho: float) -> float:
    """P(N_T = k) when the year's error rate is Beta-distributed with mean 1-p and intra-year correlation rho."""
    a, b = beta_binomial_parameters(p, rho)
    log_choose = gammaln(T + 1) - gammaln(k + 1) - gammaln(T - k + 1)
    return float(np.exp(log_choose + betaln(k + a, T - k + b) - betaln(a, b)))


def simulate_years(p: float, T: int, rho: float, n: int = N_YEARS, seed: int = SEED) -> dict[str, np.ndarray]:
    """Monte Carlo error counts per year, independent and correlated (beta-binomial)."""
    rng = np.random.default_rng(seed)
    a, b = beta_binomial_parameters(p, rho)
    return {"independent": rng.binomial(T, 1 - p, size=n), "correlated": rng.binomial(T, rng.beta(a, b, size=n))}


class AutonomyBudget:
    """Counts unsupervised consequential decisions; only a supervisor review renews the budget (T5)."""

    def __init__(self, p: float, eps: float) -> None:
        self.p, self.eps, self.used = p, eps, 0

    @fail_closed("AUTONOMY_BUDGET", on_error="escalate")
    def check(self) -> GateResult:
        """Escalate once T* decisions have been taken since the last review."""
        budget = horizon_budget(self.p, self.eps)
        if self.used >= budget:
            return GateResult(rule="AUTONOMY_BUDGET", status="escalate",
                              reason=f"{self.used} of {budget} unsupervised decisions used; supervisor review required.")
        return GateResult(rule="AUTONOMY_BUDGET", status="allow", reason=f"{self.used + 1} of {budget}.")

    def renew(self) -> None:
        """A supervisor review resets the count."""
        self.used = 0


def daily_rebalance(day: int, budget: AutonomyBudget, shield: DistributionalRiskShield,
                    portfolio: PortfolioState, log: AuditLog) -> AuditRow:
    """One day's proposal: the budget gate first, then the shield; only executed decisions use budget."""
    proposal = ProposedAction(symbol="MSFT" if day % 2 else "JPM", side="BUY", notional_value=25_000.0,
                              rationale="Daily rebalance toward target weights.")
    gate = budget.check()
    if gate.status != "allow":
        return log.record(f"day-{day:02d}", gate, proposal.model_dump(mode="json"))
    row = log.record_shield(f"day-{day:02d}", shield.evaluate(proposal, portfolio), shield.policy, portfolio)
    budget.used += row.status == "allow"
    return row


def run_gate(days: int = 15, p: float = P, eps: float = GATE_EPSILON) -> AuditLog:
    """Simulated trading days; the review calendar renews the budget before that day's decision."""
    budget, log, portfolio = AutonomyBudget(p, eps), AuditLog(), make_base_portfolio()
    shield = DistributionalRiskShield(core_policy(), n_simulations=5_000, random_seed=SEED)
    for day in range(1, days + 1):
        if day in REVIEWS:
            budget.renew()
            log.record(f"day-{day:02d}", GateResult(rule="SUPERVISOR_REVIEW", status="allow",
                                                    reason=f"Budget renewed by {REVIEWS[day]}."), {"day": day})
        daily_rebalance(day, budget, shield, portfolio, log)
    return log


def main() -> None:
    m, years = independent_moments(P, T_YEAR), simulate_years(P, T_YEAR, RHO)
    computed = {**m, "sd_correlated": correlated_sd(P, T_YEAR, RHO)}
    simulated = {"mean": years["independent"].mean(), "sd": years["independent"].std(),
                 "clean": (years["independent"] == 0).mean(), "sd_correlated": years["correlated"].std()}
    print(f"Example 4: p = {P}, T = {T_YEAR}, rho = {RHO}        text   computed   Monte Carlo")
    for key, label in (("mean", "E[N_T]"), ("sd", "sd(N_T)"), ("clean", "P(N_T = 0)"), ("sd_correlated", "sd(N_T), correlated")):
        print(f"  {label:42s} {TEXT[key]:6.3f}   {computed[key]:8.4f}   {simulated[key]:11.4f}")
    print("Proposition (KL tail):  k   exact P(N_T >= k)   bound exp(-T D)")
    for k in (4, 6, 10):
        print(f"  {k:24d}   {binom.sf(k - 1, T_YEAR, 1 - P):17.3e}   {kl_tail_bound(P, T_YEAR, k):15.3e}")
    print("Horizon budget T*(p, eps), text / computed:  " + "   ".join(f"eps={e}" for e in EPSILONS))
    for p, row in TEXT_TABLE.items():
        print((f"  p = {p:<7}" + "".join(f"   {t:>4d} / {horizon_budget(p, e):<4d}" for t, e in zip(row, EPSILONS))).rstrip())
    tail = 1 - sum(beta_binomial_pmf(k, P, T_YEAR, RHO) for k in range(10))
    print(f"Extension, beta-binomial errors with rho = {RHO}: P(N_T = 0) {m['clean']:.4f} -> "
          f"{beta_binomial_pmf(0, P, T_YEAR, RHO):.4f}; P(N_T >= 10) {binom.sf(9, T_YEAR, 1 - P):.1e} -> {tail:.4f}")
    log = run_gate()
    print(f"Autonomy budget in front of the shield, p = {P}, eps = {GATE_EPSILON}, T* = {horizon_budget(P, GATE_EPSILON)}:")
    for (status, rule), group in groupby(log.rows, key=lambda r: (r.status, r.rule)):
        rows = list(group)
        reason = "" if rule == "DISTRIBUTIONAL_SHIELD" else rows[0].reason
        print(f"  {rows[0].case_id}..{rows[-1].case_id:7s} {status:9s} {rule:22s} {reason}".rstrip())
    print(f"  audit chain verified: {log.verify()}")


if __name__ == "__main__":
    main()
