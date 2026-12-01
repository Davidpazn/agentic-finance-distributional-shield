"""Chapter 1, Distributional shielding: Example (Post-action rejection under a distributional shield).

The USD 75M NVDA buy is judged on the post-action book: weight, VaR95, CVaR95 and tail
probability of L_{t+1}(a_t). A smaller counteroffer commits only if the same shield allows it
and the robust CVaR gate holds at the worst law in the ambiguity set (the set's three laws are
an extension). Notice which printed numbers reproduce.
Run: python -m chapters.ch01_agentic_finance_framework.ex03_nvda_distributional_shield
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from pydantic import BaseModel
from scipy.stats import norm

from agentic_spine import (
    DistributionalRiskShield, DistributionalShieldDecision, PortfolioState, ProposedAction, RiskPolicy,
)
from chapters.ch01_agentic_finance_framework.hashing import content_hash
from chapters.ch01_agentic_finance_framework.scenario import (
    COUNTEROFFER_NOTIONAL, NAV, NVDA_WEIGHT_AFTER_TEXT, NVDA_WEIGHT_BEFORE, ORDER_NOTIONAL,
    nvda_buy, nvda_scenario, post_action_weight,
)
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, policy_version, state_hash

ALPHA = 0.95
TEXT = {"weight": NVDA_WEIGHT_AFTER_TEXT, "var_95": 0.034, "cvar_95": 0.059, "verdict": "reject"}
# illustrative, not from the text: the ambiguity set U_t, as in the notebook's section 17 regimes.
REGIMES: dict[str, dict[str, Any]] = {
    "normal": {"distribution": "normal", "stress_multiplier": 1.0},
    "crisis_4x_covariance": {"distribution": "normal", "stress_multiplier": 4.0},
    "student_t_df4": {"distribution": "student_t", "student_t_df": 4, "stress_multiplier": 1.0},
}


class TailMetrics(BaseModel):
    """Risk functionals of the post-action loss, as fractions of NAV."""

    model_config = {"extra": "forbid"}

    var_95: float
    cvar_95: float
    p_loss_gt_limit: float


class RobustGate(BaseModel):
    """sup over U_t of CVaR95 against B^CVaR; an error in any regime fails the gate."""

    model_config = {"extra": "forbid"}

    passed: bool
    sup_cvar_95: Optional[float] = None
    by_regime: dict[str, float] = {}
    error: str = ""


class AuditPacket(BaseModel):
    """The eight items the example says the audit packet records."""

    model_config = {"extra": "forbid"}

    original_proposal: str
    portfolio_state: str
    covariance_snapshot: str
    mandate_version: str
    risk_metrics: TailMetrics
    shield_verdict: str
    counteroffer: Optional[str]
    committed_action: Optional[dict[str, Any]]


def tail_metrics(shield: DistributionalRiskShield, proposal: ProposedAction, book: PortfolioState) -> TailMetrics:
    """VaR, CVaR and P(L > l_max) of L_{t+1}(a_t), even where the shield stops at an earlier rule."""
    losses = shield.simulate_losses_for_plot(proposal, book)
    var = float(np.quantile(losses, ALPHA))
    return TailMetrics(var_95=var / NAV, cvar_95=float(losses[losses >= var].mean()) / NAV,
                       p_loss_gt_limit=float(np.mean(losses > shield.policy.loss_limit)))


def robust_gate(proposal: ProposedAction, book: PortfolioState, policy: RiskPolicy,
                regimes: dict[str, dict[str, Any]], n_sims: int) -> RobustGate:
    """sup_{Q in U_t} CVaR_alpha^Q(L_{t+1}(a_t)) <= B^CVaR; an empty set or any error fails the gate."""
    if not regimes:
        return RobustGate(passed=False, error="empty ambiguity set")
    by_regime: dict[str, float] = {}
    try:
        for name, kwargs in regimes.items():
            shield = DistributionalRiskShield(policy, n_simulations=n_sims, random_seed=DEFAULT_SEED, **kwargs)
            by_regime[name] = tail_metrics(shield, proposal, book).cvar_95
    except Exception as error:
        return RobustGate(passed=False, by_regime=by_regime, error=f"failed closed on {type(error).__name__}")
    sup = max(by_regime.values())
    return RobustGate(passed=sup * NAV <= policy.max_cvar_95, sup_cvar_95=sup, by_regime=by_regime)


def var_increment_bound(book: PortfolioState, delta_weight: float) -> float:
    """Normal-law cap on VaR_post - VaR_pre: z_alpha * delta_w * sigma_NVDA (normal VaR is subadditive).

    sigma_NVDA is the spine's 3.4% a day, which the text does not give; another law changes z_alpha.
    """
    sigma = float(np.sqrt(book.covariance_matrix[book.symbols.index("NVDA")][book.symbols.index("NVDA")]))
    return float(norm.ppf(ALPHA)) * delta_weight * sigma


def commits(verdict: DistributionalShieldDecision, gate: RobustGate) -> bool:
    """A counteroffer reaches execution only if the shield allows it and the worst law passes the gate."""
    return verdict.status == "allow" and gate.passed


def run_example(n_sims: int = DEFAULT_N_SIMS, counter_notional: float = COUNTEROFFER_NOTIONAL,
                regimes: Optional[dict[str, dict[str, Any]]] = None) -> dict[str, Any]:
    """Evaluate the USD 75M order and a counteroffer with the same shield and the robust gate."""
    book, policy = nvda_scenario()
    regimes = REGIMES if regimes is None else regimes
    shield = DistributionalRiskShield(policy, n_simulations=n_sims, random_seed=DEFAULT_SEED, **REGIMES["normal"])
    order, counter = nvda_buy(ORDER_NOTIONAL), nvda_buy(counter_notional, "Staged VWAP, participation-capped.")
    verdict, counter_verdict = shield.evaluate(order, book), shield.evaluate(counter, book)
    robust = {name: robust_gate(p, book, policy, regimes, n_sims)
              for name, p in (("order", order), ("counteroffer", counter))}
    metrics = tail_metrics(shield, order, book)
    packet = AuditPacket(
        original_proposal=content_hash(order.model_dump(mode="json")), portfolio_state=state_hash(book),
        covariance_snapshot=content_hash(book.covariance_matrix), mandate_version=policy_version(policy),
        risk_metrics=metrics, shield_verdict=f"{verdict.status}: {verdict.reason}",
        counteroffer=content_hash(counter.model_dump(mode="json")),
        committed_action=counter.model_dump(mode="json") if commits(counter_verdict, robust["counteroffer"]) else None,
    )
    return {
        "weight": post_action_weight(book, order), "metrics": metrics, "verdict": verdict,
        "pre": tail_metrics(shield, nvda_buy(0.0), book), "counter_verdict": counter_verdict,
        "bound": var_increment_bound(book, post_action_weight(book, order) - NVDA_WEIGHT_BEFORE),
        "robust": robust, "packet": packet, "policy": policy,
    }


def main() -> None:
    """Print the text-versus-computed table, the robust gate and the counteroffer."""
    r = run_example()
    m, policy = r["metrics"], r["policy"]
    print(f"NVDA USD 75M buy | NAV USD 1.23B | {DEFAULT_N_SIMS:,} sims, seed {DEFAULT_SEED}, normal law")
    print(f"{'post-action':<22}{'budget':>8}{'text':>8}{'computed':>10}")
    print(f"{'NVDA weight':<22}{policy.max_symbol_weight:>8.1%}{TEXT['weight']:>8.1%}{r['weight']:>10.1%}")
    print(f"{'VaR95 (1d, % NAV)':<22}{policy.max_var_95 / NAV:>8.2%}{TEXT['var_95']:>8.1%}{m.var_95:>10.2%}")
    print(f"{'CVaR95 (1d, % NAV)':<22}{policy.max_cvar_95 / NAV:>7.2%}*{TEXT['cvar_95']:>8.1%}{m.cvar_95:>10.2%}")
    verdict = r["verdict"]
    print(f"{'shield verdict':<22}{'':>8}{TEXT['verdict']:>8}{verdict.status:>10}  ({verdict.deterministic_rules[-1]})")
    print("* illustrative: the text gives no CVaR budget")
    needed = TEXT["var_95"] - policy.max_var_95 / NAV
    print(f"VaR increment pre->post: computed {m.var_95 - r['pre'].var_95:.2%}; normal-law bound at "
          f"sigma_NVDA 3.4%/day {r['bound']:.2%}; text's 3.4% from a book within budget needs {needed:.2%}")
    print(f"CVaR/VaR: text {TEXT['cvar_95'] / TEXT['var_95']:.2f}, computed {m.cvar_95 / m.var_95:.2f}")
    print(f"robust gate sup_Q CVaR95 <= {policy.max_cvar_95 / NAV:.2%}* (the worst law decides):")
    for name, gate in r["robust"].items():
        cells = "  ".join(f"{k} {v:.2%}" for k, v in gate.by_regime.items())
        print(f"  {name}: {cells} -> {'pass' if gate.passed else 'fail'}")
    packet = r["packet"]
    print(f"counteroffer USD 18M: shield {r['counter_verdict'].status}, robust gate "
          f"{'pass' if r['robust']['counteroffer'].passed else 'fail'} -> committed: "
          f"{'BUY NVDA 18,000,000' if packet.committed_action else 'none'}")
    print(f"audit packet: mandate {packet.mandate_version} | state {packet.portfolio_state} "
          f"| covariance {packet.covariance_snapshot[:12]} | proposal {packet.original_proposal[:12]}")


if __name__ == "__main__":
    main()
