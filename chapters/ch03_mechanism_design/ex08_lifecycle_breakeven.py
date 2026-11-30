"""Chapter 3, Life-Cycle Break-Even: The Maintenance Cost of Determinism (subsec:lifecycle-breakeven):
Definition (Specification volatility) and Maintenance Principle (When hard-coded shields become too expensive).

Material specification changes arrive with intensity nu_w(t); E[C_maint] = integral of kappa nu dt is
computed by quadrature and checked by simulating the arrivals. The life-cycle costs then give the
horizon after which the stochastic boundary layer pays, as printed (no stochastic maintenance term)
and with E[C_maint^sto] added. The Maintenance Principle's inequality holds years earlier than the
full inequality. Extension: a change to the invariant core is a validated RiskPolicy edit the shield
enforces.
Run: python -m chapters.ch03_mechanism_design.ex08_lifecycle_breakeven
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from agentic_spine import DistributionalRiskShield, ProposedAction, RiskPolicy, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, policy_version

# Illustrative, not from the text: one-off costs, flows per year, volatility and per-change costs.
C_BUILD, C_VERIFY = 4.0, 1.0
C_OPS, C_REG, C_SCHEMA = 1.0, 0.5, 0.5
C_MODEL, C_INTEGRATION = 2.0, 6.0
C_INFER, C_MONITOR, C_AUDIT, C_HEDGE, C_LEGAL, C_INCIDENT = 1.5, 1.0, 1.0, 0.0, 0.5, 0.5
NU0, GROWTH = 4.0, 0.3  # material changes per year, rising 30% of NU0 each year
KAPPA_DET0, AGING, KAPPA_STO = 0.4, 0.2, 0.1  # the rule book ages; the boundary layer does not
PATHS, SEED, HORIZON = 20_000, 11, 5.0


def nu(t: float, nu0: float = NU0) -> float:
    """Specification volatility nu_w(t) >= 0."""
    return nu0 * (1.0 + GROWTH * t)


def kappa_det(t: float) -> float:
    """Cost of encoding one change in the deterministic core."""
    return KAPPA_DET0 * (1.0 + AGING * t)


def kappa_sto(t: float) -> float:
    """Cost of absorbing one change through the bounded stochastic boundary layer."""
    return KAPPA_STO


def expected_maint(kappa: Callable[[float], float], horizon: float, nu0: float = NU0) -> float:
    """Definition (Specification volatility): E[C_maint] = integral_0^T kappa(t) nu_w(t) dt."""
    return quad(lambda t: kappa(t) * nu(t, nu0), 0.0, horizon)[0]


def simulated_maint(kappa: Callable[[float], float], horizon: float, nu0: float = NU0,
                    paths: int = PATHS, seed: int = SEED) -> tuple[float, float]:
    """Mean and standard error of sum kappa(t_i) over arrivals of nu_w, simulated by thinning."""
    rng = np.random.default_rng(seed)
    nu_max = nu(horizon, nu0)  # nu_w is increasing, so its value at T bounds it on [0, T]
    counts = rng.poisson(nu_max * horizon, size=paths)
    times = rng.uniform(0.0, horizon, size=counts.sum())
    kept = rng.uniform(size=times.size) < nu(times, nu0) / nu_max  # nu and kappa are elementwise
    weights = kept * (np.ones_like(times) * kappa(times))
    cost = np.bincount(np.repeat(np.arange(paths), counts), weights=weights, minlength=paths)
    return float(cost.mean()), float(cost.std(ddof=1) / np.sqrt(paths))


def c_det_life(horizon: float, nu0: float = NU0) -> float:
    """C_build + C_verify + integral of [C_ops + C_maint + C_reg + C_schema].

    C_maint = kappa_det nu; C_reg and C_schema are read as run costs, not as the cost of changes.
    """
    return C_BUILD + C_VERIFY + (C_OPS + C_REG + C_SCHEMA) * horizon + expected_maint(kappa_det, horizon, nu0)


def c_sto_life_as_printed(horizon: float, nu0: float = NU0) -> float:
    """C_model + C_integration + integral of [C_infer + C_monitor + C_audit + C_hedge + C_legal + C_incident]."""
    return C_MODEL + C_INTEGRATION + (C_INFER + C_MONITOR + C_AUDIT + C_HEDGE + C_LEGAL + C_INCIDENT) * horizon


def c_sto_life(horizon: float, nu0: float = NU0) -> float:
    """As printed plus E[C_maint^sto], which the Definition introduces and the printed sum leaves out."""
    return c_sto_life_as_printed(horizon, nu0) + expected_maint(kappa_sto, horizon, nu0)


def principle_margin(horizon: float, nu0: float = NU0) -> float:
    """Maintenance Principle: integral (kappa_det - kappa_sto) nu dt - (C_audit + C_legal + C_incident) T.

    The text's right side has no integral; it is read here as those flows accumulated over [0, T].
    """
    saving = quad(lambda t: (kappa_det(t) - kappa_sto(t)) * nu(t, nu0), 0.0, horizon)[0]
    return saving - (C_AUDIT + C_LEGAL + C_INCIDENT) * horizon


def crossover(gap: Callable[[float], float], lo: float = 1e-6, hi: float = 50.0) -> float:
    """The root of a gap that is negative at `lo` and positive at `hi`."""
    return float(brentq(gap, lo, hi))


def enforce_core_change(update: dict[str, Any], raw: dict[str, Any]) -> tuple[str, str, str]:
    """A core change is a validated policy edit; an invalid edit rejects instead of running unchecked."""
    try:
        policy = RiskPolicy.model_validate({**core_policy().model_dump(), **update})
        shield = DistributionalRiskShield(policy, n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
        decision = shield.evaluate(ProposedAction(**raw), make_base_portfolio())
        return policy_version(policy), decision.status, decision.reason
    except Exception as error:
        return "none", "reject", f"failed closed on {type(error).__name__}"


def main() -> None:
    """Print the life-cycle table, the crossovers, the Definition check and a core change."""
    print(f"{'T':>4} {'C_det^life':>10} {'C_sto as printed':>16} {'C_sto + maint':>13} "
          f"{'full inequality':>15} {'principle':>9}")
    for t in (1.0, 2.0, 3.0, 4.0, 5.0, 8.0):
        print(f"{t:>4.0f} {c_det_life(t):>10.2f} {c_sto_life_as_printed(t):>16.2f} {c_sto_life(t):>13.2f} "
              f"{str(c_det_life(t) > c_sto_life(t)):>15} {str(principle_margin(t) > 0):>9}")
    t_full = crossover(lambda t: c_det_life(t) - c_sto_life(t))
    t_printed = crossover(lambda t: c_det_life(t) - c_sto_life_as_printed(t))
    t_principle = crossover(principle_margin)
    print(f"stochastic boundary layer pays after T = {t_full:.2f} y (as printed: {t_printed:.2f} y); "
          f"the principle holds after {t_principle:.2f} y")
    nu_star = crossover(lambda v: c_det_life(HORIZON, v) - c_sto_life(HORIZON, v), 1e-6, 100.0)
    print(f"at T = {HORIZON:.0f} y it pays once nu0 > {nu_star:.2f} changes per year (base {NU0})")
    mean, se = simulated_maint(kappa_det, HORIZON)
    print(f"E[C_maint^det](T = {HORIZON:.0f}): quadrature {expected_maint(kappa_det, HORIZON):.3f}, "
          f"simulation {mean:.3f} +/- {se:.3f}\n")
    order = dict(symbol="AAPL", side="BUY", notional_value=400_000.0, rationale="Add to core tech.")
    for label, update in (("current policy", {}), ("concentration 45% -> 40%", {"max_symbol_weight": 0.40}),
                          ("malformed edit", {"max_symbol_weight": -0.40})):
        version, status, reason = enforce_core_change(update, order)
        print(f"{label:25} {version:30} {status:7} {reason}")


if __name__ == "__main__":
    main()
