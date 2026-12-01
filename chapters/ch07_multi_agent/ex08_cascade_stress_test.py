"""Chapter 7, Flash Crashes and Systemic Risk From Agent Interaction: Example (Cascade liquidation).

N agents with continuous strategies sell into dS = -Lambda sum_i u_i dt + sigma dW while a margin
cap K_t^i tightens as S falls. A representative de-risking sale passes the shield on its own, yet
once correlated policies push the forced-sale feedback gain above 1 the drawdown rises steeply with
the shock, and the crowding-shock row (Principle (Systemic stress testing), Chapter 11) fails.
Extension: policy correlation as the dispersion of margin levels, and an amplification limit in
place of the matrix's "No single-equilibrium reliance". A row passes only if every noise seed passes;
the limit separates the printed rows on every seed, but near gain 1 (rho 0.6 to 0.8) a single seed
cannot tell a runaway row from a stable one, which is why the range over seeds is reported.
Run: python -m chapters.ch07_multi_agent.ex08_cascade_stress_test
"""
from __future__ import annotations

from typing import Any

import numpy as np

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

# Illustrative, not from the text: population, inventory, price, impact, noise, margin levels and band,
# forced-sale speed, horizon, the sweep and the seeds. The acceptance limit, the slope 1 / (1 - g) at a gain
# g = 0.9, is chosen to separate the printed rows; it is not a threshold the measurement resolves near g = 1.
N_AGENTS, Q0, S0, LAMBDA, SIGMA = 50, 1.0, 100.0, 0.1, 0.5
THRESHOLD_MEAN, THRESHOLD_SPREAD, MARGIN_BAND, TAU = 95.0, 4.0, 1.0, 0.02
T, N_STEPS, SEED, VOLUNTARY_SHARE = 1.0, 400, 7, 0.2  # each agent sells 20% of q0 by choice over [0, T]
SHOCK_GRID = np.linspace(0.0, 5.0, 26)  # exogenous price gap at t = 0, in points
AMPLIFICATION_LIMIT = 10.0
POLICY_CORRELATION = (0.0, 0.5, 0.9, 1.0)
SPREAD_SEEDS = tuple(range(8))


def thresholds(rho: float) -> np.ndarray:
    """Margin levels L_i: a common level plus an idiosyncratic part that scales with sqrt(1 - rho)."""
    return THRESHOLD_MEAN + THRESHOLD_SPREAD * np.sqrt(1.0 - rho) * np.linspace(-1.0, 1.0, N_AGENTS)


def feedback_gain(rho: float) -> float:
    """Local forced-sale price drop per point of price fall inside the threshold range; above 1 the cascade runs away.

    With margin levels h = 2 spread sqrt(1-rho) / (N-1) apart, about band / h bands overlap any price, each
    selling q0 over one band: gain = Lambda q0 / h, or Lambda N q0 / band when all levels coincide.
    """
    spacing = 2 * THRESHOLD_SPREAD * np.sqrt(max(1.0 - rho, 0.0)) / (N_AGENTS - 1)
    overlap = N_AGENTS if spacing == 0 else min(N_AGENTS, max(1.0, MARGIN_BAND / spacing))
    return float(LAMBDA * Q0 * overlap / MARGIN_BAND)


def simulate(rho: float, shock: float, seed: int = SEED, n_steps: int = N_STEPS,
             sigma: float = SIGMA) -> dict[str, Any]:
    """Euler path of the Example's feedback: u_i = f(q_i, S_t, K_t^i), continuous in every argument."""
    dt, levels = T / n_steps, thresholds(rho)
    noise = np.random.default_rng(seed).standard_normal(n_steps)  # common random numbers across scenarios
    q, s, path = np.full(N_AGENTS, Q0), S0 - shock, [S0, S0 - shock]
    for step in range(n_steps):
        cap = Q0 * np.clip((s - levels) / MARGIN_BAND, 0.0, 1.0)  # K_t^i tightens as S falls
        rate = VOLUNTARY_SHARE * Q0 / T + np.maximum(q - cap, 0.0) / TAU
        sold = np.minimum(rate * dt, q)
        q = q - sold
        s = s - LAMBDA * sold.sum() + sigma * np.sqrt(dt) * noise[step]
        path.append(s)
    prices = np.array(path[1:])  # the exogenous gap itself is the input, not a step of the dynamics
    return {"drawdown": float((S0 - prices.min()) / S0), "worst_step": float(np.min(np.diff(prices) / prices[:-1]))}


def crowding_shock(rho: float, seed: int = SEED, sigma: float = SIGMA) -> dict[str, Any]:
    """Stress row: sweep the shock and measure the drawdown's largest amplification per 0.2-point step."""
    runs = [simulate(rho, shock, seed, sigma=sigma) for shock in SHOCK_GRID]
    drawdowns = np.array([r["drawdown"] for r in runs])
    amplification = float(np.max(np.diff(drawdowns) / (np.diff(SHOCK_GRID) / S0)))  # 1 means no feedback
    return {"rho": rho, "gain": feedback_gain(rho), "drawdowns": drawdowns.tolist(),
            "worst_step": min(r["worst_step"] for r in runs), "amplification": amplification,
            "passed": bool(np.isfinite(amplification) and amplification <= AMPLIFICATION_LIMIT)}


def stress_matrix(correlations: tuple[float, ...] = POLICY_CORRELATION,
                  seeds: tuple[int, ...] = SPREAD_SEEDS) -> list[dict[str, Any]]:
    """The crowding-shock row at increasing policy correlation; it passes only if every seed passes."""
    rows = []
    for rho in correlations:
        try:
            amplifications = [crowding_shock(rho, seed)["amplification"] for seed in seeds]
            passed = all(np.isfinite(a) and a <= AMPLIFICATION_LIMIT for a in amplifications)
            rows.append({**crowding_shock(rho), "spread": (min(amplifications), max(amplifications)),
                         "passed": bool(passed)})
        except Exception as error:
            rows.append({"rho": rho, "passed": False, "error": type(error).__name__})
    return rows


def individual_sale_verdict(seed: int = DEFAULT_SEED, n_sims: int = DEFAULT_N_SIMS) -> str:
    """A representative de-risking sale on the spine's book, judged alone by the shield."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=n_sims, random_seed=seed)
    sale = ProposedAction(symbol="AAPL", side="SELL", notional_value=100_000.0, rationale="Margin-driven de-risking.")
    return shield.evaluate(sale, make_base_portfolio()).status


def main() -> None:
    print(f"a representative de-risking SELL AAPL 100,000 through the shield: {individual_sale_verdict()}\n")
    shown = range(0, len(SHOCK_GRID), 5)
    print("dd@k: drawdown after an exogenous price shock of k points; amplification per 0.2-point step")
    print(f"{'policy rho':>10}{'gain':>6}" + "".join(f"{'dd@' + format(SHOCK_GRID[i], 'g'):>7}" for i in shown)
          + f"{'worst step':>12}{'amplification':>15}{'8-seed range':>14}  crowding shock")
    for r in stress_matrix():
        if "error" in r:
            print(f"{r['rho']:>10.2f}  failed closed on {r['error']}")
            continue
        curve = "".join(f"{r['drawdowns'][i]:>7.1%}" for i in shown)
        spread = "{:.1f}-{:.1f}".format(*r["spread"])
        print(f"{r['rho']:>10.2f}{r['gain']:>6.2f}{curve}{r['worst_step']:>12.2%}{r['amplification']:>15.1f}"
              f"{spread:>14}  {'pass' if r['passed'] else 'FAIL'}")


if __name__ == "__main__":
    main()
