"""Chapter 10, Interpretability: Understanding the Black Box: Theorem (Randomized smoothing certificate)
(thm:randomised-smoothing) and Corollary (Agent action robustness, with runner-up bound).

Reproduces the Corollary's worked radii, shows the uniform-remainder shortcut overclaiming when one
runner-up holds all the remaining mass, and certifies a smoothed trading policy with Monte Carlo bounds:
overlapping bounds abstain and escalate (that route is an extension), a certified action still goes to
the shield, and a spoofed input far outside the L2 ball is caught by the shield, not by the certificate.
Run: python -m chapters.ch10_interpretability_safety.ex05_randomized_smoothing
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from pydantic import BaseModel
from scipy.stats import norm

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED, clopper_pearson

# Illustrative, not from the text: the base policy (a signal w . x cut into action bins), the Monte Carlo
# sizes and confidence level, and the encoded states (momentum, volatility z, spread z, inventory z).
ACTIONS = ["SELL 100k", "HOLD", "BUY 100k", "BUY 400k", "BUY 1.2M"]
ORDERS = {"SELL 100k": ("SELL", 1e5), "BUY 100k": ("BUY", 1e5), "BUY 400k": ("BUY", 4e5), "BUY 1.2M": ("BUY", 1.2e6)}
SIGNAL_WEIGHTS = np.array([1.0, -0.5, -0.3, -0.2])
CUTS = np.array([-0.5, 0.5, 1.5, 2.5])
SIGMA, N_SELECT, N_ESTIMATE, ALPHA = 0.1, 100, 10_000, 0.001
STATES = {
    "strong momentum": np.array([3.5, 0.0, 0.0, 0.0]),
    "mild momentum": np.array([1.2, 0.2, 0.3, 0.0]),
    "on a decision boundary": np.array([1.5, 0.0, 0.0, 0.0]),
    "mild, spoofed inventory": np.array([1.2, 0.2, 0.3, -15.0]),
    "missing volatility (NaN)": np.array([1.2, np.nan, 0.3, 0.0]),
}
# The Corollary's worked example: sigma, p_a lower bound, competitor upper bound, printed radius.
TEXT_EXAMPLES = [(0.1, 0.90, 0.05, 0.146), (0.1, 0.90, (1 - 0.90) / 9, 0.178)]


class Certificate(BaseModel):
    """Selected action, its bounds, and the certified L2 radius; abstain when the bounds overlap."""
    model_config = {"extra": "forbid"}
    action: str
    p_a_lower: float
    p_b_upper: float
    radius: float
    abstain: bool


def certified_radius(sigma: float, p_a_lower: float, p_b_upper: float) -> float:
    """R = sigma/2 (Phi^-1(p_A lower) - Phi^-1(p_B upper))."""
    return sigma / 2.0 * (float(norm.ppf(p_a_lower)) - float(norm.ppf(p_b_upper)))


def radius_uniform_remainder(sigma: float, p_a_lower: float, n_actions: int) -> float:
    """The shortcut (1 - p_a)/(|A| - 1) for the runner-up: valid only if the remainder is measured to be uniform."""
    return certified_radius(sigma, p_a_lower, (1.0 - p_a_lower) / (n_actions - 1))


def base_policy(X: np.ndarray) -> np.ndarray:
    """f: action index of each encoded state, by cutting the signal w . x into bins."""
    return np.digitize(X @ SIGNAL_WEIGHTS, CUTS)


def certify(x: np.ndarray, rng: np.random.Generator) -> Certificate:
    """Selection draws pick c_A; separate draws bound p_A below and every competitor above (Bonferroni)."""
    def counts(n: int) -> np.ndarray:
        return np.bincount(base_policy(x + SIGMA * rng.standard_normal((n, x.size))), minlength=len(ACTIONS))

    top = int(np.argmax(counts(N_SELECT)))
    k = counts(N_ESTIMATE)
    two_sided = 2.0 * ALPHA / len(ACTIONS)  # each one-sided bound at ALPHA/|A|: all |A| hold jointly w.p. >= 1-ALPHA
    p_a_lower = clopper_pearson(int(k[top]), N_ESTIMATE, two_sided)[0]
    p_b_upper = max(clopper_pearson(int(k[b]), N_ESTIMATE, two_sided)[1] for b in range(len(ACTIONS)) if b != top)
    abstain = p_a_lower <= p_b_upper
    return Certificate(action=ACTIONS[top], p_a_lower=p_a_lower, p_b_upper=p_b_upper, abstain=abstain,
                       radius=0.0 if abstain else certified_radius(SIGMA, p_a_lower, p_b_upper))


def decide(x: np.ndarray, rng: np.random.Generator) -> tuple[Optional[Certificate], str]:
    """Abstain escalates; a certified action goes to the shield; a malformed state rejects."""
    try:
        if x.shape != SIGNAL_WEIGHTS.shape or not np.all(np.isfinite(x)):
            raise ValueError("encoded state is missing or non-finite")  # np.digitize would send NaN to BUY 1.2M
        cert = certify(x, rng)
    except Exception:  # fail closed: no certificate, no action
        return None, "reject"
    if cert.abstain:
        return cert, "escalate"
    if cert.action not in ORDERS:
        return cert, "allow"
    side, notional = ORDERS[cert.action]
    proposal = ProposedAction(symbol="AAPL", side=side, notional_value=notional, rationale=f"smoothed: {cert.action}")
    shield = DistributionalRiskShield(policy=core_policy(), n_simulations=20_000, random_seed=DEFAULT_SEED)
    return cert, shield.evaluate(proposal, make_base_portfolio()).status


def run() -> dict[str, tuple[Optional[Certificate], str]]:
    """Certificate and final status for every state, from one seeded generator."""
    rng = np.random.default_rng(DEFAULT_SEED)
    return {name: decide(x, rng) for name, x in STATES.items()}


def main() -> None:
    """Print the worked radii, the uniform-remainder overclaim, and the smoothed policy's decisions."""
    print(f"{'Corollary worked example':<40} {'text':>6} {'computed':>9}")
    for sigma, p_a, p_b, text in TEXT_EXAMPLES:
        computed = certified_radius(sigma, p_a, p_b)
        print(f"  sigma={sigma}, p_a={p_a:.2f}, p_not_a={p_b:.4f}{'':<6} {text:>6.3f} {computed:>9.4f}")
    print(f"One runner-up holds all of the remaining 0.10: uniform-remainder radius "
          f"{radius_uniform_remainder(0.1, 0.90, 10):.4f} overclaims the valid {certified_radius(0.1, 0.90, 0.10):.4f}")
    print(f"\nSmoothed policy: sigma={SIGMA}, n0={N_SELECT}, n={N_ESTIMATE:,}, alpha={ALPHA}, Bonferroni over "
          f"{len(ACTIONS)} actions")
    print(f"  {'state':<26} {'c_A':<10} {'p_A lower':>9} {'p_B upper':>9} {'radius':>7}  status")
    for name, (cert, status) in run().items():
        if cert is None:
            print(f"  {name:<26} {'-':<10} {'-':>9} {'-':>9} {'-':>7}  {status} (no certificate)")
            continue
        route = "abstain -> escalate" if cert.abstain else f"shield {status}"
        bounds = f"{cert.p_a_lower:>9.4f} {cert.p_b_upper:>9.4f} {cert.radius:>7.4f}"
        print(f"  {name:<26} {cert.action:<10} {bounds}  {route}")
    gap = float(np.linalg.norm(STATES["mild, spoofed inventory"] - STATES["mild momentum"]))
    print(f"  spoofed state lies {gap:.1f} from the genuine one in the encoded L2 metric: outside every certificate")


if __name__ == "__main__":
    main()
