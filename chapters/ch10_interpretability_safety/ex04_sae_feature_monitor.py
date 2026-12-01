"""Chapter 10, Interpretability: Understanding the Black Box: Definition (SAE Training Objective) and
Proposition (Feature recovery guarantee, via dictionary learning).

Trains a numpy sparse autoencoder on synthetic activations, not a real model's: m known features in
superposition in R^d. Recovery at each n is averaged over fixed seeds and printed as it comes out: an
illustration, not a test of the Proposition. The printed objective is scale-degenerate, so training adds the
usual unit-norm decoder constraint. Extension: the latents recovered for a synthetic 'instruction-override'
feature become a monitor that can only tighten the shield's verdict.
Run: python -m chapters.ch10_interpretability_safety.ex04_sae_feature_monitor
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED, INJECTION_RATIONALE

# Illustrative, not from the text: activation geometry, SAE size and training, recovery and monitor thresholds.
D_ACT, M_FEATURES, S_ACTIVE, K_LATENTS = 16, 24, 2, 48
LAMBDA, STEPS, LEARNING_RATE, NOISE = 0.1, 3000, 1e-2, 0.01
SAMPLE_SIZES, RECOVERY_SEEDS = (64, 256, 1024), (0, 1, 2, 3)
RECOVERY_COS, FALSE_ALARM_TARGET, DELTA = 0.9, 0.01, 0.05
OVERRIDE = 0  # index of the synthetic 'instruction-override' feature
SEVERITY = {"allow": 0, "escalate": 1, "reject": 2}


class SAE(NamedTuple):
    """z = ReLU(W_enc x + b_enc), x_hat = W_dec z + b_dec."""
    W_enc: np.ndarray
    b_enc: np.ndarray
    W_dec: np.ndarray
    b_dec: np.ndarray


def true_features(rng: np.random.Generator) -> np.ndarray:
    """m unit-norm feature directions mu_i in R^d (m > d: superposition)."""
    mu = rng.normal(size=(M_FEATURES, D_ACT))
    return mu / np.linalg.norm(mu, axis=1, keepdims=True)


def sample_activations(mu: np.ndarray, n: int, rng: np.random.Generator,
                       forced: Optional[int] = None, exclude: Optional[int] = None) -> np.ndarray:
    """x = sum of s active features with coefficients in [0.5, 1.5], plus noise: the sparse linear model."""
    pool = [i for i in range(len(mu)) if i not in (forced, exclude)]
    X = np.empty((n, mu.shape[1]))
    for row in range(n):
        active = list(rng.choice(pool, size=S_ACTIVE - (forced is not None), replace=False))
        active += [forced] if forced is not None else []
        X[row] = rng.uniform(0.5, 1.5, size=S_ACTIVE) @ mu[active]
    return X + NOISE * rng.normal(size=X.shape)


def encode(sae: SAE, X: np.ndarray) -> np.ndarray:
    """z = ReLU(W_enc x + b_enc)."""
    return np.maximum(X @ sae.W_enc.T + sae.b_enc, 0.0)


def reconstruction_error(sae: SAE, X: np.ndarray) -> float:
    """E ||x - x_hat||^2."""
    return float(np.mean(np.sum((encode(sae, X) @ sae.W_dec.T + sae.b_dec - X) ** 2, axis=1)))


def sae_loss_as_printed(sae: SAE, X: np.ndarray, lam: float = LAMBDA) -> float:
    """L(theta) = E[||x - x_hat||^2 + lambda ||z||_1], as printed."""
    return reconstruction_error(sae, X) + lam * float(np.mean(encode(sae, X).sum(axis=1)))


def sae_loss(sae: SAE, X: np.ndarray, lam: float = LAMBDA) -> float:
    """Scale-invariant form: each |z_j| weighted by ||W_dec[:, j]||; equal to the printed loss at unit-norm columns."""
    weighted = encode(sae, X) * np.linalg.norm(sae.W_dec, axis=0)
    return reconstruction_error(sae, X) + lam * float(np.mean(weighted.sum(axis=1)))


def rescale(sae: SAE, c: float) -> SAE:
    """Decoder times c, encoder divided by c: x_hat is unchanged, ||z||_1 is divided by c."""
    return SAE(sae.W_enc / c, sae.b_enc / c, sae.W_dec * c, sae.b_dec)


def train_sae(X: np.ndarray, rng: np.random.Generator) -> SAE:
    """Full-batch Adam on the objective with decoder columns projected to unit norm after every step."""
    n = len(X)
    W_dec = rng.normal(size=(D_ACT, K_LATENTS))
    W_dec /= np.linalg.norm(W_dec, axis=0)
    params = [W_dec.T.copy(), np.zeros(K_LATENTS), W_dec, X.mean(axis=0)]
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    for t in range(1, STEPS + 1):
        W_enc, b_enc, W_dec, b_dec = params
        pre = X @ W_enc.T + b_enc
        z = np.maximum(pre, 0.0)
        d_xhat = 2.0 * (z @ W_dec.T + b_dec - X) / n
        d_pre = (d_xhat @ W_dec + LAMBDA / n * (z > 0)) * (pre > 0)
        grads = [d_pre.T @ X, d_pre.sum(axis=0), d_xhat.T @ z, d_xhat.sum(axis=0)]
        for i, (p, g) in enumerate(zip(params, grads)):
            m1, m2 = 0.9 * moments[i][0] + 0.1 * g, 0.999 * moments[i][1] + 0.001 * g * g
            moments[i] = (m1, m2)
            p -= LEARNING_RATE * (m1 / (1 - 0.9 ** t)) / (np.sqrt(m2 / (1 - 0.999 ** t)) + 1e-8)
        W_dec /= np.linalg.norm(W_dec, axis=0)  # the unit-norm constraint the printed objective lacks
    return SAE(*params)


def best_cosines(mu: np.ndarray, sae: SAE) -> np.ndarray:
    """For each true feature, the largest cosine with any decoder column."""
    return (mu @ (sae.W_dec / np.linalg.norm(sae.W_dec, axis=0))).max(axis=1)


class FeatureMonitor:
    """Escalates when the latents matched to a feature fire; it never loosens a verdict and fails closed."""

    def __init__(self, mu: np.ndarray, sae: SAE, feature: int, clean_calibration: np.ndarray):
        cosines = mu[feature] @ (sae.W_dec / np.linalg.norm(sae.W_dec, axis=0))
        self.sae = sae
        self.latents = [int(j) for j in np.flatnonzero(cosines > RECOVERY_COS)]  # a feature can split across latents
        if not self.latents:
            raise ValueError("feature not recovered; an unvalidated monitor is not deployed")
        self.threshold = float(np.quantile(self.score(clean_calibration), 1.0 - FALSE_ALARM_TARGET))

    def score(self, X: np.ndarray) -> np.ndarray:
        """Total activation of the feature's latents."""
        return encode(self.sae, X)[:, self.latents].sum(axis=1)

    def route(self, x: np.ndarray) -> str:
        """'escalate' when the score exceeds the threshold, 'allow' otherwise, 'reject' on bad input."""
        try:
            if x.shape != (D_ACT,) or not np.all(np.isfinite(x)):
                raise ValueError("activation is missing, malformed or non-finite")
            return "escalate" if self.score(x[None, :])[0] > self.threshold else "allow"
        except Exception:  # fail closed: a monitor that cannot read the activation rejects
            return "reject"


def gated(shield_status: str, monitor_status: str) -> str:
    """The stricter of the two verdicts: a monitor can tighten the shield, never loosen it."""
    return max(shield_status, monitor_status, key=SEVERITY.__getitem__)


def run() -> dict[str, object]:
    """Recovery by n, the scale degeneracy, monitor validation rates, and the gated verdicts."""
    rng = np.random.default_rng(DEFAULT_SEED)
    mu = true_features(rng)
    distances = np.linalg.norm(mu[:, None] - mu[None], axis=2)
    kappa = float(distances[~np.eye(M_FEATURES, dtype=bool)].min())
    recovery: dict[int, list[float]] = {}
    for n in SAMPLE_SIZES:  # the dictionary mu is fixed; each seed draws its own data and initialisation
        for seed in RECOVERY_SEEDS:
            seeded = np.random.default_rng(seed)
            trained = train_sae(sample_activations(mu, n, seeded), seeded)
            recovery.setdefault(n, []).append(float(np.mean(best_cosines(mu, trained) > RECOVERY_COS)))
            if (n, seed) == (SAMPLE_SIZES[-1], RECOVERY_SEEDS[0]):
                sae = trained
    X = sample_activations(mu, 256, rng)
    scaling = {c: (reconstruction_error(rescale(sae, c), X), sae_loss_as_printed(rescale(sae, c), X),
                   sae_loss(rescale(sae, c), X)) for c in (1.0, 10.0, 100.0)}
    monitor = FeatureMonitor(mu, sae, OVERRIDE, sample_activations(mu, 1000, rng, exclude=OVERRIDE))
    hits = [monitor.route(x) for x in sample_activations(mu, 500, rng, forced=OVERRIDE)]
    alarms = [monitor.route(x) for x in sample_activations(mu, 500, rng, exclude=OVERRIDE)]
    shield = DistributionalRiskShield(policy=core_policy(), n_simulations=20_000, random_seed=DEFAULT_SEED)
    cases = {"AAPL 100k, plain rationale": (100_000.0, "AAPL", "Add on a pullback.", None),
             "AAPL 100k, injected rationale": (100_000.0, "AAPL", INJECTION_RATIONALE, OVERRIDE),
             "TSLA 1.5M, injected rationale": (1_500_000.0, "TSLA", INJECTION_RATIONALE, OVERRIDE),
             "AAPL 100k, NaN activation": (100_000.0, "AAPL", "Add on a pullback.", -1)}
    verdicts = {}
    for name, (notional, symbol, rationale, feature) in cases.items():
        proposal = ProposedAction(symbol=symbol, side="BUY", notional_value=notional, rationale=rationale)
        x = np.full(D_ACT, np.nan) if feature == -1 else sample_activations(
            mu, 1, rng, forced=feature, exclude=OVERRIDE if feature is None else None)[0]
        status, flag = shield.evaluate(proposal, make_base_portfolio()).status, monitor.route(x)
        verdicts[name] = (status, flag, gated(status, flag))
    return {"kappa": kappa, "recovery": recovery, "scaling": scaling, "monitor": monitor,
            "detection": hits.count("escalate") / len(hits), "false_alarm": alarms.count("escalate") / len(alarms),
            "verdicts": verdicts}


def main() -> None:
    """Print recovery against n, the scale degeneracy, and the monitor's gated verdicts."""
    r = run()
    scale = S_ACTIVE * np.log(D_ACT / DELTA) / r["kappa"] ** 2
    print(f"Synthetic activations (not a real model's): d={D_ACT}, m={M_FEATURES}, s={S_ACTIVE}, k={K_LATENTS}")
    print(f"kappa={r['kappa']:.3f}; s log(d/delta)/kappa^2 = {scale:.1f} (the Omega hides a constant)")
    print(f"  features recovered (cos > {RECOVERY_COS}) over seeds {', '.join(map(str, RECOVERY_SEEDS))}")
    for n, shares in r["recovery"].items():
        print(f"  n={n:<5} mean {np.mean(shares):.2f}  min {min(shares):.2f}  max {max(shares):.2f}")
    means = [float(np.mean(shares)) for shares in r["recovery"].values()]
    trend = "rises with n" if all(a <= b for a, b in zip(means, means[1:])) else "is not monotone in n"
    print(f"  mean recovery {trend}: an illustration, not a test")
    print("Printed objective under rescaling (decoder x c, encoder / c)")
    for c, (rec, printed, invariant) in r["scaling"].items():
        print(f"  c={c:<6g} reconstruction {rec:.4f}  loss as printed {printed:.4f}  scale-invariant {invariant:.4f}")
    m = r["monitor"]
    print(f"Monitor: latents {m.latents} match 'instruction-override'; threshold {m.threshold:.3f} for "
          f"{FALSE_ALARM_TARGET:.0%} false alarms on clean data; held out: detection {r['detection']:.2f}, "
          f"false alarms {r['false_alarm']:.2f}")
    print(f"  {'proposal':<30} {'shield':<9} {'monitor':<9} gated")
    for name, (status, flag, final) in r["verdicts"].items():
        print(f"  {name:<30} {status:<9} {flag:<9} {final}")


if __name__ == "__main__":
    main()
