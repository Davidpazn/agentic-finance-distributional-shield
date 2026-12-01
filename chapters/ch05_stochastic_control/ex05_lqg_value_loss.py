"""Chapter 5, A Linear-Quadratic Instance: Explicit Constants: Proposition (Lipschitz constants in LQG).

Computes every constant of Theorem (Value loss under approximate beliefs, exogenous dynamics) on a 2-D
LQG toy, simulates the true loss of an agent with a biased filter, a perturbed gain and a trade limit,
checks Theorem (Separation bound) at every step, and sets the bound as printed beside the correction of
Proposition (Value loss with endogenous closed-loop dynamics). Notice that B != 0 makes the dynamics
endogenous, and how the licensed bound compares with the loss of doing nothing. Extensions: the exact
closed-loop modulus and the LQ loss identity, which is second order in the action gap where the bound is first order.
Run: python -m chapters.ch05_stochastic_control.ex05_lqg_value_loss
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.linalg import solve_discrete_are

SEED = 20260131

# x = (inventory gap q, order-flow signal s): the trade u moves q and the signal pushes q. The agent's
# filter assumes a signal-noise sd of AGENT_SIGNAL_SD (true 0.5), its gain is (1 + DELTA_GAIN) K, and the
# shield caps |u| at U_SAFE. Illustrative, not from the text.
A_dyn = np.array([[1.0, 0.2], [0.0, 0.8]])
B_dyn = np.array([[1.0], [0.0]])
H_obs = np.eye(2)
Sigma_w, Sigma_v = np.diag([0.1**2, 0.2**2]), np.diag([0.05**2, 0.5**2])
Q_cost, R_cost, GAMMA = np.diag([1.0, 0.0]), np.array([[0.5]]), 0.95
AGENT_SIGNAL_SD, DELTA_GAIN, U_SAFE = 0.125, 0.2, 0.3
N_PATHS, HORIZON, X_MAX_QUANTILE, X0_COV = 4_000, 150, 0.999, np.diag([0.3**2, 0.5**2])
CHANNELS = {"belief only": (True, 0.0, None), "controller only": (False, DELTA_GAIN, None),
            "projection only": (False, 0.0, U_SAFE), "all three": (True, DELTA_GAIN, U_SAFE)}


def op(M: np.ndarray) -> float:
    """Operator (spectral) norm."""
    return float(np.linalg.norm(np.atleast_2d(M), 2))


def lqr_gain_as_printed() -> tuple[np.ndarray, np.ndarray]:
    """P_dare and K_lqr = (R + B'PB)^{-1} B'PA from the undiscounted DARE, as the Proposition prints them."""
    P_dare = solve_discrete_are(A_dyn, B_dyn, Q_cost, R_cost)
    return P_dare, np.linalg.solve(R_cost + B_dyn.T @ P_dare @ B_dyn, B_dyn.T @ P_dare @ A_dyn)


def lqr_gain_discounted(gamma: float = GAMMA) -> tuple[np.ndarray, np.ndarray]:
    """Optimal gain for the Theorem's discounted objective: the printed formula on (sqrt(g) A, sqrt(g) B)."""
    P_dare = solve_discrete_are(np.sqrt(gamma) * A_dyn, np.sqrt(gamma) * B_dyn, Q_cost, R_cost)
    return P_dare, np.linalg.solve(R_cost + gamma * B_dyn.T @ P_dare @ B_dyn, gamma * B_dyn.T @ P_dare @ A_dyn)


def steady_kalman_gain(signal_sd: float) -> np.ndarray:
    """Fixed Kalman gain K_kalman, as the Remark (Scope of the LQG belief metric) assumes."""
    S_v = np.diag([Sigma_v[0, 0], signal_sd**2])
    P_prior = solve_discrete_are(A_dyn.T, H_obs.T, Sigma_w, S_v)
    return P_prior @ H_obs.T @ np.linalg.inv(H_obs @ P_prior @ H_obs.T + S_v)


def steady_posterior_cov() -> np.ndarray:
    """P_post = (I - K_kalman H) P_prior of the correctly specified steady filter."""
    P_prior = solve_discrete_are(A_dyn.T, H_obs.T, Sigma_w, Sigma_v)
    return (np.eye(2) - steady_kalman_gain(np.sqrt(Sigma_v[1, 1])) @ H_obs) @ P_prior


def rollout(K_ctrl: np.ndarray, K_kalman: np.ndarray, u_safe: Optional[float], idle: bool = False) -> dict[str, np.ndarray]:
    """Discounted reward per path under the true dynamics, with the agent's m_hat and the optimal belief m_star."""
    K_kalman_true, P_post = steady_kalman_gain(np.sqrt(Sigma_v[1, 1])), steady_posterior_cov()
    rng = np.random.default_rng(SEED)  # common random numbers across policies
    # Start in the filter's steady state, so m_star is the exact posterior mean and the reference policy is optimal.
    m0 = rng.multivariate_normal(np.zeros(2), X0_COV - P_post, N_PATHS, method="cholesky")
    x = m0 + rng.multivariate_normal(np.zeros(2), P_post, N_PATHS, method="cholesky")
    m_hat, m_star, value = m0.copy(), m0.copy(), np.zeros(N_PATHS)
    trace: dict[str, list[np.ndarray]] = {"x": [], "m_hat": [], "m_star": [], "u_raw": [], "u": []}
    for t in range(HORIZON):
        u_raw = np.zeros(N_PATHS) if idle else -(m_hat @ K_ctrl.T)[:, 0]
        u = u_raw if u_safe is None else np.clip(u_raw, -u_safe, u_safe)  # Euclidean projection onto A_safe
        value += GAMMA**t * (-np.einsum("ni,ij,nj->n", x, Q_cost, x) - R_cost[0, 0] * u**2)
        for key, arr in (("x", x), ("m_hat", m_hat), ("m_star", m_star), ("u_raw", u_raw), ("u", u)):
            trace[key].append(arr.copy())
        x = x @ A_dyn.T + u[:, None] * B_dyn[:, 0] + rng.standard_normal((N_PATHS, 2)) * np.sqrt(np.diag(Sigma_w))
        o = x @ H_obs.T + rng.standard_normal((N_PATHS, 2)) * np.sqrt(np.diag(Sigma_v))
        for m, gain in ((m_hat, K_kalman), (m_star, K_kalman_true)):
            pred = m @ A_dyn.T + u[:, None] * B_dyn[:, 0]
            m[:] = pred + (o - pred @ H_obs.T) @ gain.T
    return {"value": value, **{key: np.array(arr) for key, arr in trace.items()}}


def separation_violations(run: dict[str, np.ndarray], K: np.ndarray, K_d: np.ndarray, X_max: float) -> tuple[int, int]:
    """Count steps where ||Pi kappa(b_hat) - kappa*(b*)|| exceeds the Theorem's three terms, beliefs in the ball."""
    lhs = np.abs(run["u"] + np.einsum("tni,i->tn", run["m_star"], K[0]))
    rhs = (np.abs(run["u"] - run["u_raw"]) + op(K_d) * np.linalg.norm(run["m_hat"] - run["m_star"], axis=2)
           + op(K_d - K) * X_max)
    inside = (np.linalg.norm(run["m_hat"], axis=2) <= X_max) & (np.linalg.norm(run["m_star"], axis=2) <= X_max)
    return int(np.sum((lhs > rhs + 1e-12) & inside)), int(np.sum(inside))


def value_loss_table() -> dict[str, Any]:
    """Constants, simulated losses, the LQ loss identity and the bounds for each error channel."""
    P_dare, K = lqr_gain_discounted()
    K_printed = lqr_gain_as_printed()[1]
    true_gain, agent_gain = steady_kalman_gain(np.sqrt(Sigma_v[1, 1])), steady_kalman_gain(AGENT_SIGNAL_SD)
    optimal, idle = rollout(K, true_gain, None), rollout(K, true_gain, None, idle=True)
    runs = {name: rollout((1 + d) * K, agent_gain if biased else true_gain, u) for name, (biased, d, u) in CHANNELS.items()}
    norms = [np.linalg.norm(r[k], axis=2).ravel() for r in (optimal, *runs.values()) for k in ("x", "m_hat", "m_star")]
    X_max = float(np.quantile(np.concatenate(norms), X_MAX_QUANTILE))
    U_max = (1 + DELTA_GAIN) * op(K) * X_max  # the action ball holds every controller's output on the state ball
    L_r, L_r_a, L_V = 2 * op(Q_cost) * X_max, 2 * op(R_cost) * U_max, 2 * op(P_dare) * X_max
    alpha_printed = op(A_dyn) + op(B_dyn) * op(K_printed)  # L_Q of the Proposition, printed constants only
    c_lq = float((R_cost + GAMMA * B_dyn.T @ P_dare @ B_dyn)[0, 0])
    rows = []
    for name, (_, d, u_safe) in CHANNELS.items():
        run, K_d = runs[name], (1 + d) * K
        L_kappa = op(K_d)  # Assumption (A3) is about the agent's controller kappa
        eps_b = float(np.max(np.linalg.norm(run["m_hat"] - run["m_star"], axis=2).mean(axis=1)))
        eps_Pi = 0.0 if u_safe is None else max(0.0, L_kappa * X_max - u_safe)  # bar eps_Pi = sup_b eps_Pi(b)
        eps_kappa = op(K_d - K) * X_max
        rest = L_r_a * (eps_Pi + eps_kappa)
        exo_printed = ((L_r + L_r_a * op(K_printed)) * eps_b + rest) / (1 - GAMMA)
        exo = ((L_r + L_r_a * L_kappa) * eps_b + rest) / (1 - GAMMA)
        # Extension: the exact modulus of the piecewise-linear closed loop m -> A m - B Pi(K m), its largest piece.
        alpha_loop = max(op(A_dyn - B_dyn @ K), op(A_dyn - B_dyn @ K_d), op(A_dyn) if eps_Pi > 0 else 0.0)
        drift = op(B_dyn) * (eps_Pi + eps_kappa + L_kappa * eps_b)  # L_Q^a (...) with eps_drift = 0
        endo = {a: exo + GAMMA * L_V * drift / ((1 - GAMMA) * (1 - GAMMA * a)) if GAMMA * a < 1 else np.inf
                for a in (alpha_printed, alpha_loop)}
        gap = optimal["value"] - run["value"]
        # Extension: in LQ the exact loss is E sum_t gamma^t (R + gamma B'PB) (u_t - kappa*(b*_t))^2.
        action_gap = run["u"] + np.einsum("tni,i->tn", run["m_star"], K[0])
        identity = float(np.mean(np.sum(GAMMA ** np.arange(HORIZON)[:, None] * c_lq * action_gap**2, axis=0)))
        bad, checked = separation_violations(run, K, K_d, X_max)
        rows.append({"channel": name, "loss": float(gap.mean()), "loss_se": float(gap.std(ddof=1) / np.sqrt(N_PATHS)),
                     "identity": identity, "eps_b": eps_b, "eps_Pi": eps_Pi, "eps_kappa": eps_kappa,
                     "L_kappa": L_kappa, "exo_bound_as_printed": exo_printed, "exo_bound": exo,
                     "endo_printed": endo[alpha_printed], "alpha_loop": alpha_loop, "endo_loop": endo[alpha_loop],
                     "separation_violations": bad, "separation_checked": checked})
    return {"X_max": X_max, "U_max": U_max, "L_r": L_r, "L_r_a": L_r_a, "L_V": L_V, "K": K, "K_printed": K_printed,
            "alpha_printed": alpha_printed, "V_star": float(optimal["value"].mean()),
            "idle_loss": float((optimal["value"] - idle["value"]).mean()), "rows": rows}


def coverage(table: dict[str, Any]) -> dict[str, list[str]]:
    """Which bounds cover the simulated loss, and which stay below the loss of doing nothing."""
    out: dict[str, list[str]] = {}
    for key in ("exo_bound_as_printed", "exo_bound", "endo_printed", "endo_loop"):
        finite = [r for r in table["rows"] if np.isfinite(r[key])]
        out[f"{key}_covers"] = [r["channel"] for r in finite if r[key] >= r["loss"]]
        out[f"{key}_below_idle_loss"] = [r["channel"] for r in finite if r[key] < table["idle_loss"]]
    return out


def vacuity_sentence(table: dict[str, Any]) -> str:
    """The verdict on the licensed bound against the loss of doing nothing, derived from the computed ratios."""
    ratios = [r["endo_loop"] / table["idle_loss"] for r in table["rows"]]
    n, k = len(ratios), sum(ratio >= 1 for ratio in ratios)
    count = "all four" if k == n == 4 else f"{k} of {n}"
    finite = [ratio for ratio in ratios if np.isfinite(ratio)]
    spread = f"{min(finite):.3g}x to {max(finite):.3g}x" if finite else "no finite bound"
    if len(finite) < n:
        spread += f", {n - len(finite)} infinite"
    return (f"On this toy model, at the error sizes used, the bound the hypotheses license is vacuous in {count} channels"
            f" (bound / loss of doing nothing ({table['idle_loss']:.1f}): {spread}).")


def main() -> None:
    """Print the constants, the per-channel table and the verdict on vacuity."""
    t = value_loss_table()
    print(f"K_lqr discounted (used) {np.round(t['K'][0], 4)}  as printed (undiscounted DARE) {np.round(t['K_printed'][0], 4)}")
    print(f"X_max={t['X_max']:.3f}  U_max={t['U_max']:.3f}  L_r={t['L_r']:.3f}  L_r^a={t['L_r_a']:.3f}  L_V={t['L_V']:.3f}"
          f"  |V*|={abs(t['V_star']):.3f}  loss of doing nothing={t['idle_loss']:.3f}")
    print(f"{'channel':16s} {'loss':>13s} {'identity':>8s} {'eps_b':>6s} {'eps_Pi':>6s} {'eps_k':>6s} {'exo printed':>11s}"
          f" {'exo corr.':>9s} {'g*alpha':>7s} {'endo bound':>10s}  separation violations")
    for r in t["rows"]:
        endo = f"{r['endo_loop']:10.1f}" if np.isfinite(r["endo_loop"]) else f"{'n/a':>10s}"
        print(f"{r['channel']:16s} {r['loss']:7.3f}+-{r['loss_se']:.3f} {r['identity']:8.3f} {r['eps_b']:6.3f}"
              f" {r['eps_Pi']:6.3f} {r['eps_kappa']:6.3f} {r['exo_bound_as_printed']:11.2f} {r['exo_bound']:9.2f}"
              f" {GAMMA * r['alpha_loop']:7.3f} {endo}  {r['separation_violations']} of {r['separation_checked']:,}")
    c, n = coverage(t), len(t["rows"])
    print(f"B != 0, so the hypotheses license at most the endogenous bound, on the truncated ball. The exogenous bound as"
          f" printed covers the loss in {len(c['exo_bound_as_printed_covers'])}/{n} but is not licensed.")
    print(f"With the printed L_Q the endogenous bound gives no certificate (gamma L_Q = {GAMMA * t['alpha_printed']:.2f}"
          " >= 1); the column uses the closed-loop modulus (extension).")
    print(vacuity_sentence(t))


if __name__ == "__main__":
    main()
