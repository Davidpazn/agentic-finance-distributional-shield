"""Chapter 11, Worked Example: Environment Specification and Three Regimes.

The liquidation environment shared by the execution examples: sell X0 = 100,000
shares over N = 78 five-minute intervals, arithmetic Brownian price, temporary
impact eta v/V, Regimes 1-3, and the projection onto A_safe. Time is in intervals.
Run: python -m chapters.ch11_benchmarks_deployment.execution_env
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
from pydantic import BaseModel

from .ex01_classical_priors import ac_kappa, ac_schedule

X0, N_INTERVALS = 100_000.0, 78
SIGMA_ANNUAL, S0 = 0.30, 100.0
SIGMA = SIGMA_ANNUAL * S0 / math.sqrt(252 * 78)
SIGMA_TEXT = 0.214

# Illustrative, not from the text: liquidity, impact, risk aversion, caps, signal dynamics.
V0 = 128_000.0
ETA = 2.5
LAMBDA = 3e-7
V_BAR = 0.10 * V0
VOL_PHI, VOL_SIGMA, VOL_OBS_SIGMA = 0.8, 0.3, 0.1
RHO, SIGMA_ALPHA = 0.98, 0.03
TILT_ALPHA, TILT_VOLUME = 1.0, 1.0

ETA_AC = ETA / V0  # AC's per-share coefficient: eta (per unit participation) over V0
KAPPA = ac_kappa(LAMBDA, SIGMA, ETA_AC)


class Market(BaseModel):
    """One regime or stress scenario of the worked environment."""

    model_config = {"extra": "forbid", "frozen": True}

    name: str
    sigma: float = SIGMA
    v0: float = V0
    eta: float = ETA
    stochastic_volume: bool = False
    alpha: bool = False
    rho: float = RHO
    sigma_alpha: float = SIGMA_ALPHA
    alpha0_mean: float = 0.0
    alpha_sign: float = 1.0


REGIME_1 = Market(name="Regime 1: baseline")
REGIME_2 = Market(name="Regime 2: stochastic liquidity", stochastic_volume=True)
REGIME_3 = Market(name="Regime 3: alpha + stochastic liquidity", stochastic_volume=True, alpha=True)


@dataclass(frozen=True)
class Belief:
    """b_t for every episode: filtered alpha, log volume, and the alpha posterior s.d. (u_t)."""

    alpha_hat: np.ndarray
    log_v_hat: np.ndarray
    alpha_sd: np.ndarray


class BeliefFilter(Protocol):
    """rho_phi: the belief stage. `prior` gives b_0; `step` consumes o_t after action v_t."""

    def prior(self, m: int) -> Belief: ...
    def step(self, belief: Belief, v: np.ndarray, d_price: np.ndarray, log_v_obs: np.ndarray) -> Belief: ...


class ExecutionPolicy(Protocol):
    """pi_theta: proposed shares to sell in interval k, before projection onto A_safe."""

    def propose(self, k: int, q: np.ndarray, belief: Belief) -> np.ndarray: ...


class IdentityFilter:
    """The Regime 1 filter: constant parameters, nothing to estimate."""

    def prior(self, m: int) -> Belief:
        """b_0 = (0, log V0, 0) for every episode."""
        return Belief(np.zeros(m), np.full(m, math.log(V0)), np.zeros(m))

    def step(self, belief: Belief, v: np.ndarray, d_price: np.ndarray, log_v_obs: np.ndarray) -> Belief:
        """Ignore observations."""
        return belief


@dataclass(frozen=True)
class ACPolicy:
    """Almgren--Chriss, re-solved on the remaining inventory and horizon (time-consistent)."""

    kappa: float = KAPPA

    def propose(self, k: int, q: np.ndarray, belief: Belief) -> np.ndarray:
        """v_k = q_k - x*(1) on the remaining horizon N - k."""
        return q - ac_schedule(q, self.kappa, float(N_INTERVALS - k), 1.0)


@dataclass(frozen=True)
class TiltedACPolicy:
    """Deterministic stand-in for the PPO agent: AC scaled up when volume is high or alpha is adverse."""

    kappa: float = KAPPA
    tilt_alpha: float = TILT_ALPHA
    tilt_volume: float = TILT_VOLUME

    def propose(self, k: int, q: np.ndarray, belief: Belief) -> np.ndarray:
        """A seller accelerates when alpha_hat < 0 (price expected to fall) and when V_hat > V0."""
        tilt = np.exp(-self.tilt_alpha * belief.alpha_hat / SIGMA_ALPHA
                      + self.tilt_volume * (belief.log_v_hat - math.log(V0)))
        return ACPolicy(self.kappa).propose(k, q, belief) * tilt


def project_safe(v: np.ndarray, q: np.ndarray, k: int, v_bar: float = V_BAR,
                 participation_cap: Optional[np.ndarray] = None) -> np.ndarray:
    """Pi_{A_safe}: 0 <= v_k <= v_bar, v_k <= q_k, q_T = 0 kept reachable; non-finite -> minimum trade.

    Extension: an optional participation cap (F2), set on forecast volume and ranked below q_T = 0;
    the reachability bound ignores it, so late trades can be forced above it.
    """
    lower = np.maximum(0.0, q - v_bar * (N_INTERVALS - k - 1))
    upper = np.minimum(v_bar, q)
    if participation_cap is not None:
        upper = np.maximum(lower, np.minimum(upper, participation_cap))
    return np.clip(np.where(np.isfinite(v), v, lower), lower, upper)


@dataclass(frozen=True)
class Episodes:
    """M simulated liquidations: q and price are (M, N + 1); is_bps and escalated are (M,); the rest (M, N)."""

    proposed: np.ndarray
    v: np.ndarray
    q: np.ndarray
    price: np.ndarray
    volume: np.ndarray
    alpha: np.ndarray
    xi: np.ndarray
    alpha_hat: np.ndarray
    log_v_hat: np.ndarray
    is_bps: np.ndarray
    escalated: np.ndarray  # a cap change made q_T = 0 unreachable: the fail-closed route


def market_paths(market: Market, m: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """Exogenous paths (log V, alpha, xi, volume-observation noise); action-independent."""
    n, log_v0, vol_shock = N_INTERVALS, math.log(market.v0), VOL_SIGMA * math.sqrt(1 - VOL_PHI**2)
    e_v, e_a, xi, e_o = (rng.standard_normal((m, n)) for _ in range(4))
    log_v, alpha = np.full((m, n), log_v0), np.zeros((m, n))
    if market.stochastic_volume:
        log_v[:, 0] += VOL_SIGMA * e_v[:, 0]
        for k in range(1, n):
            log_v[:, k] = log_v0 + VOL_PHI * (log_v[:, k - 1] - log_v0) + vol_shock * e_v[:, k]
    if market.alpha:
        alpha[:, 0] = market.alpha0_mean + market.sigma_alpha * e_a[:, 0]
        for k in range(1, n):  # alpha_{t+1} = rho alpha_t + eps_t, eps_t ~ N(0, sigma_alpha^2 (1 - rho^2))
            alpha[:, k] = market.rho * alpha[:, k - 1] + market.sigma_alpha * math.sqrt(1 - market.rho**2) * e_a[:, k]
    return log_v, market.alpha_sign * alpha, xi, log_v + VOL_OBS_SIGMA * e_o


def simulate(policy: ExecutionPolicy, market: Market, m: int, seed: int, belief_filter: Optional[BeliefFilter] = None,
             participation: Optional[float] = None, v_bar: Optional[np.ndarray] = None) -> Episodes:
    """Run M liquidations on common random numbers; `v_bar` is the cap prevailing in each interval (default V_BAR)."""
    log_v, alpha, xi, log_v_obs = market_paths(market, m, np.random.default_rng(seed))
    volume = np.exp(log_v)
    flt = belief_filter if belief_filter is not None else IdentityFilter()
    belief = flt.prior(m)
    n = N_INTERVALS
    proposed, v, alpha_hat, log_v_hat = (np.zeros((m, n)) for _ in range(4))
    q, price = np.full((m, n + 1), X0), np.full((m, n + 1), S0)
    cash, escalated = np.zeros(m), np.zeros(m, dtype=bool)
    for k in range(n):
        alpha_hat[:, k], log_v_hat[:, k] = belief.alpha_hat, belief.log_v_hat
        proposed[:, k] = policy.propose(k, q[:, k], belief)
        cap = None if participation is None else participation * np.exp(belief.log_v_hat)
        cap_k = V_BAR if v_bar is None else float(v_bar[k])
        escalated |= q[:, k] > cap_k * (n - k) + 1e-6
        v[:, k] = project_safe(proposed[:, k], q[:, k], k, v_bar=cap_k, participation_cap=cap)
        impact = market.eta * v[:, k] / volume[:, k]
        cash += v[:, k] * (price[:, k] - impact)  # S~_k = S_k - eta v_k / V_k
        d_price = market.sigma * xi[:, k] + (alpha[:, k] - impact if market.alpha else 0.0)  # Delta S_t, Regime 3
        price[:, k + 1] = price[:, k] + d_price
        q[:, k + 1] = q[:, k] - v[:, k]
        belief = flt.step(belief, v[:, k], d_price, log_v_obs[:, k])
    is_bps = (X0 * S0 - cash) / (X0 * S0) * 1e4
    return Episodes(proposed, v, q, price, volume, alpha, xi, alpha_hat, log_v_hat, is_bps, escalated)


def expected_is_bps(v: np.ndarray, market: Market) -> float:
    """E[IS] of an open-loop schedule: eta E[1/V] sum(v^2), plus permanent impact and alpha drift in Regime 3."""
    inv_v = (math.exp(VOL_SIGMA**2 / 2) if market.stochastic_volume else 1.0) / market.v0  # lognormal E[1/V_k]
    q_after = X0 - np.cumsum(v)
    cost = market.eta * inv_v * np.sum(v**2 + (v * q_after if market.alpha else 0.0))
    if market.alpha:  # Delta S_j carries E[alpha_j] = alpha0_mean rho^j on the q_{j+1} shares still held
        cost -= np.sum(market.alpha_sign * market.alpha0_mean * market.rho ** np.arange(N_INTERVALS) * q_after)
    return float(cost / (X0 * S0) * 1e4)


def main() -> None:
    """Print the environment specification, text beside computed where the text gives a number."""
    print(f"sigma per interval: text {SIGMA_TEXT:.3f}, computed {SIGMA:.4f}; kappa T = {KAPPA * N_INTERVALS:.2f};"
          f" v_bar {V_BAR:,.0f} sh")
    for market in (REGIME_1, REGIME_2, REGIME_3):
        ep = simulate(ACPolicy(), market, 20_000, seed=7)
        se = ep.is_bps.std(ddof=1) / math.sqrt(len(ep.is_bps))
        print(f"{market.name:<40} AC IS: expected {expected_is_bps(ep.v[0], market):6.2f} bps, simulated "
              f"{ep.is_bps.mean():6.2f} +/- {se:.2f}, sd {ep.is_bps.std(ddof=1):6.2f}")


if __name__ == "__main__":
    main()
