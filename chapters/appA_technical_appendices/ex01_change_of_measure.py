"""Appendix A, Change of Measure: Definition (Radon-Nikodym derivative) and Theorem (Girsanov theorem, scalar form).

Real-world (P) terminal values reweighted by Z_T price a call at its Black-Scholes value, while the
unweighted P-expectation (the forecasting object) is a different number. Girsanov is checked through
the mean and variance of W~_T at maturity, with constant theta.
Run: python -m chapters.appA_technical_appendices.ex01_change_of_measure
"""
from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import norm

SEED = 20260131  # the execution-spine seed, reused so every example shares one
# illustrative, not from the text
N_PATHS = 200_000
TOLERANCE_SE = 4.0  # a check passes when |computed - theory| <= 4 Monte Carlo standard errors


class GBMMarket(BaseModel):
    """Black-Scholes market dS_t/S_t = mu dt + sigma dW_t with a constant short rate r."""

    model_config = {"extra": "forbid", "frozen": True}

    # illustrative, not from the text
    s0: float = Field(default=100.0, gt=0.0)
    mu: float = 0.08
    r: float = 0.03
    sigma: float = Field(default=0.20, gt=0.0)
    maturity: float = Field(default=1.0, gt=0.0)
    strike: float = Field(default=100.0, gt=0.0)


class MeasureCheck(BaseModel):
    """One Monte Carlo estimate next to the value the theory predicts."""

    model_config = {"extra": "forbid"}

    quantity: str
    theory: float
    computed: float
    std_error: float

    @property
    def z_score(self) -> float:
        return (self.computed - self.theory) / self.std_error


def market_price_of_risk(market: GBMMarket) -> float:
    """theta = (mu - r) / sigma, the drift Girsanov removes."""
    return (market.mu - market.r) / market.sigma


def radon_nikodym(w_T: np.ndarray, theta: float, maturity: float) -> np.ndarray:
    """Z_T = exp(-int theta dW - 1/2 int theta^2 ds); constant theta satisfies Novikov trivially."""
    return np.exp(-theta * w_T - 0.5 * theta**2 * maturity)


def black_scholes_call(market: GBMMarket) -> float:
    """Closed-form call price: the risk-neutral benchmark the reweighted estimate must hit."""
    vol_t = market.sigma * math.sqrt(market.maturity)
    d1 = (math.log(market.s0 / market.strike) + (market.r + 0.5 * market.sigma**2) * market.maturity) / vol_t
    d2 = d1 - vol_t
    return market.s0 * norm.cdf(d1) - market.strike * math.exp(-market.r * market.maturity) * norm.cdf(d2)


def forecasting_call(market: GBMMarket) -> float:
    """e^{-rT} E_P[(S_T - K)^+] = e^{(mu - r)T} times the Black-Scholes formula evaluated at rate mu."""
    return black_scholes_call(market.model_copy(update={"r": market.mu})) * math.exp(
        (market.mu - market.r) * market.maturity)


def _estimate(quantity: str, theory: float, sample: np.ndarray) -> MeasureCheck:
    return MeasureCheck(
        quantity=quantity,
        theory=theory,
        computed=float(sample.mean()),
        std_error=float(sample.std(ddof=1) / math.sqrt(sample.size)),
    )


def change_of_measure_checks(
    market: GBMMarket = GBMMarket(), n_paths: int = N_PATHS, seed: int = SEED
) -> list[MeasureCheck]:
    """Simulate W_T under P once and test each claim of the definition and the theorem on it."""
    rng = np.random.default_rng(seed)
    T = market.maturity
    w_T = rng.standard_normal(n_paths) * math.sqrt(T)
    s_T = market.s0 * np.exp((market.mu - 0.5 * market.sigma**2) * T + market.sigma * w_T)
    theta = market_price_of_risk(market)
    z_T = radon_nikodym(w_T, theta, T)
    w_tilde_T = w_T + theta * T  # W~_t = W_t + int_0^t theta_s ds
    discount = math.exp(-market.r * T)
    payoff = np.maximum(s_T - market.strike, 0.0)
    bs_price = black_scholes_call(market)
    return [
        _estimate("E_P[Z_T]", 1.0, z_T),
        _estimate("E_Q[W~_T] = E_P[Z_T W~_T]", 0.0, z_T * w_tilde_T),
        _estimate("Var_Q[W~_T] = E_P[Z_T W~_T^2]", T, z_T * w_tilde_T**2),
        _estimate("E_Q[e^{-rT} S_T]", market.s0, z_T * discount * s_T),
        _estimate("call, pricing object e^{-rT} E_P[Z_T (S_T-K)^+]", bs_price, z_T * discount * payoff),
        _estimate("call, forecasting object e^{-rT} E_P[(S_T-K)^+]", forecasting_call(market), discount * payoff),
    ]


def main() -> None:
    market = GBMMarket()
    print(f"GBM market: S0={market.s0:g} mu={market.mu:g} r={market.r:g} sigma={market.sigma:g} "
          f"T={market.maturity:g} K={market.strike:g} | theta={market_price_of_risk(market):.4f} "
          f"| paths={N_PATHS:,} seed={SEED}")
    print()
    print(f"{'quantity':<52} {'theory':>9} {'computed':>9} {'std err':>8} {'z':>7}")
    for check in change_of_measure_checks(market):
        print(f"{check.quantity:<52} {check.theory:>9.4f} {check.computed:>9.4f} "
              f"{check.std_error:>8.4f} {check.z_score:>7.2f}")
    price, forecast = black_scholes_call(market), forecasting_call(market)
    print(f"\nPricing object (Black-Scholes) {price:.4f} vs forecasting object {forecast:.4f}: using P instead "
          f"of Q overprices the call by {forecast - price:.4f} ({forecast / price - 1:.0%}), the risk premium mu - r.")


if __name__ == "__main__":
    main()
