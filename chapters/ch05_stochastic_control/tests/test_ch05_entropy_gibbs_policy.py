"""Tests for ex07: the Gibbs variational principle behind Theorem (Entropy-regularized verification)."""
from __future__ import annotations

import numpy as np
import pytest

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters.ch05_stochastic_control import ex07_entropy_gibbs_policy as ex

N_SIMS = 5_000


@pytest.fixture(scope="module")
def m() -> np.ndarray:
    return ex.admissible_reference(make_base_portfolio(), n_simulations=N_SIMS)


def test_reference_measure_sits_on_the_admissible_sizes(m: np.ndarray) -> None:
    assert ex.GRID[m > 0].max() == 475_000.0  # 45% of 2.5M minus the 650k AAPL exposure
    np.testing.assert_allclose(m[m > 0], 1.0 / np.sum(m > 0))


def test_gibbs_policy_attains_the_log_integral(m: np.ndarray) -> None:
    for row in ex.tau_sweep(m):
        assert row["identity_residual"] < 1e-8
        assert row["gap_to_best_random"] >= 0.0
        assert row["p_inadmissible"] == 0.0
    h = ex.score(ex.GRID)
    pi, value = ex.gibbs_policy(h, m, 50.0)
    rng = np.random.default_rng(0)
    for eps in (1e-4, 1e-2, 0.5):  # moving toward any other policy on supp(m) lowers the regularised value
        for _ in range(50):
            q = np.zeros(len(m))
            q[m > 0] = rng.dirichlet(np.ones(int(np.sum(m > 0))))
            assert ex.regularised_value((1 - eps) * pi + eps * q, h, m, 50.0) <= value + 1e-9


def test_temperature_limits(m: np.ndarray) -> None:
    rows = {r["tau"]: r for r in ex.tau_sweep(m)}
    assert rows[1.0]["mean_size"] == pytest.approx(475_000.0, rel=1e-3)  # best admissible, not 666,667
    assert rows[1e4]["tv_to_m"] < 0.01
    assert rows[1e4]["mean_size"] == pytest.approx(float(ex.GRID[m > 0].mean()), rel=0.02)


def test_inadmissible_mass_gets_minus_infinity(m: np.ndarray) -> None:
    leaky = np.where(ex.GRID == 500_000.0, 0.01, 0.0) + 0.99 * m
    assert ex.kl(leaky, m) == float("inf")
    assert ex.regularised_value(leaky, ex.score(ex.GRID), m, 50.0) == float("-inf")


def test_fail_closed_reference_measure() -> None:
    class FlakyShield(DistributionalRiskShield):
        def evaluate(self, proposal, portfolio_state):  # type: ignore[override]
            if proposal.notional_value > 200_000:
                raise TimeoutError("risk engine timed out")
            return super().evaluate(proposal, portfolio_state)

    class DeadShield(DistributionalRiskShield):
        def evaluate(self, proposal, portfolio_state):  # type: ignore[override]
            raise TimeoutError("risk engine down")

    flaky = ex.admissible_reference(make_base_portfolio(), shield=FlakyShield(core_policy(), n_simulations=N_SIMS))
    assert ex.GRID[flaky > 0].max() == 200_000.0
    with pytest.raises(ValueError, match="no admissible action"):
        ex.admissible_reference(make_base_portfolio(), shield=DeadShield(core_policy()))


def test_draw_goes_through_the_shield_and_is_deterministic(m: np.ndarray) -> None:
    first = ex.sample_and_verify(m, n_simulations=N_SIMS)
    assert first == ex.sample_and_verify(m, n_simulations=N_SIMS)
    assert first[1] == "allow" and first[0] <= 475_000.0
    assert ex.tau_sweep(m) == ex.tau_sweep(m)
