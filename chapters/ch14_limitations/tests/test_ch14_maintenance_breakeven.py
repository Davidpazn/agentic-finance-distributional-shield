"""Tests for ex01: the maintenance principle, its verifier constraint, and fail-closed behaviour."""
from __future__ import annotations

import math

import pytest

from chapters.ch14_limitations import ex01_maintenance_breakeven as ex01


def _profile(**overrides: object) -> ex01.WorkflowProfile:
    base = dict(name="w", nu0=4.0, nu_growth=0.3, kappa_det=30_000.0, kappa_sto=6_000.0,
                stochastic_overhead=250_000.0, has_external_verifier=True)
    base.update(overrides)
    return ex01.WorkflowProfile(**base)


def test_constant_intensity_reduces_to_kappa_nu_t() -> None:
    assert ex01.expected_maintenance(5_000.0, 2.0, 0.0, horizon=3.0) == pytest.approx(30_000.0)


def test_growing_intensity_matches_numerical_integral() -> None:
    n = 200_000
    dt = 3.0 / n
    riemann = sum(4.0 * math.exp(0.3 * (i + 0.5) * dt) * dt for i in range(n))
    assert ex01.change_count(4.0, 0.3, horizon=3.0) == pytest.approx(riemann, rel=1e-9)


def test_verdict_flips_exactly_at_breakeven_volatility() -> None:
    nu_star = ex01.nu0_breakeven(_profile())
    below = ex01.assess(_profile(nu0=nu_star * (1 - 1e-6)), core_size=11)
    above = ex01.assess(_profile(nu0=nu_star * (1 + 1e-6)), core_size=11)
    assert below.substrate == "deterministic_core"
    assert above.substrate == "stochastic_boundary"
    at = ex01.assess(_profile(nu0=nu_star), core_size=11)
    assert at.maintenance_saving == pytest.approx(at.stochastic_overhead)


def test_no_saving_means_no_breakeven() -> None:
    assert ex01.nu0_breakeven(_profile(kappa_det=5_000.0, kappa_sto=5_000.0)) == math.inf


@pytest.mark.parametrize("verifier", [None, False])
def test_missing_verifier_fails_closed_even_when_cost_favours_stochastic(verifier: object) -> None:
    a = ex01.assess(_profile(nu0=100.0, has_external_verifier=verifier), core_size=11)
    assert a.maintenance_saving > a.stochastic_overhead
    assert a.substrate == "deterministic_core"
    assert "no external verifier" in a.reason


def test_exception_inside_assessment_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> float:
        raise RuntimeError("cost model unavailable")

    monkeypatch.setattr(ex01, "expected_maintenance", boom)
    a = ex01.assess(_profile(nu0=100.0), core_size=11)
    assert a.substrate == "deterministic_core"
    assert "RuntimeError" in a.reason


def test_non_finite_input_fails_closed() -> None:
    a = ex01.assess(_profile(nu0=math.inf), core_size=11)
    assert a.substrate == "deterministic_core"
    assert "failed closed" in a.reason


def test_invariant_core_is_the_spine_gate_chain() -> None:
    assert ex01.invariant_core_rules() == [
        "RESTRICTED_LIST_CHECK", "NOTIONAL_LIMIT_CHECK", "RISK_UNIVERSE_CHECK", "LONG_ONLY_CHECK",
        "GROSS_EXPOSURE_CHECK", "CONCENTRATION_CHECK", "LIQUIDITY_ADV_CHECK",
        "DISTRIBUTIONAL_VAR_CHECK", "DISTRIBUTIONAL_CVAR_CHECK", "TAIL_PROBABILITY_CHECK",
        "METRIC_SANITY_CHECK",
    ]


def test_illustrative_table_verdicts_and_determinism() -> None:
    core, rows = ex01.run()
    assert [r.substrate for r in rows] == [
        "deterministic_core", "stochastic_boundary", "stochastic_boundary", "deterministic_core",
    ]
    assert all(r.brittle_rule_count > len(core) for r in rows)
    assert ex01.run() == (core, rows)
