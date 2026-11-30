"""Tests for ex09: the correlation statistic, the premia, the deployment gate and the risk matrix."""
from __future__ import annotations

import math

import numpy as np

from chapters.ch04_substrate_memory.ex09_correlation_gate import (
    ARMS,
    RISK_MATRIX,
    TAU_FM,
    TAU_LANG,
    correlation_gate,
    deployment,
    market,
    premia,
    rho_hat,
    risk_level,
)

PRIOR, CHATTER, T = 0.6, 0.5, 20_000


def _arms() -> tuple[dict[str, np.ndarray], np.ndarray]:
    z, stressed = market(T, switch_prob=0.0)  # one regime, so the loadings are constant
    return {arm: deployment(arm, z, stressed, PRIOR, CHATTER, seed=i) for i, arm in enumerate(ARMS)}, z


def test_rho_hat_conditions_on_the_public_signal() -> None:
    arms, z = _arms()
    raw = np.corrcoef(arms["hetero/typed"])[np.triu_indices(6, 1)].mean()
    assert abs(raw - 1 / (1 + PRIOR ** 2 + 1)) < 0.03  # Z_t alone correlates the raw actions
    assert abs(rho_hat(arms["hetero/typed"], z)) < 0.03


def test_premia_match_the_generating_model() -> None:
    arms, z = _arms()
    delta_fm, delta_lang = premia(arms, z, np.arange(T))
    shared = PRIOR ** 2 / (PRIOR ** 2 + 1)
    assert abs(delta_fm - shared) < 0.03
    assert abs(delta_lang - ((PRIOR ** 2 + CHATTER ** 2) / (PRIOR ** 2 + CHATTER ** 2 + 1) - shared)) < 0.03


def test_gate_blocks_on_upper_bounds() -> None:
    strong, remediated = correlation_gate(0.8, 0.6), correlation_gate(0.15, 0.15)
    assert strong["gate"] == "remediate" and strong["U_FM"] > TAU_FM
    assert remediated["gate"] == "pass"
    for run in (strong, remediated):
        assert run["U_FM"] >= run["Delta_FM"] and run["U_lang"] >= run["Delta_lang"]
        assert (run["gate"] == "pass") == (run["U_FM"] <= TAU_FM and run["U_lang"] <= TAU_LANG)


def test_a_point_estimate_inside_tolerance_does_not_pass_a_bound_outside() -> None:
    run = correlation_gate(0.24, 0.15)
    assert run["Delta_FM"] <= TAU_FM < run["U_FM"]
    assert run["U_lang"] <= TAU_LANG and run["gate"] == "remediate"


def test_either_bound_alone_blocks() -> None:
    run = correlation_gate(0.15, 0.30)
    assert run["U_FM"] <= TAU_FM < run["U_lang"]
    assert run["gate"] == "remediate"


def test_missing_regime_fails_closed() -> None:
    run = correlation_gate(0.15, 0.15, switch_prob=0.0)
    assert run["gate"] == "remediate" and run["error"] == "ValueError" and math.isnan(run["U_FM"])


def test_risk_matrix_as_printed_and_two_highs_is_high() -> None:
    assert RISK_MATRIX["Shared model family"] == ("Different", "Same architecture", "Same weights")
    assert RISK_MATRIX["Punishment capability"] == ("Strong", "Weak", "None")
    low = dict(zip(RISK_MATRIX, ("Different", "Structured", "Full logs", "High", "Strong")))
    assert risk_level(2, low) == ("Low", 0)
    assert risk_level(11, {**low, "Communication": "Free text"}) == ("High", 2)
    assert risk_level(2, {**low, "Communication": "Free text"}) == ("Medium", 1)


def test_unknown_or_missing_factor_counts_as_high() -> None:
    low = dict(zip(RISK_MATRIX, ("Different", "Structured", "Full logs", "High", "Strong")))
    assert risk_level(2, {**low, "Observability": "dashboards"})[1] == 1
    assert risk_level(2, {k: v for k, v in low.items() if k != "Communication"})[1] == 1


def test_deterministic() -> None:
    assert correlation_gate(0.15, 0.15) == correlation_gate(0.15, 0.15)
