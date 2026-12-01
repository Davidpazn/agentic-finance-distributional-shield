"""One seed gives the same decisions, metrics and hashes whatever linear-algebra library numpy runs on.

Another BLAS/LAPACK build is simulated here: eigh and svd return vectors with flipped signs (eigh's eigenvalues
also off by rounding-level noise), and every Cholesky factor is scaled by (1 + 1e-14). CI on Linux found the
shield's draws and the portfolio state hash depending on exactly these differences; this test fails if either
comes back.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import build_packet, state_hash

REPLAY = Path(__file__).resolve().parents[1] / "harness" / "skills" / "replay-decision" / "scripts" / "replay_case.py"
TRADES = [ProposedAction(symbol=symbol, side="BUY", notional_value=notional, rationale="platform check")
          for symbol, notional in (("AAPL", 100_000.0), ("NVDA", 500_000.0), ("TSLA", 800_000.0))]


def decide() -> list[tuple[str, float, float]]:
    shield = DistributionalRiskShield(core_policy(), n_simulations=20_000, random_seed=20260131)
    decisions = [shield.evaluate(trade, make_base_portfolio()) for trade in TRADES]
    return [(d.status, d.distributional_report.var_95, d.distributional_report.cvar_95) for d in decisions]


BASELINE_STATE = state_hash(make_base_portfolio())
BASELINE_DECISIONS = decide()


@pytest.fixture
def other_build(monkeypatch):
    real_eigh, real_svd, real_cholesky = np.linalg.eigh, np.linalg.svd, np.linalg.cholesky
    signs = np.random.default_rng(1)

    def eigh(a, *args, **kwargs):
        values, vectors = real_eigh(a, *args, **kwargs)
        return values * (1 + 1e-15), vectors * signs.choice([-1.0, 1.0], size=vectors.shape[-1])

    def svd(a, *args, **kwargs):
        u, s, vh = real_svd(a, *args, **kwargs)
        flip = signs.choice([-1.0, 1.0], size=s.shape[-1])      # a pair of singular vectors may flip together
        return u * flip, s, vh * flip[:, None]

    monkeypatch.setattr(np.linalg, "eigh", eigh)
    monkeypatch.setattr(np.linalg, "svd", svd)
    monkeypatch.setattr(np.linalg, "cholesky", lambda a, *args, **kwargs: real_cholesky(a, *args, **kwargs) * (1 + 1e-14))


def test_the_state_hash_does_not_depend_on_the_eigen_decomposition(other_build):
    assert state_hash(make_base_portfolio()) == BASELINE_STATE


def test_the_shield_decides_the_same_and_its_figures_agree_to_rounding(other_build):
    for (status, var, cvar), (base_status, base_var, base_cvar) in zip(decide(), BASELINE_DECISIONS):
        assert status == base_status
        assert var == pytest.approx(base_var, rel=1e-9) and cvar == pytest.approx(base_cvar, rel=1e-9)


def test_every_logged_case_replays_on_another_build(other_build):
    spec = importlib.util.spec_from_file_location("replay_case", REPLAY)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    for case in build_packet():
        result = replay.replay(case.case_id)
        assert result["reproduced"] is True and all(result["matches"].values()), (case.case_id, result["matches"])
