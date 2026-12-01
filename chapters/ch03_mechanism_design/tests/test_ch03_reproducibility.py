"""Tests for ex04: (epsilon, delta)-reproducibility of the shield and of a temperature-0 mock LLM."""
from __future__ import annotations

import math

import pytest

from chapters.ch03_mechanism_design import ex04_reproducibility as ex


@pytest.fixture(scope="module")
def table() -> dict[tuple[str, float], ex.Repro]:
    return {(r.system, r.epsilon): r for r in ex.reproducibility_table()}


def test_logits_tie_exactly_but_kernels_break_the_tie_in_opposite_directions():
    assert math.fsum(ex.W_FIRST["BUY"]) == math.fsum(ex.W_FIRST["SELL"])
    mock = ex.MockGreedyLLM()
    assert mock.decode("left-to-right") == "BUY 250k AAPL"
    assert mock.decode("right-to-left") == "SELL 100k TSLA"
    assert ex.decide("BUY 250k AAPL") == ex.decide("SELL 100k TSLA") == "allow"


def test_a_true_margin_of_two_ulps_removes_the_flip():
    assert ex.flip_free_margin() == 2e-16
    for margin in (2e-16, -2e-16):
        mock = ex.MockGreedyLLM(margin)
        assert mock.decode("left-to-right") == mock.decode("right-to-left")


def test_deterministic_system_is_zero_zero_reproducible(table):
    pinned = table[("shield (verdict, VaR95), pinned seed, at limit", 0.0)]
    assert pinned.k == 0 and pinned.certified
    assert pinned.upper == pytest.approx(1 - 0.025 ** (1 / 200), abs=1e-6)  # 0.01828
    edge = (ex.NEAR_LIMIT_SYMBOL, ex.exact_limit_notional())
    assert ex.shield_run(*edge, ex.DEFAULT_SEED) == ex.shield_run(*edge, ex.DEFAULT_SEED)  # two fresh runs


def test_certification_uses_the_upper_clopper_pearson_bound():
    omegas = [w for i in range(200) for w in ((i, i + 1000) if i < 5 else (i, i))]
    r = ex.estimate("synthetic, 5 of 200 pairs differ", lambda w: w, ex.categorical, 0.0, omegas)
    assert (r.k, r.n) == (5, 200)
    assert r.upper == pytest.approx(0.0574, abs=5e-4)
    assert ex.clopper_pearson(5, 200)[0] < ex.DELTA  # the lower bound would wrongly certify
    assert not r.certified
    one_pair = [w for i in range(200) for w in ((i, i + 1000) if i == 0 else (i, i))]
    one = ex.estimate("synthetic, 1 of 200 pairs differs", lambda w: w, ex.categorical, 0.0, one_pair)
    assert (one.k, one.n) == (1, 200) and one.upper == pytest.approx(0.0275, abs=5e-4) and one.certified


def test_stochastic_systems_are_not_zero_zero_reproducible(table):
    for system in ("mock LLM, T=0, kernel varies, exact tie", "mock LLM, T=1, kernel fixed",
                   "shield verdict, fresh seed, at limit"):
        row = table[(system, 0.0)]
        assert row.k > 0 and not row.certified
    assert table[("shield VaR95, fresh seed, far", 0.0)].k == ex.PAIRS


def test_far_from_a_limit_the_fresh_seed_verdict_and_var_are_reproducible(table):
    assert table[("shield verdict, fresh seed, far", 0.0)].k == 0
    assert table[("shield VaR95, fresh seed, far", ex.VAR_EPSILON)].certified


def test_exact_limit_is_where_the_gaussian_var_reaches_the_limit():
    x = ex.exact_limit_notional()
    w = [ex.PORTFOLIO.current_exposure.get(s, 0.0) for s in ex.PORTFOLIO.symbols]
    w[ex.PORTFOLIO.symbols.index(ex.NEAR_LIMIT_SYMBOL)] += x
    variance = sum(w[i] * ex.PORTFOLIO.covariance_matrix[i][j] * w[j] for i in range(len(w)) for j in range(len(w)))
    assert ex.norm.ppf(0.95) * math.sqrt(variance) == pytest.approx(ex.core_policy().max_var_95)


@pytest.mark.parametrize("text, failure", [
    ("<eos>", "reject (failed closed on ValueError)"),
    ("BUY lots AAPL", "reject (failed closed on ValueError)"),
    ("HOLD 250k AAPL", "reject (failed closed on ValidationError)"),
])
def test_unparseable_decoder_output_fails_closed(text, failure):
    assert ex.decide(text) == failure


def test_deterministic(table):
    ex.shield_run_cached.cache_clear()
    assert list(table.values()) == ex.reproducibility_table()
