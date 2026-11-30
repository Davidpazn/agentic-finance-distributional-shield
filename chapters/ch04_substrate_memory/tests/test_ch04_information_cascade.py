"""Tests for ex10: the cascade probability, the printed bound, and sealed submissions."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch04_substrate_memory.ex10_information_cascade import (
    ACCURACIES,
    N_ANALYSTS,
    bound_rows,
    cascade_bound_as_printed,
    cascade_probability_bhw,
    protocol_rows,
    simulate,
)

MC_TOL = 0.01  # 40,000 sequences: binomial standard error below 0.0025


def test_simulation_matches_bhw_not_the_printed_expression() -> None:
    for row in bound_rows():
        assert abs(row["simulated"] - row["BHW"]) < MC_TOL
    mismatched = [r for r in bound_rows() if abs(r["simulated"] - r["text_as_printed"]) > 0.1]
    assert len(mismatched) > len(bound_rows()) // 2


def test_printed_expression_is_not_a_lower_bound_at_k_equal_one() -> None:
    for p in ACCURACIES:
        assert cascade_probability_bhw(p, 1) == 0.0
        assert cascade_bound_as_printed(p, 1) == pytest.approx(p * (1 - p))


def test_printed_expression_holds_as_a_loose_bound_from_k_equal_two() -> None:
    for p in ACCURACIES:
        for k in range(2, 30):
            assert cascade_bound_as_printed(p, k) <= cascade_probability_bhw(p, k)


def test_comparative_statics_in_signal_accuracy() -> None:
    for k in (2, 4, 10):
        bhw = [cascade_probability_bhw(p, k) for p in ACCURACIES]
        printed = [cascade_bound_as_printed(p, k) for p in ACCURACIES]
        assert bhw == sorted(bhw)  # more accurate signals: earlier cascades
        assert printed == sorted(printed, reverse=True)  # the printed expression moves the other way


def test_wrong_cascade_rate_matches_bhw() -> None:
    p = 0.7
    expected = (p - 2) * (p - 1) / (2 * (1 - p + p * p)) * (1 - (p - p * p) ** (N_ANALYSTS // 2))
    assert abs(simulate(p, visible=True)["wrong_cascade"] - expected) < MC_TOL


def test_sealed_submissions_remove_cascades_and_improve_the_aggregate() -> None:
    visible, sealed = protocol_rows()
    assert visible["P(cascade)"] > 0.99 and sealed["P(cascade)"] == 0.0
    assert sealed["ignored own signal"] == 0.0
    assert sealed["majority correct"] > visible["majority correct"]


@pytest.mark.parametrize("p", [0.5, 0.3, 1.0])
def test_uninformative_accuracy_is_refused(p: float) -> None:
    with pytest.raises(ValueError):
        simulate(p, visible=True)


def test_deterministic() -> None:
    first, second = simulate(0.6, True, n_seq=2_000), simulate(0.6, True, n_seq=2_000)
    assert np.array_equal(first["formed_after"], second["formed_after"])
    assert first["wrong_cascade"] == second["wrong_cascade"]
