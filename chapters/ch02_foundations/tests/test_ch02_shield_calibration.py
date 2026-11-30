"""Tests for ex11: Proposition (Shield calibration for one constraint), Proposition (Aggregate
reject-if-any shield: dependence-safe bounds) and the remarks on independence and model updates."""
from __future__ import annotations

from math import log

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from chapters.ch02_foundations import ex11_shield_calibration as ex11


@pytest.fixture(scope="module")
def labelled() -> dict[str, pd.DataFrame]:
    return {version: ex11.labelled(version) for version in ex11.PROPOSAL_LAWS}


def _hand_labels(r1: list[bool], r2: list[bool]) -> pd.DataFrame:
    """Two active constraints (the other two never fire), with V_j = R_j."""
    frame = {}
    names = list(ex11.CONSTRAINTS)
    for j, name in enumerate(names):
        column = r1 if j == 0 else r2 if j == 1 else [False] * len(r1)
        frame[f"V:{name}"] = frame[f"R:{name}"] = column
        frame[f"S:{name}"] = ["reject" if x else "allow" for x in column]
    return pd.DataFrame(frame)


def test_measured_precision_and_recall_match_the_proposition(labelled):
    for labels in labelled.values():
        table = ex11.calibration(labels)
        defined = table["precision"].notna()
        assert np.allclose(table.loc[defined, "precision"], table.loc[defined, "precision (Prop.)"], rtol=1e-12)
        assert np.allclose(table["recall"], table["recall (Prop.)"], rtol=1e-12)


def test_specification_gaps_show_up_as_recall_and_precision_losses(labelled):
    table = ex11.calibration(labelled["v1"]).set_index("constraint")
    assert table.loc["restricted list", "recall"] == 0.0  # stale list: high precision, dangerous recall
    assert table.loc["concentration", "precision"] < 1.0 and table.loc["concentration", "recall"] == 1.0  # buffer
    assert 0.0 < table.loc["liquidity (ADV)", "recall"] < 1.0  # stale ADV misses the band between the two
    assert table.loc["desk notional", ["precision", "recall"]].tolist() == [1.0, 1.0]


def test_frechet_bounds_are_the_printed_ones(labelled):
    for labels in labelled.values():
        agg = ex11.aggregate(labels)
        q = [labels[f"R:{n}"].mean() for n in ex11.CONSTRAINTS]
        pi = [labels[f"V:{n}"].mean() for n in ex11.CONSTRAINTS]
        assert (agg["R low"], agg["R high"]) == pytest.approx((max(q), min(1.0, sum(q))))
        assert (agg["V low"], agg["V high"]) == pytest.approx((max(pi), min(1.0, sum(pi))))
        assert agg["R low"] <= agg["P(R=1)"] <= agg["R high"] and agg["V low"] <= agg["P(V=1)"] <= agg["V high"]
        assert agg["P(all j correct)"] >= agg["1 - sum eps_j"] - 1e-12


def test_nested_events_attain_the_lower_bound_and_disjoint_events_the_upper():
    nested = ex11.aggregate(_hand_labels([True, False, False, False], [True, True, False, False]))
    assert nested["P(R=1)"] == nested["R low"] == 0.5
    disjoint = ex11.aggregate(_hand_labels([True, False, False, False], [False, True, False, False]))
    assert disjoint["P(R=1)"] == disjoint["R high"] == 0.5


def test_independence_is_only_a_diagnostic(labelled):
    v2 = ex11.aggregate(labelled["v2"])
    assert v2["R indep."] - v2["P(R=1)"] > 0.05  # correlated constraints: the product formula overstates


def test_refused_and_passed_counts_partition_the_proposals(labelled):
    agg = ex11.aggregate(labelled["v1"])
    assert agg["escalated"] >= 1
    assert agg["rejected"] + agg["escalated"] + agg["passed"] == ex11.N_LABELLED
    assert agg["P(R=1)"] * ex11.N_LABELLED == pytest.approx(agg["rejected"] + agg["escalated"])


def test_model_update_moves_base_rates_and_precision_but_recall_only_through_beta(labelled):
    v1, v2 = (ex11.calibration(labelled[v]).set_index("constraint") for v in ("v1", "v2"))
    assert (v2["pi_j"] > v1["pi_j"]).all()
    assert v2.loc["concentration", "precision"] != pytest.approx(v1.loc["concentration", "precision"], abs=0.05)
    for name in ("restricted list", "desk notional", "concentration"):  # beta_j unchanged, so recall unchanged
        assert v1.loc[name, "beta_j"] == v2.loc[name, "beta_j"] and v1.loc[name, "recall"] == v2.loc[name, "recall"]


def test_deterministic(labelled):
    assert ex11.labelled("v1").equals(labelled["v1"])


def test_liquidity_recall_figures_behind_the_model_update_erratum(labelled):
    # The sample has too few true violations to show movement; the size laws do.
    counts = {v: (int((lab["V:liquidity (ADV)"] & lab["R:liquidity (ADV)"]).sum()), int(lab["V:liquidity (ADV)"].sum()))
              for v, lab in labelled.items()}
    assert counts == {"v1": (2, 4), "v2": (11, 21)}
    # sizes are rounded to $10,000: a true violation is above 600k (>= 605k unrounded), a catch above 900k
    population = {v: norm.sf(log(905_000 / m) / sd) / norm.sf(log(605_000 / m) / sd)
                  for v, (m, sd, _) in ex11.PROPOSAL_LAWS.items()}
    assert population["v1"] == pytest.approx(0.30, abs=0.01) and population["v2"] == pytest.approx(0.56, abs=0.01)
